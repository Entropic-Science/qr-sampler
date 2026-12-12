"""Reply identity, seeds on gRPC sources and the card pin, through the engine.

Pins spec sections 2.5, 6.1 and 8.3 on the qr-sampler side:

* ``_validate_deterministic_lane`` accepts a seed on a gRPC-backed source
  (``quantum_grpc`` or a named instance of it) as well as on ``seeded_prng``,
  with its other rules unchanged; ``entropy_card`` needs a gRPC-backed source;
* the adapter keeps the reply id (``qr_request_id``, or a random id made when
  the request is added) and sends every fetch with a :class:`DrawContext` at
  the position of the live output list;
* a seeded request on a gRPC-backed source rides that source's pipeline (the
  ``seeded_prng`` path is unchanged);
* on removal one ``end_of_reply`` is sent;
* the token record and the token log row carry ``entropy_device``,
  ``keying``, ``sample_mean`` and ``sample_count``.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from qr_sampler.config import QRSamplerConfig, resolve_config
from qr_sampler.core.pipeline import SamplingPipeline
from qr_sampler.engines.vllm.adapter import VLLMAdapter, _RequestState
from qr_sampler.entropy.base import (
    EMPTY_BYTE_META,
    PLAIN_CONTEXT,
    ByteMeta,
    DrawContext,
    EntropySource,
)
from qr_sampler.entropy.fallback import FallbackEntropySource
from qr_sampler.entropy.seeded import SeededPrngSource
from qr_sampler.entropy.system import SystemEntropySource
from qr_sampler.exceptions import ConfigValidationError, EntropyUnavailableError
from tests.test_engines.test_vllm_adapter import (
    MockAddedRequest,
    MockBatchUpdate,
    MockSamplingParams,
    _make_adapter,
)

if TYPE_CHECKING:
    from pathlib import Path

_SEED = 1234567890123

#: The deterministic envelope, without naming a source.
_ENVELOPE: dict[str, Any] = {
    "signal_amplifier_type": "zscore_mean",
    "zscore_calibration_samples": 0,
    "entropy_prefetch": False,
    "temperature_strategy": "fixed",
}

_INSTANCES = {
    "qbert_prng_uniform": {"type": "quantum_grpc"},
    "local_system": {"type": "system"},
}


def _config(**kwargs: Any) -> QRSamplerConfig:
    return QRSamplerConfig(_env_file=None, **kwargs)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class TestSeedOnGrpcSources:
    def test_seed_on_quantum_grpc(self) -> None:
        config = _config(entropy_source_type="quantum_grpc", seed=_SEED, **_ENVELOPE)
        assert config.seed == _SEED
        assert config.is_grpc_backed

    def test_seed_on_a_named_grpc_instance(self) -> None:
        config = _config(
            entropy_source_instances=_INSTANCES,
            entropy_source_type="qbert_prng_uniform",
            seed=_SEED,
            **_ENVELOPE,
        )
        assert config.is_grpc_backed

    @pytest.mark.parametrize("source", ["system", "mock_uniform", "local_system"])
    def test_seed_on_a_source_without_a_server_is_refused(self, source: str) -> None:
        with pytest.raises(ConfigValidationError, match="gRPC-backed"):
            _config(
                entropy_source_instances=_INSTANCES,
                entropy_source_type=source,
                seed=_SEED,
                **_ENVELOPE,
            )

    @pytest.mark.parametrize(
        "override",
        [
            {"signal_amplifier_type": "ecdf"},
            {"signal_amplifier_type": "server"},
            {"zscore_calibration_samples": 200},
            {"entropy_prefetch": True},
            {"bypass": True},
            {"temperature_strategy": "coherence_gate"},
        ],
    )
    def test_the_other_lane_rules_still_apply(self, override: dict[str, Any]) -> None:
        with pytest.raises(ConfigValidationError):
            _config(entropy_source_type="quantum_grpc", seed=_SEED, **{**_ENVELOPE, **override})

    def test_seeded_prng_still_needs_a_seed(self) -> None:
        with pytest.raises(ConfigValidationError, match="requires a per-request"):
            _config(entropy_source_type="seeded_prng", **_ENVELOPE)

    def test_per_request_seed_on_a_named_instance_resolves(self) -> None:
        defaults = _config(entropy_source_instances=_INSTANCES)
        resolved = resolve_config(
            defaults,
            {
                "qr_entropy_source_type": "qbert_prng_uniform",
                "qr_seed": _SEED,
                **{f"qr_{k}": v for k, v in _ENVELOPE.items()},
            },
        )
        assert resolved.seed == _SEED


class TestEntropyCard:
    def test_default_is_empty(self) -> None:
        assert _config().entropy_card == ""

    def test_pin_on_a_grpc_source(self) -> None:
        defaults = _config(entropy_source_instances=_INSTANCES)
        for source in ("quantum_grpc", "qbert_prng_uniform"):
            resolved = resolve_config(
                defaults,
                {"qr_entropy_source_type": source, "qr_entropy_card": "dragonfly-1"},
            )
            assert resolved.entropy_card == "dragonfly-1"

    @pytest.mark.parametrize("source", ["system", "local_system"])
    def test_pin_without_a_server_is_refused(self, source: str) -> None:
        with pytest.raises(ConfigValidationError, match="entropy_card"):
            _config(
                entropy_source_instances=_INSTANCES,
                entropy_source_type=source,
                entropy_card="dragonfly-1",
            )


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------


class _FakeServerSource(EntropySource):
    """Plays a gRPC source at ``api_level`` 2: records every draw context.

    A seeded draw is answered as a server control would (the keyed generator,
    ``keying == "seed"``); anything else as a card.
    """

    supports_conditioning = True

    def __init__(self, *, honour_seed: bool = True) -> None:
        self.contexts: list[DrawContext] = []
        self.prefetched: list[DrawContext] = []
        self.released: list[DrawContext] = []
        self.honour_seed = honour_seed

    @property
    def name(self) -> str:
        return "quantum_grpc"

    @property
    def is_available(self) -> bool:
        return True

    def get_random_bytes(self, n: int, **_kwargs: Any) -> bytes:
        return self.get_bytes(n)[0]

    def get_bytes(
        self, n: int, ctx: DrawContext = PLAIN_CONTEXT, ticket: Any | None = None
    ) -> tuple[bytes, ByteMeta]:
        self.contexts.append(ctx)
        if ctx.seed is not None and self.honour_seed:
            data = SeededPrngSource(seed=ctx.seed, initial_step=ctx.token_index).get_random_bytes(n)
            return data, ByteMeta(device_id="prng_uniform", keying="seed", api_level=2)
        if ctx.seed is not None:
            raise EntropyUnavailableError("keying '' is not 'seed'")
        return bytes([0x80]) * n, ByteMeta(device_id="dragonfly-0", api_level=2)

    def prefetch_bytes(
        self, n: int, nonce: int | None = None, ctx: DrawContext = PLAIN_CONTEXT
    ) -> Any | None:
        self.prefetched.append(ctx)
        return None

    def release_reply(self, ctx: DrawContext) -> bool:
        self.released.append(ctx)
        return True

    def close(self) -> None:
        pass


def _with_grpc_pipeline(adapter: VLLMAdapter, fake: _FakeServerSource) -> None:
    """Register a ``quantum_grpc`` pipeline whose source is *fake* behind a fallback."""
    base = adapter._pipeline
    adapter._pipelines["quantum_grpc"] = SamplingPipeline(
        entropy_source=FallbackEntropySource(fake, SystemEntropySource()),
        amplifier=base.amplifier,
        strategy=base.strategy,
        selector=base._selector,
        sampling_logger=base.sampling_logger,
        config=base.default_config,
    )


def _grpc_params(**extra: Any) -> MockSamplingParams:
    return MockSamplingParams(extra_args={"qr_entropy_source_type": "quantum_grpc", **extra})


def _seeded_grpc_params(**extra: Any) -> MockSamplingParams:
    return _grpc_params(
        qr_seed=_SEED,
        **{f"qr_{k}": v for k, v in _ENVELOPE.items()},
        **extra,
    )


def _step(adapter: VLLMAdapter, rows: int = 1, vocab: int = 10) -> np.ndarray:
    logits = np.tile(np.linspace(0.0, 0.5, vocab, dtype=np.float32), (rows, 1))
    return np.asarray(adapter.apply(logits))


class TestReplyIdentity:
    def test_request_id_is_the_reply_id_and_every_fetch_carries_it(self) -> None:
        adapter = _make_adapter(entropy_prefetch="false")
        fake = _FakeServerSource()
        _with_grpc_pipeline(adapter, fake)
        try:
            output: list[int] = []
            adapter.update_state(
                MockBatchUpdate(
                    added=[
                        MockAddedRequest(
                            req_index=0,
                            sampling_params=_grpc_params(qr_request_id="sample/abc/0"),
                            output_tok_ids=output,
                        )
                    ]
                )
            )
            state = adapter._request_states[0]
            assert isinstance(state, _RequestState)
            assert state.reply_ctx.reply_id == "sample/abc/0"
            for _ in range(3):
                _step(adapter)
                output.append(1)
        finally:
            adapter.close()
        assert [c.reply_id for c in fake.contexts] == ["sample/abc/0"] * 3
        assert [c.token_index for c in fake.contexts] == [0, 1, 2]
        assert all(c.seed is None for c in fake.contexts)

    def test_token_index_is_the_live_output_length(self) -> None:
        """A partial-prefill row sampled twice keeps its position; a re-add
        with k tokens starts at k."""
        adapter = _make_adapter(entropy_prefetch="false")
        fake = _FakeServerSource()
        _with_grpc_pipeline(adapter, fake)
        try:
            output = [5, 6, 7]
            adapter.update_state(
                MockBatchUpdate(
                    added=[
                        MockAddedRequest(
                            req_index=0,
                            sampling_params=_grpc_params(qr_request_id="r"),
                            output_tok_ids=output,
                        )
                    ]
                )
            )
            _step(adapter)
            _step(adapter)  # discarded row: no token appended
            output.append(8)
            _step(adapter)
        finally:
            adapter.close()
        assert [c.token_index for c in fake.contexts] == [3, 3, 4]

    def test_a_request_without_an_id_gets_a_random_one(self) -> None:
        adapter = _make_adapter(entropy_prefetch="false")
        fake = _FakeServerSource()
        _with_grpc_pipeline(adapter, fake)
        try:
            adapter.update_state(
                MockBatchUpdate(
                    added=[
                        MockAddedRequest(req_index=0, sampling_params=_grpc_params()),
                        MockAddedRequest(req_index=1, sampling_params=_grpc_params()),
                    ]
                )
            )
            ids = [adapter._request_states[i].reply_ctx.reply_id for i in (0, 1)]
        finally:
            adapter.close()
        assert all(i.startswith("qrs-") and len(i) == 4 + 24 for i in ids)
        assert ids[0] != ids[1]

    def test_card_pin_rides_the_context(self) -> None:
        adapter = _make_adapter(entropy_prefetch="false")
        fake = _FakeServerSource()
        _with_grpc_pipeline(adapter, fake)
        try:
            adapter.update_state(
                MockBatchUpdate(
                    added=[
                        MockAddedRequest(
                            req_index=0,
                            sampling_params=_grpc_params(qr_entropy_card="dragonfly-1"),
                        )
                    ]
                )
            )
            _step(adapter)
        finally:
            adapter.close()
        assert fake.contexts[-1].device == "dragonfly-1"

    def test_first_prefetch_carries_the_context(self) -> None:
        adapter = _make_adapter()
        fake = _FakeServerSource()
        _with_grpc_pipeline(adapter, fake)
        try:
            adapter.update_state(
                MockBatchUpdate(
                    added=[
                        MockAddedRequest(
                            req_index=0,
                            sampling_params=_grpc_params(qr_request_id="r-p"),
                            output_tok_ids=[1, 2],
                        )
                    ]
                )
            )
            _step(adapter)
        finally:
            adapter.close()
        # Fired at add time for position 2, then after selection for 3.
        assert [(c.reply_id, c.token_index) for c in fake.prefetched] == [("r-p", 2), ("r-p", 3)]

    def test_removal_sends_one_end_of_reply(self) -> None:
        adapter = _make_adapter(entropy_prefetch="false")
        fake = _FakeServerSource()
        _with_grpc_pipeline(adapter, fake)
        try:
            adapter.update_state(
                MockBatchUpdate(
                    added=[
                        MockAddedRequest(
                            req_index=0, sampling_params=_grpc_params(qr_request_id="r-end")
                        )
                    ]
                )
            )
            _step(adapter)
            state = adapter._request_states[0]
            adapter.update_state(MockBatchUpdate(removed=[0]))
            adapter._release_reply(state)  # a second drop sends nothing
        finally:
            adapter.close()
        assert [c.reply_id for c in fake.released] == ["r-end"]


class TestSeededRequestOnAGrpcSource:
    def test_rides_the_grpc_pipeline_with_the_seed_in_the_context(self) -> None:
        adapter = _make_adapter()
        fake = _FakeServerSource()
        _with_grpc_pipeline(adapter, fake)
        try:
            output: list[int] = []
            adapter.update_state(
                MockBatchUpdate(
                    added=[
                        MockAddedRequest(
                            req_index=0,
                            sampling_params=_seeded_grpc_params(qr_request_id="arm/s/0"),
                            output_tok_ids=output,
                        )
                    ]
                )
            )
            state = adapter._request_states[0]
            assert isinstance(state, _RequestState)
            assert state.entropy_override is None
            assert state.pipeline is adapter._pipelines["quantum_grpc"]
            records = []
            for _ in range(3):
                result = adapter._sample_row(0, np.linspace(0.0, 0.5, 10, dtype=np.float32))
                records.append(result.record)
                output.append(result.token_id)
        finally:
            adapter.close()
        assert fake.prefetched == []  # the lane pins prefetch off
        assert [(c.seed, c.token_index) for c in fake.contexts] == [(_SEED, k) for k in range(3)]
        assert all(r.keying == "seed" and r.entropy_device == "prng_uniform" for r in records)
        assert all(not r.entropy_is_fallback for r in records)

    def test_same_u_as_the_in_engine_seeded_source(self) -> None:
        """With conditioning off, the same seed and position give the same
        bytes on both routes, hence the same u (R58)."""

        def run(params: MockSamplingParams, fake: _FakeServerSource | None) -> list[float]:
            adapter = _make_adapter()
            if fake is not None:
                _with_grpc_pipeline(adapter, fake)
            try:
                output: list[int] = []
                adapter.update_state(
                    MockBatchUpdate(
                        added=[
                            MockAddedRequest(
                                req_index=0, sampling_params=params, output_tok_ids=output
                            )
                        ]
                    )
                )
                us = []
                for _ in range(4):
                    result = adapter._sample_row(0, np.linspace(0.0, 0.5, 10, dtype=np.float32))
                    us.append(result.record.u_value)
                    output.append(result.token_id)
                return us
            finally:
                adapter.close()

        engine = run(
            MockSamplingParams(extra_args={"qr_preset": "deterministic_prng", "qr_seed": _SEED}),
            None,
        )
        server = run(_seeded_grpc_params(), _FakeServerSource())
        assert engine == server

    def test_a_server_that_does_not_key_by_the_seed_gives_a_labelled_fallback(self) -> None:
        adapter = _make_adapter()
        fake = _FakeServerSource(honour_seed=False)
        _with_grpc_pipeline(adapter, fake)
        try:
            adapter.update_state(
                MockBatchUpdate(
                    added=[MockAddedRequest(req_index=0, sampling_params=_seeded_grpc_params())]
                )
            )
            result = adapter._sample_row(0, np.linspace(0.0, 0.5, 10, dtype=np.float32))
        finally:
            adapter.close()
        record = result.record
        assert record.entropy_is_fallback
        assert record.entropy_source_used == "system"
        assert record.entropy_device is None and record.keying is None

    def test_seeded_prng_path_is_unchanged(self) -> None:
        adapter = _make_adapter()
        fake = _FakeServerSource()
        _with_grpc_pipeline(adapter, fake)
        try:
            adapter.update_state(
                MockBatchUpdate(
                    added=[
                        MockAddedRequest(
                            req_index=0,
                            sampling_params=MockSamplingParams(
                                extra_args={"qr_preset": "deterministic_prng", "qr_seed": _SEED}
                            ),
                        )
                    ]
                )
            )
            state = adapter._request_states[0]
            assert isinstance(state, _RequestState)
            assert isinstance(state.entropy_override, SeededPrngSource)
            assert state.reply_ctx.seed is None  # consumed in the engine
            _step(adapter)
            adapter.update_state(MockBatchUpdate(removed=[0]))
        finally:
            adapter.close()
        assert fake.contexts == [] and fake.released == []


# ---------------------------------------------------------------------------
# Token record and token log row
# ---------------------------------------------------------------------------


class TestRecordAndLogRow:
    def test_row_carries_the_server_fields(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("QR_TOKEN_LOG_DIR", str(tmp_path))
        adapter = _make_adapter(entropy_prefetch="false", sample_count="4800")
        fake = _FakeServerSource()
        _with_grpc_pipeline(adapter, fake)
        try:
            adapter.update_state(
                MockBatchUpdate(
                    added=[
                        MockAddedRequest(
                            req_index=0,
                            sampling_params=_grpc_params(qr_request_id="logged", qr_token_log=True),
                        )
                    ]
                )
            )
            _step(adapter)
            adapter.update_state(MockBatchUpdate(removed=[0]))
        finally:
            adapter.close()
        header, *rows = [
            json.loads(line) for line in (tmp_path / "logged.jsonl").read_text().splitlines()
        ]
        assert header["event"] == "header" and header["entropy_source"] == "quantum_grpc"
        assert rows[0]["entropy_device"] == "dragonfly-0"
        assert rows[0]["keying"] is None
        assert rows[0]["sample_count"] == 4800
        assert rows[0]["sample_mean"] == 128.0

    def test_fallback_record_has_no_server_fields(self) -> None:
        class _Down(_FakeServerSource):
            def get_bytes(
                self, n: int, ctx: DrawContext = PLAIN_CONTEXT, ticket: Any | None = None
            ) -> tuple[bytes, ByteMeta]:
                raise EntropyUnavailableError("down")

        adapter = _make_adapter(entropy_prefetch="false")
        _with_grpc_pipeline(adapter, _Down())
        try:
            adapter.update_state(
                MockBatchUpdate(
                    added=[MockAddedRequest(req_index=0, sampling_params=_grpc_params())]
                )
            )
            result = adapter._sample_row(0, np.linspace(0.0, 0.5, 10, dtype=np.float32))
        finally:
            adapter.close()
        assert result.record.entropy_is_fallback
        assert result.record.entropy_device is None
        assert result.record.keying is None
        assert result.record.sample_count == adapter._default_config.sample_count

    def test_empty_meta_is_the_default(self) -> None:
        assert EMPTY_BYTE_META.device_id == "" and EMPTY_BYTE_META.api_level == 0
