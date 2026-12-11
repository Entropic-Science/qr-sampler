"""Entropy conditioning: selection, wire metadata, echo check, records.

The transform runs on the entropy server; this package never encrypts.
These tests pin what this package owns: validating the selection, asking
for it in gRPC metadata, refusing bytes the server did not confirm it
conditioned, refusing the retired ``hash_truncate``, and writing what was
applied onto the per-token record.

The end-to-end cases run the real ``QuantumGrpcSource`` against a live
localhost ``EntropyService`` stub that implements the server contract
(read the selection from invocation metadata, read whole 16-byte raw
blocks, serve the kept head of each, echo what it applied in initial
metadata). The stub's per-block transform is a stand-in, not AES: the
client only passes the server's bytes through, so what matters here is
that it serves exactly what the server sent and nothing else.
"""

from __future__ import annotations

from concurrent import futures
from typing import TYPE_CHECKING, Any

import grpc
import numpy as np
import pytest

from qr_sampler.amplification.registry import AmplifierRegistry
from qr_sampler.config import QRSamplerConfig, resolve_config
from qr_sampler.config.conditioning import (
    APPLIED_HEADER,
    DISCARD_BITS_ALLOWED,
    HALF_RULE_MESSAGE,
    RAW,
    RETIRED_KEYS,
    RETIREMENT_MESSAGE,
    Conditioning,
    conditioning_of,
    conditioning_problem,
)
from qr_sampler.config.resolve import validate_extra_args
from qr_sampler.core.pipeline import SamplingPipeline, conditioning_kwargs
from qr_sampler.core.types import PrefetchContext
from qr_sampler.entropy.fallback import FallbackEntropySource
from qr_sampler.entropy.mock import MockUniformSource
from qr_sampler.entropy.qgrpc import QuantumGrpcSource
from qr_sampler.exceptions import ConfigValidationError, EntropyUnavailableError
from qr_sampler.logging.logger import SamplingLogger
from qr_sampler.logging.token_log import sober_row
from qr_sampler.proto.entropy_service_pb2 import EntropyRequest, EntropyResponse
from qr_sampler.proto.entropy_service_pb2_grpc import (
    EntropyServiceServicer,
    add_EntropyServiceServicer_to_server,
)
from qr_sampler.selection.selector import TokenSelector
from qr_sampler.temperature.registry import TemperatureStrategyRegistry

if TYPE_CHECKING:
    from collections.abc import Iterator

VOCAB = 64
ZERO_KEY = "00000000000000000000000000000000"
AES = Conditioning("aes128", ZERO_KEY, 80)

# Contract constants (spec section 2, contract-vectors.json): pinned, never computed.
CANONICAL_DEFAULT = "aes128;00000000000000000000000000000000;80"
HALF_RULE = (
    "Bits discarded must be a whole number of bytes between 64 and 120. Serving more "
    "than half of each block may compromise the integrity of the signal."
)
RETIREMENT = (
    "`hash_truncate` conditioning (SHA-256, SHA-512, SHA3-256, BLAKE2b) was retired. "
    "Use mode `aes128` with a key and the bits discarded."
)


def _config(**overrides: Any) -> QRSamplerConfig:
    return QRSamplerConfig(_env_file=None, **overrides)  # type: ignore[call-arg]


# ── selection ────────────────────────────────────────────────────────────


class TestSelection:
    def test_messages_are_the_contract_text(self) -> None:
        assert HALF_RULE_MESSAGE == HALF_RULE
        assert RETIREMENT_MESSAGE == RETIREMENT
        assert DISCARD_BITS_ALLOWED == (64, 72, 80, 88, 96, 104, 112, 120)

    def test_raw_is_default_and_sends_nothing(self) -> None:
        config = _config()
        assert config.conditioning_mode == "raw"
        assert config.conditioning_key == ZERO_KEY
        assert config.conditioning_discard_bits == 80
        assert RAW.metadata() == ()
        assert RAW.canonical() == "raw"
        assert RAW.raw_bytes_needed(4800) == 4800

    def test_aes128_canonical_metadata_and_cost(self) -> None:
        assert AES.canonical() == CANONICAL_DEFAULT
        assert AES.kept_bytes == 6
        assert AES.metadata() == (
            ("qr-conditioning", "aes128"),
            ("qr-conditioning-key", ZERO_KEY),
            ("qr-conditioning-discard-bits", "80"),
        )
        # The standard draw: 800 blocks, 12,800 raw bytes.
        assert AES.raw_bytes_needed(4800) == 12_800
        # Whole blocks: a partial block still reads 16 raw bytes.
        assert AES.raw_bytes_needed(7) == 32

    @pytest.mark.parametrize(
        ("discard", "kept", "raw_for_4800"),
        [(64, 8, 9600), (72, 7, 10_976), (120, 1, 76_800)],
    )
    def test_kept_bytes_follow_the_discard(
        self, discard: int, kept: int, raw_for_4800: int
    ) -> None:
        c = Conditioning("aes128", ZERO_KEY, discard)
        assert c.kept_bytes == kept
        assert c.raw_bytes_needed(4800) == raw_for_4800
        assert c.canonical() == f"aes128;{ZERO_KEY};{discard}"

    def test_key_is_lower_case_in_every_echo(self) -> None:
        upper = Conditioning("aes128", "000102030405060708090A0B0C0D0E0F", 80)
        assert upper.key == "000102030405060708090a0b0c0d0e0f"
        assert upper.canonical() == "aes128;000102030405060708090a0b0c0d0e0f;80"
        assert ("qr-conditioning-key", "000102030405060708090a0b0c0d0e0f") in upper.metadata()

    def test_raw_drops_unused_parameters(self) -> None:
        assert conditioning_of("raw", "ff" * 16, 120) is RAW

    @pytest.mark.parametrize(
        ("args", "match"),
        [
            (("nope", ZERO_KEY, 80), "conditioning_mode"),
            (("aes256", ZERO_KEY, 80), "conditioning_mode"),
            (("aes128", "0" * 31, 80), "exactly 128 bits"),
            (("aes128", "0" * 33, 80), "exactly 128 bits"),
            (("aes128", "g" * 32, 80), "32 hexadecimal characters"),
        ],
    )
    def test_problems(self, args: tuple[str, str, int], match: str) -> None:
        problem = conditioning_problem(*args)
        assert problem is not None and match in problem

    @pytest.mark.parametrize("discard", [0, 56, 60, 81, 128, 136, -8])
    def test_half_rule(self, discard: int) -> None:
        assert conditioning_problem("aes128", ZERO_KEY, discard) == HALF_RULE

    @pytest.mark.parametrize("discard", DISCARD_BITS_ALLOWED)
    def test_every_allowed_discard_is_fine(self, discard: int) -> None:
        assert conditioning_problem("aes128", ZERO_KEY, discard) is None

    def test_retired_mode_names_the_replacement(self) -> None:
        assert conditioning_problem("hash_truncate", ZERO_KEY, 80) == RETIREMENT

    def test_raw_ignores_parameter_values(self) -> None:
        assert conditioning_problem("raw", "anything", 1) is None


class TestConfigValidation:
    def test_valid_selection_on_a_grpc_source(self) -> None:
        config = _config(entropy_source_type="quantum_grpc", conditioning_mode="aes128")
        assert config.conditioning_key == ZERO_KEY
        assert config.conditioning_discard_bits == 80

    def test_default_draw_is_4800_bytes(self) -> None:
        assert _config().sample_count == 4800

    def test_per_request_keys_resolve(self) -> None:
        defaults = _config(entropy_source_type="quantum_grpc")
        config = resolve_config(
            defaults,
            {
                "qr_conditioning_mode": "aes128",
                "qr_conditioning_key": "000102030405060708090A0B0C0D0E0F",
                "qr_conditioning_discard_bits": "96",
            },
        )
        assert conditioning_kwargs(config, _Supports())["conditioning"] == Conditioning(
            "aes128", "000102030405060708090a0b0c0d0e0f", 96
        )

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"conditioning_mode": "sha256"}, "conditioning_mode"),
            ({"conditioning_mode": "aes128", "conditioning_discard_bits": 48}, "integrity"),
            ({"conditioning_mode": "aes128", "conditioning_key": "00"}, "128 bits"),
            # The local sources are not an entropy server.
            ({"conditioning_mode": "aes128", "entropy_source_type": "system"}, "gRPC"),
            ({"conditioning_mode": "aes128", "entropy_source_type": "seeded_prng"}, "gRPC"),
            # Server draws integrate raw blocks.
            ({"conditioning_mode": "aes128", "signal_amplifier_type": "server"}, "byte"),
            # Calibration reads raw blocks; uniform bytes need none.
            (
                {"conditioning_mode": "aes128", "zscore_calibration_samples": 10},
                "calibration",
            ),
        ],
    )
    def test_rejections(self, overrides: dict[str, Any], match: str) -> None:
        base = {"entropy_source_type": "quantum_grpc"}
        with pytest.raises(ConfigValidationError, match=match):
            _config(**{**base, **overrides})

    def test_changes_the_config_hash(self) -> None:
        from qr_sampler.core.pipeline import config_hash

        raw = _config(entropy_source_type="quantum_grpc")
        aes = _config(entropy_source_type="quantum_grpc", conditioning_mode="aes128")
        other_key = _config(
            entropy_source_type="quantum_grpc",
            conditioning_mode="aes128",
            conditioning_key="11" * 16,
        )
        assert len({config_hash(raw), config_hash(aes), config_hash(other_key)}) == 3


class TestRetired:
    """``hash_truncate`` and its keys are refused with the replacement named."""

    def test_retired_keys_are_the_three_hash_parameters(self) -> None:
        assert {
            "qr_conditioning_hash",
            "qr_conditioning_in_bytes",
            "qr_conditioning_keep_bytes",
        } == RETIRED_KEYS

    @pytest.mark.parametrize(
        "extra_args",
        [
            {"qr_conditioning_mode": "hash_truncate"},
            {"qr_conditioning_hash": "sha256"},
            {"qr_conditioning_in_bytes": 128},
            {"qr_conditioning_keep_bytes": 16},
            # A retired key next to a valid AES selection is still refused.
            {"qr_conditioning_mode": "aes128", "qr_conditioning_keep_bytes": 16},
        ],
    )
    def test_validate_params_path_refuses_with_the_message(
        self, extra_args: dict[str, Any]
    ) -> None:
        with pytest.raises(ConfigValidationError) as excinfo:
            validate_extra_args(extra_args)
        assert str(excinfo.value) == RETIREMENT

    @pytest.mark.parametrize(
        "extra_args",
        [{"qr_conditioning_mode": "hash_truncate"}, {"qr_conditioning_hash": "sha512"}],
    )
    def test_resolve_refuses_with_the_message(self, extra_args: dict[str, Any]) -> None:
        defaults = _config(entropy_source_type="quantum_grpc")
        with pytest.raises(ConfigValidationError) as excinfo:
            resolve_config(defaults, extra_args)
        assert str(excinfo.value) == RETIREMENT

    def test_retired_mode_as_a_process_default_is_refused(self) -> None:
        with pytest.raises(ConfigValidationError, match="was retired"):
            _config(entropy_source_type="quantum_grpc", conditioning_mode="hash_truncate")

    def test_the_hash_fields_are_gone(self) -> None:
        for name in ("conditioning_hash", "conditioning_in_bytes", "conditioning_keep_bytes"):
            assert name not in QRSamplerConfig.model_fields


class _Supports:
    name = "stub"
    supports_conditioning = True


class _DoesNot:
    name = "third-party"
    supports_conditioning = False


class TestKwargs:
    def test_raw_passes_nothing_to_any_source(self) -> None:
        assert conditioning_kwargs(_config(), _DoesNot()) == {}  # type: ignore[arg-type]

    def test_unsupporting_source_is_unavailable_not_silently_raw(self) -> None:
        config = _config(entropy_source_type="quantum_grpc", conditioning_mode="aes128")
        with pytest.raises(EntropyUnavailableError, match="cannot apply conditioning"):
            conditioning_kwargs(config, _DoesNot())  # type: ignore[arg-type]


# ── a stub entropy server implementing the conditioning contract ────────


class ConditioningServicer(EntropyServiceServicer):
    """Serves a known raw stream; honors (or ignores) the conditioning headers."""

    def __init__(self, *, honor: bool = True, echo: str | None = None) -> None:
        self.honor = honor
        # Override the echoed string (a lying server); "" sends no echo at all.
        self.echo = echo
        self.calls: list[dict[str, str]] = []

    @staticmethod
    def raw(n: int) -> bytes:
        return bytes(i % 251 for i in range(n))

    @staticmethod
    def transform(raw: bytes, kept: int, out: int) -> bytes:
        """Stand-in for AES-128 per block (this repo never encrypts)."""
        blocks = [raw[i : i + 16] for i in range(0, len(raw), 16)]
        return b"".join(bytes(b ^ 0x5A for b in block[:kept]) for block in blocks)[:out]

    def _serve(self, request: EntropyRequest, context: Any, echo: bool = True) -> EntropyResponse:
        metadata = {k: v for k, v in context.invocation_metadata()}
        self.calls.append(metadata)
        n = request.bytes_needed
        if self.honor and metadata.get("qr-conditioning") == "aes128":
            key = metadata["qr-conditioning-key"]
            discard = int(metadata["qr-conditioning-discard-bits"])
            kept = (128 - discard) // 8
            raw = self.raw(-(-n // kept) * 16)
            data = self.transform(raw, kept, n)
            if echo and self.echo != "":
                applied = self.echo or f"aes128;{key};{discard}"
                context.send_initial_metadata(((APPLIED_HEADER, applied),))
        else:
            data = self.raw(n)
        return EntropyResponse(data=data, sequence_id=request.sequence_id)

    def GetEntropy(self, request: EntropyRequest, context: Any) -> EntropyResponse:  # noqa: N802
        return self._serve(request, context)

    def StreamEntropy(self, request_iterator: Any, context: Any) -> Any:  # noqa: N802
        # Initial metadata goes out once per stream, before the first reply.
        for index, request in enumerate(request_iterator):
            yield self._serve(request, context, echo=index == 0)


def _serve(servicer: ConditioningServicer) -> Iterator[tuple[str, ConditioningServicer]]:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    add_EntropyServiceServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        yield f"127.0.0.1:{port}", servicer
    finally:
        server.stop(grace=None)


@pytest.fixture()
def service() -> Iterator[tuple[str, ConditioningServicer]]:
    yield from _serve(ConditioningServicer())


@pytest.fixture()
def old_service() -> Iterator[tuple[str, ConditioningServicer]]:
    """A server that predates conditioning: ignores the headers, no echo."""
    yield from _serve(ConditioningServicer(honor=False))


@pytest.fixture()
def lying_service() -> Iterator[tuple[str, ConditioningServicer]]:
    """Conditions, but echoes another selection (here: 64 bits discarded)."""
    yield from _serve(ConditioningServicer(echo=f"aes128;{ZERO_KEY};64"))


@pytest.fixture()
def silent_service() -> Iterator[tuple[str, ConditioningServicer]]:
    """Conditions, but sends no applied echo."""
    yield from _serve(ConditioningServicer(echo=""))


@pytest.fixture()
def retired_echo_service() -> Iterator[tuple[str, ConditioningServicer]]:
    """Echoes an old-style hash selection: never accepted as the AES one."""
    yield from _serve(ConditioningServicer(echo="hash_truncate;sha256;128;16"))


def _source(address: str, **overrides: Any) -> QuantumGrpcSource:
    return QuantumGrpcSource(
        _config(
            entropy_source_type="quantum_grpc",
            grpc_server_address=address,
            grpc_api_key="k",
            grpc_retry_count=0,
            **overrides,
        )
    )


def _expected(n: int, c: Conditioning = AES) -> bytes:
    raw = ConditioningServicer.raw(c.raw_bytes_needed(n))
    return ConditioningServicer.transform(raw, c.kept_bytes, n)


class TestWire:
    def test_raw_fetch_sends_no_conditioning_metadata(
        self, service: tuple[str, ConditioningServicer]
    ) -> None:
        address, servicer = service
        source = _source(address)
        try:
            assert source.get_random_bytes(100) == ConditioningServicer.raw(100)
        finally:
            source.close()
        assert not any(k.startswith("qr-conditioning") for k in servicer.calls[-1])
        assert servicer.calls[-1]["api-key"] == "k"

    @pytest.mark.parametrize("mode", ["unary", "server_streaming", "bidi_streaming"])
    def test_conditioned_fetch_in_every_transport_mode(
        self, service: tuple[str, ConditioningServicer], mode: str
    ) -> None:
        address, servicer = service
        source = _source(address, grpc_mode=mode)
        try:
            for _ in range(3):  # the bidi stream is reused; the echo is checked once
                assert source.get_random_bytes(100, AES) == _expected(100)
            # The same source still serves raw alongside.
            assert source.get_random_bytes(40) == ConditioningServicer.raw(40)
        finally:
            source.close()
        aes_calls = [c for c in servicer.calls if "qr-conditioning" in c]
        assert len(aes_calls) == 3
        assert aes_calls[0]["qr-conditioning-key"] == ZERO_KEY
        assert aes_calls[0]["qr-conditioning-discard-bits"] == "80"
        assert not any(k.startswith("qr-conditioning-hash") for k in aes_calls[0])

    @pytest.mark.parametrize("mode", ["unary", "server_streaming", "bidi_streaming"])
    def test_unconfirmed_bytes_are_refused(
        self, old_service: tuple[str, ConditioningServicer], mode: str
    ) -> None:
        """An old server answers with RAW bytes: they must never be used as AES bytes."""
        address, _ = old_service
        source = _source(address, grpc_mode=mode)
        try:
            with pytest.raises(EntropyUnavailableError, match="did not apply conditioning"):
                source.get_random_bytes(100, AES)
            assert source.get_random_bytes(10) == ConditioningServicer.raw(10)
        finally:
            source.close()

    @pytest.mark.parametrize("mode", ["unary", "server_streaming", "bidi_streaming"])
    def test_mismatched_echo_is_refused(
        self, lying_service: tuple[str, ConditioningServicer], mode: str
    ) -> None:
        address, _ = lying_service
        source = _source(address, grpc_mode=mode)
        try:
            with pytest.raises(EntropyUnavailableError, match=f"aes128;{ZERO_KEY};64"):
                source.get_random_bytes(100, AES)
        finally:
            source.close()

    @pytest.mark.parametrize("mode", ["unary", "server_streaming", "bidi_streaming"])
    def test_missing_echo_is_refused(
        self, silent_service: tuple[str, ConditioningServicer], mode: str
    ) -> None:
        address, _ = silent_service
        source = _source(address, grpc_mode=mode)
        try:
            with pytest.raises(EntropyUnavailableError, match="it reported None"):
                source.get_random_bytes(100, AES)
        finally:
            source.close()

    def test_old_style_echo_is_refused(
        self, retired_echo_service: tuple[str, ConditioningServicer]
    ) -> None:
        address, _ = retired_echo_service
        source = _source(address)
        try:
            with pytest.raises(EntropyUnavailableError, match="did not apply conditioning"):
                source.get_random_bytes(100, AES)
        finally:
            source.close()

    def test_prefetch_carries_conditioning(self, service: tuple[str, ConditioningServicer]) -> None:
        address, _ = service
        source = _source(address)
        try:
            ticket = source.prefetch(64, 12345, AES)
            assert ticket is not None
            assert source.get_random_bytes_with_ticket(64, ticket, AES) == _expected(64)
            assert ticket.echo_verified is True
        finally:
            source.close()

    def test_failed_prefetch_refetches_conditioned(
        self, old_service: tuple[str, ConditioningServicer]
    ) -> None:
        """The serial retry after a bad ticket keeps asking for AES bytes."""
        address, servicer = old_service
        source = _source(address)
        try:
            ticket = source.prefetch(64, 7, AES)
            with pytest.raises(EntropyUnavailableError):
                source.get_random_bytes_with_ticket(64, ticket, AES)
        finally:
            source.close()
        assert all("qr-conditioning" in c for c in servicer.calls)


# ── pipeline + records ───────────────────────────────────────────────────


def _pipeline(source: Any, config: QRSamplerConfig) -> SamplingPipeline:
    return SamplingPipeline(
        entropy_source=source,
        amplifier=AmplifierRegistry.build(config),
        strategy=TemperatureStrategyRegistry.build(config, VOCAB),
        selector=TokenSelector(),
        sampling_logger=SamplingLogger(config),
        config=config,
    )


def _logits() -> np.ndarray:
    return np.random.default_rng(17).normal(size=VOCAB).astype(np.float32)


def _aes_config(address: str, **overrides: Any) -> QRSamplerConfig:
    return _config(
        entropy_source_type="quantum_grpc",
        grpc_server_address=address,
        grpc_retry_count=0,
        conditioning_mode="aes128",
        sample_count=1000,
        **overrides,
    )


class TestPipeline:
    def test_record_and_token_log_carry_the_applied_conditioning(
        self, service: tuple[str, ConditioningServicer]
    ) -> None:
        address, servicer = service
        config = _aes_config(address)
        source = QuantumGrpcSource(config)
        try:
            pipeline = _pipeline(source, config)
            ctx = PrefetchContext(salt=b"s" * 16)
            first = pipeline.sample_token(_logits(), prefetch_ctx=ctx)
            ctx.step, ctx.ticket = 1, first.next_ticket
            second = pipeline.sample_token(_logits(), prefetch_ctx=ctx)
        finally:
            source.close()
        for result in (first, second):
            assert result.record.conditioning == CANONICAL_DEFAULT
            assert result.record.entropy_is_fallback is False
        assert second.record.entropy_prefetch_hit is True
        assert sober_row(0, first.record)["conditioning"] == CANONICAL_DEFAULT
        assert sober_row(1, second.record)["conditioning"] == CANONICAL_DEFAULT
        # Every fetch of the request, prefetched ones included, asked for it.
        assert all(c.get("qr-conditioning") == "aes128" for c in servicer.calls)
        # The amplifier saw exactly the server's conditioned bytes.
        expected_mean = float(np.frombuffer(_expected(1000), np.uint8).mean())
        assert first.record.sample_mean == pytest.approx(expected_mean)

    def test_raw_request_record_is_unchanged(
        self, service: tuple[str, ConditioningServicer]
    ) -> None:
        address, _ = service
        config = _config(
            entropy_source_type="quantum_grpc", grpc_server_address=address, sample_count=1000
        )
        source = QuantumGrpcSource(config)
        try:
            record = _pipeline(source, config).sample_token(_logits()).record
        finally:
            source.close()
        assert record.conditioning is None
        assert "conditioning" not in sober_row(0, record)

    @pytest.mark.parametrize(
        "server", ["old_service", "silent_service", "lying_service", "retired_echo_service"]
    )
    def test_fallback_token_is_not_labelled_conditioned(
        self, request: pytest.FixtureRequest, server: str
    ) -> None:
        """No matching echo -> fallback bytes, flagged, no conditioning label."""
        address, _ = request.getfixturevalue(server)
        config = _aes_config(address)
        primary = QuantumGrpcSource(config)
        source = FallbackEntropySource(primary, MockUniformSource(seed=3))
        assert source.supports_conditioning is True
        try:
            record = _pipeline(source, config).sample_token(_logits()).record
        finally:
            source.close()
        assert record.entropy_is_fallback is True
        assert record.conditioning is None
        assert "conditioning" not in sober_row(0, record)
