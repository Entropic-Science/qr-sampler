"""The adapter's side of a freeze: park, restore, record (spec 7.4 and 7.5).

The scheduler's side is in ``test_vllm_scheduler.py``. Here the registry is
written directly with :class:`FreezeWriter`, as the YieldingScheduler would
inside ``schedule()``, and the adapter sees what vLLM shows it: a removal,
then an add of the same request with its live output list.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from qr_sampler.config.log_args import TokenLogArgError, parse_log_args, parse_request_class
from qr_sampler.engines.vllm import freeze as freeze_mod
from qr_sampler.engines.vllm.adapter import (
    VLLMAdapter,
    _freeze_enabled,
    _RequestState,
    engine_settings,
)
from qr_sampler.engines.vllm.freeze import FreezeWriter, ParkedReplies
from tests.test_engines.test_reply_identity import (
    _FakeServerSource,
    _grpc_params,
    _step,
    _with_grpc_pipeline,
)
from tests.test_engines.test_vllm_adapter import (
    MockAddedRequest,
    MockBatchUpdate,
    _make_adapter,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture()
def registry(tmp_path: Path) -> Path:
    return tmp_path / "freeze"


def _freezing_adapter(registry: Path) -> tuple[VLLMAdapter, _FakeServerSource]:
    adapter = _make_adapter(entropy_prefetch="false")
    adapter._parked = ParkedReplies(registry)
    fake = _FakeServerSource()
    _with_grpc_pipeline(adapter, fake)
    return adapter, fake


def _add(adapter: VLLMAdapter, output: list[int], idx: int = 0, **extra: Any) -> None:
    adapter.update_state(
        MockBatchUpdate(
            added=[
                MockAddedRequest(
                    req_index=idx, sampling_params=_grpc_params(**extra), output_tok_ids=output
                )
            ]
        )
    )


def _remove(adapter: VLLMAdapter, idx: int = 0) -> None:
    adapter.update_state(MockBatchUpdate(removed=[idx]))


def _rows(path: Path) -> list[dict[str, Any]]:
    """Every line of a token log: the header, the token rows and the freeze rows."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


_RESEARCH = {"qr_request_id": "arm/q/7", "qr_request_class": "research", "qr_token_log": True}


class TestEngineSettings:
    """What the sampler reports of the engine it runs in (``GET /health/entropy``, ``engine``)."""

    @pytest.mark.parametrize(
        ("scheduler_cls", "freeze"),
        [(None, False), ("qr_sampler.engines.vllm.scheduler.YieldingScheduler", True)],
    )
    def test_slots_policy_and_freeze_are_read_from_the_config(
        self, scheduler_cls: Any, freeze: bool
    ) -> None:
        config = SimpleNamespace(
            scheduler_config=SimpleNamespace(
                max_num_seqs=16, policy="priority", scheduler_cls=scheduler_cls
            )
        )
        assert engine_settings(config) == {
            "max_num_seqs": 16,
            "scheduling_policy": "priority",
            "freeze": freeze,
        }

    def test_a_config_without_them_gives_none(self) -> None:
        nothing = {"max_num_seqs": None, "scheduling_policy": None, "freeze": False}
        assert engine_settings(None) == nothing
        assert engine_settings(SimpleNamespace(scheduler_config=SimpleNamespace())) == nothing

    def test_the_adapter_writes_them_when_it_is_built(self, registry: Path) -> None:
        from qr_sampler.telemetry.status_file import read_engine_info

        assert read_engine_info() is None
        adapter = _make_adapter(entropy_prefetch="false")
        try:
            info = read_engine_info()
        finally:
            adapter.close()
        assert info is not None
        assert {"max_num_seqs", "scheduling_policy", "freeze"} <= set(info)
        assert info["freeze"] is False


class TestEnabled:
    @pytest.mark.parametrize(
        ("scheduler_cls", "enabled"),
        [
            ("qr_sampler.engines.vllm.scheduler.YieldingScheduler", True),
            # What the flag builds on an engine that schedules asynchronously.
            ("qr_sampler.engines.vllm.scheduler.YieldingAsyncScheduler", True),
            ("vllm.v1.core.sched.scheduler.Scheduler", False),
            (None, False),
        ],
    )
    def test_only_with_the_flag(self, scheduler_cls: Any, enabled: bool) -> None:
        config = SimpleNamespace(scheduler_config=SimpleNamespace(scheduler_cls=scheduler_cls))
        assert _freeze_enabled(config) is enabled

    def test_a_class_is_read_by_its_ancestry(self) -> None:
        class YieldingScheduler:
            pass

        class Mine(YieldingScheduler):
            pass

        config = SimpleNamespace(scheduler_config=SimpleNamespace(scheduler_cls=Mine))
        assert _freeze_enabled(config) is True

    def test_without_the_flag_a_removal_drops_the_state(self, registry: Path) -> None:
        """R52: no scheduler flag, no registry read, today's behaviour."""
        adapter = _make_adapter(entropy_prefetch="false")
        assert adapter._parked is None
        fake = _FakeServerSource()
        _with_grpc_pipeline(adapter, fake)
        try:
            output: list[int] = []
            _add(adapter, output, qr_request_id="r", qr_request_class="research")
            FreezeWriter(registry).frozen("r", 0)
            _remove(adapter)
        finally:
            adapter.close()
        assert [c.reply_id for c in fake.released] == ["r"]


class TestParkAndRestore:
    def test_state_parked_and_restored(
        self, registry: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("QR_TOKEN_LOG_DIR", str(tmp_path / "logs"))
        adapter, fake = _freezing_adapter(registry)
        writer = FreezeWriter(registry)
        try:
            output: list[int] = []
            _add(adapter, output, **_RESEARCH)
            state = adapter._request_states[0]
            assert isinstance(state, _RequestState)
            for _ in range(3):
                _step(adapter)
                output.append(1)

            writer.frozen("arm/q/7", 3)
            _remove(adapter)
            assert 0 not in adapter._request_states
            assert len(adapter._parked or ()) == 1
            assert fake.released == []  # the reply keeps its card

            mark = writer.thawed("arm/q/7")
            assert mark is not None
            _add(adapter, output, idx=0, **_RESEARCH)
            restored = adapter._request_states[0]
            assert restored is state
            assert restored.output_tok_ids is output
            for _ in range(2):
                _step(adapter)
                output.append(1)
            _remove(adapter)
        finally:
            adapter.close()

        assert [c.token_index for c in fake.contexts] == [0, 1, 2, 3, 4]
        assert {c.reply_id for c in fake.contexts} == {"arm/q/7"}
        assert {c.request_class for c in fake.contexts} == {"research"}
        assert [c.reply_id for c in fake.released] == ["arm/q/7"]

        rows = _rows(tmp_path / "logs" / "arm__q__7.jsonl")
        assert rows[0]["event"] == "header"
        assert [r.get("token_index") for r in rows[1:]] == [0, 1, 2, 3, 3, 4]
        freeze_row = rows[4]
        assert set(freeze_row) == {"event", "token_index", "frozen_ms"}
        assert freeze_row["event"] == "freeze"
        assert freeze_row["token_index"] == 3
        assert isinstance(freeze_row["frozen_ms"], int)
        assert freeze_row["frozen_ms"] >= 0
        assert all("event" not in r for i, r in enumerate(rows) if i not in (0, 4))

    def test_a_kv_preemption_after_the_freeze_is_not_a_freeze(self, registry: Path) -> None:
        adapter, fake = _freezing_adapter(registry)
        writer = FreezeWriter(registry)
        try:
            output: list[int] = []
            _add(adapter, output, **_RESEARCH)
            _step(adapter)
            output.append(1)
            writer.frozen("arm/q/7", 1)
            _remove(adapter)
            writer.thawed("arm/q/7")
            _add(adapter, output, **_RESEARCH)
            # The record is still there (the request has not finished), but
            # this removal is vLLM's own preemption: the state is dropped.
            _remove(adapter)
            assert len(adapter._parked or ()) == 0
        finally:
            adapter.close()
        assert [c.reply_id for c in fake.released] == ["arm/q/7"]

    def test_a_reply_that_keeps_its_state_gets_no_resume_row(
        self, registry: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A freeze parks the state: the reply comes back with the one it had."""
        monkeypatch.setenv("QR_TOKEN_LOG_DIR", str(tmp_path / "logs"))
        adapter, _ = _freezing_adapter(registry)
        writer = FreezeWriter(registry)
        try:
            output: list[int] = []
            _add(adapter, output, **_RESEARCH)
            _step(adapter)
            output.append(1)
            writer.frozen("arm/q/7", 1)
            _remove(adapter)
            writer.thawed("arm/q/7")
            _add(adapter, output, **_RESEARCH)
            _step(adapter)
            output.append(1)
        finally:
            adapter.close()
        rows = _rows(tmp_path / "logs" / "arm__q__7.jsonl")
        assert [r.get("event") for r in rows] == ["header", None, "freeze", None]

    def test_a_second_freeze_is_parked_again(
        self, registry: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("QR_TOKEN_LOG_DIR", str(tmp_path / "logs"))
        adapter, _ = _freezing_adapter(registry)
        writer = FreezeWriter(registry)
        try:
            output: list[int] = []
            _add(adapter, output, **_RESEARCH)
            state = adapter._request_states[0]
            for _ in range(2):
                _step(adapter)
                output.append(1)
                writer.frozen("arm/q/7", len(output))
                _remove(adapter)
                writer.thawed("arm/q/7")
                _add(adapter, output, **_RESEARCH)
                assert adapter._request_states[0] is state
        finally:
            adapter.close()
        rows = _rows(tmp_path / "logs" / "arm__q__7.jsonl")
        freezes = [r for r in rows if r.get("event") == "freeze"]
        assert [r["token_index"] for r in freezes] == [1, 2]

    def test_aborted_while_frozen_is_closed_and_released(
        self, registry: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(freeze_mod, "SWEEP_INTERVAL_S", 0.0)
        adapter, fake = _freezing_adapter(registry)
        writer = FreezeWriter(registry)
        try:
            _add(adapter, [], **{**_RESEARCH, "qr_token_log": False})
            writer.frozen("arm/q/7", 0)
            _remove(adapter)
            assert fake.released == []
            writer.forget("arm/q/7")  # the scheduler freed the request
            adapter.update_state(None)
            assert len(adapter._parked or ()) == 0
        finally:
            adapter.close()
        assert [c.reply_id for c in fake.released] == ["arm/q/7"]

    def test_close_releases_parked_replies(self, registry: Path) -> None:
        adapter, fake = _freezing_adapter(registry)
        _add(adapter, [], **{**_RESEARCH, "qr_token_log": False})
        FreezeWriter(registry).frozen("arm/q/7", 0)
        _remove(adapter)
        adapter.close()
        assert [c.reply_id for c in fake.released] == ["arm/q/7"]

    def test_another_request_under_the_same_id_starts_afresh(self, registry: Path) -> None:
        adapter, _ = _freezing_adapter(registry)
        try:
            _add(adapter, [], **{**_RESEARCH, "qr_token_log": False})
            parked = adapter._request_states[0]
            FreezeWriter(registry).frozen("arm/q/7", 0)
            _remove(adapter)
            _add(adapter, [], **{**_RESEARCH, "qr_token_log": False, "qr_top_k": 3})
            assert adapter._request_states[0] is not parked
        finally:
            adapter.close()

    def test_a_request_without_an_id_behaves_as_after_any_preemption(self, registry: Path) -> None:
        adapter, fake = _freezing_adapter(registry)
        try:
            output: list[int] = []
            _add(adapter, output, qr_request_class="research")
            first = adapter._request_states[0]
            _step(adapter)
            output.append(1)
            _remove(adapter)  # frozen: the scheduler could record nothing
            assert len(adapter._parked or ()) == 0
            _add(adapter, output, qr_request_class="research")
            second = adapter._request_states[0]
        finally:
            adapter.close()
        assert second is not first
        assert len(fake.released) >= 1
        assert fake.released[0].reply_id.startswith("qrs-")

    def test_a_freeze_whose_state_could_not_be_parked_is_still_recorded(
        self, registry: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The request left the batch before the freeze (vLLM removes a
        running request it did not schedule in a step): rebuilt, recorded."""
        monkeypatch.setenv("QR_TOKEN_LOG_DIR", str(tmp_path / "logs"))
        adapter, _ = _freezing_adapter(registry)
        try:
            output: list[int] = []
            _add(adapter, output, **_RESEARCH)
            first = adapter._request_states[0]
            for _ in range(2):
                _step(adapter)
                output.append(1)
            _remove(adapter)  # before the scheduler has recorded the freeze
            assert len(adapter._parked or ()) == 0
            FreezeWriter(registry).frozen("arm/q/7", 2)
            _add(adapter, output, **_RESEARCH)
            assert adapter._request_states[0] is not first
            _step(adapter)
            output.append(1)
        finally:
            adapter.close()
        rows = _rows(tmp_path / "logs" / "arm__q__7.jsonl")
        # The rebuilt state continues the file: the two rows stay, and before
        # the token that follows come the note that the state is a new one and
        # the freeze, each written once.
        assert [r.get("event") for r in rows] == ["header", None, None, "resume", "freeze", None]
        assert [r.get("token_index") for r in rows[1:]] == [0, 1, 2, 2, 2]
        assert rows[3] == {"event": "resume", "token_index": 2}
        assert rows[4] == {"event": "freeze", "token_index": 2, "frozen_ms": rows[4]["frozen_ms"]}

    def test_a_rank_that_never_samples_leaves_the_log_alone(
        self, registry: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Pipeline parallelism: every rank has a logits processor and is told
        of every add and removal; only the last one samples.

        Before, every rank opened the file. On the return from a freeze the
        ranks that never sampled wrote the freeze row at the start of it, over
        the first token's row.
        """
        monkeypatch.setenv("QR_TOKEN_LOG_DIR", str(tmp_path / "logs"))
        writer = FreezeWriter(registry)
        sampling, _ = _freezing_adapter(registry)
        idle, _ = _freezing_adapter(registry)
        path = tmp_path / "logs" / "arm__q__7.jsonl"
        try:
            output: list[int] = []
            _add(idle, output, **_RESEARCH)
            assert not path.exists()  # being told of a request opens nothing
            _add(sampling, output, **_RESEARCH)
            for _ in range(3):
                _step(sampling)
                output.append(7)
            before = path.read_bytes()

            writer.frozen("arm/q/7", len(output))
            _remove(idle)
            _remove(sampling)
            writer.thawed("arm/q/7")
            _add(idle, output, **_RESEARCH)
            _add(sampling, output, **_RESEARCH)
            assert path.read_bytes() == before
            _step(sampling)
            output.append(7)
            _remove(idle)
            _remove(sampling)
        finally:
            sampling.close()
            idle.close()

        assert path.read_bytes().startswith(before)
        rows = _rows(path)
        assert [r.get("event") for r in rows] == ["header", None, None, None, "freeze", None]
        assert [r.get("token_index") for r in rows[1:]] == [0, 1, 2, 3, 3]

    def test_a_preempted_request_on_two_ranks_keeps_its_rows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A plain preemption (no freeze) with a rank that never samples."""
        monkeypatch.setenv("QR_TOKEN_LOG_DIR", str(tmp_path / "logs"))
        sampling, _ = _freezing_adapter(tmp_path / "unused")
        idle, _ = _freezing_adapter(tmp_path / "unused")
        path = tmp_path / "logs" / "arm__q__7.jsonl"
        try:
            output: list[int] = []
            for adapter in (idle, sampling):
                _add(adapter, output, **_RESEARCH)
            for _ in range(4):
                _step(sampling)
                output.append(7)
            for adapter in (idle, sampling):
                _remove(adapter)
            for adapter in (idle, sampling):
                _add(adapter, output, **_RESEARCH)
            for _ in range(2):
                _step(sampling)
                output.append(7)
        finally:
            sampling.close()
            idle.close()
        rows = _rows(path)
        # One resume row, from the rank that samples, before the token after it.
        assert [r.get("token_index") for r in rows[1:]] == [0, 1, 2, 3, 4, 4, 5]
        assert [r.get("event") for r in rows] == ["header", *[None] * 4, "resume", None, None]

    def test_records_older_than_the_adapter_are_ignored(self, registry: Path) -> None:
        writer = FreezeWriter(registry)
        writer.frozen("arm/q/7", 0, now=1.0)  # an engine long gone
        adapter, fake = _freezing_adapter(registry)
        try:
            _add(adapter, [], **{**_RESEARCH, "qr_token_log": False})
            _remove(adapter)
        finally:
            adapter.close()
        assert [c.reply_id for c in fake.released] == ["arm/q/7"]


class TestRequestClass:
    def test_absent_is_none(self) -> None:
        assert parse_request_class({}) is None
        assert parse_request_class(None) is None

    @pytest.mark.parametrize("value", ["interactive", "research"])
    def test_valid(self, value: str) -> None:
        assert parse_request_class({"qr_request_class": value}) == value

    @pytest.mark.parametrize("value", ["", "batch", "Research", 1])
    def test_invalid_is_refused(self, value: Any) -> None:
        with pytest.raises(TokenLogArgError):
            parse_request_class({"qr_request_class": value})
        with pytest.raises(TokenLogArgError):
            parse_log_args({"qr_request_class": value})

    def test_refused_at_validation(self) -> None:
        from qr_sampler.config import validate_extra_args
        from qr_sampler.exceptions import ConfigValidationError

        validate_extra_args({"qr_request_class": "research"})
        with pytest.raises(ConfigValidationError):
            validate_extra_args({"qr_request_class": "batch"})

    def test_changes_no_config(self) -> None:
        from qr_sampler.config import QRSamplerConfig, resolve_config
        from qr_sampler.core.pipeline import config_hash

        base = QRSamplerConfig()
        plain = resolve_config(base, {"qr_top_k": 5})
        research = resolve_config(base, {"qr_top_k": 5, "qr_request_class": "research"})
        assert research == plain
        assert config_hash(research) == config_hash(plain)

    def test_absent_class_reaches_the_server_empty(self, registry: Path) -> None:
        adapter, fake = _freezing_adapter(registry)
        try:
            _add(adapter, [], qr_request_id="old")
            _step(adapter)
            _add(adapter, [], idx=1, qr_request_id="chat", qr_request_class="interactive")
            _step(adapter, rows=2)
        finally:
            adapter.close()
        classes = {(c.reply_id, c.request_class) for c in fake.contexts}
        assert classes == {("old", ""), ("chat", "interactive")}


def test_frozen_ms_measures_to_the_thaw() -> None:
    mark = freeze_mod.FreezeMark("r", 1, frozen_at=100.0, token_index=0, thawed_at=100.25)
    assert mark.frozen_ms(now=500.0) == 250
    open_mark = freeze_mod.FreezeMark("r", 1, frozen_at=100.0, token_index=0)
    assert open_mark.frozen_ms(now=101.5) == 1500


def test_logits_unchanged_by_the_class(registry: Path) -> None:
    """The class changes nothing that is sampled."""
    out = []
    for extra in ({}, {"qr_request_class": "research"}):
        adapter, _ = _freezing_adapter(registry)
        try:
            _add(adapter, [], qr_request_id="x", **extra)
            out.append(_step(adapter))
        finally:
            adapter.close()
    np.testing.assert_array_equal(out[0], out[1])
