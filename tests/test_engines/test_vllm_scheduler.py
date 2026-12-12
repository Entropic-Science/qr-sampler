"""The YieldingScheduler: research requests yield to interactive ones.

Two halves:

* a contract test in the manner of ``test_vllm_lp_abi.py``: the vLLM
  internals the scheduler relies on exist on the installed vLLM with the
  shapes read from 0.17.0 (skipped where vLLM is not installed);
* the behaviour, on a fake scheduler with vLLM's queue semantics: research
  preempted and withheld while an interactive request is present, every
  research request treated alike in one step, nothing done without
  interactive traffic, freezes recorded for the logits processor and the
  health route.
"""

from __future__ import annotations

import enum
import inspect
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from qr_sampler.engines.vllm.freeze import FreezeWriter, read_mark
from qr_sampler.engines.vllm.scheduler import YieldingMixin, YieldingScheduler, request_is_research

if TYPE_CHECKING:
    from pathlib import Path

# ---------------------------------------------------------------------------
# Contract with the installed vLLM
# ---------------------------------------------------------------------------


class TestVllmContract:
    @pytest.fixture()
    def vllm_sched(self) -> Any:
        return pytest.importorskip("vllm.v1.core.sched.scheduler")

    def test_subclasses_the_real_scheduler(self, vllm_sched: Any) -> None:
        assert issubclass(YieldingScheduler, vllm_sched.Scheduler)

    def test_preempt_routine(self, vllm_sched: Any) -> None:
        params = list(inspect.signature(vllm_sched.Scheduler._preempt_request).parameters)
        assert params[:3] == ["self", "request", "timestamp"]
        source = inspect.getsource(vllm_sched.Scheduler._preempt_request)
        # The request goes back to the waiting queue and gives up its KV blocks.
        assert "self.waiting.prepend_request(request)" in source
        assert "kv_cache_manager.free(request)" in source

    def test_queues_and_free(self, vllm_sched: Any) -> None:
        init = inspect.getsource(vllm_sched.Scheduler.__init__)
        assert "self.running: list[Request]" in init
        assert "self.waiting = create_request_queue" in init
        assert callable(getattr(vllm_sched.Scheduler, "_free_request", None))
        from vllm.v1.core.sched.request_queue import RequestQueue

        assert callable(getattr(RequestQueue, "remove_requests", None))
        assert callable(getattr(RequestQueue, "prepend_request", None))

    def test_output_carries_preempted_ids(self, vllm_sched: Any) -> None:
        from vllm.v1.core.sched.output import SchedulerOutput

        assert "preempted_req_ids" in inspect.signature(SchedulerOutput).parameters

    def test_statuses_read_by_name(self, vllm_sched: Any) -> None:
        from vllm.v1.request import RequestStatus

        assert {"RUNNING", "PREEMPTED", "WAITING_FOR_STREAMING_REQ"} <= set(
            RequestStatus.__members__
        )

    def test_scheduler_cls_is_configurable(self, vllm_sched: Any) -> None:
        from vllm.config import SchedulerConfig

        assert "scheduler_cls" in SchedulerConfig.__dataclass_fields__


# ---------------------------------------------------------------------------
# A fake scheduler with vLLM's queue semantics
# ---------------------------------------------------------------------------


class _Status(enum.Enum):
    WAITING = 1
    WAITING_FOR_STREAMING_REQ = 2
    RUNNING = 3
    PREEMPTED = 4
    FINISHED = 5


class _Request:
    def __init__(self, request_id: str, extra_args: dict[str, Any] | None = None) -> None:
        self.request_id = request_id
        self.sampling_params = SimpleNamespace(extra_args=extra_args)
        self.status = _Status.WAITING
        self.num_output_tokens = 0

    def is_finished(self) -> bool:
        return self.status == _Status.FINISHED

    def __repr__(self) -> str:
        return self.request_id


class _Queue(list[_Request]):
    def remove_requests(self, requests: list[_Request]) -> None:
        gone = {id(r) for r in requests}
        self[:] = [r for r in self if id(r) not in gone]

    def prepend_request(self, request: _Request) -> None:
        self.insert(0, request)


class _FakeBase:
    """Admits waiting requests in queue order up to ``max_running``."""

    def __init__(self, max_running: int = 8) -> None:
        self.running: list[_Request] = []
        self.waiting = _Queue()
        self.max_running = max_running
        self.preempt_calls: list[str] = []

    def schedule(self) -> Any:
        admitted = []
        while self.waiting and len(self.running) < self.max_running:
            request = self.waiting.pop(0)
            request.status = _Status.RUNNING
            self.running.append(request)
            admitted.append(request.request_id)
        for request in self.running:
            request.num_output_tokens += 1
        return SimpleNamespace(
            preempted_req_ids=set(),
            admitted=admitted,
            scheduled=[r.request_id for r in self.running],
        )

    def _preempt_request(self, request: _Request, timestamp: float) -> None:
        assert request.status == _Status.RUNNING
        assert all(r is not request for r in self.running), "pop it from running first"
        request.status = _Status.PREEMPTED
        self.preempt_calls.append(request.request_id)
        self.waiting.prepend_request(request)

    def _free_request(self, request: _Request) -> None:
        request.status = _Status.FINISHED


class _Yielding(YieldingMixin, _FakeBase):
    """The same composition as YieldingScheduler, over the fake base."""

    def __init__(self, writer: FreezeWriter, max_running: int = 8) -> None:
        _FakeBase.__init__(self, max_running)
        self._yield_init(writer)

    def schedule(self) -> Any:
        return self._yielding_schedule(super().schedule)

    def _free_request(self, request: _Request) -> None:
        super()._free_request(request)
        self._forget(request)


def _research(rid: str, **extra: Any) -> _Request:
    return _Request(rid, {"qr_request_class": "research", "qr_request_id": rid, **extra})


def _interactive(rid: str, cls: str | None = "interactive") -> _Request:
    return _Request(rid, {"qr_request_class": cls} if cls is not None else None)


@pytest.fixture()
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("QR_SAMPLER_FREEZE_FILE", str(tmp_path / "freeze.json"))
    return tmp_path / "freeze"


def _scheduler(registry: Path, max_running: int = 8) -> _Yielding:
    return _Yielding(FreezeWriter(registry), max_running)


def _status(registry: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((registry.parent / "freeze.json").read_text(encoding="utf-8"))
    return data


class TestClass:
    @pytest.mark.parametrize(
        ("extra", "research"),
        [
            ({"qr_request_class": "research"}, True),
            ({"qr_request_class": "interactive"}, False),
            ({}, False),
            (None, False),
            ({"qr_request_class": "RESEARCH"}, False),
        ],
    )
    def test_only_research_is_research(self, extra: dict[str, Any] | None, research: bool) -> None:
        assert request_is_research(_Request("r", extra)) is research


class TestNoInteractiveTraffic:
    def test_research_runs_as_today(self, registry: Path) -> None:
        sched = _scheduler(registry)
        for rid in ("a", "b", "c"):
            sched.waiting.append(_research(rid))
        out = sched.schedule()
        assert out.admitted == ["a", "b", "c"]
        assert out.preempted_req_ids == set()
        out = sched.schedule()
        assert out.scheduled == ["a", "b", "c"]
        assert sched.preempt_calls == []
        assert _status(registry) == {
            "interactive_active": False,
            "research_frozen": 0,
            "updated_at": _status(registry)["updated_at"],
        }

    def test_interactive_alone_runs_as_today(self, registry: Path) -> None:
        sched = _scheduler(registry)
        sched.waiting.append(_interactive("i"))
        out = sched.schedule()
        assert out.admitted == ["i"]
        assert out.preempted_req_ids == set()
        assert sched.preempt_calls == []

    def test_unchanged_state_is_not_rewritten(self, registry: Path) -> None:
        sched = _scheduler(registry)
        sched.waiting.append(_research("a"))
        sched.schedule()
        status_file = registry.parent / "freeze.json"
        status_file.unlink()
        sched.schedule()
        assert not status_file.exists()


class TestFreeze:
    def test_running_research_is_preempted_and_withheld(self, registry: Path) -> None:
        sched = _scheduler(registry)
        sched.waiting.extend([_research("a"), _research("b")])
        sched.schedule()
        sched.waiting.extend([_interactive("i"), _research("new")])

        out = sched.schedule()

        assert sorted(sched.preempt_calls) == ["a", "b"]
        assert out.preempted_req_ids == {"a", "b"}
        assert out.admitted == ["i"]
        assert [r.request_id for r in sched.running] == ["i"]
        # Back in the waiting queue, in their running order, ahead of the new one.
        assert [r.request_id for r in sched.waiting] == ["a", "b", "new"]
        assert sched.research_frozen == 3
        assert sched.interactive_active is True
        status = _status(registry)
        assert status["interactive_active"] is True
        assert status["research_frozen"] == 3

    def test_held_while_the_interactive_request_runs(self, registry: Path) -> None:
        sched = _scheduler(registry)
        sched.waiting.append(_research("a"))
        sched.schedule()
        sched.waiting.append(_interactive("i"))
        sched.schedule()
        for _ in range(3):
            out = sched.schedule()
            assert out.scheduled == ["i"]
            assert out.admitted == []
            assert out.preempted_req_ids == set()
        assert sched.preempt_calls == ["a"]

    def test_let_back_in_when_the_interactive_request_finishes(self, registry: Path) -> None:
        sched = _scheduler(registry)
        sched.waiting.append(_research("a"))
        sched.schedule()
        interactive = _interactive("i")
        sched.waiting.append(interactive)
        sched.schedule()

        sched.running.remove(interactive)
        sched._free_request(interactive)
        out = sched.schedule()

        assert out.admitted == ["a"]
        assert sched.research_frozen == 0
        assert _status(registry)["interactive_active"] is False
        mark = read_mark("a", registry)
        assert mark is not None and mark.thawed_at is not None

    def test_every_research_request_alike_in_one_step(self, registry: Path) -> None:
        """Whatever the arm, source or card, all are frozen in the same step."""
        sched = _scheduler(registry)
        sched.waiting.extend(
            [
                _research(
                    "q", qr_entropy_source_type="quantum_grpc", qr_entropy_card="dragonfly-0"
                ),
                _research("p", qr_entropy_source_type="qbert_prng_uniform", qr_seed=7),
                _research("s", qr_entropy_source_type="seeded_prng", qr_seed=9),
                _Request("noid", {"qr_request_class": "research"}),
            ]
        )
        sched.schedule()
        sched.waiting.append(_interactive("i"))
        out = sched.schedule()
        assert out.preempted_req_ids == {"q", "p", "s", "noid"}
        assert [r.request_id for r in sched.running] == ["i"]

    def test_a_request_without_a_class_is_interactive(self, registry: Path) -> None:
        sched = _scheduler(registry)
        sched.waiting.append(_research("a"))
        sched.schedule()
        sched.waiting.append(_interactive("old-client", cls=None))
        out = sched.schedule()
        assert out.preempted_req_ids == {"a"}

    def test_an_idle_streaming_request_holds_nothing(self, registry: Path) -> None:
        sched = _scheduler(registry)
        sched.waiting.append(_research("a"))
        sched.schedule()
        idle = _interactive("stream")
        idle.status = _Status.WAITING_FOR_STREAMING_REQ
        sched.waiting.append(idle)
        out = sched.schedule()
        assert out.preempted_req_ids == set()
        assert sched.preempt_calls == []

    def test_waiting_research_is_withheld_even_with_no_running_research(
        self, registry: Path
    ) -> None:
        sched = _scheduler(registry)
        sched.waiting.extend([_interactive("i"), _research("r")])
        out = sched.schedule()
        assert out.admitted == ["i"]
        assert [r.request_id for r in sched.waiting] == ["r"]
        assert sched.preempt_calls == []


class TestRecords:
    def test_freeze_is_recorded_under_the_request_id(self, registry: Path) -> None:
        sched = _scheduler(registry)
        sched.waiting.append(_research("sample/1"))
        sched.schedule()
        sched.schedule()
        sched.waiting.append(_interactive("i"))
        sched.schedule()
        mark = read_mark("sample/1", registry)
        assert mark is not None
        assert mark.count == 1
        assert mark.token_index == 2
        assert mark.thawed_at is None

    def test_a_second_freeze_counts_up(self, registry: Path) -> None:
        sched = _scheduler(registry)
        sched.waiting.append(_research("r"))
        sched.schedule()
        for n in ("i1", "i2"):
            interactive = _interactive(n)
            sched.waiting.append(interactive)
            sched.schedule()
            sched.running.remove(interactive)
            sched._free_request(interactive)
            sched.schedule()
        mark = read_mark("r", registry)
        assert mark is not None and mark.count == 2

    def test_record_deleted_when_the_request_finishes(self, registry: Path) -> None:
        sched = _scheduler(registry)
        request = _research("r")
        sched.waiting.append(request)
        sched.schedule()
        sched.waiting.append(_interactive("i"))
        sched.schedule()
        assert read_mark("r", registry) is not None
        # Aborted while frozen.
        sched.waiting.remove_requests([request])
        sched._free_request(request)
        assert read_mark("r", registry) is None

    def test_no_record_without_a_request_id(self, registry: Path) -> None:
        sched = _scheduler(registry)
        sched.waiting.append(_Request("noid", {"qr_request_class": "research"}))
        sched.schedule()
        sched.waiting.append(_interactive("i"))
        out = sched.schedule()
        assert out.preempted_req_ids == {"noid"}
        assert list(registry.glob("*.json")) == []

    def test_stale_records_cleared_at_start(self, registry: Path) -> None:
        writer = FreezeWriter(registry)
        writer.frozen("old", 3)
        assert read_mark("old", registry) is not None
        FreezeWriter(registry)
        assert read_mark("old", registry) is None
