"""The YieldingScheduler: research requests yield to interactive ones.

Two halves:

* a contract test in the manner of ``test_vllm_lp_abi.py``: the vLLM
  internals the scheduler relies on exist on the installed vLLM with the
  shapes read from 0.24.0 (skipped where vLLM is not installed; the same
  scheduler driven through real vLLM is in ``test_vllm_scheduler_real.py``);
* the behaviour, on a fake scheduler with vLLM's queue semantics: research
  preempted and withheld while an interactive request is present, in both
  waiting queues, every research request treated alike in one step, nothing
  done without interactive traffic, the tokens of steps in flight kept and
  waited for, freezes recorded for the logits processor and the health route.
"""

from __future__ import annotations

import enum
import functools
import heapq
import inspect
import itertools
import json
import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from qr_sampler.engines.vllm import scheduler as scheduler_module
from qr_sampler.engines.vllm.freeze import FreezeWriter, read_mark
from qr_sampler.engines.vllm.scheduler import (
    QUEUE_METHODS,
    REQUIRED_INTERNALS,
    VLLM_VERIFIED,
    WAITING_QUEUES,
    YieldingAsyncScheduler,
    YieldingMixin,
    YieldingScheduler,
    _async_scheduling,
    missing_internals,
    request_is_research,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

# ---------------------------------------------------------------------------
# Contract with the installed vLLM
# ---------------------------------------------------------------------------


class TestVllmContract:
    """What the scheduler takes from vLLM, as vLLM 0.24.0 has it.

    A failure here after a vLLM upgrade means: read the new scheduler before
    the flag stays on.
    """

    @pytest.fixture()
    def vllm_sched(self) -> Any:
        return pytest.importorskip("vllm.v1.core.sched.scheduler")

    def test_the_verified_release_line(self, vllm_sched: Any) -> None:
        import vllm

        assert vllm.__version__.startswith(f"{VLLM_VERIFIED}.")

    def test_subclasses_the_scheduler_vllm_would_use(self, vllm_sched: Any) -> None:
        from vllm.v1.core.sched.async_scheduler import AsyncScheduler

        assert issubclass(YieldingScheduler, vllm_sched.Scheduler)
        assert not issubclass(YieldingScheduler, AsyncScheduler)
        assert issubclass(YieldingAsyncScheduler, AsyncScheduler)
        assert issubclass(YieldingAsyncScheduler, YieldingScheduler)
        # AsyncScheduler's own overrides are the ones that run.
        for name in ("_update_after_schedule", "_update_request_with_output"):
            assert getattr(YieldingAsyncScheduler, name) is getattr(AsyncScheduler, name)

    def test_vllm_chooses_by_the_async_flag(self, vllm_sched: Any) -> None:
        """The choice YieldingScheduler repeats when it is built."""
        from vllm.config import SchedulerConfig
        from vllm.v1.core.sched.async_scheduler import AsyncScheduler

        chosen = {
            flag: SchedulerConfig.default_factory(async_scheduling=flag).get_scheduler_cls()
            for flag in (True, False)
        }
        assert chosen == {True: AsyncScheduler, False: vllm_sched.Scheduler}

    def test_required_internals_exist(self, vllm_sched: Any) -> None:
        for name in REQUIRED_INTERNALS:
            assert callable(getattr(vllm_sched.Scheduler, name, None)), name

    def test_schedule_takes_the_engines_argument(self, vllm_sched: Any) -> None:
        params = list(inspect.signature(vllm_sched.Scheduler.schedule).parameters)
        assert params == ["self", "throttle_prefills"]
        # The engine passes it by position; the override lets it through.
        inspect.signature(YieldingScheduler.schedule).bind(object(), False)
        inspect.signature(YieldingScheduler.schedule).bind(object(), throttle_prefills=True)

    def test_preempt_routine(self, vllm_sched: Any) -> None:
        params = list(inspect.signature(vllm_sched.Scheduler._preempt_request).parameters)
        assert params[:3] == ["self", "request", "timestamp"]
        source = inspect.getsource(vllm_sched.Scheduler._preempt_request)
        # The request gives up its KV blocks and its place among the prefills
        # in flight, starts again from token 0 and goes back to `waiting`.
        assert "self._free_request_blocks(request)" in source
        assert "self._inflight_prefills.discard(request)" in source
        assert "request.status = RequestStatus.PREEMPTED" in source
        assert "request.num_computed_tokens = 0" in source
        assert "self.waiting.prepend_request(request)" in source
        # It leaves the tokens of steps in flight alone: they are accepted
        # when they return (reset_prefix_cache, which discards them, does so
        # itself).
        assert "num_output_placeholders" not in source
        assert "async_tokens_to_discard" not in source

    def test_tokens_in_flight_of_a_preempted_request_are_accepted(self, vllm_sched: Any) -> None:
        from vllm.v1.core.sched.async_scheduler import AsyncScheduler
        from vllm.v1.request import Request

        assert "num_output_placeholders" in inspect.getsource(Request.__init__)
        update = inspect.getsource(vllm_sched.Scheduler.update_from_output)
        # A request that ends while preempted is taken out of `waiting`.
        assert "self.waiting.remove_requests(stopped_preempted_reqs)" in update
        accept = inspect.getsource(AsyncScheduler._update_request_with_output)
        assert "request.num_output_placeholders -= len(new_token_ids)" in accept
        # What the worker is told a resumed reply has emitted counts the
        # tokens in flight, which is why a frozen reply waits for them.
        resumed = inspect.getsource(vllm_sched.Scheduler._make_cached_request_data)
        assert "req.num_output_tokens + req.num_output_placeholders" in resumed

    def test_queues_and_free(self, vllm_sched: Any) -> None:
        init = inspect.getsource(vllm_sched.Scheduler.__init__)
        assert "self.running: list[Request]" in init
        for name in WAITING_QUEUES:
            assert f"self.{name} = create_request_queue(self.policy)" in init
        # No third waiting queue the freeze would not see.
        assert init.count("create_request_queue(") == len(WAITING_QUEUES)
        params = list(inspect.signature(vllm_sched.Scheduler._free_request).parameters)
        assert params[:2] == ["self", "request"]
        from vllm.v1.core.sched.request_queue import (
            FCFSRequestQueue,
            PriorityRequestQueue,
            RequestQueue,
        )

        for queue_cls in (RequestQueue, FCFSRequestQueue, PriorityRequestQueue):
            for method in QUEUE_METHODS:
                assert callable(getattr(queue_cls, method, None)), (queue_cls, method)

    def test_blocked_requests_wait_in_the_second_queue(self, vllm_sched: Any) -> None:
        source = inspect.getsource(vllm_sched.Scheduler._enqueue_waiting_request)
        assert "self.skipped_waiting.add_request(request)" in source
        assert "self.waiting.add_request(request)" in source

    def test_output_fields(self, vllm_sched: Any) -> None:
        from vllm.v1.core.sched.output import SchedulerOutput

        params = inspect.signature(SchedulerOutput).parameters
        assert {"preempted_req_ids", "total_num_scheduled_tokens"} <= set(params)

    def test_every_issued_step_returns_once_in_order(self, vllm_sched: Any) -> None:
        """What the wait for steps in flight counts on (vLLM's deferred frees do too)."""
        from vllm.v1.engine.core import EngineCore

        params = list(inspect.signature(vllm_sched.Scheduler.update_from_output).parameters)
        assert params[:2] == ["self", "scheduler_output"]
        queued = inspect.getsource(EngineCore.step_with_batch_queue)
        assert queued.count("self.scheduler.schedule(") == 1
        assert queued.count("self.scheduler.update_from_output(") == 1
        assert "batch_queue.appendleft(" in queued
        assert "batch_queue.pop()" in queued
        direct = inspect.getsource(EngineCore.step)
        assert direct.count("self.scheduler.schedule(") == 1
        assert direct.count("self.scheduler.update_from_output(") == 1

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
    WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR = 2
    WAITING_FOR_STREAMING_REQ = 3
    RUNNING = 4
    PREEMPTED = 5
    FINISHED = 6


_BLOCKED = frozenset(
    {_Status.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR, _Status.WAITING_FOR_STREAMING_REQ}
)
_arrivals = itertools.count()


class _Request:
    def __init__(
        self, request_id: str, extra_args: dict[str, Any] | None = None, priority: int = 0
    ) -> None:
        self.request_id = request_id
        self.sampling_params = SimpleNamespace(extra_args=extra_args)
        self.status = _Status.WAITING
        self.priority = priority
        self.arrival = next(_arrivals)
        self.max_tokens: int | None = None
        # Tokens returned, and tokens of steps issued and not yet returned.
        self.num_output_tokens = 0
        self.num_output_placeholders = 0

    def is_finished(self) -> bool:
        return self.status == _Status.FINISHED

    def __lt__(self, other: _Request) -> bool:
        return (self.priority, self.arrival) < (other.priority, other.arrival)

    def __repr__(self) -> str:
        return self.request_id


class _Queue(list[_Request]):
    """vLLM's FCFS queue."""

    def add_request(self, request: _Request) -> None:
        self.append(request)

    def pop_request(self) -> _Request:
        return self.pop(0)

    def remove_requests(self, requests: list[_Request]) -> None:
        gone = {id(r) for r in requests}
        self[:] = [r for r in self if id(r) not in gone]

    def prepend_request(self, request: _Request) -> None:
        self.insert(0, request)


class _PriorityQueue:
    """vLLM's priority queue: prepending is adding, the order is the requests'."""

    def __init__(self) -> None:
        self._heap: list[_Request] = []

    def add_request(self, request: _Request) -> None:
        heapq.heappush(self._heap, request)

    prepend_request = add_request

    def pop_request(self) -> _Request:
        return heapq.heappop(self._heap)

    def remove_requests(self, requests: list[_Request]) -> None:
        gone = {id(r) for r in requests}
        self._heap = [r for r in self._heap if id(r) not in gone]
        heapq.heapify(self._heap)

    def __len__(self) -> int:
        return len(self._heap)

    def __iter__(self) -> Iterator[_Request]:
        return iter(sorted(self._heap))


class _FakeBase:
    """Admits waiting requests up to ``max_running``, as vLLM's scheduler does.

    A step's tokens come back with ``update_from_output``, which may be
    called several steps after the ``schedule`` that issued them.
    """

    def __init__(self, max_running: int = 8, queue: type = _Queue) -> None:
        self.running: list[_Request] = []
        self.waiting = queue()
        self.skipped_waiting = queue()
        self.requests: dict[str, _Request] = {}
        self.max_running = max_running
        self.preempt_calls: list[str] = []
        self.schedule_args: list[bool] = []

    def add_request(self, request: _Request) -> None:
        queue = self.skipped_waiting if request.status in _BLOCKED else self.waiting
        queue.add_request(request)
        self.requests[request.request_id] = request

    def schedule(self, throttle_prefills: bool = False) -> Any:
        self.schedule_args.append(throttle_prefills)
        admitted = []
        for queue in (self.skipped_waiting, self.waiting):
            passed_over = []
            while len(queue) and len(self.running) < self.max_running:
                request = queue.pop_request()
                if request.status in _BLOCKED:
                    passed_over.append(request)
                    continue
                # vLLM's worker rebuilds a resumed reply from the tokens that
                # have returned: none may still be on its way.
                assert request.num_output_placeholders == 0, "resumed with tokens in flight"
                request.status = _Status.RUNNING
                self.running.append(request)
                admitted.append(request.request_id)
            for request in reversed(passed_over):
                queue.prepend_request(request)
        scheduled = [r.request_id for r in self.running]
        for request in self.running:
            request.num_output_placeholders += 1
        return SimpleNamespace(
            preempted_req_ids=set(),
            admitted=admitted,
            scheduled=scheduled,
            total_num_scheduled_tokens=len(scheduled),
        )

    def update_from_output(self, scheduler_output: Any) -> None:
        for rid in scheduler_output.scheduled:
            request = self.requests.get(rid)
            if request is None or request.is_finished():
                continue
            # A preempted request's token is accepted like any other.
            request.num_output_tokens += 1
            request.num_output_placeholders -= 1
            if request.max_tokens is not None and request.num_output_tokens >= request.max_tokens:
                if request.status == _Status.RUNNING:
                    self.running = [r for r in self.running if r is not request]
                else:
                    self.waiting.remove_requests([request])
                self._free_request(request)

    def _preempt_request(self, request: _Request, timestamp: float) -> None:
        assert request.status == _Status.RUNNING
        assert all(r is not request for r in self.running), "pop it from running first"
        request.status = _Status.PREEMPTED
        self.preempt_calls.append(request.request_id)
        self.waiting.prepend_request(request)

    def _free_request(self, request: _Request) -> None:
        request.status = _Status.FINISHED
        self.requests.pop(request.request_id, None)


class _Yielding(YieldingMixin, _FakeBase):
    """The same composition as YieldingScheduler, over the fake base."""

    def __init__(self, writer: FreezeWriter, max_running: int = 8, queue: type = _Queue) -> None:
        _FakeBase.__init__(self, max_running, queue)
        self._yield_init(writer)

    def schedule(self, *args: Any, **kwargs: Any) -> Any:
        return self._yielding_schedule(functools.partial(super().schedule, *args, **kwargs))

    def update_from_output(self, scheduler_output: Any) -> None:
        super().update_from_output(scheduler_output)
        self._note_returned(scheduler_output)

    def _free_request(self, request: _Request) -> None:
        super()._free_request(request)
        self._forget(request)


def _research(rid: str, priority: int = 0, **extra: Any) -> _Request:
    return _Request(rid, {"qr_request_class": "research", "qr_request_id": rid, **extra}, priority)


def _interactive(rid: str, cls: str | None = "interactive", priority: int = 0) -> _Request:
    return _Request(rid, {"qr_request_class": cls} if cls is not None else None, priority)


@pytest.fixture()
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("QR_SAMPLER_FREEZE_FILE", str(tmp_path / "freeze.json"))
    return tmp_path / "freeze"


def _scheduler(registry: Path, max_running: int = 8, queue: type = _Queue) -> _Yielding:
    return _Yielding(FreezeWriter(registry), max_running, queue)


def _add(sched: _Yielding, *requests: _Request) -> None:
    for request in requests:
        sched.add_request(request)


def _step(sched: _Yielding) -> Any:
    """One step whose tokens return before the next is issued."""
    output = sched.schedule()
    sched.update_from_output(output)
    return output


def _finish(sched: _Yielding, request: _Request) -> None:
    """The request ends or is aborted between two steps."""
    sched.running = [r for r in sched.running if r is not request]
    for queue in (sched.waiting, sched.skipped_waiting):
        queue.remove_requests([request])
    sched._free_request(request)


def _ids(requests: Any) -> list[str]:
    return [r.request_id for r in requests]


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


class TestInternals:
    def test_the_fake_has_what_the_freeze_needs(self, registry: Path) -> None:
        assert missing_internals(_scheduler(registry)) == []
        assert missing_internals(_scheduler(registry, queue=_PriorityQueue)) == []

    def test_a_scheduler_without_the_second_queue_is_refused(self, registry: Path) -> None:
        sched = _scheduler(registry)
        del sched.skipped_waiting
        assert missing_internals(sched) == ["skipped_waiting"]

    def test_every_missing_name_is_reported(self) -> None:
        bare = SimpleNamespace(running=(), waiting=[], skipped_waiting=None)
        assert missing_internals(bare) == [
            *REQUIRED_INTERNALS,
            "running",
            "waiting.remove_requests",
            "waiting.prepend_request",
            "skipped_waiting",
        ]

    @pytest.mark.parametrize("flag", [True, False, None])
    def test_the_engines_async_flag_is_read_from_its_config(self, flag: bool | None) -> None:
        config = SimpleNamespace(scheduler_config=SimpleNamespace(async_scheduling=flag))
        assert _async_scheduling((), {"vllm_config": config}) is bool(flag)
        assert _async_scheduling((config,), {}) is bool(flag)
        assert _async_scheduling((), {}) is False


class TestNoInteractiveTraffic:
    def test_research_runs_as_today(self, registry: Path) -> None:
        sched = _scheduler(registry)
        _add(sched, _research("a"), _research("b"), _research("c"))
        out = _step(sched)
        assert out.admitted == ["a", "b", "c"]
        assert out.preempted_req_ids == set()
        out = _step(sched)
        assert out.scheduled == ["a", "b", "c"]
        assert sched.preempt_calls == []
        assert _status(registry) == {
            "interactive_active": False,
            "research_frozen": 0,
            "updated_at": _status(registry)["updated_at"],
        }

    def test_interactive_alone_runs_as_today(self, registry: Path) -> None:
        sched = _scheduler(registry)
        _add(sched, _interactive("i"))
        out = _step(sched)
        assert out.admitted == ["i"]
        assert out.preempted_req_ids == set()
        assert sched.preempt_calls == []

    def test_unchanged_state_is_not_rewritten(self, registry: Path) -> None:
        sched = _scheduler(registry)
        _add(sched, _research("a"))
        _step(sched)
        status_file = registry.parent / "freeze.json"
        status_file.unlink()
        _step(sched)
        assert not status_file.exists()

    def test_the_engines_arguments_reach_vllm(self, registry: Path) -> None:
        """vLLM 0.24 calls schedule(throttle_prefills), by position."""
        sched = _scheduler(registry)
        _add(sched, _research("a"))
        sched.schedule(True)
        _add(sched, _interactive("i"))
        sched.schedule(throttle_prefills=True)
        sched.schedule()
        assert sched.schedule_args == [True, True, False]


class TestFreeze:
    def test_running_research_is_preempted_and_withheld(self, registry: Path) -> None:
        sched = _scheduler(registry)
        _add(sched, _research("a"), _research("b"))
        _step(sched)
        _add(sched, _interactive("i"), _research("new"))

        out = _step(sched)

        assert sorted(sched.preempt_calls) == ["a", "b"]
        assert out.preempted_req_ids == {"a", "b"}
        assert out.admitted == ["i"]
        assert _ids(sched.running) == ["i"]
        # Back in the waiting queue, in their running order, ahead of the new one.
        assert _ids(sched.waiting) == ["a", "b", "new"]
        assert sched.research_frozen == 3
        assert sched.interactive_active is True
        status = _status(registry)
        assert status["interactive_active"] is True
        assert status["research_frozen"] == 3

    def test_held_while_the_interactive_request_runs(self, registry: Path) -> None:
        sched = _scheduler(registry)
        _add(sched, _research("a"))
        _step(sched)
        _add(sched, _interactive("i"))
        _step(sched)
        for _ in range(3):
            out = _step(sched)
            assert out.scheduled == ["i"]
            assert out.admitted == []
            assert out.preempted_req_ids == set()
        assert sched.preempt_calls == ["a"]

    def test_let_back_in_when_the_interactive_request_finishes(self, registry: Path) -> None:
        sched = _scheduler(registry)
        _add(sched, _research("a"))
        _step(sched)
        interactive = _interactive("i")
        _add(sched, interactive)
        _step(sched)

        _finish(sched, interactive)
        out = _step(sched)

        assert out.admitted == ["a"]
        assert sched.research_frozen == 0
        assert _status(registry)["interactive_active"] is False
        mark = read_mark("a", registry)
        assert mark is not None and mark.thawed_at is not None

    def test_every_research_request_alike_in_one_step(self, registry: Path) -> None:
        """Whatever the arm, source or card, all are frozen in the same step."""
        sched = _scheduler(registry)
        _add(
            sched,
            _research("q", qr_entropy_source_type="quantum_grpc", qr_entropy_card="dragonfly-0"),
            _research("p", qr_entropy_source_type="qbert_prng_uniform", qr_seed=7),
            _research("s", qr_entropy_source_type="seeded_prng", qr_seed=9),
            _Request("noid", {"qr_request_class": "research"}),
        )
        _step(sched)
        _add(sched, _interactive("i"))
        out = _step(sched)
        assert out.preempted_req_ids == {"q", "p", "s", "noid"}
        assert _ids(sched.running) == ["i"]

    def test_a_request_without_a_class_is_interactive(self, registry: Path) -> None:
        sched = _scheduler(registry)
        _add(sched, _research("a"))
        _step(sched)
        _add(sched, _interactive("old-client", cls=None))
        out = _step(sched)
        assert out.preempted_req_ids == {"a"}

    def test_waiting_research_is_withheld_even_with_no_running_research(
        self, registry: Path
    ) -> None:
        sched = _scheduler(registry)
        _add(sched, _interactive("i"), _research("r"))
        out = _step(sched)
        assert out.admitted == ["i"]
        assert _ids(sched.waiting) == ["r"]
        assert sched.preempt_calls == []


class TestSecondWaitingQueue:
    """vLLM 0.24 keeps blocked and passed-over requests in ``skipped_waiting``."""

    def test_an_idle_streaming_request_holds_nothing(self, registry: Path) -> None:
        sched = _scheduler(registry)
        _add(sched, _research("a"))
        _step(sched)
        idle = _interactive("stream")
        idle.status = _Status.WAITING_FOR_STREAMING_REQ
        _add(sched, idle)
        assert _ids(sched.skipped_waiting) == ["stream"]
        out = _step(sched)
        assert out.preempted_req_ids == set()
        assert sched.preempt_calls == []

    def test_an_interactive_request_waiting_for_its_grammar_holds_research(
        self, registry: Path
    ) -> None:
        sched = _scheduler(registry)
        _add(sched, _research("a"))
        _step(sched)
        blocked = _interactive("tool-call")
        blocked.status = _Status.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
        _add(sched, blocked)
        assert _ids(sched.waiting) == []

        out = _step(sched)

        assert out.preempted_req_ids == {"a"}
        assert sched.interactive_active is True

    def test_research_in_the_second_queue_is_withheld_and_put_back_there(
        self, registry: Path
    ) -> None:
        sched = _scheduler(registry)
        passed_over = _research("g")
        sched.skipped_waiting.add_request(passed_over)
        sched.requests["g"] = passed_over
        interactive = _interactive("i")
        _add(sched, interactive, _research("r"))

        out = _step(sched)

        assert out.admitted == ["i"]
        assert _ids(sched.skipped_waiting) == ["g"]
        assert _ids(sched.waiting) == ["r"]
        assert sched.research_frozen == 2

        _finish(sched, interactive)
        assert _step(sched).admitted == ["g", "r"]


class TestPriorityPolicy:
    """The box runs ``--scheduling-policy priority``: prepending is adding."""

    def test_frozen_and_let_back_in_by_priority(self, registry: Path) -> None:
        sched = _scheduler(registry, queue=_PriorityQueue)
        _add(sched, _research("late", priority=2), _research("early", priority=1))
        assert _step(sched).admitted == ["early", "late"]
        interactive = _interactive("i")
        _add(sched, interactive, _research("new", priority=1))

        out = _step(sched)

        assert out.preempted_req_ids == {"early", "late"}
        assert out.admitted == ["i"]
        assert _ids(sched.waiting) == ["early", "new", "late"]

        _finish(sched, interactive)
        assert _step(sched).admitted == ["early", "new", "late"]


class TestStepsInFlight:
    """The engine issues several steps before the first returns."""

    @staticmethod
    def _frozen_with_two_steps_in_flight(registry: Path) -> tuple[_Yielding, _Request, list[Any]]:
        sched = _scheduler(registry)
        research = _research("a")
        _add(sched, research)
        in_flight = [sched.schedule(), sched.schedule()]
        _add(sched, _interactive("i"))
        freeze = sched.schedule()
        assert freeze.preempted_req_ids == {"a"}
        return sched, research, in_flight

    def test_their_tokens_are_kept(self, registry: Path) -> None:
        sched, research, in_flight = self._frozen_with_two_steps_in_flight(registry)
        assert (research.num_output_tokens, research.num_output_placeholders) == (0, 2)
        for output in in_flight:
            sched.update_from_output(output)
        assert (research.num_output_tokens, research.num_output_placeholders) == (2, 0)
        assert research.status == _Status.PREEMPTED

    def test_the_record_counts_them(self, registry: Path) -> None:
        self._frozen_with_two_steps_in_flight(registry)
        mark = read_mark("a", registry)
        # The first token after the freeze is the third.
        assert mark is not None and mark.token_index == 2

    def test_not_let_back_in_before_they_return(self, registry: Path) -> None:
        """An interactive request aborted at once must not bring the reply
        back while tokens of earlier steps are still on their way."""
        sched, research, in_flight = self._frozen_with_two_steps_in_flight(registry)
        _finish(sched, sched.running[0])

        out = sched.schedule()
        assert out.admitted == []
        assert research.status == _Status.PREEMPTED
        assert (sched.interactive_active, sched.research_frozen) == (False, 1)
        assert _status(registry)["research_frozen"] == 1

        # A step that issued nothing does not count as one of them.
        sched.update_from_output(out)
        sched.update_from_output(in_flight[0])
        assert sched.schedule().admitted == []

        sched.update_from_output(in_flight[1])
        assert sched.schedule().admitted == ["a"]
        assert sched.research_frozen == 0
        mark = read_mark("a", registry)
        assert mark is not None and mark.thawed_at is not None

    def test_research_that_was_only_waiting_does_not_wait_for_them(self, registry: Path) -> None:
        sched, _, _ = self._frozen_with_two_steps_in_flight(registry)
        _add(sched, _research("fresh"))
        _finish(sched, sched.running[0])
        assert sched.schedule().admitted == ["fresh"]

    def test_a_reply_that_ends_in_a_step_in_flight_is_forgotten(self, registry: Path) -> None:
        sched = _scheduler(registry)
        research = _research("a")
        research.max_tokens = 1
        _add(sched, research)
        last = sched.schedule()
        interactive = _interactive("i")
        _add(sched, interactive)
        sched.schedule()
        assert read_mark("a", registry) is not None

        sched.update_from_output(last)

        assert research.is_finished()
        assert read_mark("a", registry) is None
        assert _ids(sched.waiting) == []
        _finish(sched, interactive)
        out = sched.schedule()
        assert (out.admitted, sched.research_frozen) == ([], 0)

    def test_a_long_wait_is_logged_once(
        self,
        registry: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr(scheduler_module, "RETURN_WARN_S", 0.0)
        sched, _, _ = self._frozen_with_two_steps_in_flight(registry)
        _finish(sched, sched.running[0])
        with caplog.at_level(logging.WARNING, logger="qr_sampler"):
            for _ in range(3):
                sched.schedule()
        late = [r for r in caplog.records if getattr(r, "event", "") == "scheduler.return_late"]
        assert len(late) == 1


class TestRecords:
    def test_freeze_is_recorded_under_the_request_id(self, registry: Path) -> None:
        sched = _scheduler(registry)
        _add(sched, _research("sample/1"))
        _step(sched)
        _step(sched)
        _add(sched, _interactive("i"))
        _step(sched)
        mark = read_mark("sample/1", registry)
        assert mark is not None
        assert mark.count == 1
        assert mark.token_index == 2
        assert mark.thawed_at is None

    def test_a_second_freeze_counts_up(self, registry: Path) -> None:
        sched = _scheduler(registry)
        _add(sched, _research("r"))
        _step(sched)
        for n in ("i1", "i2"):
            interactive = _interactive(n)
            _add(sched, interactive)
            _step(sched)
            _finish(sched, interactive)
            _step(sched)
        mark = read_mark("r", registry)
        assert mark is not None and mark.count == 2

    def test_record_deleted_when_the_request_finishes(self, registry: Path) -> None:
        sched = _scheduler(registry)
        request = _research("r")
        _add(sched, request)
        _step(sched)
        _add(sched, _interactive("i"))
        _step(sched)
        assert read_mark("r", registry) is not None
        # Aborted while frozen.
        _finish(sched, request)
        assert read_mark("r", registry) is None

    def test_no_record_without_a_request_id(self, registry: Path) -> None:
        sched = _scheduler(registry)
        _add(sched, _Request("noid", {"qr_request_class": "research"}))
        _step(sched)
        _add(sched, _interactive("i"))
        out = _step(sched)
        assert out.preempted_req_ids == {"noid"}
        assert list(registry.glob("*.json")) == []

    def test_stale_records_cleared_at_start(self, registry: Path) -> None:
        writer = FreezeWriter(registry)
        writer.frozen("old", 3)
        assert read_mark("old", registry) is not None
        FreezeWriter(registry)
        assert read_mark("old", registry) is None
