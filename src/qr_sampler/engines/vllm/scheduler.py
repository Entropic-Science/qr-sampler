"""Interactive first: research replies are frozen between tokens.

Loaded with vLLM's scheduler flag::

    vllm serve ... --scheduler-cls qr_sampler.engines.vllm.scheduler.YieldingScheduler

Without the flag nothing here runs, so the flag is also the switch. The flag
always names :class:`YieldingScheduler`: it extends the scheduler vLLM itself
would have used, ``AsyncScheduler`` when the engine schedules asynchronously
(vLLM's default) and ``Scheduler`` when it does not.

Every request is in one of two classes, carried by ``qr_request_class`` in
``extra_args`` (:mod:`qr_sampler.config.log_args`): ``interactive`` (a person
is waiting; also every request that names no class) and ``research``. While
any interactive request is running or waiting, the scheduler

1. preempts every running research request with vLLM's own routine
   (``_preempt_request``: the request keeps its emitted tokens, gives up its
   KV blocks and its place among the prefills in flight, and goes back to the
   waiting queue), and adds its id to the step's ``preempted_req_ids``;
2. withholds every waiting research request from admission, in both of
   vLLM's waiting queues, so no research sample starts.

When no interactive request is left it stops withholding, and vLLM lets the
research requests back in: it recomputes each prefix and the reply continues
at its next token. A freeze therefore falls between two tokens, every research
request is treated the same way in the same step whatever its arm, source or
card, and with no interactive traffic (or no research) the engine schedules
exactly as stock vLLM does.

**Steps in flight.** The engine issues several steps before the first one
returns (two with asynchronous scheduling, as many as there are pipeline
stages with pipeline parallelism). A reply that is frozen in step
``S`` may therefore still have tokens on their way from steps before ``S``.
vLLM accepts them when they return, exactly as after a preemption of its own,
so no sampled token is lost and the token log keeps one row per token. But a
reply that came back *before* they returned would be rebuilt from a token list
that lacks them. A frozen reply is therefore let back in only after every step
issued before its freeze has returned (:meth:`YieldingMixin._awaits_return`).
With interactive traffic this is always long past; it matters when the
interactive request is aborted at once.

Each freeze of a request that has a ``qr_request_id`` is recorded in the
registry of :mod:`qr_sampler.engines.vllm.freeze`, so that the logits
processor parks the reply's sampler state instead of rebuilding it. The state
the health route reports (``interactive_active``, ``research_frozen``) is
published through :func:`qr_sampler.telemetry.status_file.write_freeze_status`.

**Supported vLLM.** The class depends on vLLM internals that are not a public
API (:data:`REQUIRED_INTERNALS`, the queue methods, ``SchedulerOutput.
preempted_req_ids`` and ``total_num_scheduled_tokens``, and the engine calling
``update_from_output`` once per issued step, in order). They were read from
vLLM 0.24.0 (:data:`VLLM_VERIFIED`) and
``tests/test_engines/test_vllm_scheduler.py`` and
``test_vllm_scheduler_real.py`` check them against the installed vLLM (skipped
where vLLM is not installed). The scheduler refuses to start on a vLLM that
lacks one of them, and warns on any other release line: run those tests in the
engine's environment before turning the flag on.
"""

from __future__ import annotations

import functools
import logging
import time
from dataclasses import dataclass
from typing import Any

from qr_sampler.config.log_args import is_research, request_id_of
from qr_sampler.engines.vllm.freeze import FreezeWriter
from qr_sampler.telemetry.status_file import write_freeze_status

try:
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler as _VLLMAsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler as _VLLMScheduler
except ImportError:  # pragma: no cover - exercised where vLLM is not installed
    _VLLMScheduler = object  # type: ignore[assignment,misc]
    _VLLMAsyncScheduler = object  # type: ignore[assignment,misc]

logger = logging.getLogger("qr_sampler")

#: The vLLM release line whose internals the scheduler was read from and
#: tested against. Another line starts with a warning.
VLLM_VERIFIED: str = "0.24"

#: Methods of vLLM's scheduler the freeze calls or wraps.
REQUIRED_INTERNALS: tuple[str, ...] = (
    "schedule",
    "update_from_output",
    "_preempt_request",
    "_free_request",
)

#: vLLM's waiting queues: ``waiting`` (ready for admission) and
#: ``skipped_waiting`` (blocked on a grammar, a remote KV load or the next
#: chunk of a streaming input, or passed over in an earlier step).
WAITING_QUEUES: tuple[str, ...] = ("waiting", "skipped_waiting")

#: What the freeze calls on each waiting queue.
QUEUE_METHODS: tuple[str, ...] = ("remove_requests", "prepend_request", "__iter__")

#: Seconds between two writes of an unchanged freeze state while one is on.
HEARTBEAT_S: float = 5.0

#: Seconds a frozen reply may wait for the steps issued before its freeze,
#: with no interactive traffic, before the scheduler says so in the log. The
#: wait is normally a few steps.
RETURN_WARN_S: float = 30.0

# Statuses read by name, so the mixin needs no vLLM import. A request waiting
# for the next chunk of a streaming input is idle: it does not hold research.
_RUNNING = "RUNNING"
_IDLE_WAITING = frozenset({"WAITING_FOR_STREAMING_REQ"})


def _extra_args(request: Any) -> dict[str, Any] | None:
    params = getattr(request, "sampling_params", None)
    extra = getattr(params, "extra_args", None)
    return extra if isinstance(extra, dict) else None


def _status_name(request: Any) -> str:
    status = getattr(request, "status", None)
    return str(getattr(status, "name", status))


def request_is_research(request: Any) -> bool:
    """Whether a vLLM request is in the research class."""
    return is_research(_extra_args(request))


def _holds_research(request: Any) -> bool:
    """Whether an interactive request present in a queue holds research back."""
    if request_is_research(request):
        return False
    is_finished = getattr(request, "is_finished", None)
    if callable(is_finished) and is_finished():
        return False
    return _status_name(request) not in _IDLE_WAITING


def _tokens_before_freeze(request: Any) -> int:
    """Tokens of the reply that precede a freeze decided now.

    The tokens already returned plus, with asynchronous scheduling, those of
    the steps in flight (vLLM's ``num_output_placeholders``): they are sampled
    before the freeze reaches the worker. It is the index of the first token
    after the freeze.
    """
    count = getattr(request, "num_output_tokens", None)
    if not isinstance(count, int):
        count = len(getattr(request, "output_token_ids", None) or [])
    in_flight = getattr(request, "num_output_placeholders", 0)
    return count + (in_flight if isinstance(in_flight, int) else 0)


def _issues_work(scheduler_output: Any) -> bool:
    """Whether a step asks the model for anything (vLLM's own test for it)."""
    return int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0) > 0


def missing_internals(scheduler: Any) -> list[str]:
    """The vLLM internals the freeze needs that *scheduler* does not have."""
    missing = [name for name in REQUIRED_INTERNALS if not callable(getattr(scheduler, name, None))]
    if not isinstance(getattr(scheduler, "running", None), list):
        missing.append("running")
    for name in WAITING_QUEUES:
        queue = getattr(scheduler, name, None)
        if queue is None:
            missing.append(name)
            continue
        missing.extend(
            f"{name}.{method}"
            for method in QUEUE_METHODS
            if not callable(getattr(queue, method, None))
        )
    return missing


@dataclass
class _Frozen:
    """A request this scheduler froze and has not yet let back in."""

    qr_id: str | None
    #: Steps with work issued before the freeze: all of them must return.
    fence: int
    since: float


class YieldingMixin:
    """The freeze, over any scheduler that has vLLM's queue internals.

    Kept apart from vLLM's class so the behaviour can be tested with a fake
    scheduler where vLLM is not installed.
    """

    running: list[Any]
    waiting: Any
    skipped_waiting: Any

    def _yield_init(self, writer: FreezeWriter | None = None) -> None:
        self._freeze_writer = writer if writer is not None else FreezeWriter()
        # vLLM request id -> the freeze of every request frozen by this
        # scheduler and not yet let back in.
        self._frozen: dict[str, _Frozen] = {}
        # vLLM request id -> qr_request_id of every request with a record.
        self._recorded: dict[str, str] = {}
        # Steps with work: issued by schedule(), returned to
        # update_from_output(). vLLM returns them in the order it issued them.
        self._steps_issued = 0
        self._steps_returned = 0
        self._return_warned = False
        self._published: tuple[bool, int] | None = None
        self._published_at = 0.0
        self.interactive_active = False
        self.research_frozen = 0

    def _publish(self, interactive_active: bool, research_frozen: int) -> None:
        self.interactive_active = interactive_active
        self.research_frozen = research_frozen
        state = (interactive_active, research_frozen)
        now = time.monotonic()
        changed = state != self._published
        heartbeat = (interactive_active or research_frozen > 0) and (
            now - self._published_at >= HEARTBEAT_S
        )
        if changed or heartbeat:
            write_freeze_status(
                interactive_active=interactive_active, research_frozen=research_frozen
            )
            self._published = state
            self._published_at = now

    def _waiting_queues(self) -> tuple[Any, ...]:
        return tuple(getattr(self, name) for name in WAITING_QUEUES)

    def _interactive_present(self) -> bool:
        if any(_holds_research(r) for r in self.running):
            return True
        return any(_holds_research(r) for queue in self._waiting_queues() for r in queue)

    def _awaits_return(self, request: Any) -> bool:
        """Whether a frozen request still has steps in flight from before its freeze."""
        frozen = self._frozen.get(request.request_id)
        return frozen is not None and self._steps_returned < frozen.fence

    def _note_returned(self, scheduler_output: Any) -> None:
        """Count a step the engine hands back to ``update_from_output``."""
        if _issues_work(scheduler_output):
            self._steps_returned += 1

    def _freeze_running(self, wall: float) -> list[Any]:
        """Preempt every running research request; return them in running order."""
        to_freeze = [
            r for r in self.running if request_is_research(r) and _status_name(r) == _RUNNING
        ]
        if not to_freeze:
            return []
        frozen_ids = {id(r) for r in to_freeze}
        token_counts = [_tokens_before_freeze(r) for r in to_freeze]
        stamp = time.monotonic()
        # vLLM's routine expects the request to have left the running list.
        self.running = [r for r in self.running if id(r) not in frozen_ids]
        # Reversed, so prepending puts them back in their running order.
        for request in reversed(to_freeze):
            self._preempt_request(request, stamp)  # type: ignore[attr-defined]
        for request, tokens in zip(to_freeze, token_counts, strict=True):
            rid = request.request_id
            qr_id = request_id_of(_extra_args(request))
            self._frozen[rid] = _Frozen(qr_id=qr_id, fence=self._steps_issued, since=stamp)
            if qr_id is not None:
                self._freeze_writer.frozen(qr_id, tokens, wall)
                self._recorded[rid] = qr_id
        logger.info(
            "froze %d research request(s) for interactive traffic",
            len(to_freeze),
            extra={
                "event": "scheduler.research_frozen",
                "request_ids": [r.request_id for r in to_freeze],
            },
        )
        return to_freeze

    def _withhold(self, interactive: bool) -> list[tuple[Any, list[Any]]]:
        """Take out of the waiting queues what must not be admitted in this step.

        With interactive traffic that is every research request; without it,
        the frozen ones whose earlier steps have not all returned.
        """
        held: list[tuple[Any, list[Any]]] = []
        for queue in self._waiting_queues():
            requests = [
                r
                for r in queue
                if request_is_research(r) and (interactive or self._awaits_return(r))
            ]
            if requests:
                queue.remove_requests(requests)
                held.append((queue, requests))
        return held

    def _note_thaws(self, wall: float) -> None:
        if not self._frozen:
            return
        for request in self.running:
            rid = request.request_id
            frozen = self._frozen.pop(rid, None)
            if frozen is None:
                continue
            if frozen.qr_id is not None:
                self._freeze_writer.thawed(frozen.qr_id, wall)
            logger.info(
                "research request %s let back in",
                rid,
                extra={"event": "scheduler.research_thawed", "request_id": rid},
            )

    def _warn_if_return_is_late(self, interactive: bool, held: int) -> None:
        if interactive or not held:
            self._return_warned = False
            return
        if self._return_warned or not self._frozen:
            return
        waited = time.monotonic() - min(f.since for f in self._frozen.values())
        if waited >= RETURN_WARN_S:
            self._return_warned = True
            logger.warning(
                "%d frozen research request(s) wait for steps issued before their freeze "
                "(%d issued, %d returned) with no interactive traffic for %.0f s",
                held,
                self._steps_issued,
                self._steps_returned,
                waited,
                extra={"event": "scheduler.return_late", "research_frozen": held},
            )

    def _yielding_schedule(self, schedule: Any) -> Any:
        """Run one scheduling step through *schedule* (the base ``schedule``)."""
        interactive = self._interactive_present()
        if not interactive and not self._frozen:
            # No interactive traffic and nothing frozen: stock vLLM.
            output = schedule()
            self._steps_issued += int(_issues_work(output))
            self._publish(False, 0)
            return output

        wall = time.time()
        newly_frozen = self._freeze_running(wall) if interactive else []
        held = self._withhold(interactive)
        try:
            output = schedule()
        finally:
            for queue, requests in held:
                for request in reversed(requests):
                    queue.prepend_request(request)
        self._steps_issued += int(_issues_work(output))

        if newly_frozen:
            ids = {r.request_id for r in newly_frozen}
            current = getattr(output, "preempted_req_ids", None)
            output.preempted_req_ids = set(current or ()) | ids
        self._note_thaws(wall)
        num_held = sum(len(requests) for _, requests in held)
        self._warn_if_return_is_late(interactive, num_held)
        self._publish(interactive, num_held)
        return output

    def _forget(self, request: Any) -> None:
        rid = getattr(request, "request_id", None)
        if rid is None:
            return
        self._frozen.pop(rid, None)
        qr_id = self._recorded.pop(rid, None)
        if qr_id is not None:
            self._freeze_writer.forget(qr_id)


def _async_scheduling(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    """Whether the engine being built schedules asynchronously."""
    vllm_config = kwargs.get("vllm_config", args[0] if args else None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    return bool(getattr(scheduler_config, "async_scheduling", False))


def _vllm_version() -> str:
    try:
        import vllm
    except ImportError:  # pragma: no cover - the scheduler only runs inside vLLM
        return "unknown"
    return str(getattr(vllm, "__version__", "unknown"))


class YieldingScheduler(YieldingMixin, _VLLMScheduler):
    """vLLM's scheduler, with research requests yielding to interactive ones.

    The class to name in ``--scheduler-cls``. On an engine that schedules
    asynchronously, building it gives a :class:`YieldingAsyncScheduler`, as
    vLLM's own choice between ``Scheduler`` and ``AsyncScheduler`` does.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> YieldingScheduler:
        target = cls
        if cls is YieldingScheduler and _async_scheduling(args, kwargs):
            target = YieldingAsyncScheduler
        instance: YieldingScheduler = super().__new__(target)
        return instance

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        asynchronous = _async_scheduling(args, kwargs)
        if isinstance(self, YieldingAsyncScheduler) != asynchronous:
            raise RuntimeError(
                f"{type(self).__name__} does not match this engine, whose asynchronous "
                f"scheduling is {'on' if asynchronous else 'off'}: name "
                "qr_sampler.engines.vllm.scheduler.YieldingScheduler in --scheduler-cls, "
                "which picks the right base."
            )
        super().__init__(*args, **kwargs)
        self._yield_init()
        version = _vllm_version()
        missing = missing_internals(self)
        if missing:
            raise RuntimeError(
                f"YieldingScheduler cannot run on vLLM {version}: its scheduler has no "
                f"{', '.join(missing)}. It was written for vLLM {VLLM_VERIFIED}.x; remove "
                "--scheduler-cls to run without the freeze."
            )
        if not version.startswith(f"{VLLM_VERIFIED}."):
            logger.warning(
                "YieldingScheduler was verified on vLLM %s.x and this is %s: run "
                "tests/test_engines/test_vllm_scheduler*.py in this environment",
                VLLM_VERIFIED,
                version,
                extra={"event": "scheduler.unverified_vllm", "vllm_version": version},
            )
        logger.info(
            "YieldingScheduler active (%s scheduling, vLLM %s): "
            "research requests yield to interactive ones",
            "asynchronous" if asynchronous else "synchronous",
            version,
            extra={
                "event": "scheduler.yielding_active",
                "async_scheduling": asynchronous,
                "vllm_version": version,
            },
        )

    def schedule(self, *args: Any, **kwargs: Any) -> Any:
        # vLLM passes its own arguments (throttle_prefills): they go through.
        return self._yielding_schedule(functools.partial(super().schedule, *args, **kwargs))

    def update_from_output(self, scheduler_output: Any, *args: Any, **kwargs: Any) -> Any:
        result = super().update_from_output(scheduler_output, *args, **kwargs)
        self._note_returned(scheduler_output)
        return result

    def _free_request(self, request: Any, *args: Any, **kwargs: Any) -> Any:
        result = super()._free_request(request, *args, **kwargs)  # type: ignore[misc]
        self._forget(request)
        return result


class YieldingAsyncScheduler(YieldingScheduler, _VLLMAsyncScheduler):
    """The same freeze over vLLM's ``AsyncScheduler``.

    Not named in ``--scheduler-cls``: :class:`YieldingScheduler` builds it when
    the engine schedules asynchronously.
    """


__all__ = [
    "REQUIRED_INTERNALS",
    "VLLM_VERIFIED",
    "WAITING_QUEUES",
    "YieldingAsyncScheduler",
    "YieldingMixin",
    "YieldingScheduler",
    "missing_internals",
    "request_is_research",
]
