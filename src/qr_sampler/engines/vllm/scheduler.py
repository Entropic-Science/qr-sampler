"""Interactive first: research replies are frozen between tokens.

Loaded with vLLM's scheduler flag::

    vllm serve ... --scheduler-cls qr_sampler.engines.vllm.scheduler.YieldingScheduler

Without the flag nothing here runs, so the flag is also the switch.

Every request is in one of two classes, carried by ``qr_request_class`` in
``extra_args`` (:mod:`qr_sampler.config.log_args`): ``interactive`` (a person
is waiting; also every request that names no class) and ``research``. While
any interactive request is running or waiting, :class:`YieldingScheduler`

1. preempts every running research request with the scheduler's own routine
   (``_preempt_request``: the request keeps its emitted tokens, gives up its
   KV blocks and goes back to the waiting queue), and adds its id to the
   step's ``preempted_req_ids``;
2. withholds every waiting research request from admission, so no research
   sample starts.

When no interactive request is left it does nothing, and vLLM lets the
research requests back in: it recomputes each prefix and the reply continues
at its next token. A freeze therefore falls between two tokens, every research
request is treated the same way in the same step whatever its arm, source or
card, and with no interactive traffic (or no research) the engine schedules
exactly as stock vLLM does.

Each freeze of a request that has a ``qr_request_id`` is recorded in the
registry of :mod:`qr_sampler.engines.vllm.freeze`, so that the logits
processor parks the reply's sampler state instead of rebuilding it. The state
the health route reports (``interactive_active``, ``research_frozen``) is
published through :func:`qr_sampler.telemetry.status_file.write_freeze_status`.

The class depends on vLLM internals that are not a public API: ``running``,
``waiting`` (``remove_requests``, ``prepend_request``), ``_preempt_request``,
``_free_request`` and ``SchedulerOutput.preempted_req_ids``. They were read
from vLLM 0.17.0; ``tests/test_engines/test_vllm_scheduler.py`` checks them
against the installed vLLM and skips where vLLM is not installed. Confirm the
box's vLLM version before turning the flag on.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from qr_sampler.config.log_args import is_research, request_id_of
from qr_sampler.engines.vllm.freeze import FreezeWriter
from qr_sampler.telemetry.status_file import write_freeze_status

try:
    from vllm.v1.core.sched.scheduler import Scheduler as _VLLMScheduler
except ImportError:  # pragma: no cover - exercised where vLLM is not installed
    _VLLMScheduler = object  # type: ignore[assignment,misc]

logger = logging.getLogger("qr_sampler")

#: Seconds between two writes of an unchanged freeze state while one is on.
HEARTBEAT_S: float = 5.0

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


def _num_output_tokens(request: Any) -> int:
    count = getattr(request, "num_output_tokens", None)
    if isinstance(count, int):
        return count
    return len(getattr(request, "output_token_ids", None) or [])


class YieldingMixin:
    """The freeze, over any scheduler that has vLLM's queue internals.

    Kept apart from vLLM's class so the behaviour can be tested with a fake
    scheduler where vLLM is not installed.
    """

    running: list[Any]
    waiting: Any

    def _yield_init(self, writer: FreezeWriter | None = None) -> None:
        self._freeze_writer = writer if writer is not None else FreezeWriter()
        # vLLM request id -> qr_request_id (or None) of every request frozen
        # by this scheduler and not yet let back in.
        self._frozen: dict[str, str | None] = {}
        # vLLM request id -> qr_request_id of every request with a record.
        self._recorded: dict[str, str] = {}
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

    def _note_freeze(self, request: Any, wall: float) -> None:
        rid = request.request_id
        qr_id = request_id_of(_extra_args(request))
        self._frozen[rid] = qr_id
        if qr_id is not None:
            self._freeze_writer.frozen(qr_id, _num_output_tokens(request), wall)
            self._recorded[rid] = qr_id

    def _note_thaws(self, wall: float) -> None:
        if not self._frozen:
            return
        for request in self.running:
            rid = request.request_id
            if rid in self._frozen:
                qr_id = self._frozen.pop(rid)
                if qr_id is not None:
                    self._freeze_writer.thawed(qr_id, wall)
                logger.info(
                    "research request %s let back in",
                    rid,
                    extra={"event": "scheduler.research_thawed", "request_id": rid},
                )

    def _yielding_schedule(self, schedule: Any) -> Any:
        """Run one scheduling step through *schedule* (the base ``schedule``)."""
        interactive = any(_holds_research(r) for r in self.running) or any(
            _holds_research(r) for r in self.waiting
        )
        if not interactive:
            output = schedule()
            self._note_thaws(time.time())
            self._publish(False, 0)
            return output

        wall = time.time()
        stamp = time.monotonic()
        to_freeze = [r for r in self.running if request_is_research(r)]
        to_freeze = [r for r in to_freeze if _status_name(r) == _RUNNING]
        if to_freeze:
            frozen_ids = {id(r) for r in to_freeze}
            self.running = [r for r in self.running if id(r) not in frozen_ids]
            # Reversed, so prepending puts them back in their running order.
            for request in reversed(to_freeze):
                self._preempt_request(request, stamp)  # type: ignore[attr-defined]
            for request in to_freeze:
                self._note_freeze(request, wall)
            logger.info(
                "froze %d research request(s) for interactive traffic",
                len(to_freeze),
                extra={
                    "event": "scheduler.research_frozen",
                    "request_ids": [r.request_id for r in to_freeze],
                },
            )

        held = [r for r in self.waiting if request_is_research(r)]
        if held:
            self.waiting.remove_requests(held)
        try:
            output = schedule()
        finally:
            for request in reversed(held):
                self.waiting.prepend_request(request)

        if to_freeze:
            ids = {r.request_id for r in to_freeze}
            current = getattr(output, "preempted_req_ids", None)
            output.preempted_req_ids = set(current or ()) | ids
        self._publish(True, len(held))
        return output

    def _forget(self, request: Any) -> None:
        rid = getattr(request, "request_id", None)
        if rid is None:
            return
        self._frozen.pop(rid, None)
        qr_id = self._recorded.pop(rid, None)
        if qr_id is not None:
            self._freeze_writer.forget(qr_id)


class YieldingScheduler(YieldingMixin, _VLLMScheduler):
    """vLLM's scheduler, with research requests yielding to interactive ones."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._yield_init()
        logger.info(
            "YieldingScheduler active: research requests yield to interactive ones",
            extra={"event": "scheduler.yielding_active"},
        )

    def schedule(self) -> Any:
        return self._yielding_schedule(super().schedule)

    def _free_request(self, request: Any, *args: Any, **kwargs: Any) -> Any:
        result = super()._free_request(request, *args, **kwargs)  # type: ignore[misc]
        self._forget(request)
        return result


__all__ = ["YieldingMixin", "YieldingScheduler", "request_is_research"]
