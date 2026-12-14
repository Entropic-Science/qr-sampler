"""The registry of freezes, shared by the scheduler and the logits processor.

While an interactive request is generating, :class:`~qr_sampler.engines.vllm.
scheduler.YieldingScheduler` preempts every running research request (it is
frozen between two tokens) and lets it back in when the interactive request
has finished. vLLM tells the logits processor only that a row was removed and,
later, that it was added again; it does not say why. Without help the adapter
would drop the request's state at the removal and build a fresh one at the
re-add, which restarts a stateful temperature strategy (HVH-Drift) in the
middle of a reply, opens the token log again from token 0 and sends the
reply's ``end_of_reply`` to the entropy server, which releases its card.

The scheduler therefore records every freeze here, keyed by the request's
``qr_request_id``, and the adapter reads the record:

* at a removal: a freeze the adapter has not yet seen means the request is
  frozen, so its ``_RequestState`` is parked instead of dropped
  (:class:`ParkedReplies`);
* at the re-add: the parked state is restored, and one row
  ``{"event": "freeze", "token_index": k, "frozen_ms": ...}`` is written to
  the request's token log.

**Why a directory and not a dict.** The scheduler runs in vLLM's EngineCore
process, the logits processor in the model worker. They are the same process
only with a single-process executor; on the qr-server box (pipeline
parallelism over four cards) each worker is a process of its own. One small
JSON file per frozen request, written atomically, is the channel both sides
can see (the same pattern as :mod:`qr_sampler.telemetry.status_file`). The
directory is ``QR_FREEZE_DIR`` (unset: ``<tempdir>/qr_sampler_freeze``;
empty: disabled, so nothing is ever parked).

**Ordering.** The scheduler writes a record inside ``schedule()``, before the
step's output (which carries the preemption) reaches any worker, so a worker
that processes the removal always finds the record. A record holds a count of
the request's freezes: a removal is a freeze only when the count is above the
last one the adapter acted on, so a later preemption for want of KV cache (the
record is still there) is not mistaken for a freeze. The scheduler deletes
the record when the request is finished or aborted; a parked state whose
record has gone is closed and released (:meth:`ParkedReplies.abandoned`).

A request without a ``qr_request_id`` has no record: it is frozen all the
same, and behaves as after any preemption (its state is rebuilt on re-add).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("qr_sampler")

FREEZE_DIR_ENV = "QR_FREEZE_DIR"

#: The scheduler classes whose freezes the logits processor honours. The flag
#: names the first; the second is what it builds on an engine that schedules
#: asynchronously (:mod:`qr_sampler.engines.vllm.scheduler`).
SCHEDULER_CLASS_NAMES: frozenset[str] = frozenset({"YieldingScheduler", "YieldingAsyncScheduler"})
_DEFAULT_DIRNAME = "qr_sampler_freeze"

#: Seconds between two sweeps of the parked states for abandoned ones.
SWEEP_INTERVAL_S: float = 1.0


def freeze_dir() -> Path | None:
    """The registry directory, or ``None`` when ``QR_FREEZE_DIR`` is empty."""
    raw = os.environ.get(FREEZE_DIR_ENV)
    if raw is None:
        return Path(tempfile.gettempdir()) / _DEFAULT_DIRNAME
    raw = raw.strip()
    return Path(raw) if raw else None


def _mark_path(directory: Path, request_id: str) -> Path:
    # Hashed: a request id may hold '/', ':' and '@', which are not file names.
    return directory / f"{hashlib.sha256(request_id.encode('utf-8')).hexdigest()[:40]}.json"


@dataclass(frozen=True)
class FreezeMark:
    """One request's latest freeze, as the scheduler recorded it.

    Attributes:
        request_id: The request's ``qr_request_id``.
        count: How many times the request has been frozen (1 for the first).
        frozen_at: Wall-clock time (``time.time()``) of the latest freeze.
        token_index: Index of the first token after the freeze: the tokens
            the reply had emitted, with those of the steps still in flight.
        thawed_at: Wall-clock time the scheduler let it back in, or ``None``
            while it is still frozen.
    """

    request_id: str
    count: int
    frozen_at: float
    token_index: int
    thawed_at: float | None = None

    def frozen_ms(self, now: float | None = None) -> int:
        """Milliseconds from the freeze to the thaw (or to *now* before it)."""
        end = self.thawed_at if self.thawed_at is not None else time.time() if now is None else now
        return max(0, round((end - self.frozen_at) * 1000.0))

    def as_json(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "count": self.count,
            "frozen_at": self.frozen_at,
            "token_index": self.token_index,
            "thawed_at": self.thawed_at,
        }


def read_mark(request_id: str, directory: Path | None) -> FreezeMark | None:
    """The request's freeze record, or ``None`` (none, unreadable, disabled)."""
    if directory is None:
        return None
    try:
        data = json.loads(_mark_path(directory, request_id).read_text(encoding="utf-8"))
        thawed = data.get("thawed_at")
        mark = FreezeMark(
            request_id=str(data["request_id"]),
            count=int(data["count"]),
            frozen_at=float(data["frozen_at"]),
            token_index=int(data["token_index"]),
            thawed_at=float(thawed) if thawed is not None else None,
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None
    # A hash collision between two ids is not a freeze of this one.
    return mark if mark.request_id == request_id else None


class FreezeWriter:
    """The scheduler's side: records freezes and thaws, deletes finished ones.

    Never raises: a registry that cannot be written means the freeze still
    happens and the reply behaves as after any preemption.
    """

    def __init__(self, directory: Path | None = None, *, clear: bool = True) -> None:
        self.directory = freeze_dir() if directory is None else directory
        self._marks: dict[str, FreezeMark] = {}
        if self.directory is None:
            return
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError:
            logger.warning("freeze registry %s cannot be created", self.directory)
            self.directory = None
            return
        if clear:
            # Records left by an engine that is gone describe requests that
            # no longer exist.
            for stale in self.directory.glob("*.json"):
                with contextlib.suppress(OSError):
                    stale.unlink()

    def _write(self, mark: FreezeMark) -> None:
        if self.directory is None:
            return
        path = _mark_path(self.directory, mark.request_id)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(mark.as_json(), separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            logger.debug("freeze record %s could not be written", path)
            with contextlib.suppress(OSError):
                tmp.unlink()

    def frozen(self, request_id: str, token_index: int, now: float | None = None) -> FreezeMark:
        """Record a new freeze of *request_id* and return its record."""
        previous = self._marks.get(request_id)
        mark = FreezeMark(
            request_id=request_id,
            count=(previous.count if previous is not None else 0) + 1,
            frozen_at=time.time() if now is None else now,
            token_index=token_index,
        )
        self._marks[request_id] = mark
        self._write(mark)
        return mark

    def thawed(self, request_id: str, now: float | None = None) -> FreezeMark | None:
        """Record that *request_id* was let back in."""
        mark = self._marks.get(request_id)
        if mark is None or mark.thawed_at is not None:
            return mark
        mark = FreezeMark(
            request_id=mark.request_id,
            count=mark.count,
            frozen_at=mark.frozen_at,
            token_index=mark.token_index,
            thawed_at=time.time() if now is None else now,
        )
        self._marks[request_id] = mark
        self._write(mark)
        return mark

    def forget(self, request_id: str) -> None:
        """Delete the record of a finished or aborted request."""
        if self._marks.pop(request_id, None) is None or self.directory is None:
            return
        with contextlib.suppress(OSError):
            _mark_path(self.directory, request_id).unlink()


class ParkedReplies:
    """The logits processor's side: parked states of frozen replies.

    One per adapter, used from the engine step only (no lock).
    """

    def __init__(self, directory: Path | None = None) -> None:
        self.directory = freeze_dir() if directory is None else directory
        # Records older than this adapter belong to an engine that is gone.
        self._since = time.time()
        self._acted: dict[str, int] = {}
        self._recorded: dict[str, int] = {}
        self._parked: dict[str, tuple[Any, FreezeMark]] = {}
        self._last_sweep = 0.0

    def __len__(self) -> int:
        return len(self._parked)

    def _current(self, request_id: str) -> FreezeMark | None:
        mark = read_mark(request_id, self.directory)
        if mark is None or mark.frozen_at < self._since:
            return None
        return mark

    def freeze_at_removal(self, request_id: str) -> FreezeMark | None:
        """The freeze that removed *request_id*, or ``None`` if it was not one.

        A request whose record has gone is finished: what is remembered about
        it is dropped.
        """
        mark = self._current(request_id)
        if mark is None:
            self._acted.pop(request_id, None)
            self._recorded.pop(request_id, None)
            return None
        if mark.count <= self._acted.get(request_id, 0):
            return None
        return mark

    def park(self, request_id: str, state: Any, mark: FreezeMark) -> None:
        self._acted[request_id] = mark.count
        self._parked[request_id] = (state, mark)

    def take(self, request_id: str) -> Any | None:
        """Remove and return the parked state of *request_id*, if any."""
        entry = self._parked.pop(request_id, None)
        return entry[0] if entry is not None else None

    def freeze_to_record(self, request_id: str) -> FreezeMark | None:
        """At a re-add: the freeze not yet written to the token log, if any.

        Read again, so it carries the thaw time the scheduler wrote when it
        let the request back in.
        """
        mark = self._current(request_id)
        if mark is None or mark.count <= self._recorded.get(request_id, 0):
            return None
        self._recorded[request_id] = mark.count
        self._acted[request_id] = max(self._acted.get(request_id, 0), mark.count)
        return mark

    def abandoned(self, now: float | None = None) -> list[Any]:
        """Parked states whose request was finished while frozen (an abort).

        Checked at most once per :data:`SWEEP_INTERVAL_S`.
        """
        if not self._parked:
            return []
        now = time.monotonic() if now is None else now
        if now - self._last_sweep < SWEEP_INTERVAL_S:
            return []
        self._last_sweep = now
        gone = [rid for rid in self._parked if self._current(rid) is None]
        states = []
        for rid in gone:
            states.append(self._parked.pop(rid)[0])
            self._acted.pop(rid, None)
            self._recorded.pop(rid, None)
        return states

    def drain(self) -> list[Any]:
        """Every parked state, for the adapter's ``close()``."""
        states = [state for state, _ in self._parked.values()]
        self._parked.clear()
        return states


__all__ = [
    "FREEZE_DIR_ENV",
    "SCHEDULER_CLASS_NAMES",
    "FreezeMark",
    "FreezeWriter",
    "ParkedReplies",
    "freeze_dir",
    "read_mark",
]
