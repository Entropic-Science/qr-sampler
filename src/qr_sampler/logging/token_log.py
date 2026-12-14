"""Per-request token log: one JSON line per generated token, written to disk.

A request opts in with ``qr_token_log: true`` and names its file with
``qr_request_id`` (both in ``extra_args``). The server opts in with the
``QR_TOKEN_LOG_DIR`` environment variable; without it nothing is ever written.
The file is ``<dir>/<request_id>.jsonl`` with ``/`` in the id replaced by
``__``.

**The first line is the header**, an event row written once when the file is
created::

    {"event": "header", "log_version": 2, "sampler_version": "...",
     "entropy_source": "quantum_grpc", "request_id": "..."}

``request_id`` is the ``qr_request_id`` the file was written for, so a reader
can refuse a log that a name collision gave it from another request.
``log_version`` is :data:`TOKEN_LOG_VERSION`. It is raised when a key of a
token row is removed or changes meaning, so a reader can refuse a log it would
misread instead of storing nulls. ``sampler_version`` is the installed
qr-sampler. ``entropy_source`` is the source the request was routed to (its
resolved ``qr_entropy_source_type``): what was asked for, where
``entropy_is_fallback`` on a token row says whether that token got it.

The log is deliberately small. Every token row carries what is needed to check
that the token is the one its uniform draw selects:

``token_index``, ``token_id``, ``timestamp_ns``, ``u_value``, ``cdf_lo``,
``cdf_hi``, ``token_rank``, ``token_prob``, ``temperature_used``,
``min_p_used``, ``num_candidates``, ``choice_entropy``, ``entropy_is_fallback``

``timestamp_ns`` is the wall-clock time the token's sampling began, in
nanoseconds since the epoch.

``choice_entropy`` is the effective choice entropy ``-sum q ln q`` in nats of
the distribution the draw selected from (after temperature, min-p, top-k,
top-p and renormalisation; 0.0 with one candidate), and ``exp`` of it is the
effective number of choices. It differs from the record's
``shannon_entropy``, the entropy of the model's distribution before the
sampler acts, which the log does not carry. A fallback token has it too.

and what the draw was made of: ``sample_mean`` and ``sample_count`` (the byte
mean and the number of bytes the amplifier read; ``null`` on the server-draw
path), ``entropy_device`` (the card or control that served, as the entropy
server reported it) and ``keying`` (how a server control keyed the block:
``seed``, ``reply`` or ``nonce``). The last two are ``null`` when the server
reported nothing, and always on a fallback token.

A byte-path token that was not a fallback also carries its raw reference:
``ref_kind`` (asked), ``ref_applied`` (what drove ``u``), ``ref_mean`` and
``ref_se`` (the numbers ``u = Phi((sample_mean - ref_mean) / ref_se)`` was
computed with, so ``u`` can be recomputed from the row alone), ``z_frozen``
and ``z_sliding`` (both, whichever drove the sampling; ``null`` where the
server sent none), ``ref_fingerprint``, ``ref_window`` and ``ref_fill``. A
fallback token's row carries none of these keys.

A token whose bytes the entropy server conditioned also carries
``conditioning``: the canonical string of what was applied (for example
``aes128;00000000000000000000000000000000;88``, the mode, the key and the
discarded bits of each block). A raw token, a server-draw token and a
fallback token have no such key, so their rows keep their exact shape.

The first token's row (``token_index`` 0) also carries ``top_entries``: the
candidates after temperature and truncation as ``[token_id, probability]``
pairs in descending probability, cut at the smallest set holding
:data:`CANDIDATE_MASS` of the distribution. Timings, moving averages, gate
and server-draw fields stay out; they are on
:class:`~qr_sampler.logging.types.TokenSamplingRecord` for anyone who needs
them in process.

Properties the readers rely on:

* Rows are indexed by token POSITION. vLLM samples a row and then discards it
  during partial prefill, so a position can be sampled twice; the later
  sample is the one that was emitted and it replaces the earlier row.
* The engine also samples a step or two past the token that ends a reply and
  discards them, so a log can hold more token rows than the reply has tokens.
  The first rows, up to the reply's length, are the reply's.
* A request id that is reused (a retried request) starts its file again at
  token 0.
* A request that the engine preempts and adds again continues its file: the
  rows already written stay, and the next row is the next position.

A row with an ``event`` key is not a token and holds no position; a reader
that indexes token rows skips every such row, whatever the event. Besides the
header there are two:

* ``{"event": "freeze", "token_index": k, "frozen_ms": n}``: the reply was
  frozen between tokens ``k - 1`` and ``k`` while interactive traffic had the
  engine, for ``n`` milliseconds (written by the archived freeze, ``archive/vllm-freeze/``).
  Its sampler state was kept.
* ``{"event": "resume", "token_index": k}``: the engine took the reply out of
  its batch after token ``k - 1`` and added it again (vLLM preempts a reply
  when its KV cache runs out). The tokens and the rows are kept; the reply's
  sampler state was rebuilt, so a stateful temperature strategy starts again
  at token ``k``.

**Only what samples writes.** A writer opens its file when it is given the
first token row, not when it is made. With pipeline parallelism every worker
of the engine holds a logits processor and is told of every request, but only
one of them samples; the others' writers never receive a row and so never
touch the file. An event given to a writer waits for the next token row and is
written just before it, so it too is written by the sampling worker alone.

A write failure disables the writer for that request and is logged once. It
never raises: the caller is the engine worker, and an exception there would
take the shared engine down.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from qr_sampler.version import __version__

if TYPE_CHECKING:
    from collections.abc import Sequence

    from qr_sampler.logging.types import TokenSamplingRecord

logger = logging.getLogger("qr_sampler")

LOG_DIR_ENV = "QR_TOKEN_LOG_DIR"

#: Version of the file's layout, in the header row. Raise it when a key of a
#: token row is removed or changes meaning. History: 1 had no header, a
#: monotonic ``timestamp_ns`` and ``entropy_source_used`` on the first token's
#: row; 2 has the header, a wall-clock ``timestamp_ns`` and the source in the
#: header.
TOKEN_LOG_VERSION = 2
#: The ``event`` of the header row.
HEADER_EVENT = "header"
#: The ``event`` of the row a reply gets when the engine took it out of its
#: batch and added it again (a preemption), so its sampler state was rebuilt.
RESUME_EVENT = "resume"

#: Share of the probability mass the first token's candidate list must hold.
CANDIDATE_MASS = 0.9995
#: Hard ceiling on the candidate list, whatever the mass says.
MAX_CANDIDATES = 4096
#: Significant digits kept for the floats that are reported, not compared
#: (probabilities, temperature, min-p). The draw and its bracket stay exact.
FLOAT_DIGITS = 10


def token_log_dir() -> Path | None:
    """The directory from ``QR_TOKEN_LOG_DIR``, or ``None`` when logging is off."""
    raw = os.environ.get(LOG_DIR_ENV, "").strip()
    return Path(raw) if raw else None


def log_path(directory: Path, request_id: str) -> Path:
    """``<directory>/<request_id with '/' as '__'>.jsonl``."""
    return directory / (request_id.replace("/", "__") + ".jsonl")


def header_row(entropy_source: str | None, request_id: str | None = None) -> dict[str, Any]:
    """The first line of a token log.

    Args:
        entropy_source: The source the request was routed to (its resolved
            ``qr_entropy_source_type``), or ``None`` when the caller has none.
        request_id: The ``qr_request_id`` the log is written for, or ``None``
            when the caller has none.
    """
    return {
        "event": HEADER_EVENT,
        "log_version": TOKEN_LOG_VERSION,
        "sampler_version": __version__,
        "entropy_source": entropy_source,
        "request_id": request_id,
    }


def _num(value: float | None) -> float | None:
    return None if value is None else float(f"{float(value):.{FLOAT_DIGITS}g}")


def trim_candidates(
    entries: Sequence[tuple[int, float]],
    *,
    mass: float = CANDIDATE_MASS,
    limit: int = MAX_CANDIDATES,
) -> list[list[float | int]]:
    """The leading candidates that together hold ``mass`` of the distribution.

    ``entries`` are ``(token_id, probability)`` in descending probability.
    """
    kept: list[list[float | int]] = []
    total = 0.0
    for token_id, prob in entries:
        if len(kept) >= limit:
            break
        kept.append([int(token_id), _num(prob) or 0.0])
        total += float(prob)
        if total >= mass:
            break
    return kept


def sober_row(token_index: int, record: TokenSamplingRecord) -> dict[str, Any]:
    """The JSON object written for one token."""
    row: dict[str, Any] = {
        "token_index": token_index,
        "token_id": record.token_id,
        "timestamp_ns": record.timestamp_ns,
        # Exact, not rounded: a reader checks cdf_lo <= u_value <= cdf_hi
        # with no tolerance, and three independently rounded numbers could
        # fail that for a draw that sits next to a bracket edge.
        "u_value": float(record.u_value),
        "cdf_lo": None if record.cdf_lo is None else float(record.cdf_lo),
        "cdf_hi": None if record.cdf_hi is None else float(record.cdf_hi),
        "token_rank": record.token_rank,
        "token_prob": _num(record.token_prob),
        "temperature_used": _num(record.temperature_used),
        "min_p_used": _num(record.min_p_used),
        "num_candidates": record.num_candidates,
        "choice_entropy": _num(record.choice_entropy),
        "entropy_is_fallback": record.entropy_is_fallback,
        # Exact, not rounded: with the draw size it is what u was computed from.
        "sample_mean": (
            None
            if record.sample_mean is None or math.isnan(record.sample_mean)
            else float(record.sample_mean)
        ),
        "sample_count": record.sample_count,
        "entropy_device": record.entropy_device,
        "keying": record.keying,
    }
    if record.ref_kind is not None:
        # Absent on a fallback token and on the server-draw path.
        row["ref_kind"] = record.ref_kind
        row["ref_applied"] = record.ref_applied
        # Exact, not rounded: with sample_mean they are what u came from.
        row["ref_mean"] = None if record.ref_mean is None else float(record.ref_mean)
        row["ref_se"] = None if record.ref_se is None else float(record.ref_se)
        row["z_frozen"] = None if record.z_frozen is None else float(record.z_frozen)
        row["z_sliding"] = None if record.z_sliding is None else float(record.z_sliding)
        row["ref_fingerprint"] = record.ref_fingerprint
        row["ref_window"] = record.ref_window
        row["ref_fill"] = record.ref_fill
    if record.conditioning is not None:
        # Present only on conditioned tokens, so a raw request's rows keep
        # their exact shape.
        row["conditioning"] = record.conditioning
    if token_index == 0 and record.top_entries is not None:
        row["top_entries"] = trim_candidates(record.top_entries)
    return row


def _encode(row: dict[str, Any]) -> bytes:
    return json.dumps(row, separators=(",", ":")).encode("utf-8") + b"\n"


def _token_offsets(handle: BinaryIO) -> tuple[list[int], int]:
    """Where each token row of an existing log starts, and where its good part ends.

    Event rows are passed over. Reading stops at the first line that is not a
    complete JSON object or whose position is not the next one: everything
    from there on is dropped by the caller.
    """
    offsets: list[int] = []
    handle.seek(0)
    position = 0
    for line in handle:
        if not line.endswith(b"\n"):
            break
        try:
            row = json.loads(line)
        except ValueError:
            break
        if not isinstance(row, dict):
            break
        if "event" not in row:
            if row.get("token_index") != len(offsets):
                break
            offsets.append(position)
        position += len(line)
    return offsets, position


class TokenLogWriter:
    """Writes one request's rows; later samples of a position replace earlier ones.

    Making a writer touches nothing on disk. The file is opened by the first
    token row: a row for position 0 starts the file again with its header, a
    row for a later position continues the file that is there (a request the
    engine preempted and added again). A writer that is never given a token
    row leaves no trace, which is what keeps the workers that do not sample
    out of the file.

    Args:
        path: The request's log file.
        entropy_source: The source the request was routed to, for the header.
    """

    def __init__(
        self, path: Path, *, entropy_source: str | None = None, request_id: str | None = None
    ) -> None:
        self.path = path
        self._entropy_source = entropy_source
        self._request_id = request_id
        self._lock = threading.Lock()
        self._offsets: list[int] = []
        self._file: BinaryIO | None = None
        self._failed = False
        self._closed = False
        #: Event rows waiting for the next token row.
        self._events: list[dict[str, Any]] = []

    @property
    def rows_written(self) -> int:
        return len(self._offsets)

    def _fail(self, what: str) -> None:
        if not self._failed:
            logger.exception(
                "token log %s: %s; this request is not logged",
                self.path,
                what,
                extra={"event": "token_log.failed", "path": str(self.path)},
            )
        self._failed = True
        self._events.clear()
        self._close_file()

    def _open(self, token_index: int) -> BinaryIO:
        """Open the file for its first row from this writer.

        Raises:
            OSError: The file cannot be opened, or position ``token_index``
                does not follow the rows it holds.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if token_index == 0:
            # Truncating here is what restarts a reused request id at token 0.
            handle: BinaryIO = open(self.path, "wb")  # noqa: SIM115 - closed in close()
            self._file = handle
            handle.write(_encode(header_row(self._entropy_source, self._request_id)))
            return handle
        # The request was sampled before (by a writer that is gone: the
        # engine preempted it and added it again). Its rows stay.
        handle = open(self.path, "r+b")  # noqa: SIM115 - closed in close()
        self._file = handle
        self._offsets, end = _token_offsets(handle)
        handle.seek(end)
        handle.truncate()
        return handle

    def write(self, token_index: int, record: TokenSamplingRecord) -> None:
        """Write the row for ``token_index``, replacing it and any later row."""
        with self._lock:
            if self._failed or self._closed or token_index < 0:
                return
            try:
                handle = self._file if self._file is not None else self._open(token_index)
                if token_index < len(self._offsets):
                    handle.seek(self._offsets[token_index])
                    handle.truncate()
                    del self._offsets[token_index:]
                elif token_index > len(self._offsets):
                    # A position was skipped; the file would have a gap the
                    # readers refuse, so say so instead of writing a wrong index.
                    raise OSError(f"token {token_index} arrived after {len(self._offsets)} rows")
                for event in self._events:
                    handle.write(_encode(event))
                self._events.clear()
                self._offsets.append(handle.tell())
                handle.write(_encode(sober_row(token_index, record)))
                handle.flush()
            except (OSError, ValueError, TypeError):
                self._fail(f"could not write token {token_index}")

    def write_event(self, row: dict[str, Any]) -> None:
        """Queue a row that is not a token (it carries an ``event`` key).

        It is written just before the next token row, after the rows written
        so far, and is not counted as a token position. A writer that never
        gets another token row writes it when it is closed, if it has the
        file open; a writer that never sampled drops it.
        """
        with self._lock:
            if self._failed or self._closed:
                return
            self._events.append(dict(row))

    def _close_file(self) -> None:
        handle, self._file = self._file, None
        if handle is not None:
            try:
                handle.close()
            except OSError:
                logger.warning("token log %s: close failed", self.path)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            handle = self._file
            if handle is not None and self._events and not self._failed:
                try:
                    for event in self._events:
                        handle.write(_encode(event))
                    handle.flush()
                except (OSError, ValueError, TypeError):
                    logger.warning("token log %s: the last event rows were not written", self.path)
            self._events.clear()
            self._close_file()


__all__ = [
    "CANDIDATE_MASS",
    "HEADER_EVENT",
    "LOG_DIR_ENV",
    "MAX_CANDIDATES",
    "RESUME_EVENT",
    "TOKEN_LOG_VERSION",
    "TokenLogWriter",
    "header_row",
    "log_path",
    "sober_row",
    "token_log_dir",
    "trim_candidates",
]
