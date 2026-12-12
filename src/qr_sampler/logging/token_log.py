"""Per-request token log: one JSON line per generated token, written to disk.

A request opts in with ``qr_token_log: true`` and names its file with
``qr_request_id`` (both in ``extra_args``). The server opts in with the
``QR_TOKEN_LOG_DIR`` environment variable; without it nothing is ever written.
The file is ``<dir>/<request_id>.jsonl`` with ``/`` in the id replaced by
``__``.

The log is deliberately small. Every row carries what is needed to check that
the token is the one its uniform draw selects:

``token_index``, ``token_id``, ``timestamp_ns``, ``u_value``, ``cdf_lo``,
``cdf_hi``, ``token_rank``, ``token_prob``, ``temperature_used``,
``min_p_used``, ``num_candidates``, ``choice_entropy``, ``entropy_is_fallback``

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

The first token's row (``token_index`` 0) also carries ``entropy_source_used``
and ``top_entries``: the candidates after temperature and truncation as
``[token_id, probability]`` pairs in descending probability, cut at the
smallest set holding :data:`CANDIDATE_MASS` of the distribution. Timings,
moving averages, gate and server-draw fields stay out; they are on
:class:`~qr_sampler.logging.types.TokenSamplingRecord` for anyone who needs
them in process.

Two properties the readers rely on:

* Rows are indexed by token POSITION. vLLM samples a row and then discards it
  during partial prefill, so a position can be sampled twice; the later
  sample is the one that was emitted and it replaces the earlier row.
* A request id that is reused (a retried request) starts its file again at
  token 0.

One row is not a token: ``{"event": "freeze", "token_index": k, "frozen_ms":
n}`` records that the reply was frozen between tokens ``k - 1`` and ``k``
while interactive traffic had the engine, for ``n`` milliseconds (see
:mod:`qr_sampler.engines.vllm.freeze`). It has an ``event`` key and no
``token_id``; readers that index token rows skip it.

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
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    from qr_sampler.logging.types import TokenSamplingRecord

logger = logging.getLogger("qr_sampler")

LOG_DIR_ENV = "QR_TOKEN_LOG_DIR"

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
    if token_index == 0:
        row["entropy_source_used"] = record.entropy_source_used
        if record.top_entries is not None:
            row["top_entries"] = trim_candidates(record.top_entries)
    return row


class TokenLogWriter:
    """Writes one request's rows; later samples of a position replace earlier ones."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._offsets: list[int] = []
        self._file: Any | None = None
        self._failed = False
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Truncating here is what restarts a reused request id at token 0.
            self._file = open(path, "wb")  # noqa: SIM115 - closed in close()
        except OSError:
            self._fail("could not open")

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
        self.close()

    def write(self, token_index: int, record: TokenSamplingRecord) -> None:
        """Write the row for ``token_index``, replacing it and any later row."""
        with self._lock:
            handle = self._file
            if handle is None or token_index < 0:
                return
            try:
                if token_index < len(self._offsets):
                    handle.seek(self._offsets[token_index])
                    handle.truncate()
                    del self._offsets[token_index:]
                elif token_index > len(self._offsets):
                    # A position was skipped; the file would have a gap the
                    # readers refuse, so say so instead of writing a wrong index.
                    raise OSError(f"token {token_index} arrived after {len(self._offsets)} rows")
                self._offsets.append(handle.tell())
                line = json.dumps(sober_row(token_index, record), separators=(",", ":"))
                handle.write(line.encode("utf-8") + b"\n")
                handle.flush()
            except (OSError, ValueError, TypeError):
                self._fail(f"could not write token {token_index}")

    def write_event(self, row: dict[str, Any]) -> None:
        """Write a row that is not a token (it carries an ``event`` key).

        It goes after the rows written so far and before the next token's,
        and is not counted as a token position.
        """
        with self._lock:
            handle = self._file
            if handle is None:
                return
            try:
                line = json.dumps(row, separators=(",", ":"))
                handle.write(line.encode("utf-8") + b"\n")
                handle.flush()
            except (OSError, ValueError, TypeError):
                self._fail(f"could not write the {row.get('event')!r} row")

    def close(self) -> None:
        handle, self._file = self._file, None
        if handle is not None:
            try:
                handle.close()
            except OSError:
                logger.warning("token log %s: close failed", self.path)


__all__ = [
    "CANDIDATE_MASS",
    "LOG_DIR_ENV",
    "MAX_CANDIDATES",
    "TokenLogWriter",
    "log_path",
    "sober_row",
    "token_log_dir",
    "trim_candidates",
]
