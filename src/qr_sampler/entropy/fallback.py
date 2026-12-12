"""Fallback entropy source — composition wrapper with transparent failover.

``FallbackEntropySource`` wraps a *primary* and a *fallback* source. When the
primary raises :class:`~qr_sampler.exceptions.EntropyUnavailableError`, the
wrapper transparently delegates to the fallback. **All other exceptions
propagate unchanged** — this is deliberate: only entropy-unavailability is a
recoverable condition.

Operator-visible logging
------------------------
A fallback emits a structured ``entropy.degraded`` warning plus a louder
human-readable ``entropy.degraded.alert``, BOTH rate-limited together to the
first fallback of a degraded window and at most once per minute thereafter.
This throttle is load-bearing: a sustained primary outage produces one entropy
fetch *per token*, so the previous unconditional warn-per-fallback emitted
hundreds of identical lines per request and drowned ``modal app logs``. The
running fallback count rides on every emitted record (and the status file +
``/health/entropy`` carry the exact live count) so nothing is lost.

The transition back from fallback->primary also emits a structured
``entropy.recovered`` event so the operator sees the all-clear in the
same log stream.

iter-49 defensive audit (2026-05-25)
------------------------------------
The "fallback NEVER aborts the completion" contract that the qr-llm-chat
iter-49 regenerate-banner depends on holds in this implementation:

* ``get_random_bytes`` ONLY catches :class:`EntropyUnavailableError` from
  the primary. On catch, the fallback (typically ``SystemEntropySource``,
  which wraps ``os.urandom``) is called unconditionally.
* ``os.urandom`` does not raise in practice on Linux containers; the only
  realistic raise path is a catastrophic fallback failure, in which case
  the wrapper re-raises ``EntropyUnavailableError`` — that propagates to
  vLLM and would fail the completion. This is the documented contract
  (see ``get_random_bytes`` docstring), but it has not been observed in
  any deploy to date.
* No "circuit breaker open" / "max fallback exhausted" path exists; the
  wrapper degrades on every fetch independently and recovers on the
  first successful primary call.

Conclusion: the iter-49 banner only ever needs to surface a soft warning
(QRNG was degraded), never an error.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from qr_sampler.entropy.base import (
    EMPTY_BYTE_META,
    PLAIN_CONTEXT,
    ByteMeta,
    DrawContext,
    DrawMeta,
    EntropySource,
)
from qr_sampler.exceptions import EntropyUnavailableError
from qr_sampler.telemetry.status_file import write_entropy_status

logger = logging.getLogger("qr_sampler")

# Minimum seconds between consecutive ``entropy.degraded.alert`` log records.
# 60s strikes the balance described in the module docstring: loud enough that
# an operator paging on it sees it within a minute, quiet enough that a hot
# inference loop (one fetch per token) does not generate one alert per token.
_ALERT_THROTTLE_S: float = 60.0

# Minimum seconds between non-transition status-file refreshes. Transitions
# (ok→degraded, degraded→ok) always write immediately; mid-outage count
# refreshes are throttled so a hot sampling loop costs at most one tmpfs
# write per second instead of one per token. The /health/entropy banner
# compare only needs "did the count grow across this multi-second request",
# so 1 s of staleness is invisible to it.
_STATUS_REFRESH_MIN_INTERVAL_S: float = 1.0


class FallbackEntropySource(EntropySource):
    """Composition wrapper: tries primary, falls back on ``EntropyUnavailableError``.

    Only catches ``EntropyUnavailableError``. All other exceptions propagate.
    Reports which source was actually used via :attr:`last_source_used`.

    Args:
        primary: The preferred entropy source.
        fallback: The source to use when the primary is unavailable.
    """

    def __init__(self, primary: EntropySource, fallback: EntropySource) -> None:
        self._primary = primary
        self._fallback = fallback
        # Conditioning is applied by the PRIMARY's entropy server; a token
        # the fallback serves is unconditioned and recorded as fallback.
        self.supports_conditioning = bool(getattr(primary, "supports_conditioning", False))
        self._last_source_used: str = primary.name
        # Per-thread view of "who served MY last fetch". The engine
        # adapter samples batch rows on concurrent worker threads (perf
        # tranche 2026-07); the pipeline reads ``last_source_used``
        # immediately after its own fetch to label the token record, so a
        # process-global field would let thread A's fallback mislabel
        # thread B's healthy primary fetch. The global field above remains
        # the health-check / status-file view.
        self._tls_last_source = threading.local()
        # Degradation telemetry. Lazily initialised so a process that never
        # falls back keeps the deque-free fast path.
        self._fallback_count: int = 0
        self._last_alert_monotonic: float = 0.0
        self._currently_degraded: bool = False
        # Draw-path degradation, tracked SEPARATELY from the raw-byte
        # ``_currently_degraded`` above. A failed server-integrated draw
        # (``get_draw``) becomes a labelled PRNG token in the sampling
        # pipeline via a ``get_random_bytes`` fallback — and on the common
        # case where raw bytes still succeed, that fallback would otherwise
        # mark the source "recovered" and HIDE the draw outage from
        # /health/entropy (the multi-day-invisible-degrade bug, 2026-07).
        # A distinct flag, cleared only by a SUCCESSFUL draw, keeps a
        # degraded draw path visible to the status file's readers.
        self._draw_degraded: bool = False
        # iter-53: cross-process status channel for /health/entropy (see
        # ``status_file`` module docstring). OPT-IN via
        # ``enable_status_publishing()`` because the vLLM adapter builds
        # one FallbackEntropySource per pre-init pipeline (quantum_grpc
        # AND system) — only the default/quantum lane may own the file,
        # else the system-primary wrapper overwrites it with its own
        # (always-healthy) state.
        self._publish_status: bool = False
        self._last_status_write_monotonic: float = 0.0
        # What the primary's entropy server said of itself when the status
        # was last published: (api_level, version). The server is known only
        # after its first answer, which is no state transition, so a change
        # here is published too (:meth:`_server_identity`).
        self._published_server: tuple[int, str] = (0, "")

    @property
    def name(self) -> str:
        """Return a compound name: ``'<primary>+<fallback>'``."""
        return f"{self._primary.name}+{self._fallback.name}"

    @property
    def is_available(self) -> bool:
        """Returns ``True`` if either the primary or fallback is available."""
        return self._primary.is_available or self._fallback.is_available

    @property
    def primary_name(self) -> str:
        """Name of the primary entropy source."""
        return self._primary.name

    @property
    def last_source_used(self) -> str:
        """Name of the source that provided bytes on the last call.

        Thread-aware: a thread that has fetched through this wrapper sees
        the source that served ITS most recent fetch (correct per-token
        labelling under the adapter's parallel row sampling); threads that
        never fetched (health checks, status readers) see the most recent
        process-wide value.
        """
        last: str | None = getattr(self._tls_last_source, "name", None)
        return last if last is not None else self._last_source_used

    @property
    def fallback_count(self) -> int:
        """Total number of fallbacks since process start. Test introspection."""
        return self._fallback_count

    @property
    def currently_degraded(self) -> bool:
        """True while EITHER the raw-byte path or the server-integrated
        draw path is currently falling back off the quantum primary.

        Each path flips back to False on its own first successful primary
        fetch (the ``entropy.recovered`` transition).
        """
        return self._currently_degraded or self._draw_degraded

    def get_random_bytes(self, n: int, **kwargs: Any) -> bytes:
        """Fetch bytes from the primary source, falling back if unavailable.

        Extra keywords (``conditioning=``) go to the PRIMARY only: they ask
        an entropy server to transform its raw bytes, which has no meaning
        for the local fallback source.

        Only ``EntropyUnavailableError`` triggers fallback. All other
        exceptions propagate to the caller unchanged.

        Args:
            n: Number of random bytes to generate.

        Returns:
            Exactly *n* bytes from the primary or fallback source.

        Raises:
            EntropyUnavailableError: If **both** primary and fallback fail.
        """
        return self._fetch_via(n, lambda: self._primary.get_random_bytes(n, **kwargs))

    def prefetch(self, n: int, nonce: int | None = None, **kwargs: Any) -> Any | None:
        """Delegate prefetch to the primary source.

        Never raises: a primary without async support (or one that fails
        to dispatch) yields ``None``, and the redeem path then takes the
        ordinary synchronous fetch-with-fallback route.
        """
        try:
            return self._primary.prefetch(n, nonce, **kwargs)
        except Exception:
            return None

    def get_random_bytes_with_ticket(self, n: int, ticket: Any | None, **kwargs: Any) -> bytes:
        """Redeem a prefetch ticket with identical failover semantics.

        The primary's redeem already degrades internally (failed ticket →
        primary serial retry); only when the primary is *truly* unavailable
        does ``EntropyUnavailableError`` surface here and engage the
        fallback source — with exactly the same degradation telemetry,
        status-file writes, and recovery transitions as the serial path.
        """
        if ticket is None:
            return self.get_random_bytes(n, **kwargs)
        return self._fetch_via(
            n, lambda: self._primary.get_random_bytes_with_ticket(n, ticket, **kwargs)
        )

    def get_bytes(
        self, n: int, ctx: DrawContext = PLAIN_CONTEXT, ticket: Any | None = None
    ) -> tuple[bytes, ByteMeta]:
        """Fetch for the draw *ctx* describes from the primary, falling back.

        The draw context goes to the PRIMARY only. A primary that cannot
        honour or confirm it (a seed, a card pin, a reference, conditioning)
        raises :class:`EntropyUnavailableError`, and the fallback source
        serves plain bytes with an empty :class:`ByteMeta`: the token is a
        labelled fallback, exactly as for an unreachable primary.
        """
        box: list[ByteMeta] = []

        def fetch() -> bytes:
            data, meta = self._primary.get_bytes(n, ctx, ticket)
            box.append(meta)
            return data

        data = self._fetch_via(n, fetch)
        return data, (box[0] if box else EMPTY_BYTE_META)

    def prefetch_bytes(
        self, n: int, nonce: int | None = None, ctx: DrawContext = PLAIN_CONTEXT
    ) -> Any | None:
        """Delegate to the primary source. Never raises."""
        try:
            return self._primary.prefetch_bytes(n, nonce, ctx)
        except Exception:
            return None

    def release_reply(self, ctx: DrawContext) -> bool:
        """Delegate to the primary source (the one with a server). Never raises."""
        try:
            return self._primary.release_reply(ctx)
        except Exception:
            return False

    def get_draw(
        self, block_bytes: int, source_id: str, ticket: Any | None = None
    ) -> tuple[float, DrawMeta]:
        """Delegate a server-integrated draw to the PRIMARY, recording
        draw-path degradation for the cross-process status file.

        Local fallback sources cannot draw — there is no server to
        integrate for them — so a primary draw failure still raises
        ``EntropyUnavailableError`` upward; the sampling pipeline turns
        that into a labelled PRNG token via ``get_random_bytes``. But we
        FIRST record the outage here: bump ``fallback_count`` and set the
        draw-degraded flag, then publish, so /health/entropy (hence owui's
        no-silent-PRNG banner and qthought's entropy badge) reflect that
        draws fell back. The pipeline's subsequent raw-byte fetch no longer
        masks it — that clears only the raw ``_currently_degraded``, never
        ``_draw_degraded``, which is cleared solely by a successful draw.
        """
        try:
            result = self._primary.get_draw(block_bytes, source_id, ticket)
        except EntropyUnavailableError as exc:
            self._fallback_count += 1
            first_fallback = not self._draw_degraded
            self._draw_degraded = True
            # Emit ONE degraded warning at the onset of a draw outage (not
            # per-token — a sustained outage fires one fallback per token).
            # We deliberately do NOT call ``_log_degraded`` here: that helper
            # owns the RAW-byte ``_currently_degraded`` flag, which the draw
            # path must not touch (they recover independently).
            if first_fallback:
                logger.warning(
                    "entropy.degraded: server-integrated draws from %r are "
                    "unavailable (err=%r); token sampling falls back to a "
                    "labelled PRNG draw until quantum draws recover",
                    self._primary.name,
                    str(exc),
                    extra={
                        "event": "entropy.degraded",
                        "primary": self._primary.name,
                        "fallback": self._fallback.name,
                        "total_fallbacks": self._fallback_count,
                        "path": "draw",
                    },
                )
            self._write_status(force=first_fallback)
            raise
        if self._draw_degraded:
            logger.warning(
                "entropy.recovered: server-integrated draws from %r are "
                "healthy again after %d fallback(s); resuming quantum draws",
                self._primary.name,
                self._fallback_count,
                extra={
                    "event": "entropy.recovered",
                    "primary": self._primary.name,
                    "fallback": self._fallback.name,
                    "total_fallbacks": self._fallback_count,
                },
            )
            self._draw_degraded = False
            self._write_status(force=True)
        return result

    def prefetch_draw(
        self, block_bytes: int, source_id: str, nonce: int | None = None
    ) -> Any | None:
        """Delegate draw prefetch to the primary source. Never raises."""
        try:
            return self._primary.prefetch_draw(block_bytes, source_id, nonce)
        except Exception:
            return None

    def _fetch_via(self, n: int, fetch_fn: Any) -> bytes:
        """Shared primary-then-fallback flow for serial and ticket fetches."""
        try:
            data: bytes = fetch_fn()
            recovered = self._currently_degraded
            if recovered:
                # Transition back to primary — emit a single all-clear event.
                logger.warning(
                    "entropy.recovered: primary source %r is healthy again "
                    "after %d fallback(s); resuming primary use",
                    self._primary.name,
                    self._fallback_count,
                    extra={
                        "event": "entropy.recovered",
                        "primary": self._primary.name,
                        "fallback": self._fallback.name,
                        "total_fallbacks": self._fallback_count,
                    },
                )
                self._currently_degraded = False
            self._last_source_used = self._primary.name
            self._tls_last_source.name = self._primary.name
            if recovered or (
                self._publish_status and self._server_identity() != self._published_server
            ):
                self._write_status(force=True)
            return data
        except EntropyUnavailableError as exc:
            self._fallback_count += 1
            first_fallback = not self._currently_degraded
            self._log_degraded(exc, n)
            data = self._fallback.get_random_bytes(n)
            self._last_source_used = self._fallback.name
            self._tls_last_source.name = self._fallback.name
            self._write_status(force=first_fallback)
            return data

    def _log_degraded(self, exc: EntropyUnavailableError, n: int) -> None:
        """Emit rate-limited structured warning + alert for a fallback.

        BOTH the structured ``entropy.degraded`` WARNING and the louder
        ``entropy.degraded.alert`` ERROR are throttled together: they fire
        (a) immediately on the FIRST fallback of a degraded window (so the
        operator sees it without waiting up to a minute) and (b) at most once
        per ``_ALERT_THROTTLE_S`` thereafter.

        Why throttle the WARNING too: a sustained primary outage produces one
        fallback PER GENERATED TOKEN, so an unconditional warn-per-fallback
        (the previous behaviour) emitted hundreds of identical
        ``entropy.degraded`` lines per request and drowned ``modal app logs``
        — the operator-flagged spam. The ``fallback_count`` carried on each
        emitted record still lets a grep recover the running total, and the
        status file + ``/health/entropy`` carry the exact live count for
        anything that needs per-request precision.
        """
        now = time.monotonic()
        first_time = not self._currently_degraded
        self._currently_degraded = True

        if not (first_time or (now - self._last_alert_monotonic) >= _ALERT_THROTTLE_S):
            return

        self._last_alert_monotonic = now

        logger.warning(
            "entropy.degraded: primary source %r unavailable (n=%d, err=%r); falling back to %r",
            self._primary.name,
            n,
            str(exc),
            self._fallback.name,
            extra={
                "event": "entropy.degraded",
                "primary": self._primary.name,
                "fallback": self._fallback.name,
                "bytes_requested": n,
                "error": str(exc),
                "fallback_count": self._fallback_count,
            },
        )

        logger.error(
            "ENTROPY DEGRADED: quantum source %r is unavailable; "
            "serving %r (urandom-class) for sampling. "
            "Total fallbacks since process start: %d. "
            "Last error: %s. Operator action: check the entropy server's "
            "health and the gRPC channel to it (qr_sampler.entropy.qgrpc "
            "logs).",
            self._primary.name,
            self._fallback.name,
            self._fallback_count,
            str(exc),
            extra={
                "event": "entropy.degraded.alert",
                "primary": self._primary.name,
                "fallback": self._fallback.name,
                "fallback_count": self._fallback_count,
                "error": str(exc),
            },
        )

    def enable_status_publishing(self) -> None:
        """Mark this wrapper as the owner of the cross-process status file.

        Called by the engine adapter on the DEFAULT pipeline's source
        only. The initial write publishes "no fallbacks yet" so the
        APIServer-side middleware can tell "EngineCore is up, all
        quantum" apart from "EngineCore not initialised yet" (file
        absent). Idempotent.
        """
        self._publish_status = True
        self._write_status(force=True)

    def _server_identity(self) -> tuple[int, str]:
        """``(api_level, version)`` of the primary's entropy server, as last heard.

        ``(0, "")`` for a primary without a server and before the first answer.
        """
        level = getattr(self._primary, "server_api_level", 0)
        version = getattr(self._primary, "server_version", "")
        return (
            level if isinstance(level, int) and not isinstance(level, bool) else 0,
            version if isinstance(version, str) else "",
        )

    def _write_status(self, *, force: bool) -> None:
        """Publish current state to the cross-process status file.

        No-op unless ``enable_status_publishing()`` was called.
        ``force=True`` on state transitions (and init) writes
        unconditionally; ``force=False`` (mid-outage count refresh) is
        throttled to one write per ``_STATUS_REFRESH_MIN_INTERVAL_S``.
        Best-effort: ``write_entropy_status`` never raises, and the
        throttle timestamp advances even on failed writes so a broken
        tmpdir costs at most one syscall per second, not one per token.
        """
        if not self._publish_status:
            return
        now = time.monotonic()
        if not force and (now - self._last_status_write_monotonic) < (
            _STATUS_REFRESH_MIN_INTERVAL_S
        ):
            return
        self._last_status_write_monotonic = now
        self._published_server = self._server_identity()
        write_entropy_status(
            {
                "primary_name": self._primary.name,
                "fallback_name": self._fallback.name,
                "last_source_used": self._last_source_used,
                "fallback_count": self._fallback_count,
                "currently_degraded": self._currently_degraded or self._draw_degraded,
                "server_api_level": self._published_server[0],
                "server_version": self._published_server[1],
            }
        )

    def close(self) -> None:
        """Close both primary and fallback sources."""
        self._primary.close()
        self._fallback.close()

    def warmup(self) -> None:
        """Forward warmup to both primary and fallback (both no-op for
        sources without a connection lifecycle).

        The primary's warmup is what matters for the QRNG case — it
        eagerly opens the gRPC channel + verifies reachability. The
        fallback's warmup is a no-op for system PRNG. Both are called
        so any future source with its own connection (e.g. a future
        secondary HTTP-based QRNG) gets the same eager treatment.
        """
        try:
            self._primary.warmup()
        except Exception as exc:
            logger.warning(
                "FallbackEntropySource: primary warmup raised (%s); "
                "fallback path will engage on first fetch",
                exc,
            )
        try:
            self._fallback.warmup()
        except Exception as exc:
            logger.warning(
                "FallbackEntropySource: fallback warmup raised (%s)",
                exc,
            )

    def health_check(self) -> dict[str, Any]:
        """Return health status for both sources.

        Returns:
            Dictionary with overall health and individual source status.
        """
        primary_health = self._primary.health_check()
        fallback_health = self._fallback.health_check()
        return {
            "source": self.name,
            "healthy": self.is_available,
            "primary": primary_health,
            "fallback": fallback_health,
            "last_source_used": self._last_source_used,
        }
