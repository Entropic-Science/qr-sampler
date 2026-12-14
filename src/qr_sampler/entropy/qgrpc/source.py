"""``QuantumGrpcSource`` — the protocol-agnostic gRPC entropy source facade.

This is the primary production entropy source. It fetches random bytes
from a remote entropy server over gRPC, composing the package's four
concerns:

- :mod:`~qr_sampler.entropy.qgrpc.channel` — background loop + channel
  lifecycle (lazy bring-up, reset, close).
- :mod:`~qr_sampler.entropy.qgrpc.transport` — wire codec + unary /
  server-streaming / bidi dispatch.
- :mod:`~qr_sampler.entropy.qgrpc.breaker` — adaptive-P99 circuit breaker.
- :mod:`~qr_sampler.entropy.qgrpc.preprobe` — bounded TCP-connect
  fast-fail probe.

All modes satisfy the post-selection just-in-time constraint: the gRPC
request for token *N* is sent only after token *N-1* has been selected.
Two request timings implement that contract:

- **Serial** (``get_random_bytes()``): request fired after the next
  token's logits are computed — the engine blocks for the full round trip.
- **Pipelined** (``prefetch()`` + ``get_random_bytes_with_ticket()``):
  request fired the instant the previous token is selected, so the round
  trip overlaps the engine's forward pass. The request carries a 63-bit
  commitment nonce (derived from the just-selected token) in the proto's
  ``sequence_id`` field; servers that echo ``sequence_id`` make the
  post-selection ordering externally verifiable with zero server changes.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

from qr_sampler.config.conditioning import RAW, Conditioning
from qr_sampler.entropy.base import (
    PLAIN_CONTEXT,
    ByteMeta,
    DrawContext,
    DrawMeta,
    EntropySource,
    require_confirmations,
)
from qr_sampler.entropy.qgrpc.breaker import AdaptiveCircuitBreaker
from qr_sampler.entropy.qgrpc.channel import GrpcChannel
from qr_sampler.entropy.qgrpc.preprobe import TcpPreprobe
from qr_sampler.entropy.qgrpc.transport import GrpcTransport, _DrawFetchReply, _FetchReply
from qr_sampler.exceptions import ConfigValidationError, EntropyUnavailableError

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from qr_sampler.config import QRSamplerConfig
    from qr_sampler.proto.purity_service_pb2 import DrawResponse

#: Reply types the shared retry/breaker orchestration can carry — both
#: expose ``elapsed_ms`` for the circuit breaker's latency window.
_ReplyT = TypeVar("_ReplyT", _FetchReply, _DrawFetchReply)

logger = logging.getLogger("qr_sampler")

# Minimum seconds between consecutive ``qrng.quota_exhausted`` log events.
# A quota storm fails once per token; one structured event per minute is
# enough for the operator while keeping the log stream readable.
_QUOTA_LOG_THROTTLE_S = 60.0


def _is_quota_exhausted(exc: BaseException | None) -> bool:
    """True when *exc* (or its cause chain) is a gRPC RESOURCE_EXHAUSTED.

    String-compares the status-code name instead of importing ``grpc`` at
    module level (the module must import cleanly without grpcio for the
    registry's lazy-availability check). Walks ``__cause__`` so wrapped
    AioRpcErrors classify correctly.
    """
    seen = 0
    while exc is not None and seen < 8:  # bounded: defensive vs cause cycles
        code = getattr(exc, "code", None)
        if callable(code):
            try:
                if getattr(code(), "name", "") == "RESOURCE_EXHAUSTED":
                    return True
            except Exception:  # classification is best-effort
                pass
        exc = exc.__cause__
        seen += 1
    return False


# gRPC status codes that mean the SERVER received the request and refused it
# (so the channel/transport is healthy) — as opposed to transport failures
# (UNAVAILABLE / DEADLINE_EXCEEDED / …) where the channel may be stale.
_SERVER_SIDE_REJECTION_CODES: frozenset[str] = frozenset(
    {
        "FAILED_PRECONDITION",
        "INVALID_ARGUMENT",
        "NOT_FOUND",
        "PERMISSION_DENIED",
        "UNAUTHENTICATED",
        "OUT_OF_RANGE",
        "ALREADY_EXISTS",
    }
)


def _status_code_name(exc: BaseException | None) -> str | None:
    """Return the gRPC status-code name from *exc* or its cause chain, if any.

    Same string-compare-not-import discipline as :func:`_is_quota_exhausted`
    (the module must import without grpcio). Walks ``__cause__`` so a wrapped
    ``AioRpcError`` still classifies.
    """
    seen = 0
    while exc is not None and seen < 8:  # bounded vs cause cycles
        code = getattr(exc, "code", None)
        if callable(code):
            try:
                name = getattr(code(), "name", "")
                if name:
                    return str(name)
            except Exception:  # classification is best-effort
                pass
        exc = exc.__cause__
        seen += 1
    return None


def _is_server_side_rejection(exc: BaseException | None) -> bool:
    """True when *exc* is a gRPC status the SERVER raised to refuse a valid
    request (channel healthy) — never a transport/stale-channel failure."""
    return _status_code_name(exc) in _SERVER_SIDE_REJECTION_CODES


class PrefetchTicket:
    """Handle for an in-flight pipelined entropy fetch.

    Returned by ``QuantumGrpcSource.prefetch()`` and redeemed by
    ``get_random_bytes_with_ticket()``. After redemption the diagnostic
    attributes (``hit``, ``wait_ms``, ``echo_verified``,
    ``server_timestamp_ns``) are populated so the sampling pipeline can
    record per-token verification + overlap telemetry.
    """

    __slots__ = (
        "ctx",
        "echo_verified",
        "future",
        "hit",
        "n",
        "nonce",
        "server_timestamp_ns",
        "t_fire_monotonic",
        "wait_ms",
    )

    def __init__(self, future: Any, nonce: int, n: int, ctx: DrawContext = PLAIN_CONTEXT) -> None:
        self.future = future
        self.nonce = nonce
        self.n = n
        #: The draw context the fetch was fired with.
        self.ctx = ctx
        self.t_fire_monotonic = time.monotonic()
        # Populated at redemption time.
        self.hit: bool | None = None
        self.wait_ms: float | None = None
        self.echo_verified: bool | None = None
        self.server_timestamp_ns: int | None = None

    def cancel(self) -> None:
        """Best-effort cancellation of the in-flight fetch."""
        with contextlib.suppress(Exception):
            self.future.cancel()


class QuantumGrpcSource(EntropySource):
    """Protocol-agnostic gRPC entropy source with configurable transport mode.

    Connects to any gRPC entropy server using configurable method paths and
    the standard protobuf wire format. All modes satisfy the just-in-time
    constraint: the gRPC request is only sent when ``get_random_bytes()`` is
    called (i.e., after logits are available). The transport mode affects
    connection management overhead, not entropy freshness.

    Args:
        config: Sampler configuration with gRPC settings.

    Raises:
        ImportError: If ``grpcio`` is not installed.
        ConfigValidationError: If streaming mode is requested but
            ``grpc_stream_method_path`` is empty.
    """

    #: Server-integrated draws are served over the same channel via the
    #: ``qr_purity.PurityService`` protocol (see ``get_draw``).
    supports_server_draw: ClassVar[bool] = True

    #: The byte methods take ``conditioning=``; the server applies it and
    #: the transport refuses bytes whose echo does not match.
    supports_conditioning = True

    def __init__(self, config: QRSamplerConfig) -> None:
        try:
            import grpc.aio  # noqa: F401 — availability check
        except ImportError as exc:
            raise ImportError(
                "grpcio is required for QuantumGrpcSource. Install it with: pip install qr-sampler"
            ) from exc

        self._address = config.grpc_server_address
        self._timeout_ms = config.grpc_timeout_ms
        self._retry_count = config.grpc_retry_count
        self._mode = config.grpc_mode
        self._method_path = config.grpc_method_path
        self._api_key = config.grpc_api_key
        self._closed = False

        # Validate streaming config upfront.
        if self._mode in ("server_streaming", "bidi_streaming") and not (
            config.grpc_stream_method_path
        ):
            raise ConfigValidationError(
                f"grpc_mode={self._mode!r} requires a non-empty grpc_stream_method_path"
            )

        # Build call metadata (empty tuple if no auth).
        metadata: tuple[tuple[str, str], ...] = ()
        if self._api_key:
            metadata = ((config.grpc_api_key_header, self._api_key),)

        self._breaker = AdaptiveCircuitBreaker(
            window_size=config.cb_window_size,
            min_timeout_ms=config.cb_min_timeout_ms,
            timeout_multiplier=config.cb_timeout_multiplier,
            max_timeout_ms=config.grpc_timeout_ms,
            recovery_window_s=config.cb_recovery_window_s,
            recovery_window_max_s=config.cb_recovery_window_max_s,
            max_consecutive_failures=config.cb_max_consecutive_failures,
        )
        self._preprobe = TcpPreprobe(self._address)
        self._channel = GrpcChannel(
            self._address,
            timeout_ms=config.grpc_timeout_ms,
            method_path=config.grpc_method_path,
            stream_method_path=config.grpc_stream_method_path,
            draw_method_path=config.grpc_draw_method_path,
            draw_stream_method_path=config.grpc_draw_stream_method_path,
        )
        self._transport = GrpcTransport(
            self._channel,
            mode=self._mode,
            metadata=metadata,
            timeout_ms_provider=self._breaker.timeout_ms,
        )

        # Quota telemetry state (see _is_quota_exhausted / _QUOTA_LOG_THROTTLE_S).
        # -inf, NOT 0.0: time.monotonic() has no defined epoch (it is seconds
        # since boot on Linux/Windows), so a 0.0 sentinel silently throttles
        # the FIRST quota log whenever the host booted less than
        # _QUOTA_LOG_THROTTLE_S ago (fresh CI runners, fresh VMs).
        self._last_quota_log_monotonic: float = float("-inf")
        # The last refusal of the server's quota, for /health/entropy; None
        # until there has been one.
        self.last_refusal: dict[str, Any] | None = None
        self._quota_max_bytes_per_request = config.qrng_max_bytes_per_request
        self._quota_max_requests_per_minute = config.qrng_max_requests_per_minute
        self._quota_max_bytes_per_day = config.qrng_max_bytes_per_day
        if config.sample_count > self._quota_max_bytes_per_request:
            logger.warning(
                "sample_count=%d exceeds the QRNG service's documented "
                "per-request limit of %d bytes — every per-token fetch will "
                "return RESOURCE_EXHAUSTED and sampling will run entirely on "
                "the fallback source. Lower QR_SAMPLE_COUNT or request a "
                "larger per-request quota.",
                config.sample_count,
                self._quota_max_bytes_per_request,
                extra={
                    "event": "qrng.sample_count_exceeds_request_cap",
                    "sample_count": config.sample_count,
                    "max_bytes_per_request": self._quota_max_bytes_per_request,
                },
            )

        # Pipelined-fetch telemetry (exposed via health_check()). Guarded
        # by a lock: the engine adapter samples batch rows on concurrent
        # worker threads, so redemptions/fires overlap.
        self._stats_lock = threading.Lock()
        self._prefetch_fired: int = 0
        self._prefetch_hits: int = 0
        self._prefetch_misses: int = 0

    def warmup(self) -> None:
        """Eagerly open the gRPC channel + verify the server is reachable.

        Called by the engine adapter once at startup so that per-token
        ``get_random_bytes()`` calls land on an already-open,
        already-verified channel — no first-fetch connect cost.

        Soft-fail: if the channel can't open or the verification fetch
        fails, log a warning and return cleanly. ``FallbackEntropySource``
        will engage on subsequent fetches and the circuit breaker /
        TCP pre-probe will keep the system serving via system PRNG
        until the QRNG backend recovers.

        Idempotent: if a previous warmup left a stale channel, the
        verification fetch surfaces the stale state and we reset the
        channel before declaring warmup complete.
        """
        try:
            self._channel.ensure()
        except Exception as exc:
            logger.warning(
                "QuantumGrpcSource.warmup: channel init failed (%s); "
                "falling back to lazy init on first fetch",
                exc,
                extra={"event": "qrng.warmup.channel_init_failed"},
            )
            return

        # Tiny verification fetch on the freshly-opened channel. Small
        # n=8 keeps the bandwidth cost negligible and the round-trip
        # short. We use a snug timeout (2x the adaptive minimum) so a
        # stale channel surfaces fast rather than blocking startup.
        try:
            self.get_random_bytes(8)
            logger.info(
                "QuantumGrpcSource.warmup: channel ready (%s)",
                self._address,
                extra={"event": "qrng.warmup.ok"},
            )
        except EntropyUnavailableError as exc:
            # First fetch failed — could be a stale channel, or a
            # genuinely unreachable backend. Reset the channel state so
            # the next fetch re-initializes cleanly, then return.
            # Fallback handles the remaining requests until QRNG recovers.
            logger.warning(
                "QuantumGrpcSource.warmup: verification fetch failed (%s); "
                "resetting channel for clean lazy re-init",
                exc,
                extra={"event": "qrng.warmup.verify_failed"},
            )
            self._reset_channel()
        except Exception as exc:
            logger.warning(
                "QuantumGrpcSource.warmup: unexpected verification error (%s)",
                exc,
                extra={"event": "qrng.warmup.verify_unexpected"},
            )
            self._reset_channel()

    def _reset_channel(self) -> None:
        """Tear down the channel + loop so the next call re-inits cleanly.

        Best-effort: errors during teardown are swallowed. Any bidi
        session is bound to the torn-down loop + call, so the transport
        forgets it too.
        """
        self._channel.reset()
        self._transport.clear_bidi()

    @property
    def name(self) -> str:
        """Return ``'quantum_grpc'``."""
        return "quantum_grpc"

    @property
    def is_available(self) -> bool:
        """Whether the source can currently provide entropy.

        Returns ``False`` if the circuit breaker is open (too many failures).
        """
        if self._closed:
            return False
        return not self._breaker.is_blocking

    def get_random_bytes(self, n: int, conditioning: Conditioning = RAW) -> bytes:
        """Fetch *n* random bytes from the gRPC entropy server.

        A non-raw *conditioning* asks the server to transform its raw read
        before serving (see :mod:`qr_sampler.config.conditioning`); the
        fetch fails as unavailable if the server does not confirm it.

        Synchronous wrapper around the async transport. Uses the background
        event loop thread to dispatch async calls.

        Args:
            n: Number of random bytes to generate.

        Returns:
            Exactly *n* bytes from the entropy server.

        Raises:
            EntropyUnavailableError: If the server is unreachable or the
                circuit breaker is open.
        """
        return self.get_bytes(n, DrawContext(conditioning=conditioning))[0]

    def get_bytes(
        self, n: int, ctx: DrawContext = PLAIN_CONTEXT, ticket: Any | None = None
    ) -> tuple[bytes, ByteMeta]:
        """Fetch *n* bytes for the draw described by *ctx*, with what came back.

        The request message carries the draw context (reply id, token index,
        seed, class, reference, card pin); the conditioning rides the call
        metadata. A *ticket* from :meth:`prefetch_bytes` is redeemed first;
        a failed ticket degrades to the serial fetch.

        Before the bytes are used, the reply must confirm what was asked
        (spec 2.4): ``keying == "seed"`` for a seed, ``device_id`` equal to
        a card pin, a non-empty ``ref_applied`` for a frozen or sliding
        reference. A missing confirmation is an
        :class:`EntropyUnavailableError` (a labelled fallback upstream); it
        does not count against the circuit breaker, since the server
        answered.

        Raises:
            EntropyUnavailableError: If the server is unreachable, the
                circuit breaker is open, or a confirmation is missing.
        """
        reply: _FetchReply | None = None
        if ticket is not None:
            reply = self._redeem_byte_ticket(ticket)
        if reply is None:
            if ctx.conditioning.is_raw and ctx.is_plain:
                reply = self._fetch_with_recovery(lambda: self._fetch_sync(n), what="entropy fetch")
            else:
                reply = self._fetch_with_recovery(
                    lambda: self._fetch_sync(n, ctx), what="entropy fetch"
                )
        require_confirmations(ctx, reply.meta, self.name)
        return reply.payload, reply.meta

    @property
    def server_api_level(self) -> int:
        """The ``api_level`` the server reported in its latest answer (0 = none)."""
        return int(self._transport.api_level)

    @property
    def server_version(self) -> str:
        """The package version the server named in its latest answer (``""`` = none)."""
        return str(self._transport.server_version)

    def release_reply(self, ctx: DrawContext) -> bool:
        """Send one ``end_of_reply`` for *ctx*'s reply, best effort.

        Only to a server that has reported ``api_level >= 2``: an older
        server would abort the stream on a zero-byte request (spec 2.4). The
        send is fired on the background loop and never awaited; a failure
        is logged at debug level and otherwise ignored.

        Returns:
            ``True`` when a release was sent.
        """
        if self._closed or not ctx.reply_id or self.server_api_level < 2:
            return False
        try:
            self._channel.ensure()
            future = self._channel.submit(self._transport.release(ctx))
        except Exception as exc:
            logger.debug("end_of_reply dispatch failed: %s", exc)
            return False

        def _done(fut: Any) -> None:
            with contextlib.suppress(Exception):
                exc = fut.exception()
                if exc is not None:
                    logger.debug("end_of_reply for %r failed: %s", ctx.reply_id, exc)

        future.add_done_callback(_done)
        return True

    def _fetch_with_recovery(self, fetch_fn: Callable[[], _ReplyT], *, what: str) -> _ReplyT:
        """Shared retry + circuit-breaker orchestration for serial fetches.

        Used by both the byte path (``get_random_bytes``) and the
        server-integrated draw path (``get_draw``) so the breaker times
        and gates draws exactly like byte fetches.

        Raises:
            EntropyUnavailableError: If the source is closed, the circuit
                breaker is open, or every attempt failed.
        """
        if self._closed:
            raise EntropyUnavailableError("QuantumGrpcSource is closed")

        # Circuit breaker check.
        if self._breaker.circuit_open:
            if self._breaker.try_half_open():
                logger.info("Circuit breaker half-open, attempting reconnection")
                # iter-53 (2026-06-09): reset the channel BEFORE the
                # half-open attempt. The dominant open-circuit cause is a
                # stale channel (the tunnel/backend restarted underneath
                # the frozen HTTP/2 state); testing recovery on the
                # suspect channel wastes the whole half-open cycle —
                # observed as a 2-cycle (~20 s, ~22 PRNG tokens) recovery
                # crawl. A reset costs one loopback reconnect (~ms) per
                # half-open, negligible against the recovery-window cadence.
                try:
                    self._reset_channel()
                except Exception as reset_exc:
                    logger.warning("half-open channel reset failed: %s", reset_exc)
            else:
                raise EntropyUnavailableError(
                    "Circuit breaker open: too many consecutive gRPC failures"
                )

        last_error: Exception | None = None
        for attempt in range(1 + self._retry_count):
            try:
                reply = fetch_fn()
                self._breaker.note_success(reply.elapsed_ms)
                self._preprobe.note_fetch_success()
                return reply
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "gRPC %s attempt %d/%d failed: %s",
                    what,
                    attempt + 1,
                    1 + self._retry_count,
                    exc,
                )

        # All retries exhausted. A quota refusal (RESOURCE_EXHAUSTED) is the
        # server answering, not failing: it says nothing about the server's
        # health, so it never counts towards opening the circuit. It is kept
        # as the last refusal, which /health/entropy reports.
        if _is_quota_exhausted(last_error):
            self.last_refusal = {
                "code": "RESOURCE_EXHAUSTED",
                "message": str(last_error),
                "at": time.time(),
            }
            raise EntropyUnavailableError(
                f"gRPC {what} refused by the server's quota: {last_error}"
            ) from last_error
        window = self._breaker.note_failure()
        if window is not None:
            logger.warning(
                "Circuit breaker opened after %d consecutive failures; "
                "next half-open in %.0fs (open #%d, backing off to max %.0fs)",
                self._breaker.consecutive_failures,
                window,
                self._breaker.circuit_open_count,
                self._breaker.recovery_window_max_s,
            )

        # iter-52d (2026-05-25): when every retry on an established
        # channel fails, the channel itself is likely stale — most
        # commonly because the tunnel/backend restarted underneath us.
        # Reset the channel so the next call re-initialises cleanly.
        # Best-effort: errors during teardown are swallowed.
        #
        # 2026-07: EXCEPT when the failure is a server-side rejection
        # (FAILED_PRECONDITION / INVALID_ARGUMENT / …). Those mean the
        # request reached the server and was refused, so the channel is
        # healthy — tearing it down and rebuilding it (a fresh thread +
        # loop + connect on the NEXT call) is pure per-token latency that
        # fixes nothing. A mis-routed draw to a non-drawable source,
        # rejected FAILED_PRECONDITION on every token, paid exactly this
        # rebuild tax; classify it and skip the reset.
        if _is_server_side_rejection(last_error):
            logger.debug(
                "gRPC %s refused server-side (%s); channel healthy, not resetting",
                what,
                _status_code_name(last_error),
            )
        else:
            try:
                self._reset_channel()
            except Exception as reset_exc:
                logger.warning("channel reset after retry-exhaust failed: %s", reset_exc)

        raise EntropyUnavailableError(
            f"gRPC {what} failed after {1 + self._retry_count} attempts: {last_error}"
        ) from last_error

    def prefetch(
        self, n: int, nonce: int | None = None, conditioning: Conditioning = RAW
    ) -> PrefetchTicket | None:
        """Fire an asynchronous entropy fetch; return a redeemable ticket.

        Called by the sampling pipeline the instant the previous token is
        selected, so the gRPC round trip overlaps the engine's next
        forward pass. The *nonce* (a 63-bit commitment derived from the
        just-selected token) rides in the request's ``sequence_id`` field;
        the server's echo binds the response to a request that could only
        exist after that selection — the post-selection ordering is
        thereby verifiable from the response stream alone.

        Never raises and never blocks on the network. Returns ``None``
        when the source is closed, the circuit breaker is open, the
        pre-probe backoff is active, or anything in the dispatch fails —
        the caller then degrades to the synchronous fetch path.

        Deliberately skips the half-open window too (checks the raw
        ``circuit_open`` flag, not the elapsed window): the dominant
        open-circuit cause is a stale channel, and only the serial path
        performs the half-open channel reset — a prefetch fired here would
        ride the suspect channel and fail anyway. The cost is one serial
        fetch per recovery cycle, after which prefetch re-engages on the
        next token.
        """
        return self.prefetch_bytes(n, nonce, DrawContext(conditioning=conditioning))

    def prefetch_bytes(
        self, n: int, nonce: int | None = None, ctx: DrawContext = PLAIN_CONTEXT
    ) -> PrefetchTicket | None:
        """Fire an asynchronous fetch for the draw *ctx* describes.

        Same guards and never-raise contract as :meth:`prefetch`; the
        request message carries the draw context. Redeemed by
        :meth:`get_bytes`.
        """
        if self._closed or self._breaker.circuit_open:
            return None
        if self._preprobe.backoff_active():
            return None
        try:
            self._channel.ensure()
            future = self._channel.submit(self._transport.fetch(n, nonce or 0, ctx))
        except Exception as exc:
            logger.debug("prefetch dispatch failed: %s", exc)
            return None
        with self._stats_lock:
            self._prefetch_fired += 1
        return PrefetchTicket(future=future, nonce=nonce or 0, n=n, ctx=ctx)

    def get_random_bytes_with_ticket(
        self, n: int, ticket: Any | None, conditioning: Conditioning = RAW
    ) -> bytes:
        """Redeem a prefetched fetch, falling back to the serial path.

        *conditioning* must be the selection the ticket was fired with; it
        is used only when the ticket fails and the serial path refetches.

        On the happy path the response is already in flight (or already
        arrived) and the engine blocks only for the residual wait — the
        portion of the round trip the forward pass didn't cover. On any
        ticket failure (timeout, stream break, server error) this degrades
        to ``get_random_bytes()``, which carries the full retry, pre-probe
        and circuit-breaker machinery — so the pipelined path is never
        less robust than the serial one.
        """
        return self.get_bytes(n, DrawContext(conditioning=conditioning), ticket)[0]

    def _redeem_byte_ticket(self, ticket: Any) -> _FetchReply | None:
        """Redeem a byte ticket; ``None`` means "degrade to the serial fetch".

        Raises:
            EntropyUnavailableError: If the source is closed.
        """
        if self._closed:
            ticket.cancel()
            raise EntropyUnavailableError("QuantumGrpcSource is closed")

        timeout_s = self._breaker.timeout_ms() / 1000.0
        t0 = time.perf_counter()
        already_done = ticket.future.done()
        try:
            reply: _FetchReply = ticket.future.result(timeout=timeout_s)
        except Exception as exc:
            ticket.cancel()
            ticket.hit = False
            with self._stats_lock:
                self._prefetch_misses += 1
            logger.debug("prefetch redeem failed (%s); falling back to serial fetch", exc)
            return None

        # Success bookkeeping mirrors the serial path.
        ticket.hit = True
        ticket.wait_ms = 0.0 if already_done else (time.perf_counter() - t0) * 1000.0
        ticket.echo_verified = bool(ticket.nonce) and reply.sequence_id == ticket.nonce
        ticket.server_timestamp_ns = reply.generation_timestamp_ns or None
        with self._stats_lock:
            self._prefetch_hits += 1
        self._breaker.note_success(reply.elapsed_ms)
        self._preprobe.note_fetch_success()
        return reply

    # --- Server-integrated draws (qr_purity.PurityService) ---

    def get_draw(
        self, block_bytes: int, source_id: str, ticket: Any | None = None
    ) -> tuple[float, DrawMeta]:
        """Fetch one server-integrated draw ``(u, meta)``.

        Mirrors the byte path exactly: a ``prefetch_draw()`` ticket is
        redeemed when provided (blocking only for the residual wait,
        degrading to the serial draw fetch on any ticket failure), and
        the serial path carries the full retry, pre-probe and
        circuit-breaker machinery via :meth:`_fetch_with_recovery`.

        Raises:
            EntropyUnavailableError: If the source is closed, the circuit
                breaker is open, the server refuses/cannot serve a draw,
                or every attempt failed.
        """
        if ticket is not None:
            redeemed = self._redeem_draw_ticket(ticket)
            if redeemed is not None:
                return redeemed
        reply = self._fetch_with_recovery(
            lambda: self._draw_fetch_sync(source_id, block_bytes), what="draw fetch"
        )
        return self._draw_result(reply.response, echo_verified=None)

    def prefetch_draw(
        self, block_bytes: int, source_id: str, nonce: int | None = None
    ) -> PrefetchTicket | None:
        """Fire an asynchronous draw fetch; return a redeemable ticket.

        The draw twin of :meth:`prefetch` — identical dispatch guards
        (closed / raw ``circuit_open`` / pre-probe backoff), identical
        never-raise contract, and the same :class:`PrefetchTicket` shape.
        The commitment *nonce* rides ``DrawRequest.sequence_id``; the
        server's echo makes the post-selection ordering verifiable
        exactly like the byte path.
        """
        if self._closed or self._breaker.circuit_open:
            return None
        if self._preprobe.backoff_active():
            return None
        try:
            self._channel.ensure()
            future = self._channel.submit(
                self._transport.fetch_draw(source_id, block_bytes, nonce or 0)
            )
        except Exception as exc:
            logger.debug("draw prefetch dispatch failed: %s", exc)
            return None
        with self._stats_lock:
            self._prefetch_fired += 1
        return PrefetchTicket(future=future, nonce=nonce or 0, n=block_bytes)

    def _redeem_draw_ticket(self, ticket: Any) -> tuple[float, DrawMeta] | None:
        """Redeem a draw ticket; ``None`` means "degrade to serial".

        Success bookkeeping (breaker latency, pre-probe, hit counters,
        echo verification) mirrors ``get_random_bytes_with_ticket``.

        Raises:
            EntropyUnavailableError: If the source is closed.
        """
        if self._closed:
            ticket.cancel()
            raise EntropyUnavailableError("QuantumGrpcSource is closed")

        timeout_s = self._breaker.timeout_ms() / 1000.0
        t0 = time.perf_counter()
        already_done = bool(ticket.future.done())
        try:
            reply: _DrawFetchReply = ticket.future.result(timeout=timeout_s)
        except Exception as exc:
            ticket.cancel()
            ticket.hit = False
            with self._stats_lock:
                self._prefetch_misses += 1
            logger.debug("draw prefetch redeem failed (%s); falling back to serial draw", exc)
            return None

        response = reply.response
        ticket.hit = True
        ticket.wait_ms = 0.0 if already_done else (time.perf_counter() - t0) * 1000.0
        ticket.echo_verified = bool(ticket.nonce) and response.sequence_id == ticket.nonce
        ticket.server_timestamp_ns = response.generation_timestamp_ns or None
        with self._stats_lock:
            self._prefetch_hits += 1
        self._breaker.note_success(reply.elapsed_ms)
        self._preprobe.note_fetch_success()
        return self._draw_result(response, echo_verified=ticket.echo_verified)

    @staticmethod
    def _draw_result(
        response: DrawResponse, *, echo_verified: bool | None
    ) -> tuple[float, DrawMeta]:
        """Map a decoded ``DrawResponse`` to the source-level ``(u, meta)``."""
        meta = DrawMeta(
            z=response.z,
            coherence_z=response.coherence_z,
            coherence_valid=response.coherence_valid,
            coherence_r=response.coherence_r,
            purity_label=response.purity_label,
            integrated_bytes=response.integrated_bytes,
            integrator=response.integrator,
            source_id=response.source_id,
            generation_timestamp_ns=response.generation_timestamp_ns or None,
            echo_verified=echo_verified,
        )
        return response.u, meta

    def _fetch_sync(self, n: int, ctx: DrawContext = PLAIN_CONTEXT) -> _FetchReply:
        """Dispatch an async byte fetch to the background loop and block."""
        return self._submit_and_wait(self._transport.fetch(n, 0, ctx), n=n, what="entropy fetch")

    def _draw_fetch_sync(self, source_id: str, block_bytes: int) -> _DrawFetchReply:
        """Dispatch an async draw fetch to the background loop and block."""
        return self._submit_and_wait(
            self._transport.fetch_draw(source_id, block_bytes),
            n=block_bytes,
            what="draw fetch",
        )

    def _submit_and_wait(self, coro: Coroutine[Any, Any, _ReplyT], *, n: int, what: str) -> _ReplyT:
        """Submit *coro* to the background loop, block, classify failures.

        Fronts the dispatch with a bounded-time TCP-connect pre-probe so
        an unreachable server fails the request in ~500 ms rather than
        consuming the full multi-second gRPC retry budget (see
        :mod:`~qr_sampler.entropy.qgrpc.preprobe` for tunables;
        ``QR_GRPC_PREPROBE_ENABLED=0`` disables it entirely).
        """
        self._preprobe.check()

        # Lazy channel + background-loop bring-up. Runs only on the first
        # call; subsequent calls short-circuit on the initialized flag.
        self._channel.ensure()

        timeout_s = self._breaker.timeout_ms() / 1000.0
        future = self._channel.submit(coro)
        t0 = time.perf_counter()
        try:
            result: _ReplyT = future.result(timeout=timeout_s)
            return result
        except TimeoutError as exc:
            self._breaker.record_censored_latency(time.perf_counter() - t0, timeout_s)
            raise EntropyUnavailableError(
                f"gRPC {what} timed out after {timeout_s * 1000:.0f}ms"
            ) from exc
        except Exception as exc:
            self._breaker.record_censored_latency(time.perf_counter() - t0, timeout_s)
            if _is_quota_exhausted(exc):
                now = time.monotonic()
                if (now - self._last_quota_log_monotonic) >= _QUOTA_LOG_THROTTLE_S:
                    self._last_quota_log_monotonic = now
                    logger.error(
                        "QRNG QUOTA EXHAUSTED: the server returned "
                        "RESOURCE_EXHAUSTED for n=%d. This is a rate/byte "
                        "limit verdict, NOT a connectivity failure — the "
                        "tunnel and channel are fine. Documented limits: "
                        "%d bytes/request, %d requests/minute, %d bytes/day. "
                        "Operator action: lower sample_count or concurrent "
                        "sequences, or request a larger quota from the QRNG "
                        "team.",
                        n,
                        self._quota_max_bytes_per_request,
                        self._quota_max_requests_per_minute,
                        self._quota_max_bytes_per_day,
                        extra={
                            "event": "qrng.quota_exhausted",
                            "bytes_requested": n,
                            "max_bytes_per_request": self._quota_max_bytes_per_request,
                            "max_requests_per_minute": self._quota_max_requests_per_minute,
                        },
                    )
                raise EntropyUnavailableError(
                    f"QRNG quota exhausted (RESOURCE_EXHAUSTED) for n={n}; "
                    "rate/byte limit hit, connectivity is fine"
                ) from exc
            raise EntropyUnavailableError(f"gRPC {what} failed: {exc}") from exc

    # --- Lifecycle ---

    def close(self) -> None:
        """Release the gRPC channel, event loop, and background thread.

        No-op when the channel was never opened (the source was
        constructed but never used).
        """
        if self._closed:
            return
        self._closed = True
        self._channel.close(pre_close=self._transport.close_bidi)

    def health_check(self) -> dict[str, Any]:
        """Return detailed health status including circuit breaker state.

        The API key is never included in the output. Only a boolean
        ``authenticated`` flag indicates whether auth is configured.

        Returns:
            Dictionary with source name, availability, circuit breaker state,
            P99 latency, and connection details.
        """
        return {
            "source": self.name,
            "healthy": self.is_available,
            "address": self._address,
            "mode": self._mode,
            "method_path": self._method_path,
            "authenticated": bool(self._api_key),
            "circuit_open": self._breaker.circuit_open,
            "p99_ms": round(self._breaker.p99_ms, 2),
            "consecutive_failures": self._breaker.consecutive_failures,
            "last_refusal": self.last_refusal,
            "latency_samples": self._breaker.latency_sample_count,
            "prefetch_fired": self._prefetch_fired,
            "prefetch_hits": self._prefetch_hits,
            "prefetch_misses": self._prefetch_misses,
        }
