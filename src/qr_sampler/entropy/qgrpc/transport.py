"""Wire transport for the gRPC entropy source: encode, dispatch, decode.

One request/reply codec (the :mod:`qr_sampler.proto` message stubs — the
package's single wire format) plus the three transport modes:

- **Unary**: simple request-response. One HTTP/2 stream per call.
- **Server streaming**: one config request, one streamed response per call.
- **Bidirectional streaming**: persistent stream with response correlation.

Two RPC shapes ride this transport: the byte fetch (``EntropyService``)
and the server-integrated draw fetch (``PurityService`` — unary and bidi
only; draws define no server-streaming shape). Both share the channel,
circuit breaker, and pre-probe owned by the source.
"""

from __future__ import annotations

import asyncio
import contextlib
import secrets
import time
from typing import TYPE_CHECKING, Any

from qr_sampler.config.conditioning import APPLIED_HEADER, Conditioning
from qr_sampler.entropy.base import PLAIN_CONTEXT, ByteMeta, DrawContext
from qr_sampler.exceptions import EntropyUnavailableError
from qr_sampler.proto.entropy_service_pb2 import EntropyRequest, EntropyResponse
from qr_sampler.proto.purity_service_pb2 import DrawRequest, DrawResponse

if TYPE_CHECKING:
    from collections.abc import Callable

    from qr_sampler.entropy.qgrpc.channel import GrpcChannel


def encode_request(n: int, nonce: int = 0, ctx: DrawContext = PLAIN_CONTEXT) -> bytes:
    """Encode one entropy request: field 1 = byte count, field 2 = nonce,
    fields 3-9 = the draw context.

    Produces standard protobuf wire bytes via
    :class:`~qr_sampler.proto.entropy_service_pb2.EntropyRequest` — valid
    for any server whose request proto carries the byte count as field 1
    (varint), e.g. both ``EntropyRequest(bytes_needed=n)`` and
    ``RandomRequest(num_bytes=n)``. The pipelined fetch path uses the
    ``sequence_id`` field as a commitment nonce derived from the previously
    selected token; per proto3 semantics a zero value is omitted from the
    wire, so serial fetches produce byte-identical requests to a
    nonce-less encoder.

    The draw context (*ctx*) fills fields 3-9 (reply id, token index, seed,
    class, reference, card pin). A plain context adds nothing, so a request
    without one stays byte-identical to the two-field encoding. The
    conditioning of *ctx* is not in the message: it rides the call
    metadata.
    """
    return EntropyRequest(
        bytes_needed=n,
        sequence_id=nonce,
        reply_id=ctx.reply_id,
        token_index=ctx.token_index,
        seed=ctx.seed or 0,
        has_seed=ctx.seed is not None,
        request_class=ctx.request_class,
        reference=ctx.reference,
        device=ctx.device,
    ).SerializeToString()


def encode_end_of_reply(ctx: DrawContext, nonce: int) -> bytes:
    """Encode the one ``end_of_reply`` request that releases *ctx*'s reply.

    ``bytes_needed`` is 0. The *nonce* (non-zero) correlates the empty
    answer on a shared bidi stream.
    """
    return EntropyRequest(
        sequence_id=nonce,
        reply_id=ctx.reply_id,
        request_class=ctx.request_class,
        end_of_reply=True,
    ).SerializeToString()


def byte_meta_of(msg: EntropyResponse) -> ByteMeta:
    """The source-level :class:`ByteMeta` of one decoded response."""
    return ByteMeta(
        device_id=msg.device_id,
        keying=msg.keying,
        api_level=msg.api_level,
        generation_timestamp_ns=msg.generation_timestamp_ns or None,
        ref_applied=msg.ref_applied,
        ref_stat=msg.ref_stat,
        ref_mean=msg.ref_mean,
        ref_se=msg.ref_se,
        z_frozen=msg.z_frozen,
        z_sliding=msg.z_sliding,
        has_sliding=msg.has_sliding,
        ref_fingerprint_sha256=msg.ref_fingerprint_sha256,
        ref_window_draws=msg.ref_window_draws,
        ref_window_fill=msg.ref_window_fill,
        ref_window_bytes=msg.ref_window_bytes,
        server_version=msg.server_version,
    )


def decode_reply(raw: bytes) -> tuple[bytes, int, int]:
    """Decode one entropy response into (payload, sequence_id, gen_ts).

    Decodes via :class:`~qr_sampler.proto.entropy_service_pb2
    .EntropyResponse` — proto3 semantics, so the LAST occurrence of a
    repeated field 1 wins (recorded behavior change #6; byte-identical for
    every real server, which sends field 1 exactly once) and absent varint
    fields decode as 0 (servers that do not echo ``sequence_id`` simply
    yield ``(payload, 0, 0)``).

    Field-number collision with the production qbert server (its
    ``qrng.proto``, 2026-06-10; still served as its public
    ``qrng.QuantumRNG`` service in Qbert0G >= 1.0, which ALSO serves this
    package's native ``qr_entropy.EntropyService`` — point
    ``grpc_method_path`` at the default and none of this applies):
    ``RandomResponse`` defines field 2 as
    ``uint64 timestamp`` (epoch MICROSECONDS) and field 3 as ``string
    device_id``. Against that server, the value this decoder returns in
    the ``sequence_id`` slot is actually the server timestamp — it can
    never equal a commitment nonce, so ``echo_verified`` stays False by
    construction, and the bidi pool's unknown-echo branch FIFO-matches
    (unary responses correlate by HTTP/2 stream regardless). ``device_id``
    is wire-type 2 at field 3 and is skipped cleanly, so the third slot
    decodes as 0. All of this is benign — do NOT "fix" echo verification
    by trusting field 2 against this server; the field is occupied.

    Args:
        raw: Raw protobuf wire-format bytes.

    Returns:
        Tuple of (payload_bytes, sequence_id, generation_timestamp_ns).

    Raises:
        EntropyUnavailableError: If the payload (field 1) is missing or
            empty.
    """
    msg = decode_response(raw)
    return msg.data, msg.sequence_id, msg.generation_timestamp_ns


def decode_response(raw: bytes) -> EntropyResponse:
    """Decode one entropy response that must carry a payload.

    Raises:
        EntropyUnavailableError: If the payload (field 1) is missing or empty.
    """
    msg = EntropyResponse.FromString(raw)
    if not msg.data:
        raise EntropyUnavailableError("Failed to decode gRPC response: field 1 (bytes) not found")
    return msg


def encode_draw_request(source_id: str, block_bytes: int, nonce: int = 0) -> bytes:
    """Encode one server-integrated draw request (``qr_purity.DrawRequest``).

    The commitment *nonce* rides in ``sequence_id`` (field 1) exactly like
    the byte path's :func:`encode_request`; per proto3 semantics zero values
    are omitted from the wire. ``source_id = ""`` and ``block_bytes = 0``
    defer to the server (API-key binding / ``integration.block_bytes``).
    """
    return DrawRequest(
        sequence_id=nonce, source_id=source_id, block_bytes=block_bytes
    ).SerializeToString()


def decode_draw_reply(raw: bytes) -> DrawResponse:
    """Decode one draw response into a ``qr_purity.DrawResponse``.

    A success response never carries ``u`` outside (0, 1) — the server
    clamps to ``(1e-10, 1 - 1e-10)`` — so an absent field 1 (which decodes
    as exactly ``0.0`` under proto3 default omission) unambiguously means
    "no draw served".

    Args:
        raw: Raw protobuf wire-format bytes.

    Returns:
        The decoded ``DrawResponse``.

    Raises:
        EntropyUnavailableError: If ``u`` (field 1) is absent or 0.
    """
    msg = DrawResponse.FromString(raw)
    if msg.u == 0.0:
        raise EntropyUnavailableError(
            "Failed to decode gRPC draw response: field 1 (u) absent or 0"
        )
    return msg


async def _require_applied(call: Any, conditioning: Conditioning) -> None:
    """Fail unless the server says it applied *conditioning*.

    The server echoes the conditioning it applied in initial metadata. A
    server that predates conditioning ignores the request metadata and
    sends no echo — its bytes are raw, and using them as conditioned
    bytes would silently change what the request asked for. So a missing
    or different echo makes the fetch unavailable.
    """
    initial = await call.initial_metadata()
    applied: str | None = None
    for key, value in initial or ():
        if key == APPLIED_HEADER:
            applied = value.decode() if isinstance(value, bytes) else str(value)
            break
    if applied != conditioning.canonical():
        raise EntropyUnavailableError(
            f"entropy server did not apply conditioning {conditioning.canonical()!r} "
            f"(it reported {applied!r}); refusing the bytes"
        )


class _FetchReply:
    """Decoded result of one entropy fetch, with true call latency.

    ``elapsed_ms`` is measured inside the background-loop coroutine —
    request write to response decode — so it reflects actual network +
    server time regardless of how long the engine later blocks waiting
    for it (which, on the pipelined path, is ideally ~0).
    """

    __slots__ = ("elapsed_ms", "generation_timestamp_ns", "meta", "payload", "sequence_id")

    def __init__(
        self,
        payload: bytes,
        sequence_id: int,
        generation_timestamp_ns: int,
        elapsed_ms: float,
        meta: ByteMeta | None = None,
    ) -> None:
        self.payload = payload
        self.sequence_id = sequence_id
        self.generation_timestamp_ns = generation_timestamp_ns
        self.elapsed_ms = elapsed_ms
        #: What the server reported with the bytes (device, keying,
        #: reference fields). Empty when built without one.
        self.meta = meta if meta is not None else ByteMeta()


class _DrawFetchReply:
    """Decoded result of one server-integrated draw fetch.

    ``elapsed_ms`` is measured inside the background-loop coroutine —
    request write to response decode — exactly like :class:`_FetchReply`,
    so the circuit breaker times draw fetches like byte fetches.
    """

    __slots__ = ("elapsed_ms", "response")

    def __init__(self, response: DrawResponse, elapsed_ms: float) -> None:
        self.response = response
        self.elapsed_ms = elapsed_ms


def _decode_entropy_frame(raw: bytes) -> tuple[EntropyResponse, int]:
    """Bidi frame decoder for the byte path: (message, correlation seq).

    The payload is not required here: the answer to an ``end_of_reply``
    carries none. A byte fetch checks its own payload
    (:meth:`GrpcTransport._checked`).
    """
    msg = EntropyResponse.FromString(raw)
    return msg, msg.sequence_id


def _decode_draw_frame(raw: bytes) -> tuple[DrawResponse, int]:
    """Bidi frame decoder for the draw path: (result, correlation seq)."""
    msg = decode_draw_reply(raw)
    return msg, msg.sequence_id


class _BidiSession:
    """One persistent bidirectional stream with response correlation.

    All methods run on the source's background asyncio loop (single
    thread), so no locking is needed beyond the write serializer.

    A dedicated reader task drains the stream and resolves pending
    futures. Responses are matched by ``sequence_id`` echo when the
    server provides one; servers that do not echo (``sequence_id == 0``)
    fall back to FIFO matching, which is sound because HTTP/2 preserves
    per-stream ordering. This replaces the previous write-then-read
    pattern, which interleaved incorrectly when more than one fetch was
    in flight (a state the pipelined prefetch path makes routine).

    The correlation machinery is frame-agnostic: *decode* turns one raw
    response frame into ``(result, sequence_id)``, so the same session
    class serves both the byte stream (:func:`_decode_entropy_frame`)
    and the draw stream (:func:`_decode_draw_frame`).
    """

    def __init__(
        self,
        call: Any,
        loop: asyncio.AbstractEventLoop,
        decode: Callable[[bytes], tuple[Any, int]] = _decode_entropy_frame,
    ) -> None:
        self.call = call  # exposed for the one-time initial-metadata check
        self._call = call
        self._loop = loop
        self._decode = decode
        self._write_lock = asyncio.Lock()
        # Insertion-ordered: doubles as the FIFO queue for no-echo servers.
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._fifo_counter = 0  # synthetic keys for nonce-less requests
        self.dead = False
        self._reader_task = loop.create_task(self._read_loop())

    async def request(self, request_bytes: bytes, nonce: int) -> Any:
        """Send one pre-encoded request and await its correlated response."""
        if self.dead:
            raise EntropyUnavailableError("Bidi stream is closed")
        key = nonce
        if key == 0:
            # Negative synthetic keys can never collide with real nonces
            # (which are positive 63-bit values).
            self._fifo_counter -= 1
            key = self._fifo_counter
        fut: asyncio.Future[Any] = self._loop.create_future()
        self._pending[key] = fut
        try:
            async with self._write_lock:
                await self._call.write(request_bytes)
        except Exception:
            self._pending.pop(key, None)
            raise
        return await fut

    async def _read_loop(self) -> None:
        error: Exception
        try:
            while True:
                raw = await self._call.read()
                if raw is None:
                    error = EntropyUnavailableError("Bidi stream ended unexpectedly")
                    break
                result, seq = self._decode(raw)
                fut = self._pending.pop(seq, None) if seq else None
                if fut is None and self._pending:
                    # No echo (or unknown echo): FIFO-match oldest pending.
                    oldest_key = next(iter(self._pending))
                    fut = self._pending.pop(oldest_key)
                if fut is not None and not fut.done():
                    fut.set_result(result)
                # else: response for a cancelled/unknown request — drop.
        except Exception as exc:  # reader died — fail everything pending
            error = exc
        self.dead = True
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(EntropyUnavailableError(f"Bidi stream failed: {error}"))
        self._pending.clear()

    def close(self) -> None:
        """Cancel the reader task and the underlying call. Loop-thread only."""
        self.dead = True
        with contextlib.suppress(Exception):
            self._reader_task.cancel()
        with contextlib.suppress(Exception):
            self._call.cancel()


class GrpcTransport:
    """Mode dispatch (unary / server-streaming / bidi) over a GrpcChannel.

    Args:
        channel: The lazily-initialized channel + loop owner.
        mode: One of ``'unary'``, ``'server_streaming'``, ``'bidi_streaming'``.
        metadata: gRPC call metadata (API-key auth), or empty tuple.
        timeout_ms_provider: Callable yielding the current adaptive
            timeout in milliseconds (the circuit breaker's).
    """

    def __init__(
        self,
        channel: GrpcChannel,
        *,
        mode: str,
        metadata: tuple[tuple[str, str], ...],
        timeout_ms_provider: Callable[[], float],
    ) -> None:
        self._channel = channel
        self._mode = mode
        self._metadata = metadata
        self._timeout_ms = timeout_ms_provider
        # Streaming state (lazily initialized on the loop thread).
        self._bidi_session: _BidiSession | None = None
        self._draw_bidi_session: _BidiSession | None = None
        # Conditioning is fixed by a stream's invocation metadata, so each
        # non-raw selection gets its own persistent byte stream (keyed by
        # the canonical string; a deployment uses a handful at most).
        self._conditioned_bidi: dict[str, _BidiSession] = {}
        #: The ``api_level`` of the server's latest answer (0 until one
        #: arrives, and from a server older than the draw context).
        self.api_level = 0
        #: The package version the server named in its latest answer (``""``
        #: until one arrives, and from a server older than the field).
        self.server_version = ""

    def _metadata_for(self, conditioning: Conditioning) -> tuple[tuple[str, str], ...] | None:
        """Call metadata: API key plus the conditioning selection."""
        return (self._metadata + conditioning.metadata()) or None

    def _note_server(self, msg: EntropyResponse) -> None:
        """Remember what the server said of itself in this answer."""
        self.api_level = msg.api_level
        self.server_version = msg.server_version

    def _checked(self, msg: EntropyResponse) -> EntropyResponse:
        """Note the server's level and version; fail a byte answer without payload."""
        self._note_server(msg)
        if not msg.data:
            raise EntropyUnavailableError(
                "Failed to decode gRPC response: field 1 (bytes) not found"
            )
        return msg

    async def fetch(self, n: int, nonce: int = 0, ctx: DrawContext = PLAIN_CONTEXT) -> _FetchReply:
        """Route to the appropriate transport mode; measure true call time.

        Elapsed time is captured here, on the background loop, so it
        reflects network + server latency for the call itself — not how
        long a (possibly much later) redeemer blocked waiting for it.

        *ctx* carries the conditioning (call metadata) and the draw
        context (request fields 3-9).
        """
        t0 = time.perf_counter()
        request_bytes = encode_request(n, nonce, ctx)
        conditioning = ctx.conditioning
        if self._mode == "unary":
            msg = await self._fetch_unary(request_bytes, conditioning)
        elif self._mode == "server_streaming":
            msg = await self._fetch_server_streaming(request_bytes, conditioning)
        elif self._mode == "bidi_streaming":
            msg = await self._fetch_bidi_streaming(request_bytes, nonce, conditioning)
        else:
            raise EntropyUnavailableError(f"Unknown gRPC mode: {self._mode!r}")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        msg = self._checked(msg)
        return _FetchReply(
            msg.data, msg.sequence_id, msg.generation_timestamp_ns, elapsed_ms, byte_meta_of(msg)
        )

    async def _fetch_unary(
        self, request_bytes: bytes, conditioning: Conditioning
    ) -> EntropyResponse:
        """Single request-response per call. Simplest. Higher overhead."""
        timeout_s = self._timeout_ms() / 1000.0
        call = self._channel.unary_method(
            request_bytes,
            timeout=timeout_s,
            metadata=self._metadata_for(conditioning),
        )
        raw_response: bytes = await call
        if not conditioning.is_raw:
            await _require_applied(call, conditioning)
        return EntropyResponse.FromString(raw_response)

    async def _fetch_server_streaming(
        self, request_bytes: bytes, conditioning: Conditioning
    ) -> EntropyResponse:
        """Use the streaming RPC in a request/response style.

        Sends one request and reads one response from the stream.
        The stream is re-established on each call for server-streaming semantics.
        """

        async def request_iterator() -> Any:
            yield request_bytes

        stream_method = self._channel.stream_method
        if stream_method is None:  # pragma: no cover — validated at source init
            raise EntropyUnavailableError("Stream method not initialized")
        call = stream_method(request_iterator(), metadata=self._metadata_for(conditioning))
        raw_response: bytes | None = await call.read()
        if raw_response is None:
            raise EntropyUnavailableError("Server stream ended unexpectedly")
        try:
            if not conditioning.is_raw:
                await _require_applied(call, conditioning)
        finally:
            call.cancel()
        return EntropyResponse.FromString(raw_response)

    def _live_session(self, conditioning: Conditioning) -> _BidiSession | None:
        """The open byte stream for *conditioning*, or ``None``."""
        if conditioning.is_raw:
            session = self._bidi_session
        else:
            session = self._conditioned_bidi.get(conditioning.canonical())
        return None if session is None or session.dead else session

    async def _fetch_bidi_streaming(
        self, request_bytes: bytes, nonce: int, conditioning: Conditioning
    ) -> EntropyResponse:
        """Fetch over one persistent, correlation-safe bidirectional stream.

        The ``_BidiSession`` is lazily created on first call and reused;
        its reader task matches responses to requests by ``sequence_id``
        echo (FIFO for servers that don't echo), which makes concurrent
        in-flight fetches — routine on the pipelined prefetch path — safe.
        If the stream breaks, the session is discarded and re-established
        on the next call.

        A non-raw *conditioning* rides its own stream (the selection is
        part of the stream's invocation metadata). The server's echo is
        checked once per stream, on its first reply. Every reply id rides
        the one stream of its conditioning: the draw context is in the
        request message.
        """
        key = conditioning.canonical()
        try:
            session = self._live_session(conditioning)
            fresh = session is None
            if session is None:
                stream_method = self._channel.stream_method
                if stream_method is None:  # pragma: no cover — validated at source init
                    raise EntropyUnavailableError("Stream method not initialized")
                call = stream_method(metadata=self._metadata_for(conditioning))
                loop = self._channel.loop
                assert loop is not None  # running on the loop already
                session = _BidiSession(call, loop)
                if conditioning.is_raw:
                    self._bidi_session = session
                else:
                    self._conditioned_bidi[key] = session
            result: EntropyResponse = await session.request(request_bytes, nonce)
            if fresh and not conditioning.is_raw:
                await _require_applied(session.call, conditioning)
            return result
        except Exception:
            # Stream broken, or the echo check failed — reset for next call.
            if conditioning.is_raw:
                self._bidi_session = None
            else:
                dropped = self._conditioned_bidi.pop(key, None)
                if dropped is not None:
                    dropped.close()
            raise

    async def release(self, ctx: DrawContext) -> None:
        """Send one ``end_of_reply`` for *ctx*'s reply; await the empty answer.

        Rides the open byte stream of the reply's conditioning when there is
        one (bidi mode), so no stream is opened for it, and a unary call
        otherwise. The answer carries no bytes and no conditioning echo, so
        neither is checked. The caller treats any failure as best effort.
        """
        nonce = secrets.randbits(63) or 1
        request_bytes = encode_end_of_reply(ctx, nonce)
        session = self._live_session(ctx.conditioning) if self._mode == "bidi_streaming" else None
        if session is not None:
            msg: EntropyResponse = await session.request(request_bytes, nonce)
        else:
            timeout_s = self._timeout_ms() / 1000.0
            raw_response: bytes = await self._channel.unary_method(
                request_bytes, timeout=timeout_s, metadata=self._metadata or None
            )
            msg = EntropyResponse.FromString(raw_response)
        self._note_server(msg)

    # --- Server-integrated draws (PurityService) ---

    async def fetch_draw(self, source_id: str, block_bytes: int, nonce: int = 0) -> _DrawFetchReply:
        """Fetch one server-integrated draw; measure true call time.

        Dispatches on the same ``mode`` string as :meth:`fetch`. Draws
        define no server-streaming shape, so ``server_streaming`` mode
        raises rather than silently degrading.
        """
        t0 = time.perf_counter()
        if self._mode == "unary":
            response = await self._fetch_draw_unary(source_id, block_bytes, nonce)
        elif self._mode == "bidi_streaming":
            response = await self._fetch_draw_bidi(source_id, block_bytes, nonce)
        else:
            raise EntropyUnavailableError(
                f"gRPC mode {self._mode!r} does not support draws "
                "(draws define no server-streaming shape)"
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return _DrawFetchReply(response, elapsed_ms)

    async def _fetch_draw_unary(self, source_id: str, block_bytes: int, nonce: int) -> DrawResponse:
        """Single draw request-response per call."""
        draw_method = self._channel.draw_unary_method
        if draw_method is None:
            raise EntropyUnavailableError(
                "Draw method not initialized (grpc_draw_method_path is empty)"
            )
        request_bytes = encode_draw_request(source_id, block_bytes, nonce)
        timeout_s = self._timeout_ms() / 1000.0
        raw_response: bytes = await draw_method(
            request_bytes,
            timeout=timeout_s,
            metadata=self._metadata or None,
        )
        return decode_draw_reply(raw_response)

    async def _fetch_draw_bidi(self, source_id: str, block_bytes: int, nonce: int) -> DrawResponse:
        """Fetch one draw over a persistent, correlation-safe bidi stream.

        A second :class:`_BidiSession` (draw frame codec) rides the draw
        stream handle; correlation semantics are identical to the byte
        path's session. If the stream breaks, the session is discarded
        and re-established on the next call.
        """
        try:
            session = self._draw_bidi_session
            if session is None or session.dead:
                draw_stream_method = self._channel.draw_stream_method
                if draw_stream_method is None:
                    raise EntropyUnavailableError(
                        "Draw stream method not initialized (grpc_draw_stream_method_path is empty)"
                    )
                call = draw_stream_method(metadata=self._metadata or None)
                loop = self._channel.loop
                assert loop is not None  # running on the loop already
                session = _BidiSession(call, loop, decode=_decode_draw_frame)
                self._draw_bidi_session = session
            response: DrawResponse = await session.request(
                encode_draw_request(source_id, block_bytes, nonce), nonce
            )
            return response
        except EntropyUnavailableError:
            self._draw_bidi_session = None
            raise
        except Exception:
            # Stream broken — reset for next call.
            self._draw_bidi_session = None
            raise

    def clear_bidi(self) -> None:
        """Forget the bidi sessions (after a channel reset tore down their loop)."""
        self._bidi_session = None
        self._draw_bidi_session = None
        self._conditioned_bidi.clear()

    def close_bidi(self) -> None:
        """Shut down the bidi sessions, if any. Loop-thread only."""
        if self._bidi_session is not None:
            self._bidi_session.close()
            self._bidi_session = None
        if self._draw_bidi_session is not None:
            self._draw_bidi_session.close()
            self._draw_bidi_session = None
        for session in self._conditioned_bidi.values():
            session.close()
        self._conditioned_bidi.clear()
