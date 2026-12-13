"""Abstract base class for all entropy sources.

Every entropy source — whether quantum hardware, OS randomness, CPU timing,
or a test mock — implements this interface. The ABC provides a default
``get_random_float64()`` that delegates to ``get_random_bytes()`` and a
concrete ``health_check()`` method. Subclasses must implement the four
abstract members: ``name``, ``is_available``, ``get_random_bytes()``, and
``close()``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any, ClassVar

import numpy as np

from qr_sampler.config.conditioning import RAW, Conditioning
from qr_sampler.exceptions import EntropyUnavailableError

#: References whose use the server must confirm with ``ref_applied``
#: (spec 2.4). ``""`` and ``"ideal"`` need nothing from the server.
CONFIRMED_REFERENCES: frozenset[str] = frozenset({"frozen", "sliding"})


@dataclass(frozen=True, slots=True)
class DrawContext:
    """Per-token facts that travel with one byte fetch to the entropy server.

    Built by the engine adapter for every fetch and carried through the
    pipeline to the source, which puts them in the request message
    (``qr_entropy.EntropyRequest`` fields 3-10; conditioning rides the
    stream's metadata). A source that knows nothing of this sees only
    :meth:`EntropySource.get_bytes`' default, which serves a plain context
    from ``get_random_bytes`` and refuses one it cannot honour.

    Attributes:
        conditioning: What the server does to its raw bytes (``RAW`` = nothing).
        reference: Raw reference asked for: ``""`` (none), ``"ideal"``,
            ``"frozen"`` or ``"sliding"``.
        device: Card pin; ``""`` lets the server choose.
        seed: Control seed for a PRNG control behind a gRPC source, or ``None``.
        reply_id: The reply this draw belongs to (``qr_request_id``, or an id
            the adapter made); ``""`` = none.
        token_index: Position of the token in the reply (the length of the
            live output list, the number ``SeededPrngSource.set_step`` uses).
        request_class: ``"interactive"``, ``"research"``, or ``""`` (= interactive).
    """

    conditioning: Conditioning = RAW
    reference: str = ""
    device: str = ""
    seed: int | None = None
    reply_id: str = ""
    token_index: int = 0
    request_class: str = ""

    @property
    def is_plain(self) -> bool:
        """True when the context carries nothing but (possibly) conditioning.

        A plain context is served exactly as a fetch without a context was
        before the draw context existed.
        """
        return (
            not self.reference
            and not self.device
            and self.seed is None
            and not self.reply_id
            and not self.request_class
            and self.token_index == 0
        )

    @property
    def needs_confirmation(self) -> bool:
        """True when the server must confirm something before the bytes are used."""
        return self.seed is not None or bool(self.device) or self.reference in CONFIRMED_REFERENCES

    def at(self, token_index: int) -> DrawContext:
        """The same context for another token position."""
        return replace(self, token_index=token_index)


#: The context of a fetch that asks for nothing.
PLAIN_CONTEXT = DrawContext()


@dataclass(frozen=True, slots=True)
class ByteMeta:
    """What came back with a byte fetch (``EntropyResponse`` fields 3-18).

    Empty (all defaults) for a source that has no server, and for a token
    the local fallback source served.

    Attributes:
        device_id: The source that served: card or control; ``""`` = not reported.
        keying: Controls only: ``"seed"``, ``"reply"`` or ``"nonce"``.
        api_level: The server's contract level: 2 for the draw context, 0
            from an older server (or no server).
        generation_timestamp_ns: Server generation timestamp, when sent.
        ref_applied: ``"frozen"`` or ``"sliding"``; ``""`` when none was applied.
        ref_stat: Byte mean of the raw draw.
        ref_mean: Reference mean that was applied.
        ref_se: Standard error that was applied.
        z_frozen: z against the frozen reference.
        z_sliding: z against the sliding reference (meaningless unless
            ``has_sliding``).
        has_sliding: ``False`` while the server's window is empty.
        ref_fingerprint_sha256: Hash of the fingerprint the reference came from.
        ref_window_draws: The configured window W.
        ref_window_fill: Draws in the window for this draw.
        ref_window_bytes: Bytes in the window for this draw.
        server_version: The server's package version; ``""`` when it sent
            none (a server older than the field, or no server).
    """

    device_id: str = ""
    keying: str = ""
    api_level: int = 0
    generation_timestamp_ns: int | None = None
    ref_applied: str = ""
    ref_stat: float = 0.0
    ref_mean: float = 0.0
    ref_se: float = 0.0
    z_frozen: float = 0.0
    z_sliding: float = 0.0
    has_sliding: bool = False
    ref_fingerprint_sha256: str = ""
    ref_window_draws: int = 0
    ref_window_fill: int = 0
    ref_window_bytes: int = 0
    server_version: str = ""


#: The metadata of a fetch that reported nothing.
EMPTY_BYTE_META = ByteMeta()


def confirmation_problem(ctx: DrawContext, meta: ByteMeta) -> str | None:
    """Why the reply does not confirm what *ctx* asked for, or ``None`` (spec 2.4).

    * a seed needs ``keying == "seed"``: the bytes came from a control keyed
      by exactly that seed (a card ignores a seed and reports no keying);
    * a card pin needs ``device_id`` equal to the pin;
    * a ``frozen`` or ``sliding`` reference needs a non-empty ``ref_applied``
      (``sliding`` asked and ``frozen`` applied is the cold start, accepted).

    Conditioning is confirmed separately, by the transport, from the
    ``qr-conditioning-applied`` response metadata.
    """
    if ctx.seed is not None and meta.keying != "seed":
        return (
            f"a seed was sent but the server reported keying {meta.keying!r} "
            f"(device {meta.device_id!r}), not 'seed'"
        )
    if ctx.device and meta.device_id != ctx.device:
        return f"card {ctx.device!r} was pinned but {meta.device_id!r} served"
    if ctx.reference in CONFIRMED_REFERENCES:
        return _reference_problem(ctx.reference, meta)
    return None


def _reference_problem(asked: str, meta: ByteMeta) -> str | None:
    """Why *meta* does not confirm the raw reference *asked*, or ``None``.

    The server must report what it applied: the reference asked, or
    ``frozen`` for ``sliding`` (the cold start, before its window is full),
    with a finite mean and a positive finite standard error, because those
    two numbers turn the draw into ``u``.
    """
    applied = meta.ref_applied
    if not applied:
        return f"reference {asked!r} was asked but the server applied none"
    if applied != asked and not (asked == "sliding" and applied == "frozen"):
        return f"reference {asked!r} was asked but the server applied {applied!r}"
    if not (math.isfinite(meta.ref_mean) and math.isfinite(meta.ref_se) and meta.ref_se > 0.0):
        return (
            f"reference {applied!r} came with mean {meta.ref_mean!r} and standard "
            f"error {meta.ref_se!r}, which cannot set u"
        )
    return None


def require_confirmations(ctx: DrawContext, meta: ByteMeta, source_name: str) -> None:
    """Raise :class:`EntropyUnavailableError` unless *meta* confirms *ctx*.

    The fallback wrapper turns the error into a labelled fallback token, so
    bytes the server did not confirm are never used as if it had.
    """
    problem = confirmation_problem(ctx, meta)
    if problem is not None:
        raise EntropyUnavailableError(
            f"entropy source {source_name!r}: {problem}; refusing the bytes"
        )


@dataclass(frozen=True, slots=True)
class DrawMeta:
    """Per-draw metadata returned alongside a server-integrated ``u``.

    Mirrors the ``qr_purity.DrawResponse`` fields that matter downstream:
    the temperature layer reads the coherence triple (duck-typed, one-draw
    lag), and the logging layer copies everything onto the per-token
    record for audit.

    Attributes:
        z: Baseline-referenced statistic the server integrated (``u`` is
            its Phi transform, clamped server-side).
        coherence_z: Fisher-transformed cross-device coherence statistic;
            meaningless unless ``coherence_valid``.
        coherence_valid: ``False`` means the coherence monitor was
            disabled, stale, or never produced a value — consumers must
            then ignore ``coherence_z`` and ``coherence_r``.
        coherence_r: Peak lag-scanned Pearson r behind ``coherence_z``.
        purity_label: Canonical purity label of the serving source.
        integrated_bytes: Raw bytes the server integrated into this draw.
        integrator: Server-side integrator registry name (e.g. ``bit_z``).
        source_id: The SERVING source id (server-resolved when the request
            deferred with ``""``).
        generation_timestamp_ns: Timestamp of the last contributing raw
            measurement, when the server provides one.
        echo_verified: ``True`` when the server echoed this draw's
            commitment nonce back (pipelined path only) — same
            post-selection causal contract as the byte path.
    """

    z: float
    coherence_z: float
    coherence_valid: bool
    coherence_r: float
    purity_label: str
    integrated_bytes: int
    integrator: str
    source_id: str
    generation_timestamp_ns: int | None = None
    echo_verified: bool | None = None


class EntropySource(ABC):
    """Abstract base for all entropy sources.

    Implementations must provide random bytes on demand.
    The ``get_random_bytes()`` call must satisfy the just-in-time constraint:
    physical entropy generation occurs only when this method is called.

    Thread safety
    -------------
    The vLLM engine adapter samples concurrent batch rows on worker
    threads (config ``apply_parallel_rows``), so ``get_random_bytes()``,
    ``get_random_bytes_with_ticket()``, ``prefetch()`` and the draw twins
    may be called concurrently on one source instance. Every builtin
    source is safe for that (``os.urandom``, locked mock RNG, the gRPC
    source's thread-safe channel dispatch + locked breaker). Third-party
    sources that cannot guarantee concurrent fetches should be deployed
    with ``QR_APPLY_PARALLEL_ROWS=1`` (single-threaded apply loop).

    Pipelined (commit-then-fetch) extension
    ---------------------------------------
    ``prefetch()`` / ``get_random_bytes_with_ticket()`` let a caller *fire*
    the fetch for the NEXT token immediately after the previous token has
    been selected, so the network round-trip overlaps the engine's forward
    pass instead of serializing behind it. The causal contract is preserved
    — generation still happens strictly AFTER the previous selection event,
    because the request itself is not sent until that selection exists (and
    carries a commitment nonce derived from it, see
    ``qr_sampler.core.pipeline.derive_commit_nonce``).

    Both hooks have safe defaults: sources without an async transport
    return ``None`` from ``prefetch()`` and fall through to the plain
    synchronous fetch, so callers can treat the capability as optional.

    Server-integrated draw extension
    --------------------------------
    ``get_draw()`` / ``prefetch_draw()`` mirror the byte-path pair for
    servers that expose the ``qr_purity.PurityService`` protocol: the
    server integrates a raw block itself and returns a single uniform
    ``u`` plus :class:`DrawMeta`. Sources without draw support keep the
    defaults (``supports_server_draw = False``, ``get_draw()`` raises
    ``EntropyUnavailableError``) so the pipeline's degradation path
    engages transparently.
    """

    #: Whether this source can serve ``get_draw()`` (server-integrated
    #: draws via the ``qr_purity.PurityService`` protocol).
    supports_server_draw: ClassVar[bool] = False

    #: Whether the byte methods accept a ``conditioning=`` keyword (a
    #: :class:`~qr_sampler.config.conditioning.Conditioning`) and have the
    #: entropy server apply it. The pipeline passes the keyword ONLY for a
    #: non-raw selection and only to a source that sets this, so sources
    #: that know nothing about conditioning keep their exact signatures.
    #: Wrappers mirror the wrapped source's value per instance.
    supports_conditioning: bool = False

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable source identifier (e.g., ``'quantum_grpc'``, ``'system'``)."""

    @property
    @abstractmethod
    def is_available(self) -> bool:
        """Whether the source can currently provide entropy."""

    @abstractmethod
    def get_random_bytes(self, n: int) -> bytes:
        """Return exactly *n* random bytes.

        Args:
            n: Number of random bytes to generate.

        Returns:
            Exactly *n* bytes of entropy.

        Raises:
            EntropyUnavailableError: If the source cannot provide bytes.
        """

    def get_random_float64(
        self,
        shape: tuple[int, ...],
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return random float64 values in [0, 1).

        The default implementation converts ``get_random_bytes()`` output to
        float64 via ``np.frombuffer(dtype=uint8) / 255.0``. Subclasses may
        override for more efficient native float generation.

        If *out* is provided, the result is written into it (zero-allocation
        hot path). If *out* is ``None``, a new array is allocated and returned.

        Args:
            shape: Desired output shape.
            out: Optional pre-allocated array to write into.

        Returns:
            Array of float64 values in [0, 1).
        """
        total = 1
        for dim in shape:
            total *= dim
        raw = self.get_random_bytes(total)
        values = np.frombuffer(raw, dtype=np.uint8).astype(np.float64) / 255.0
        if out is not None:
            np.copyto(out, values.reshape(shape))
            return out
        return values.reshape(shape)

    def prefetch(self, n: int, nonce: int | None = None) -> Any | None:
        """Begin an asynchronous fetch of *n* bytes; return an opaque ticket.

        Fire-and-return: the call must NOT block on the network. The caller
        later redeems the ticket via ``get_random_bytes_with_ticket()``.

        The optional *nonce* is a 63-bit commitment value carried in the
        request's ``sequence_id`` field. Servers that echo ``sequence_id``
        (per the ``qr_entropy.EntropyService`` contract) thereby bind the
        response to a request that could only have been constructed after
        the previous token's selection — making the post-selection
        generation ordering externally verifiable.

        Default: returns ``None`` (no async transport). Implementations
        must never raise — any failure should be swallowed and reported
        as ``None`` so the caller degrades to the synchronous path.

        Args:
            n: Number of random bytes to fetch.
            nonce: Optional 63-bit commitment nonce (``None``/0 = omit).

        Returns:
            An opaque ticket object with a ``cancel()`` method, or ``None``
            when async prefetch is unsupported or currently unavailable.
        """
        return None

    def get_random_bytes_with_ticket(self, n: int, ticket: Any | None) -> bytes:
        """Redeem a ``prefetch()`` ticket, or fetch synchronously.

        Default implementation ignores the ticket and delegates to
        ``get_random_bytes()`` — correct for sources whose ``prefetch()``
        returns ``None``.

        Args:
            n: Number of random bytes expected.
            ticket: Ticket from a prior ``prefetch()`` call, or ``None``.

        Returns:
            Exactly *n* bytes of entropy.

        Raises:
            EntropyUnavailableError: If the source cannot provide bytes.
        """
        return self.get_random_bytes(n)

    def get_bytes(
        self, n: int, ctx: DrawContext = PLAIN_CONTEXT, ticket: Any | None = None
    ) -> tuple[bytes, ByteMeta]:
        """Fetch *n* bytes for the draw described by *ctx*, with what came back.

        The default serves a source that knows nothing of the draw context:
        it passes the conditioning (only when non-raw, and only to a source
        that sets :attr:`supports_conditioning`) to ``get_random_bytes`` /
        ``get_random_bytes_with_ticket`` and returns :data:`EMPTY_BYTE_META`.
        A context that needs a confirmation (a seed, a card pin, a frozen or
        sliding reference) cannot be confirmed by such a source, so it is
        refused before any byte is read.

        Args:
            n: Number of bytes.
            ctx: The draw context.
            ticket: Ticket from a prior :meth:`prefetch_bytes`, or ``None``.

        Returns:
            ``(bytes, meta)``.

        Raises:
            EntropyUnavailableError: If the source cannot honour *ctx* or
                cannot provide bytes.
        """
        if ctx.needs_confirmation:
            raise EntropyUnavailableError(
                f"entropy source {self.name!r} cannot confirm a seed, a card pin or a "
                "reference; refusing the draw"
            )
        kwargs = _conditioning_kwargs(self, ctx)
        if ticket is not None:
            data = self.get_random_bytes_with_ticket(n, ticket, **kwargs)
        else:
            data = self.get_random_bytes(n, **kwargs)
        return data, EMPTY_BYTE_META

    def prefetch_bytes(
        self, n: int, nonce: int | None = None, ctx: DrawContext = PLAIN_CONTEXT
    ) -> Any | None:
        """Begin an asynchronous fetch for the draw described by *ctx*.

        Redeemed by passing the ticket to :meth:`get_bytes`. The default
        forwards to :meth:`prefetch` with the conditioning only, and returns
        ``None`` for a context that needs a confirmation (the serial
        :meth:`get_bytes` then refuses it). Never raises.
        """
        if ctx.needs_confirmation:
            return None
        try:
            kwargs = _conditioning_kwargs(self, ctx)
        except EntropyUnavailableError:
            return None
        return self.prefetch(n, nonce, **kwargs)

    def release_reply(self, ctx: DrawContext) -> bool:
        """Tell the entropy server the reply *ctx* names has ended (best effort).

        Sends one ``end_of_reply`` so the server releases the reply's card.
        Default: nothing to release; returns ``False``. Implementations
        never raise and never block on the network.

        Returns:
            ``True`` when a release was sent.
        """
        return False

    def get_draw(
        self, block_bytes: int, source_id: str, ticket: Any | None = None
    ) -> tuple[float, DrawMeta]:
        """Fetch one server-integrated draw ``(u, meta)``.

        Args:
            block_bytes: Raw block size the server should integrate;
                ``0`` defers to the server default.
            source_id: Server-side source id; ``""`` defers to the API
                key's binding.
            ticket: Optional ticket from a prior ``prefetch_draw()``
                call, or ``None`` for a serial fetch.

        Returns:
            Tuple of the served uniform ``u`` in (0, 1) and its
            :class:`DrawMeta`.

        Raises:
            EntropyUnavailableError: Always, in this default
                implementation — the source has no draw support. The
                sampling pipeline degrades to the local byte path.
        """
        raise EntropyUnavailableError(
            f"Entropy source {self.name!r} does not support server-integrated draws"
        )

    def prefetch_draw(
        self, block_bytes: int, source_id: str, nonce: int | None = None
    ) -> Any | None:
        """Begin an asynchronous draw fetch; return an opaque ticket.

        The draw twin of :meth:`prefetch` — fire-and-return, redeemed by
        passing the ticket to :meth:`get_draw`. The *nonce* rides the
        ``DrawRequest.sequence_id`` field exactly like the byte path's
        commitment nonce, preserving the post-selection causal contract.

        Default: returns ``None`` (no draw support). Implementations must
        never raise and never block — any failure is reported as ``None``
        so the caller degrades to the serial draw fetch.

        Args:
            block_bytes: Raw block size for the draw (``0`` = server default).
            source_id: Server-side source id (``""`` = key binding).
            nonce: Optional 63-bit commitment nonce (``None``/0 = omit).

        Returns:
            An opaque ticket object with a ``cancel()`` method, or
            ``None`` when draw prefetch is unsupported or unavailable.
        """
        return None

    @abstractmethod
    def close(self) -> None:
        """Release resources (channels, connections, file handles)."""

    def warmup(self) -> None:  # noqa: B027 -- deliberate optional hook, not a forgotten abstractmethod
        """Eagerly establish any expensive connections this source needs.

        Default no-op — sources that don't have a connection lifecycle
        (system entropy, mock sources) inherit this and do nothing.

        Sources that DO have a connection (e.g. ``QuantumGrpcSource``)
        override this to open the channel + verify reachability *before*
        the first ``get_random_bytes()`` call. The engine adapter calls
        ``warmup()`` after pipeline construction so that per-token
        fetches never pay the channel-establishment cost.

        Idempotent: safe to call multiple times. Should not raise on
        unreachable backends — fallback wrappers handle that case
        transparently at fetch time.
        """

    def health_check(self) -> dict[str, Any]:
        """Return a status dictionary for this source.

        Returns:
            Dictionary with at least ``'source'`` and ``'healthy'`` keys.
        """
        return {"source": self.name, "healthy": self.is_available}


def _conditioning_kwargs(source: EntropySource, ctx: DrawContext) -> dict[str, Any]:
    """``{"conditioning": ...}`` for a non-raw context, else ``{}``.

    Raises:
        EntropyUnavailableError: If the context is conditioned and the
            source cannot have its server apply it.
    """
    if ctx.conditioning.is_raw:
        return {}
    if not getattr(source, "supports_conditioning", False):
        raise EntropyUnavailableError(
            f"entropy source {source.name!r} cannot apply conditioning "
            f"{ctx.conditioning.canonical()!r}"
        )
    return {"conditioning": ctx.conditioning}
