"""Engine-agnostic sampling pipeline.

Orchestrates the full per-token sampling flow:
    logits (numpy) -> temperature -> entropy fetch -> amplification
    -> CDF selection -> one-hot numpy -> diagnostic record.

This module has **zero** imports from ``torch``, ``vllm``, or any inference
engine package. It operates exclusively on 1-D numpy arrays.

Factory functions (``build_pipeline``, ``build_entropy_source``,
``config_hash``, ``accepts_config``) provide construction helpers
shared by all engine adapters.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import math
import threading
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from qr_sampler.amplification.base import Reference
from qr_sampler.amplification.registry import AmplifierRegistry
from qr_sampler.config import QRSamplerConfig
from qr_sampler.config.conditioning import conditioning_of
from qr_sampler.core.types import PrefetchContext, SamplingResult
from qr_sampler.entropy.base import (
    CONFIRMED_REFERENCES,
    EMPTY_BYTE_META,
    PLAIN_CONTEXT,
    ByteMeta,
    DrawContext,
)
from qr_sampler.entropy.fallback import FallbackEntropySource
from qr_sampler.entropy.named import InstanceNamedSource
from qr_sampler.entropy.registry import EntropySourceRegistry
from qr_sampler.exceptions import ConfigValidationError, EntropyUnavailableError
from qr_sampler.logging.logger import SamplingLogger
from qr_sampler.logging.types import TokenSamplingRecord
from qr_sampler.selection.selector import TokenSelector
from qr_sampler.temperature.registry import TemperatureStrategyRegistry

if TYPE_CHECKING:
    from qr_sampler.amplification.base import AmplificationResult, SignalAmplifier
    from qr_sampler.entropy.base import DrawMeta, EntropySource
    from qr_sampler.temperature.base import TemperatureStrategy

logger = logging.getLogger("qr_sampler")

# Heartbeat interval for re-publishing an UNCHANGED gate state to the
# cross-process status file. Readers (qthought's entropy projector) bound
# staleness on the snapshot's ``updated_at`` stamp; without a heartbeat a
# steady open gate would look stale and read as closed. Kept slow so the
# per-token hot path stays write-free in steady state.
_GATE_STATUS_HEARTBEAT_S = 5.0


def _reference_fields(
    config: QRSamplerConfig,
    amp_result: AmplificationResult | None,
    reference: Reference | None,
    meta: ByteMeta,
    *,
    byte_path: bool,
) -> dict[str, Any]:
    """The raw-reference fields of one token record (spec 5.6, R34).

    Only a byte-path token that was not a fallback carries them; every other
    token gets none (all ``None``). ``ref_mean`` and ``ref_se`` are the mean
    and standard error ``u`` was computed with (the server's on ``frozen`` or
    ``sliding``, the amplifier's own baseline on ``ideal``), so
    ``u = Phi((sample_mean - ref_mean) / ref_se)``, clamped, can be
    recomputed from the record alone. Both server ``z`` values are kept
    whenever the server sent them (a raw read of a source it tracks),
    whichever reference drove the sampling.
    """
    if not byte_path or amp_result is None:
        return {}
    diag = amp_result.diagnostics
    tracked = bool(meta.ref_fingerprint_sha256)
    ref_mean = diag.get("ref_mean")
    ref_se = diag.get("sem")
    return {
        "ref_kind": config.reference,
        "ref_applied": reference.kind if reference is not None else "ideal",
        "ref_mean": float(ref_mean) if ref_mean is not None else None,
        "ref_se": float(ref_se) if ref_se is not None else None,
        "z_frozen": meta.z_frozen if tracked else None,
        "z_sliding": meta.z_sliding if tracked and meta.has_sliding else None,
        "ref_fingerprint": meta.ref_fingerprint_sha256 or None,
        "ref_window": meta.ref_window_draws if tracked else None,
        "ref_fill": meta.ref_window_fill if tracked else None,
    }


def derive_commit_nonce(salt: bytes, step: int, prev_token_id: int) -> int:
    """Derive the 63-bit commitment nonce for one pipelined entropy fetch.

    The nonce for fetch *step* commits to the token selected at
    ``step - 1``: ``SHA-256(salt || step || prev_token_id)`` truncated to
    63 bits (never 0, since 0 means "no nonce" on the wire). Because the
    request carrying this nonce cannot be constructed before
    ``prev_token_id`` exists, a server that echoes the nonce back proves
    its entropy was generated strictly AFTER the previous token's
    selection — an auditor holding the per-token records (salt, step,
    token ids, nonces, echoes) can re-derive and verify the whole chain.

    Args:
        salt: Per-request random salt (from the engine adapter).
        step: 0-based index of the token this fetch will be used for.
        prev_token_id: Token selected at ``step - 1``; ``-1`` sentinel for
            the first fetch of a request (no previous token — the request
            itself post-dates prompt commitment).

    Returns:
        A non-zero 63-bit integer nonce.
    """
    digest = hashlib.sha256(
        salt
        + step.to_bytes(8, "little", signed=False)
        + prev_token_id.to_bytes(8, "little", signed=True)
    ).digest()
    nonce = int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF
    return nonce or 1


def _as_entries(candidates: Any) -> tuple[tuple[int, float], ...] | None:
    """The selector's candidate list as an immutable record field."""
    if candidates is None:
        return None
    return tuple((int(token_id), float(prob)) for token_id, prob in candidates)


def config_hash(config: QRSamplerConfig) -> str:
    """Compute a short hash of the config for logging.

    Args:
        config: The sampler configuration to hash.

    Returns:
        First 16 hex characters of the SHA-256 digest of the config dump.
    """
    raw = config.model_dump_json().encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def accepts_config(cls: type) -> bool:
    """Check if a class constructor accepts a QRSamplerConfig as first arg.

    Inspects the ``__init__`` signature for a parameter annotated as
    ``QRSamplerConfig`` (or whose name is ``config``).

    Args:
        cls: The class to inspect.

    Returns:
        True if the constructor expects a config argument.
    """
    try:
        sig = inspect.signature(cls)
    except (ValueError, TypeError):
        return False

    params = list(sig.parameters.values())
    # inspect.signature(cls) already strips 'self' for classes.
    for param in params:
        annotation = param.annotation
        if annotation is inspect.Parameter.empty:
            if param.name == "config":
                return True
        elif annotation is QRSamplerConfig or (
            isinstance(annotation, str) and "QRSamplerConfig" in annotation
        ):
            return True
        # Only check the first non-self parameter.
        break
    return False


def build_entropy_source(config: QRSamplerConfig) -> EntropySource:
    """Build the entropy source from config, wrapping with fallback if needed.

    When ``config.entropy_source_type`` names a declared entropy-source
    INSTANCE (``config.entropy_source_instances``), the instance is resolved
    here: the underlying source type is constructed against a config copy
    carrying the instance's infrastructure overrides (validated against the
    allowlist at config-construction time), and the built source is wrapped
    in :class:`~qr_sampler.entropy.named.InstanceNamedSource` so every
    diagnostic surface reports the INSTANCE name — the loud-labelling
    contract for e.g. PRNG comparison lanes served through a
    ``quantum_grpc``-shaped transport.

    Args:
        config: Sampler configuration specifying source type and fallback mode.

    Returns:
        An EntropySource, potentially wrapped in FallbackEntropySource.
    """
    instance_name: str | None = None
    instance_spec = config.entropy_source_instances.get(config.entropy_source_type)
    if instance_spec is not None:
        instance_name = config.entropy_source_type
        merged = config.model_dump()
        merged.update({key: value for key, value in instance_spec.items() if key != "type"})
        merged["entropy_source_type"] = instance_spec["type"]
        config = QRSamplerConfig.model_validate(merged)

    # The deterministic lane's seeded source is PER-REQUEST ONLY: a
    # process-level SeededPrngSource shared by all requests would be a
    # seeded SHARED stream — reproducible in isolation, nondeterministic
    # under concurrency (docs/determinism.md §3.2.2). The engine adapter
    # constructs one instance per seeded request; this factory (process
    # defaults, preinit pipelines, fallback legs) must never build one.
    # Checked AFTER instance expansion so a declared instance whose
    # ``type`` is seeded_prng cannot evade it.
    if config.entropy_source_type == "seeded_prng":
        raise ConfigValidationError(
            "entropy_source_type='seeded_prng' cannot be built as a "
            "process-level source (a shared seeded stream is "
            "nondeterministic under concurrency). It is constructed "
            "per-request by the engine adapter when qr_seed is supplied — "
            "use the 'deterministic_prng' preset."
        )

    source_cls = EntropySourceRegistry.get(config.entropy_source_type)

    # Only pass config if the constructor expects it.
    if accepts_config(source_cls):
        primary: EntropySource = source_cls(config)  # type: ignore[call-arg]
    else:
        primary = source_cls()

    if instance_name is not None:
        # Rename the PRIMARY (not the outer fallback wrapper): the fallback
        # wrapper's log legs and status-file writes all read primary.name,
        # so this one wrap labels every operator-visible surface.
        primary = InstanceNamedSource(primary, instance_name)

    if config.fallback_mode == "error":
        return primary

    # Build fallback source. The ``fallback_mode`` field validator already
    # coerced anything unknown to "system", so two branches are total here.
    if config.fallback_mode == "mock_uniform":
        from qr_sampler.entropy.mock import MockUniformSource

        fallback: EntropySource = MockUniformSource()
    else:  # "system"
        from qr_sampler.entropy.system import SystemEntropySource

        fallback = SystemEntropySource()

    return FallbackEntropySource(primary, fallback)


def build_pipeline(config: QRSamplerConfig, vocab_size: int) -> SamplingPipeline:
    """Construct a fully-initialized SamplingPipeline from config.

    This is the primary factory function. Engine adapters call this
    to get a ready-to-use pipeline without knowing construction details.

    Construction sequence:
        1. ``build_entropy_source(config)`` — with fallback wrapping
        2. ``AmplifierRegistry.build(config)`` — from registry
        3. Calibrate amplifier if it supports calibration
        4. ``TemperatureStrategyRegistry.build(config, vocab_size)`` — from registry
        5. ``TokenSelector()``
        6. ``SamplingLogger(config)``
        7. Return ``SamplingPipeline(...)``

    Args:
        config: Sampler configuration.
        vocab_size: Vocabulary size of the model.

    Returns:
        A fully constructed and ready-to-use SamplingPipeline.
    """
    entropy_source = build_entropy_source(config)

    amplifier = AmplifierRegistry.build(config)
    # Calibrate amplifier if it supports calibration (e.g., ECDF).
    if hasattr(amplifier, "calibrate"):
        amplifier.calibrate(entropy_source, config)

    strategy = TemperatureStrategyRegistry.build(config, vocab_size)
    selector = TokenSelector()
    sampling_logger = SamplingLogger(config)

    return SamplingPipeline(
        entropy_source=entropy_source,
        amplifier=amplifier,
        strategy=strategy,
        selector=selector,
        sampling_logger=sampling_logger,
        config=config,
    )


def conditioning_kwargs(config: QRSamplerConfig, source: EntropySource) -> dict[str, Any]:
    """Keyword arguments carrying *config*'s conditioning to a byte fetch.

    Empty for ``raw``, so a raw request calls every source exactly as
    before. For a non-raw selection the source must be able to have its
    server apply it: one that cannot makes the fetch unavailable rather
    than quietly handing back unconditioned bytes. (Builtin sources that
    cannot are already rejected when the request's config is validated;
    this guards third-party sources.)
    """
    conditioning = conditioning_of(
        config.conditioning_mode,
        config.conditioning_key,
        config.conditioning_discard_bits,
    )
    if conditioning.is_raw:
        return {}
    if not getattr(source, "supports_conditioning", False):
        raise EntropyUnavailableError(
            f"entropy source {source.name!r} cannot apply conditioning {conditioning.canonical()!r}"
        )
    return {"conditioning": conditioning}


class SamplingPipeline:
    """Engine-agnostic sampling pipeline.

    Orchestrates: temperature -> entropy fetch -> amplification -> CDF selection.
    Operates on 1-D numpy arrays. Has no dependency on any inference engine.

    All components are injected via the constructor. Use ``build_pipeline()``
    for the standard construction path.
    """

    def __init__(
        self,
        entropy_source: EntropySource,
        amplifier: SignalAmplifier,
        strategy: TemperatureStrategy,
        selector: TokenSelector,
        sampling_logger: SamplingLogger,
        config: QRSamplerConfig,
    ) -> None:
        """Initialize the pipeline with all required components.

        Args:
            entropy_source: Source of random bytes (may be a FallbackEntropySource).
            amplifier: Signal amplification algorithm.
            strategy: Temperature computation strategy.
            selector: CDF-based token selector.
            sampling_logger: Diagnostic logger.
            config: Default configuration for this pipeline.
        """
        self._entropy_source = entropy_source
        self._amplifier = amplifier
        self._strategy = strategy
        self._selector = selector
        self._sampling_logger = sampling_logger
        self._config = config
        self._default_config_hash = config_hash(config)
        # Lazily-built local zscore_mean amplifier for the degraded
        # server-draw path (see ``_draw_fallback_amplifier``), keyed by the
        # config fields it freezes so a per-request override cannot poison
        # the cache for later requests.
        self._draw_fallback_amp: SignalAmplifier | None = None
        self._draw_fallback_amp_key: tuple[float, float, float] | None = None
        # Last (gate_open, gate_boost, coherence_valid) published to the
        # cross-process status file — writes happen only on change (plus a
        # slow heartbeat so readers can apply a staleness bound) so the
        # hot path never pays a file write per token in steady state.
        # Guarded by a lock: the engine adapter samples batch rows on
        # concurrent worker threads that share this pipeline.
        self._last_gate_status: tuple[bool, float, bool] | None = None
        self._last_gate_write_monotonic: float = 0.0
        self._gate_status_lock = threading.Lock()

    def sample_token(
        self,
        logits: np.ndarray,
        config: QRSamplerConfig | None = None,
        amplifier: SignalAmplifier | None = None,
        strategy: TemperatureStrategy | None = None,
        config_hash_str: str | None = None,
        prefetch_ctx: PrefetchContext | None = None,
        build_onehot: bool = True,
        entropy_source: EntropySource | None = None,
        want_candidates: bool = False,
        draw_ctx: DrawContext | None = None,
    ) -> SamplingResult:
        """Sample a single token from a 1-D logit array.

        Runs the full pipeline: temperature -> entropy -> amplify -> select
        -> fire next prefetch -> one-hot numpy -> diagnostic record -> log.

        Args:
            logits: 1-D numpy array of shape ``(vocab_size,)``.
            config: Per-request config override (``None`` = use default).
            amplifier: Per-request amplifier override (``None`` = use default).
            strategy: Per-request strategy override (``None`` = use default).
            config_hash_str: Pre-computed hash (``None`` = compute from config).
            prefetch_ctx: Per-request pipelined-entropy context. When its
                ``ticket`` is set, this token's entropy was already fired
                at the previous token's selection and is redeemed here
                (blocking only for the residual wait). After selection a
                new prefetch is fired for the NEXT token and returned via
                ``SamplingResult.next_ticket``. ``None`` = fully serial.
            build_onehot: When ``False``, skip building the numpy one-hot
                array (``SamplingResult.one_hot`` is ``None``). Engine
                adapters that write the one-hot directly into their own
                tensors pass ``False`` to avoid a vocab-size allocation +
                fill per token.
            entropy_source: Per-request entropy source override (``None``
                = use the pipeline's source). Carries the deterministic
                lane's per-request ``SeededPrngSource`` (mirroring the
                config/amplifier/strategy override pattern), so a seeded
                request rides the DEFAULT pipeline while every fetch in
                this call goes to its own keyed source. An override is
                never the pipeline's ``FallbackEntropySource``, so the
                fallback-detection bookkeeping below is naturally inert
                for it.
            draw_ctx: The per-token draw context (reply id, token index,
                seed, card pin, reference, class) the engine adapter built for
                this fetch. Its conditioning is ignored: the pipeline sets
                it from the active config. ``None`` = a plain context.

        Returns:
            SamplingResult with ``token_id``, optional ``one_hot`` numpy
            array, ``record`` for diagnostics, and ``next_ticket``.
        """
        t_start_ns = time.perf_counter_ns()
        # The record's timestamp is wall-clock time (a reader bins tokens of
        # several requests, engine runs and machines by it); the durations
        # below come from the monotonic counter.
        t_wall_ns = time.time_ns()

        # Resolve per-request overrides.
        active_config = config if config is not None else self._config
        active_amplifier = amplifier if amplifier is not None else self._amplifier
        active_strategy = strategy if strategy is not None else self._strategy
        active_source = entropy_source if entropy_source is not None else self._entropy_source
        hash_str = config_hash_str if config_hash_str is not None else self._default_config_hash

        # --- 1. Compute temperature ---
        t_stage = time.perf_counter_ns()
        temp_result = active_strategy.compute_temperature(logits, active_config)
        temperature_ms = (time.perf_counter_ns() - t_stage) / 1_000_000.0

        # Per-token min-p: HVH-Drift publishes a value via diagnostics; other
        # strategies omit the key, so fall back to the config-level default.
        min_p = float(temp_result.diagnostics.get("min_p", active_config.min_p_base))

        # --- 2. Collect entropy (pipelined redeem or serial just-in-time) ---
        # Two shapes: the local byte path (fetch bytes, amplify locally)
        # and the server-draw path (one PurityService round trip returns
        # the uniform u directly, so stages 2-3 collapse into the fetch).
        t_fetch_start = time.perf_counter_ns()
        entropy_is_fallback = False
        entropy_source_name = active_source.name
        ticket = prefetch_ctx.ticket if prefetch_ctx is not None else None

        draw_mode = bool(getattr(active_amplifier, "requires_server_draw", False))
        # Conditioning rides the byte path only (config validation refuses
        # it together with the server-draw amplifier).
        cond_kwargs = {} if draw_mode else conditioning_kwargs(active_config, active_source)
        draw_meta: DrawMeta | None = None
        raw_bytes: bytes | None = None
        byte_meta: ByteMeta = EMPTY_BYTE_META
        u_value: float = 0.0  # always overwritten below
        # The draw context of this fetch, with the config's conditioning and
        # raw reference. ``ideal`` asks the server for nothing, so it travels
        # as "" and the request is exactly what it was before the field.
        byte_ctx = replace(
            draw_ctx if draw_ctx is not None else PLAIN_CONTEXT,
            conditioning=cond_kwargs["conditioning"] if cond_kwargs else PLAIN_CONTEXT.conditioning,
            reference=(
                active_config.reference
                if active_config.reference in CONFIRMED_REFERENCES and not draw_mode
                else ""
            ),
        )

        if draw_mode:
            try:
                u_value, draw_meta = active_source.get_draw(
                    active_config.draw_block_bytes,
                    active_config.draw_source_id,
                    ticket,
                )
            except EntropyUnavailableError:
                if active_config.fallback_mode == "error":
                    raise
                # Degrade fail-safe: fallback BYTES + a local zscore_mean
                # amplifier (built lazily below). draw_meta stays None and
                # the observe_draw_meta hook below fires with None, so a
                # coherence-gate strategy clears its stored evidence and
                # holds exactly T_base — a dead PurityService yields a
                # boring base-temperature model, never a fabricated signal.
                raw_bytes = active_source.get_random_bytes(active_config.sample_count)
        else:
            # The draw context rides every byte fetch (redeeming a prefetch
            # ticket or serial). A source that knows nothing of it serves a
            # plain context through the base class default.
            raw_bytes, byte_meta = active_source.get_bytes(
                active_config.sample_count, byte_ctx, ticket
            )

        # Detect if fallback was used (byte fetches only — the wrapper's
        # bookkeeping means "who provided BYTES"; draws are primary-only).
        # A per-request override (deterministic lane) is never a
        # FallbackEntropySource, so this guard is inert for it.
        if raw_bytes is not None and isinstance(active_source, FallbackEntropySource):
            entropy_source_name = active_source.last_source_used
            entropy_is_fallback = active_source.last_source_used != active_source.primary_name
        if draw_mode and raw_bytes is not None:
            # The draw itself failed: this token is degraded regardless of
            # which source ultimately provided the substitute bytes.
            entropy_is_fallback = True

        t_fetch_end = time.perf_counter_ns()
        entropy_fetch_ms = (t_fetch_end - t_fetch_start) / 1_000_000.0

        # Duck-typed strategy hook (precedent: ``begin_thought``). Fired
        # after EVERY draw-mode fetch — with the DrawMeta on success, with
        # None on a degraded draw (clearing stale evidence so an outage
        # hard-resets the gate). Since temperature is stage 1, meta
        # observed at token t first affects token t+1 — the one-draw lag
        # is structural, not simulated.
        if draw_mode and hasattr(active_strategy, "observe_draw_meta"):
            active_strategy.observe_draw_meta(draw_meta)

        # --- 3. Amplify to uniform float (byte path only) ---
        t_stage = time.perf_counter_ns()
        amp_result: AmplificationResult | None = None
        # The raw reference the server applied and confirmed (the source
        # refused the bytes otherwise). A fallback token has none: its
        # ByteMeta is empty, and it is compared with the ideal byte.
        reference: Reference | None = None
        if byte_ctx.reference and byte_meta.ref_applied and not entropy_is_fallback:
            reference = Reference(
                mean=byte_meta.ref_mean, se=byte_meta.ref_se, kind=byte_meta.ref_applied
            )
        if raw_bytes is not None:
            local_amplifier = (
                self._draw_fallback_amplifier(active_config) if draw_mode else active_amplifier
            )
            amp_result = (
                local_amplifier.amplify(raw_bytes)
                if reference is None
                else local_amplifier.amplify(raw_bytes, reference)
            )
            u_value = amp_result.u
        amplify_ms = (time.perf_counter_ns() - t_stage) / 1_000_000.0

        # --- 4. Select token via CDF ---
        # Duck-typed distribution seam (precedent: the per-token ``min_p``
        # diagnostic): a strategy whose output distribution is not
        # ``softmax(logits / T)`` for any scalar T (e.g. the
        # mixture-of-temperatures family) publishes fully transformed
        # logits under ``diagnostics["transformed_logits"]``; the selector
        # then operates on those (with the strategy-returned temperature —
        # 1.0 for a pre-mixed distribution) instead of the raw logits.
        # Absent the key, behavior is byte-identical to the pre-seam
        # pipeline. Shannon entropy in the record always describes the RAW
        # distribution — the strategy contract is unchanged.
        transformed = temp_result.diagnostics.get("transformed_logits")
        selector_logits: np.ndarray = transformed if transformed is not None else logits

        t_stage = time.perf_counter_ns()
        selection = self._selector.select(
            selector_logits,
            temp_result.temperature,
            active_config.top_k,
            active_config.top_p,
            u_value,
            min_p=min_p,
            truncate_first=active_config.truncate_first,
            want_candidates=want_candidates,
        )
        select_ms = (time.perf_counter_ns() - t_stage) / 1_000_000.0

        # Duck-typed selection-feedback hook (precedent:
        # ``observe_draw_meta``): per-request stateful strategies that
        # condition on the emitted-token history (e.g. ring_buffer_ar)
        # receive the token id selected for THIS step, so history observed
        # at token t first affects token t+1 — a structural one-token lag,
        # mirroring the draw-meta hook.
        if hasattr(active_strategy, "observe_selected_token"):
            active_strategy.observe_selected_token(selection.token_id)

        # --- 5. Commit-then-fetch: fire the NEXT token's entropy NOW ---
        # The selection event for this token just happened, so a request
        # fired here is causally after it — and overlaps the engine's next
        # forward pass instead of stalling it. The nonce commits to the
        # token id selected above, making the ordering verifiable from the
        # server's sequence_id echo.
        next_ticket = None
        if prefetch_ctx is not None and active_config.entropy_prefetch:
            next_nonce = derive_commit_nonce(
                prefetch_ctx.salt, prefetch_ctx.step + 1, selection.token_id
            )
            if draw_mode:
                # Same commitment chain, draw-shaped request. Fired even on
                # a degraded token: prefetch_draw never raises, and the next
                # token then retries the draw path (serially if this yields
                # None), so recovery is automatic.
                next_ticket = active_source.prefetch_draw(
                    active_config.draw_block_bytes,
                    active_config.draw_source_id,
                    next_nonce,
                )
            else:
                next_ticket = active_source.prefetch_bytes(
                    active_config.sample_count,
                    next_nonce,
                    byte_ctx.at(byte_ctx.token_index + 1),
                )

        # --- 6. Build one-hot numpy array (optional) ---
        one_hot: np.ndarray | None = None
        if build_onehot:
            vocab_size = len(logits)
            one_hot = np.full(vocab_size, float("-inf"), dtype=np.float32)
            one_hot[selection.token_id] = 0.0

        # --- 7. Build diagnostic record ---
        t_end_ns = time.perf_counter_ns()
        total_sampling_ms = (t_end_ns - t_start_ns) / 1_000_000.0

        # Pipelined-entropy verification diagnostics, populated by the
        # source at redemption time (None on the serial path).
        prefetch_hit = getattr(ticket, "hit", None) if ticket is not None else None
        ticket_nonce = getattr(ticket, "nonce", 0) if ticket is not None else 0
        echo_verified = getattr(ticket, "echo_verified", None) if ticket is not None else None
        server_ts_ns = getattr(ticket, "server_timestamp_ns", None) if ticket is not None else None

        # Amplification statistics: byte path from the amplifier's
        # diagnostics; draw path from the server's DrawMeta. On the draw
        # path no byte mean exists, so sample_mean is the documented
        # ``math.nan`` sentinel and z_score is the server-integrated z.
        if amp_result is not None:
            sample_mean = float(amp_result.diagnostics.get("sample_mean", 0.0))
            z_score = float(amp_result.diagnostics.get("z_score", 0.0))
            sample_count: int | None = len(raw_bytes) if raw_bytes is not None else None
        else:
            assert draw_meta is not None  # draw succeeded: u_value + meta set
            sample_mean = math.nan
            z_score = draw_meta.z
            sample_count = None

        # The selected token's cumulative bracket and, when asked for, the
        # candidate list. A greedy selection (temperature <= 0) has one
        # candidate holding the whole distribution.
        select_diag = selection.diagnostics
        candidates = select_diag.get("candidates")
        if select_diag.get("greedy"):
            bracket_lo: float | None = 0.0
            bracket_hi: float | None = 1.0
            if want_candidates:
                candidates = [(selection.token_id, 1.0)]
        else:
            bracket_lo = select_diag.get("cdf_lo")
            bracket_hi = select_diag.get("cdf_hi")

        # Optional HVH-Drift / preset diagnostics. ``.get`` returns ``None``
        # for non-HVH strategies and pre-Step-2 selectors that omit min_p_used.
        temp_diag = temp_result.diagnostics
        record = TokenSamplingRecord(
            timestamp_ns=t_wall_ns,
            entropy_fetch_ms=entropy_fetch_ms,
            total_sampling_ms=total_sampling_ms,
            entropy_source_used=entropy_source_name,
            entropy_is_fallback=entropy_is_fallback,
            sample_mean=sample_mean,
            z_score=z_score,
            u_value=u_value,
            temperature_strategy=active_config.temperature_strategy,
            shannon_entropy=temp_result.shannon_entropy,
            temperature_used=temp_result.temperature,
            token_id=selection.token_id,
            token_rank=selection.token_rank,
            token_prob=selection.token_prob,
            num_candidates=selection.num_candidates,
            config_hash=hash_str,
            # The distribution the draw selected from, whatever served the
            # bytes: a fallback token carries it as well.
            choice_entropy=selection.choice_entropy,
            varentropy=temp_diag.get("varentropy"),
            min_p_used=selection.diagnostics.get("min_p_used"),
            preset_active=active_config.preset,
            h_ema=temp_diag.get("h_ema"),
            vh_ema=temp_diag.get("vh_ema"),
            entropy_prefetch_hit=prefetch_hit,
            entropy_nonce=f"{ticket_nonce:016x}" if ticket_nonce else None,
            entropy_echo_verified=echo_verified,
            entropy_server_timestamp_ns=server_ts_ns,
            temperature_ms=temperature_ms,
            amplify_ms=amplify_ms,
            select_ms=select_ms,
            draw_z=draw_meta.z if draw_meta is not None else None,
            draw_coherence_z=draw_meta.coherence_z if draw_meta is not None else None,
            draw_coherence_valid=draw_meta.coherence_valid if draw_meta is not None else None,
            draw_coherence_r=draw_meta.coherence_r if draw_meta is not None else None,
            purity_label=draw_meta.purity_label if draw_meta is not None else None,
            integrated_bytes=draw_meta.integrated_bytes if draw_meta is not None else None,
            integrator=draw_meta.integrator if draw_meta is not None else None,
            draw_source_id=draw_meta.source_id if draw_meta is not None else None,
            gate_open=temp_diag.get("gate_open"),
            gate_boost=temp_diag.get("gate_boost"),
            cdf_lo=bracket_lo,
            cdf_hi=bracket_hi,
            top_entries=_as_entries(candidates),
            # What the entropy server did to THIS token's bytes. A token
            # served by the local fallback source was not conditioned.
            conditioning=(
                cond_kwargs["conditioning"].canonical()
                if cond_kwargs and not entropy_is_fallback
                else None
            ),
            sample_count=sample_count,
            # Who served this token's bytes, as the server reported it.
            # A fallback token has an empty ByteMeta, hence None.
            entropy_device=byte_meta.device_id or None,
            keying=byte_meta.keying or None,
            **_reference_fields(
                active_config,
                amp_result,
                reference,
                byte_meta,
                byte_path=not draw_mode and not entropy_is_fallback,
            ),
        )

        # --- 8. Log ---
        self._sampling_logger.log_token(record)
        self._publish_gate_status(record)

        return SamplingResult(
            token_id=selection.token_id,
            one_hot=one_hot,
            record=record,
            next_ticket=next_ticket,
            draw_meta=draw_meta,
        )

    def _publish_gate_status(self, record: TokenSamplingRecord) -> None:
        """Publish the latest gate fields to the cross-process status file.

        FR-T3 enabler: only active when a coherence gate produced gate
        diagnostics (``record.gate_open is not None``); writes on state
        change plus a slow heartbeat (``_GATE_STATUS_HEARTBEAT_S``) so
        out-of-process readers can treat an old ``updated_at`` stamp as
        stale (a dead sampler must not leave ``gate_open: true`` behind
        forever). ``write_gate_status`` itself never raises — telemetry
        must not add failure modes to the sampling hot path.
        """
        if record.gate_open is None:
            return
        current = (
            bool(record.gate_open),
            float(record.gate_boost or 0.0),
            bool(record.draw_coherence_valid or False),
        )
        with self._gate_status_lock:
            now = time.monotonic()
            heartbeat_due = now - self._last_gate_write_monotonic >= _GATE_STATUS_HEARTBEAT_S
            if current == self._last_gate_status and not heartbeat_due:
                return
            from qr_sampler.telemetry.status_file import write_gate_status

            write_gate_status(
                gate_open=current[0],
                gate_boost=current[1],
                coherence_valid=current[2],
            )
            self._last_gate_status = current
            self._last_gate_write_monotonic = now

    def _draw_fallback_amplifier(self, config: QRSamplerConfig) -> SignalAmplifier:
        """The lazily-built local amplifier for the degraded draw path.

        A plain config-derived ``zscore_mean``, cached on the pipeline —
        the degradation path must not pay a construction per token during
        a sustained PurityService outage. The cache is keyed by the config
        fields ``ZScoreMeanAmplifier`` freezes at construction, so a
        per-request override that happens to degrade first cannot poison
        the amplifier used by later (differently-configured) requests.
        """
        key = (
            float(config.population_mean),
            float(config.population_std),
            float(config.uniform_clamp_epsilon),
        )
        if self._draw_fallback_amp is None or self._draw_fallback_amp_key != key:
            from qr_sampler.amplification.zscore import ZScoreMeanAmplifier

            self._draw_fallback_amp = ZScoreMeanAmplifier(config)
            self._draw_fallback_amp_key = key
        return self._draw_fallback_amp

    @property
    def entropy_source(self) -> EntropySource:
        """The active entropy source (may be a FallbackEntropySource wrapper)."""
        return self._entropy_source

    @property
    def amplifier(self) -> SignalAmplifier:
        """The default signal amplifier for this pipeline."""
        return self._amplifier

    @property
    def strategy(self) -> TemperatureStrategy:
        """The default temperature strategy for this pipeline."""
        return self._strategy

    @property
    def default_config(self) -> QRSamplerConfig:
        """The default configuration for this pipeline."""
        return self._config

    @property
    def sampling_logger(self) -> SamplingLogger:
        """The diagnostic logger for this pipeline."""
        return self._sampling_logger

    def close(self) -> None:
        """Release entropy source resources."""
        self._entropy_source.close()
