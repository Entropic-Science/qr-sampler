"""Data types for the diagnostic logging subsystem."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class TokenSamplingRecord:
    """Immutable record of a single token sampling event.

    Captures all information about one token's sampling pipeline execution
    for diagnostic analysis and weak-signal integration research.

    Attributes:
        timestamp_ns: Wall-clock time of sampling (nanoseconds since epoch).
        entropy_fetch_ms: Time to fetch entropy (milliseconds).
        total_sampling_ms: Total time for the full sampling pipeline (ms).
        entropy_source_used: Name of the entropy source that provided bytes.
        entropy_is_fallback: True if a fallback source was used.
        sample_mean: Mean of raw entropy bytes (expected ~127.5 unbiased).
            ``math.nan`` on the server-draw path — no byte mean exists
            when the server integrates the block itself.
        z_score: Z-score from signal amplification (``draw_z`` on the
            server-draw path).
        u_value: Uniform value from amplification, in (0, 1).
        temperature_strategy: Name of the temperature strategy used.
        shannon_entropy: Shannon entropy (nats) of the model's distribution
            as the temperature strategy saw it, before the sampler acts: no
            temperature, no truncation. It describes the model.
        temperature_used: Final temperature applied.
        token_id: Vocabulary index of the selected token.
        token_rank: Rank of selected token (0 = most probable).
        token_prob: Probability of the selected token.
        num_candidates: Number of tokens surviving filtering.
        choice_entropy: Effective choice entropy ``-sum q ln q`` (nats) of the
            final distribution the draw selected from, after temperature,
            min-p, top-k, top-p and renormalisation; ``exp`` of it is the
            effective number of choices. 0.0 with one candidate (and on the
            greedy path). It describes what the draw could move, unlike
            ``shannon_entropy``, and it does not depend on ``u`` or on which
            source served the bytes, so a fallback token carries it too.
        config_hash: 16-char SHA-256 prefix of the active config.
        varentropy: Varentropy ``VH`` of the logit distribution (HVH-Drift only).
        min_p_used: Effective per-token min-p threshold applied by the selector.
        preset_active: Name of the active preset (env-var derived), if any.
        h_ema: Smoothed entropy EMA after the current update (HVH-Drift only).
        vh_ema: Smoothed varentropy EMA after the current update (HVH-Drift only).
        entropy_prefetch_hit: ``True`` when this token's entropy arrived via
            a pipelined prefetch fired at the previous token's selection
            (round trip overlapped the forward pass); ``False`` when a
            prefetch was attempted but redeemed via the serial fallback;
            ``None`` when no prefetch was in play (serial mode / non-async
            source).
        entropy_nonce: Hex form of the 63-bit commitment nonce carried in
            the request's ``sequence_id`` field (pipelined path only).
            Derived from the previously selected token — see
            ``qr_sampler.core.pipeline.derive_commit_nonce``.
        entropy_echo_verified: ``True`` when the server echoed the nonce
            back, cryptographically binding this entropy to a request that
            could only exist after the previous token's selection.
        entropy_server_timestamp_ns: Server-reported physical generation
            timestamp (``generation_timestamp_ns``), when provided.
        draw_z: Server-integrated draw statistic z (server-draw mode only;
            equals ``z_score`` on the draw path). ``None`` elsewhere.
        draw_coherence_z: Fisher coherence statistic reported with the
            draw; meaningless unless ``draw_coherence_valid``.
        draw_coherence_valid: Whether the server's coherence monitor had a
            fresh value for this draw (``False``/``None`` => ignore the
            coherence numbers).
        draw_coherence_r: Peak lag-scanned Pearson r behind
            ``draw_coherence_z``.
        purity_label: Canonical purity label of the serving source.
        integrated_bytes: Raw bytes the server integrated into this draw.
        integrator: Server-side integrator registry name (e.g. ``bit_z``).
        draw_source_id: The SERVING source id echoed by the server.
        gate_open: Whether the coherence gate applied a positive
            temperature boost this token (coherence_gate strategy only).
        gate_boost: The EMA-smoothed temperature boost applied pre-inner
            strategy (coherence_gate strategy only).
        sample_count: Bytes the amplifier read for this token.
        entropy_device: The card or control that served the bytes, as the
            entropy server reported it.
        keying: How a server control keyed the block (``seed``, ``reply``,
            ``nonce``).
        ref_kind: The raw reference the request asked for (``ideal``,
            ``frozen``, ``sliding``).
        ref_applied: The reference that drove this token's ``u``
            (``sliding`` asked and ``frozen`` applied is the cold start).
        ref_mean: The mean ``z`` was computed with.
        ref_se: The standard error ``z`` was computed with.
        z_frozen: The server's ``z`` against the card's frozen baseline.
        z_sliding: The server's ``z`` against its sliding window.
        ref_fingerprint: SHA-256 of the fingerprint behind ``z_frozen``.
        ref_window: The server's window length W.
        ref_fill: Draws in the window for this draw.
    """

    # Timing
    timestamp_ns: int
    entropy_fetch_ms: float
    total_sampling_ms: float

    # Entropy source
    entropy_source_used: str
    entropy_is_fallback: bool

    # Signal amplification
    sample_mean: float
    z_score: float
    u_value: float

    # Temperature
    temperature_strategy: str
    shannon_entropy: float
    temperature_used: float

    # Selection
    token_id: int
    token_rank: int
    token_prob: float
    num_candidates: int

    # Config snapshot
    config_hash: str

    # Effective choice entropy of the distribution the draw selected from
    # (nats). The pipeline always sets it; ``None`` only on a record built
    # elsewhere that never saw a selection.
    choice_entropy: float | None = field(default=None)

    # Optional HVH-Drift / preset diagnostics. ``None`` for non-HVH strategies
    # so existing call sites and downstream consumers stay backward-compatible.
    varentropy: float | None = field(default=None)
    min_p_used: float | None = field(default=None)
    preset_active: str | None = field(default=None)
    h_ema: float | None = field(default=None)
    vh_ema: float | None = field(default=None)

    # Pipelined-entropy verification diagnostics. ``None`` on the serial
    # path so existing consumers stay backward-compatible.
    entropy_prefetch_hit: bool | None = field(default=None)
    entropy_nonce: str | None = field(default=None)
    entropy_echo_verified: bool | None = field(default=None)
    entropy_server_timestamp_ns: int | None = field(default=None)

    # iter-55: per-stage timing breakdown of the sampling pipeline, used
    # by the adapter's rolling perf aggregate (/health/entropy "perf"
    # block) to attribute per-token cost. ``entropy_fetch_ms`` above
    # remains the entropy stage's share.
    temperature_ms: float | None = field(default=None)
    amplify_ms: float | None = field(default=None)
    select_ms: float | None = field(default=None)

    # Server-integrated draw diagnostics (qr_purity.PurityService). ``None``
    # on the local byte-amplification path (and on the degraded-draw path,
    # where no DrawMeta exists) so existing consumers stay
    # backward-compatible — same precedent as the prefetch block above.
    draw_z: float | None = field(default=None)
    draw_coherence_z: float | None = field(default=None)
    draw_coherence_valid: bool | None = field(default=None)
    draw_coherence_r: float | None = field(default=None)
    purity_label: str | None = field(default=None)
    integrated_bytes: int | None = field(default=None)
    integrator: str | None = field(default=None)
    draw_source_id: str | None = field(default=None)

    # Coherence-gate temperature diagnostics, copied from the strategy's
    # TemperatureResult diagnostics when present (coherence_gate only).
    gate_open: bool | None = field(default=None)
    gate_boost: float | None = field(default=None)

    # The selected token's bracket in the cumulative distribution: the
    # token is the one whose ``[cdf_lo, cdf_hi)`` holds ``u_value``.
    cdf_lo: float | None = field(default=None)
    cdf_hi: float | None = field(default=None)
    # Every candidate after temperature and truncation as
    # ``(token_id, probability)``, most probable first. Filled only when
    # the caller asked for it (the token log does, for the first token).
    top_entries: tuple[tuple[int, float], ...] | None = field(default=None)

    # Canonical string of the conditioning the entropy server applied to
    # this token's bytes (e.g. ``aes128;00000000000000000000000000000000;80``). ``None``
    # for raw bytes, for the server-draw path, and for a token the local
    # fallback source served.
    conditioning: str | None = field(default=None)

    # Bytes the amplifier read for this token (the draw size). ``None`` on
    # the server-draw path, where no bytes reach the engine.
    sample_count: int | None = field(default=None)
    # What the entropy server reported with the bytes (spec 6.3, 8.4):
    # ``entropy_device`` is the card or control that served (its
    # ``device_id``), ``keying`` how a control keyed the block (``seed``,
    # ``reply`` or ``nonce``). ``None`` when the server reported none, and
    # always for a token the local fallback source served.
    entropy_device: str | None = field(default=None)
    keying: str | None = field(default=None)

    # The raw reference (spec 5.6, R34). ``ref_kind`` is what was asked,
    # ``ref_applied`` what drove ``u``; ``ref_mean`` / ``ref_se`` are the
    # numbers ``u = Phi((sample_mean - ref_mean) / ref_se)`` was computed
    # with, so ``u`` can be recomputed from the record. ``z_frozen``,
    # ``z_sliding``, ``ref_fingerprint``, ``ref_window`` and ``ref_fill`` are
    # what the entropy server reported for a raw read of a source it tracks,
    # whichever reference was asked (``None`` where it sent none;
    # ``z_sliding`` also while its window is empty). A token served by the
    # local fallback source, or on the server-draw path, carries none of them.
    ref_kind: str | None = field(default=None)
    ref_applied: str | None = field(default=None)
    ref_mean: float | None = field(default=None)
    ref_se: float | None = field(default=None)
    z_frozen: float | None = field(default=None)
    z_sliding: float | None = field(default=None)
    ref_fingerprint: str | None = field(default=None)
    ref_window: int | None = field(default=None)
    ref_fill: int | None = field(default=None)
