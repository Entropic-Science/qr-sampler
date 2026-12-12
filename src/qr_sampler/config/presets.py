"""Named sampling presets.

A preset is a named bundle of per-request overrides. Two built-ins ship
with qr-sampler:

- ``creative_sampling``: GDT bell-lift dynamic temperature + min-p (the
  V7_GDT_R05_02 winner from qr-llm-research/dynamic-temperature-sampling).
  Experimental.
- ``normal_t1``: vanilla fixed temperature 1.0 baseline.

Resolution flow (engine-agnostic; see CLAUDE.md invariant 15):

1. A caller supplies ``qr_preset=<name>`` in ``extra_args`` (per-request),
   or sets ``QR_PRESET=<name>`` in the environment (process default,
   ingested via ``QRSamplerConfig.preset``).
2. ``resolve_config`` calls :func:`expand_extra_args` before
   ``validate_extra_args`` runs. The preset's field overrides are merged
   underneath any caller-supplied ``qr_*`` keys (caller wins per FR-10),
   and ``qr_preset`` is stripped from the output.
3. The resulting ``qr_*`` dict flows through the usual
   ``validate_extra_args`` -> ``PER_REQUEST_FIELDS`` merge path.

``BUILTIN_PRESETS`` is the runtime source of truth (CLAUDE.md invariant
16: profile YAML in ``profiles/presets/`` is documentation only; a
sync test guards against drift).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from qr_sampler.exceptions import ConfigValidationError

if TYPE_CHECKING:
    from qr_sampler.config.model import QRSamplerConfig

#: Preset-name constants for the three qthought lanes, re-exported via
#: ``qr_sampler.contract`` as the canonical spelling qthought binds against
#: (rather than hand-copied string literals that could drift from the keys
#: below).
PRESET_QTHOUGHT: Final[str] = "qthought"
PRESET_QTHOUGHT_THINK: Final[str] = "qthought_think"
PRESET_QTHOUGHT_VOICE: Final[str] = "qthought_voice"
PRESET_QTHOUGHT_PURITY: Final[str] = "qthought_purity"

# Single source of truth for preset -> field-override mapping.
# Keys are field names (no ``qr_`` prefix); values are the override values.
# ``resolve_preset`` adds the ``qr_`` prefix when projecting into extra_args.
BUILTIN_PRESETS: dict[str, dict[str, Any]] = {
    # V7_HVD_R02_00 "HVD champion" from qr-llm-research
    # dynamic-temperature-sampling (v7 program): the program champion —
    # mean +1.25 creative margin over THREE independent anchor snapshots
    # (+1.17 r02 / +1.56 r03 / +1.01 r04), the only config replicated that
    # many times. hvh_drift under the v7-aligned semantics (drift vs the
    # PREVIOUS EMA — the engine implements exactly this): sustained heat
    # self-limits because the EMA absorbs it and dH -> 0, and min-p scales
    # with live entropy (0.039 + 0.03*H ~= 0.10 in ordinary prose).
    # Knobs pinned verbatim from finalists_v7.json qr_args, all nine, so
    # the preset is insulated from config-model default drift.
    # Replaced the V7_GDT_R05_02 GDT bell-lift on 2026-08-26 after it went
    # incoherent on Qwen3.8-PrismaAQUA (tuned at the t_peak=1.5 family
    # coherence cliff on Qwen3.6 — the tuning did not transfer).
    # 2026-11-02 Qwen3.8 retune: hvh_t_base 1.53 -> 1.3 (one static-ladder step
    # cooler; the champion was never re-measured on Qwen3.8 and r07 put the new
    # model's coherence cliff at T~1.6, not ~1.8). Other eight knobs verbatim.
    # Experimental — see profiles/presets/creative_sampling.yaml for origin.
    "creative_sampling": {
        "temperature_strategy": "hvh_drift",
        "hvh_t_base": 1.3,
        "hvh_alpha_h": 0.3,
        "hvh_alpha_vh": -0.2,
        "hvh_gamma_dh": 1.0,
        "hvh_delta_dvh": 0.5,
        "hvh_lambda_ema": 0.02,
        "hvh_min_p_base": 0.039045,
        "hvh_kappa_h": 0.03,
        "hvh_nu_dh": 0.02,
        "top_k": 0,
        "top_p": 1.0,
    },
    # Vanilla T=1 baseline (quantum entropy still drives selection).
    "normal_t1": {
        "temperature_strategy": "fixed",
        "fixed_temperature": 1.0,
        "top_k": 0,
        "top_p": 1.0,
    },
    # Lighter chat lane for owui and any future external caller. Fresh quantum
    # entropy drives selection (entropy_source_type=quantum_grpc via the local
    # zscore_mean amplifier — a plain per-token byte fetch + z-score, NOT the
    # server-integrated qr_purity draw), under a plain fixed T=1 with no
    # truncation. Deliberately carries NO coherence_gate: the cross-device
    # coherence statistic is a qthought scientific-lineage concern, not a
    # general chatbot one, so this lane never asks the server for the coherence
    # triple and never boosts temperature. This preset is NOT scientific
    # lineage and is referenced by the plain qr_preset string, so it does not
    # cross contract.py.
    "chat_light": {
        "entropy_source_type": "quantum_grpc",
        "signal_amplifier_type": "zscore_mean",
        "temperature_strategy": "fixed",
        "fixed_temperature": 1.0,
        "top_k": 0,
        "top_p": 1.0,
    },
    # Deterministic control lane (docs/determinism.md §5.3): a counter-based
    # per-request PRNG replaces the quantum stream, so bytes are a pure
    # function of (qr_seed, token index) — reproducible independent of
    # batching, thread order, and concurrent traffic. Pins the whole
    # deterministic envelope: stateless zscore_mean amplifier (no
    # calibration draws), STATIC temperature (stateless ⇒ preemption-proof),
    # no prefetch, and a FULLY untruncated distribution: top_k/top_p AND
    # min_p_base/truncate_first are pinned explicitly so an env-level
    # QR_MIN_P_BASE / QR_TRUNCATE_FIRST cannot silently truncate or reorder
    # a lane documented as untruncated (normal_t1 pins only top_k/top_p and
    # inherits those env knobs — deliberate difference: this lane's whole
    # envelope must resolve identically on every deployment). The preset
    # deliberately carries NO seed — the seed always arrives as its own
    # per-request qr_seed (a request with this preset and no qr_seed fails
    # validation loudly).
    # CAVEAT: same seed ⇒ same u sequence and same token GIVEN the logits;
    # bitwise-identical replies additionally need deterministic logits
    # (batch-invariant engine or Tier-2 serialized replay — see
    # profiles/presets/deterministic_prng.yaml and docs/determinism.md §5.5).
    # NOT scientific lineage; referenced by the plain qr_preset string, so
    # it does not cross contract.py.
    "deterministic_prng": {
        "entropy_source_type": "seeded_prng",
        "signal_amplifier_type": "zscore_mean",
        "zscore_calibration_samples": 0,
        "temperature_strategy": "fixed",
        "fixed_temperature": 1.0,
        "entropy_prefetch": False,
        "top_k": 0,
        "top_p": 1.0,
        "min_p_base": 0.0,
        "truncate_first": False,
    },
    # Qthought decode lane (qr_sampler.qthought.QthoughtRoller). The grammar
    # makes one full-size entropy fetch per case-frame decision, each reduced to
    # a uniform via the amplifier — same shape as one token-sampling step's
    # entropy half. Pins the quantum source and the optional thought-level
    # amplifier (zscore_thought) so a per-thought aggregate bias rides alongside
    # the unchanged per-decision draws; the lineage is explicit in config_hash.
    # Qthought decode lane (the QthoughtRoller). Every grammar decision is now
    # ONE server-integrated draw (qr_purity GetDraw) — a 100 KiB baseline-
    # referenced block the server integrates against the device fingerprint —
    # not a local byte fetch + amplify. The baseline correction happens at the
    # source, so the "acorn" static-bias pinning cannot occur.
    # ``sample_count`` / ``zscore_calibration_samples`` remain ONLY for the
    # labelled degrade fallback: a dead PurityService draw falls back to a
    # calibrated local zscore so a decision is never muted (never silent).
    PRESET_QTHOUGHT: {
        "entropy_source_type": "quantum_grpc",
        "signal_amplifier_type": "server",
        "draw_block_bytes": 102400,
        "sample_count": 10000,
        "zscore_calibration_samples": 200,
    },
    # Qthought REFLECT lane — the private inner-voice / propose-speech completion.
    # Every token rides a server-integrated 100 KiB draw (qr_purity GetDraw) under
    # the coherence-gated EDT temperature. This lane must emit a PARSEABLE
    # ``propose_speech`` tool call, and that constrains BOTH knobs:
    #   * top_k=50 / top_p=0.9 truncation removes the low-probability tail, and
    #   * a COOL/adaptive inner strategy (EDT ~0.7) keeps the structure intact.
    # A hot inner strategy (hvh_drift base 1.45) corrupts the tool call even WITH
    # truncation — under quantum-uniform selection the heat re-introduces garbage
    # tokens → strength parses 0.0 → the mind never speaks. So REFLECT is the
    # coherent lane; SPEAK is the wild one (see below). ``sample_count`` /
    # ``zscore_calibration_samples`` are degrade-fallback only.
    PRESET_QTHOUGHT_THINK: {
        "temperature_strategy": "coherence_gate",
        "coherence_inner_strategy": "edt",
        "edt_base_temp": 0.7,
        "top_k": 50,
        "top_p": 0.9,
        "coherence_threshold": 3.5,
        "coherence_t_boost_max": 0.25,
        "coherence_ema_alpha": 0.3,
        "entropy_source_type": "quantum_grpc",
        "signal_amplifier_type": "server",
        "draw_block_bytes": 102400,
        "sample_count": 6000,
        "zscore_calibration_samples": 200,
    },
    # Qthought SPEAK lane — the user-visible voice. No top_k (the spoken turn is
    # free text with no structure to protect) over server-integrated 100 KiB
    # draws under the coherence-gated EDT temperature — the quantum randomness
    # the entropy affords. The one cut is a top_p=0.95 far-tail guard, taken
    # from qr-llm-owui's creative lane on the shared engine (2026-07-10): an
    # imperfect quantum uniform under an UNtruncated distribution landed in
    # the garbage tail (word salad, premature EOS). Structural top_k/top_p
    # truncation stays on the REFLECT lane only.
    #
    # 2026-12-11: the chat's creative lane (qr-llm-owui, qr-llm-api) has
    # dropped that guard, because AES-128 conditioned draws are uniform and
    # the guard only removed real choices. qr-sampler never sent the chat's
    # guard itself. This qthought preset keeps its own value until qthought
    # decides; changing it would move the preset's config hash.
    #
    # 2026-11-02 Qwen3.8 retune (both qthought lanes + qthought_purity's gate):
    # qr-llm-research r07 re-measured the static ladder on the new checkpoint
    # — coherence at a given T sits ~4-5 points lower and the cliff moved from
    # T≈1.8 to T≈1.6 (one ladder step hotter, `cross_model_report.md`). So
    # edt_base_temp 0.8 → 0.7 and the gate's range is halved
    # (coherence_t_boost_max 0.5 → 0.25): the fully-open gate now tops out at
    # an EDT base of 0.95 instead of 1.3. The gate's threshold / EMA are
    # untouched — it opens as often as before, it just lifts less.
    # ``sample_count`` / ``zscore_calibration_samples`` are degrade-fallback only.
    PRESET_QTHOUGHT_VOICE: {
        "temperature_strategy": "coherence_gate",
        "coherence_inner_strategy": "edt",
        "edt_base_temp": 0.7,
        "top_k": 0,
        "top_p": 0.95,
        "coherence_threshold": 3.5,
        "coherence_t_boost_max": 0.25,
        "coherence_ema_alpha": 0.3,
        "entropy_source_type": "quantum_grpc",
        "signal_amplifier_type": "server",
        "draw_block_bytes": 102400,
        "sample_count": 10000,
        "zscore_calibration_samples": 200,
    },
    # Qthought purity reference lane — the neutral fixed-inner-temperature
    # profile under the same coherence gate and server-integrated 100 KiB draws.
    # The three lanes above are all server-draw now; this remains the plain
    # fixed-temp reference. A draw failure degrades to fallback bytes + a local
    # zscore_mean amplifier (labelled, never silent).
    PRESET_QTHOUGHT_PURITY: {
        "entropy_source_type": "quantum_grpc",
        "signal_amplifier_type": "server",
        "temperature_strategy": "coherence_gate",
        "coherence_inner_strategy": "fixed",
        "fixed_temperature": 1.0,
        "coherence_threshold": 3.5,
        "coherence_t_boost_max": 0.25,
        "coherence_ema_alpha": 0.3,
        "draw_block_bytes": 102400,  # 100 KiB (2026-07: was 1 MiB; latency tranche)
        "top_k": 0,
        "top_p": 1.0,
    },
}


def resolve_preset(preset_name: str, extra_args: dict[str, Any]) -> dict[str, Any]:
    """Expand a preset name into a merged ``qr_*`` extra_args dict.

    Caller's ``qr_*`` keys in ``extra_args`` win over preset defaults
    (FR-10). The ``qr_preset`` key is always stripped from the output.

    Args:
        preset_name: Identifier present in :data:`BUILTIN_PRESETS`.
        extra_args: Per-request extras whose ``qr_*`` keys override the
            preset's defaults. Keys without the ``qr_`` prefix are
            passed through unchanged (they belong to other processors).

    Returns:
        A new dict with preset-derived ``qr_*`` keys merged underneath
        ``extra_args``.

    Raises:
        ConfigValidationError: If ``preset_name`` is not a known preset.
    """
    if preset_name not in BUILTIN_PRESETS:
        raise ConfigValidationError(
            f"Unknown preset {preset_name!r}; known: {sorted(BUILTIN_PRESETS)}"
        )

    overrides = BUILTIN_PRESETS[preset_name]
    merged: dict[str, Any] = {f"qr_{field}": value for field, value in overrides.items()}
    merged.update(extra_args)
    merged.pop("qr_preset", None)
    return merged


def expand_extra_args(
    extra_args: dict[str, Any] | None,
    default_config: QRSamplerConfig,
) -> dict[str, Any]:
    """Expand any preset reference in ``extra_args`` into concrete overrides.

    Resolution priority:

    1. ``qr_preset`` in ``extra_args`` (per-request preset).
    2. ``default_config.preset`` (env-var ``QR_PRESET``).
    3. Pass-through (no preset to expand).

    Args:
        extra_args: Per-request extras as supplied to ``resolve_config``.
        default_config: The base configuration, consulted for
            ``preset`` when no per-request preset is supplied.

    Returns:
        A new dict suitable for the standard ``qr_*`` merge path. The
        ``qr_preset`` key is never present in the returned dict.
    """
    if extra_args is None:
        extra_args = {}

    if "qr_preset" in extra_args:
        preset_name = extra_args["qr_preset"]
        remaining = {key: value for key, value in extra_args.items() if key != "qr_preset"}
        return resolve_preset(preset_name, remaining)

    # Truthiness (not ``is not None``): ``QR_PRESET=""`` in the environment
    # ingests as ``""``, which must mean "no preset" rather than a hard
    # ``Unknown preset ''`` error on every request (review fix 2026-07).
    if default_config.preset:
        return resolve_preset(default_config.preset, extra_args)

    return extra_args
