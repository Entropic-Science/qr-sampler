"""The declarative configuration model for qr-sampler.

Uses pydantic-settings for layered configuration:
init kwargs -> environment variables (QR_*) -> .env file -> field defaults.

Fields are divided into two groups:

- **Infrastructure**: server addresses, timeouts, transport mode, quotas —
  NOT overridable per-request.
- **Sampling parameters**: amplification, temperature, selection, logging —
  overridable per-request via ``SamplingParams.extra_args`` with a ``qr_``
  prefix. A field is per-request if and only if it is declared with
  ``Field(json_schema_extra={"per_request": True})``; the
  :data:`PER_REQUEST_FIELDS` set is DERIVED from that metadata at import
  time, so the declaration on the field is the single source of truth.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from qr_sampler.config.conditioning import (
    DEFAULT_DISCARD_BITS,
    DEFAULT_KEY,
    conditioning_problem,
)
from qr_sampler.exceptions import ConfigValidationError

#: Marker for per-request-overridable fields (see module docstring).
#: ``dict[str, Any]`` keeps it assignable to pydantic's invariant JsonDict.
_PER_REQUEST: dict[str, Any] = {"per_request": True}

#: Deterministic-lane envelope (docs/determinism.md §5.3): amplifiers whose
#: ``u`` is a pure stateless function of the byte block. ``ecdf`` (live
#: calibration array per build) and ``server`` (server-side integration)
#: cannot reproduce ``u`` from the bytes and are excluded.
DETERMINISTIC_LANE_AMPLIFIERS: frozenset[str] = frozenset({"zscore_mean", "zscore_thought"})

#: The raw references a request may name (``qr_reference``, spec 5.3).
#: ``ideal`` compares the draw with the fair byte, as before the field
#: existed; ``frozen`` and ``sliding`` are applied by the entropy server.
REFERENCES: tuple[str, ...] = ("ideal", "frozen", "sliding")

#: The references the entropy server applies and must confirm.
SERVER_REFERENCES: frozenset[str] = frozenset({"frozen", "sliding"})

#: Temperature strategies structurally incompatible with a seeded request:
#: ``coherence_gate`` boosts on live server-computed cross-device coherence,
#: which is unreproducible by construction.
DETERMINISTIC_LANE_FORBIDDEN_STRATEGIES: frozenset[str] = frozenset({"coherence_gate"})

#: Stateful per-request strategies whose internal state does NOT survive an
#: engine preemption re-add (the EMA restarts mid-generation at a
#: wall-clock-dependent point). Allowed with a seed — the future lane for
#: additional sampling methods — but warned on, because replays diverge
#: under memory pressure. ``ring_buffer_ar`` history is reconstructible in
#: principle; the reconstruction is not implemented, hence the warning.
DETERMINISTIC_LANE_STATEFUL_WARN_STRATEGIES: frozenset[str] = frozenset(
    {"hvh_drift", "ring_buffer_ar"}
)

#: Mean and standard deviation of one byte drawn uniformly from 0..255: the
#: null hypothesis of the z-score amplifiers. The deviation is that of the
#: discrete distribution, ``sqrt((256**2 - 1) / 12)``. Written as a literal so
#: a client that pins it per request sends the same digits.
UNIFORM_BYTE_MEAN: float = 127.5
UNIFORM_BYTE_STD: float = 73.90027063549903

#: Builtin entropy sources that are not a gRPC entropy server and so
#: cannot apply server-side conditioning. A named instance is always
#: gRPC-backed; third-party sources are checked when the request runs.
CONDITIONING_UNSUPPORTED_SOURCES: frozenset[str] = frozenset(
    {"system", "mock_uniform", "timing_noise", "openentropy", "seeded_prng"}
)

#: Infrastructure fields a named entropy-source instance may override.
#: Deliberately conservative: transport address, credentials, transport
#: mode, and timeout/retry — nothing that changes sampling semantics.
ENTROPY_INSTANCE_OVERRIDE_ALLOWLIST: frozenset[str] = frozenset(
    {
        "grpc_server_address",
        "grpc_api_key",
        "grpc_mode",
        "grpc_timeout_ms",
        "grpc_retry_count",
    }
)


class QRSamplerConfig(BaseSettings):
    """Configuration for qr-sampler.

    Resolution order: init kwargs -> env vars (QR_*) -> .env file -> defaults.

    Per-request overrides are applied via ``resolve_config()`` which creates
    a new config instance without mutating the defaults. Infrastructure
    fields are protected from per-request override.
    """

    model_config = SettingsConfigDict(
        env_prefix="QR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Infrastructure (NOT per-request overridable) ---

    grpc_server_address: str = Field(
        default="localhost:50051",
        description="gRPC entropy server address (host:port or unix:///path)",
    )
    grpc_timeout_ms: float = Field(
        default=5000.0,
        description="gRPC call timeout in milliseconds",
    )
    grpc_retry_count: int = Field(
        default=2,
        description=(
            "Number of retries after gRPC failure (1 + grpc_retry_count "
            "total attempts). Retries operate on the already-warmed-up "
            "channel established by ``QuantumGrpcSource.warmup()`` at "
            "engine startup, so each retry is a single round-trip on a "
            "known-good connection — no channel-establishment cost is "
            "paid mid-fetch. The circuit breaker still trips on "
            "consecutive failures and the TCP pre-probe fast-fails when "
            "the tunnel to the entropy server is down."
        ),
    )
    grpc_mode: str = Field(
        default="unary",
        description="gRPC transport mode: 'unary', 'server_streaming', 'bidi_streaming'",
    )
    grpc_method_path: str = Field(
        default="/qr_entropy.EntropyService/GetEntropy",
        description="gRPC method path for unary RPC (e.g. '/qrng.QuantumRNG/GetRandomBytes')",
    )
    grpc_stream_method_path: str = Field(
        default="/qr_entropy.EntropyService/StreamEntropy",
        description="gRPC method path for streaming RPC (empty string disables streaming modes)",
    )
    grpc_draw_method_path: str = Field(
        default="/qr_purity.PurityService/GetDraw",
        description=(
            "gRPC method path for the unary server-integrated draw RPC "
            "(empty string disables the draw handle)"
        ),
    )
    grpc_draw_stream_method_path: str = Field(
        default="/qr_purity.PurityService/StreamDraws",
        description=(
            "gRPC method path for the bidi-streaming server-integrated draw "
            "RPC (empty string disables the draw stream handle)"
        ),
    )
    grpc_api_key: str = Field(
        default="",
        description="API key sent via gRPC metadata (empty = no auth)",
    )
    grpc_api_key_header: str = Field(
        default="api-key",
        description="gRPC metadata header name for the API key",
    )
    fallback_mode: str = Field(
        default="system",
        description="Fallback entropy source: 'error', 'system', 'mock_uniform'",
    )

    @field_validator("fallback_mode")
    @classmethod
    def _coerce_fallback_mode(cls, v: str) -> str:
        # Coerce unknown values (typos in QR_FALLBACK_MODE secret, etc.) to
        # 'system' and emit ONE warning at config-load time. Without this,
        # build_entropy_source warns per-pipeline at every preinit (the
        # QR_PREINIT_ENTROPY_SOURCES expansion builds N pipelines).
        if v not in {"error", "system", "mock_uniform"}:
            import warnings

            warnings.warn(
                f"Unknown fallback_mode {v!r}; coerced to 'system'",
                stacklevel=2,
            )
            return "system"
        return v

    entropy_source_instances: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description=(
            "Named entropy-source instances: instance_name -> {'type': "
            "<builtin source type>, <infrastructure overrides>}. Lets one "
            "engine pre-initialise several pipelines of the SAME source "
            "type with different transport config (e.g. two quantum_grpc "
            "lanes whose API keys bind to different Qbert0G devices), each "
            "selectable per-request via qr_entropy_source_type. Override "
            "keys are restricted to ENTROPY_INSTANCE_OVERRIDE_ALLOWLIST. "
            "Env: QR_ENTROPY_SOURCE_INSTANCES (JSON). Infrastructure — "
            "NOT per-request overridable."
        ),
    )

    @field_validator("entropy_source_instances")
    @classmethod
    def _validate_entropy_source_instances(
        cls, v: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        """Validate instance declarations loudly at config-construction time.

        Raises :class:`~qr_sampler.exceptions.ConfigValidationError` (NOT a
        pydantic ``ValidationError``) so a bad ``QR_ENTROPY_SOURCE_INSTANCES``
        fails startup with the same exception type the rest of the config
        surface uses. Checks:

        - instance names must not shadow a registered source type;
        - every instance must declare ``type`` naming a registered source;
        - override keys are restricted to
          :data:`ENTROPY_INSTANCE_OVERRIDE_ALLOWLIST`.
        """
        if not v:
            return v
        # Lazy import: the registry module is import-light (its builtin
        # table is resolved on demand), and importing it here rather than
        # at module top keeps config.model free of an entropy-package
        # import edge at import time.
        from qr_sampler.entropy.registry import EntropySourceRegistry

        known_types = set(EntropySourceRegistry.list_available())
        for name, spec in v.items():
            if name in known_types:
                raise ConfigValidationError(
                    f"Entropy-source instance name {name!r} shadows a registered "
                    f"source type. Instance names must be distinct from source "
                    f"types: {sorted(known_types)}"
                )
            source_type = spec.get("type")
            if not isinstance(source_type, str) or source_type not in known_types:
                raise ConfigValidationError(
                    f"Entropy-source instance {name!r} must declare 'type' naming "
                    f"a registered source type (got {source_type!r}). "
                    f"Available: {sorted(known_types)}"
                )
            if source_type == "seeded_prng":
                raise ConfigValidationError(
                    f"Entropy-source instance {name!r} (QR_ENTROPY_SOURCE_INSTANCES) "
                    f"declares type 'seeded_prng', which cannot be a process-level "
                    f"instance: the deterministic lane's source is constructed PER "
                    f"REQUEST by the engine adapter (a shared seeded stream is "
                    f"nondeterministic under concurrency). Remove the instance and "
                    f"select the lane per-request via qr_preset=deterministic_prng "
                    f"+ qr_seed."
                )
            bad_keys = sorted(set(spec) - {"type"} - ENTROPY_INSTANCE_OVERRIDE_ALLOWLIST)
            if bad_keys:
                raise ConfigValidationError(
                    f"Entropy-source instance {name!r} carries override keys "
                    f"outside the allowlist: {bad_keys}. Allowed overrides: "
                    f"{sorted(ENTROPY_INSTANCE_OVERRIDE_ALLOWLIST)}"
                )
        return v

    entropy_source_type: str = Field(
        default="system",
        description=(
            "Primary entropy source identifier — a registered source type "
            "or a declared entropy_source_instances name. Per-request "
            "switchable so comparison mode can fan out two requests to the "
            "same engine instance with different entropy sources. The "
            "engine adapter additionally constrains the allowed values at "
            "startup to the set of entropy sources it has pre-initialised."
        ),
        json_schema_extra=_PER_REQUEST,
    )

    entropy_prefetch: bool = Field(
        default=True,
        description=(
            "Pipeline the per-token entropy fetch (commit-then-fetch): the "
            "gRPC request for token N+1 is fired the instant token N is "
            "selected, so the network round trip overlaps the engine's next "
            "forward pass instead of serializing behind it. The causal "
            "contract is preserved — physical generation still happens "
            "strictly AFTER the previous token's selection, and the request "
            "carries a commitment nonce derived from that token (echoed by "
            "the server via sequence_id) so the ordering is externally "
            "verifiable. Set QR_ENTROPY_PREFETCH=0 to restore the "
            "strictly-serial fetch-after-logits timing. Timing-only for "
            "STATELESS entropy servers (the sampled distribution is "
            "unchanged); against a stateful or seeded stream a prefetch "
            "redeem MISS discards the prefetched block and issues a fresh "
            "serial fetch, so timing then decides WHICH bytes a token "
            "receives (docs/determinism.md B3). Per-request override lets "
            "an operator A/B the pipelined vs serial fetch latency on a "
            "live deployment."
        ),
        json_schema_extra=_PER_REQUEST,
    )

    seed: int | None = Field(
        default=None,
        ge=0,
        lt=2**63,
        description=(
            "Deterministic-lane request seed (qr_seed): keys a per-request "
            "counter-based PRNG source so random bytes become a pure "
            "function of (seed, token index) — reproducible independent of "
            "batching, thread scheduling, and concurrent traffic. Requires "
            "entropy_source_type='seeded_prng' plus the deterministic "
            "envelope pinned by the 'deterministic_prng' preset (stateless "
            "zscore amplifier, zero calibration draws, no prefetch); the "
            "combination is cross-validated at config construction. "
            "PER-REQUEST ONLY: a process-level QR_SEED fails at config "
            "construction for the common env-only case (seed without the "
            "seeded_prng envelope), and resolve_config rejects any "
            "defaults-level seed that survives construction — identical "
            "concurrent conversations must never silently collide on one "
            "stream. CAVEAT: same seed "
            "guarantees an identical entropy stream and identical token "
            "choice GIVEN the logits; bitwise-identical replies also need "
            "deterministic logits (batch-invariant engine or the Tier-2 "
            "serialized replay mode — docs/determinism.md)."
        ),
        json_schema_extra=_PER_REQUEST,
    )

    # --- QRNG service quotas (NOT per-request overridable) ---
    # Documented limits of the QRNG service for our API key (QRNG team
    # README, 2026-06-10; adjustable on request to the QRNG team).
    # Exceeding any of them returns gRPC RESOURCE_EXHAUSTED — a quota
    # verdict, not a connectivity one; QuantumGrpcSource gives it a distinct
    # telemetry event so the operator response is "lower sample_count /
    # concurrency or ask for a bigger quota", never "go check the tunnel".
    #
    # Request-rate math worth keeping in view: the just-in-time
    # post-selection contract pins entropy fetches at exactly ONE request
    # per generated token (coalescing N tokens' bytes into one request
    # would fetch token N+1's entropy before token N is committed —
    # breaking the experiment's causal ordering, so it is deliberately not
    # an optimisation we will ever take). At 500 requests/minute that caps
    # aggregate decode throughput at ~8.3 tokens/sec across ALL concurrent
    # sequences.

    qrng_max_bytes_per_request: int = Field(
        default=35_200,
        description=(
            "The QRNG service's documented per-request byte quota. Not enforced here: "
            "it is only named in a warning and in the log of a refusal"
        ),
    )
    qrng_max_requests_per_minute: int = Field(
        default=500,
        description=(
            "The QRNG service's documented requests per minute. Not enforced here: "
            "it is only named in the log of a refusal"
        ),
    )
    qrng_max_bytes_per_day: int = Field(
        default=500 * 1024 * 1024,
        description=(
            "The QRNG service's documented daily byte quota. Not enforced here: "
            "it is only named in the log of a refusal"
        ),
    )

    # --- Circuit Breaker (NOT per-request overridable) ---

    cb_window_size: int = Field(
        default=100,
        description="Rolling latency window size for P99 computation",
    )
    cb_min_timeout_ms: float = Field(
        # 50 ms: a draw of 81,920 raw bytes on a local entropy server takes
        # tens of milliseconds, so the former 5 ms floor let a fast window cut
        # ordinary draws off and send them to the fallback source.
        default=50.0,
        description="Minimum adaptive timeout in milliseconds",
    )
    cb_timeout_multiplier: float = Field(
        default=1.5,
        description="Multiplier applied to P99 latency for adaptive timeout",
    )
    cb_recovery_window_s: float = Field(
        default=10.0,
        description=(
            "BASE seconds to wait before the FIRST half-open retry after the "
            "circuit opens. Subsequent opens without an intervening success "
            "back off exponentially (base x 2^opens) up to "
            "cb_recovery_window_max_s. Keeping the base short lets a transient "
            "post-wake stale channel recover in one cycle; the backoff stops a "
            "sustained outage (QRNG origin down for minutes) from being probed "
            "every base-seconds, which would hammer a dead server with channel "
            "resets + reconnects."
        ),
    )
    cb_recovery_window_max_s: float = Field(
        default=60.0,
        description=(
            "Ceiling for the exponentially-backed-off recovery window. Caps "
            "half-open reconnect attempts at ~one per this many seconds during "
            "a sustained QRNG outage. Trade-off: once the QRNG recovers, the "
            "circuit can stay open for up to this long before the next "
            "half-open re-engages the primary (bounded extra PRNG fallback)."
        ),
    )
    cb_max_consecutive_failures: int = Field(
        default=3,
        description="Consecutive failures before circuit breaker opens",
    )

    # --- Signal Amplification (per-request overridable) ---

    signal_amplifier_type: str = Field(
        default="zscore_mean",
        description="Signal amplification algorithm",
        json_schema_extra=_PER_REQUEST,
    )
    sample_count: int = Field(
        # iter-48 (2026-05-25): halved from 20480 → 10000 to reduce
        # per-token QRNG bandwidth. The full 20-kB budget exceeded what
        # the amplifier needed to converge on z-score-mean at typical
        # vocabulary sizes; 10 kB still produces statistically clean
        # amplified signals while halving the per-token gRPC payload
        # (and the colocation-bound backbone RTT cost — see
        # ``qrng_colocation_constraint`` auto-memory).
        # 2026-12: 10000 → 4800, the standard draw of the stack: 800 AES
        # blocks per token (12,800 raw bytes at the default 80 bits
        # discarded). Every client still states the size per request.
        default=4800,
        description="Number of entropy bytes to fetch per token",
        json_schema_extra=_PER_REQUEST,
    )
    population_mean: float = Field(
        default=UNIFORM_BYTE_MEAN,
        description="Null-hypothesis mean of byte values {0..255}",
        json_schema_extra=_PER_REQUEST,
    )
    population_std: float = Field(
        # The standard deviation of one uniform byte, sqrt((256**2 - 1) / 12).
        # Until 2026-12 this was 255 / sqrt(12) = 73.612, the value of a
        # continuous uniform on [0, 255]: 0.39% too small, so every z was
        # 0.39% too large and u was not quite uniform under uniform bytes.
        default=UNIFORM_BYTE_STD,
        description="Null-hypothesis standard deviation of byte values {0..255}",
        json_schema_extra=_PER_REQUEST,
    )
    uniform_clamp_epsilon: float = Field(
        default=1e-10,
        description="Clamp u to (epsilon, 1-epsilon) to avoid degenerate CDF",
        json_schema_extra=_PER_REQUEST,
    )
    ecdf_calibration_samples: int = Field(
        default=2000,
        ge=100,
        description="Samples for ECDF calibration",
    )
    zscore_calibration_samples: int = Field(
        default=0,
        ge=0,
        description=(
            "Calibration blocks for the z-score amplifiers. 0 (default) keeps "
            "the ideal-population baseline (mean 127.5, uniform-byte std) — "
            "byte-identical to the historical behaviour. N > 0 draws N blocks "
            "of sample_count bytes from the entropy source at build time and "
            "replaces the baseline with the device's empirical block-mean and "
            "block-SEM, so a real device's static manufacturing bias reads as "
            "z ~ 0 instead of saturating the CDF into its clamp (the 'acorn' "
            "failure: every u pinned to an extreme selects the same lexicon "
            "index on every draw). Baseline correction, not censoring — the "
            "same rationale as the server-integrated draw path."
        ),
        json_schema_extra=_PER_REQUEST,
    )

    # --- Entropy conditioning (per-request overridable) ---
    # What the entropy server does to its raw bytes before serving them on
    # the byte path. See config/conditioning.py.

    conditioning_mode: str = Field(
        default="raw",
        description=(
            "Entropy conditioning: 'raw' serves the device's measured bytes "
            "untouched; 'aes128' has the entropy server encrypt its raw read "
            "with AES-128, one 16-byte block at a time under one public key, "
            "and serve only the head of each output block (the ANU QRNG "
            "service's conditioning). Needs a gRPC entropy source and a "
            "byte-path amplifier (not 'server')."
        ),
        json_schema_extra=_PER_REQUEST,
    )
    conditioning_key: str = Field(
        default=DEFAULT_KEY,
        description=(
            "aes128: the public AES-128 key, 32 hexadecimal characters "
            "(default all zeros). Not a secret: echoed and recorded."
        ),
        json_schema_extra=_PER_REQUEST,
    )
    conditioning_discard_bits: int = Field(
        default=DEFAULT_DISCARD_BITS,
        description=(
            "aes128: bits discarded from each 128-bit output block, a whole "
            "number of bytes between 64 and 120 (default 80: 6 bytes served "
            "per block)."
        ),
        json_schema_extra=_PER_REQUEST,
    )

    # --- Card pin (per-request overridable) ---

    entropy_card: str = Field(
        default="",
        max_length=128,
        description=(
            "Card pin (qr_entropy_card): the device id of the card that must "
            "serve every draw of this request; empty lets the entropy server "
            "choose. Sent in each EntropyRequest; the bytes are used only "
            "when the server reports that card served them, else the token "
            "is a labelled fallback. Needs a gRPC-backed source."
        ),
        json_schema_extra=_PER_REQUEST,
    )

    # --- Raw reference (per-request overridable) ---

    reference: str = Field(
        default="ideal",
        description=(
            "Raw reference (qr_reference): what a raw draw's byte mean is "
            "compared with. 'ideal' (default) is the fair byte, 127.5 with "
            "the uniform-byte spread, as before this field existed. 'frozen' "
            "is the serving card's characterised baseline and 'sliding' its "
            "own recent draws; both are applied by the entropy server, which "
            "sends the mean and standard error it used. 'sliding' is served "
            "with 'frozen' until the server's window is full (cold start). "
            "'frozen' and 'sliding' need conditioning_mode='raw', a "
            "gRPC-backed source, the 'zscore_mean' amplifier, calibration 0 "
            "and the default population_mean and population_std."
        ),
        json_schema_extra=_PER_REQUEST,
    )

    # --- Server-integrated draws (per-request overridable) ---
    # Active only with signal_amplifier_type="server": the entropy server
    # integrates a raw block itself (qr_purity.PurityService) and returns
    # the uniform u directly, so both fields default to "defer to server".

    draw_source_id: str = Field(
        default="",
        description=(
            "Source id for server-integrated draws; '' defers to the server's API-key binding"
        ),
        json_schema_extra=_PER_REQUEST,
    )
    draw_block_bytes: int = Field(
        default=0,
        ge=0,
        description=(
            "Raw block size for server-integrated draws; 0 defers to the "
            "server default (integration.block_bytes)"
        ),
        json_schema_extra=_PER_REQUEST,
    )

    # --- Temperature Strategy (per-request overridable) ---

    temperature_strategy: str = Field(
        default="fixed",
        description="Temperature strategy: 'fixed' or 'edt'",
        json_schema_extra=_PER_REQUEST,
    )
    fixed_temperature: float = Field(
        default=1.0,
        description=(
            "Constant temperature for fixed strategy. Default is 1.0 — the "
            "true 'no temperature scaling' baseline (logits used as-is for "
            "quantum-driven softmax selection). The `creative_sampling` "
            "preset overrides this with the HVD-champion dynamic strategy "
            "(temperature_strategy=hvh_drift, t_base 1.53 with EMA-tracked "
            "entropy/varentropy drift terms). Earlier default of 0.7 was inherited "
            "from generic LLM-sampling conventions but is wrong for a "
            "quantum-entropy baseline — sharpening the distribution makes "
            "the QRNG signal less load-bearing."
        ),
        json_schema_extra=_PER_REQUEST,
    )
    edt_base_temp: float = Field(
        default=0.8,
        description="Base coefficient for EDT",
        json_schema_extra=_PER_REQUEST,
    )
    edt_exponent: float = Field(
        default=0.5,
        description="Power-law exponent for EDT",
        json_schema_extra=_PER_REQUEST,
    )
    edt_min_temp: float = Field(
        default=0.1,
        description="EDT temperature floor",
        json_schema_extra=_PER_REQUEST,
    )
    edt_max_temp: float = Field(
        default=2.0,
        description="EDT temperature ceiling",
        json_schema_extra=_PER_REQUEST,
    )

    # --- EDT paper form (per-request overridable) ---
    # Faithful arXiv:2403.14541 formula T = T0 * N^(theta/H) — a different
    # function family from the createmp-lineage `edt` above (normalized-
    # entropy power law); the two are not inter-expressible. Defaults are
    # the paper's recommended starting set (T0=0.6, theta=0.1, N=0.8).
    # Dormant unless temperature_strategy = "edt_paper" is explicitly set.

    edtp_t0: float = Field(
        default=0.6,
        gt=0.0,
        le=2.2,
        description=(
            "EDT-paper T0: the temperature ceiling approached as entropy "
            "rises (paper baseline 0.6; capped at the repo guardrail box)"
        ),
        json_schema_extra=_PER_REQUEST,
    )
    edtp_theta: float = Field(
        default=0.1,
        ge=0.0,
        description=(
            "EDT-paper theta: variation scale in the exponent theta/H "
            "(paper baseline 0.1; 0 = static clone at T0 exactly)"
        ),
        json_schema_extra=_PER_REQUEST,
    )
    edtp_n: float = Field(
        default=0.8,
        gt=0.0,
        lt=1.0,
        description="EDT-paper N: base of the exponential, 0 < N < 1 (paper fixes 0.8)",
        json_schema_extra=_PER_REQUEST,
    )

    # --- HVH-Drift Temperature Strategy (per-request overridable) ---
    # Defaults pinned to V6_HVD_R01_01 winning configuration from
    # createmp-evalsuite (results/v6/round_final). Dormant unless
    # temperature_strategy = "hvh_drift" is explicitly set.

    hvh_t_base: float = Field(
        default=1.35,
        description="HVH-Drift base temperature (V6_HVD_R01_01 winner)",
        json_schema_extra=_PER_REQUEST,
    )
    hvh_alpha_h: float = Field(
        default=0.3,
        description="HVH-Drift entropy coefficient (V6_HVD_R01_01 winner)",
        json_schema_extra=_PER_REQUEST,
    )
    hvh_alpha_vh: float = Field(
        default=-0.2,
        description="HVH-Drift varentropy coefficient (V6_HVD_R01_01 winner)",
        json_schema_extra=_PER_REQUEST,
    )
    hvh_gamma_dh: float = Field(
        default=1.0,
        description="HVH-Drift entropy-drift coefficient (V6_HVD_R01_01 winner)",
        json_schema_extra=_PER_REQUEST,
    )
    hvh_delta_dvh: float = Field(
        default=0.5,
        description="HVH-Drift varentropy-drift coefficient (V6_HVD_R01_01 winner)",
        json_schema_extra=_PER_REQUEST,
    )
    hvh_lambda_ema: float = Field(
        default=0.02,
        description="HVH-Drift EMA decay rate for H/VH state (V6_HVD_R01_01 winner)",
        json_schema_extra=_PER_REQUEST,
    )
    hvh_min_p_base: float = Field(
        default=0.025,
        description="HVH-Drift min-p base term (V6_HVD_R01_01 winner)",
        json_schema_extra=_PER_REQUEST,
    )
    hvh_kappa_h: float = Field(
        default=0.03,
        description="HVH-Drift min-p entropy coefficient (V6_HVD_R01_01 winner)",
        json_schema_extra=_PER_REQUEST,
    )
    hvh_nu_dh: float = Field(
        default=0.02,
        description="HVH-Drift min-p entropy-drift coefficient (V6_HVD_R01_01 winner)",
        json_schema_extra=_PER_REQUEST,
    )

    # --- TT-Entropy-Exchange Temperature Strategy (per-request overridable) ---
    # V6 research spec §7.3 predicted defaults. Dormant unless
    # temperature_strategy = "tt_exchange" is explicitly set.

    tt_t_base: float = Field(
        default=1.0,
        description="TT-Exchange base temperature (V6 §7.3 predicted default)",
        json_schema_extra=_PER_REQUEST,
    )
    tt_gamma: float = Field(
        default=0.6,
        description=(
            "TT-Exchange gain on the entropy removed by truncation "
            "(T = tt_t_base + tt_gamma * max(0, H - H_kept))"
        ),
        json_schema_extra=_PER_REQUEST,
    )
    tt_min_p_base: float = Field(
        default=0.005,
        description="TT-Exchange min-p base term (V6 §7.3 predicted default)",
        json_schema_extra=_PER_REQUEST,
    )
    tt_min_p_scale: float = Field(
        default=0.025,
        description="TT-Exchange min-p entropy coefficient (V6 §7.3 predicted default)",
        json_schema_extra=_PER_REQUEST,
    )

    # --- EVDT-TT Temperature Strategy (per-request overridable) ---
    # V6 research spec §7.1 predicted defaults. Dormant unless
    # temperature_strategy = "evdt_tt" is explicitly set. The family's
    # defining truncate-before-temperature order additionally requires
    # the per-request selector flag `qr_truncate_first: true`.

    evdt_t_base: float = Field(
        default=1.25,
        description="EVDT-TT base temperature (V6 §7.1 predicted default)",
        json_schema_extra=_PER_REQUEST,
    )
    evdt_alpha: float = Field(
        default=0.35,
        description="EVDT-TT entropy coefficient (V6 §7.1 predicted default)",
        json_schema_extra=_PER_REQUEST,
    )
    evdt_beta: float = Field(
        default=-0.10,
        description="EVDT-TT varentropy coefficient (V6 §7.1 predicted default)",
        json_schema_extra=_PER_REQUEST,
    )
    evdt_min_p_base: float = Field(
        default=0.008,
        description="EVDT-TT min-p base term (V6 §7.1 predicted default)",
        json_schema_extra=_PER_REQUEST,
    )
    evdt_min_p_scale: float = Field(
        default=0.015,
        description="EVDT-TT min-p entropy coefficient (V6 §7.1 predicted default)",
        json_schema_extra=_PER_REQUEST,
    )
    evdt_min_p_vh: float = Field(
        default=0.005,
        description="EVDT-TT min-p varentropy coefficient (V6 §7.1 predicted default)",
        json_schema_extra=_PER_REQUEST,
    )

    # --- GDT Temperature Strategy (per-request overridable) ---
    # Gaussian Dynamic Temperature (V5 lineage). Defaults pinned to the
    # V5_GDT_R00_00 winning configuration from createmp-evalsuite
    # (v4v6 competitiveness assessment §3.2). Dormant unless
    # temperature_strategy = "gdt" is explicitly set.

    gdt_t_base: float = Field(
        default=0.582,
        description="GDT base temperature (V5_GDT_R00_00 winner)",
        json_schema_extra=_PER_REQUEST,
    )
    gdt_t_peak: float = Field(
        default=1.402,
        ge=0.0,
        le=1.5,
        description=(
            "GDT bell-curve peak height (V5_GDT_R00_00 winner). Hard-capped "
            "at 1.5 — the family's ablation-located coherence cliff "
            "(assessment §3.2: T_peak 1.50 -> 1.80 costs -0.065 DivJ, "
            "-0.217 ConvJ)."
        ),
        json_schema_extra=_PER_REQUEST,
    )
    gdt_mu: float = Field(
        default=0.397,
        description="GDT bell-curve center on normalized entropy (V5_GDT_R00_00 winner)",
        json_schema_extra=_PER_REQUEST,
    )
    gdt_sigma: float = Field(
        default=0.283,
        gt=0.0,
        description="GDT bell-curve width on normalized entropy (V5_GDT_R00_00 winner)",
        json_schema_extra=_PER_REQUEST,
    )
    gdt_alpha: float = Field(
        default=0.952,
        description="GDT entropy-tapered varentropy boost gain (V5_GDT_R00_00 winner)",
        json_schema_extra=_PER_REQUEST,
    )
    gdt_lambda_vh: float = Field(
        default=10.0,
        gt=0.0,
        description="GDT varentropy soft-saturation scale: VH_norm = 1 - exp(-VH/lambda)",
        json_schema_extra=_PER_REQUEST,
    )
    gdt_min_p_base: float = Field(
        default=0.01,
        description="GDT min-p base term (applied at T = T_base, no boost)",
        json_schema_extra=_PER_REQUEST,
    )
    gdt_min_p_scale: float = Field(
        default=0.081,
        description=(
            "GDT min-p coupling to excess temperature: "
            "min_p = base + scale * max(0, T - T_base) / T_peak (V5_GDT_R00_00 winner)"
        ),
        json_schema_extra=_PER_REQUEST,
    )

    # --- DynaTemp Temperature Strategy (per-request overridable) ---
    # llama.cpp-style entropy-linear dynamic temperature (V5 lineage).
    # Defaults pinned to the balanced V5_DYNATEMP_R00_09 member
    # (assessment §3.3). Dormant unless temperature_strategy = "dynatemp"
    # is explicitly set. The hot + hard-truncation ABL_DYN_08 recipe
    # (T_center=1.875, T_range=0.80, min_p=0.12) is in-bounds by design.

    dynatemp_t_center: float = Field(
        default=1.31,
        description="DynaTemp center temperature at H_norm^exponent = 0.5 (V5_DYNATEMP_R00_09)",
        json_schema_extra=_PER_REQUEST,
    )
    dynatemp_t_range: float = Field(
        default=0.38,
        ge=0.0,
        description=(
            "DynaTemp half-range: T spans [center - range, center + range] "
            "as H_norm^exponent goes 0 -> 1 (V5_DYNATEMP_R00_09)"
        ),
        json_schema_extra=_PER_REQUEST,
    )
    dynatemp_exponent: float = Field(
        default=1.0,
        gt=0.0,
        description="DynaTemp entropy exponent (1.0 = linear mapping)",
        json_schema_extra=_PER_REQUEST,
    )
    dynatemp_min_p: float = Field(
        default=0.026,
        ge=0.0,
        le=0.15,
        description="DynaTemp constant min-p truncation threshold (V5_DYNATEMP_R00_09)",
        json_schema_extra=_PER_REQUEST,
    )

    # --- BellTemp Temperature Strategy (per-request overridable) ---
    # Bell-curve temperature on normalized entropy (V5 lineage; legacy
    # BellTempProcessor defaults). Dormant unless temperature_strategy =
    # "belltemp" is explicitly set.

    belltemp_t_base: float = Field(
        default=0.7,
        description="BellTemp base temperature (legacy V5 default)",
        json_schema_extra=_PER_REQUEST,
    )
    belltemp_t_peak: float = Field(
        default=0.6,
        ge=0.0,
        le=1.5,
        description=(
            "BellTemp bell-curve peak height (legacy V5 default). Hard-capped "
            "at 1.5 — shares GDT's ablation-located T_peak coherence cliff "
            "(assessment §3.5)."
        ),
        json_schema_extra=_PER_REQUEST,
    )
    belltemp_mu: float = Field(
        default=0.35,
        description="BellTemp bell-curve center on normalized entropy",
        json_schema_extra=_PER_REQUEST,
    )
    belltemp_sigma: float = Field(
        default=0.15,
        gt=0.0,
        description="BellTemp bell-curve width on normalized entropy",
        json_schema_extra=_PER_REQUEST,
    )
    belltemp_vh_weight: float = Field(
        default=0.0,
        description="BellTemp additive varentropy boost weight (0.0 disables)",
        json_schema_extra=_PER_REQUEST,
    )
    belltemp_lambda_vh: float = Field(
        default=10.0,
        gt=0.0,
        description="BellTemp varentropy soft-saturation scale: VH_norm = 1 - exp(-VH/lambda)",
        json_schema_extra=_PER_REQUEST,
    )
    belltemp_min_p_base: float = Field(
        default=0.0,
        description="BellTemp min-p base term (legacy V5 default: disabled)",
        json_schema_extra=_PER_REQUEST,
    )
    belltemp_min_p_scale: float = Field(
        default=0.0,
        description=(
            "BellTemp adaptive min-p coupling to temperature: "
            "min_p = base + scale * (T - 0.3) / (2.2 - 0.3), with the "
            "fraction clipped to [0, 1] over the repo-wide temperature "
            "guardrail box (legacy normalized over configurable T_min/T_max "
            "knobs; this port pins the box). 0.0 disables the coupling."
        ),
        json_schema_extra=_PER_REQUEST,
    )

    # --- Mixture-of-Temperatures Strategy (per-request overridable) ---
    # Convex mix of two temperature-sampled distributions with an
    # (H, VH)-gated weight (V6 research spec §7.4 lineage; re-widened
    # bounds per assessment §8.2 item 6 — T_hot may reach the guardrail
    # ceiling jointly with a truncation floor). Dormant unless
    # temperature_strategy = "mix_temperatures" is explicitly set.

    mix_t_cool: float = Field(
        default=0.7,
        ge=0.3,
        le=2.2,
        description="Mixture cool-arm temperature (V6 §7.4 default)",
        json_schema_extra=_PER_REQUEST,
    )
    mix_t_hot: float = Field(
        default=1.3,
        ge=0.3,
        le=2.2,
        description=(
            "Mixture hot-arm temperature (V6 §7.4 default). Re-widened to the "
            "repo guardrail ceiling: pair values above ~1.7 with a hard "
            "truncation floor (sharp-gate hot variant, assessment §9)"
        ),
        json_schema_extra=_PER_REQUEST,
    )
    mix_gate_a: float = Field(
        default=1.5,
        description="Mixture gate entropy gain: alpha = sigmoid(a*(H-b) + c*(VH-d))",
        json_schema_extra=_PER_REQUEST,
    )
    mix_gate_b: float = Field(
        default=1.3,
        description="Mixture gate entropy threshold (nats)",
        json_schema_extra=_PER_REQUEST,
    )
    mix_gate_c: float = Field(
        default=0.8,
        description="Mixture gate varentropy gain",
        json_schema_extra=_PER_REQUEST,
    )
    mix_gate_d: float = Field(
        default=1.2,
        description="Mixture gate varentropy threshold (nats^2)",
        json_schema_extra=_PER_REQUEST,
    )
    mix_min_p: float = Field(
        default=0.005,
        ge=0.0,
        le=0.15,
        description="Mixture min-p truncation threshold applied to the mixed distribution",
        json_schema_extra=_PER_REQUEST,
    )

    # --- Ring-Buffer-AR Temperature Strategy (per-request overridable) ---
    # Anti-repetition gate over a ring buffer of recently emitted tokens
    # (V6 research spec §7.6 lineage, replication-first port). Dormant
    # unless temperature_strategy = "ring_buffer_ar" is explicitly set.

    rba_buffer_n: int = Field(
        default=32,
        ge=1,
        description="Ring-Buffer-AR buffer length (last N emitted tokens)",
        json_schema_extra=_PER_REQUEST,
    )
    rba_lam: float = Field(
        default=2.5,
        ge=0.0,
        description="Ring-Buffer-AR penalty strength (logit units); 0.0 disables the gate",
        json_schema_extra=_PER_REQUEST,
    )
    rba_threshold: float = Field(
        default=0.65,
        description=(
            "Ring-Buffer-AR similarity threshold: penalty = "
            "lam * max(0, sim - threshold) per candidate"
        ),
        json_schema_extra=_PER_REQUEST,
    )
    rba_t: float = Field(
        default=1.0,
        description="Ring-Buffer-AR static sampling temperature",
        json_schema_extra=_PER_REQUEST,
    )
    rba_min_p: float = Field(
        default=0.005,
        ge=0.0,
        le=0.15,
        description="Ring-Buffer-AR min-p truncation threshold",
        json_schema_extra=_PER_REQUEST,
    )

    # --- Coherence-Gate Temperature Strategy (per-request overridable) ---
    # Dormant unless temperature_strategy = "coherence_gate" is explicitly
    # set. The gate reads the coherence triple from the PREVIOUS
    # server-integrated draw's DrawMeta (one-draw lag, structural) and
    # boosts the inner strategy's base temperature.

    coherence_threshold: float = Field(
        default=3.5,
        description=(
            "Minimum coherence_z (Fisher-transformed cross-device block "
            "correlation) for the gate to open; below it the boost is 0.0"
        ),
        json_schema_extra=_PER_REQUEST,
    )
    coherence_t_boost_max: float = Field(
        default=0.5,
        ge=0.0,
        description=(
            "Maximum temperature boost at r = 1; instantaneous boost is "
            "coherence_t_boost_max * max(0, coherence_r) when the gate is open"
        ),
        json_schema_extra=_PER_REQUEST,
    )
    coherence_ema_alpha: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description=(
            "EMA smoothing for the gate boost: b_ema <- alpha*b + (1-alpha)*b_ema; "
            "1.0 means the instantaneous boost is applied unsmoothed"
        ),
        json_schema_extra=_PER_REQUEST,
    )
    coherence_inner_strategy: str = Field(
        default="fixed",
        description=(
            "Temperature strategy the coherence gate composes over; the boost "
            "shifts its base-temperature field on a per-token config copy"
        ),
        json_schema_extra=_PER_REQUEST,
    )

    # --- Token Selection (per-request overridable) ---

    top_k: int = Field(
        default=0,
        description="Top-k filtering (<=0 disables)",
        json_schema_extra=_PER_REQUEST,
    )
    top_p: float = Field(
        default=1.0,
        description="Nucleus sampling threshold (1.0 disables)",
        json_schema_extra=_PER_REQUEST,
    )
    min_p_base: float = Field(
        default=0.0,
        description=(
            "Default min-p truncation threshold used by the selector when the "
            "active temperature strategy does not emit a per-token min_p. "
            "Default 0.0 disables min-p (preserves prior behavior; NFR-7). "
            "Interplay (documented for the v7 research program): a "
            "strategy-emitted per-token min_p always wins — min_p_base is "
            "then ignored entirely, never combined. Under qr_truncate_first "
            "the winning threshold (emitted or this fallback) is applied to "
            "the RAW (temperature-free) distribution, so min_p_base values "
            "tuned for the default scale-then-truncate order are on a "
            "different (raw) probability scale there."
        ),
        json_schema_extra=_PER_REQUEST,
    )
    truncate_first: bool = Field(
        default=False,
        description=(
            "Selector-order option for truncate-first-then-temperature "
            "families (EVDT-TT): apply the min-p mask on the RAW "
            "(temperature-free) distribution, then temperature on the kept "
            "support. Default False preserves the pinned selector order "
            "(top-k -> softmax -> min-p -> top-p -> CDF; AGENTS.md "
            "invariant 15) as a strict no-op."
        ),
        json_schema_extra=_PER_REQUEST,
    )

    # --- Pipeline bypass (per-request overridable) ---

    bypass: bool = Field(
        default=False,
        description=(
            "Skip qr-sampler's sampling pipeline for this request entirely: "
            "its logits rows pass through the engine adapter untouched, so "
            "the engine's native sampler (temperature/top_p/top_k/seed from "
            "the standard request params) applies. Zero entropy is drawn and "
            "no sampling records or perf telemetry are produced. Default "
            "False — bare requests never bypass."
        ),
        json_schema_extra=_PER_REQUEST,
    )

    @model_validator(mode="after")
    def _validate_conditioning(self) -> QRSamplerConfig:
        """Cross-validate the entropy-conditioning selection.

        A ``@model_validator`` for the same reason as the deterministic
        lane below: it must run on every construction path, so a bad
        selection is a clean per-request rejection in the API server and
        never a raise inside the engine worker.
        """
        problem = conditioning_problem(
            self.conditioning_mode,
            self.conditioning_key,
            self.conditioning_discard_bits,
        )
        if problem is not None:
            raise ConfigValidationError(problem)
        if self.conditioning_mode == "raw":
            return self
        if self.signal_amplifier_type == "server":
            raise ConfigValidationError(
                "conditioning_mode='aes128' applies to the byte path; "
                "signal_amplifier_type='server' draws integrate raw blocks on the "
                "entropy server. Use a byte-path amplifier (e.g. 'zscore_mean')."
            )
        if self.zscore_calibration_samples > 0:
            raise ConfigValidationError(
                "conditioning_mode='aes128' serves uniform bytes, which need "
                "no baseline calibration (and calibration reads raw blocks); set "
                "zscore_calibration_samples=0."
            )
        if self.entropy_source_type in CONDITIONING_UNSUPPORTED_SOURCES:
            raise ConfigValidationError(
                f"conditioning_mode='aes128' is applied by a gRPC entropy "
                f"server; entropy_source_type={self.entropy_source_type!r} cannot "
                "apply it."
            )
        return self

    @model_validator(mode="after")
    def _validate_reference(self) -> QRSamplerConfig:
        """Cross-validate the raw reference (spec 5.6).

        ``frozen`` and ``sliding`` are applied by the entropy server to raw
        bytes and turned into ``u`` by the ``zscore_mean`` amplifier, so they
        need all of: raw conditioning, a gRPC-backed source, that amplifier,
        no calibration draws (they would set a second baseline), and the
        default population parameters (so one request has one meaning: the
        server's reference replaces them).
        """
        if self.reference not in REFERENCES:
            raise ConfigValidationError(
                f"reference={self.reference!r} is not one of {', '.join(REFERENCES)}"
            )
        if self.reference not in SERVER_REFERENCES:
            return self
        asked = f"reference={self.reference!r}"
        if self.conditioning_mode != "raw":
            raise ConfigValidationError(
                f"{asked} applies to raw draws only (conditioning_mode={self.conditioning_mode!r})."
            )
        if not self.is_grpc_backed:
            raise ConfigValidationError(
                f"{asked} is applied by a gRPC entropy server; "
                f"entropy_source_type={self.entropy_source_type!r} has none."
            )
        if self.signal_amplifier_type != "zscore_mean":
            raise ConfigValidationError(
                f"{asked} needs signal_amplifier_type='zscore_mean' "
                f"(got {self.signal_amplifier_type!r})."
            )
        if self.zscore_calibration_samples != 0:
            raise ConfigValidationError(
                f"{asked} needs zscore_calibration_samples=0: calibration "
                "draws would set a second baseline."
            )
        defaults = type(self).model_fields
        if (
            self.population_mean != defaults["population_mean"].default
            or self.population_std != defaults["population_std"].default
        ):
            raise ConfigValidationError(
                f"{asked} replaces the population baseline; leave population_mean "
                "and population_std at their defaults."
            )
        return self

    @model_validator(mode="after")
    def _validate_deterministic_lane(self) -> QRSamplerConfig:
        """Cross-validate the deterministic-lane envelope (docs/determinism.md §6 T2).

        Runs on EVERY construction path (init kwargs, env, ``model_validate``
        in ``resolve_config`` and ``build_entropy_source``) — a
        ``@model_validator`` rather than a rule inside ``resolve_config``
        because the latter early-returns the defaults instance when a request
        carries no overrides. Raises
        :class:`~qr_sampler.exceptions.ConfigValidationError` (NOT a pydantic
        ``ValidationError``) per the config-surface convention.

        A seed keys one of two sources: the in-engine ``seeded_prng``
        source, or a PRNG control behind a gRPC-backed source
        (``quantum_grpc`` or a named instance of it), which forwards the
        seed to the entropy server as the control seed; the engine refuses
        the bytes unless the server reports ``keying == "seed"``. A seed on
        any other source would sample unkeyed bytes under a determinism
        label, and ``seeded_prng`` without a seed has no key. The remaining
        rules pin every stage that could reintroduce order-dependence or
        unreproducible state, on both routes.

        The card pin is checked here too: it needs a gRPC-backed source.
        """
        if self.entropy_card and not self.is_grpc_backed:
            raise ConfigValidationError(
                f"entropy_card={self.entropy_card!r} pins a card of a gRPC "
                f"entropy server; entropy_source_type="
                f"{self.entropy_source_type!r} has none."
            )
        if self.seed is None and self.entropy_source_type != "seeded_prng":
            return self
        if self.entropy_source_type != "seeded_prng" and not self.is_grpc_backed:
            raise ConfigValidationError(
                f"seed={self.seed} requires entropy_source_type='seeded_prng' "
                f"or a gRPC-backed source (quantum_grpc or a named instance of "
                f"it) that forwards it to a server control "
                f"(got {self.entropy_source_type!r}). Use the "
                f"'deterministic_prng' preset, which pins the whole "
                f"deterministic envelope."
            )
        if self.seed is None:
            raise ConfigValidationError(
                "entropy_source_type='seeded_prng' requires a per-request "
                "seed (qr_seed): the source is keyed per request and has no "
                "process-default stream by design. If this raised at process "
                "startup: the deterministic lane is PER-REQUEST ONLY — do "
                "not set QR_PRESET=deterministic_prng, QR_SEED, or list "
                "seeded_prng in QR_PREINIT_ENTROPY_SOURCES; callers select "
                "it via qr_preset=deterministic_prng + qr_seed."
            )
        if self.signal_amplifier_type not in DETERMINISTIC_LANE_AMPLIFIERS:
            raise ConfigValidationError(
                f"Deterministic lane requires a stateless amplifier "
                f"{sorted(DETERMINISTIC_LANE_AMPLIFIERS)}; got "
                f"{self.signal_amplifier_type!r}. 'ecdf' calibrates from the "
                f"live source per build and 'server' integrates server-side "
                f"— neither reproduces u from the bytes."
            )
        if self.zscore_calibration_samples != 0:
            raise ConfigValidationError(
                f"Deterministic lane requires zscore_calibration_samples=0 "
                f"(got {self.zscore_calibration_samples}): calibration draws "
                f"consume stream state and are cached first-writer-wins "
                f"across requests."
            )
        if self.entropy_prefetch:
            raise ConfigValidationError(
                "Deterministic lane requires entropy_prefetch=False: a "
                "redeem miss on a stateful stream changes which bytes a "
                "token receives (moot for the local seeded source, pinned "
                "for the config-hash provenance)."
            )
        if self.bypass:
            raise ConfigValidationError(
                "seed and bypass are mutually exclusive: bypass hands the "
                "row to the engine's native sampler, so the seeded pipeline "
                "would never run."
            )
        if self.temperature_strategy in DETERMINISTIC_LANE_FORBIDDEN_STRATEGIES:
            raise ConfigValidationError(
                f"Deterministic lane cannot use temperature_strategy="
                f"{self.temperature_strategy!r}: the coherence gate boosts "
                f"on live server-computed coherence, unreproducible by "
                f"construction."
            )
        if self.temperature_strategy in DETERMINISTIC_LANE_STATEFUL_WARN_STRATEGIES:
            import warnings

            warnings.warn(
                f"temperature_strategy={self.temperature_strategy!r} carries "
                f"per-request state that does not survive an engine "
                f"preemption re-add; seeded replays can diverge under "
                f"memory pressure. Prefer a stateless strategy ('fixed', "
                f"'edt') for verified determinism.",
                stacklevel=2,
            )
        return self

    @property
    def is_grpc_backed(self) -> bool:
        """True when ``entropy_source_type`` fetches from a gRPC entropy server.

        That is ``quantum_grpc`` itself or a declared instance of it in
        ``entropy_source_instances``: the sources whose requests carry the
        draw context (seed, card pin, reply id, token index).
        """
        source = self.entropy_source_type
        if source == "quantum_grpc":
            return True
        spec = self.entropy_source_instances.get(source)
        return isinstance(spec, dict) and spec.get("type") == "quantum_grpc"

    # --- Engine adapter (infrastructure; NOT per-request overridable) ---

    apply_parallel_rows: int = Field(
        default=0,
        ge=0,
        description=(
            "Worker-thread cap for the engine adapter's per-row sampling "
            "loop (vLLM apply()). 0 (default) resolves to the machine's CPU "
            "count; 1 restores the historical single-threaded loop; N > 1 "
            "caps the pool at N. Single-row batches never use the pool. Set "
            "to 1 if a third-party entropy source plugin is not safe for "
            "concurrent get_random_bytes() calls (all builtin sources are)."
        ),
    )

    # --- Logging (per-request overridable) ---

    log_level: str = Field(
        default="summary",
        description="Logging verbosity: 'none', 'summary', 'full'",
        json_schema_extra=_PER_REQUEST,
    )
    diagnostic_mode: bool = Field(
        default=False,
        description="Store all token records in memory for analysis",
        json_schema_extra=_PER_REQUEST,
    )

    # --- Preset (env-var ingestion only; NOT per-request overridable) ---
    # Resolved by qr_sampler.config.presets.expand_extra_args, not via the
    # normal PER_REQUEST_FIELDS merge path. Per-request callers use the
    # `qr_preset` key in extra_args directly.

    preset: str | None = Field(
        default=None,
        description=(
            "Optional preset name (e.g. 'creative_sampling', 'normal_t1') "
            "loaded from QR_PRESET. Expanded into field overrides at "
            "resolve_config() time; not a runtime sampling parameter."
        ),
    )

    # --- OpenEntropy (all infrastructure) ---
    # ``oe_conditioning`` is deliberately NOT per-request: it is read only
    # when the OpenEntropy source is constructed (see entropy/openentropy.py),
    # so a per-request override would be a silent no-op that falsifies the
    # ``config_hash`` provenance. Callers sending ``qr_oe_conditioning``
    # fail fast with ConfigValidationError instead.

    oe_conditioning: str = Field(
        default="raw",
        description="OpenEntropy conditioning mode: raw, sha256, vonneumann",
    )
    oe_sources: str = Field(
        default="",
        description="Comma-separated OpenEntropy source names. Empty = all available.",
    )
    oe_parallel: bool = Field(
        default=True,
        description="Collect OpenEntropy sources in parallel",
    )
    oe_timeout: float = Field(
        default=5.0,
        description="OpenEntropy collection timeout in seconds",
    )


#: All known config field names.
ALL_FIELDS: frozenset[str] = frozenset(QRSamplerConfig.model_fields.keys())

#: Fields overridable per-request via SamplingParams.extra_args — DERIVED
#: from the ``per_request`` field metadata, never hand-maintained.
PER_REQUEST_FIELDS: frozenset[str] = frozenset(
    name
    for name, info in QRSamplerConfig.model_fields.items()
    if isinstance(info.json_schema_extra, dict) and info.json_schema_extra.get("per_request")
)
