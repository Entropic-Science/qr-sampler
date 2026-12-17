# qr-sampler

**Plug any randomness source into LLM token sampling.**

qr-sampler is an engine-agnostic framework that replaces standard pseudorandom token sampling with entropy from external sources — quantum random number generators (QRNGs), processor timing jitter, hardware noise, or any source you connect via gRPC or Python plugin. The core sampling pipeline has zero inference-engine dependencies; thin engine adapters integrate it with [vLLM](https://github.com/vllm-project/vllm), [vLLM-Metal](https://github.com/vllm-project/vllm-metal), or any engine that supports logits processing.

```bash
git clone https://github.com/Entropic-Science/qr-sampler.git
cd qr-sampler
pip install -e ".[cli]"
```

---

## Why qr-sampler?

Standard LLM inference uses pseudorandom number generators (PRNGs) for token sampling. PRNGs are deterministic — given the same seed, they produce the same output every time. qr-sampler replaces this with *true* randomness from physical processes:

- **Quantum RNGs** — photon detectors, vacuum fluctuation devices, or any hardware QRNG over gRPC
- **Hardware noise** — 63 thermal, timing, microarch, and GPU noise sources via [OpenEntropy](https://github.com/amenti-labs/openentropy)
- **Processor timing jitter** — CPU clock variations as an entropy source (experimental)
- **Your own source** — implement the `EntropySource` ABC or connect any hardware via the gRPC protocol
- **OS entropy** — `os.urandom()` as a fallback or baseline

### Research context: entropy purity and integrity verification

qr-sampler provides infrastructure for weak-signal integration experiments: studying whether tiny statistical biases in physical entropy sources produce measurable effects on LLM token selection. The signal amplification system converts thousands of random bytes into a single token choice, designed so that even a small shift in byte means produces a detectable shift in which token gets selected. All entropy is generated **just-in-time** — the physical measurement happens *after* logits are computed, never before. In server-draw mode (see below), integration happens server-side and each draw arrives with purity and integrity labels attached.

This is a research tool. It makes no claims beyond statistics — it provides the infrastructure to run rigorous experiments. The research narrative behind the QPI (quantum purity and integrity) layer lives in the [Qbert0G](https://github.com/Entropic-Science/Qbert0G) README.

---

## Architecture

```
                          qr-sampler
  ┌──────────────────────────────────────────────────────┐
  │                                                      │
  │  ┌─────────────────────────────────────────────┐     │
  │  │           core/ (engine-agnostic)           │     │
  │  │  SamplingPipeline: numpy-only, no torch     │     │
  │  │                                             │     │
  │  │  entropy/ ──► amplification/ ──► selection/ │     │
  │  │      │            │                  │      │     │
  │  │  get_random   amplify(bytes)    CDF search  │     │
  │  │  _bytes(n)    → u ∈ (0,1)      → token_id   │     │
  │  │                                             │     │
  │  │  temperature/ ─── compute_temperature()     │     │
  │  │  logging/ ─────── per-token diagnostics     │     │
  │  └──────────────────────┬──────────────────────┘     │
  │                         │                            │
  │  ┌──────────────────────┴──────────────────────┐     │
  │  │         engines/ (thin adapters)            │     │
  │  │  VLLMAdapter: torch ↔ numpy, one-hot force  │     │
  │  └──────────────────────┬──────────────────────┘     │
  │                         │                            │
  │  qthought.py ── QthoughtRoller: the same entropy     │
  │                 stack driving discrete choices       │
  │                 (consumed by qr-llm-qthought)        │
  │  contract.py ── the only import surface for          │
  │                 downstream repos                     │
  │                                                      │
  │  profiles/ ─── declarative YAML metadata             │
  │  cli/ ──────── validate, build, list, info           │
  │  templates/ ── Jinja2 for Docker Compose generation  │
  └──────────────────────────────────────────────────────┘
```

### Per-token sampling pipeline

```
Engine adapter calls pipeline.sample_token(logits_1d)
  │
  ├─ Temperature strategy ─────── Compute per-token temperature
  │   (fixed / edt / hvh_drift)       from the logit distribution
  │
  ├─ Entropy source ───────────── Fetch fresh random bytes
  │   (gRPC / system / timing /       just-in-time, after logits exist
  │    openentropy / custom)          (4,800 bytes per token by default) 
  │
  ├─ Signal amplification ─────── Convert the bytes → one float u ∈ (0,1)
  │   (z-score or ECDF)               via statistical aggregation
  │
  ├─ Token selector ───────────── top-k → softmax → min-p → top-p → CDF
  │   (CDF binary search with u)      → select token
  │
  └─ Force one-hot logits ─────── Set selected token to 0.0, all others to -inf
      (engine picks exactly              (adapter converts to the engine's
       this token)                        native tensor)
```

The core pipeline is importable and functional without vLLM, torch, or any engine package. Engine adapters convert between engine-native tensors and numpy, delegate to `SamplingPipeline.sample_token()`, and write the result back.

---

## Quick start

### 1. Validate your stack (optional)

The CLI checks compatibility of engines, models, entropy sources, and amplifiers before you deploy:

```bash
# Check a specific combination
qr-sampler validate --engine vllm --model Qwen/Qwen2.5-1.5B-Instruct --entropy quantum_grpc

# Exit codes: 0 = all known-working, 1 = untested, 2 = incompatible / missing deps
```

### 2. Generate deployment files

```bash
# Generate Docker Compose for vLLM + quantum gRPC entropy
qr-sampler build --engine vllm --entropy quantum_grpc --output ./deploy

# Preview without writing files
qr-sampler build --engine vllm --entropy system --dry-run
```

This renders a `docker-compose.yml` and a `.env` from built-in Jinja2 templates:

- an `inference` service (vLLM), and
- an `entropy-server` service (built from `examples/docker/Dockerfile.entropy-server`) when the chosen entropy source is gRPC-based; local sources (`system`, `timing_noise`, ...) need no extra service.

### 3. Launch

```bash
cd deploy
# Edit .env — set HF_TOKEN if using a gated model
docker compose up --build
```

### 4. Send a request

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "prompt": "The nature of randomness is",
    "max_tokens": 100
  }'
```

### Bare-metal install (without Docker)

```bash
pip install -e .   # from a clone, on the machine running vLLM

# Start vLLM — qr-sampler registers automatically via entry points
vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype half --max-model-len 8192 --gpu-memory-utilization 0.80
```

Configure the entropy source via environment variables:

```bash
export QR_ENTROPY_SOURCE_TYPE=quantum_grpc
export QR_GRPC_SERVER_ADDRESS=localhost:50051
vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype half --max-model-len 8192 --gpu-memory-utilization 0.80
```

Look for this line in the server logs to confirm the plugin is active:

```
VLLMAdapter initialized: vocab_size=..., default_entropy_source=..., preinit_sources=..., amplifier=..., temperature=...
```

### Supported vLLM versions

| Part | vLLM | Checked by |
|------|------|------------|
| The sampler (`VLLMAdapter`, a V1 logits processor) | 0.24.0, the release it runs on in production | `tests/test_engines/test_vllm_lp_abi.py` |
| A person's request first by the engine's own priority queue (stock vLLM, no scheduler class) | 0.24.0 | `tests/test_engines/test_vllm_slot_rule.py` |

These tests run against the installed vLLM and skip where there is none (CI
installs none), so run them in the engine's environment before the first start
and after every vLLM upgrade:

```bash
python -m pytest tests/test_engines/test_vllm_lp_abi.py tests/test_engines/test_vllm_slot_rule.py -q
```

The freeze of research replies (`YieldingScheduler`) is archived under
`archive/vllm-freeze/`, with its tests; see
[deployments/qr-server/README.md](deployments/qr-server/README.md#interactive-first-the-freeze-of-research-replies-archived).

### Apple Silicon (macOS)

qr-sampler works on Apple Silicon via [vllm-metal](https://github.com/vllm-project/vllm-metal), a community-maintained vLLM plugin under the official `vllm-project` GitHub org. It uses MLX under the hood but exposes the same vLLM API and plugin system — same entry points, same endpoints, same `curl` commands. Use MLX-format models from the [mlx-community](https://huggingface.co/mlx-community) collection.

> **Prerequisite:** vllm-metal currently does not load custom logits processors registered via entry points. [PR #124](https://github.com/vllm-project/vllm-metal/pull/124) fixes this; until it is merged, apply the patch manually or install from the PR branch. Without it, qr-sampler's plugin is silently skipped.

```bash
curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh | bash
source ~/.venv-vllm-metal/bin/activate
pip install -e /path/to/qr-sampler
vllm serve mlx-community/Qwen3-0.6B-4bit
```

All configuration works identically to the NVIDIA setup. Docker deployment profiles are **not** compatible with Apple Silicon (no Metal GPU passthrough in Docker's Linux VM) — vllm-metal must run natively.

---

## CLI reference

The CLI requires the `[cli]` extra: `pip install -e ".[cli]"`

```bash
qr-sampler list engines              # Engine profiles (vllm, vllm_metal)
qr-sampler list models --engine vllm # Known-working models for an engine
qr-sampler list entropy-sources      # All entropy source profiles
qr-sampler list amplifiers           # Signal amplification algorithms
qr-sampler list samplers             # Temperature strategies
qr-sampler list presets              # Preset bundles (see Presets below)

qr-sampler info engine vllm
qr-sampler info entropy quantum_grpc
qr-sampler info amplifier zscore_mean
qr-sampler info sampler edt
qr-sampler info preset creative_sampling

qr-sampler validate --engine vllm --model Qwen/Qwen2.5-1.5B-Instruct
qr-sampler validate --config stack.yaml

qr-sampler build --engine vllm --entropy quantum_grpc --output ./deploy
qr-sampler build --engine vllm --entropy system --dry-run
qr-sampler build --engine vllm --entropy timing_noise --force --output ./deploy
```

`validate` exit codes: `0` = all known-working, `1` = untested combinations (warnings), `2` = incompatible or missing dependencies.

---

## Entropy sources

### Built-in sources

| Source | Identifier | Transport | Description |
|---|---|---|---|
| **System** | `system` | Local | `os.urandom()` — OS cryptographic RNG. Available everywhere. Default. |
| **Quantum gRPC** | `quantum_grpc` | gRPC | Remote entropy server via gRPC. Supports unary, server streaming, and bidi streaming. |
| **OpenEntropy** | `openentropy` | Local | 63 hardware noise sources (thermal, timing, microarch, GPU). No network needed. |
| **Timing noise** | `timing_noise` | Local | CPU timing jitter (experimental). |
| **Mock uniform** | `mock_uniform` | Local | Configurable test source with seed/bias. For testing only. |

### Quantum gRPC

Connect any entropy server that speaks gRPC. The production QRNG server is
[Qbert0G](https://github.com/Entropic-Science/Qbert0G) (>= 1.0), which serves this
package's native `qr_entropy.EntropyService` protocol directly — the defaults
below just work against it, including `sequence_id` echo verification and
`bidi_streaming`. qr-sampler also ships example servers and an annotated template:

```bash
# Run the built-in urandom-over-gRPC example server
python examples/servers/simple_urandom_server.py --address 0.0.0.0:50051

# Point qr-sampler at it
export QR_ENTROPY_SOURCE_TYPE=quantum_grpc
export QR_GRPC_SERVER_ADDRESS=localhost:50051
```

Three transport modes:

| Mode | `QR_GRPC_MODE` | Latency | Best for |
|---|---|---|---|
| **Unary** | `unary` | ~1-2ms | Simplicity, debugging. Default. |
| **Server streaming** | `server_streaming` | ~0.5-1ms | Middle ground |
| **Bidirectional** | `bidi_streaming` | ~50-100us (same machine) | Production, lowest latency |

For co-located hardware, use Unix domain sockets:

```bash
python my_qrng_server.py --address unix:///var/run/qrng.sock
export QR_GRPC_SERVER_ADDRESS=unix:///var/run/qrng.sock
export QR_GRPC_MODE=bidi_streaming
```

The gRPC client uses configurable method paths, so it can talk to third-party QRNG protos as long as field 1 carries the byte count (request) and the random bytes (response). Configure custom protos via `QR_GRPC_METHOD_PATH` and `QR_GRPC_STREAM_METHOD_PATH`. The wire codec lives in one place (`proto/wire.py` + the hand-written pb2 stubs) and follows proto3 semantics.

#### Pipelined commit-then-fetch prefetch

By default (`QR_ENTROPY_PREFETCH=1`), the gRPC request for token *N+1* fires the instant token *N* is selected, so the network round trip overlaps the engine's next forward pass. The post-selection causal contract is preserved by a 63-bit commitment nonce (`SHA-256(salt ‖ step ‖ prev_token_id)`, truncated) carried in the proto's `sequence_id` field; a server that echoes it binds its entropy to a request that could only exist *after* the previous selection. Disable with `QR_ENTROPY_PREFETCH=0` (or per-request `qr_entropy_prefetch: false`) for strictly-serial fetch-after-logits timing.

#### Circuit breaker

The gRPC client includes an adaptive circuit breaker:

- Tracks rolling P99 latency over the last 100 requests; timed-out fetches also feed the window, so the ceiling re-learns upward when the backend genuinely slows
- Sets timeout to `max(50ms, P99 * 1.5)` (configurable via `QR_CB_*` env vars; raise `QR_CB_MIN_TIMEOUT_MS` for tunnelled/remote backends)
- Opens after 3 consecutive failures; the half-open recovery wait starts at `QR_CB_RECOVERY_WINDOW_S` (10 s) and **backs off exponentially** (doubling per open without an intervening success) up to `QR_CB_RECOVERY_WINDOW_MAX_S` (60 s), so a sustained outage settles at ~1 probe/min instead of a connect storm
- The half-open attempt resets the channel first, so a stale connection can't waste the recovery cycle
- Falls back to `QR_FALLBACK_MODE` while the circuit is open

#### Server-side quotas

Per-provider quota guards are config fields (defaults match the reference QRNG provider): `QR_QRNG_MAX_BYTES_PER_REQUEST` (35,200), `QR_QRNG_MAX_REQUESTS_PER_MINUTE` (500), `QR_QRNG_MAX_BYTES_PER_DAY` (500 MiB).

### OpenEntropy

[OpenEntropy](https://github.com/amenti-labs/openentropy) harvests entropy from 63 hardware noise sources on the local machine. No network, no API keys, no gRPC server needed.

```bash
pip install openentropy
export QR_ENTROPY_SOURCE_TYPE=openentropy
export QR_OE_CONDITIONING=raw   # raw (research default) | vonneumann | sha256
```

`QR_OE_CONDITIONING` is an infrastructure setting read once at source construction — it cannot be overridden per-request (sending `qr_oe_conditioning` fails with a validation error).

### Fallback behavior

The `FallbackEntropySource` wraps a primary source with an automatic fallback:

- Only catches `EntropyUnavailableError` — other exceptions propagate
- Logs a rate-limited warning while degraded and exposes `last_source_used` / `fallback_count`
- Optionally publishes degraded/recovered state to a cross-process status file (`QR_ENTROPY_STATUS_FILE`, default `<tempdir>/qr_entropy_status.json`; empty string disables) so a separate API-server process can report entropy health without touching the QRNG

Configure with `QR_FALLBACK_MODE`: `system` (default), `mock_uniform`, or `error` (raise immediately, no fallback).

### Per-request entropy-source switching

The vLLM adapter pre-initialises one pipeline per source listed in `QR_PREINIT_ENTROPY_SOURCES` (default `"quantum_grpc,system"`). A request can then switch source with `extra_args: {"qr_entropy_source_type": "system"}` — enabling quantum-vs-PRNG comparison runs on a single GPU. Unknown or un-preinitialised values are rejected cleanly.

### Third-party entropy sources

Any Python package can register entropy sources via entry points:

```toml
# In your package's pyproject.toml
[project.entry-points."qr_sampler.entropy_sources"]
lava_lamp = "my_package:LavaLampEntropySource"
```

The source is discovered lazily on first use. See [Setting up your own entropy source](#setting-up-your-own-entropy-source) below.

---

## Signal amplification

The signal amplification system converts raw entropy bytes into a single uniform float `u` in `(0, 1)` that drives token selection from the CDF.

### Z-score mean (`zscore_mean`) — default

1. Interprets raw bytes as uint8 values
2. Computes the sample mean M
3. Derives SEM = `population_std / sqrt(N)` (never stored — always computed)
4. Computes z-score: `z = (M - population_mean) / SEM`
5. Maps to uniform via normal CDF: `u = 0.5 * (1 + erf(z / sqrt(2)))`
6. Clamps to `(epsilon, 1-epsilon)`

Under the null hypothesis (no bias), `u` is uniformly distributed on (0, 1). A small per-byte bias accumulates over thousands of samples, producing a detectable shift:

```
10,000 bytes with +0.06 mean bias per byte:
  M ≈ 127.56, SEM ≈ 0.736, z ≈ 0.08, u ≈ 0.53
```

### ECDF (`ecdf`)

Empirical CDF amplifier with online calibration (`QR_ECDF_CALIBRATION_SAMPLES`, default 2000). Maps raw bytes to uniform via a calibrated empirical distribution function without assuming a specific input distribution.

### Thought-level aggregate (`zscore_thought`)

Used by the qthought decode lane: per-decision draws stay plain `zscore_mean`, while a per-thought aggregate bias statistic rides alongside. See `qr-sampler info amplifier zscore_thought`.

### Server-side integrated draw (`server`) — server-draw mode

With `qr_signal_amplifier_type: "server"`, the client does not fetch raw bytes at all. Instead it calls the `qr_purity.PurityService` gRPC protocol (served by [Qbert0G](https://github.com/Entropic-Science/Qbert0G) ≥ the QPI release, on the same socket as `EntropyService`): the *server* reads a block of device entropy (2 MiB by default), integrates it against a frozen device fingerprint, and returns one externally supplied uniform draw `u` plus metadata — the integration z-score, a purity label (`origin/integrity/processing[/...]` taxonomy), the block-coherence statistic `(coherence_r, coherence_z, coherence_valid)`, the integrator name, and the number of integrated bytes. The pipeline records all of it as a `DrawMeta` on the `SamplingResult` and the token record.

Properties:

- **Same causal contract** — the draw request carries the commit-then-fetch nonce in `sequence_id`, echo-verified exactly like the byte path; prefetch works identically.
- **Fail-safe degradation** — if the server does not implement `PurityService` (or the draw fails), the pipeline falls back to fetching `qr_sample_count` bytes and amplifying locally with `zscore_mean`; the record shows `entropy_is_fallback: true` and no `DrawMeta`. An EntropyService-only server keeps working unmodified.
- **Configuration** — `qr_draw_source_id` (empty = the API key's bound source) and `qr_draw_block_bytes` (`0` = server default) select what the server integrates.

### Coherence gate (`coherence_gate` temperature strategy)

Not an amplifier, but the consumer of the draw metadata: see Temperature strategies below.

---

## Temperature strategies

### Fixed temperature (`fixed`) — default

Returns a constant temperature for every token. Set via `QR_FIXED_TEMPERATURE` (default: 1.0).

### Entropy-dependent temperature (`edt`)

Dynamically adjusts temperature based on the Shannon entropy of the logit distribution:

```
H_norm = H / ln(vocab_size)         # Normalized entropy [0, 1]
T = base_temp * H_norm^exponent     # Power-law scaling
T = clamp(T, min_temp, max_temp)    # Bounds enforcement
```

High-entropy (uncertain) distributions get higher temperatures; low-entropy (confident) distributions get lower temperatures.

### HVH drift (`hvh_drift`)

Stateful per-request strategy tracking EMAs of Shannon entropy (H) and varentropy (VH); the drift between current and EMA values drives temperature and dynamic min-p adjustments token-by-token. Shipped via the `creative_sampling` preset.

### Coherence gate (`coherence_gate`)

A wrapper strategy for server-draw mode: it composes an inner strategy (`qr_coherence_inner_strategy`, default `fixed`) and adds a temperature boost when the *previous* token's draw reported significant device coherence:

```
b   = coherence_t_boost_max * max(0, coherence_r)   if coherence_valid and coherence_z >= coherence_threshold, else 0
b̄   ← ema_alpha * b + (1 - ema_alpha) * b̄            # EMA smoothing
T   = inner_strategy(T_base + b̄)                     # boost applied to the inner strategy's base temperature
```

Key properties:

- **Lag-by-one**: token *N*'s temperature reacts to token *N-1*'s draw metadata (the draw for token *N* happens after logits — and after the temperature — are computed).
- **Fail-safe**: no draw metadata, first token, malformed metadata, `coherence_valid=false`, or any inner-strategy hiccup under boost ⇒ exactly the unboosted base temperature. The gate can only ever *add* temperature, never corrupt sampling.
- **Labelling**: diagnostics gain `gate_open`, `gate_boost`, `coherence_z`, `coherence_valid`, which flow into the token record (and the cross-process status file) — so every sampled token is labelled with whether the gate was open.
- Knobs: `qr_coherence_threshold` (default 3.5), `qr_coherence_t_boost_max` (0.5), `qr_coherence_ema_alpha` (0.3), `qr_coherence_inner_strategy` (`fixed`).

The eight strategies below are research-campaign ports (createmp-evalsuite V5/V6 lineage plus the published EDT paper form). All are selectable per request via `qr_temperature_strategy`, expose every hyperparameter as a per-request `qr_*` knob, and operate inside the repo-wide guardrail box (T ∈ [0.3, 2.2], min-p ∈ [0, 0.15]).

### EDT, paper form (`edt_paper`)

Faithful port of the published EDT formula (arXiv:2403.14541): `T = edtp_t0 * edtp_n^(edtp_theta / H)` on raw Shannon entropy — near-greedy when the model is confident, rising toward the `edtp_t0` ceiling as entropy grows. A different function family from `edt` (a power law of *normalized* entropy); the two are not inter-expressible. Emits no per-token min-p, so `qr_min_p_base` applies (default 0.0 = the paper-faithful configuration). Knobs: `qr_edtp_t0`, `qr_edtp_theta`, `qr_edtp_n`; `qr_edtp_theta: 0` reduces exactly to fixed `T = edtp_t0`. (research — v7 explore campaign)

### TT entropy exchange (`tt_exchange`)

Stateless: computes `min_p_t = clip(tt_min_p_base + tt_min_p_scale * H)`, measures the entropy `H - H_kept` removed by truncating the raw distribution at that threshold, and redeploys it as temperature: `T = tt_t_base + tt_gamma * max(0, H - H_kept)`. Knobs: `qr_tt_t_base`, `qr_tt_gamma`, `qr_tt_min_p_base`, `qr_tt_min_p_scale`; the exact V6 min-p-before-temperature order additionally requires `qr_truncate_first: true`. (research — V6 tranche, v7 explore campaign)

### EVDT-TT (`evdt_tt`)

Stateless: temperature and min-p both linear in the raw entropy H and varentropy VH — `T = evdt_t_base + evdt_alpha*H + evdt_beta*VH`, `min_p = evdt_min_p_base + evdt_min_p_scale*H + evdt_min_p_vh*VH`. The family's defining truncate-before-temperature order requires the per-request flag `qr_truncate_first: true`; without it this is a scale-then-truncate EVDT variant. Knobs: `qr_evdt_t_base`, `qr_evdt_alpha`, `qr_evdt_beta`, `qr_evdt_min_p_base`, `qr_evdt_min_p_scale`, `qr_evdt_min_p_vh`. (research — V6 tranche, v7 explore campaign)

### Gaussian dynamic temperature (`gdt`)

Bell-curve temperature on normalized entropy plus an entropy-tapered varentropy boost that is shut off as H_norm → 1: `T = gdt_t_base + gdt_t_peak * exp(-(H_norm - gdt_mu)^2 / (2*gdt_sigma^2)) + gdt_alpha * VH_norm * (1 - H_norm)`; per-token min-p scales with the excess temperature above base. Knobs: `qr_gdt_t_base`, `qr_gdt_t_peak` (hard-capped at 1.5), `qr_gdt_mu`, `qr_gdt_sigma`, `qr_gdt_alpha`, `qr_gdt_lambda_vh`, `qr_gdt_min_p_base`, `qr_gdt_min_p_scale`. Static clone: `qr_gdt_t_peak: 0` + `qr_gdt_alpha: 0`. (research — v7 explore campaign)

### DynaTemp (`dynatemp`)

Entropy-linear dynamic temperature (llama.cpp lineage, standard direction only — low entropy → low T): `T = dynatemp_t_center - dynatemp_t_range + 2 * dynatemp_t_range * H_norm^dynatemp_exponent`, with a constant per-token min-p that the family fully owns (`qr_min_p_base` is not consulted). Knobs: `qr_dynatemp_t_center`, `qr_dynatemp_t_range`, `qr_dynatemp_exponent`, `qr_dynatemp_min_p`. Static clone: `qr_dynatemp_t_range: 0`. (research — v7 explore campaign)

### BellTemp (`belltemp`)

Non-monotonic bell curve on normalized entropy with an additive varentropy term — sharpen when confident, explore in the mid-entropy sweet spot, stabilize when lost: `T = belltemp_t_base + belltemp_t_peak * exp(-(H_norm - belltemp_mu)^2 / (2*belltemp_sigma^2)) + belltemp_vh_weight * VH_norm`; min-p rises linearly with the resulting temperature's position inside the guardrail box. Knobs: `qr_belltemp_t_base`, `qr_belltemp_t_peak` (hard-capped at 1.5), `qr_belltemp_mu`, `qr_belltemp_sigma`, `qr_belltemp_vh_weight`, `qr_belltemp_lambda_vh`, `qr_belltemp_min_p_base`, `qr_belltemp_min_p_scale`. Static clone: `qr_belltemp_t_peak: 0` + `qr_belltemp_vh_weight: 0` + `qr_belltemp_min_p_scale: 0`. (research — v7 explore campaign)

### Mixture of temperatures (`mix_temperatures`)

Convex mix of a cool and a hot softmax, routed per token by a sigmoid gate on (H, VH): `p_mix = alpha * softmax(l/mix_t_hot) + (1 - alpha) * softmax(l/mix_t_cool)` with `alpha = sigmoid(mix_gate_a*(H - mix_gate_b) + mix_gate_c*(VH - mix_gate_d))`. A mixture of softmax powers is not itself a power — the one family that genuinely leaves single-temperature sampling — so the strategy publishes the transformed logits through the pipeline's distribution seam and returns `T = 1` to the selector; `mix_min_p` applies to the mixed distribution. Knobs: `qr_mix_t_cool`, `qr_mix_t_hot`, `qr_mix_gate_a`/`qr_mix_gate_b`/`qr_mix_gate_c`/`qr_mix_gate_d`, `qr_mix_min_p`. Static clone: `qr_mix_t_cool` = `qr_mix_t_hot`. (research — v7 explore campaign)

### Ring-buffer anti-repetition (`ring_buffer_ar`)

Per-request stateful: a ring buffer of the last `rba_buffer_n` emitted token ids (fed post-selection; a structural one-token lag) penalises each candidate by similarity to the recent context — `logits' = logits - rba_lam * max(0, sim_v - rba_threshold)` — at fixed `T = rba_t` and constant `min_p = rba_min_p`. Similarity is embedding-cosine when an embedding table is attached, otherwise an exact-id repetition penalty on buffered tokens (the default under the vLLM adapter; every token record labels which mode ran). Knobs: `qr_rba_buffer_n`, `qr_rba_lam`, `qr_rba_threshold`, `qr_rba_t`, `qr_rba_min_p`. Static clone: `qr_rba_lam: 0`. (research — v7 explore campaign)

---

## Raw or AES-conditioned entropy

A physical entropy device is not a perfect uniform source. The Dragonfly card this project runs on has a byte mean near 125 instead of 127.5, and its block means spread several times wider than independent bytes would. The default amplifier compares each token's byte mean with the ideal 127.5, so on raw bytes the draw `u` is skewed: measured on the live card, about 70% of draws fall below 0.1. An experiment that compares such a quantum arm with a uniform pseudo-random arm measures the device's byte histogram, not the source of the randomness. There are two ways to make the comparison fair. Both are selected per request and need a gRPC entropy server that implements them ([Qbert0G](https://github.com/Entropic-Science/Qbert0G) does).

### Option 1: AES-128 (`aes128`)

```json
{"extra_args": {
  "qr_conditioning_mode": "aes128",
  "qr_conditioning_key": "00000000000000000000000000000000",
  "qr_conditioning_discard_bits": 80,
  "qr_sample_count": 4800,
  "qr_signal_amplifier_type": "zscore_mean",
  "qr_zscore_calibration_samples": 0
}}
```

This is the conditioning the ANU QRNG service publishes. The entropy server cuts its raw read into 16-byte blocks, encrypts each block on its own with AES-128 under one key, and serves the first `(128 - discard_bits) / 8` bytes of each output block. There is no chaining, no counter, no mixing with earlier reads and no key renewal: each served byte depends on its own raw block and the key only. The served bytes are uniform whatever the device's own distribution is, so the quantum arm can be compared directly with any uniform pseudo-random arm. At the defaults (the all-zero key, 80 bits discarded) every block yields 6 bytes: the standard 4,800-byte token reads 12,800 bytes from the device. qr-sampler never encrypts; the transform runs on the server.

Two rules are fixed in code, here and in the server, and cannot be configured away:

- **The key is exactly 128 bits**, written as 32 hexadecimal characters (either case; lower case in every echo and record). The key is public: it is echoed by the server and written to every token record, and it is never treated as a secret.
- **At least half of every block is discarded**: `qr_conditioning_discard_bits` is one of 64, 72, 80, 88, 96, 104, 112, 120. Any other value is refused with: "Bits discarded must be a whole number of bytes between 64 and 120. Serving more than half of each block may compromise the integrity of the signal."

The server echoes the conditioning it applied (`aes128;<key>;<discard_bits>`) and qr-sampler refuses bytes without a matching echo, so a server that predates AES conditioning produces a labelled fallback token and never raw bytes passed off as conditioned. Each token's record and token-log row carries the applied conditioning; a fallback token carries none. Conditioning is refused with the `server` amplifier (its draws are referenced to the raw device fingerprint), with calibration draws, and on any source that is not a gRPC entropy server (the in-engine seeded source included).

`hash_truncate` (SHA-256, SHA-512, SHA3-256, BLAKE2b) was retired. A request that names it, or one of `qr_conditioning_hash`, `qr_conditioning_in_bytes`, `qr_conditioning_keep_bytes`, is refused with "`hash_truncate` conditioning (SHA-256, SHA-512, SHA3-256, BLAKE2b) was retired. Use mode `aes128` with a key and the bits discarded." It is never served raw or AES bytes in its place.

### Option 2: raw, with a matched control (`prng_resample`)

Leave `qr_conditioning_mode` at `raw` and keep the device's bytes exactly as measured. The quantum arm is then non-uniform, so the control arm must be non-uniform in the same way. Qbert0G's `prng_resample` control does that: it serves seeded, PRNG-chosen windows of a frozen pool of bytes recorded from the same device before the run. The control has the card's own byte statistics and short-range correlations, but nothing measured at request time reaches its output, and every block it served can be regenerated offline from `(pool, seed, draw_index, n)`.

To use it:

1. Record a pool on the entropy server and declare the control (`scripts/record_pool.py` and the `controls:` section in Qbert0G; its deployment README has the steps).
2. Create an API key bound to the control and declare a named source instance for it on the engine:

   ```bash
   QR_ENTROPY_SOURCE_INSTANCES='{"qbert_prng_resample":{"type":"quantum_grpc","grpc_api_key":"<key bound to prng_resample>"}}'
   ```

3. Send the quantum arm with `qr_entropy_source_type: "quantum_grpc"` and the control arm with `qr_entropy_source_type: "qbert_prng_resample"`, everything else identical. The instance name is carried through every record, so the control is always labelled as pseudo-random.

What to know before choosing this option:

- The pool is a snapshot and the device drifts. On the live card the raw quantum z-mean was -2.2 while the pool recorded hours earlier gave -2.8. The match is close, not exact; record a fresh pool under a new name between study runs.
- Both arms are skewed the same way, so the sampler behaves more greedily than its temperature suggests in both. The comparison is fair, but neither arm samples from the distribution the temperature strategy intends.
- The control can also be AES-conditioned (`aes128` applies to it like to any gRPC source), which gives a third arm: conditioned pseudo-random bytes from the same pipeline.

### The raw reference (`qr_reference`)

A raw draw names what its byte mean is compared with. `ideal` (the default) is the fair byte, 127.5 with the uniform-byte spread, exactly as before the key existed. `frozen` is the serving card's characterised baseline; `sliding` is the card's own recent draws. The entropy server computes both and sends the mean and standard error it applied, and the `zscore_mean` amplifier turns the draw into `u = Phi((sample_mean - ref_mean) / ref_se)`.

> A frozen baseline sees a sustained push, and it also reads the card's drift as a push. A sliding baseline removes drift, and with it any push that lasts longer than the window.

What the statistic is, how each reference is computed, how the window is chosen and when a card is characterised again is described once, in Qbert0G's [`docs/INSTRUMENT.md`](https://github.com/Entropic-Science/Qbert0G/blob/main/docs/INSTRUMENT.md).

On the qr-sampler side:

```json
{"extra_args": {
  "qr_entropy_source_type": "quantum_grpc",
  "qr_conditioning_mode": "raw",
  "qr_reference": "sliding",
  "qr_signal_amplifier_type": "zscore_mean",
  "qr_zscore_calibration_samples": 0
}}
```

- `frozen` and `sliding` are refused unless the mode is `raw`, the source is gRPC-backed, the amplifier is `zscore_mean`, calibration is 0, and `qr_population_mean` and `qr_population_std` are at their defaults.
- The bytes are used only when the server reports the reference it applied. `sliding` asked and `frozen` applied is accepted: it is the cold start, before the server's window is full, and the record says so. Any other answer (none applied, the other one applied, an unusable standard error) gives a labelled fallback token, compared with the ideal byte.
- Every raw token from a source the server tracks records both `z_frozen` and `z_sliding`, whichever drove the sampling, so a study can be read under the other reference afterwards. See [Per-request token log](#per-request-token-log) for the fields.

AES-128 is the mode the Entropic Science applications use by default (qr-llm-api, qr-llm-owui, qr-llm-evals). The matched control is available here and in Qbert0G for experiments that must keep the raw bytes; qr-llm-evals does not offer it.

## Presets

A preset is a named bundle of `qr_*` overrides that callers opt into via `qr_preset` (per-request) or `QR_PRESET` (env var, process-wide default). Six ship built in:

| Preset | What it does | Status |
|---|---|---|
| `creative_sampling` | `hvh_drift` strategy with the V6_HVD_R01_01 winner hyperparameters + dynamic min-p | **Experimental** |
| `normal_t1` | Vanilla `fixed` strategy at T=1, no top-k / top-p truncation | Stable baseline |
| `qthought` | Entropy profile for the `QthoughtRoller` decode lane (quantum source + `zscore_thought`) | Frozen research lineage |
| `qthought_think` | REFLECT sampling lane for qr-llm-qthought (coherence-gated EDT, truncated; `server` amplifier, 6,000-byte fallback fetch) | Frozen research lineage |
| `qthought_voice` | SPEAK sampling lane for qr-llm-qthought (EDT + nucleus/top-k, 10,000-byte fetch) | Frozen research lineage |
| `qthought_purity` | Server-draw mode: `server` amplifier + `coherence_gate` over `fixed` at T=1 (PurityService required; degrades fail-safe) | QPI default composition |

`creative_sampling` reflects the v6-era winner; the v7 campaign (qr-llm-research `research/dynamic-temperature-sampling`) has finalists pending verification — this preset will be revised from the verified tier winners.

The three historical `qthought*` presets are scientific lineage consumed by the sibling [qr-llm-qthought](https://github.com/Entropic-Science/LiveLM-backend) service — their values are pinned by contract tests on both sides. Do not tune them casually.

```bash
# Process-wide
QR_PRESET=creative_sampling vllm serve Qwen/Qwen2.5-1.5B-Instruct

# Per-request
curl http://localhost:8000/v1/completions -H "Content-Type: application/json" -d '{
  "model": "Qwen/Qwen2.5-1.5B-Instruct",
  "prompt": "The nature of randomness is",
  "max_tokens": 100,
  "extra_args": {"qr_preset": "creative_sampling"}
}'
```

Per-request `qr_preset` beats the `QR_PRESET` env var; per-request `qr_*` keys override individual values inside the active preset:

> **`QR_PRESET` on a shared engine.** The env preset is expanded into the process defaults that every request merges over. A request that names its own `qr_preset` still inherits every field of the env preset that its own preset and keys do not set (amplifier, `sample_count`, calibration draws). On an engine that serves more than one application, leave `QR_PRESET` unset and have each caller send its full envelope; the vLLM adapter logs a warning at startup when it is set.

```json
{"extra_args": {"qr_preset": "creative_sampling", "qr_hvh_t_base": 1.2}}
```

> **Heads up:** `creative_sampling` is research-grade. Pin to `normal_t1` (or omit `qr_preset` entirely) for reproducible baselines.

---

## Per-request parameter overrides

Override sampling parameters on individual requests via `extra_args`:

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "prompt": "The nature of randomness is",
    "max_tokens": 100,
    "extra_args": {
      "qr_temperature_strategy": "edt",
      "qr_top_k": 100,
      "qr_top_p": 0.95,
      "qr_sample_count": 40960,
      "qr_diagnostic_mode": true
    }
  }'
```

Infrastructure fields (gRPC address/mode, fallback mode, quotas, OpenEntropy conditioning, ...) cannot be overridden per-request — they are set at server startup, and attempts are rejected with a clean validation error. The per-request set is derived from field metadata in `config/model.py`, so the tables below are always in sync with the code.

Two per-request knobs change the shape of the pipeline itself:

- **`qr_bypass`** (default `false` — bare requests never bypass): skip qr-sampler's sampling pipeline for this request entirely. Its logits rows pass through the engine adapter untouched, so the engine's native sampler applies (the standard `temperature`/`top_p`/`top_k`/`seed` request params). Zero entropy is drawn, and no sampling records or perf telemetry are produced. This is how all static baselines run in the v7 research campaign — bypass rows never interleave entropy draws with a concurrent QR lane. `QR_BYPASS=true` makes the whole server a vanilla vLLM passthrough, with `qr_bypass: false` as the per-request opt-back-in.
- **`qr_truncate_first`** (default `false` = strict no-op): apply the min-p mask on the RAW (temperature-free) probability distribution first, then temperature on the kept support — the selector order the truncate-first families require (`evdt_tt`'s defining property; `tt_exchange`'s exact V6 order). Default `false` preserves the pinned selector order (top-k → softmax → min-p → top-p → CDF; AGENTS.md invariant 15). Scale caveat: under `qr_truncate_first` the winning min-p threshold (strategy-emitted, or the `qr_min_p_base` fallback) applies to raw probabilities, so values tuned for the default scale-then-truncate order are on a different probability scale there.

---

## Configuration reference

All configuration is done via environment variables with the `QR_` prefix (a `.env` file works too — pydantic-settings loads it automatically). Per-request overrides use the `qr_` prefix in `extra_args`.

### Infrastructure fields (NOT per-request overridable)

| Environment variable | Default | Description |
|---|---|---|
| `QR_GRPC_SERVER_ADDRESS` | `localhost:50051` | gRPC entropy server address (`host:port` or `unix:///path`) |
| `QR_GRPC_TIMEOUT_MS` | `5000` | gRPC call timeout in milliseconds |
| `QR_GRPC_RETRY_COUNT` | `2` | Retry attempts after gRPC failure |
| `QR_GRPC_MODE` | `unary` | Transport mode: `unary`, `server_streaming`, `bidi_streaming` |
| `QR_GRPC_METHOD_PATH` | `/qr_entropy.EntropyService/GetEntropy` | gRPC method path for unary RPC |
| `QR_GRPC_STREAM_METHOD_PATH` | `/qr_entropy.EntropyService/StreamEntropy` | Streaming method path (empty disables streaming) |
| `QR_GRPC_DRAW_METHOD_PATH` | `/qr_purity.PurityService/GetDraw` | Unary server-integrated draw method path (empty disables the draw handle) |
| `QR_GRPC_DRAW_STREAM_METHOD_PATH` | `/qr_purity.PurityService/StreamDraws` | Bidi-streaming draw method path (empty disables the draw stream handle) |
| `QR_GRPC_API_KEY` | *(empty)* | API key sent via gRPC metadata (empty = no auth; never logged) |
| `QR_GRPC_API_KEY_HEADER` | `api-key` | gRPC metadata header name for the API key |
| `QR_FALLBACK_MODE` | `system` | Fallback when primary fails: `error`, `system`, `mock_uniform` |
| `QR_QRNG_MAX_BYTES_PER_REQUEST` | `35200` | Provider quota: max bytes per gRPC request |
| `QR_QRNG_MAX_REQUESTS_PER_MINUTE` | `500` | Provider quota: request rate ceiling |
| `QR_QRNG_MAX_BYTES_PER_DAY` | `524288000` | Provider quota: daily byte budget (500 MiB) |
| `QR_CB_WINDOW_SIZE` | `100` | Rolling latency window size for P99 computation |
| `QR_CB_MIN_TIMEOUT_MS` | `50.0` | Minimum adaptive timeout in milliseconds |
| `QR_CB_TIMEOUT_MULTIPLIER` | `1.5` | Multiplier applied to P99 latency for adaptive timeout |
| `QR_CB_RECOVERY_WINDOW_S` | `10.0` | BASE seconds before half-open retry after circuit opens |
| `QR_CB_RECOVERY_WINDOW_MAX_S` | `60.0` | Exponential-backoff cap for the recovery window |
| `QR_CB_MAX_CONSECUTIVE_FAILURES` | `3` | Consecutive failures before the circuit opens |
| `QR_ECDF_CALIBRATION_SAMPLES` | `2000` | ECDF amplifier calibration window |
| `QR_OE_CONDITIONING` | `raw` | OpenEntropy conditioning: `raw`, `vonneumann`, `sha256` |
| `QR_OE_SOURCES` | *(empty)* | OpenEntropy source allow-list (comma-separated; empty = all) |
| `QR_OE_PARALLEL` | `true` | OpenEntropy parallel harvesting |
| `QR_OE_TIMEOUT` | `5.0` | OpenEntropy harvest timeout (s) |
| `QR_PRESET` | *(unset)* | Process-wide default preset |

### Per-request token log

A request can ask the sampler to write down, for every token it generates, the
uniform draw `u` and the stretch of the cumulative distribution that belongs to
the token it picked. With those two a reader can check, token by token, that the
sampler picked the token its draw selects.

Turn it on for the server by setting `QR_TOKEN_LOG_DIR`, and for a request by
sending both keys in `vllm_xargs`:

```json
{"qr_token_log": true, "qr_request_id": "run_ab12/qrng/card:0007"}
```

The file is `<QR_TOKEN_LOG_DIR>/<request id>.jsonl`, with `/` in the id written
as `__`. The id may use letters, digits and `._:/@=+-`. Every line is one JSON
object. The first line is the header:

```json
{"event": "header", "log_version": 2, "sampler_version": "0.1.0", "entropy_source": "quantum_grpc"}
```

| Field | Meaning |
|---|---|
| `log_version` | The layout of the file. It is raised when a field of a token line is removed or changes meaning, so a reader can refuse a file it would misread. This document describes version 2 |
| `sampler_version` | The installed qr-sampler |
| `entropy_source` | The source the request was routed to (its `qr_entropy_source_type` after presets and defaults). It says what was asked for; `entropy_is_fallback` on a token line says whether that token got it |

Then one line per token:

| Field | Meaning |
|---|---|
| `token_index` | Position of the token in the reply, from 0 |
| `token_id`, `token_rank`, `token_prob` | The token picked, its rank among the candidates, its probability |
| `u_value` | The uniform draw that selected it |
| `cdf_lo`, `cdf_hi` | The token's bracket: candidates are laid end to end in descending probability, and the token is the one whose bracket holds `u_value` |
| `temperature_used`, `min_p_used`, `num_candidates` | The sampling settings in force for this token |
| `choice_entropy` | The effective choice entropy of this token, in nats: `-sum q ln q` over the distribution `q` the draw selected from, after temperature, min-p, top-k, top-p and renormalisation. `exp(choice_entropy)` is the effective number of choices; one candidate gives 0.0. It depends on the distribution alone, not on `u` or on the source, so a fallback token has it too. It is not the model's entropy before the sampler acts (`shannon_entropy` on the in-process record), which the log does not carry |
| `entropy_is_fallback` | Whether this draw came from the fallback source |
| `sample_mean`, `sample_count` | The mean of the bytes the draw was made of, and how many there were (`null` on the server-draw path) |
| `entropy_device` | The card or control that served the bytes, as the entropy server reported it (`null` when it reported none, and on a fallback token) |
| `keying` | How a server control keyed the block: `seed`, `reply` or `nonce` (`null` for a card and on a fallback token) |
| `ref_kind`, `ref_applied` | The raw reference asked for (`ideal`, `frozen`, `sliding`) and the one that drove `u` (`sliding` asked and `frozen` applied is the cold start) |
| `ref_mean`, `ref_se` | The mean and standard error `u` was computed with: `u = Phi((sample_mean - ref_mean) / ref_se)`, clamped |
| `z_frozen`, `z_sliding` | The server's `z` of this draw against the card's frozen baseline and against its sliding window, whichever drove the sampling (`null` where the server sent none) |
| `ref_fingerprint`, `ref_window`, `ref_fill` | The hash of the fingerprint, the server's window length W, and the draws in the window for this draw |
| `timestamp_ns` | When sampling of the token began: wall-clock time in nanoseconds since the epoch |

The first token's line also has `top_entries`: the candidates after temperature
and truncation as `[token_id, probability]` pairs, most probable first, cut at
the smallest set holding 0.9995 of the probability. Later lines leave the
candidate list out, which keeps a line under about 650 bytes.

A line with an `event` field is not a token and has no `token_id`; a reader of
token lines skips every such line. Besides the header there are two, each
written just before the line of token `k`:

- `{"event": "freeze", "token_index": k, "frozen_ms": n}`: the archived
  YieldingScheduler froze the reply before token `k`, for `n` milliseconds. No
  engine writes it now; logs written while the freeze was on still hold it.
- `{"event": "resume", "token_index": k}`: the engine took the reply out of its
  running batch after token `k - 1` and added it again. vLLM does this when it
  preempts a reply because the KV cache is full. The tokens and the lines are
  kept; the sampler state of the reply was rebuilt, so a stateful temperature
  strategy starts again at token `k`.

What a reader can rely on:

- Lines are numbered by the token's position in the reply. The engine samples
  a step or two past the token that ends a reply and discards them, so a file
  can hold more token lines than the reply has tokens. The first lines, up to
  the reply's length, are the reply's.
- A request that the engine preempts and adds again continues its file: the
  lines already written stay, and a `resume` line marks the place.
- A file is rewritten from the start when its request id is used again.
- Only the worker that samples writes. With pipeline parallelism every worker
  of the engine is told of every request, and the file is opened by the first
  token line, so a worker that never samples never touches it.

Version 1 of the layout (qr-sampler before December 2026) had no header, put
`entropy_source_used` on the first token's line, and its `timestamp_ns` was a
monotonic counter of the machine, not wall-clock time.

The reference fields are on every row of a byte-path token. A fallback token's
row, and a row on the server-draw path, has none of them.

The log never changes sampling. The two keys are not part of the configuration,
so a logged request has the same config hash and draws the same tokens as the
same request without them. Probabilities are 32-bit floats inside the engine,
so a bracket's width equals `token_prob` to about 1e-7, not exactly.

Environment-only settings (read outside the config model):

| Environment variable | Default | Description |
|---|---|---|
| `QR_ENTROPY_STATUS_FILE` | `<tempdir>/qr_entropy_status.json` | Cross-process entropy-status file (`telemetry/status_file.py`); empty string disables |
| `QR_SAMPLER_ENGINE_FILE` | `<tempdir>/qr_sampler_engine_info.json` | Where the sampler writes how the engine was started (slots, queue policy) for `GET /health/entropy`; empty string disables |
| `QR_PREINIT_ENTROPY_SOURCES` | `quantum_grpc,system` | Sources the vLLM adapter pre-initialises pipelines for |
| `QR_TOKEN_LOG_DIR` | unset | Directory for per-request token logs (`logging/token_log.py`). Unset means no request can write one. |

### Sampling parameters (per-request overridable)

| Environment variable | extra_args key | Default | Description |
|---|---|---|---|
| `QR_ENTROPY_SOURCE_TYPE` | `qr_entropy_source_type` | `system` | Entropy source for this request (must be pre-initialised) |
| `QR_ENTROPY_PREFETCH` | `qr_entropy_prefetch` | `true` | Pipelined commit-then-fetch prefetch |
| `QR_SIGNAL_AMPLIFIER_TYPE` | `qr_signal_amplifier_type` | `zscore_mean` | Signal amplification algorithm (`server` = server-draw mode) |
| `QR_DRAW_SOURCE_ID` | `qr_draw_source_id` | *(empty)* | Source id for server-integrated draws (empty = server's API-key binding) |
| `QR_DRAW_BLOCK_BYTES` | `qr_draw_block_bytes` | `0` | Raw block size for server-integrated draws (`0` = server default) |
| `QR_SAMPLE_COUNT` | `qr_sample_count` | `4800` | Entropy bytes fetched per token (800 AES blocks at the default discard) |
| `QR_POPULATION_MEAN` | `qr_population_mean` | `127.5` | Null-hypothesis mean for byte values |
| `QR_POPULATION_STD` | `qr_population_std` | `73.90027063549903` | Null-hypothesis standard deviation of one uniform byte, `sqrt((256^2 - 1) / 12)`. Until December 2026 the default was `255 / sqrt(12)` = 73.612, which made every `z` 0.39% too large |
| `QR_CONDITIONING_MODE` | `qr_conditioning_mode` | `raw` | `raw` serves the device's measured bytes; `aes128` has the entropy server encrypt its raw read with AES-128 block by block and serve only the head of each output block (uniform bytes). gRPC sources and byte-path amplifiers only |
| `QR_CONDITIONING_KEY` | `qr_conditioning_key` | `00000000000000000000000000000000` | `aes128`: the public 128-bit key, 32 hexadecimal characters |
| `QR_CONDITIONING_DISCARD_BITS` | `qr_conditioning_discard_bits` | `80` | `aes128`: bits discarded from each 128-bit output block, one of 64, 72, ..., 120 (at least half) |
| `QR_UNIFORM_CLAMP_EPSILON` | `qr_uniform_clamp_epsilon` | `1e-10` | Clamp u to avoid degenerate CDF |
| `QR_TEMPERATURE_STRATEGY` | `qr_temperature_strategy` | `fixed` | Strategy: `fixed`, `edt`, `edt_paper`, `hvh_drift`, `coherence_gate`, `tt_exchange`, `evdt_tt`, `gdt`, `dynatemp`, `belltemp`, `mix_temperatures`, `ring_buffer_ar` |
| `QR_COHERENCE_THRESHOLD` | `qr_coherence_threshold` | `3.5` | Minimum `coherence_z` for the gate to open |
| `QR_COHERENCE_T_BOOST_MAX` | `qr_coherence_t_boost_max` | `0.5` | Max temperature boost at `coherence_r = 1` |
| `QR_COHERENCE_EMA_ALPHA` | `qr_coherence_ema_alpha` | `0.3` | EMA smoothing for the gate boost |
| `QR_COHERENCE_INNER_STRATEGY` | `qr_coherence_inner_strategy` | `fixed` | Inner strategy the coherence gate composes over |
| `QR_FIXED_TEMPERATURE` | `qr_fixed_temperature` | `1.0` | Constant temperature (fixed strategy) |
| `QR_EDT_BASE_TEMP` | `qr_edt_base_temp` | `0.8` | Base coefficient for EDT |
| `QR_EDT_EXPONENT` | `qr_edt_exponent` | `0.5` | Power-law exponent for EDT |
| `QR_EDT_MIN_TEMP` | `qr_edt_min_temp` | `0.1` | EDT temperature floor |
| `QR_EDT_MAX_TEMP` | `qr_edt_max_temp` | `2.0` | EDT temperature ceiling |
| `QR_HVH_T_BASE` (+ other `QR_HVH_*`) | `qr_hvh_*` | see `qr-sampler info preset creative_sampling` | HVH-drift family knobs |
| `QR_EDTP_*`, `QR_TT_*`, `QR_EVDT_*`, `QR_GDT_*`, `QR_DYNATEMP_*`, `QR_BELLTEMP_*`, `QR_MIX_*`, `QR_RBA_*` | `qr_edtp_*`, `qr_tt_*`, `qr_evdt_*`, `qr_gdt_*`, `qr_dynatemp_*`, `qr_belltemp_*`, `qr_mix_*`, `qr_rba_*` | V5/V6-lineage defaults in `config/model.py` | Research strategy family knobs (see Temperature strategies above) |
| `QR_TOP_K` | `qr_top_k` | `0` | Top-k filtering (`<=0` disables) |
| `QR_TOP_P` | `qr_top_p` | `1.0` | Nucleus sampling threshold (`1.0` disables) |
| `QR_MIN_P_BASE` | `qr_min_p_base` | `0.0` | Static min-p floor (`0.0` = strict no-op; strategy-emitted per-token min-p always wins) |
| `QR_TRUNCATE_FIRST` | `qr_truncate_first` | `false` | Min-p on the raw distribution before temperature (truncate-first families) |
| `QR_REFERENCE` | `qr_reference` | `ideal` | Raw reference: `ideal` (the fair byte), `frozen` (the card's characterised baseline) or `sliding` (the card's recent draws). The last two are applied by the entropy server and need `raw`, a gRPC source, `zscore_mean` and calibration 0 (see [The raw reference](#the-raw-reference-qr_reference)) |
| `QR_ENTROPY_CARD` | `qr_entropy_card` | *(empty)* | Card pin: the device id that must serve every draw of the request (gRPC sources only). The bytes are used only when the server reports that card; otherwise the token is a labelled fallback |
| — | `qr_seed` | none | Deterministic-lane seed. On `seeded_prng` it keys the in-engine source; on a gRPC source (`quantum_grpc` or a named instance) it is sent to the server as a control seed and the bytes are used only when the server reports `keying: seed` (see `docs/determinism.md` §5.3.1) |
| `QR_BYPASS` | `qr_bypass` | `false` | Skip the qr pipeline; engine-native sampling for this request |
| `QR_LOG_LEVEL` | `qr_log_level` | `summary` | Logging: `none`, `summary`, `full` |
| `QR_DIAGNOSTIC_MODE` | `qr_diagnostic_mode` | `false` | Store all token records in memory |
| — | `qr_token_log`, `qr_request_id` | off | Write this request's per-token log to `<QR_TOKEN_LOG_DIR>/<request id>.jsonl` (see [Per-request token log](#per-request-token-log)). Log controls only: they are not configuration and do not change the config hash or what is sampled. `qr_request_id` is also the reply's identity: every draw sends it to the entropy server (which keeps one card per reply), and the end of the request releases it. A request without one gets a random id when it is added. |
| — | `qr_request_class` | `interactive` | `interactive` or `research`. A log argument like `qr_request_id`: not configuration, no config hash change, nothing sampled changes; it reaches the entropy server as the draw's `request_class` (empty when the request sends none). |

---

## Setting up your own entropy source

qr-sampler is designed to connect *any* randomness source to LLM token sampling. There are two approaches.

### Approach A: gRPC server (recommended)

Implement a gRPC server. You can use the built-in `qr_entropy.EntropyService` protocol (example servers provided; [Qbert0G](https://github.com/Entropic-Science/Qbert0G) is the production reference implementation), or your own proto as long as field 1 carries the byte count (request) and random bytes (response).

#### 5-minute walkthrough

1. **Copy the template:**

```bash
cp examples/servers/qrng_template_server.py my_qrng_server.py
```

2. **Implement three methods** in the `QRNGHardware` class:

```python
class QRNGHardware:
    def __init__(self, device_path="/dev/qrng0"):
        self._device = open(device_path, "rb")

    def generate(self, n_bytes: int) -> bytes:
        # CRITICAL: Generate entropy NOW, not from a buffer.
        # The quantum measurement must happen during this call.
        return self._device.read(n_bytes)

    def close(self):
        self._device.close()
```

3. **Run it:**

```bash
python my_qrng_server.py --port 50051
```

4. **Point qr-sampler at it:**

```bash
export QR_ENTROPY_SOURCE_TYPE=quantum_grpc
export QR_GRPC_SERVER_ADDRESS=localhost:50051
```

The template handles all gRPC boilerplate (unary + bidirectional streaming, health checks, graceful shutdown). You only write the hardware-specific code.

#### The gRPC protocol

```protobuf
service EntropyService {
  rpc GetEntropy (EntropyRequest) returns (EntropyResponse);
  rpc StreamEntropy (stream EntropyRequest) returns (stream EntropyResponse);
}

message EntropyRequest {
  int32 bytes_needed = 1;
  int64 sequence_id = 2;
}

message EntropyResponse {
  bytes data = 1;
  int64 sequence_id = 2;
  int64 generation_timestamp_ns = 3;
  string device_id = 4;
}
```

Any language that supports gRPC can implement this server. Servers that echo `sequence_id` additionally get verifiable post-selection ordering under prefetch (see the commit-then-fetch section above).

#### Just-in-time constraint

The entropy must be generated **after** the client sends the request, not from a pre-generated pool:

- No buffering or caching of previously generated bytes
- The physical measurement happens during the `generate()` call
- `generation_timestamp_ns` in the response proves freshness

#### Deployment options

**systemd (Linux):**

```bash
sudo cp examples/systemd/qr-entropy-server.service /etc/systemd/system/
sudo cp examples/systemd/qr-entropy-server.env /etc/default/qr-entropy-server
sudo systemctl enable --now qr-entropy-server
```

**Unix domain sockets** (lowest latency for co-located hardware): see the Quantum gRPC section above. Ready-made per-host compose profiles live under `deployments/`.

### Approach B: Python plugin (in-process)

For entropy sources that don't need a separate server, implement the `EntropySource` ABC directly:

```python
from qr_sampler.entropy.base import EntropySource
from qr_sampler.entropy.registry import register_entropy_source


@register_entropy_source("my_source")
class MyEntropySource(EntropySource):
    @property
    def name(self) -> str:
        return "my_source"

    @property
    def is_available(self) -> bool:
        return True

    def get_random_bytes(self, n: int) -> bytes:
        return my_hardware.read(n)

    def close(self) -> None:
        my_hardware.disconnect()
```

Register via entry points in your package's `pyproject.toml`:

```toml
[project.entry-points."qr_sampler.entropy_sources"]
my_source = "my_package.entropy:MyEntropySource"
```

Then set `QR_ENTROPY_SOURCE_TYPE=my_source`.

### Validation

Test your entropy source:

```python
from qr_sampler.config import QRSamplerConfig
from qr_sampler.entropy.qgrpc import QuantumGrpcSource

config = QRSamplerConfig(
    entropy_source_type="quantum_grpc",
    grpc_server_address="localhost:50051",
)
source = QuantumGrpcSource(config)

data = source.get_random_bytes(1024)
assert len(data) == 1024

print(source.health_check())  # {'source': 'quantum_grpc', 'healthy': True, ...}
source.close()
```

For statistical validation, check that your source produces uniform byte distributions:

```python
import numpy as np
from scipy import stats

data = source.get_random_bytes(100_000)
samples = np.frombuffer(data, dtype=np.uint8)

stat, p_value = stats.kstest(samples / 255.0, "uniform")
print(f"KS statistic: {stat:.6f}, p-value: {p_value:.6f}")
# p-value should be > 0.05 for a good entropy source
```

---

## Downstream consumers and the contract module

qr-sampler has a second, non-vLLM consumer: [qr-llm-qthought](https://github.com/Entropic-Science/LiveLM-backend), a proto-thought chatbot engine that drives its case-frame grammar with the `QthoughtRoller` — the same entropy stack, applied to discrete choices instead of token logits.

Downstream repos import **only** through `qr_sampler.contract` (roller + provenance types, config + presets, entropy primitives, exceptions, `CONTRACT_VERSION`). Everything else is internal and free to move. Contract tests on both sides guard the seam; see `AGENTS.md` for the rules.

---

## Project structure

```
src/qr_sampler/
├── __init__.py                    # Version + re-exports (import is side-effect-free)
├── __main__.py                    # CLI entry: python -m qr_sampler
├── exceptions.py                  # Exception hierarchy
├── contract.py                    # Cross-repo import surface (CONTRACT_VERSION)
├── qthought.py                    # QthoughtRoller: entropy-driven discrete choices
├── config/
│   ├── model.py                   # QRSamplerConfig (pydantic-settings; per-request set from field metadata)
│   ├── presets.py                 # BUILTIN_PRESETS + PRESET_* constants + expansion
│   └── resolve.py                 # resolve_config() + validate_extra_args()
├── core/                          # Engine-agnostic pipeline (NO torch)
│   ├── pipeline.py                # SamplingPipeline + factories + derive_commit_nonce
│   └── types.py                   # SamplingResult
├── engines/
│   ├── base.py / registry.py      # EngineAdapter ABC + registry
│   └── vllm/                      # adapter.py (LogitsProcessor) + telemetry.py
├── entropy/
│   ├── base.py / registry.py      # EntropySource ABC + lazy-builtin registry
│   ├── system.py / timing.py / mock.py / openentropy.py / fallback.py
│   └── qgrpc/                     # Quantum gRPC: source, transport, channel, breaker, preprobe
├── amplification/                 # zscore_mean, zscore_thought, ecdf + registry
├── temperature/                   # fixed, edt, hvh_drift + registry
├── selection/                     # TokenSelector (top-k → softmax → min-p → top-p → CDF)
├── logging/                       # TokenSamplingRecord + SamplingLogger
├── telemetry/                     # status_file.py (cross-process entropy status)
├── proto/                         # wire.py + entropy_service proto/pb2 stubs
├── profiles/                      # Declarative YAML metadata for the CLI
├── cli/                           # list / info / validate / build
└── templates/                     # Jinja2 for qr-sampler build

scripts/check.py                   # One-command verification (lint/format/types/security/tests)
examples/                          # servers/, docker/, systemd/
deployments/                       # Per-host compose profiles
```

---

## Statistical analysis

qr-sampler includes statistical tests (in `tests/test_statistical_properties.py`, requires `scipy`) that validate the mathematical properties of the sampling pipeline:

- **KS-test for u-value uniformity**: under the null hypothesis (no bias), amplified `u` values are uniform on (0, 1).
- **Bias detection**: a small per-byte mean shift produces a statistically detectable shift in the `u` distribution — the amplification system is sensitive enough for weak-signal integration experiments.
- **EDT monotonicity**: higher-entropy logit distributions get higher temperatures.

```bash
pytest tests/test_statistical_properties.py -v
```

---

## Development

```bash
git clone https://github.com/Entropic-Science/qr-sampler.git
cd qr-sampler
pip install -e ".[dev]"

# Everything at once (lint, format, types, security, tests) — CI runs this too
python scripts/check.py

# Subsets
python scripts/check.py --only lint,format
python scripts/check.py --only tests

# Pre-commit hooks (invoke the same checks)
pre-commit install
pre-commit run --all-files
```

See `AGENTS.md` for the architecture invariants and extension recipes, and `CONTRIBUTING.md` for the contribution workflow.

---

## Learnings

What running qr-sampler under the qr-llm-evals research harness taught us (December 2026):

- **Install with `pip install` at every deploy**, also for an editable install. The version string comes from
  setuptools-scm and is fixed at install time; a stale one is what a consumer records.
- **The test suite writes the engine's status files at their default paths.** On a machine that runs the
  engine, set `QR_ENTROPY_STATUS_FILE=` and `QR_SAMPLER_PERF_FILE=` to empty for a test run, or it overwrites
  the live files. The whole suite against vLLM 0.24.0 takes about 10 seconds (1,811 tests, 13 December 2026).
- **The engine reports its settings** (`--max-num-seqs`, the scheduling policy) as `engine` on
  `GET /health/entropy`, because vLLM publishes neither. The harness's readiness check reads it.
- **People first is vLLM's priority queue, not a freeze.** The freeze scheduler is archived and off; research
  requests are sent with a higher priority value than interactive ones, so people go first.
- **A token log restarts when a request id is reused** (a row for position 0 truncates the file). A client that
  sends a reply again must give it a new request id.
- **"Not a fallback" is not "from a card".** A lane bound to a pseudo-random source writes
  `entropy_is_fallback: false`; a consumer must also check which source served the draw.
- **Timestamps are wall-clock** (`time.time_ns()`); a monotonic counter restarts with the machine.
- **CI runs only for pull requests into `main`.** A stacked pull request gets no checks.

---

## License

Apache 2.0 — see [LICENSE](LICENSE) for details.
