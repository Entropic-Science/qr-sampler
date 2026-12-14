# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Removed — the freeze of research replies, archived

#### 2026-12-14

- `engines/vllm/scheduler.py` (`YieldingScheduler`) and `engines/vllm/freeze.py`
  (the registry of freezes) move to `archive/vllm-freeze/` with their three test
  files; the adapter no longer parks or restores a reply's state, and the freeze
  status file is gone (`QR_SAMPLER_FREEZE_FILE`, `QR_FREEZE_DIR`). The box never
  ran it: a person goes first by the spare slots and vLLM's priority queue.
  `GET /health/entropy` keeps `interactive_active: null`, `research_frozen: 0`
  and `engine.freeze: false` for clients that read them. The vLLM helpers that
  `test_vllm_slot_rule.py` needs are in `tests/test_engines/vllm_real_engine.py`.

### Tests — copies removed, four weak tests now assert

#### 2026-12-13

- `test_zscore_thought.py` drops eleven tests copied from `test_zscore.py`;
  their inputs join the test that holds the thought amplifier byte-identical
  to `zscore_mean`. The two groups of "does not raise" validation tests
  (`TestValidateExtraArgs`, `TestValidateParams`) are one parametrized test
  each.
- The two `close()` tests spy on what they claim to delegate to, the small
  vocabulary test proves the CDF fast path is skipped, and the Qbert0G mirror
  check reports a skip when the sibling checkout is absent. No source changed.

### Changed — the qr-server profile keeps four spare slots for people

#### 2026-12-13

- The profile's rule for sharing the engine is now: the engine has the study's
  streams plus four slots (`SHARED_MAX_NUM_SEQS = QR_EVALS_MAX_INFLIGHT + 4`),
  so a person's request starts at once and the study keeps every stream; a
  fifth request at the same time waits for the next slot that frees, ahead of
  research. It replaces "the study fills every slot" of the entry below. The
  documents describe the three layers that put a person first (the engine's
  slots, its priority queue, the card lock of Qbert0G) and what guards a study
  on each. No engine code changed.
- `tests/test_engines/test_vllm_slot_rule.py` pins the spare slots on vLLM's
  real scheduler: a person starts in the next step and no reply gives way; the
  study's replies never wait while people fit in the spare slots; one person
  more waits and takes the next freed slot before the study does.
- `GET /health/entropy` has a new block `engine`:
  `{"max_num_seqs": n, "scheduling_policy": "priority", "freeze": false}`, the
  engine's slots, the order of its queue and whether it runs the freeze
  scheduler. The sampler writes them when it is built
  (`QR_SAMPLER_ENGINE_FILE`, default `<tempdir>/qr_sampler_engine_info.json`).
  vLLM publishes none of them, and the rule above depends on numbers set in
  two services: a client can now check them instead of trusting them.

### Added — a `resume` row in the token log; the slot rule documented and pinned

#### 2026-12-13

- A reply that the engine took out of its running batch and added again gets a
  row `{"event": "resume", "token_index": k}` in its token log, before token
  `k`. vLLM does this when it preempts a reply because the KV cache is full.
  The reply's tokens and rows were already kept; what was not recorded is that
  the sampler state of the reply is rebuilt at that point. A reader that skips
  rows with an `event` field, as the README asks, is not affected, and the
  layout version stays 2. A reply that comes back from a freeze with its state
  gets no such row.
- The qr-server profile now describes how a study and people share the engine:
  the study fills every slot, and a person's request takes the next slot that a
  research reply frees (vLLM's priority queue; research sends the higher
  `priority`). The freeze stays in the tree and is off on the box.
  `tests/test_engines/test_vllm_slot_rule.py` pins the queue's behaviour on
  vLLM's real scheduler. A chat never adds a reply beyond the slots; it can
  add one card reader when it takes the slot of a pseudo-random reply, and the
  profile says so.
- The profile also says what to watch: when the KV cache is full vLLM preempts
  a research reply, and with four steps out at once it can add the reply again
  before its last tokens have returned (seen on vLLM 0.24.0's scheduler; the
  workers were not observed). Size the slots below the engine's KV capacity and
  watch `vllm:num_preemptions_total`.
- Fixed: the log line of a reply coming back from a freeze carried the event
  name `freeze` instead of `entropy.request.thawed`.

### Changed — the token log, the amplifier's constant and what the engine says of itself

#### 2026-12-13

- **`population_std` defaults to 73.90027063549903**, the standard deviation of
  one uniform byte, `sqrt((256^2 - 1) / 12)` (`UNIFORM_BYTE_STD` in
  `config/model.py`). It was `255 / sqrt(12)` = 73.612, the value of a
  continuous uniform on [0, 255]. Every `z` was therefore 0.39% too large and
  `u` was slightly too often near 0 and 1, in every lane alike: on AES-conditioned
  bytes the standard deviation of `z` measured 1.004. **This changes the tokens
  of every request that does not send `qr_population_std`**, seeded replays
  included. To reproduce a request recorded before the change, send
  `qr_population_std: 73.61215932167728`. A request with a `frozen` or
  `sliding` reference is not affected (its standard error comes from the
  entropy server).
- **Token log, layout version 2.** The first line of a file is a header,
  `{"event": "header", "log_version": 2, "sampler_version": ..., "entropy_source": ...}`.
  `entropy_source` is the source the request was routed to; it replaces
  `entropy_source_used`, which was on the first token's line only and is gone.
  `timestamp_ns` is wall-clock time; it was a monotonic counter although the
  record's documentation said otherwise (`TokenSamplingRecord.timestamp_ns` is
  corrected with it). A reader that skips every line with an `event` field, as
  the README has always asked, reads the token lines unchanged.
- **A preempted request keeps its token log.** vLLM removes a preempted request
  and adds it again; the re-add used to empty the file, and the next token then
  stopped the log because its position did not follow. A writer now opens its
  file at its first token line: position 0 starts the file, a later position
  continues the one that is there.
- **Only the worker that samples writes a token log.** With pipeline
  parallelism every worker has a logits processor and each opened every
  request's file; on the return from a freeze the workers that never sample
  wrote the freeze line at the start of it, over the first token's line. A
  writer that is given no token line now touches nothing, and a freeze line is
  written with the token line that follows it. The freeze
  (`--scheduler-cls ...YieldingScheduler`) no longer damages token logs.
- **`GET /health/entropy` names what is installed**: `sampler_version`,
  `token_log_version` and `entropy_server` (`api_level` and `version` as the
  entropy server reported them). `EntropyResponse` has a new field 18,
  `server_version`; `ByteMeta.server_version` and
  `QuantumGrpcSource.server_version` carry it. A server older than the field
  sends none and nothing else changes.
- `VLLMAdapter.close()` closes the token logs of the requests still in the
  batch.

### Changed — the freeze scheduler supports vLLM 0.24.x

#### 2026-12-12

- `YieldingScheduler` was written against vLLM 0.17.0 and did not run on
  0.24.0: the engine calls `schedule(throttle_prefills)` with an argument the
  override did not take. It is ported, and 0.24.x is the only supported line.
  It refuses to start on a vLLM that lacks an internal it uses and logs a
  warning on another release line.
- The flag still names `YieldingScheduler`, which on an engine that schedules
  asynchronously (vLLM's default) now builds on vLLM's `AsyncScheduler`, the
  class vLLM would have used, instead of the synchronous `Scheduler`.
- Research is also withheld in vLLM's second waiting queue
  (`skipped_waiting`), and an interactive request waiting there (for a
  grammar, for example) holds research back.
- A frozen reply is let back in only after every step issued before its freeze
  has returned. The tokens of those steps are kept, as after a preemption by
  vLLM itself. Without the wait, an interactive request aborted at once
  brought the reply back while tokens were still on their way, and vLLM
  rebuilt it from a token list that lacked them. `research_frozen` can
  therefore stay above zero for a few steps after `interactive_active` has
  gone back to `false`; more than 30 seconds of that is logged as
  `scheduler.return_late`.
- The `token_index` of a freeze record counts the tokens of steps in flight.
- New test file `tests/test_engines/test_vllm_scheduler_real.py` steps vLLM's
  real scheduler (no model, no GPU). It and the contract tests skip where vLLM
  is not installed: run both in the engine's environment before turning the
  flag on.
- With pipeline parallelism every worker's logits processor writes the freeze
  row to the reply's token log, and those that do not sample write it over the
  first token's row. This change does not fix that: leave the flag off for
  runs whose token logs are analysed (deployments/qr-server/README.md).

### Fixed — the test suite no longer writes the engine's status files

#### 2026-12-12

- Every test now gets `QR_ENTROPY_STATUS_FILE`, `QR_SAMPLER_PERF_FILE`,
  `QR_SAMPLER_FREEZE_FILE` and `QR_FREEZE_DIR` inside its own temp folder.
  Unset, they are fixed paths under the system's temp folder, the ones a live
  engine on the same machine uses: a test run on the qr-server box replaced
  the engine's status file with a fake source's.

### Added — effective choice entropy per token

#### 2026-12-11

- Every token record and every token log row carries `choice_entropy`: the
  entropy in nats, `-sum q ln q`, of the distribution the draw selected from
  (after temperature, min-p, top-k, top-p and renormalisation).
  `exp(choice_entropy)` is the effective number of choices; a token with one
  candidate, and the greedy path, give 0.0. A fallback token carries it too.
  `shannon_entropy` (the model's distribution before the sampler acts) is
  unchanged. The selector computes it from the candidate probabilities it
  already holds; which token is selected does not change.
- The qthought voice preset's comment no longer presents the chat's creative
  top-p guard as current: the chat has dropped it. qr-sampler sends no guard
  of its own; the preset's own `top_p` is unchanged.

### Added — interactive first: research replies frozen between tokens

#### 2026-12-11

- New per-request key `qr_request_class`: `interactive` (the default, also for
  a request that sends none) or `research`. A log argument like
  `qr_request_id`: it changes no configuration, no config hash and nothing
  that is sampled, and reaches the entropy server as the draw's
  `request_class`. Any other value is refused.
- New engine scheduler `qr_sampler.engines.vllm.scheduler.YieldingScheduler`,
  loaded with `--scheduler-cls` (in the qr-server unit through
  `QR_SCHEDULER_ARGS`, empty by default). While an interactive request is
  running or waiting it preempts every running research request and admits no
  new one; they continue when it has finished. Without the flag nothing
  changes. Written against vLLM 0.17.0 and since ported: see the entry of
  2026-12-12 for the supported version.
- A frozen reply keeps its sampler state (HVH-Drift averages, token log, reply
  id, card): the scheduler records each freeze in `QR_FREEZE_DIR` and the
  logits processor parks the state until the request is added again. Its token
  log gets a row `{"event": "freeze", "token_index": k, "frozen_ms": n}`.
- `GET /health/entropy` reports `interactive_active` and `research_frozen`.

### Changed — AES-128 conditioning replaces `hash_truncate`; 4,800-byte draw

#### 2026-12-11

- `qr_conditioning_mode` accepts `raw` (the process default, unchanged) and
  `aes128`, the conditioning the ANU QRNG service publishes: the entropy
  server encrypts each 16-byte raw block on its own with AES-128 under one
  public key and serves only the first `(128 - discard_bits) / 8` bytes of
  each output block. No chaining, no mixing with earlier reads.
- New per-request keys `qr_conditioning_key` (32 hexadecimal characters,
  default all zeros) and `qr_conditioning_discard_bits` (64 to 120 in steps
  of 8, default 80: 6 bytes per block). The key is public: echoed, recorded,
  never redacted. A discard outside the set is refused with "Bits discarded
  must be a whole number of bytes between 64 and 120. Serving more than half
  of each block may compromise the integrity of the signal."
- Retired: `hash_truncate` and its keys `qr_conditioning_hash`,
  `qr_conditioning_in_bytes`, `qr_conditioning_keep_bytes`. A request that
  names any of them is refused at validation (a 400 from the API process)
  with a message that names `aes128`; it is never served raw or AES bytes in
  its place.
- The gRPC metadata is `qr-conditioning: aes128`, `qr-conditioning-key`,
  `qr-conditioning-discard-bits`; the server's echo
  `qr-conditioning-applied` must equal `aes128;<key>;<discard_bits>`, or the
  bytes are refused and the token is a labelled fallback. The token record
  and token-log row carry that string; a fallback token carries none.
- `sample_count` defaults to 4,800 (was 10,000): 800 AES blocks per token,
  12,800 raw bytes at the default discard. Every client still sends it.
- `deployments/qr-server`: the env example, the README and the conditioning
  section of `qbert0g.config.yaml.example` describe AES-128.

### Changed — the shared-engine profile carries no process preset

#### 2026-11-24

- `deployments/qr-server/qr-server.env.example` no longer sets
  `QR_PRESET=qthought_think`. The preset was expanded into the process
  defaults, so every caller inherited the fields it did not set itself: the
  `server` amplifier, a 6,000-byte draw and 200 calibration draws. The engine
  defaults are the library's own again; callers send their full envelope.
- The vLLM adapter logs a warning at startup when `QR_PRESET` is set, naming
  what requests inherit from it.
- The `hash_truncate` keep-bytes error says why the limit exists: serving more
  than half of a digest may compromise the integrity of the signal.
- README: new section "Raw or hashed entropy" documents both modes, including
  the `prng_resample` matched control for raw bytes.

### Added — entropy conditioning, per request

#### 2026-11-24

- `qr_conditioning_mode` (`raw`, the default, or `hash_truncate`) with
  `qr_conditioning_hash`, `qr_conditioning_in_bytes` and
  `qr_conditioning_keep_bytes`, all per-request. With `hash_truncate` the
  gRPC source asks the entropy server (Qbert0G) in call metadata to hash its
  raw read block by block and serve only the head of each digest, so the
  bytes the amplifier sees are uniform whatever the device's own byte
  distribution is. `keep_bytes` is at most half the digest and `in_bytes` at
  least twice `keep_bytes`; both are refused otherwise.
- The server echoes the conditioning it applied; bytes without a matching
  echo are refused (`EntropyUnavailableError`), so a server that predates
  conditioning yields a labelled fallback token and never raw bytes used as
  hashed ones. Works in unary, server-streaming and bidi modes (a non-raw
  selection rides its own bidi stream) and on the pipelined prefetch path.
- Rejected at request validation: `hash_truncate` with a non-gRPC builtin
  source, with `signal_amplifier_type: server`, or with
  `zscore_calibration_samples > 0`.
- `TokenSamplingRecord.conditioning` and the token-log rows carry the applied
  conditioning; both are absent for raw requests, whose rows are unchanged.
- qr-server profile: `qbert_prng_resample` named instance (Qbert0G's
  `prng_resample` control), the matched control for raw quantum bytes.
- No proto change. A raw request is byte-identical on the wire to before.

### Added — per-request token log

#### 2026-11-21

- A request that sends `qr_token_log: true` and `qr_request_id` gets one
  JSON-lines file under `QR_TOKEN_LOG_DIR`, one small row per generated
  token: the draw `u`, the selected token's cumulative bracket (`cdf_lo`,
  `cdf_hi`), its id, rank and probability, and the temperature and min-p in
  force. The first row also lists the candidates. The two keys are log
  controls, not configuration: the config hash and the sampled tokens are
  the same with and without them (`tests/test_logging/test_token_log.py`).
- `TokenSamplingRecord` gains `cdf_lo`, `cdf_hi` and `top_entries`;
  `TokenSelector.select` gains `want_candidates`. Selection is unchanged.
- `qr-sampler-vllm.service` declares `StateDirectory=qr-sampler` for the
  log directory.

### Changed — Qwen3.8 retune of the lane presets (cooler base, half the gate range)

#### 2026-11-02

- **`creative_sampling`**: `hvh_t_base` 1.53 → 1.3; the other eight HVD
  champion knobs unchanged. The champion was tuned on the previous
  checkpoint and never re-measured on Qwen3.8; qr-llm-research's r07
  cross-model replication (`results/dtsv7_r07/cross_model_report.md`) put
  the new model one static-ladder step hotter (coherence ~4–5 points lower
  at every T, the coherence cliff at T≈1.6 instead of T≈1.8) and the HVD
  r06 champions lost their significant margin there.
- **`qthought_think` / `qthought_voice`**: `edt_base_temp` 0.8 → 0.7 and
  `coherence_t_boost_max` 0.5 → 0.25 (the fully-open gate now tops out at
  an EDT base of 0.95, not 1.3). `coherence_threshold` / `coherence_ema_alpha`
  unchanged — the gate opens as often, it lifts less.
- **`qthought_voice`**: `top_p` 1.0 → 0.95 — the far-tail guard
  qr-llm-owui's creative lane has carried since 2026-07-10 (imperfect
  quantum uniforms under an untruncated distribution landed in the garbage
  tail). `top_k` stays 0; structural truncation remains REFLECT-only.
- **`qthought_purity`**: `coherence_t_boost_max` 0.5 → 0.25 (gate
  consistency across the three gated lanes); `fixed_temperature` 1.0 kept
  as the neutral reference.
- `QRSamplerConfig` field defaults are untouched; only the presets move.
  Contract-level pins (`tests/test_contract.py`) updated in step; the
  qthought consumer derives its console defaults from these presets.

### Added — `edt_paper` temperature strategy

#### 2026-08-06

- **New builtin strategy `edt_paper`**: faithful port of the published EDT
  form (arXiv:2403.14541, Zhang et al.), `T = edtp_t0 * edtp_n^(edtp_theta / H)`
  on raw Shannon entropy — a different function family from the existing
  `edt` (power law of *normalized* entropy), hence a separate strategy id.
  Emits no per-token min_p (paper-faithful; `min_p_base` applies). New
  per-request knobs `qr_edtp_t0` / `qr_edtp_theta` / `qr_edtp_n` with the
  paper-recommended defaults (T0=0.6, theta=0.1, N=0.8); `edtp_theta = 0`
  is the exact static clone (FR-8.5). Sampler profile
  `profiles/samplers/edt_paper.yaml`.

### Added — v7 strategy contract (gdt, dynatemp, belltemp, mix_temperatures, ring_buffer_ar)

#### 2026-07-11

- **Five new builtin strategies** (createmp-evalsuite V5/V6 lineage), each
  with a sampler profile and an exact static-clone parameterisation
  (FR-8.5): `gdt` (Gaussian bell on normalized entropy + entropy-tapered
  varentropy boost, coupled min-p), `dynatemp` (entropy-linear llama.cpp-
  lineage ramp, standard direction only, family-owned constant min-p),
  `belltemp` (non-monotonic bell + additive varentropy weight,
  temperature-coupled min-p), `mix_temperatures` (convex cool/hot softmax
  mixture routed by an (H, VH) sigmoid gate — genuinely leaves the
  single-temperature family), and `ring_buffer_ar` (anti-repetition
  penalty over the last N emitted token ids; embedding-cosine similarity
  or exact-id fallback).
- **New per-request `qr_*` knobs**, additive only, no `CONTRACT_VERSION`
  bump: 8 `qr_gdt_*`, 4 `qr_dynatemp_*`, 8 `qr_belltemp_*`, 7 `qr_mix_*`,
  5 `qr_rba_*` (`gdt_t_peak` / `belltemp_t_peak` hard-capped at 1.5 — the
  ablation-located family coherence cliff).
- **Two duck-typed pipeline seams** (no-ops when unused, test-pinned):
  `diagnostics["transformed_logits"]` (distribution transforms) and
  `observe_selected_token(token_id)` (post-selection history feed).
- **`hvh_drift` EMA-drift realignment**: drift is now measured against the
  *previous* EMA, with the update applied afterwards — decoupling
  `qr_hvh_lambda_ema` from the drift gains (`gamma_dh` / `nu_dh`).
  V6-lineage (lambda, gamma) pairs are not value-compatible with v7 runs
  (see LEARNINGS.md).

### Added — per-request sampling bypass ("qr_bypass")

- **New per-request config field `bypass`** (extra-args key `qr_bypass`, env
  `QR_BYPASS`; default `false` — bare requests never bypass): the request's
  logits rows pass through the vLLM adapter untouched, so the engine's
  native sampler applies the standard `temperature`/`top_p`/`top_k`/`seed`
  params. Zero entropy is drawn (no prefetch, no records, no perf
  telemetry); mixed batches gather and one-hot only the sampled rows
  (subset-sized D2H copy). Enables batch-eval workloads on a shared QR
  serving engine — bypass rows never interleave entropy draws with a
  concurrent QR lane. `QR_BYPASS=true` makes the whole server a vanilla
  vLLM passthrough with `qr_bypass: false` as the per-request opt-back-in.

### Changed — qthought presets draw 100 KiB per token (BREAKING: CONTRACT_VERSION 3)

- **`draw_block_bytes` in all four qthought presets dropped 1 MiB →
  100 KiB (102400)** — 10× less raw data integrated per server draw, cutting
  the QRNG lane's per-token server-side integration cost to match the
  sampler-side throughput tranche below. The z statistic stays
  baseline-referenced; only the per-draw sample size changes.
- **`CONTRACT_VERSION` 2 → 3**: the preset dicts are contract-pinned
  scientific lineage, so consumers asserting them (qr-llm-qthought) must
  update in lockstep. Deployment examples note that draw keys' byte quotas
  (sized for 2 MiB deferred draws) already cover the smaller blocks.

### Changed — sampling hot-path performance tranche (2026-07)

Standard optimizations only; the sampled distribution, selector order
(AGENTS.md invariant 15), just-in-time entropy contract, and all
diagnostics are unchanged (equivalence is test-pinned in
`tests/test_selection/test_compact_topk.py` and
`tests/test_temperature/test_entropy_fastpath.py`). Measured at a 152k
vocabulary against the PRNG/system entropy lane, the sampler-side ceiling
on concurrent throughput rose from ~39–127 tok/s to ~400–530 tok/s:

- **Shannon entropy via one BLAS dot** (`temperature/base.py`):
  `H = ln Z - dot(exp(s), s) / Z` replaces the full-vocab `log` pass plus
  two boolean fancy-index copies (~42% of the per-token budget). New shared
  `compute_entropy_varentropy` gives the drift strategies (`hvh_drift`,
  `evdt_tt`) the same treatment via a centered second moment;
  `tt_exchange`'s kept-support measurement now works on the exp values
  directly. Degenerate (-inf/NaN) inputs keep their historical outputs.
- **Compacted top-k selection** (`selection/selector.py`): a truncating
  `top_k` now gathers the k surviving logits once (O(vocab) argpartition)
  and runs softmax/min-p/top-p/CDF on the k-element support — the
  historical flow ran every stage (including a full-vocab argsort in
  top-p) over the whole vocabulary. 13x on the `top_k=50, top_p=0.9`
  shape the qthought presets use. The full-vocab path skips the
  temperature divide when `T == 1.0`, counts `probs > 0` once when min-p
  and top-p are disabled, and softmax runs in place on its own scratch
  array.
- **Batched engine-tensor edges** (`engines/vllm/adapter.py`): apply()
  now converts the whole logits batch GPU→CPU with ONE device sync
  (staged through a lazily-grown pinned buffer when vLLM enables
  `is_pin_memory`), and forces all one-hot rows with one `fill_` + one
  `scatter_` instead of a template copy + scalar host→device write per
  row.
- **Parallel per-row sampling** (`engines/vllm/adapter.py` + new
  infrastructure config `apply_parallel_rows` / `QR_APPLY_PARALLEL_ROWS`):
  concurrent requests in a batch no longer serialize behind one another —
  rows are sampled on a worker pool (default cap: CPU count; `1` restores
  the historical serial loop). Thread-safety hardening for the shared hot
  path: per-thread `last_source_used` on `FallbackEntropySource`, a lock
  inside `AdaptiveCircuitBreaker`, locked prefetch counters on
  `QuantumGrpcSource`, a locked RNG in `MockUniformSource`, and a lock on
  the pipeline's gate-status publisher. The `EntropySource` ABC documents
  the concurrency expectations for third-party sources.

### Added — V6 strategy tranche (tt_exchange, evdt_tt, qr_truncate_first)

#### 2026-07-10

- **`tt_exchange` builtin strategy** (V6 research spec §7.3): min-p on the
  raw distribution; temperature scaled by the entropy removed by that
  truncation (`T = tt_t_base + tt_gamma * max(0, H - H_kept)`). The
  internal truncation is a measurement only — the strategy never modifies
  logits. Knobs `qr_tt_t_base` / `qr_tt_gamma` / `qr_tt_min_p_base` /
  `qr_tt_min_p_scale`, V6 predicted defaults.
- **`evdt_tt` builtin strategy** (V6 research spec §7.1): (T, min_p) both
  linear in raw entropy/varentropy. Knobs `qr_evdt_t_base` /
  `qr_evdt_alpha` / `qr_evdt_beta` / `qr_evdt_min_p_base` /
  `qr_evdt_min_p_scale` / `qr_evdt_min_p_vh`, V6 predicted defaults.
- **`qr_truncate_first` per-request selector flag** (`truncate_first`
  config field, default `false` = strict no-op): apply the min-p mask on
  the RAW (temperature-free) distribution, then temperature on the kept
  support — the families' exact V6 order, and the one pinned exception to
  selector invariant 15 (AGENTS.md updated in the same change). 10 new
  per-request strategy fields + `truncate_first`, additive only; sampler
  profiles for both families.

### Added — named entropy-source instances (qr-llm-research enabler)

- **`entropy_source_instances` infrastructure config field**
  (`QR_ENTROPY_SOURCE_INSTANCES`, JSON): declare named instances of a
  registered source type with per-instance transport overrides
  (allowlist: `grpc_server_address`, `grpc_api_key`, `grpc_mode`,
  `grpc_timeout_ms`, `grpc_retry_count`). Validated loudly at
  config-construction time (`ConfigValidationError` on unknown override
  keys, names shadowing source types, or unknown/missing `type`). NOT
  per-request overridable.
- **Adapter preinit union**: the vLLM adapter pre-initialises one pipeline
  per declared instance (union with `QR_PREINIT_ENTROPY_SOURCES`); a
  per-request `qr_entropy_source_type` may name an instance, and
  un-preinitialised names keep the existing clean rejection. With no
  declared instances behavior is byte-identical to before (test-pinned).
- **`InstanceNamedSource`** (`entropy/named.py`): rename wrapper applied to
  the primary source, so `TokenSamplingRecord.entropy_source_used`, the
  degraded/recovered log legs, and the status file's `primary_name` all
  carry the instance name end-to-end — PRNG comparison lanes served through
  a `quantum_grpc`-shaped transport are loudly labelled as PRNG.
- No `contract.py` change; `CONTRACT_VERSION` unchanged.

### Removed (2026-07 refactor) — BREAKING, no compatibility kept

- **The entire Modal deployment surface**: `src/qr_sampler/connectors/`
  (Modal app, cloudflared sidecar, vllm_serve patches, health-entropy
  middleware), `deployments/modal/`, and the Modal extra / pytest marker /
  mypy overrides. The status-file *write* side survives in
  `telemetry/status_file.py` + `entropy/fallback.py` so a future reader can
  be reintroduced deliberately.
- **The Open WebUI integration**: `examples/open-webui/` and its tests.
- **`processor.py` and the `QRSamplerLogitsProcessor` alias.** The
  `vllm.logits_processors` and `qr_sampler.engine_adapters` entry points now
  target `qr_sampler.engines.vllm:VLLMAdapter` directly. `import qr_sampler`
  and `import qr_sampler.engines.vllm` are 100% side-effect-free — no
  monkey-patches (the mm-probe patch chain was already a silent no-op), no
  sockets, no file writes (test-pinned).
- **The `contseq` roller and preset** (`contseq.py`, `BUILTIN_PRESETS["contseq"]`,
  its YAML profile and tests). `qthought.py` is the only roller.
- **`deployments/entropic-science/`** — the compose profile existed to
  smoke-test the removed Open WebUI filter/Pipe path against a local vLLM; with
  `examples/open-webui/` gone it was dead. (Recorded divergence: the refactor
  spec said non-Modal `deployments/*` profiles are kept; delete-over-deprecate
  won once its only consumer was removed.)
- **The hand-rolled protobuf codec** in the quantum source. One wire format
  remains: `proto/wire.py` primitives + the pb2 stubs.
- **Root import paths**: `qr_sampler.processor`, `qr_sampler.presets`,
  `qr_sampler.contseq`, `qr_sampler.entropy.quantum`,
  `qr_sampler.entropy.status_file` are gone (see Changed below for the new
  homes). Downstream consumers import through `qr_sampler.contract` only.

### Changed (2026-07 refactor) — BREAKING

- `config.py` + `presets.py` -> `config/` package (`model.py`, `presets.py`,
  `resolve.py`); the config<->presets import cycle is dead. The per-request
  field set is derived from `Field(json_schema_extra={"per_request": True})`
  metadata instead of a hand-maintained frozenset.
- `entropy/quantum.py` (1257 LOC) -> `entropy/qgrpc/` package (`source.py`,
  `transport.py`, `channel.py`, `breaker.py`, `preprobe.py`); prefetch
  ordering, echo verification, and API-key redaction preserved bit-for-bit.
  Cipherstone quota constants became config fields
  (`qrng_max_bytes_per_request`, `qrng_max_requests_per_minute`,
  `qrng_max_bytes_per_day`).
- `engines/vllm.py` -> `engines/vllm/` package (`adapter.py`,
  `telemetry.py`); entry-point strings unchanged.
- `entropy/status_file.py` -> `telemetry/status_file.py` (it is cross-process
  IPC, not an entropy source).
- All four registries (entropy, amplification, temperature, engines) use
  explicit lazy `_BUILTINS` tables resolved on first `get()` instead of
  package-`__init__` import side effects; the builtin table takes precedence
  over entry points.

### Added (2026-07 refactor)

- `qr_sampler.contract` — the cross-repo seam (`CONTRACT_VERSION`, roller +
  provenance types, config + preset names, entropy primitives, exceptions),
  drift-guarded by `tests/test_contract.py` and the consumer-side
  `test_sampler_contract.py` in qr-llm-qthought.
- `QthoughtRoller.draw_u()` / `draw_index(k)` — buffer-free single draws with
  provenance returned directly (replaces the downstream `coin(0.0)` probe
  hack), and the `QthoughtRoller(config, *, entropy_source=...)` injection
  seam.
- `scripts/check.py` — the one-command verification runner (CI and
  pre-commit invoke it too).

### Behavior-change ledger (2026-07 refactor, final state)

Every intended behavior change of the refactor; anything not listed here is
preserved behavior. Items 2 and 3 land in the qr-llm-qthought repo and are
mirrored in its `PRD.md` divergence addendum.

| # | Change | Justification |
|---|---|---|
| 1 | `qr_oe_conditioning` rejected as a per-request override (`ConfigValidationError`) | was a silent no-op (read only at source construction) that falsified `config_hash` provenance |
| 2 | `QTHOUGHT_ENTROPY_DEGRADED/RECOVERED` fire exactly once per transition, from the broker (qthought) | duplicate per-engine state machine deleted |
| 3 | no warmth GET before each completion; `probe_warmth` = `GET /health`, 200 = warm (qthought) | Modal-era wake logic deleted |
| 4 | `import qr_sampler` no longer monkey-patches vLLM | shim + Modal surface removed (mm-probe patch was already a no-op) |
| 5 | `contseq` preset/roller gone | no consumer |
| 6 | proto decode: LAST field-1 occurrence wins; explicitly empty payload raises `EntropyUnavailableError` | pb2/proto3 semantics; byte-identical for every real server (test-asserted) |

### Fixed

- QRNG quota-log throttle silently swallowed the first event on young hosts.
- Duplicate `OPENAI_API_BASE_URL` key in the entropic-science compose profile
  (the whole profile was subsequently removed — see Removed above).

### Changed (iter-57) — stop hammering the QRNG gRPC

- **`/health/entropy` is now PASSIVE**: the middleware reports last-known
  entropy health from the cross-process status file (written by EngineCore
  during real token-sampling) and never opens a gRPC channel on poll. The
  per-poll live 8-byte probe, the lazily-built APIServer `QuantumGrpcSource`,
  the TCP pre-probe, and the `_combine_rpc_ok`/`_live_probe_sync` machinery
  are removed. `rpc_ok = not currently_degraded` when state is known,
  `null`+503 otherwise. `tcp_ok` is always `null`; the `probe` block is gone.
  Rationale: every external `GET` resets Modal's idle-scaledown timer (an
  always-on OWUI chip polling it kept an idle H100 warm), and the live probe
  poked the QRNG just to tint a status chip. The one-time gRPC verification
  stays in `QuantumGrpcSource.warmup()` at container start.
- **Circuit-breaker recovery window backs off exponentially**: new
  `cb_recovery_window_max_s` (default 60 s, env `QR_CB_RECOVERY_WINDOW_MAX_S`).
  `QR_CB_RECOVERY_WINDOW_S=3` is now the BASE; consecutive opens without an
  intervening success double the wait (`base × 2^opens`, capped at the max),
  reset on first success. A sustained QRNG outage settles at ~1 half-open
  reconnect/min instead of a channel-reset storm every 3 s.
- **No per-token gRPC retries**: `QR_GRPC_RETRY_COUNT` default set to `0` for
  both vLLM classes. When the QRNG is down each retry is another connect
  against a dead server; the circuit breaker + system-PRNG fallback are the
  correct resilience layer.
- **Throttled degraded logging**: the structured `entropy.degraded` WARNING is
  now rate-limited together with the `entropy.degraded.alert` ERROR (first
  fallback of a window + at most once/min), instead of one WARNING per
  generated token. The running `fallback_count` rides every record and the
  status file carries the exact live count, so nothing is lost.

### Fixed (iter-55)

- **Post-wake CUDA-graph recapture**: the Modal sleep → CRIU snapshot → restore →
  wake cycle silently dropped the engine's captured CUDA graphs, leaving every
  serving container ~14x slower than its pre-sleep self (~30 ms/token warmup vs
  ~360-430 ms/token post-wake, iter-54 boot-log evidence). `_wake` now measures
  decode speed, re-runs the worker's `compile_or_warm_up_model` via the dev
  `/collective_rpc` endpoint, and measures again — events `vllm.wake.perf` /
  `vllm.wake.recapture_ok` carry the per-boot A/B. Soft-fail; kill switch
  `QR_WAKE_RECAPTURE=0`

### Changed (iter-55)

- `TokenSelector._cdf_select` fast path: O(n) `argpartition` of the top-512
  head + O(K log K) head sort replaces the unconditional full `argsort` over
  the entire vocabulary (~152k) per token; escalates to the exact full-sort
  path whenever `u` is not strictly covered by the head's nonzero cumulative
  mass, so selections are identical (equivalence-tested across distribution
  shapes and u-draws)
- `_stable_softmax` avoids the full-vocab boolean-mask copy on the hot path
  (max over all logits equals max over finite logits whenever any finite
  value exists)

### Added (iter-55)

- Per-stage sampling telemetry: `temperature_ms` / `amplify_ms` / `select_ms`
  on `TokenSamplingRecord`; rolling-window aggregator in the vLLM adapter
  publishing stage means/p95 + prefetch hit / echo-verified ratios through a
  perf status file (surfaced as `/health/entropy`'s `"perf"` block) and a
  rate-limited `qr.sampling.stats` WARNING log line (INFO from the qr_sampler
  logger is invisible in the production EngineCore log stream)

### Added

- **Pipelined commit-then-fetch entropy** (iter-54): the gRPC request for token *N+1*
  is fired the instant token *N* is selected, so the network round trip overlaps the
  engine's next forward pass instead of serializing behind it (the first token's fetch
  fires at request-add time and overlaps the entire prefill). Enabled by default;
  `QR_ENTROPY_PREFETCH=0` (or per-request `qr_entropy_prefetch: false`) restores the
  strictly-serial fetch-after-logits timing. Affects timing only — the sampled
  distribution and the post-selection causal contract are unchanged
  - `EntropySource.prefetch(n, nonce)` / `get_random_bytes_with_ticket(n, ticket)`
    optional hooks (safe no-op defaults; `SystemEntropySource` and the PRNG comparison
    lane are untouched)
  - Verifiable post-selection ordering with **zero server changes**: each pipelined
    request carries a 63-bit commitment nonce — `SHA-256(salt ‖ step ‖ prev_token_id)`
    truncated — in the proto's existing `sequence_id` field; a server that echoes
    `sequence_id` binds its entropy response to a request that could only exist after
    the previous token's selection (`derive_commit_nonce` in `core/pipeline.py`)
  - Per-token verification diagnostics on `TokenSamplingRecord`:
    `entropy_prefetch_hit`, `entropy_nonce`, `entropy_echo_verified`,
    `entropy_server_timestamp_ns`; prefetch hit/miss counters in
    `QuantumGrpcSource.health_check()`
- `_BidiSession`: the bidi-streaming transport now uses a dedicated reader task with
  `sequence_id`-echo correlation (FIFO fallback for non-echoing servers), making
  concurrent in-flight fetches safe — the previous write-then-read pattern interleaved
  incorrectly with more than one fetch outstanding

### Changed

- TCP pre-probe is suppressed while fetches are succeeding (a successful fetch within
  the last 30 s is strictly stronger reachability evidence than a fresh `connect()`),
  removing one connect/close syscall pair from every steady-state token; the probe
  re-engages automatically when no fetch has succeeded recently
- `SamplingPipeline.sample_token()` accepts `build_onehot=False`; the vLLM adapter
  passes it, eliminating a dead vocab-size numpy allocation + fill (~600 KB at 150k
  vocab) per token (the adapter always forced the one-hot directly on the engine tensor)
- gRPC fetch latency samples are now measured inside the transport coroutine (true
  network + server time) rather than around the blocking wait

### Fixed

- `EDTTemperatureStrategy`: `diagnostics["pre_clamp_temp"]` now correctly reports the
  power-law result *before* clamping rather than re-computing the same expression after
  the clamp was already applied (was a silent diagnostic bug when `edt_min_temp` or
  `edt_max_temp` was active)

### Removed

- Dead function `_encode_svarint()` from `entropy_service_pb2.py` — ZigZag encoding is
  only needed for `sint32`/`sint64` proto field types, none of which appear in the
  entropy service proto

### Changed

- `import inspect` in `processor.py` promoted from inside `_accepts_config()` to the
  module-level imports block

### Added

- vLLM V1 LogitsProcessor plugin (`QRSamplerLogitsProcessor`) with batch-level processing
- Pydantic-settings configuration system with `QR_` env prefix and per-request overrides
- Entropy source subsystem with ABC, auto-discovery registry, and entry-point support
  - `QuantumGrpcSource`: gRPC client with unary, server-streaming, and bidirectional transport modes
  - `SystemEntropySource`: `os.urandom()` wrapper
  - `TimingNoiseSource`: CPU timing jitter entropy (experimental)
  - `MockUniformSource`: configurable test source with seed and bias control
  - `FallbackEntropySource`: automatic failover wrapper
- Adaptive circuit breaker for gRPC source (rolling P99, half-open recovery)
- Z-score mean signal amplifier (`zscore_mean`) for bias-preserving entropy-to-uniform mapping
- Temperature strategies: fixed and entropy-dependent (EDT) with Shannon entropy computation
- CDF-based token selector with top-k, top-p (nucleus) filtering
- Diagnostic logging subsystem with three verbosity levels and in-memory record storage
- gRPC proto definition and hand-written stubs for `EntropyService`
- Reference entropy servers: `simple_urandom_server.py`, `timing_noise_server.py`, `qrng_template_server.py`
- Docker and docker-compose deployment templates
- systemd service unit and environment file
- Apache 2.0 license
- Pre-commit configuration with ruff, mypy, bandit, and standard hooks
- Comprehensive test suite with statistical validation tests
