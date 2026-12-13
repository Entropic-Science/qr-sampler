# qr-server Profile — the shared, self-contained box

This is the **box-level "self-containment" deployment**: the one profile that
turns the qr-server machine into **two shared servers** that every application
calls as a thin client. It replaces the old per-app layout (each app shipped its
*own* vLLM unit and its *own* Qbert0G unit) with:

- **`qbert0g.service`** — ONE entropy daemon, sole owner of both Dragonfly cards.
- **`qr-sampler-vllm.service`** — ONE vLLM + qr-sampler engine, the OpenAI API.

`qthought`, `qr-llm-owui`, and any future external caller keep only their own app
unit (+ their own cloudflared frontend) and address these two shared endpoints on
loopback / UDS. Nothing here is exposed off-box; the only public hops are each
app's own frontend edge.

## Topology

```mermaid
flowchart TD
    subgraph box["qr-server box (all loopback / UDS — nothing off-box except each app's frontend edge)"]
        subgraph shared["SHARED SERVERS (own the hardware)"]
            QB["qbert0g.service<br/>ONE entropy daemon<br/>EntropyService + PurityService + QuantumRNG<br/>/run/qbert0g/qbert0g.sock"]
            VLLM["qr-sampler-vllm.service<br/>ONE vLLM + qr-sampler plugin<br/>OpenAI API @ 127.0.0.1:8000<br/>--max-num-seqs 1 (serialized generation)"]
            D0["dragonfly-0<br/>(DRAW card)"]
            D1["dragonfly-1<br/>(COHERENCE reference only)"]
            QB --- D0
            QB -. "coherence pair read only" .- D1
            VLLM -- "quantum_grpc / PurityService (key: qr-sampler)" --> QB
        end
        subgraph apps["APPLICATIONS (thin clients)"]
            QT["qthought.service<br/>engine + operator"]
            OW["qr-llm-owui.service<br/>OWUI app"]
            EXT["future external OpenAI edge<br/>(NOT built — unblocked)"]
        end
        QT -- "OpenAI API: qthought_think / qthought_voice (coherence-gated)" --> VLLM
        QT -- "direct draws: grammar / dispose / persona (key: qthought)" --> QB
        OW -- "OpenAI API: chat_light lane (fresh entropy, NO coherence gate)" --> VLLM
        EXT -. "add auth edge in front of :8000" .-> VLLM
    end
```

**One-line summary:** the two `*-vllm` units collapse into one
`qr-sampler-vllm.service`; the two `*-qbert0g` units collapse into one
`qbert0g.service`; both apps become clients addressed at the shared loopback
endpoints.

## Files in this profile

| File | Role |
|---|---|
| `qbert0g.service` | The shared entropy daemon unit (both cards, one socket). |
| `install-dfqrng-dkms.sh` | DKMS-registers the out-of-tree `dfqrng` kernel driver + boot autoload + qbert0g device guard. Run once per box (and re-run after driver-source changes). |
| `qbert0g.config.yaml.example` | The shared daemon config. **Byte-identical** to `Qbert0G/deployments/qr-server/qbert0g.config.yaml.example` — edit both together. |
| `qr-sampler-vllm.service` | The shared vLLM + qr-sampler engine unit. |
| `qr-server.env.example` | Environment for the shared vLLM (model path + entropy transport + the `qr-sampler` key). |
| `tier2-replay.conf.example` | Temporary systemd drop-in for the Tier-2 bitwise-replay verification mode (see the deterministic-lane section). |
| `README.md` | This file. |

The two apps supply their own `*.service` + `.env` (with their own qbert0g key
and per-lane `qr_preset` default) from their own repos — they are not part of
this profile.

## The shared model — current checkpoint (2026-08)

The shared engine serves **one** checkpoint, injected via `SHARED_MODEL_PATH` /
`SHARED_MODEL_NAME` in `qr-server.env` — the profile itself is model-agnostic.
Current checkpoint:
[`rdtand/Qwen3.8-27B-PrismaAQUA-5.5bit-vllm`](https://huggingface.co/rdtand/Qwen3.8-27B-PrismaAQUA-5.5bit-vllm)
(replaces the previous `prismaquant-qwen` checkpoint).

| Property | Value | Deployment consequence |
|---|---|---|
| Quantization | PrismaQuant AURA+AQUA mixed NVFP4 (W4A4) + FP8 + BF16, `compressed-tensors` | vLLM ≥ 0.26 auto-detects it; **no** `--quantization` flag, **no** `--trust-remote-code` (drop it from any box drop-in) |
| Size on disk | ~22 GiB (5.5 bpp over 24.35 B body params; lm_head + embeddings BF16) | ≈ 5.5 GiB weights per card under PP=4, plus KV cache at 8192 ctx |
| Layers | 64 hidden layers | The previous `VLLM_PP_LAYER_PARTITION=17,17,17,13` drop-in carries over as a *starting point* — but this checkpoint has a 27-layer **vision tower that vLLM places on PP rank 0**, so if rank 0 OOMs at load, shift decoder layers off it (e.g. `14,17,17,16`) |
| Tool calls | Qwen3.8 XML tool-call format | `--tool-call-parser qwen3_xml` stays (qthought's `propose_speech` depends on it) |
| MTP head | Ships one for speculative decoding | **Never enable it** — spec decode breaks qr-sampler's one-quantum-draw-per-token contract (see the unit file) |
| Vision inputs | Image/video multimodal | Unused by every lane (all clients are text-only); if VRAM is tight the encoder budget can be reclaimed with `--limit-mm-per-prompt` in a box drop-in |
| Hardware | NVFP4 needs Blackwell | The box's RTX 5060s qualify |

### Upgrading the shared model (runbook)

```bash
# 1) Download next to the old checkpoint — do NOT delete the old one yet.
hf download rdtand/Qwen3.8-27B-PrismaAQUA-5.5bit-vllm \
    --local-dir /opt/qr-server/models/qwen3.8-27b-prismaaqua

# 2) Point the env at it. SHARED_MODEL_NAME stays `qr-llm` — every client
#    addresses that name; renaming is a coordinated app change, not a swap.
sudo nano /etc/qr-server/qr-server.env    # SHARED_MODEL_PATH=...

# 3) Review any ExecStart drop-in for stale per-model flags:
#    --trust-remote-code (no longer needed), VLLM_PP_LAYER_PARTITION (see
#    the vision-tower caveat above), any --speculative-* flag (forbidden).
systemctl cat qr-sampler-vllm

# 4) Restart and verify (expect the benign first-start spawn-race crash;
#    Restart=on-failure recovers it, NRestarts=1 is normal).
sudo systemctl restart qr-sampler-vllm
curl -s http://127.0.0.1:8000/v1/models          # 200 + qr-llm listed
curl -s http://127.0.0.1:8000/health/entropy     # quantum lane healthy
```

Then smoke-test the lanes before calling it done: one qthought REFLECT turn
(the `propose_speech` tool call must parse — this is the `qwen3_xml`
regression canary), one owui `chat_light` chat, and two identical
`deterministic_prng` requests (same `qr_seed`). For the deterministic pair,
compare the **per-token `u_value` records** from the sampling logger, not
the reply bytes: the u-sequence is what the lane guarantees under load, and
it must match exactly. Reply BYTES matching additionally requires identical
batch conditions, which a fresh post-restart box does not offer — the owui
boot-probe watchdog fires real completions for up to ~30 min after an owui
restart, and normal serving keeps prefix caching on, so the second request
is a maximal cache-hit whose logits can legitimately differ at the last ulp
on non-batch-invariant kernels. Byte-identical replies are the Tier-2
replay mode's claim (below), not this smoke test's. Rollback is step 2 in
reverse: point `SHARED_MODEL_PATH` back at the previous checkpoint dir and
restart.

## The `dfqrng` kernel driver — kernel upgrades WILL break it unless DKMS'd

Both Dragonfly cards are Xilinx FPGA PCIe endpoints driven by the out-of-tree
`dfqrng` module (source: `~/src/dragonfly/driver` on the box), which creates
`/dev/qrngDF0` / `/dev/qrngDF1`. An Ubuntu kernel upgrade boots a kernel the
module was never built for: the chardevs never appear, and (before the
2026-08 hardening) qbert0g started device-less and kept serving, so **every
quantum draw on the box silently fell back to system PRNG** — surfaced only
as gRPC timeouts in the vLLM journal and OWUI's regenerate banner
(incident 2026-07-29 → 2026-08-06, kernel 7.0.0-27 → 7.0.0-28).

Defense in depth, all installed by `sudo bash install-dfqrng-dkms.sh`:

1. **DKMS registration** — future kernel upgrades rebuild the module
   automatically (`dkms status dfqrng` to check).
2. **`/etc/modules-load.d/dfqrng.conf`** — the module loads at every boot.
3. **qbert0g device guard** (also in this profile's `qbert0g.service`, and as
   a drop-in for already-installed units) — the daemon refuses to start until
   both `/dev/qrngDF*` exist and retries forever, so a missing driver is a
   loudly cycling unit, not a silent PRNG week.
4. **Qbert0G fail-fast** (daemon-side, ≥ the 2026-08 build) — zero working
   devices at startup exits nonzero instead of serving nothing.

## Install

```bash
# 1) Shared entropy daemon
sudo cp qbert0g.service /etc/systemd/system/
sudo install -D -m 600 qbert0g.config.yaml.example /etc/qbert0g/qbert0g.config.yaml
sudo nano /etc/qbert0g/qbert0g.config.yaml     # set auth.api_key + device paths/fingerprints
sudo systemctl daemon-reload && sudo systemctl enable --now qbert0g

# 2) Provision the three dragonfly-0 keys (see below), then paste each into the
#    consuming process's env/config.

# 3) Shared vLLM engine
sudo cp qr-sampler-vllm.service /etc/systemd/system/
sudo install -D -m 600 qr-server.env.example /etc/qr-server/qr-server.env
sudo nano /etc/qr-server/qr-server.env         # SHARED_MODEL_PATH + QR_GRPC_API_KEY (qr-sampler key)
sudo systemctl daemon-reload && sudo systemctl enable --now qr-sampler-vllm
```

## Freshness & never-reused — one draw card, one lock

Every draw on the box — the shared vLLM's per-token sampler, qthought's broker,
owui, any external client — funnels through **`dragonfly-0`** behind this one
daemon. Each read takes Qbert0G's per-device lock, flushes the serial RX buffer
(`freshness.flush_device_buffer: true`), measures fresh, stamps
`generation_timestamp_ns`, and serves exclusively (`allow_pooling: false`,
`allow_pregeneration: false` — the daemon refuses to boot otherwise). Because
there is a **single** draw card behind a **single** lock, no measured byte can be
served twice under any interleaving of clients. This is structural, not
disciplinary. (Exercised directly by Qbert0G's concurrency harness against a mock
device.)

`dragonfly-1` never serves a byte: it appears only in `coherence.pair` and is read
solely by the background coherence monitor.

## Running-batch size — `--max-num-seqs` (`$SHARED_MAX_NUM_SEQS`, default 4)

`qr-sampler-vllm.service` sizes vLLM's running batch from `$SHARED_MAX_NUM_SEQS`
(profile `.env`, **default 4** for quantum serving). Concurrency here is bounded
by the *entropy*, not the GPUs: every generated token draws once from a
quantum card of the `dragonfly` pool (`dragonfly-0`, `dragonfly-1`; one card per
reply), so a handful of concurrent sequences is the sweet spot — they overlap
prefill/compute while their per-token device reads serialize on their card's
lock.

- **Correctness at >1:** the per-draw freshness flush is preserved and
  independent draws never corrupt across sequences (on top of the device-level
  guarantee above). Daemon-side draw failover is **disabled**
  (`server.failover_enabled=false`), so a momentarily busy card makes a draw
  *wait* for it: a reply never moves to the other card, and a card that fails
  mid-reply makes the rest of that reply a labelled fallback. This is why >1 is
  safe — a hard-pinned `1` was previously used to sidestep mis-routing.
- **Fairness:** qthought's always-on loop awaits each of its own turns before
  issuing the next, so an owui or external request waits at most a few in-flight
  sequences before it runs. Neither side locks the other out.
- **PRNG "bypass" mode:** raise `SHARED_MAX_NUM_SEQS` to a large value (e.g. 16)
  **only** when running this engine on a system/PRNG entropy source (no quantum
  draws) — e.g. for PRNG LLM research alongside the quantum services. With no
  draw card to contend for, a big running batch is pure throughput. Do **not**
  run 16 against the quantum draw card: the extra sequences just queue on the
  card lock and add latency.
- **While a study runs** the value is the study's own: the number of replies
  the evals harness keeps in flight, plus four spare slots for people, at the
  draw size that was measured for that load. "Interactive first: spare slots,
  then the queue" below has the rule.

## `QR_PREINIT_ENTROPY_SOURCES`

The vLLM adapter pre-initialises one entropy pipeline per source named in
`QR_PREINIT_ENTROPY_SOURCES` (default `quantum_grpc,system`). This env var **must
list every source any lane can select** per-request via `qr_entropy_source_type` —
an un-preinitialised value is rejected cleanly. Keep `system` in the list: it is
the labelled `os.urandom` fallback leg and it enables a quantum-vs-PRNG comparison
request without a restart.

**Named instances:** `QR_ENTROPY_SOURCE_INSTANCES` (JSON) declares named
instances of a source type with per-instance infrastructure overrides — the
qr-server profile ships `qbert_prng_uniform`, `qbert_prng_markov` and
`qbert_prng_resample`, all `quantum_grpc` pipelines whose API keys are bound
to the daemon's seeded PRNG control sources (see key provisioning below). Declared instances are always
pre-initialised (union with the list above) and are selected per-request via
`qr_entropy_source_type: "<instance name>"`; the instance name is carried
end-to-end in diagnostics, so a PRNG lane is loudly labelled, never laundered.

## Raw or AES-conditioned entropy, per request

dragonfly-0's raw bytes are not uniform (byte mean near 125, block means
several times more spread than independent bytes allow), and a byte-mean
z-score against the ideal 127.5 turns that into a skewed draw `u`. There are
two supported ways to run a comparison that is fair anyway, both selected per
request:

| Mode | Request keys | What it does |
|---|---|---|
| AES-128 | `qr_conditioning_mode: aes128` (+ optional `qr_conditioning_key`, `qr_conditioning_discard_bits`) | Qbert0G encrypts its raw read with AES-128, one 16-byte block at a time under one public key, and serves only the first `(128 - discard_bits) / 8` bytes of each output block: the ANU QRNG service's conditioning. No chaining, no mixing with earlier reads. The served bytes are uniform; the defaults are the all-zero key and 80 bits discarded (6 bytes per block: 12,800 raw bytes per 4,800-byte token). |
| Raw with a matched control | `qr_conditioning_mode: raw` (default) on the quantum arm; `qr_entropy_source_type: qbert_prng_resample` on the control arm | Both arms see the same non-uniform byte statistics: the control replays seeded windows of a frozen recorded dragonfly-0 pool. |

AES-128 needs the byte-path amplifier (`qr_signal_amplifier_type: zscore_mean`
with `qr_zscore_calibration_samples: 0`): server-integrated draws are
referenced to the raw device fingerprint and are refused with conditioning.
The key is exactly 32 hexadecimal characters and is public: it is echoed and
recorded, never treated as a secret. Bits discarded are a whole number of
bytes between 64 and 120; a request that asks for fewer is refused, because
serving more than half of each block may compromise the integrity of the
signal. The entropy server echoes what it applied
(`qr-conditioning-applied: aes128;<key>;<bits>`) and qr-sampler refuses bytes
without a matching echo, so a daemon that predates AES conditioning produces
a labelled fallback token, never raw bytes passed off as conditioned. Each
token's record (and its token-log row) carries the applied conditioning.

`hash_truncate` (SHA-256, SHA-512, SHA3-256, BLAKE2b) was retired. A request
that names it, or one of `qr_conditioning_hash`, `qr_conditioning_in_bytes`,
`qr_conditioning_keep_bytes`, is refused with a message that names the
replacement.

## Process defaults: none of any application's

`qr-server.env` sets no `QR_PRESET`. A process-wide preset is expanded into
the defaults that every request merges over, so whatever a request leaves
unset is inherited from it. This profile used to carry
`QR_PRESET=qthought_think`, and the other callers silently inherited its
`server` amplifier, its 6,000-byte draw and its 200 calibration draws. The
engine's defaults are now the library's own (`zscore_mean`, 4,800 bytes per
token, no calibration, fixed T=1), and the rule for every caller is: send the
whole envelope. qr-llm-api, qr-llm-owui and qr-llm-evals each pin the
amplifier, the calibration count, `qr_sample_count` and the conditioning in
every request, so what they show in their settings is what the engine does.
qthought sends its own `qthought_think` / `qthought_voice` presets per request
and needs nothing from the process defaults either. The engine logs a warning
at startup if `QR_PRESET` is set.

## Per-request lanes (no new server, no contract bump)

Each caller fully determines its own quantum behaviour per-request through the
existing `vllm_xargs` (`qr_*`) → `SamplingParams.extra_args` → `resolve_config`
seam. The current lanes:

| Caller | `qr_preset` | Coherence gate | Notes |
|---|---|---|---|
| qthought THINK | `qthought_think` | yes | truncated (tool call must parse) |
| qthought SPEAK | `qthought_voice` | yes | free distribution |
| owui / external | `chat_light` | **no** | fresh quantum entropy, plain fixed T |
| owui / external | `deterministic_prng` | **no** | seeded control lane — requires `qr_seed`; see below |

`chat_light` is the lighter lane added for owui and any future external caller:
fresh quantum entropy into the sampler with **no** coherence gate. It is
referenced by the plain `qr_preset` string, so it does **not** cross `contract.py`
and needs no `CONTRACT_VERSION` bump. The same is true of `deterministic_prng`.

## Deterministic lane & bitwise replay (Tier 2)

The `deterministic_prng` preset + a per-request `qr_seed` give the sampling
layer full determinism: bytes are a pure function of `(seed, token index)`
via a counter-based per-request Philox source, so batching, row threads,
prefetch, and concurrent traffic cannot change which bytes a token receives,
and engine preemption re-adds resume the counter from the emitted-token
count. No preinit or env change is needed — `seeded_prng` is per-request
constructed by the adapter and always request-valid.

**Read this before claiming "deterministic":**

> **Limitations.** Same seed ⇒ the sampler's random stream, amplified
> u-values, and token choice *given the logits* are exactly reproducible,
> independent of server load. However, the current checkpoint
> (`qwen3.8-27b-prismaaqua`) is a Qwen3.5-architecture hybrid — 48 of its
> 64 layers are gated-delta-net `linear_attention` layers whose GPU kernels
> are **not batch-invariant**, and vLLM refuses to start it under
> `VLLM_BATCH_INVARIANT=1`. The logits for your tokens can therefore still
> vary with concurrent traffic, so replies at the same seed may differ
> between runs under load. For a **fully reproducible bitwise replay** you
> must either (a) run the engine in the Tier-2 replay mode below, or (b)
> serve a full-attention model with `VLLM_BATCH_INVARIANT=1` (Tier 1 —
> model-selection criteria in `docs/determinism.md` §5.2). Additional
> rules: no templated system prompt (`{{...}}` variables), and the software
> envelope (checkpoint, vLLM/torch/numpy versions, GPU layout) must be
> pinned across replays.

### Tier-2 replay mode (works with the current hybrid checkpoint)

GPU kernels are run-to-run deterministic *given the batch*; Tier 2 makes
the batch deterministic instead of making the kernels invariant to it.
This is a **verification/research mode, not a serving mode** — it fully
serializes the shared engine, so qthought and other users are paused.

**Before trusting any replay measurement**, check the engine journal for
`rejected_config` / `stateless_row` ERRORs: a request degraded to native
bypass produces randomly-varying replies that look exactly like a broken
deterministic lane (live incident 2026-08-27 — a seeded envelope missing
its amplifier pin merged the deployment's `server` amplifier default and
was silently native-sampled).

```bash
# 1) Install the temporary drop-in (ships in this profile) + serialize.
#    The zz- name is load-bearing: drop-ins apply in lexical order and the
#    box's standing box.conf also overrides ExecStart — zz- sorts after it.
sudo install -D -m 644 tier2-replay.conf.example \
    /etc/systemd/system/qr-sampler-vllm.service.d/zz-tier2-replay.conf
sudo sed -i 's/^SHARED_MAX_NUM_SEQS=.*/SHARED_MAX_NUM_SEQS=1/' /etc/qr-server/qr-server.env

# 2) Quiesce the other engine clients for the session:
sudo systemctl stop qthought          # and avoid compare panes / other chats
#    owui may stay up (its QR_CHAT_PRIORITY is fine — the drop-in keeps
#    --scheduling-policy priority precisely so owui requests still work),
#    but no one else should chat during the replay window.

# 3) Restart into replay mode + verify the effective environment:
sudo systemctl daemon-reload && sudo systemctl restart qr-sampler-vllm
systemctl show qr-sampler-vllm -p Environment   # EnvironmentFile
#    (/etc/qr-server/qr-server.env) OVERRIDES the drop-in's Environment=
#    lines — confirm OMP/OPENBLAS/QR_APPLY_PARALLEL_ROWS/QR_ENTROPY_PREFETCH
#    landed and nothing in qr-server.env shadows them.
#    If qr-llm-owui was restarted recently, wait out its boot-probe
#    watchdog (~30 min of periodic real completions) or restart owui and
#    wait for its probes to settle before measuring.

# 4) Replay: send the identical deterministic_prng request (same messages,
#    same qr_seed) N times; all N token streams must be bitwise identical.

# 5) Restore: remove the drop-in, restore SHARED_MAX_NUM_SEQS, restart.
sudo rm /etc/systemd/system/qr-sampler-vllm.service.d/zz-tier2-replay.conf
sudo systemctl daemon-reload && sudo systemctl restart qr-sampler-vllm
sudo systemctl start qthought
```

On a mismatch, triage at the first divergent token using the sampling
logger's per-token records: `u_value` differs ⇒ entropy-layer bug (report
it); same `u_value` but different token ⇒ engine-side logits variance
(batch conditions were not actually identical). Any
`entropy.request.stateless_row` warning during a replay run invalidates it.

## Provisioning keys — draw keys on `dragonfly-0`, study keys on the controls

One daemon. The three original API keys are **all bound to the draw card**;
the two PRNG study keys are bound to the seeded control sources. All created
with `qbert0g keys create`:

```bash
# 1) The shared vLLM (PurityService draws account their whole integration
#    block against the key: the presets request 100 KiB per token since the
#    2026-07 tranche, deferred draws use integration.block_bytes — the 2 MiB
#    max-bytes covers both).
qbert0g keys create --name qr-sampler --device dragonfly-0 --max-bytes 2097152

# 2) qthought's broker (grammar-decode / dispose-gate / persona-seed draws).
qbert0g keys create --name qthought   --device dragonfly-0

# 3) (future) an external caller — provisioned later; nothing else changes.
qbert0g keys create --name external   --device dragonfly-0 --max-bytes 2097152

# 4+5) PRNG-vs-QRNG study lanes (qr-llm-research) — each bound to a seeded
#      control source declared in qbert0g.config.yaml (`controls:`), NOT to a
#      card. Draws through them produce `kind: "prng"` provenance records.
qbert0g keys create --name qr-sampler-prng-uniform --device prng_uniform
qbert0g keys create --name qr-sampler-prng-markov  --device prng_markov
```

Paste each created key into its consuming process:
`qr-sampler` → `QR_GRPC_API_KEY` in this profile's `qr-server.env`;
`qthought` → `QR_GRPC_API_KEY` in qthought's own env;
the study keys → the matching `grpc_api_key` values inside
`QR_ENTROPY_SOURCE_INSTANCES` in this profile's `qr-server.env`
(`qbert_prng_uniform` / `qbert_prng_markov` / `qbert_prng_resample`
instances).

**No key binds draws to `dragonfly-1`.** That card is the coherence reference
only.

### `prng_markov` prerequisite — fit the model first (operator step)

The `prng_markov` control needs an order-1 byte Markov model fitted to
dragonfly-0's byte statistics **before the daemon starts** (config parsing
alone does not require the file; startup validation does):

```bash
# In the Qbert0G repo, from raw dragonfly-0 dumps:
python scripts/fit_markov.py --device-id dragonfly-0 \
    --out /etc/qthought/models/dragonfly-0_markov_v1.npz dump1.bin [dump2.bin ...]
```

The script prints a model-vs-dumps fingerprint summary (byte mean, per-bit
P(1), lag-1 correlation) — eyeball it before use. Until the npz exists, either
comment out the `prng_markov` control (and skip its key) or keep the daemon on
the previous config; the `qbert_prng_markov` vLLM instance then simply rejects
cleanly per-request.

### `prng_resample` prerequisite — record the pool first (operator step)

The `prng_resample` control replays seeded windows of a frozen raw dump of
dragonfly-0. Record it through the running daemon before enabling the control:

```bash
# In the Qbert0G repo, with a key bound to dragonfly-0:
QBERT0G_API_KEY=<key> python scripts/record_pool.py \
    --device-id dragonfly-0 --bytes 268435456 \
    --out /var/lib/qbert0g/pools/dragonfly-0_pool_v1.bin
```

The pool is a snapshot: re-record under a new name between study runs if the
device has drifted. Until the file exists, comment out the control (and skip
its key and instance).

### `provenance.strict: true` — recommended for study runs

For PRNG-vs-QRNG study sessions, flip `provenance.strict: true` in
`qbert0g.config.yaml` so a provenance write failure **fails the draw** instead
of logging-and-serving — a study arm must never contain unattributable bytes.
Ship-state is `false` (availability over auditability for day-to-day serving).

## Interactive first: spare slots, then the queue

This is the rule for the box, decided on 13 December 2026. A study and the
people who use the engine share it under one rule on three layers: a person
goes first, research gives way, and no reply that is running is touched.

| Layer | What a person's request gets | What does it | Set in |
|-------|------------------------------|--------------|--------|
| The engine's slots | a free slot at once, for up to four requests | `--max-num-seqs` is the study's streams plus four | `SHARED_MAX_NUM_SEQS` here, `QR_EVALS_MAX_INFLIGHT` in qr-llm-evals |
| The engine's queue | the next slot that frees, when the four are taken | vLLM's `--scheduling-policy priority` and the `priority` of each request | the table further down |
| The cards | its draw before a research draw that waits for the same card | Qbert0G's card lock, by the draw's `request_class` | nothing to set |

None of it is code of qr-sampler in the engine. The freeze scheduler of the
next section is not part of it.

**The slots.** The evals harness keeps `QR_EVALS_MAX_INFLIGHT` replies in
flight and never more. The engine has four slots beyond that:

```
SHARED_MAX_NUM_SEQS = QR_EVALS_MAX_INFLIGHT + 4
```

The two numbers are in two files of two services. So that a client need not
trust them to agree, `GET /health/entropy` reports the engine's side (`engine`,
below).

Nobody uses the four while nobody asks, and an empty slot costs nothing. A
request from a person (the chat, an API key) starts in the engine's next step.
The study keeps every one of its streams. All replies in flight share the
GPUs, so each is somewhat slower for as long as the person's reply runs. Four
slots hold, for example, two compare sends of the chat, which are two requests
each.

**The queue.** A fifth request at the same time waits in vLLM's queue and takes
the next slot that frees, whoever held it. If that was a reply of the study,
the stream of the study that asks next waits in turn, and the study has all its
streams back when the people are down to four. The `priority` each client
sends decides the order, the lowest number first:

| Client | Where its `priority` is set | Must be |
|--------|-----------------------------|---------|
| owui chat | `QR_CHAT_PRIORITY` (qr-llm-owui) | below every research client |
| API keys | `priority` of the key in `api-keys.json` (qr-llm-api) | below every research client |
| evals harness | `QR_EVALS_PRIORITY` (qr-llm-evals) | above every interactive client, for example 100 |

A client that sends none has 0. With equal numbers the queue goes by arrival,
so a research request that was already waiting would get the free slot before
the person: research therefore needs the higher number, and 0 is not enough
beside an API key at 0. The same number decides who gives way when the KV
cache is full (below).

What a waiting client sees is an open stream with no token yet. The engine
counts waiting requests in `vllm:num_requests_waiting` on `/metrics`. A client
that gives up on a silent stream should read that gauge first: a request that
waits for a slot is not a hung engine.

**The cards.** A study runs at most half its streams on the cards and the
others on pseudo-random bytes. A person's reply on the quantum lane is one
card reader more, and there can be four. Qbert0G serves an interactive draw
before a research draw that waits for the same card, so the person is not held
up and the research draw waits a little longer. A chat draws at its own,
smaller size, a read of a few milliseconds. A study's draw size is therefore
chosen with the four spare slots busy on the quantum lane: at that load no
research draw may come near the engine's draw timeout.

**What people can do to a study.** They can slow it. They cannot change a
reply: nothing running is interrupted for them, and a research draw that waited
is still the draw the study asked for. Two things would break that, and each
has its guard.

*A draw that waits too long.* A draw that times out three times makes its token
fall back to the labelled fallback source. The guard is the draw size chosen
as above; behind it, the evals harness generates a reply again when more than
1% of its tokens fell back.

*A full KV cache.* When the KV cache is full vLLM preempts a running reply, the
highest `priority` number first, so a research reply and never the person's.
The reply keeps its tokens and its token log, but the state the sampler held
for it is rebuilt (a stateful temperature strategy starts again mid-reply), and
with four steps out at once vLLM can add the reply again before its last tokens
have returned. That was seen on vLLM 0.24.0's scheduler; what the workers then
compute for it was not observed. Three things guard a study:

- The engine logs its capacity when it starts (`GPU KV cache size: N tokens`).
  The study's streams times its longest prompt plus its largest token limit,
  and what four chats may hold on top, should stay below it.
- `vllm:num_preemptions_total` on `/metrics` counts preemptions. It should not
  move during a study.
- The token log of a reply that was taken out and added again has a row
  `{"event": "resume", "token_index": k}` before token `k`, so the replies it
  happened to can be counted and looked at.

`tests/test_engines/test_vllm_slot_rule.py` pins the engine's part on vLLM's
real scheduler (no model, no GPU): a person starts in a spare slot at once and
no reply gives way; the study keeps its streams while people fit in the spare
slots; beyond them a freed slot goes to the lowest `priority`; nothing running
is interrupted and the slots are never exceeded. Run it with the scheduler
tests below after a vLLM upgrade. The card lock's order is Qbert0G's
(`RankedLock` in its `devices.py`) and is tested there.

## Interactive first: the freeze of research replies

The freeze is the other way to put a person first: the person never waits, and
every research reply is stopped between two tokens instead. **It is off on this
box.** The rule of the section above was chosen instead (13 December 2026),
because it interrupts no reply. The scheduler stays in the tree, with its
tests, for a deployment that wants it.

Every request is `interactive` (a person is waiting) or `research` (nobody
is), by its `qr_request_class` in `vllm_xargs`. A request that sends no class is
interactive, so a client from before this change is never frozen. The class is
a log argument like `qr_request_id`: it never enters the sampler configuration
and changes no config hash and nothing that is sampled. It reaches Qbert0G as
the draw context's `request_class`.

`--scheduling-policy priority` only orders the waiting queue: an interactive
request gets ahead of waiting research, but running research keeps running
beside it. The freeze goes further. With

```
QR_SCHEDULER_ARGS=--scheduler-cls qr_sampler.engines.vllm.scheduler.YieldingScheduler
```

in the profile `.env`, while any interactive request is running or waiting the
engine preempts every running research request (vLLM's own preemption: the
reply keeps its tokens, gives up its KV cache and waits) and admits no new one.
When no interactive request is left the research replies come back, vLLM
recomputes their prefix and each continues at its next token. So a reply is
frozen between two tokens, every research reply is treated the same way in the
same step whatever its arm, source or card, and with no interactive traffic (or
no research) the engine schedules exactly as without the flag.

**The flag is the switch.** `QR_SCHEDULER_ARGS` empty (the default) means no
freeze and no other change. The flag always names `YieldingScheduler`. On an
engine that schedules asynchronously (vLLM's default, and this box's) it builds
on vLLM's `AsyncScheduler`, otherwise on `Scheduler`: the choice vLLM makes
itself when no class is named.

**vLLM 0.24.x is the supported line.** The scheduler extends vLLM internals that
are not a public API: `schedule`, `update_from_output`, `_preempt_request`,
`_free_request`, the queues `running`, `waiting` and `skipped_waiting`, and
`preempted_req_ids` and `total_num_scheduled_tokens` of `SchedulerOutput`. They
were read from vLLM 0.24.0. The scheduler refuses to start on a vLLM that lacks
one of them, and logs a warning on any other release line. Before turning the
flag on, and after every vLLM upgrade, run its tests in the engine's
environment from a scratch copy of the repository (never from the installed
checkout):

```
QR_ENTROPY_STATUS_FILE= QR_SAMPLER_PERF_FILE= CUDA_VISIBLE_DEVICES= \
  python -m pytest tests/test_engines/test_vllm_scheduler.py \
                   tests/test_engines/test_vllm_scheduler_real.py
```

The first file holds the contract with the installed vLLM, the second builds
vLLM's real scheduler from a config and steps it (no model, no GPU, a few
seconds). Both skip where vLLM is not installed, so a run that reports them
skipped has checked nothing. The suite keeps the engine's status, performance
and freeze files in its own temp folder; the two empty variables are a second
guard on a machine that serves.

**Steps in flight.** With pipeline parallelism the engine has up to four steps
out at once, so a reply frozen in one step can still have tokens on their way
from the three before it. vLLM accepts them when they return, as after a
preemption of its own, so no sampled token is dropped. The scheduler lets a
frozen reply back in only once those steps have returned, because vLLM would
otherwise rebuild the reply from a token list that lacks them. With a real
interactive request that moment is long past. After one that is aborted at
once, `research_frozen` stays above zero for a few steps while
`interactive_active` is already `false`.

**The token log under pipeline parallelism.** Each of the four workers runs its
own logits processor, and each is told when a request is added, removed or
comes back from a freeze (vLLM 0.24.0 runs `update_state` on every rank). Only
the last worker samples. A token log is opened by its first token row and a
freeze row is written with the token row that follows it, so the three workers
that never sample never open the file. A frozen reply's log is the one the
sampling worker wrote, with the freeze row before the first token after the
freeze.

What a freeze keeps:

- **The sampler state.** The scheduler records each freeze of a request that
  has a `qr_request_id` in `QR_FREEZE_DIR` (default `/tmp/qr_sampler_freeze`,
  one small file per frozen request, deleted when the request finishes). When
  vLLM removes the frozen request from the batch, the logits processor parks
  its state (the HVH-Drift averages, the token log writer, the reply id) instead
  of dropping it, and restores it when the request is added again. The
  scheduler and the logits processor run in different processes on this box
  (pipeline parallelism), which is why the record is a file. A request without
  a `qr_request_id` is frozen all the same and behaves as after any preemption:
  its state is rebuilt.
- **Freshness.** Every client pins prefetch off, so the bytes of the token after
  a freeze are measured when that token is sampled, never during the freeze.
- **The card.** A parked reply sends no `end_of_reply`, so Qbert0G keeps it on
  its card.

How a freeze is recorded: on its return the reply's token log gets one row
`{"event": "freeze", "token_index": k, "frozen_ms": n}` (frozen between tokens
`k - 1` and `k`, for `n` ms), and `GET /health/entropy` reports
`interactive_active` (`null` without the scheduler) and `research_frozen` (how
many research requests are held back). A client whose research stream has gone
quiet keeps waiting while `research_frozen` is above zero; a frozen reply is not
a failed one. If research stays held for more than 30 seconds with no
interactive request, the engine logs `scheduler.return_late`: steps issued
before the freeze have not come back, which points at the engine, not at the
client.

## `GET /health/entropy` — the passive health route

The shared unit wires `--middleware
qr_sampler.engines.vllm.health.entropy_health_middleware` (note the
`module.callable` argv form — a `module:callable` typo crashes only after
minutes of engine init), restoring the health route a bare `vllm serve`
lacks. It is **passive**: it answers from the cross-process status files
described below in O(one file read) and never opens a gRPC channel to the
QRNG, so health polling adds zero entropy-daemon load. Consumers: the OWUI
setup guard (`rpc_ok`/`tcp_ok`/`summary`), the `/api/qr-status` chip, and the
comparison Pipe's no-silent-PRNG banner (`fallback_count` +
`sampler.currently_degraded`/`age_s`). A 404 from this path means the flag or
the installed qr-sampler is missing — probes then fail *open* ("unknown": no
false banner, but no banner on a real degrade either).

The route also says what is installed, so that a client can record what it ran
against and refuse what it cannot read: `sampler_version` (the installed
qr-sampler), `token_log_version` (the layout of the token logs it writes) and
`entropy_server`, `{"api_level": 2, "version": "1.1.0"}` as Qbert0G named
itself in its latest answer to the default lane. `entropy_server` is `null`
until that lane has drawn once since the engine started, and `version` is empty
for a Qbert0G older than the field. The evals harness reads the three at
readiness and stores them with the run.

And it says how the engine was started, in `engine`:
`{"max_num_seqs": 16, "scheduling_policy": "priority", "freeze": false}`. These
are the engine's slots, the order of its queue and whether it runs the freeze
scheduler, as the sampler found them in the engine's config; vLLM publishes
none of them itself. A client that keeps a fixed number of replies in flight
can check with them that the engine leaves the four spare slots, orders its
queue by priority and does not freeze ("Interactive first: spare slots, then
the queue"). `engine` is `null` until a sampler has been built, which is at the
engine's start. The sampler writes it to `QR_SAMPLER_ENGINE_FILE`
(`/tmp/qr_sampler_engine_info.json` by default).

## Honest degradation — the cross-process status file

Fallback labelling stays a property of each entropy-consuming process, surfaced
through one shared file:

- Inside the shared vLLM, qr-sampler's `FallbackEntropySource` flips to a
  labelled `system` leg on Qbert0G loss, sets `entropy_is_fallback` on the
  `DrawMeta`, and publishes to the cross-process status file
  (`QR_ENTROPY_STATUS_FILE`, `/tmp/qr_entropy_status.json` by default).
- owui's `qr_status.py` and qthought's public `entropy` event both **read** that
  same file and report the honest signal without touching the QRNG.
- qthought's broker additionally mirrors degraded↔recovered on its own `entropy`
  event for its direct (non-vLLM) draws.

Because Qbert0G loss is global to the box, one shared vLLM writing one status file
that reports "degraded" for all callers is correct, not a regression.

> **Known limitation (best-effort visibility).** One vLLM process writes one
> status file; under serialized generation it reflects the *last-run* sequence, so
> qthought's gate badge can momentarily reflect an owui (gate-closed) turn. This is
> cosmetic and fail-safe (qthought treats a >30 s-stale snapshot as gate-closed).
> The coherence gate's actual per-request sampling effect is applied correctly
> inside vLLM regardless of the file.

## Fallback mode is per-server (documented gap)

`QR_FALLBACK_MODE` is an infrastructure field pinned in `qr-server.env` (`system`,
the labelled `os.urandom` leg). It is **rejected in per-request `extra_args` by
design** — a caller must not be able to disable the honest fallback or force
`mock`. This is the one `qr_*`-family parameter that is deliberately not
per-request; the honest-degradation guarantee is strengthened, not weakened, by
keeping it server-side.

## External path — unblocked, no re-architecture

Exposing the LLM externally later needs **no** server or app changes. The
inference server is already a standalone OpenAI-compatible endpoint on
`127.0.0.1:8000` and the entropy daemon is already a standalone keyed server. To
go public you add, *in front of the existing endpoint only*:

1. **An authenticated edge** — a cloudflared tunnel + an auth/rate-limit shim (or
   a thin BFF) that terminates public traffic and forwards to `:8000`. Do **not**
   change `--host` on the vLLM unit.
2. **An external caller** that sends the lighter `chat_light` `qr_preset` in
   `extra_args`, exactly as owui does.
3. **A dedicated Qbert0G key** bound to `dragonfly-0` (the `external` key above).

The two shared servers, the single draw card, and the serialized generation path
are untouched — the external caller is just one more FCFS client of the same
queue.
