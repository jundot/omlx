# HorizonKV (HKV) Hands-On Evaluation — 2026-12-27

Status: evaluation only. **Decision: do not integrate for now.**

## Background

A viral announcement for [HorizonKV](https://github.com/ashhart/HKV) (v0.3.0, MIT) claimed
constant GPU memory attention for frozen models, headlining "Qwen4-35B-A3B @ 1M tokens:
KV cache 25 GiB to 10 MiB (2560x), flat GPU peak, faster decode". HKV is a
Quest/ArkVale-style engine: int8 KV blocks with min/max bounding-box selection, an O(T)
cold tier on NVMe (`F_NOCACHE` direct I/O), staggered async prefetch, and JSON receipts
for every published number. All upstream receipts were self-run on an M5 Max (128 GiB).

The announcement cherry-picks: the real active GPU KV is 51.83 MiB (494x, not 10 MiB /
2560x — that is the hot slice only), and some headline rows mix incompatible modes
(GPU-only eviction speed vs NVMe L4 recall). The mechanism itself is legitimate, so it
was verified hands-on on the machine that matters here.

## Setup

- Hardware: MacBook Pro, Apple M4 Pro, 48 GB unified memory.
- Model: the local `Qwen4-35B-A3B-4bit` serving checkpoint, converted to a text-only
  copy (29 GiB). Two quirks were found and worked around:
  - The checkpoint is multimodal; mlx-lm's strict qwen4_exp loader rejects the 333
    `vision_tower` tensors, so they were stripped into the copy.
  - The checkpoint carries an 11.19 GiB PLE n-gram table
    (`model.layers.1.ple.ple_embedding.ngram_embedding.{0..76}`) that is load-bearing in
    the qwen4_exp forward (`h = h + self.ple(h, ids, cache, ...)`). MLX materializes it
    whole on first forward, so all standalone runs below carry +11.19 GiB versus omlx
    production, which serves the same table from SSD with per-step row gathers
    (`qwen4_ple_ssd_offload`). Subtract it when translating these peaks to serving.
- HKV pins `mlx==0.33.0` and an mlx-lm dev commit — identical mlx to the omlx env.
- Harness: HKV's own `scripts/42_eval_qwen4_35b_1m.py` in `--parity-test`,
  `--mem-compare`, and `--benchmark-1m --tokens 262144` modes. Eval rig and receipts
  live outside this repo (`~/github/hkv-eval`).

## Results at 262,144 tokens (M4 Pro, measured 2026-12-27)

| Metric | Stock mlx-lm | HorizonKV | Notes |
| --- | --- | --- | --- |
| Peak GPU (prefill/post) | 33.2 -> 39.0 GiB, grows with T | **31.2 GiB, flat 64K -> 256K** | includes weights + PLE for both arms |
| Full-attention GPU KV | 6.25 GiB | **51.3 MiB** (10.3 hot + 40.9 working set) | 124.9x active, 640x hot-only |
| Prefill | ~525 tok/s (64K-128K) | 372.9 tok/s | 0.5x-0.85x of stock across lengths |
| Sustained decode (256 tok) | 20-32 tok/s (noisy, 64K-128K) | **55.1 tok/s** ri=32, p99 21 ms | faster than stock at these lengths |
| Decode at refresh_interval=1 | - | 7.3 tok/s, p99 813 ms | unusable, matches upstream caveat |
| Recall @256K | - | 8/8 needles, 2-hop passkeys, clean "NOT PRESENT" abstention | 100% |
| Session cold resume | - | save 1.7 s / open 32 ms / TTFT 877 ms | works |
| NVMe footprint | 0 | 2.68 GiB, strictly O(T) (~10.9 KiB/tok) | ~10.7 GiB extrapolated at 1M |
| 4 concurrent 256K sessions | ~56 GiB, does not fit 48 GB | **33.7 GiB, flat** | the real multi-session win |

Parity smoke (6K tokens): greedy decode sequences identical, both engines answer the
passkey, but logit cosine is 0.974 — the int8 + refresh approximation noise is real on
these weights. Needle-perfect recall does not make the engine lossless.

Caveat: the `--mem-compare` 256K B=1 decode cells (stock 0.7 / HKV 4.1 tok/s) are
unreliable — 48-step samples at the end of ~1.5 h of sustained GPU load. The 256-token
sustained battery above is the authoritative decode measurement.

## Scorecard against the announcement

| Claim | Verdict on M4 Pro |
| --- | --- |
| GPU memory flat | True — 31.2 GiB constant 64K -> 256K (weights + PLE included) |
| KV 25 GiB -> 10 MiB (2560x) | Cherry-picked (hot slice); real ratio 124.9x-640x, mechanism real |
| Decode faster | True at 64K-256K on this machine (55 vs 20-32 tok/s) |
| Perfect recall | True at 256K (needles + multi-hop + abstention); cosine 0.974 shows it is approximate |
| 1M on 48 GB | Memory-feasible by extrapolation (~47 min prefill, 10.7 GiB NVMe); stock 1M needs 57.6 GiB and does not fit. Not yet run end-to-end |
| Speedup everywhere | No — prefill is 0.5x-0.85x of stock; the win region is 256K+ and multi-session |

## Porting considerations

Asked explicitly afterwards: would a port lose vision or PLE support? No.

- HKV only rewires the KV path of the 10 full-attention layers. The vision tower sits
  outside the KV path (image tokens are plain embeddings by the time they are cached),
  and PLE acts in the residual stream — both are orthogonal to it. The vision strip in
  this evaluation was purely a standalone mlx-lm strict-loading workaround; omlx has its
  own loader and would use the multimodal checkpoint as is.
- PLE composes with `qwen4_ple_ssd_offload`: PLE uses per-step row gathers, HKV uses
  block direct I/O — functionally independent, sharing NVMe bandwidth only.
- The real porting boundary is elsewhere: the DFlash/MTP verify path must be adapted to
  HKV's S>1 scoring (good news: HKV's S>1 prefill scoring is exact per query; the
  approximation only enters the S==1 decode refresh), and Muse Glimmer (QAD/GDN) is
  unsupported upstream — Qwen4 first.

## Full cost accounting if ported

| Category | Cost |
| --- | --- |
| Quality | int8 + refresh approximation noise is real (cosine 0.974; upstream KL 0.03-0.045, ~90% top-1 agreement). Needle tests pass, but outputs are not lossless |
| Latency | Prefill slower (see below); decode only usable with refresh_interval 16/32 + async prefetch; a new interference source — NVMe refresh bursts during one session's decode contend with other requests' prefill/verify on the shared SSD (the class of problem PR #7021 just fixed) |
| Resources | Cold tier is strictly O(T) on disk (~10.9 KiB/token; a 256K session writes 2.7 GiB) — it eats into the 50 GB SSD cache budget and consumes SSD write endurance continuously on a multi-session server |
| Engineering | A new subsystem (own Metal kernels, NVMe archive, session persistence) to align with omlx prefix cache, scheduler, memory guard and DFlash verify; upstream is fast-moving single-author (v0.2.1 -> v0.3.0 shipped a silent token-loss bug for default GQA modes). Needs an issue/discussion first per CONTRIBUTING.md |

## Context below 147K gets slower

- Prefill: every request pays — TTFT roughly +18% at 128K (0.85x) and +90% at 64K
  (0.52x). Whole-prompt coding requests hurt most; short prefix-cache-hit increments
  least.
- Decode: there is a crossover around 100-150K. Upstream's own 64K receipt has stock
  faster (65.9 vs 56.8 tok/s); from ~128K up, HKV wins on this machine (55-57 tok/s vs
  ~32, cold working set only ~51 MiB instead of a full-KV scan per step).
- Production memory accounting: omlx serves this checkpoint with PLE SSD-offloaded, so
  production stock peaks are ~11.19 GiB lower than this benchmark's stock numbers —
  stock at 256K is ~27.8 GiB on this 48 GB machine. Below 147K, HKV's memory advantage
  over stock is effectively zero, while all costs above are immediate.

## Why not integrating now

- omlx serving profiles live at 64K-147K context, where stock prefill is faster and the
  existing KV quantization work (affine4 / TurboQuant) already addresses footprint. The
  147456 per-model cap remains the right setting.
- HKV's win region — single sessions at 256K+ or many concurrent long sessions — is not
  a current serving need.
- omlx already ships the correct primitive for SSD-tier KV in `qwen4_ple_ssd_offload`
  (SSD-resident table, row gathers, one-chunk-ahead prefetch); a within-session HKV
  port would be a new subsystem and needs an issue/discussion first per CONTRIBUTING.md.
- Revisit triggers: a genuine 256K+ single-session workload, multi-long-session serving
  demand, or upstream mlx-lm growing comparable machinery.

## Untested

1M end-to-end; Muse Glimmer (architecture unsupported by HKV); any server integration;
the mlx-community text-only checkpoint (declined for download; results use the local
quant, which is the one actually served).
