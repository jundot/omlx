# MoE Expert Offload: run MoE models larger than your memory

For Mixture-of-Experts models, most parameters sit idle on any given token —
only the routed experts do work. Expert offload keeps a configurable fraction
of routed experts resident in per-layer slot caches and streams the rest
**from the checkpoint's own safetensors** on demand (positional `pread`
slab reads — no converted copy, no extra disk). Routing is computed exactly as shipped: a
cache miss changes *when* an expert's weights are read, never *which* expert
runs, so accuracy is preserved by construction and the entire cost is
latency.

Measured on `gemma-4-26b-a4b-it-4bit` (30 MoE layers × 128 experts), loaded
through the batched engine's own path:

| | fully resident | offload @ 25% |
|---|---|---|
| load peak memory | 14.28 GB | **4.69 GB** |
| steady memory after generation | 14.20 GB | **4.57 GB** |
| greedy outputs vs resident | — | **bit-identical** (test prompts) |

The load peak is the important number: the load stays lazy and the stock
expert modules are dropped **before** anything materializes them, so the full
expert set is never in memory at any point — which is what lets a model
larger than physical memory load at all.

## Enabling it

Per model, in the admin dashboard: **Model Settings → MoE Expert Offload**,
with a resident-fraction field accepting 5% to 95%, including fractional percentages such as 12.5%. The API accepts any fraction in (0, 1]. Values outside the UI range are preserved until the field is edited. The following example uses the settings API.

```json
{"moe_expert_offload_enabled": true, "moe_expert_offload_resident_fraction": 0.25}
```

Toggling triggers an engine reload (it is a load-time transform).

In the web dashboard, **Fit to memory** under the field offers the largest whole percent that leaves about 4 GB for prompts. It uses the same size estimate as load admission. The target is the prompt admission line, (memory ceiling - hot cache) x memory-guard tier headroom, less the models already loaded and that 4 GB. Clicking it fills the field. When even 5% leaves less than 4 GB, a short notice replaces it. If a larger percent only fits because the load would move a Qwen4-Exp PLE or DeepSeek V4.1 Engram table to SSD, the hint keeps the table resident at a lower percent when one fits. `GET /admin/api/models/{model_id}/moe-offload-fit` returns the same value.

Measured on an M3 Ultra with the ceiling held at 12 GiB (balanced tier), each model loaded at the suggested percent and sent one 16K-token prompt:

| model | suggested | loaded | 16K-token prompt | peak |
|---|---:|---:|---|---:|
| gemma-4-26b-a4b-it-4bit | 33% | 8.3 GB | served | 11.4 GB |
| Qwen3.6-35B-A3B-MLX-4bit | 28% | 7.7 GB | served | 10.0 GB |

The prompt line here is 11.9 GB. Prompt memory depends on the model and the prompt length, so 4 GB is a starting point rather than a guarantee. Longer prompts or several concurrent requests need a lower percent.

Missing experts are read by 12 threads, with at most 48 experts' reads in flight, which bounds the host memory the pipeline holds ahead of the slot writes. In decode, when a step's reads are slow, the GPU stays busy while they finish: it computes the resident routes, stays clocked for the rest of the read, and dispatches each layer's output as soon as it is built. Steps whose reads arrive within 0.5 ms keep the serial order: read, then compute. None of this changes what is computed.

## Performance

Offloaded Mistral Large 5 processes 8,192 tokens per prefill step on every Mac. With context priority, the memory guard shrinks the step when it does not fit. Speed priority keeps the step and refuses a prompt that cannot fit. The prefix cache uses blocks of the same size. Attention and routing keep the configured chunk size, and compatible chunks share a pass over the expert weights. A short final chunk runs separately if it would otherwise use a different expert kernel. oQh experts run the whole step, attention included, in one pass, which needs more memory.

`gemma-4-26b-a4b-it-4bit`, 585-token prompt, 256 generated tokens, warm
cache (second request; the cold first request additionally pays the initial
fill):

| residency | memory after generation | decode tok/s | TTFT | per-request hit rate |
|---|---|---|---|---|
| 100% (resident) | 14.20 GB | 122.5 | 0.30 s | — |
| 50% | 7.78 GB | 59.4 | 2.9 s | 0.89 |
| 25% | 4.57 GB | 40.1 | 9.6 s | 0.67 |
| 12.5% | 2.96 GB | 29.3 | 18.1 s | 0.45 |

Decode throughput degrades gracefully. TTFT was the pain point at low
residency in the first version: a long prefill routes to most experts per
layer, and chunking the prefill by tokens re-fetched an expert in every
chunk that touched it, evicting on the way. Over-capacity prefill is now
chunked on expert boundaries instead — the routes are sorted by expert and
each chunk holds every route of up to `capacity` distinct experts, the same
shape as the DeepSeek V4.1 adapter's sorted prefill — so each expert is read
at most once per layer per model call. Measured on the same model (585-token
prompt, 32 decode tokens, single runs; warm = second identical request, cold
= first request after load; filesystem page-cache state is not controlled).
Fetch counts are sampled at the first yielded token and include the decode
step mlx-lm runs ahead of that yield, rather than measuring pure prefill:

| residency | expert fetches through first token, before → after | TTFT warm, before → after | TTFT cold, after | decode tok/s |
|---|---|---|---|---|
| 50% | 6,073 → 1,719 | 2.38 s → 0.69 s | 1.64 s | 60.6 |
| 25% | 30,302 → 2,675 | 8.87 s → 0.85 s | 1.51 s | 43.5 |
| 12.5% | 64,369 → 2,913 | 16.60 s → 0.97 s | 11.92 s | 31.7 |

Decode is untouched by the change (it takes the no-sync fast path).

A miss evicts from a logical two-tier partition of the existing contiguous slot tensor: a protected hot tier and a cold streaming window (`min(capacity, max(floor, min(2 * floor, capacity // 2), capacity // 4))` slots when partially resident; disabled at full residency, where `win_cap = capacity` and `hot_cap = 0`). Eviction prefers unblocked cold-window slots using a fast recency score (`+1` per decode route, `x 0.7` every 4 calls), falling back to hot-tier slots using the combined fast + slow score only when all cold slots are protected by the current step. Promotion into the hot tier combines fast recency with a slow Zipfian popularity score (`+1` per decode route, `x 0.85` every 64 calls, `score + 0.25 * score_slow`) with 5% hysteresis. Both the Python offload path and the native C++ `load_routes` transport (used by `OffloadSwitchGLU` speculative verification and `OffloadSwitchReLU2` decode/verify) enforce the same two-tier eviction rule. Over-capacity prefill scores experts with normalized per-call routing histograms (`np.bincount`) instead of flat `+1` counts, orders non-resident experts coldest-first so hot experts finish resident at decode start, and streams non-resident cold experts through the cold window on warm caches so prefill scans do not evict the hot tier. Reading layer L+1's predicted experts ahead during layer L (its router applied to layer L's input) was measured as well and is not used: the prediction covered 59% of the misses at 10% residency, but the wrong predictions competed with the demand reads for the SSD and decode was 2-15% slower.

Measured on `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` (40 MoE layers, 256 experts, top-8, PLE on SSD) on an M5 32 GB MacBook Pro over a 4-turn coding session on the Python offload transport prior to the native `load_routes` speculative-verify transport (`a3bff681`) (4,016 prompt tokens across 4 turns, 128 greedy decode tokens per turn, `F_NOCACHE` cold NVMe reads, interleaved ABBA runs):

| residency | decode tok/s (before -> after) | decode hit rate | decode misses | decode NVMe MB/tok | total prefill TTFT |
|---|---:|---:|---:|---:|---:|
| 50% (128/256) | 15.90 -> 17.55 (+10.4%) | 92.39% -> 95.43% | 12,375 -> 7,436 (-39.9%) | 33.53 -> 20.15 (-39.9%) | 15.00 s -> 14.39 s (-4.0%) |
| 35% (90/256) | 14.54 -> 15.76 (+8.4%) | 87.53% -> 89.37% | 20,274 -> 17,278 (-14.8%) | 54.93 -> 46.81 (-14.8%) | 16.75 s -> 17.13 s (+2.3%) |

A call's misses are read in parallel with `os.pread` on a shared thread pool. `ensure()` protects every expert the call routes to, so a miss never evicts one of them, then schedules the missing experts before the serial install loop. Slot writes, eviction state, and hit/miss counters stay on the calling thread. In an over-capacity prefill, the reads of the next expert-major chunk's first misses start before the current chunk is evaluated; their slot writes still wait for it.

An expert-major prefill forward streams almost every expert once, so a wider prefill step reads the experts fewer times. With offload active, `qwen4_exp` uses the 8192-token prefill step on every host (otherwise only NAX hosts with 64 GB or more), the first chunk included. When the memory guard has no headroom for a chunk, the prefill headroom ladder releases the requesting model's offload slots right after the pooled-buffer reclaim, before the hot cache or any idle model gives way. The release is sized from the shortfall the ladder measured: every cache gives up the smallest quarter, half, three quarters or all of its slots above the routing top-k floor that covers it, keeps the experts with the highest routing counts, and repeats with the next step while the chunk still does not fit. A pause whose ladder releases slots does not count toward the request's two prefill pauses (at most one such pause per step), so a long prompt reaches the floor with the same pauses left as a single release to the floor would leave it. The caches return to their full capacity at the engine's next decode step and keep the experts they hold, so decode does not restart from an empty cache. The release is skipped while another request runs on the engine.

Measured on `Qwen3.8-Flash-Next-oQ4e` as a 24 GB host emulated on an M3 Ultra: system RAM, Metal working set (16 GiB) and VM statistics faked to 24 GB, every expert read from the SSD (`F_NOCACHE` after dropping the shards' page cache), 10% residency, PLE on SSD, Lightning MTP, aggressive memory tier, greedy, two runs each. Before is the common adapter as it was (LRU, no in-call protection, 2048-token prefill steps):

| | before | after |
|---|---|---|
| decode tok/s, 43 / 53-token prompts | 6.53 / 6.53 | 8.17 / 7.56 |
| decode tok/s, 6.2K / 4.3K-token prompts | 5.25 / 5.78 | 6.17 / 6.76 |
| time to first token, 6.2K-token prompt | 47.5 s | 19.7 s |
| time to first token, 4.3K-token prompt | 38.1 s | 19.5 s |

Outputs of the short prompts are byte-identical before and after; the wider prefill changes the long prompts' chunk boundaries. The 6.2K prompt embeds a source file that grew to 6.3K tokens between the two runs.

An over-capacity prefill call runs the experts it finds resident before its misses, so a miss only evicts an expert whose routes have already run, and each resident expert is used without a second read. Its chunks also take power-of-two route counts where possible, so the padding that keeps prefill buffer sizes reusable adds no rows; an expert whose routes span two adjacent chunks is installed once. Measured on `Qwen3.8-Flash-Next-oQ4e` on an M3 Ultra, 32,768-token prompt with no cached prefix, 8192-token prefill steps, Lightning MTP, greedy, one request per side after an 8192-token warm-up, the same output tokens on both sides. Prefill throughput is prompt tokens divided by time to first token:

| residency, expert source | prefill before | prefill after | change | expert reads before | expert reads after |
|---|---|---|---|---|---|
| 50%, SSD (`F_NOCACHE`) | 396 tok/s | 636 tok/s | +61% | 233 GiB | 122 GiB |
| 50%, page cache | 517 tok/s | 751 tok/s | +45% | 233 GiB | 122 GiB |
| 10%, SSD (`F_NOCACHE`) | 422 tok/s | 466 tok/s | +10% | 251 GiB | 227 GiB |

When offload is active, the server logs one line per finished request with the expert cache counters accrued while it ran: `MoE offload: request=<id> hit_rate=... hits=... misses=... fetched=... MB prompt=... output=...`. The counters belong to the engine, so requests that run at the same time share them.

In decode, a slow read no longer leaves the GPU idle. The routing readback classifies the step's routes and the missing experts' reads are issued as before. If the first of them has not arrived 0.5 ms later, the step overlaps: the resident routes' `gather_qmm` is dispatched while the reads continue, a trivial kernel keeps the GPU busy until they finish, the missing routes are gathered once they are installed, and the layer's output is dispatched as soon as it is built. Each route is computed once, by the same kernel as the serial gather (`gather_qmm` is per-row), so the output is bit-identical. The resident gather is evaluated before the first slot write, because a write into an array a pending gather still references copies the whole array. The resident gather is only a fraction of a millisecond of GPU time, while a slow step waits a few milliseconds on its reads, and Apple GPUs lower their clock after a couple of milliseconds idle, which slows the next layer's work as well; keeping the GPU busy through the wait is what pays. Reads that arrive within 0.5 ms (page cache, fast internal storage) keep the serial order: an idle gap that short barely lowers the clock, and splitting the gather would cost more than it hides. Measured on `Qwen3.8-Flash-Next-oQ4e` (`qwen4_exp`, 48 layers wrapped), experts on a USB4 SSD, M4 Air 32 GB, greedy, output byte-identical with and without the overlap: 480 tokens after a 480-token warm-up at 18.8% residency, 3.56 tok/s serial and 5.03 with the overlap (two runs each, the drive's throttle stalls excluded); replaying two coding-agent sessions request by request (1.6k to 6k-token prompts with tool calls), 2.94 to 3.70 tok/s at 18.8% residency and 2.64 to 2.61 at 12.5%, where each decode step waits on about three misses and the reads set the pace. Time to first token is unchanged: prefill does not take this path.

## Supported models

The experimental toggle is available for `deepseek_v41`, `deepseek_v4`, `qwen4_exp`, `qwen3_5_moe` (Qwen3.5/3.6), `gemma4` MoE, `olmoe`, `glm_moe_dsa`, `glm5_next`, `ernie5_5_moe`, `flint`, and `nemotron_h` checkpoints whose expert tensor layout passes validation. Dense Gemma models do not show the toggle. The settings API and model loader use the same eligibility check.

For oQh v2, the same toggle works on MoE builds of Qwen3.5/3.6, Qwen4, Qwen3.8-Flash-Next, GLM-5.3, DeepSeek V4.1, Hy4, Hy4-flash, ERNIE 5.5 Flash, Inkling 2 Mini, RecursiveSI Flint and Mistral Large 5 (NemoChonk). The loader checks the routed experts in each backbone layer separately. Qwen4 oQ6h can mix trellis and affine layers, and Inkling 2 Mini oQ4h can mix trellis and NVFP4 layers; Mistral Large 5 needs every routed backbone layer trellis coded. Each layer needs a complete set of projections in its own format. The format of the hyper-connection projections does not affect eligibility.

Each trellis slot holds the selected expert's packed codes, row scales, output signs and down projection input signs. The gate and up projections share one input sign vector across experts. This vector and any shared experts stay in memory.

Mistral Large 5 (NemoChonk) supports converted MLX checkpoints with stacked, quantized `w1` and `w2` projections in every routed backbone layer, and oQh checkpoints with the trellis `gate_up_proj` and `down_proj` stacks, where `gate_up_proj` holds `w1` alone. The resident fraction applies to these experts. Shared experts, routers, attention and the latent projections stay in memory. With Lightning MTP enabled, the bundled draft head also stays resident. Verification covers up to eight rows, including the confirmed token.

On Nano with equally sized experts, the fraction sets the total budget across the 28 routed layers. At 50%, the first nine routed layers keep all 512 experts, fourteen keep 135 each, and five keep 134 each. That is 7,168 slots, the same as 256 per layer. The memory guard can still release slots from any of these layers.

Qwen3.5/3.6 supports stacked expert projections under `language_model.model.layers.*.mlp.switch_mlp` and `model.layers.*.mlp.switch_mlp`. The offload adapter resolves the original checkpoint path after the loader normalizes the text-only naming layout.

ERNIE 5.5 Flash streams routed experts from the FP4 release checkpoint (per-expert mxfp4 under the original HF names, fetched as pure byte views) and from MLX-converted builds with stacked quantized `switch_mlp` projections (oQ, oQe and equivalent conversions; oQh v2 builds stream through the trellis path). The FP8 release is not streamable yet. With the toggle on, the release loader skips the expert tables entirely: a 162 GB checkpoint reaches serving state in seconds at 44 GB resident with 25% residency. Lightning MTP cannot be combined with offload for this family.

The common adapter supports stacked `[num_experts, ...]` quantized
`SwitchGLU` projections and the per-expert layout used by OLMoE conversions.
Both are read from either an MXFP checkpoint or a community `mlx_lm` affine
conversion, whose projections carry a U32 weight with float scales and biases
and declare their format in the checkpoint's own `quantization` dict.
All backbone layers must have the expected tensor names, shapes, storage
dtypes, and quantization metadata. Fused or renamed projections, missing
experts, unquantized weights, and per-expert linear bias are rejected.
DeepSeek V4.1, the GLM-5.x flagship (`glm_moe_dsa`), and the DeepSeek V4 /
GLM-5.3-Flash block (`deepseek_v4`, `glm5_next`) have their own adapters,
described below. Their eligibility validation checks the stacked
`ffn.switch_mlp` / `mlp.switch_mlp` slabs the adapters read positionally.

When offload wraps layers, the Qwen gate/up fusion is skipped automatically:
fusion rewrites stock expert weights in RAM, which cannot apply to experts
that are never materialized.

## Why not pin the "hot" experts instead?

Pinning a fixed expert subset looks like a cheaper version of the same idea
and is the design to avoid: measured with usage-calibrated pins (the strong
form), zeroing the experts outside the pinned half costs ~91% of gsm8k
accuracy, because multi-step generation compounds per-token errors — the top
half of experts carries ~80% of routing decisions, and losing the other 20%
of decisions is catastrophic, not proportional. Fetch-on-miss keeps the
computation exact and pays in latency; pinning silently changes what the
model computes. (Full measurement record:
[clausius FINDINGS](https://github.com/beatakouchnir/clausius/blob/main/FINDINGS.md).)

## Verifying behavior (and how not to)

Do not acceptance-test offload by diffing outputs across residency settings.
Cache capacity changes gather/reduction order, so greedy outputs can fork at
marginal token choices mid-generation even though the computation is
semantically exact — deterministic at any fixed setting, paraphrase-level,
never at token 0. The valid comparison is behavioral: labeled accuracy at
sufficient n, or a paired per-token-entropy comparison on unlabeled prompts.
Measured at 25% residency on gemma-4-26b (60 mixed prompts, greedy,
1536-token cap): 57/60 generations bit-identical to resident, 3
paraphrase-level forks, paired-entropy verdict clean, and labeled gsm8k
(n=200) statistically indistinguishable (McNemar p = 0.61). The test suite
(`tests/test_moe_expert_offload*.py`) encodes exactly this policy: bit-exact
where the kernel path is identical, rounding-bounded where it is not.


## DeepSeek V4.1

DeepSeek V4.1 uses its own expert adapter and loader. The original checkpoint,
oMLX converted MXFP/oQ checkpoints, and community `mlx_lm` affine conversions
are supported. Expert weights stay in the existing safetensors files; an
affine source reports its format in the checkpoint's `quantization` dict and
counts its packed weight plus BF16 scales and biases toward the resident set.
The resident fraction applies to the routed experts in each backbone layer,
with capacity floored at the number selected by one token. Shared experts,
attention, and other backbone weights remain resident.

The same slots also support oQh v1. Row-scale oQh
stores packed codes plus one scale per output row, so an expert's slab is the
same contiguous range an affine one is and lands in the slot buffer byte for
byte. The rotation signs cover the whole input axis and have no expert axis:
the plan reads them once per projection and keeps them resident, and the
offloaded expert reinstalls the shared input rotation of `w1`/`w3` that the
oQh load hook would otherwise have bound. Every projection is checked against
`omlx_oqh.tensors` for its own bit width, so a mixed 2/3/4-bit export streams
as shipped. V4.1 oQh exports keep the row scale throughout: oQ4 keeps the
source FP4 experts, so no V4.1 export carries group scales.

Decode reads each route with the per-row kernel, so a streamed oQh expert
returns the resident bits. A prefill splits its routes into slot-sized
chunks, and the gather order changes with them, so two residencies round
differently like any other layout. On a 128-token probe of a 291 GiB
checkpoint, 12.5% and 25% residency differed by 0.62 per logit on average
(an affine checkpoint of the same size: 0.76), while decode stayed
identical; each setting is deterministic.

Non-resident experts are read with positional `pread` calls on a small
reader pool of their own, not through the Engram row-gather mapping: an
expert is megabytes of contiguous bytes, and a faulting `MADV_RANDOM` gather
reads it one page at a time. A residency update starts the misses' reads
ahead of the installs, at most 512 MiB of payload in flight, and installs
them serially in the order the misses were seen, so eviction victims, hit
and miss counts, and resident bytes are identical to a serial fetch. Sorted
prefill routes are chunked on expert boundaries (every route of up to
`capacity` distinct experts per chunk), so a prefill reads each expert once
per layer and runs one kernel per chunk.

Measured on a synthetic checkpoint with the oQ3e expert geometry (384
experts, 3-bit affine, 14.8 MiB per expert, 4 layers, random weights),
cold reads from the internal SSD of an M5 Max, 12.5% residency:

| | mmap gather (before) | positional reads |
|---|---:|---:|
| decode, one token, per MoE layer | 362 ms | 9.1 ms |
| expert fetch throughput | 0.23 GB/s | 9.3 GB/s |
| sorted prefill, 256 tokens | 33 token-layers/s | 568 token-layers/s |

These are single runs of adapter-level calls on synthetic weights; they
exclude attention, Engram, and the rest of the forward.

### Measured on a 128 GB Mac

`Jundot/DeepSeek-V4.1-Flash-oQ3e-mtp` on an M5 Max with 128 GB and the
internal SSD (`iogpu.wired_limit_mb` unset), Engram on SSD, native kernels
built, on a 433-token
prose prompt in one prefill chunk followed by 64 greedy tokens. Single runs:

| residency | experts per layer | load | Metal active | peak footprint | prefill | decode | decode hit rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 12.5% | 48 | 3.9 s | 38.0 GiB | 49.6 GiB | 28 tok/s | 5.6 tok/s | 0.69 |
| 25% | 96 | 4.5 s | 65.7 GiB | 77.4 GiB | 25 tok/s | 4.2 tok/s | 0.78 |

Both settings produce coherent, on-topic continuations. Served through
`omlx serve` with the same settings (discovered from the HF cache, Engram
forced to SSD by admission, 12.5% residency, engine load 4.4 s), two
64-token chat completions ran at 2.7 tok/s on cold expert slots and
4.1 tok/s after. Prefill reads every
expert the prompt routes to once per layer (about 226 of 384 per layer for
this prompt, 130 GiB in total) at 8 to 9 GB/s. Decode is bound by miss
latency at one to two misses per layer per token. The lower residency
decodes faster: the RAM the resident slots do not take is used by the page
cache, which serves repeated misses far faster than the SSD (6.5 GB/s
effective at 12.5% against 3.4 GB/s at 25%). On a 128 GB machine 12.5% is
the better default. Expect the page cache to take all remaining RAM during
a run; it is reclaimable and is not part of the Metal working-set limit.
Higher residencies fit the limit on paper (`fit_resident_fraction` reports
41% at 107.5 GiB) but leave no headroom for the KV cache and prefill
transients, and were not measured.

### Sizing on a 128 GB Mac

For `Jundot/DeepSeek-V4.1-Flash-oQ3e-mtp`, the shard headers give 221.5 GiB
of routed experts, 91.9 GiB of Engram tables, 7.5 GiB of DSpark draft
weights (not loaded under offload), and 10.1 GiB of everything else. With
Engram on SSD the resident set is:

| resident fraction | experts per layer | resident weights |
|---:|---:|---:|
| 12.5% | 48 | 38 GiB |
| 25% | 96 | 65 GiB |
| 33.3% | 128 | 84 GiB |
| 37.5% | 144 | 93 GiB |

The Metal working-set limit on a 128 GB machine with `iogpu.wired_limit_mb`
unset is about 107 GiB, and KV cache, prefill transients, and the Engram
page cache share it. `admission_bytes(path, fraction)` and
`fit_resident_fraction(path, budget_bytes)` in
`omlx.patches.deepseek_v41.moe_offload` give the engine pool's admission
estimate for a fraction and the largest fraction whose estimate fits a byte
budget.

For a 384-expert checkpoint, 12.5% keeps 48 experts per layer. The adapter
preserves V4.1's activation quantization, clamped SwiGLU, and application of
routing weights before the down projection. Large routed batches are split
into bounded chunks; kernel rounding may differ from a fully resident run.

Enable `moe_expert_offload_enabled` and set
`moe_expert_offload_resident_fraction` to `0.125` in model settings. Engram
storage is independent: `deepseek_v41_engram_ssd_offload` can be enabled at
the same time. Memory admission, loaded-model accounting, and unload targets
include the expert savings and the selected Engram storage mode.

MoE offload cannot be combined with Lightning MTP (including DSpark), VLM
MTP, or DFlash. Disable these before enabling offload. Settings and runtime
validation reject conflicting combinations. V4.1 offload skips retained
DSpark tensors even when the checkpoint includes them; the checkpoint is
not modified. Disable offload and reload to use MTP again.

GLM-5.3-Flash (`glm5_next`) and the custom DeepSeek V4 expert kernels are not
supported by this adapter. Unmatched modules remain resident, and unsupported
custom model families receive no offload admission discount.

## GLM-5.x flagship (glm_moe_dsa)

GLM-5.2 and GLM-5.3 (`model_type: glm_moe_dsa`: 78 layers, the first 3 dense,
256 routed experts, top-8, one shared expert) run their routed experts
through oMLX's own GLM SwitchGLU, which fuses the gate and up projections at
load and, on sorted calls, returns the routes already weighted and summed by
the native `moe_weighted_sum` kernel. The adapter in
`omlx/patches/glm_moe_dsa/moe_offload.py` keeps that module and its kernels:
each projection's parameters are replaced by resident slots before lazy
weights materialize, expert ids are translated to slot ids, and the module's
own forward runs unchanged on them. Every kernel decision inside it is a
function of the routes and the slot tensors' shapes, and every use of an
index is a gather, so a route computes the same numbers against its slot as
against its expert; the test suite asserts bit-exact output against the
resident module for decode, for sorted prefill through the native weighted
sum, and for sorted calls that fit the cache, and a rounding-scale bound for
over-capacity prefill, which is chunked on expert boundaries like the other
adapters. A miss reads the expert's split `gate_proj`, `up_proj` and
`down_proj` slabs from the checkpoint, stacked or one tensor per expert (the
layout the loader stacks at load), and writes the two halves of the fused
row in place.

Sizing, from the shard headers of `mlx-community/GLM-5.2-4bit` (409 GiB
estimated, about 5.2 GiB of routed experts per layer, 20 MiB per expert):

| resident fraction | experts per layer | admission estimate |
|---:|---:|---:|
| 12.5% | 32 | 76.8 GiB |
| 20% | 51 | 105.0 GiB |
| 25% | 64 | 124.3 GiB |

On a 128 GB machine (about 107 GiB working-set limit) 20% is the largest
residency admission accepts; the routing floor is 8.

Measured on an M5 Max 128 GB (internal SSD), `mlx-community/GLM-5.2-4bit`
loaded through the engine's own sequence, a 36-token chat prompt, 24 greedy
tokens, single runs:

| residency | experts per layer | footprint | load | cold TTFT | decode | decode hit rate | misses per token |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20% | 51 | 86.6 GiB | 3.3 s | 20.4 s | 1.8 tok/s | 0.63 | 213 |
| 12.5% | 32 | 58.4 GiB | 2.6 s | 18.8 s | 1.5 tok/s | 0.52 | 275 |

Decode is bound by expert reads: a miss is a 20 MiB expert, and 213 of them
per token is 4.2 GiB, which the positional reads move at about 8 GiB/s. The
same 20% configuration fetching through the common store's memmap path
measured 646 s to first token and 0.09 tok/s, because a slab faulted in
16 KiB pages on the compute thread reads at 0.4 GB/s; that is why this
adapter reads misses through the store's positional reads on the shared
reader pool, as the V4.1 adapter does. Continuations were coherent and identical between the cold and warm
runs at each residency; between residencies the two texts forked at one
marginal token (a capitalization), which is the documented behavior of
over-capacity prefill under a different chunking.

`omlx serve` end to end on the same machine (balanced memory guard, which
puts the dynamic ceiling at 102.5 GB): the checkpoint is discovered from the
HF cache; at 20% the request is refused with 507 because the 105.0 GB
estimate does not fit that ceiling (the aggressive tier, or raising
`iogpu.wired_limit_mb`, would admit it); at 12.5% it is admitted at a
76.9 GB estimate (57.6 GB actual), the engine loads in 3.7 s with 75 layers
wrapped and gate/up fusion skipped, and two 24-token chat completions took
35.7 s and 34.0 s including prefill.

Set `moe_expert_offload_enabled: true` and
`moe_expert_offload_resident_fraction` in the model's experimental settings.
Lightning MTP, VLM MTP, and DFlash must be disabled. Loaded-model memory
accounting includes the expert savings.

## Qwen3.8-Flash-Next

Qwen3.8-Flash-Next checkpoints with `model_type: qwen4_exp` and stacked
quantized `switch_mlp` projections use the common expert adapter. At 12.5%
residency, a 512-expert checkpoint keeps 64 experts per layer; routing still
selects the checkpoint's original top 10 experts per token. Shared experts
remain resident, and large routed batches are processed in bounded chunks.

Set `moe_expert_offload_enabled: true` and
`moe_expert_offload_resident_fraction: 0.125` in the model's experimental
settings. PLE SSD offload (`qwen4_ple_ssd_offload`) is independent and can be
enabled alongside expert offload. The PLE automatic fallback decision and
loaded-model memory accounting include expert savings without counting them
twice.

Lightning MTP (`mtp_enabled`) can be combined with expert offload when the
checkpoint carries the native MTP head: the head's experts (`mtp.*`) stay
resident while backbone experts stream, the same pairing as DeepSeek V4.1
and GLM-5.3, and admission prices the head as resident. VLM MTP and DFlash
must still be disabled. On an M1 Max 64 GB with the Jundot oQ4e checkpoint
(PLE on SSD, 60% residency, 500-token coding prompt at temperature 1.0),
decode went from about 14-15 tok/s with MTP off to 16-17 tok/s with adaptive
MTP depth up to 3. Fixed depth 3 was slower (15.0 tok/s) because longer
verify windows route to more distinct experts, so keep the adaptive
controller. Checkpoints without MTP weights, or with MTP disabled, load
exactly as before.

With the native custom kernels built and Lightning MTP off, missing experts
are read straight into a fixed pool of MLX buffers (about 110 MB) instead of
being copied through Python bytes. Reads that find the pool full, and builds
without the kernels, use the bytes path. On an M3 Ultra at 25% residency with
the experts in page cache, decode went from 19.4 to 21.2 tok/s (+9%) with a
2.7k prompt and from 19.6 to 20.9 tok/s (+7%) at 8k, with identical output.
