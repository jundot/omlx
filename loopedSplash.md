# Looped Qwen3.8 Flash-Next in oMLX (native, no Splash)

Goal: serve **Looped Qwen3.8 Flash-Next** (`qwen4_exp`, 48-layer sparse MoE +
PLE + 4-stream Hyper-Connections) with recurrent depth in **oMLX's own MLX
engine**, using splash PR #921's adapter model: a stock checkpoint plus a
standalone `ckpt_final.safetensors` adapter laid on top. No Splash process: the
recurrence lives in `omlx/`.

## Why this is feasible: the parts already exist

| Principle | Status in this repo | Source |
|---|---|---|
| Hyper-Connections (4-stream) | already in the qwen4_exp forward | `vendor/mlx_vlm/models/qwen4_exp/language.py` (`hc_count`, `hc_fused`, "residual streams ... `[B,L,hc_count*hidden]`") |
| Multi-pass over core layers + per-pass state | pattern exists (other family) | `omlx/patches/inkling2/model.py` (`layer_schedule()`, `loop_core`) |
| LoopCD contrastive exit | exists (logits variant) | `omlx/patches/inkling2/loopcd.py` |
| Adapter = `base(x)+B.A(x)`, safetensors loading | exists | `omlx/lora_adapters.py` |

The adapter math is read off splash PR #921's kernels
(`runtime/metal/kernels/shared/looped_qwen.metal`,
`runtime/ops/LoopedQwen.{hpp,cpp}`, `runtime/model/LoopedQwen4Exp.{hpp,cpp}`).
They are purely elementwise + small low-rank, so they translate to plain MLX
without a custom Metal kernel. We copy the semantics, not the thread layout,
and prove equivalence with a CPU-reference parity test (analogous to Splash's
maxErr 1.19e-7 parity check).

## Exact referenced formulas (from the Metal kernels)

`hc` = stream count (Flash-Next: 4), `hidden` = 2560, `streamWidth = hc*hidden`.

1. WorkspaceEntry prep (`looped_rms_norm_concat_bf16` / `_f32`), per stream.
   Field order from `LoopedQwen.h` (`norm_eps` before `match_eps`); the bf16
   fill from `LoopedQwen.cpp` is `{rows, hidden, 1e-5F, 1e-6F}`, so
   `norm_eps=1e-5`, `match_eps=1e-6`:
   ```
   ns    = rms_norm(s_prev, norm_s, norm_eps)
   na    = rms_norm(anchor,  norm_a, norm_eps)
   s_hat = ns * sqrt(mean(anchor^2)+match_eps) / sqrt(mean(ns^2)+match_eps)
   concat = [ns, na]              # the entry-LoRA's input
   ```
   HC-f32 variant (`LoopedHcNormParams`, one shared `eps=1e-6`):
   `s_hat = ns * rms_a` with `rms_a = sqrt(mean_a2+eps)`.
2. WorkspaceEntry combine (`..._combine_bf16/_f32`):
   `out = anchor + gs_eff*(s_hat-anchor) + gm_eff*delta`,
   `delta = (concat @ entryA^T) @ entryB^T`.
3. CrossPassMixer (`..._cross_pass_*`):
   `delta = (rms_norm(m_prev, norm) @ mixA^T) @ mixB^T`,
   `out = x * one_plus_dk + g_eff * delta`.
4. LoopCD-Hidden (`looped_cd_hidden_*`), ratio-preserving:
   `h = m_final + omega*(m_final - m_ref)`;
   if rms_match: `h *= sqrt(mean(m_final^2)+1e-6)/sqrt(mean(h^2)+1e-6)`.
5. LoRA slice add (`looped_lora_b_add_*`):
   `dst[:, off:off+w] += (x @ a^T) @ b_eff^T` (b_eff pre-scaled by alpha/rank
   and, on core passes, by `1 + pass_delta + rem_delta`).
6. GDN tiled-head reorder: `linear_attn.out_proj.lora_a` columns Grouped->Tiled;
   wrong = silently wrong outputs. Reference in `LoopedQwen4Exp.cpp`.
7. MoE shared-expert gate: `extract_shared_gate` pulls the shared slot from
   `routing_weights` and zeroes it; stock MoE accumulates routed experts only
   and the LoRA'd shared expert is added separately scaled by that gate
   (`looped_scaled_add_bf16`).

## Verified adapter config (HF `ckpt_final.json`, not a guess)

Flash-Next (`alesha-pro/Looped-Qwen3.8-Flash-Next`, arch `qwen4_exp`):

| field | value | consequence |
|---|---|---|
| `core_start`/`core_end` | 16 / 32 | only layers [16,32) are looped |
| `num_passes` | **4** (not 2) | the PR docs show T=2 as an example; the trained adapter is T=4 |
| `mixer_rank`/`entry_rank` | 128 / 128 | `_low_rank` works with any rank; recorded |
| `lora_rank`/`lora_alpha` | 16 / 32.0 | `b_eff` scale = alpha/rank = **2.0** |
| `lora_targets` | `routing_and_out` + `lora_moe_router` | LoRA on `mlp.gate` (router) and `linear_attn.out_proj` |
| `coda_lora_rank`/`layers` | 16 / 8 | extra coda LoRA on the first 8 tail layers |
| `loop_cd_omega` | **0.0** (`ref=prev`, `rms_match=true`) | the contrastive exit is effectively OFF in the default config |
| `per_pass_conditioning` | true | per-pass gate tensors exist (pass[p]+rem[r]) |
| `enable_dflash_bridges` | true | **N/A natively** (own draft/MTP) |

27B (`sliderforthewin`, reference): `core 24..40`, `num_passes=4`, `omega` unset
(the PR docs auto-select 0.25 for 27B). We build for Flash-Next.

**Defaults rule:** `num_passes`, `omega` and the core span are read from
`ckpt_final.json`, never hard coded.

## Decoded adapter structure (from the real header dump, 863 tensors)

All F32. Stream width = `hc_count*hidden` = 4*2560 = **10240**; LoRAs operate
on `hidden` = 2560.

| Family (key pattern) | role -> math function | note |
|---|---|---|
| `workspace_entry.{norm_s,norm_a}.weight [10240]`, `entry_a [128,20480]`, `entry_b [10240,128]`, `g_state_{base,pass,rem}`, `g_mix_{base,pass,rem}` | `math.workspace_entry` (HC fp32) | **global, one set** (not per layer); entry_a eats the `[ns,na]` concat of width 2*10240 |
| `core_steps.N.mixer.{norm.weight,mix_a[128,10240],mix_b[10240,128],delta_kappa,dkappa_{pass,rem},gamma,gamma_{pass,rem}}` | `math.cross_pass_mixer` | one mixer per core step N=0..15 |
| `core_steps.N.layer.{linear_attn|self_attn,mlp.*}.{lora_a[16,in],lora_b[out,16],pass_delta[7,16],rem_delta[7,16]}` | `math.lora_slice_add` (gated b_eff) | pass/remaining gating on core passes |
| `coda.N.{linear_attn|self_attn,mlp.*}.{lora_a,lora_b}` (N=0..7) | `math.lora_slice_add` (b_eff = lora_b*alpha/rank) | **no** pass/rem gating (coda = tail layers) |
| `dflash_bridges.layer_{25,35,45}.{norm,proj_a[64,2560],proj_b}` | **ignored** natively | own draft/MTP; logged |

Key findings that corrected earlier assumptions:
- WorkspaceEntry is **global** (one set at stream width 10240), not per layer.
- `core_steps` count = 16 (= core_end-core_start = 32-16); core_step N maps to
  weight layer 16+N.
- Interleaving per core step: steps 0,1,2,4,5,6,8,9,12,13,14 carry `linear_attn`
  (GDN), steps 3,7,11,15 carry `self_attn` (every 4th layer is full attention).
  Only `linear_attn.out_proj.lora_a [16,6144]` needs the Grouped->Tiled reorder;
  `self_attn.o_proj.lora_a` does not.
- The `7` dimension on every `*_pass/*_rem/pass_delta/rem_delta` is
  `max_passes-1`; the arrays support up to 8 passes, T=4 uses a prefix.

**`b_eff` fold (VALIDATED from `LoopedQwen4Exp.cpp::loadLoraPair`, not a guess):**
```
scale        = (alpha>0 && rank>0) ? alpha/rank : 1.0
rankScale[r] = scale * (1 + pass_delta[pi,r] + rem_delta[ri,r])   # only with pass/rem
b_eff[o,r]   = lora_b[o,r] * rankScale[r]
```
Coda pairs (no pIdx/remIdx) get `b_eff = lora_b * alpha/rank` (ungated). A LoRA
pair exists only when `.lora_a` exists.

**Per-pass gates, p = 1..T-1 (`LoopedQwen4Exp.cpp`, not a guess):**
`pIdx=p-1`, `remIdx=T-1-p`, `clampSlot(x,rows)=min(x,rows-1)`:
```
gs_eff    = tanh(gs_base + g_state_pass[pi] + g_state_rem[ri])
gm_eff    = gm_base + g_mix_pass[pi]  + g_mix_rem[ri]
onePlusDk = 1 + delta_kappa + dkappa_pass[pi] + dkappa_rem[ri]
g_eff     = gamma     + gamma_pass[pi]  + gamma_rem[ri]
```
Pass 0 has NO gates and NO LoRAs -> stock forward (proves `T=1 == stock`).

**GDN Grouped->Tiled reorder (`loadLoraPair`, constants from `Qwen4Exp.hpp`):**
only when `inDims == gdnValueHeads*gdnHeadDimension == 48*128 == 6144`; per row
`dstHead = (h%3)*16 + (h//3)`, keyHeads=16, hpk=3, headDim=128. Only
`linear_attn.out_proj.lora_a [16,6144]` qualifies; `self_attn.o_proj` does not.

**Schedule (validated from `LoopedQwen4Exp.hpp`, the contract for Slice C):**
- prelude `[0,16)` once (incl. PLE@1), core `[16,32)` T=4x, coda `[32,48)` once.
- `applications = 48 + (T-1)*16 = 96` (T=4); `weightLayer(app)` maps app->weight.
- `runsWorkspaceEntry`: in core, pass>0, coreIndex==0 (first layer of each pass).
- `savesMPrev`: in core, coreIndex==coreLayers-1, pass+1<T (last core layer,
  except the final pass).
- `runsLoopCd`/`savesCdRef`: `omega==0 => NEVER` (Flash-Next config). The
  contrastive exit is off here; the loop is gated-workspace + cross-pass mixers.

## Where each adapter term runs (RESOLVED from PR #921's application builder)

Source: `runtime/model/LoopedQwen4ExpTarget.cpp` `addPrefillLayer` /
`addPrefillExperts`, `runtime/model/LoopedQwen4Exp.cpp` `loadLayerLora`. Three
facts the notes previously got wrong, now pinned to that source:

- **The cross-pass mixer is per core *application*, not per pass start.**
  `runsWorkspaceEntry(app)` fires only at `coreIndex == 0`, but
  `usesCoreAdapter(app)` is true for **every** core application with `pass > 0`,
  and each of them runs `addHcCrossPassMixer(mixers[coreIndex],
  passes[pass-1].mixerGates[coreIndex])`. So a pass runs `coreLayers` mixers,
  one per layer, selected by `core_index`. The mixer result replaces the stream
  (`copyF32Rows(mixed, h.streams)`), which is why it is stream-level here and in
  `math.cross_pass_mixer`.
- **LoRA is per projection, never stream-level.** `addLoraSlice(pair, input,
  dst, dstStride, dstOffset)` adds `(input @ a^T) @ b_eff^T` into a *column
  slice of a projection output*: GDN `qkv`/`z`/`b`/`a` read `normalized` into the
  packed GDN projection at offsets `0`, `convDim`, `convDim+attnWidth`,
  `convDim+attnWidth+valueHeads`; `gdnOut` reads the GDN hidden into the output
  projection; attention `q`/`k`/`v` read `normalized` into the packed QKV and
  `attnO` reads the attention hidden into `o_proj`; `mlp.gate` is an **F32** LoRA
  on the routing scores (`addLoraSliceF32`, input `normalized`); the shared
  expert's `gate`/`up` read `normalized` and `down` reads the SwiGLU input. A
  layer carries the GDN family or the attention family (`hasGdnLora()` /
  `hasAttnLora()`), plus the MoE/shared-expert family.
- **Boundary saves run after the layer's final combine** (`addPrefillExperts`
  does `addRouted` -> shared expert -> `addCombine` -> `savesAnchor`/`savesMPrev`
  /`savesCdRef` -> `runsLoopCd`), and `loraForApplication` picks
  `passes[pass-1].coreLoras[coreIndex]` for a core application and
  `codaLoras[codaIndex]` for a coda application, else no LoRA.

`anchor`, `m_prev` and `m_ref` are `hc_count*hidden` wide (the 4-stream
residual), so oMLX's `hc_count*hidden_size` residual *is* the same tensor Splash
copies into `ls.anchor` / `ls.mPrev` / `ls.mRef`. That closes the earlier open
question about where the 4-stream state lives.

## Open assumptions (honest)

- Per-pass cache isolation (KV/GDN/QSA pending keys, 48->96) against streaming
  experts and the PLE table: the riskiest part, inside the vendored qwen4
  forward, not in the math. Requires a checkpoint to validate end to end.

## On/off toggle (opt-in, always switchable)

The loop is OFF by default; without the flag the stock qwen4 forward runs with
zero overhead and the adapter is never loaded. This follows the existing
pattern in `omlx/patches/inkling2/loopcd.py` (`if not getattr(settings,
"loopcd_enabled", False): return`). Contract:

- settings field `loop_adapter_enabled: bool = False` (global and per-model,
  modeled on `loopcd_enabled`), plus `loop_adapter_path` and
  `loop_passes`/`loop_omega`.
- The loop host (Slice C) checks the flag before any extra work: off => today's
  forward, bit-identical (T=1 == stock is the acceptance criterion).
- The math core (Slice A) is stateless and independent of the flag; the flag
  lives on the engine/settings layer (Slice D), so disabling never touches
  `math.py`.
- Guard: family `qwen4_exp` only; a path set without the flag, or a wrong
  family, ignores the adapter with a log line (never silently wrong output).
  The family check is `host.model_is_qwen4_exp`, the only reader of the shapes
  an mlx-vlm load carries, so the guard and the load path cannot disagree.
- A checkpoint whose staged LoRA does not fit the projection it lands in fails
  the load, naming both widths: `check_slot_widths` runs over every staged core
  and coda slot against the layer that will read it, before anything is installed.

## Execution in slices

Slice A - documented math core + parity test (BUILT).
  `omlx/patches/qwen4_loop/math.py`: pure mx functions for the formulas above.
  Deterministic unit tests against a bare numpy CPU reference, so parity is
  provable without a model or GPU. No existing code paths touched -> no
  regression. **Verified: 14/14 on Mac.**

Slice B1 - `loader.py`: `ckpt_final.json` parser (LoopConfig), stdlib
  safetensors-header reader, and the `b_eff` scale (alpha/rank). Grounded in
  the real HF config, tested without GPU. **Verified: 8/8 (with Slice A: 22/22)
  on Mac.**

Slice B2 - role-mapping + folds in `mapping.py`: header roles -> adapter
  structure (global workspace, per-core-step mixers, gated core LoRAs, ungated
  coda LoRAs, dflash ignored), the `b_eff` fold, gate composition and the GDN
  reorder ported from the PR source. Tests use synthetic fixtures following the
  real name convention. **Verified: 12/12 (with A+B1: 34/34) on Mac.**

Slice C - loop host in the qwen4 forward: a `layer_schedule()`-style visit
  list, per-pass isolated caches. Only after B. Checkpoint required.
  Done so far (checkpoint-free, on Mac): C1 schedule (27) + C2 materialize (5).
  Remaining C: the forward host itself (needs the vendored `Qwen4ExpTextModel`).

Slice D - settings/engine wiring: the `loop_adapter_enabled` flag (default off,
  loopcd pattern) + `loop_adapter_path`/passes/omega, family guard (qwen4_exp
  only), and the on/off contract test: off == stock forward bit-identical,
  on == adapter loaded. End-to-end parity vs a merged Splash build.

## Verification hierarchy

A pure-math parity (done) -> B loader round trip (done) + fold/reorder parity
(done, 34/34) -> C schedule parity + CPU-vs-GPU per-pass state identity +
end-to-end logit parity vs stock (T=1 == stock) -> D token parity vs a Splash
build on the same adapter.

## Sandbox constraint

This sandbox runs no Python (Apple `python3` fails on a blocked `libxcrun`).
Tests therefore run on the Mac (`pytest tests/test_qwen4_loop_*.py`). The math
is deterministic and constructively faithful to the Metal kernels.

## b_eff fold is per-application (CONFIRMED from `LoopedQwen4Exp.cpp`)

`loadLoopedQwen4ExpAdapter` builds `passes[pIdx].coreLoras[ci]` in a loop over
`p = 1 .. numPasses-1` with `pIdx = p - 1` and `remIdx = numPasses - 1 - p`
(`LoopedQwen4Exp.cpp:210-211`), and `loadLoraPair` folds
`rankScale *= 1 + pass_delta[clampSlot(pIdx)] + rem_delta[clampSlot(remIdx)]`.
So a core weight layer visited on pass `p` does carry a distinct effective B
matrix per pass -- up to T across the run -- and the gate is a *rank*-wide scale
on `lora_b`, not a stream-wide vector. Our `fold_b_eff` matches that fold
exactly, including `clampSlot` (`clamp_slot`).

Two consequences, both now settled:

- `rem_index = num_passes - 1 - pass_index` is **not an assumption any more**:
  the reference `p` is our 0-based `pass_index`, so `remIdx = T-1-pass_index`.
  `schedule.rem_index` implements it, and `mapping.clamp_slot` keeps an
  out-of-range row inside the stored delta height.
- MLX holds one shared weight tensor per weight layer across all its visits, so
  the host folds on demand per application (`CoreLoRA.b_eff(alpha, p, r)`)
  rather than materializing T copies. `materialize.py` stages raw `lora_b` +
  gate deltas for the gated core for exactly this; the ungated coda
  (`std::nullopt` pass/rem indices in the reference) is pre-folded.

## Forward host design (GROUNDED — read from the vendored forward, not assumed)

Source: `omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/`
`language.py` (a vendored copy of the same file your `site-packages` mlx_vlm
uses; the repo ships and patches this copy).

Hook site: `Qwen4ExpModel.__call__` at `language.py:4792`, layer loop at
`language.py:4836`:
`for index, (layer, layer_cache) in enumerate(zip(self.layers, cache))`. `layer_idx`
is baked into the layer (not an argument); the residual is `[B,L,hc_count*H]`;
`write`/`defer_write` defer each layer's tail residual write into the next
hyper-connection norm; `fa_mask`/`ssm_mask` are computed ONCE from
`cache[fa_idx]`/`cache[ssm_idx]`.

### THE core obstacle: caches mutate during the pass

QSA/GDN caches advance their offset/state as each layer runs. Re-running the
core span over the SAME `self.layers` with the SAME `cache` attends over an
already-advanced cache and is silently wrong. Splash runs each pass with
isolated state, so the host MUST isolate per pass. The cache contract exposes
every needed state through the `.state` getter/setter (`cache.py`: `KVCache`,
`QSAKVCache`, `QuantizedKVCache`, plus the batch variants). Plan:

1. Before the core loop, snapshot the per-pass boundary: save each
   `layer_cache.state` for the core layers once (this is the m_prev/stream
   boundary), and per pass RESTORE the boundary `.state` so each pass sees the
   same cache position the first pass did (mimics splash's per-pass isolation),
   and recompute `fa_mask`/`ssm_mask` from the restored `cache[fa_idx]` offset.
2. Apply the schedule from `schedule.py`: for `app in range(applications)`, run
   the weight layer `schedule.weight_layer(app)`; when
   `schedule.uses_core_adapter(app)` fold+add that layer's LoRA (`b_eff` per
   `schedule.pass_index(app)` + a to-be-pinned remaining index); on
   `runs_workspace_entry` / `saves_m_prev` / `runs_loop_cd` do the boundary math
   from `math.py`; coda LoRAs via `coda_index`.
3. T=1 (or `loop_adapter_enabled=False`): take the EXACT stock loop untouched —
   the on/off contract means off must be bit-identical, so the patch installs
   around the existing loop and only the enabled path calls the schedule.

### Still open (must confirm before the risky edit)

- Exact cache isolation cost: snapshotting `.state` for 16 core layers x T-1
  passes is cheap, but confirm no cache class has non-restorable derived state
  (the `.state` setters rebuild pooled indexers, so likely fine).
- The adapter load path: `LanguageModel.load_weights` is inherited from
  `Qwen3_5LanguageModel` in mlx_vlm (not vendored here) — confirm where to fold
  `build_adapter_weights` so the adapter tensors land without disturbing stock
  weight loading.

## Router LoRA width and the shared expert (RESOLVED from PR #921's MoE patch)

Source: `runtime/ops/MoE.cpp` `addRoutes`, `runtime/ops/MoE.hpp`
`addRouting`/`addRoutes`, `runtime/model/LoopedQwen4ExpTarget.cpp`
`addPrefillMoeRouting` / `addPrefillExperts`, `runtime/ops/LoopedQwen.cpp`
`addExtractSharedGate`.

- **The router LoRA is applied to the fp32 scores between the router projection
  and the select kernel.** `addRoutes` runs `addGgufFloat(... router, scores,
  rows, width, 0, Float32 ...)`, then `if (adjustScores) adjustScores(scores);`,
  then the `moe_route_select_f32` kernel. The callback slices `width =
  step.moe->shape().routerWidth()` columns at offset 0. So the delta is
  pre-softmax and it feeds top-k, the score renormalisation and the routed-
  expert weights.
- **oMLX has no pre-softmax hook.** `Qwen3_5MoeSparseMoeBlock.__call__` runs
  `gates = mx.softmax(self.gate(x), precise=True)` and only then selects.
  A projection-level wrapper would land the delta *after* the softmax, which is
  not the reference. The wrapper therefore replaces the whole MoE block call
  (`mlp.__call__`), not `mlp.gate`, so the delta is added to raw scores before
  the stock softmax and selection run on them.
- **`routerWidth()` is not recoverable from the PR, and no width is invented.**
  It is a `MoeShape` accessor outside the patch. Its two uses give bounds only:
  `addLoraSliceF32` asserts `dstOffset + outWidth <= dstStride`, so
  `routerWidth >= b_eff` rows for every shipped layer.
- **The shared expert is a separate routing slot, and it is the checkpoint that
  says where.** `addExtractSharedGate(graph, scratch.routingWeights,
  sharedGate, rows, ms.routesPerToken(), ms.expertsPerToken)` reads and zeroes
  `routingWeights[row*routesPerToken + expertsPerToken]`, so Splash's routing-
  weights row holds the shared expert at index `expertsPerToken`. The PR test
  uses a synthetic 11-wide row with slot 10 to prove the kernel; it is not a
  geometry fact.
- **oMLX selects the shared expert with a dedicated gate, so `mlp.gate` in this
  model has `num_experts` routed slots only.** `self.gate = nn.Linear(dim,
  num_experts)` plus a separate `shared_expert_gate = nn.Linear(dim, 1)` whose
  sigmoid scales `shared_expert(x)`. There is no shared slot inside `mlp.gate`
  to protect. The router slice width is therefore taken from the staged
  `lora_b` row count (the checkpoint), which is the only source that cannot be
  wrong, and it is bounds-checked against `mlp.gate.bias`-free output width.
  Nothing here zeroes or re-scales a shared slot, because there is none.
