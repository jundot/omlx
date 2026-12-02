# HANDOFF — Looped Qwen3.8 Flash-Next native adapter (for my next self)

Read this top-to-bottom before touching anything. It is me writing to me across
a harness swap. Everything marked PROVEN ran and passed on this Mac (the user's
`pytest`, and the harness reproduced it via escalated `arch -arm64 python3`).
Everything marked UNVERIFIED has not run yet. Do not claim UNVERIFIED things
work. The harness can now verify by itself -- read §2 before assuming you must
wait on the user.

## 1. What we are building
Port splash PR #921's "Looped Qwen3.8 Flash-Next" (`qwen4_exp`) recurrent-depth
LoRA adapter to run NATIVELY in oMLX (MLX, Python) — no Splash C++ process. The
adapter runs the 48-layer qwen4 forward with a *repeating core span* [core_start,
core_end) over T passes, plus a global workspace-entry, a cross-pass mixer per
core step, gated per-pass core LoRAs, and ungated coda LoRAs on the tail layers.
Authoritative source is splash PR #921 source, read earlier this effort and
summarised in `loopedSplash.md` (kernel-by-kernel map, rules). `loopedSplash.md`
is the running design log — read it too.

## 2. Hard environment facts (verified 2026-12-02; the old version of this
section was wrong for this harness and cost a session of confusion)

**The single root cause of every "python is broken" symptom: this tool harness
runs commands in an x86_64 context on Apple Silicon.** Everything below follows
from that one fact.

- This harness runs **on the user's Mac itself** (`MacBook-Pro-4`, Apple M1 Max),
  NOT on a repo mirror. The repo path is real and git works normally through the
  shell (`git log --oneline`, `git diff --stat`, `git status` all fine — the
  earlier "git tool rejects global options" note is obsolete here).
- **Every command this harness starts runs as an x86_64 process.** Measured, not
  guessed: `python3 -c platform.machine()` -> `x86_64`; `arch -arm64 ...` ->
  `arm64`; and `/bin/zsh -lc` (a login shell, so it reads the user's dotfiles)
  -> `x86_64` too. All three python candidates are fat binaries (x86_64 + arm64),
  and `/usr/bin/python3` is x86_64 + arm64e. So the binary is not at fault and
  neither are the user's dotfiles: the x86_64 preference is **inherited from the
  harness process tree**. This is why the smoke test failed in the user's pasted
  shell output as well -- that shell was started by the harness, not by Terminal.
- Consequence: `import mlx.core` fails with *"incompatible architecture (have
  'arm64', need 'x86_64')"*, and importing `omlx.admin.routes` fails the same way
  on `pydantic_core/_pydantic_core...so`, which `lipo` reports as **arm64-only**.
  **Fix: prefix every python/pytest command with `arch -arm64`.**
- `mlx` still fails even under `arch -arm64` **inside** the tool sandbox, with
  *"No Metal device available"*. That message is misleading: there is no
  architecture problem at that point, the sandbox simply has no GPU access.
  It is intermittent (one identical command succeeded, five retries failed).
  **Fix: request escalation for anything that imports mlx** — including
  `pytest`, because `tests/conftest.py` imports `mlx.core` at module level.
  Escalated commands are auto-reviewed, not manually gated.
- **Do not import the same module twice in one escalated `python3 -c`** (e.g.
  `import mlx.core` then `import omlx.something`). That aborts the process with
  `Critical nanobind error: refusing to add duplicate key "cpu" to enumeration
  "mlx.core.DeviceType"`. This is a harness artefact, not a code bug. One import
  graph per process.
- Metal is reachable when escalated: confirmed `mx.default_device() ==
  Device(gpu, 0)` and CPU compute works (`mx.sum` -> 6.0). So GPU-independence of
  the loop tests is genuine, and the GPU forward phase is feasible here.
- **Two real environment defects (they block the whole admin import surface,
  not just our feature).** Verified to predate our branch: extracting
  `omlx/admin` at `4fef7506` and importing it fails identically.
  1. `itsdangerous` is **declared** in `pyproject.toml` (`itsdangerous>=2.0`)
     but is not installed in the Python 3.14 site-packages.
  2. `mlx` installed is **0.32.3**, while `pyproject.toml` pins
     **`mlx==0.32.5`**. 0.32.3 has no `mx.config`, so
     `omlx/engine_core.py:64` (`mx.config.update("MLX_SDPA_PAD_HEAD_DIM", 1)`)
     raises `AttributeError: module 'mlx.core' has no attribute 'config'`.
  Both look like a partially completed `mlx` upgrade that also dropped
  `itsdangerous` -- that is an inference from the versions, not something I
  confirmed. `make dev-no-kernels` is the documented repair path (`$(PYTHON) -m
  pip install -e . --group dev`) and should fix both, but it was not run here. Until repaired,
  `import omlx.admin.routes` and `import omlx.engine_core` cannot succeed, so
  **the import smoke test cannot pass no matter what Slice D does** — treat a
  failure there as environmental, and confirm against `4fef7506` before ever
  blaming the diff.

## 3. What is PROVEN and committed (all green on the Mac)
Branch tip `4fef7506`. Slices A–C3, each committed, full suite **78/78** last run:
- `e0168432` Slice A  `omlx/patches/qwen4_loop/math.py` — MLX kernels (workspace
  entry, cross-pass mixer, loop_cd, lora_slice_add, swiglu, extract_shared_gate,
  scaled_add), tested vs an independent numpy reference. 14 tests.
- `b6a9ec50` Slice B1 `loader.py` — `ckpt_final.json`->`LoopConfig` (validated,
  raises on bad fields) + stdlib safetensors HEADER reader (no weights). 8 tests.
- `2b08fd1b` Slice B2 `mapping.py` — header->role classification (`classify_header`,
  `AdapterSpec.has_all` RAISES on any missing required tensor), `fold_b_eff`
  (b_eff = lora_b * alpha/rank * (1+pass_delta+rem_delta), gated; ungated coda),
  `gate_eff`, GDN Grouped->Tiled reorder (`gdn_tiled_reorder`, only for 6144-wide
  `linear_attn.out_proj.lora_a`). 12 tests.
- `abaf56bd`+`7970112d` Slice C1 `schedule.py` — `LoopSchedule`: application map
  (Flash-Next core 16..32 T=4 -> **96 applications**), `valid()` (passes 1..8, PLE
  in prelude, core aligned to full-attn period 4), `weight_layer`, `pass_index`,
  `saves_anchor`/`runs_workspace_entry`/`saves_m_prev`/`runs_loop_cd`/`saves_cd_ref`/
  `coda_index`, `rem_index` (= max(0, T-1-pass), pinned contract — the .cpp is
  gone, comment says so), `visit(app)`/`plan()` -> frozen `Visit`. T=1 == stock 48. 33 tests.
- `2aeedcd4` Slice C2 `materialize.py` — `build_adapter_weights(source, config)`:
  {name:array} OR safetensors path -> role tensors (workspace, per-core-step mixers,
  gated core LoRA pairs staged with reordered lora_a + raw lora_b + gate deltas,
  ungated coda pre-folded). `load_adapter_weights(ckpt_dir)`. Pure numpy. 5 tests.
- `4fef7506` Slice C3 `host.py` — `RecurrentState` + `run_plan(h, schedule,
  run_layer, ...)`: threads the stream through the plan, applies workspace_entry
  / anchor / m_prev / cd_ref / loop_cd at the marked visits. `run_layer` is a
  callback (stub in tests, real decoder later). CPU-MLX testable. **A test caught
  a real ordering bug** (anchor captured before run_layer => layer 14 not 15);
  fix = all boundary saves run AFTER run_layer, workspace_entry stays before. 6 tests.

## 4. Slice D — settings/engine wiring: WRITTEN, NOW VERIFIED (see 4b)
Slice D mirrors the existing `loopcd` on/off pattern exactly. `git status` shows:
```
M loopedSplash.md
M omlx/admin/benchmark.py        # "Loop Adapter" flag + upload field
M omlx/admin/routes.py           # admin fields + family guard qwen4_exp (mirror inkling2_loop)
M omlx/engine_pool.py            # runtime signature (load rebuilds on change)
M omlx/model_profiles.py         # profile propagation list
M omlx/model_settings.py         # loop_adapter_enabled=False, loop_adapter_path=None
M omlx/patches/qwen4_loop/host.py# apply_qwen4_loop_adapter + resolve_loop_adapter_request + model_is_qwen4_exp
M omlx/utils/model_loading.py    # apply_qwen4_loop_adapter(model, settings) next to apply_loopcd
?? tests/test_qwen4_loop_wiring.py  # 9 new tests (resolver + family detection + defaults)
```

**`apply_qwen4_loop_adapter` deliberately does NOT divert the forward.** When
enabled it loads + validates the adapter (`build_adapter_weights` +
`LoopSchedule.valid()`) and logs `... forward wiring pending, running stock
forward`, but the forward stays bit-identical stock. So enabling on a real
checkpoint is currently SAFE (output unchanged), and proves the load pipeline.

### 4b. Verification result, 2026-12-02 — the gate PASSED, Slice D is still uncommitted
The user ran the suite and the harness reproduced it independently:

```
$ pytest tests/test_qwen4_loop_{host,wiring,schedule,materialize,mapping,loader,math}.py -q
87 passed, 2 warnings in 1.21s
```

`78 + 9 == 87` matches, so Slice D adds no regression and all 9 wiring tests are
green. Confirmed independently: `model_settings` defaults are `False`/`None`,
`routes.py` guards `loop_adapter_enabled` on `entry.config_model_type ==
"qwen4_exp"`, `engine_pool` only extends the runtime signature when the flag is
active, `loopedSplash.md` is documentation-only (+51/-0). The wiring is
therefore safe to commit and, because the flag defaults off, safe on any model.

**The import smoke test did NOT pass, and it is not a Slice D failure.** Two
environment defects from §2 (`itsdangerous` missing, `mlx` 0.32.3 vs the pinned
0.32.5 and its absent `mx.config`) break `omlx.admin.*` and `omlx.engine_core`
for every commit, ours included. `apply_qwen4_loop_adapter` is only reached at
model-load time, so its absence from that failing import chain is guaranteed —
and `4fef7506` fails the same command. What we *did* verify, escalated, with no stubs and a single import graph, is the
part Slice D actually changed:

```
$ arch -arm64 python3 -c "import mlx.core; import omlx.utils.model_loading as ml; \
    print(hasattr(ml, 'apply_qwen4_loop_adapter'))"
model_loading OK; wired: True
```

So the new top-level import in `model_loading.py` is clean. **Remaining action:
run `make dev-no-kernels` to repair the environment, re-run the smoke test to
close the last gap, then commit Slice D as one commit.** Do not report the smoke
test as green until it actually prints `imports OK False None`.

## 5. Discipline I have kept and must keep
- Never claim green/works unless the user's pytest said so. Report failures verbatim.
- Test discipline: when a test fails after a change, FIRST suspect my code, not the
  test (the anchor bug proved the test was right). Only change a test if it is
  objectively wrong (the earlier coda `pair.lora_b` AttributeError was a genuine
  test bug — the design keeps only `b_eff` — fixed the assertion, not the design).
- Minimal diff, follow existing patterns (that is why Slice D mirrors `loopcd`).
- No speculative fixes; the `rem_index = T-1-pass` choice is the ONE pinned
  assumption (commented in schedule.py, flagged in loopedSplash.md as "must
  verify vs LoopedQwen4Exp.cpp"; the .cpp is no longer retrievable).
- BDD-ish: tests describe behaviour via public results (state.anchor value), not
  internals. Docstrings Given/When/Then style. Comments + prose in Dutch to the
  user; code/technical terms in English.
- Final user-facing prose in natural Dutch.

## 6. Grounded forward facts (read from the vendored copy — NOT assumed)
Vendored and readable in the repo:
`omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py`
(this is the copy oMLX patches; the user's `site-packages` mlx_vlm is the same).
- Hook site: `Qwen4ExpModel.__call__` around line 4792, layer loop line ~4836:
  `for index, (layer, layer_cache) in enumerate(zip(self.layers, cache))`.
  `layer_idx` is baked into each `Qwen4ExpDecoderLayer` (not an argument).
  Decoder `__call__(hidden_states, input_ids, mask, cache, position_ids, gdn_sink,
  target_verify, write, defer_write)`. Residual is `[B,L,hc_count*hidden]`.
  `write`/`defer_write` defer each layer's tail residual write into the next
  hyper-connection norm. `fa_mask`/`ssm_mask` computed ONCE from
  `cache[fa_idx]`/`cache[ssm_idx]`. A second decode-style loop exists in
  `Qwen4ExpMTPModule` (ignore for now). `LanguageModel(Qwen3_5LanguageModel)`
  at ~5027; `load_weights` is inherited from mlx_vlm (NOT vendored) — the adapter
  load-path fold point still needs confirming.
- **THE core obstacle (the reason the forward wiring is GPU work, not done):**
  QSA/GDN caches MUTATE their offset/state during the layer loop. Re-running the
  core span over the SAME `self.layers` with the SAME `cache` attends over an
  already-advanced cache = silently wrong. Splash isolates state per pass. Host
  plan: snapshot each core `layer_cache.state` once at the boundary, RESTORE it
  per pass (cache `.state` getter/setter exists for KVCache/QSAKVCache/
  QuantizedKVCache + batch variants in `cache.py`), recompute fa/ssm masks from
  the restored offset. Cost is cheap but must be verified on the GPU.
- Family detection as oMLX sees it: `model.language_model.args.model_type ==
  "qwen4_exp"` (see `model_is_qwen4_exp` in host.py). Compat patch keys on the
  same in `mlx_vlm_qwen4_exp_compat/__init__.py`.

## 7. The path after Slice D is green (the GPU phase, on the Mac Studio, other port)
Two acceptance checks to run with the user on the Studio first (both safe now):
1. OFF == stock bit-identical (no regressions). 2. ON == adapter loads + logs,
output still stock (load pipeline works, forward not yet diverted). Then:
- Implement the forward diversion: `apply_qwen4_loop_patch` (real) monkeypatches
  `Qwen4ExpModel.__call__`; when `model._omlx_loop_adapter` is set, replace the
  single loop with `run_plan(schedule, run_layer=..., workspace=..., mixers=...)`
  where `run_layer` calls the real decoder per `visit.weight_layer`. Per-pass
  cache isolation per §6. Fold per-application `b_eff` (strategy A: fold on demand
  inside the loop via `CoreLoRA.b_eff(alpha, pass, rem)`; see loopedSplash.md
  "b_eff per-application" — the shared-weight-tensor issue). Wire cross_pass_mixer
  (math exists in math.py, sequenced once the .cpp order is pinned — was not
  verifiable, left to GPU host).
- Acceptance: T=1 == stock logit-identical; T=4 logit parity vs a merged Splash
  build on the same `ckpt_final.safetensors`.
- Real checkpoint: the user has `ckpt_final.safetensors` (~15GB, 863 adapter
  tensors) somewhere on their machine — NOT in my sandbox. Config: core 16..32,
  T=4, loop_cd_omega=0 (so loop_cd NEVER runs), coda_lora_layers=8, lora_rank 16
  alpha 32 (b_eff scale 2.0). `materialize.py` + `loader.py` are already pinned to
  its key convention (see loopedSplash.md header table).

## 8. Where the real reference lived
splash PR #921 (`LoopedQwen4Exp.cpp/.hpp`, `looped_qwen.metal`, `LoopedQwen.h/.cpp`).
Already ported from; the rules are in `loopedSplash.md`. Do NOT re-fetch hoping
for the .cpp — it was not retrievable; `rem_index` is the pinned stand-in.

## 9. One-line status right now
Offline load pipeline + schedule + host core + settings wiring are done and all
**87/87 are PROVEN on the Mac** (the old "Slice D ~87 but UNVERIFIED" line is
superseded — §4b has the run). Slice D is still **uncommitted**, waiting on one
environment repair (`make dev-no-kernels`: mlx 0.32.3 -> the pinned 0.32.5, and
the missing `itsdangerous`) so the admin import smoke test can actually run.
Commit Slice D after that, then the forward diversion is the remaining
GPU-bound work.
