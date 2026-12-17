# Test layout

Server tests live in `tests/` and must not depend on `apps/`: after the full run, CI deletes `apps/`, collects the server tests again, and starts `omlx serve` to check the API-only fallback. Web UI tests live in `apps/omlx-web/tests/` and the macOS app's Python tests in `apps/omlx-mac/Tests/python/`. A plain `pytest` runs all three through `testpaths`.

Run `node --test` from `apps/omlx-web/tests/` to discover the standalone dashboard script tests. `test_admin_network_auth_ui.py` runs `network_auth_ui_runner.cjs` with backend-generated cases on stdin.

# Qwen3.5 text-only checkpoint tests

Run `python -m pytest -q tests/test_oq.py -k Qwen35TextCheckpoint` to check
loading, oQe calibration, and sensitivity proxies for text-only Qwen3.5
checkpoints. Small local dense and MoE models, with and without an MTP head,
cover the Hugging Face `_text` names and the existing mlx-lm name, including
strict loading of quantized output.
No model download is required.

# oQh tests

Run `python -m pytest -q tests/test_oqh.py` after `make kernels` to check the oQh format. It compares the GEMV, gather GEMV and stock-path matmuls with the dequantized weight at every width, the paired gate | up GEMVs with two single calls, the norm (bit for bit with MLX `rms_norm`) and activation kernels with their references, the memo that lives only as long as its input, the quantizer against plain rounding, the TP-sized blocks of row-parallel linears, and the planner keeping the affine size while it raises the narrowest tensors first. Tiny dense and MoE Qwen3.5 checkpoints check that the load hook builds oQh modules with norm fusion, that prefill, decode and direct submodule calls match a dequantized float twin, and that MTP verify rows match one-token decode. Tiny Qwen3.8-Flash-Next, GLM-5.3 and DeepSeek V4.1 checkpoints check the experts-only exports, the GLM fused decode kernels on oQh experts, and the tensor-parallel split of row scales and signs; `test_deepseek_v41_fused_decode.py` runs its fused-decode cases with oQh routed experts too. The kernel cases skip when the oQh extension is not built. `tests/test_oq.py -k looped_oqh` builds oQh from a tiny looped Inkling 2 source: each layer is encoded once, from the inputs of all its passes, and its experts load as trellis modules close to the source. The Splash refusal of oQh checkpoints is in `test_splash_engine.py`; `test_prefill_helper.py` checks that oQh models keep their helper adapter and that a CUDA helper must list the model's oQh format version for its family. No model download is required.

# LFM3-Omni oQ tests

Run `python -m pytest -q tests/test_oq.py -k 'Lfm3OmniSanitize or lfm3_omni_copies_codec'` to check that oQ writes LFM3-Omni weights under the names mlx-vlm loads (eager sanitize and streaming discovery), keeps the speech modules in floating point, copies the speech codec, and walks the conv layers with the native mask. They use a small config and need no model download.

# Qwen3-ASR audio quantization tests

Run `python -m pytest -q tests/test_audio_stt.py -k Qwen3ASRAudioQuantization` to check Qwen3-ASR audio quantization through the STT loader. Small local checkpoints cover mixed 4-bit text and 8-bit audio weights and floating-point audio layers. No model download is required.

# Cluster test filesystem isolation

The autouse `cluster_home` fixture gives each test a temporary directory for cluster interpreter shims and SSH files. It preserves explicit shim `home` arguments and leaves `HOME` unchanged so model discovery paths still work. The shim unit tests import the original function directly and provide their own temporary paths or patch `HOME` to verify the real default-path behavior.

The audio model-list smoke test checks that app startup publishes its shim inside the isolated directory.

# macOS readability theme tests

Run `xcodebuild -project apps/omlx-mac/oMLX.xcodeproj -scheme oMLX -destination 'platform=macOS' -only-testing:oMLXTests/ThemeTests test` to check theme colors. The readability case renders a probe through `.omlxThemed()` with isolated saved preferences, checking disabled and enabled colors in light and dark appearances. It covers the shared theme path used by popovers, not app relaunch or full-screen layout.

# macOS server restart health tests

Run `python -m pytest -q apps/omlx-mac/Tests/python/test_server_process_health.py` on macOS with the Xcode Command Line Tools to check `ServerProcess` restart health. It compiles the production `ServerProcess.swift` with stubbed app dependencies and short-lived `/bin/sleep` children, so no app, Python server or model is needed.

# Text-only VLM loading tests

Run `python -m pytest -q tests/test_vlm_vision_fallback.py` to check strict loading and logits with a small quantized DiffusionGemma checkpoint, unchanged loaders for unreadable shards or retained vision, and patch restoration after loading errors. No model download is required.

# Test timing

CI runs all default tests on Python 3.11 for PRs and pushes to `main`. A daily scheduled run, which can also be started manually, covers Python 3.11, 3.12, and 3.13. Each run reports the 50 slowest phases and uploads `test-results.xml` as `test-results-py<version>`. Use `python -m pytest --durations=50 --junitxml=test-results.xml` to collect the same timing data locally. Compare runner queue time separately from test execution.

The automatic Qwen FP16/BF16 decode route has numerical, cache-state and
fallback tests in `tests/test_qwen35_fp16_decode.py`. Run it with
`tests/test_qwen35_gdn_prework.py` to check that the BF16 and FP16 Qwen4 fused
GDN routes match the stock arithmetic and the speculative routes remain intact.

# First-token burst release

Run `python -m pytest -q tests/test_engine_core.py tests/test_output_collector.py`
to check first-chunk delivery across the executor boundary, late admission,
multi-token chunks, output ordering, later burst limits and request cancellation.
Burst decode releases each request's first generated chunk before continuing
with the configured burst policy. This adds one executor hand-off per request;
it does not shorten prefill or bypass parser, stop-string or stream-interval
buffering. Subsequent chunks still follow the selected Burst Decode setting.

For a real-server comparison, use the same model, prompt, output length and
cache state on main and the branch. Measure client-observed first content and
complete-response time separately from producer-side token timestamps, with
balanced (0.1 s) and aggressive (0.2 s) burst settings. Include short replies,
long replies, a second request admitted during decode, and disconnect/recovery.
Report any custom budgets separately from the stock modes.

Cluster process-group tests use the `mock_cluster_ssh` fixture; remote teardown and serve-marker tests retain their own transport assertions. Mock-model engine tests skip explicit GC, while `test_engine_teardown.py` and `test_per_engine_threads.py` retain teardown and reclamation coverage. GLM5 execution tests reuse the eight-layer KDA/DSA fixture with dense and MoE layers; checkpoint-key tests retain the 45-layer configuration. The SDPA memory test retains the 8K/32K length ratio, head dimension 256, and 6:1 GQA ratio with fewer heads. DeepSeek V4.1 direct and converted engine checks run sequentially in one isolated subprocess with separate checkpoint directories.

# Cache cleanup logging tests

Run `python -m pytest -q tests/test_vision_feature_cache.py tests/test_paged_ssd_cache.py -k "cleanup_unlink_failure or corrupt_block_cleanup_logging"` to check failed-delete warnings and cache cleanup state. These cases use the existing cache fixtures to close writer threads.

# Cache-preserving engine teardown tests

Run `python -m pytest -q tests/test_engine_teardown.py tests/test_engine_core.py tests/test_scheduler.py tests/test_paged_ssd_cache.py tests/test_hot_cache.py tests/test_engine_pool.py tests/test_batched_engine.py tests/test_vlm_engine.py` to check the 60-second teardown budget and one progress-gated extension to 120 seconds. Clock tests cover the deadlines; a short-budget subprocess exercises the fatal exit. Real writer-thread cases verify primary/draft flushes and in-flight prefix stores survive a saturated queue and can be reused after reload. Async cases cover event-loop responsiveness, cancellation, and leases during another model's unload.

# Claude launcher tests

Run `python -m pytest -q tests/test_cli.py tests/test_integrations.py` to check model selection, saved tier precedence, and the final Claude Code environment. Mixed-context cases verify that the selected initial model is passed through `ANTHROPIC_MODEL` and that the process-wide context and auto-compact limits use the smallest known context window across the initial model and configured tiers. Larger models consequently compact at that shared limit; models without reported limits cannot contribute a limit.

# ModernBERT embedding tests

Run `python -m pytest -q tests/test_modernbert_attention.py tests/test_embedding.py tests/test_mlx_embeddings_compat.py` to check finite padded attention, single-input equivalence, local-window masking, and embedding integration. The attention regression covers fp16, bf16, and fp32 at lengths around the affected SDPA tile boundaries.

# Transformers engine tests

Run `python -m pytest -q tests/test_transformers_engine.py` for models served by Transformers on PyTorch MPS. Tiny random XLM-RoBERTa and Qwen3 checkpoints written to a temporary folder check that embeddings, token counts and rerank scores match the MLX engine on the same checkpoint. A tiny random Qwen3.5 GDN checkpoint generates from a 2,100-token prompt four times, twice in each of two engine lifetimes on one SSD cache folder: the repeats and the restart must reuse 2,099 cached tokens and produce the same greedy tokens as the first run. A tiny random Qwen3.5 vision checkpoint must give Transformers' own greedy tokens for an image that crosses a cache block boundary, and a different image of the same size must reuse no cached tokens. These cases skip when PyTorch with MPS is missing. Another case checks that top-p, top-k, min-p and the repetition penalty keep the tokens the MLX sampler keeps. More cases check that language, embedding and reranker models accept the engine setting while MLX-quantized checkpoints, Mamba1 families, folders without weight files and other model types do not, that a load without PyTorch or with the engine switched off fails with the reason instead of running on MLX, and that the switch turns on only with the PyTorch runtime and turns off when the runtime is removed. No model download is required.

Run `python -m pytest -q tests/test_torch_runtime.py` for the downloadable PyTorch runtime and the latest-transformers option. Fake wheels and a fake PyPI index served from `file://` URLs check that every PyTorch wheel is unpacked and the runtime removed again, that a checksum mismatch leaves nothing in the runtimes folder, and that activation appends the folder to `sys.path` once and stays off when another PyTorch is importable. For transformers they check that only requirements the running environment does not satisfy are downloaded, that a checksum mismatch or a failing import check leaves nothing and keeps the option from turning on, that the download goes in front of `sys.path` and PyTorch after it, that a start that did not finish switches the option off with a startup notice, and that SIGTERM or SIGINT before the server is ready does not count as a failed start. Nothing is downloaded.

Run `python -m pytest -q tests/test_transformers_cache.py` for the prefix-cache adapter of the Transformers engine. Tiny random bf16 models built from configs (Qwen3.5 GDN, Gemma 3 sliding window, DeepSeek V3 MLA, LFM2 conv) store their cache through the real BlockAwarePrefixCache and SSD manager, restart the manager, restore at a partial and a full hit, and must resume prefill with bit-identical logits. The canary must pass on the same models and report a dropped recurrent state, and Mamba1 models must be refused. The cases skip when PyTorch is missing. No model download is required. The same restore covers GLM MoE DSA indexer and shared layers, Qwen4-Exp QSA and PLE states, Zamba2 and Inkling 2 hybrid layers, MiniMax M3 sparse layers and MiniMax lightning attention, whose tiny models re-draw all-zero weights so that a dropped state changes the logits.

# GGUF model tests

Run `python -m pytest -q tests/test_model_discovery.py tests/test_splash_engine.py tests/test_hf_downloader.py -k "gguf or Gguf or nvfp4 or FileSelection or splash_package"` for GGUF models, Splash's checkpoint checks and file-selection downloads. The `write_gguf` fixture in `tests/conftest.py` writes a GGUF header with given metadata, so discovery, the generated model folder and its derived tokenizer, Splash's checks, and per-file deletion run without a model download.

Run `python -m pytest -q tests/test_splash_engine.py -k "122b or flint or pruned"` for the families Splash 1.4.1 adds and pruned MoE GGUFs.

Run `python -m pytest -q tests/test_splash_engine.py -k TestDiskCache` and `node --test apps/omlx-web/tests/ssd_cache_clear_ui.test.cjs` for Splash SSD-cache deletion. These cover idle unload before deletion, busy requests, native file locks, symlink targets, sparse-file disk usage, and cache left by unloaded models. The lock file stays in place so another Splash process cannot bypass it while cache data is being removed.

# Decision model tests

Run `python -m pytest -q tests/test_systemone.py` to check the `/v1/systemone` decision models. Clef cases cover the prompt layout and question/option spans, state truncation, answer formatting, the joint head parameter names against the released checkpoint layout, and one logit per option for each question. OpenJev cases cover the text and screenshot prompt layouts, image sources, the two-stage readout for more than 52 options, and the calibration and confidence formulas. Decision 3.0 (d3) cases cover the release prompt text, question validation, answer formatting and confidence, 3D RoPE positions for image and video prompts, video frame sampling and timestamps, and media placeholder expansion. LiquidAI d1 cases check that the layer-step forward on a tiny random LFM3-VL d1 model matches mlx-vlm's set-attention forward, and that media instructions and videos are rejected. A tiny random Qwen3.5 backbone checks that chunked prefill matches a single pass, that a copied prefix cache gives the same readout as a full prefill, and that the d3 layer-step encode matches the model's own forward without a causal mask. Base-model checkpoints are covered too: a non-periodic `layer_types` schedule, a missing LM head, and `language_model.*` / `visual.*` weight names that sanitize once. Detection, pool dispatch, the endpoint and the oQ head and readout passthrough are tested in `test_model_discovery.py`, `test_engine_pool.py`, `integration/test_server_endpoints.py` and `test_oq.py`. No model download is required.

# QSA reservation tests

Run `python -m pytest -q tests/test_qwen4_qsa_reserved_capacity.py` to check QSA capacity reservations.

The integration tests cover restored-prefix lengths with boundary snapshots enabled and disabled, the first allocation after cache restoration, and prefill/decode output equivalence using a small Qwen4 model.

Related regression suites are `test_qwen4_qsa_incremental_cache.py`, `test_qwen4_qsa_decode_gather.py`, and `test_prefill_oom_graceful.py`.

# Qwen4 verify attention row tests

Run `python -m pytest -q tests/test_qwen4_verify_attention_rows.py` to check that row-exact Lightning MTP verify windows through Qwen4 attention give every row the bits of the serial one-row decode step and leave the same KV and QSA indexer state. The tests build one attention layer at the real Flash-Next shapes with synthetic 6-bit weights. Masked-arm windows (past the 2,048-token QSA budget, rank-three positions) cover 2 to 16 rows at 2,060 and 16,382 cached tokens and compare each row's FP32 block scores and token mask; a rollback case accepts one draft and decodes on. Dense windows below the budget include rows on both sides of MLX's one-pass/two-pass vector SDPA switch at 1,024 keys.

`test_mlx_vlm_qwen4_exp_compat.py::test_qwen4_mtp_one_row_step_is_the_serial_decode_step` checks that a one-row Lightning MTP window (the activation step and depth-0 cycles) runs the serial decode step: equal logits and cache state, no speculative transaction, and a following verify window that rolls back as usual.

# Prefill memory accounting tests

Run `python -m pytest -q tests/test_scheduler_prefill_eviction_progress.py` to check usage after prefill pauses. Cold and warm requests retain token progress across repeated pauses, report only restored prefix tokens as cached, and include locally computed tokens in prompt throughput.

`python -m pytest -q tests/test_engine_preflight.py` checks route admission after eviction or reclaim. Both batched wrappers must refresh their cached MLX sample on the owning executor, including when the pool reports that no action was necessary. Controlled memory readings cover newly available headroom, insufficient headroom, and requests that already fit without executor work.

Run `python -m pytest -q tests/test_prefill_transient_tracker.py tests/test_prefill_oom_graceful.py` to check retained versus reclaimed overhead, configured chunk sizes, and abort-cap enforcement. The loop tests run a small initialized MLX model with controlled footprint readings through external and chunked prefill; they do not load a checkpoint.

# Prefix cache completion tests

Run `python -m pytest -q tests/test_scheduler.py tests/test_scheduler_boundary_completion.py tests/test_prefix_cache_gdn_split.py` to check cache-freshness admission and completed boundary recovery. The completion tests use a small initialized Qwen3.5 hybrid model and the real BatchGenerator, then compare restored-prefix logits with a fresh forward pass. They cover embedded snapshots, GDN sidecars, exact SpecPrefill static-prefix sidecars, off-boundary completion, and unknown or inconsistent cache positions.

# Prefix cache serving statistics

Run `python -m pytest -q tests/test_prefix_cache_restore_stats.py tests/test_cache_observability.py tests/test_runtime_cache_observability.py` to check serving cache hit rates and saved-token counters. Serving lookups count only KV retained after reconstruction, prefix/kickoff guards, scheduling validation and sparse-prefill fallback. A stale index match with no restored KV is a miss; a partial restore counts only its reusable tokens. Deferred admissions count once, and memory requeues do not count the same external request again. These tests use real paged metadata, hot-cache tensor storage and KV/ArraysCache reconstruction with small arrays, without a model download.

# Batch KV capacity tests

Run `python -m pytest -q tests/test_vlm_batch_kv_capacity.py` after changing `omlx/patches/vlm_batch_kv_capacity.py` or bumping the mlx-lm or mlx-vlm pin. The tests load the installed, unpatched cache module next to the patched one and compare cache state and attention output bit for bit through random appends, trims, rollbacks, merges, joins, filters and restores. They cover the mlx-vlm class, the mlx-lm class that prefix restore builds, and a batch that mixes both.

# Cluster join recovery tests

Run `python -m pytest -q tests/test_cluster_pairing_session.py tests/test_cluster_pairing.py tests/test_cluster_ui_integration.py apps/omlx-web/tests/ui/test_cluster_wizard.py` to check joining, cancellation, and approval. Session tests recreate a manager with the same base path to verify that the original code and cancellation proof survive a restart. They also cover offline cancellation, switching peers while cleanup is pending, rejected requests versus lost responses, and storage failures. Wizard tests check that delayed responses cannot restore a cancelled join and that pending cleanup leaves new pairing controls available.

For a two-Mac smoke test, start isolated servers with separate base paths. Request a join, restart only the joining server, then cancel and retry; the coordinator must remove the original pending request. Repeat with the coordinator offline: cancellation must return `state: idle` with `cleanup_pending: true`, and joining a different reachable Mac must work. Restore the coordinator and poll the join endpoint to verify cleanup. Keep existing approval/cancel race and token-ownership tests in the run; never relax the coordinator's token check to make a stale request disappear.

# Hy4 offline tests

Run `python -m pytest -q tests/test_hy_v4.py` for Hy4 and Hy4-flash. Tiny random models with no checkpoint download check incremental decode against the full forward, left-padded batch rows against single runs, the FP8 sanitize path, the tool parser and the thinking switches. DFly2 cases roll every cache back to the accepted prefix, reproduce greedy decoding with MTP on, and draft for two concurrent requests. Exact verify cases compare each verify row bit for bit with one-row decode, for plain and one-row batch caches and after a partial accept. Calibration cases check that the oQ layer walk and the streamed walk match the native forward. The vision cases compare the tower, the projector and the image processor with recorded transformers outputs, and follow image placeholders through M-RoPE positions, chunked prefill, decode and the DFly2 anchor. The NAX case runs only on an M5 GPU and compares the NAX sparse MLA, indexer and attention paths with their references.

`tests/test_oqh.py::test_hy_v4_experts_round_trip` checks oQh exports of both models against their dequantized twins.

# Cluster mesh coordinator tests

Run `python -m pytest -q tests/test_jaccl_side_channel.py tests/test_cluster_routes.py tests/test_cluster_performance.py` to check how each Mac of a cabled mesh reaches rank zero. The bootstrap tests announce 192.0.2.1, which no rank can reach, and send rank two to a second local IPv4 address: 127.0.0.2 on Linux, the default-route address on macOS. Without one they skip. On macOS they skip the in-process transport, because macOS bootstraps through the system Python sidecar. No test crosses a cable, so check a change to this path on three Macs cabled as a mesh, each cable on its own subnet, with the performance probe and a model launch.

# DeepSeek V4.1 offline tests

CED scheduler prefill, short suffix positions, full-logit scoring, DSpark
continuity, and CED/full prefill SSD blocks that never hit across modes but share one SSD budget: `python -m pytest tests/test_deepseek_v41_ced.py tests/test_deepseek_v41_ssd.py -q`.
Replay is approximate; cache restoration is compared with the same chunk boundaries.

Run `python -m pytest -q tests/test_deepseek_v41.py` for the text/vision port. Synthetic weights and small recorded official outputs cover prefill/decode, DSpark, Engram and vision numerics without a checkpoint download or vendored reference implementation. See `tests/fixtures/deepseek_v41_expected.md` for provenance and reference corrections. PyTorch is optional for the independent FP8/FP4 arithmetic checks. Other cases cover BatchGenerator admission, cache restoration, DSML and VLM engine execution. The oQ layer sensitivity measurement must run its backward pass through a bf16 model, give every layer a score and leave the logits unchanged.

FP8 activation boundary and layout checks: `python -m pytest tests/test_deepseek_v41_activation.py -q`. These compare fused FP8 and weighted SwiGLU kernels against reference arithmetic across rounding ties, scale transitions, clipping, intermediate casts and floating-point dtypes, and the one-pass RoPE kernel (with its fused act_quant and heads-major input) against the reference rotation.

Fused decode kernels: `python -m pytest tests/test_deepseek_v41_fused_decode.py -q`. A five-layer random model with MXFP or oQ2-oQ3 affine layouts (2-8 bits) runs each decode layer against the unfused block, batched and MTP verify blocks are checked bitwise against single-token decode (including the matrix-tile kernels an MTP-enabled model uses), and DSpark generation must reproduce greedy decoding.

Batched DSpark activation: `python -m pytest tests/test_deepseek_v41_fused_decode.py tests/test_deepseek_v41_mtp.py -q -k 'draft_inputs or activate_drafting or primes_each_row'`. A batched decode that captures the DSpark target hidden must give each request its single-request logits and hidden, every (re)activation of a batch must advance all requests with one forward while each keeps its greedy tokens, and each row must adopt its own primed draft context.

MoE activation reuse and per-expert reference checks: `python -m pytest tests/test_deepseek_v41_moe.py -q`. These cover sorted prefill, decode, independent routed/shared activation policies, and repeated outputs with small quantized weights.

DeepSeek V4.1 Metal arithmetic and sparse-addressing checks: `python -m pytest tests/test_deepseek_v41_kernels.py -q` (no checkpoint required).

Packed attention rounding: `python -m pytest tests/test_deepseek_v41_attention_rounding.py -q`. An independent MLX oracle checks 64-key online maxima, FP32 denominators, BF16 PV probabilities, masking, sink placement, and growing or strided KV across the threadgroup capacity boundary. This does not execute the official CUDA kernels.

Engram storage and prefetch lifecycle: `python -m pytest tests/test_deepseek_v41_offload.py -q`. Modal state, forced-toggle behavior, and save payload: `node --test apps/omlx-web/tests/deepseek_v41_offload_ui.test.cjs`. Both use synthetic fixtures and require no checkpoint download.


### MoE expert residency

`tests/test_deepseek_v41_moe_offload.py` exercises original and converted
V4.1 expert reads, MXFP4/MXFP8 and mixed-bit affine arithmetic, repeated
evictions, sorted routes, load/inference thread separation, Engram coexistence,
draft-weight exclusion, and memory estimates. The load probe rejects whole
expert reads from shared shards and any expert slab read through the Engram
mapping. Further cases check that consumed read buffers are released within the
in-flight byte window and pin the serial LRU order under concurrent reads,
expert-boundary chunking of sorted routes, and the fit-to-budget residency
helper against the admission arithmetic. `tests/test_deepseek_v41_affine_source.py`
covers community `mlx_lm` affine source checkpoints: packed and declared-dense
projections, exact force-dense dequantization, the affine Engram table spec, a
convert round-trip against a direct load, the declared-format resolver, and
offload eligibility. Run alongside `test_deepseek_v41_offload.py`,
`test_moe_expert_offload.py`, and the engine-pool/model-settings suites.
`node apps/omlx-web/tests/moe_expert_offload_ui.test.cjs` checks the actual dashboard
save/reopen payload and speculative-decoding toggle exclusion.

`tests/test_moe_expert_offload.py` also exercises Qwen4-Exp MoE routing with
512 experts, top-k 10, 64 resident slots, shared experts, and repeated
evictions, plus the resident Lightning MTP head (`mtp.*`) and its admission
pricing. `tests/test_moe_offload_compat.py` covers the model-type allowlist,
checkpoint completeness, dense-model exclusion, API/runtime rejection, and
PLE/Engram metadata after expert savings.

# macOS port persistence tests

Run the `AppConfigTests`, `ServerProcessIntegrationTests`, `ServerScreenVMStorageDiffTests`, `AppServicesPathTests`, and `MenubarControllerPortTests` targets with `xcodebuild test`. For process tests, set `TEST_RUNNER_OMLX_INTEGRATION=1`, `TEST_RUNNER_OMLX_PYTHON_OVERRIDE` to a Python interpreter with oMLX dependencies, `TEST_RUNNER_PYTHONPATH` to the repository root and `apps/omlx-web`, and `TEST_RUNNER_OMLX_BASE_PATH` to a fresh temporary directory so the test host does not start the user's configured server. Leave `TEST_RUNNER_OMLX_DEV_SERVER_SCRIPT` unset to exercise the real Python API and CLI with empty model directories. Setting it to `apps/omlx-mac/Scripts/dev_server.py` instead runs the lightweight process fixture.

The port cases cover offline Apply, recovery from an occupied port, web API saves followed by manual and automatic restarts, native Apply while running, client endpoint synchronization, and persistence across subsequent starts. Each child uses a temporary settings directory and an OS-selected port, and teardown stops the children. Endpoint-only persistence also checks that unrelated settings and corrupt files are preserved.

# Accuracy benchmark worker tests

Run `python -m pytest -q tests/test_eval_worker_pool.py tests/test_eval.py tests/test_accuracy_benchmark.py apps/omlx-web/tests/test_admin_external_accuracy_diagnostics.py tests/test_accuracy_upload.py`. Worker tests cover slot refilling, thinking-mode retries, sequential code scoring without blocking generation, and repeated cancellation during scoring. Real HumanEval, MBPP, and LiveCodeBench subprocess cases verify normal completion, cancellation draining, and temporary-file cleanup with a controlled engine; no model checkpoint is required.

# Profile API exposure tests

Run `python -m pytest -q apps/omlx-web/tests/test_admin_new_profile_expose_as_model.py tests/test_admin_profiles_api.py tests/test_model_settings_profiles.py`. The new-profile tests check toggle bindings, the OFF reset, and request serialization. Existing API tests cover the edit form, persistence, exposed model IDs, and name collisions.

### Lightning MTP with XTC sampling

Run `python -m pytest tests/test_mtp_xtc_sampling.py -q` for request sampler changes, late-joining mixed batches, row removal, and greedy sampling. These tests use a small MLX model and observe the MTP eligibility boundary; they do not execute a trained MTP head.

### Lightning MTP command-buffer caps

Run `python -m pytest -q tests/test_mlx_lm_mtp_patch.py -k "spec_command_buffers or spec_caps"` for target selection and restoration after a speculative step. These cases mock GPU detection and the native setter; they do not load a model or measure throughput.

### Ling Lightning MTP

Run `python -m pytest -q tests/test_bailing_hybrid_patch.py -k mtp` for the Ling (`bailing_hybrid`) MTP head. Tiny random-weight models check that a partial rollback equals decoding only the accepted tokens, that the nextn layer loads as `mtp.0.*` (and loads with MTP off when an export drops it), that greedy BatchGenerator output matches plain decode, and that oQ with Preserve MTP keeps the head. Draft acceptance and speed need a real Ling checkpoint.

### Ling 3.2 Flash vision

Run `python -m pytest -q tests/test_bailing_moe_v3_vl.py` for Ling 3.2 Flash (`bailing_moe_v3_vl`). A tiny random-weight model checks that a text prompt gives the Ling 3.x text model's logits with and without M-RoPE position ids, that image features replace the image tokens at the reference T/H/W positions and rope delta, and that the processor ends each image block with a newline. A released-layout checkpoint with an FP8 projection and no `num_nextn_predict_layers` must load strictly with its vision tower and nextn layer, and oQ with Preserve MTP must keep `linear_proj` in full precision and keep the MTP head. Parity with the reference PyTorch model and image quality need the real checkpoint.

### Ling streamed oQe calibration

Run `python -m pytest -q tests/test_oq.py -k TestLingStreamedCalibration` for streamed oQe calibration of Ling 3.2 Flash. On a tiny random-weight model with KDA and MLA layers and a nextn layer, the streamed imatrix (with the nextn layer and the `lm_head` it feeds, and no vision tower entries) must match the resident one, and each streamed block, called without a cache, must give the hidden states of the served prefill from a fresh cache. A released-layout FP8 checkpoint with 128x128 block scales several blocks wide must give calibration exactly the BF16 weights the served model dequantizes before its 8-bit conversion, and an oQ2e build of it must load with its vision tower and MTP head. The cases run on the CPU in float32, because MLX's CPU expert matmul takes no other dtype. Memory and runtime on the real checkpoint need a real build.

### Batched DFlash drafter

Run `python -m pytest tests/test_dflash_batched.py tests/test_mlx_lm_mtp_patch.py -q -k "dflash or block_drafter or drafter"`. `test_dflash_batched.py` builds tiny DFlash2, Laguna and Muse Glimmer drafters with random weights and checks that the batched forward matches each family's mlx-vlm `draft_block` (MiMo's value scale and trained mask embedding against a v1 reference with scaled `v_proj` weights and a replaced mask-token row), that rows drafted together match the same rows drafted alone across ring wrap-around, ragged context segments and cohort changes, and covers prefill seed window slicing, prefix-hit context restore, block-size clamping and verify-mode parsing. The `block_drafter` cases in `test_mlx_lm_mtp_patch.py` drive the Lightning MTP verify path with a table drafter on the CountingModel harness and require token parity with standard decoding, one context entry per committed position (including late joins) and release of finished rows; the drafter-target cases check layer captures on Qwen3 and Qwen3.5 text targets and require greedy parity with plain decode for tiny Qwen3 and Laguna targets, including Laguna's sliding window wrapping; on NAX hosts `test_mimo_v2_patch.py` also checks that MiMo's fused decode loop reports the same layer captures as the reference loop. Real drafter acceptance and throughput need a target checkpoint with its DFlash draft and are measured against the standard batched engine.

### LoRA adapters

Run `python -m pytest -q tests/test_lora_adapters.py tests/test_oqh.py -k "lora or adapter"` after `make kernels`, plus `tests/test_admin_model_settings.py tests/test_model_settings.py tests/test_model_discovery.py tests/test_accuracy_upload.py -k "lora or adapter"`. Tiny models check that PEFT and mlx-format adapters add the scaled update (per-module `alpha_pattern` included) on dense and quantized projections, that a refused adapter leaves the model unchanged, which PEFT options and targets are refused, and that the SSD cache numerics change with the adapter. The oQh case wraps the MLP projections of a tiny oQh Qwen3.5 checkpoint and requires the fused MLP to be released and the output to match the float twin with the same adapter. The settings cases cover the conflicting accelerators, profile merges that drop them, and a save path that checks the adapter only when it changes. Real adapters need a local checkpoint: compare each wrapped projection with the PEFT tensors read by key, then compare base and adapter logprobs through the API.

# VLM cache boundary tests

Run `python -m pytest -q tests/test_vlm_cache_boundaries.py tests/test_vlm_engine.py tests/test_prefix_cache.py tests/test_paged_cache.py` to check image-aware prefix keys. Boundary cases cover reasoning-dependent template prefixes, final grid token positions, adjacent images, multiple images per turn, block edges, invalid metadata, and isolation when earlier or later images change. These tests use synthetic processor inputs and KV arrays; checkpoint preprocessing and inference comparisons require local models.


### Profile consistency

Run `python -m pytest tests/test_model_settings_profiles.py tests/test_admin_profiles_api.py apps/omlx-web/tests/test_admin_model_settings_template.py -q`. The editor behavior test executes the dashboard JavaScript with Node.js and is skipped if Node.js is unavailable. The cases cover latest-template application, same-name model preservation, renamed and deleted template references, persistence rollback, create-and-apply behavior, and preserving edits during focus refresh. The macOS `ProfileScopeTests` cover source references, stale copies, orphan visibility, and display names. For a manual cross-client check, edit a global profile in the web UI, apply it from the app, and verify the model's effective settings; repeat with an independent same-name model profile and with an unsaved editor open.

Global and model profiles may share display names while retaining separate IDs. Applying a global template reads its latest settings; deleting it preserves model copies as independent profiles. Both editors save and apply new profiles, and focus refresh preserves unsaved edits.

Startup reference repair is covered in `tests/test_model_settings_profiles.py`: missing references are cleared without replacing saved values, originals are backed up under `<base_path>/profile-reference-backup-*`, and subsequent loads do not write again. Retries with unchanged originals reuse the same content-hash backup directory and fill missing files. Mismatched backups prevent repair. Invalid storage, unsupported versions, backup failures, and failed writes must not persist inferred repairs. A rollback failure aborts startup and logs the backup path.

## Qwen tool-call recovery

Run `python -m pytest tests/test_tool_calling.py tests/integration/test_e2e_streaming.py -q`. Final Qwen parsing preserves unknown tool names for client feedback, recovers complete functions missing only the outer envelope close at normal EOF, and reports unrecoverable siblings without a successful stop. Cases cover all three streaming APIs, chunk boundaries, repeated calls, literal tags in arguments, schema validation and length stops. Other parser families and reasoning-channel promotion keep their existing rules.

For a real-server check, request a small `write(content: string)` call with thinking disabled and greedy sampling. Compare the normal result with a request using `stop: ["</tool_call>"]`: the complete function should still arrive once with identical arguments. Then supply an assistant call to an unknown tool followed by a matching tool-error message naming `write`; verify the next model turn uses `write`. Use an isolated port and base path, and do not execute model-supplied file operations during the check.

# Streamed oQ calibration tests

Run `python -m pytest tests/test_oq.py -k TestStreamedCalibration` for streamed calibration. The small BF16 Qwen4 fixture exercises GDN, sparse attention, mmap PLE and the MTP head. It compares imatrix statistics with resident collection, verifies cache reuse with and without MTP, and converts and reloads the artifact with its shared PLE scale intact. A small MiniMax decoder fixture also compares dense and MoE collection. Small Qwen3.5 checkpoints (dense and MoE, VLM and text-only) compare streamed and resident statistics, and check that the VLM MTP head keeps each batch row on its own MRoPE positions. The layer sensitivity measured one layer at a time must match the resident measurement on a Qwen3.5 MoE VLM, a MiniMax decoder and Muse Spark in BF16 and NVFP4, and `tests/test_hy_v4.py` and `tests/test_oqh.py` check Hy4, Hy4-flash, Qwen4 and GLM-5 Next the same way. A plain oQ build of such a model that does not fit in memory must measure one layer at a time without building the temporary 4-bit copy. These cases replace the separate streaming test modules and need no external checkpoint.

Run `python -m pytest tests/test_oq.py -k TestLayerFisherReferences` on Metal for the layer sensitivity measurement. Its backward pass replaces the fused Muse Spark kernels and attention with sinks by plain MLX operations, and these must give the fused outputs. `tests/test_hy_v4.py` and `tests/test_oq.py` also measure Hy4, Hy4-flash and DeepSeek V4 in bf16 at their release head widths, where their fused attention kernels have no backward pass.

# Fused routed-expert decode tests

Run `python -m pytest -q tests/test_qwen35_moe_routed_decode.py tests/test_qwen35_moe_router.py tests/test_qwen35_moe_gate_up.py` to check the one-token routed-expert kernels. Real `Qwen3_5MoeSparseMoeBlock` instances laid out like Qwen3.8-Flash-Next oQ (quantized routed experts, 8-bit shared expert and shared-expert gate, bf16 router) must match the served body bit for bit, with the shared expert and its gate folded into the two launches: 5-bit (oQ5e) experts at the Flash-Next shape (hidden 2560, intermediate 640, top-k 10), and 4-bit, 5-bit gs32, 6-bit gs128 and 8-bit experts at smaller shapes. A bf16 shared expert stays composed and must match too. Both launches are also run in FP32 against MLX's FP32 mat-vecs (routed and shared gate+up after SwiGLU, the gate row, every routed and shared down row), because BF16 outputs hide one-ulp FP32 differences (a fast-math `exp` in the SwiGLU sigmoid passes most BF16 cases but fails these). The kernels bind a one-expert view of the stacked weights; routing to experts 500+ of 512 checks that the view still reads the stacked buffer, and replacing the expert or shared-expert arrays must rebuild the cached plan. The other cases check that shapes where MLX would pick a different mat-vec partition, 3-bit experts, top-k 8, prefill and verify rows, float16, blocks without the gate+up fusion and a kernel failure all keep the served body. The one-launch router softmax + top-k must return the indices and scores of the softmax and top-k launches for random logits and engineered near-ties (every logit repeated eight times, logits on adjacent bf16 values, two-valued rows), a block whose router rows repeat eight times must route like the served block, and the softmax runs in FP32 against MLX's FP32 softmax (a fast reciprocal or a precise `exp` still routes identically but fails there). The router gemv must return MLX's `x @ W.T` logits bit for bit at 512x2560, 256x2048 and 128x1024, and its FP32 row sums must equal MLX's FP32 gemv on the same values (a `simd_sum` in place of MLX's shuffle-down tree changes only a few BF16 logits but every FP32 sum); shapes where MLX reduces K differently (K >= 16 N, a guarded K tail) keep `nn.Linear`. Where the router has 128 to 4,096 experts, its softmax + top-k run inside the gate+up launch for one to three rows: 128-expert blocks (with a folded or a bf16 shared expert) must still match the served body, and in FP32, with router logits tied in pairs, the launch must return the routing launch's indices and scores and the gate+up rows of the launch fed with them. `tests/test_qwen35_moe_verify_window.py` runs windows of 1 to 16 rows with the folded and 1 to 3 rows with the separate routing launch.

# Qwen3.5 fused verifier norm

Run `python -m pytest -q tests/test_qwen35_gdn_norm_gate.py` on a Metal-capable
Mac to compare the fused gated RMS norm with the served SiLU graph. Tests cover
FP16/BF16, varied RMS weights, three epsilon values, every gate encoding, and
fallback when the installed MLX arithmetic is unsupported. The check supports
both released and nightly MLX builds; it does not assume the exponential from
the version number.

# Native Qwen video input

Run `python -m pytest -q tests/test_video.py tests/test_image_utils.py tests/test_vlm_engine.py -k "video or media"` to check video input for Qwen3.5-family checkpoints without weights. The cases cover data-URI extraction and the unchanged rejection for other models, the video processor attached after load (official pixel budget, checkpoint config, frame cap), the prompt-token count against mlx-vlm's real processor both under and over the pixel budget, rejection of undecodable or degenerate clips, the order of video and text in the formatted prompt, per-clip prefix-cache ranges, video feature caching, temporary-file cleanup when preprocessing fails, and the preflight budget. Changes to the video path also need a real-model check with Lightning MTP and the batched DFlash drafter, including a follow-up turn on the same clip that reuses the cached prefix.

# Engine idle timing tests

Run `python -m pytest -q tests/test_engine_pool.py tests/test_active_models_visibility.py` to check that lease completion refreshes the LRU/TTL timestamp and that busy models report zero idle time. The cases cover a request longer than its TTL, release with a pending unload, cancelled release, redundant releases, and models with a held lease, an active request, or a waiting request.

# Structured output Unicode tests

Run `python -m pytest -q tests/integration/test_server_endpoints.py -k structured_output` to check that JSON cleanup keeps Unicode keys and values readable. The cases cover `json_object` and `json_schema` on both OpenAI endpoints, including buffered chat streaming and Responses completion events. Responses streaming must finish with the same text as the emitted deltas. They also check that an unpaired surrogate escape in the model JSON is returned unchanged instead of failing response serialization.

# Structured output with tools

Run `python -m pytest -q tests/test_grammar.py tests/integration/test_responses_tool_merge.py -k "ToolCallAlternative or structured_output_prompt"` to check tool calls with final JSON, `json_object` answers, missing tool markers, and leading JSON instructions on both OpenAI endpoints.

# Batched Qwen4 QSA decode and verify tests

Run `python -m pytest -q tests/test_qwen4_qsa_decode_gather.py -k "batch_bank or batch_gather"` to check the batched QSA paths. The row-bank cases drive one attention layer through right-padded chunked prompt prefill, decode, verify windows, ragged vector rollback, reorder and drop filters, extend, trim and state restore, and require layer outputs and cache state to be bit-identical with fresh per-row indexer caches. The gathered cases compare batched decode steps and verify windows with the dense masked path: outputs allclose, cache state identical, every query bounded to the QSA budget plus its tail, and each fail-closed case kept on the dense path. Both groups include the served ratio 4 / top-k 512 geometry.

For a real-server comparison, use the same model, prompts and cache state on main and the branch, with sessions of different lengths well past the QSA crossover (e.g. a 100K shared prompt plus 2K unshared tokens per session). Report aggregate decode while every stream is decoding, per batch size, with Lightning MTP on and off, and check a temperature-0 cold/warm identity and a multi-session codeword fan-out with prompts of different lengths.

# GPU power limit tests

Run `python -m pytest -q tests/test_gpu_power.py` to check the GPU power limiter with a fake registry entry: the lowest active cap applies, the cap is removed after the release delay unless a new request arrives first, a raised or removed cap is rewritten on a 1, 1, 2, 3 check-interval backoff while a stricter thermal limit stays, a marker left by a dead server removes the cap on the next start (a live owner's marker is kept), a benchmark start drops a cap that only waits out the release delay, and a GPU that rejects the cap leaves requests uncapped. No GPU cap is written.

# Prefill Accelerator helper tests

Run `python -m pytest -q tests/test_prefill_helper.py` for the host side: splits against an unsplit prefill on small models of each family, the SSH and control-channel transports with fake helpers, GPU budgets, and the link-aware layer choice. `test_payload_matches_the_contract_fixture` compares each family's boundary, state and prefix arrays with the recorded fixture in `tests/fixtures/prefill_contract/<family>/`. When it fails because the arrays changed on purpose, raise the adapter's `contract` and record again with `python tests/fixtures/record_prefill_contract.py <family> --force`; a Linux helper is then refused for the family until its own contract is raised too.

Run `python -m pytest -q apps/omlx-cuda-helper/tests` for the Linux helper. `test_protocol.py` pairs the helper with a real `PairingManager` and drives its control channel with the host's `agent` module, `test_chain.py` runs two stage processes with a fake family, and the per-family files replay the same contract fixtures through the helper's own implementation. On CUDA, `test_qwen3_5.py` also checks that an oQh linear equals its weight rotated back and that the rotation has the host's bits, `test_qwen4_exp.py` checks the oQh expert kernel against the experts rebuilt dense, and `test_glm5_next.py` runs GLM-5.3 oQh experts through it. They need no NVIDIA GPU: on a Mac the stages run on Metal, and on the helper machine the same files run on CUDA. CI does not run this folder.
