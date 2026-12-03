# Looped Qwen3.8-Flash-Next in oMLX

## Status

The `feature/qwen-next-loop` patch adds opt-in recurrent-depth inference to oMLX for the `qwen4_exp` version of Qwen3.8-Flash-Next. The base checkpoint provides the decoder weights. The Looped checkpoint supplies the extra workspace, mixers, and LoRA weights. oMLX executes the loop in MLX and can use the model's embedded Lightning MTP head.

The Mac Studio test server on port **8001** ran the corrected patch at **T=2 with Lightning MTP enabled**. The production server on **8000** supplied the stock reference and stayed on its existing configuration.

## What the complete patch does

| Component | Behavior |
| --- | --- |
| Configuration | The model settings API, profiles, and web dashboard expose `loop_adapter_enabled` and `loop_adapter_path`. The loader accepts the adapter directory or its safetensors file, with `ckpt_final.json` alongside the weights. Models without an enabled adapter use their stock forward. |
| Checkpoint loading | The loader reads the schedule, validates the tensor families, and stages the workspace, per-step mixers, and core and coda LoRAs. The load path validates the LoRA widths against the actual model projections and attaches the adapter to the text decoder trunk inside the VLM. |
| Schedule | The 48 physical layers are split into a prelude at 0–15, a recurrent core at 16–31, and a tail at 32–47. T=2 runs the core twice for 64 layer applications. The second pass starts with the workspace entry and uses a cross-pass mixer and gated LoRAs at each core step. The checkpoint applies coda LoRAs at layers 32–39. T=1 runs the stock layer sequence. |
| Adapter math | Workspace and mixer gates use row `pass - 1` for repeated passes and a separate remaining-pass index. The decoder applies pending hyper-connection residual updates before reading or saving a stream for the loop. The contrastive exit uses the configured omega, reference pass, and RMS matching. This run used `omega = 0`. |
| Projections | The adapter adds deltas to GDN, QSA attention, MoE router, and shared-expert projections where the checkpoint provides them. The router delta reaches the scores before routing. The shared-expert deltas remain active during that routing. MLX uses the checkpoint's grouped GDN output-head order, so the Splash GGUF-specific tiled permutation is unnecessary. |
| Cache and MTP | Each layer application has its own persistent cache. The cache list preserves physical-layer indices for the final pass and appends the earlier core passes. The native speculative transaction sees every slot, including GDN and QSA state, and commits only the accepted prefix when a draft is rejected. Hidden captures for repeated physical layers come from their final application. Fused GDN and attention paths apply LoRA deltas to their projection outputs. MoE calls with active LoRAs use the projection-aware route. |

The initial review found the adapter attached to the VLM wrapper, cache history shared across repeated passes, stream captures taken before deferred residual updates, and shared-expert deltas suppressed when a router delta was present. It also found the repeated-pass gate row off by one and the Splash-specific projection reorder applied to MLX weights. Those paths were corrected and covered with targeted tests.

The recurrent visits share the base weights. Each additional core pass allocates its own cache slots, so cache memory grows with loop depth.

The main implementation lives in `omlx/patches/qwen4_loop/`. The load entry point is in `omlx/engine/vlm.py`. The Qwen4-Exp compatibility module and the existing Qwen GDN and MoE patches integrate the adapter with the model's fused projections and speculative verification.

## Run it

1. Check out `feature/qwen-next-loop` and install the development build on Apple Silicon. Use `make dev` with Xcode and Metal or `make dev-no-kernels` for the Python development build.
2. Install a compatible Qwen3.8-Flash-Next MLX checkpoint. The benchmark used `Qwen3.8-Flash-Next-oQ4e-mtp`, which includes the Lightning MTP head.
3. Download the two adapter files. Keep them together and use a separate directory for the T=2 configuration. The downloaded metadata recorded four passes. The two-pass benchmark overrode that value in the test server's loader. Editing the local copy as shown below selects the same schedule using the normal configuration path.

```bash
adapter_dir="$PWD/qwenloop-t2"
hf download alesha-pro/Looped-Qwen3.8-Flash-Next \
  ckpt_final.safetensors ckpt_final.json --local-dir "$adapter_dir"
python - "$adapter_dir/ckpt_final.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
config = json.loads(path.read_text())
config["loop_config"]["num_passes"] = 2
path.write_text(json.dumps(config, indent=2) + "\n")
PY
```

4. Serve the branch in a separate oMLX data directory. Replace the model directory with the one that contains your MLX checkpoint.

```bash
omlx serve --host 127.0.0.1 --port 8001 \
  --base-path "$PWD/.omlx-qwenloop" --model-dir /path/to/models
```

5. In the model's settings, enable **Loop Adapter**, enter the absolute adapter directory or weights path, and enable **Lightning MTP**. Leave MTP depth adaptive for the benchmark settings. Save and let oMLX reload the model. The same settings can be sent to `PUT /admin/api/models/Qwen3.8-Flash-Next-oQ4e-mtp/settings` with the server's admin credentials.

```json
{
  "loop_adapter_enabled": true,
  "loop_adapter_path": "/absolute/path/to/qwenloop-t2",
  "mtp_enabled": true,
  "mtp_fixed_depth": null,
  "mtp_adaptive_max_depth": null
}
```

The first generation should log `T=2, core 16..32, 64 applications`. Check for `Lightning MTP enabled` during model load and `MTP[...]` with a nonzero draft count after generation. For the stock reference, use the same model with the loop disabled and Lightning MTP enabled.

## Benchmark

### Setup

- **Date and machine** — December 3, 2026, Mac Studio with Apple M5 Ultra, 256 GiB RAM, macOS 27.2.1.
- **Model** — `Qwen3.8-Flash-Next-oQ4e-mtp` on both ports, with PLE SSD offload enabled and adaptive Lightning MTP.
- **Adapter** — `ckpt_final.safetensors` SHA-256 `021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602`, matching the published model card.
- **Baseline** — Existing oMLX service on port 8000, stock decoder at T=1. The earlier server on 8001 was running T=1, so it did not provide a pre-fix T=2 measurement.
- **Loop** — Development oMLX 0.8.5.dev1 on port 8001, based on branch commit `1ac20815` plus the corrections described here, at T=2 and `omega = 0`.
- **Requests** — Three sequential non-streaming `/v1/chat/completions` calls per configuration, with temperature 0, thinking enabled, and a 1,536-token output cap. A 384-token warm-up run used the same prompts on each port. In the measured run the servers reported 111, 77, and 94 cached prompt tokens respectively. Each configuration was measured once.
- **Metrics** — Output and reasoning tokens come from the API usage fields. Client wall time includes the full request. Aggregate decode throughput divides total output tokens by total generation duration. Draft acceptance is read from the Lightning MTP log and excludes the separately reported context-copy proposals.

### Results with MTP enabled on both ports

| Prompt | Stock output tokens | Loop output tokens | Stock decode tok/s | Loop decode tok/s | Stock wall time | Loop wall time | Loop MTP drafts accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Integer congruences | 771 | 682 | 171.5 | 42.7 | 5.52 s | 16.18 s | 426 / 496 |
| First missing positive | 712 | 661 | 159.3 | 39.3 | 4.55 s | 17.03 s | 421 / 514 |
| Conditional probability | 524 | 381 | 163.6 | 41.0 | 3.28 s | 9.49 s | 256 / 294 |
| **Total or weighted rate** | **2,007** | **1,724** | **165.0** | **41.0** | **13.35 s** | **42.70 s** | **1,103 / 1,304 (84.6%)** |

Both configurations completed all three prompts. The integer puzzle had no solution, both Python answers used an in-place cyclic placement algorithm, and both probability answers gave `18/31`. The loop emitted **14.1% fewer output tokens** and **16.8% fewer reasoning tokens**. Total response time was **3.20×** the stock service's time. This is a small workload comparison, with no estimate of wider quality or throughput.

### MTP on versus off at T=2

A separate 384-token run on port 8001 measured **39.8 tok/s with MTP** and **25.3 tok/s with MTP disabled**, or about **1.57×** higher decode throughput with MTP. MTP was restored afterward and a fresh generation confirmed draft acceptance again.

| Prompt | MTP on tok/s | MTP off tok/s | Greedy output comparison |
| --- | ---: | ---: | --- |
| Integer congruences | 42.3 | 25.3 | Identical text through the 384-token cap |
| First missing positive | 36.0 | 25.2 | Reasoning and the partial code differed |
| Conditional probability | 41.7 | 25.3 | Same reasoning and answer, with different final formatting |

**Greedy parity remains open.** The two runs used different prompt-cache states. Toggling MTP also changed the loaded hyper-connection projection path. The server reported zero fused hybrid projection pairs with MTP loaded and 96 with it disabled. A controlled parity check should compare speculative verification against single-token target steps on the same loaded model with identical prompt state. The live run and the cache rollback test establish that MTP and draft rejection are exercised at T=2.

### Reproduce the API benchmark

Use the following harness from a machine that can reach both servers. Set `OMLX_STOCK_KEY` and `OMLX_LOOP_KEY` only if the corresponding API requires a key. Each warm-up uses the same prompt and cache sequence as the measured run.

```python
import json
import os
import time
from urllib.request import Request, urlopen

model = "Qwen3.8-Flash-Next-oQ4e-mtp"
prompts = [
    "Solve silently. An integer n is between 100 and 200 inclusive. The remainders when divided by 7, 9 and 11 are 3, 5 and 0 respectively. Return the integer, or NONE if there is no solution, then show a short check.",
    "Write a Python function first_missing_positive(nums) in O(n) time and O(1) extra space. Include a short explanation and two assertions.",
    "A bag contains 4 red and 3 blue balls. You draw 3 without replacement. Conditional on drawing at least one blue ball, what is the probability of drawing exactly one blue ball? Give a simplified fraction and justify it.",
]

def run(port, key_name, limit):
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get(key_name):
        headers["Authorization"] = f"Bearer {key}"
    for i, prompt in enumerate(prompts, 1):
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": limit,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        request = Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers=headers,
        )
        start = time.monotonic()
        with urlopen(request, timeout=600) as response:
            result = json.load(response)
        print(json.dumps({
            "port": port,
            "limit": limit,
            "prompt": i,
            "wall_seconds": round(time.monotonic() - start, 2),
            "usage": result["usage"],
            "choice": result["choices"][0],
        }), flush=True)

for port, key in [(8000, "OMLX_STOCK_KEY"), (8001, "OMLX_LOOP_KEY")]:
    run(port, key, 384)
for port, key in [(8001, "OMLX_LOOP_KEY"), (8000, "OMLX_STOCK_KEY")]:
    run(port, key, 1536)
```

## Validation

The Mac Studio passed a clean Python package build, 127 targeted loop tests, and two integration tests against the published adapter files. The targeted checks cover separate recurrent cache history after a speculative rejection, deferred residual parity, grouped projection layout, router and shared-expert deltas, and VLM-to-decoder wiring. The live checks also verified prefix-cache reuse at T=2 and fused GDN speculative verification. Cross-runtime logit parity and longer quality evaluations remain open.

The full default suite returned 19,122 passed, 1,021 skipped, and three failures. All three reproduced on the clean `main` base (`b4323bc9`) on the same Mac Studio. Two were GLM-5-Next split-K decode cases. The HY V4 NAX comparison failed because the native sparse-index kernel was unavailable in the test checkout.

```bash
python -m pytest tests/test_qwen4_loop_*.py
OMLX_QWEN4_LOOP_ADAPTER_PATH="$PWD/qwenloop-t2" \
  python -m pytest -m slow tests/integration/test_qwen4_loop_real_adapter.py
python setup.py build --build-base "$(mktemp -d)"
```

## Credits and references

The initial code was generated by **Qwen3.8-Flash-Next running on oMLX 0.8.4**. **GPT-6.2 Sol** reviewed and improved the implementation and ran the Mac Studio validation.

- [alesha-pro/Looped-Qwen3.8-Flash-Next model card and adapter](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)
- [Splash PR #921 and its recurrent-depth implementation](https://github.com/incoai/splash/pull/921)
