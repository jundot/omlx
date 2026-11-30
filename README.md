<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/icon-rounded-dark.svg" width="140">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/icon-rounded-light.svg" width="140">
    <img alt="oMLX" src="docs/images/icon-rounded-light.svg" width="140">
  </picture>
</p>

<h1 align="center">oMLX</h1>
<p align="center"><b>LLM inference, optimized for your Mac</b><br>Continuous batching and tiered KV caching, managed directly from your menu bar.</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License">
  <img src="https://img.shields.io/badge/python-3.11--3.13-green" alt="Python 3.11-3.13">
  <img src="https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple" alt="Apple Silicon">
</p>

<p align="center">
  <a href="mailto:junkim.dot@gmail.com">junkim.dot@gmail.com</a> · <a href="https://omlx.ai/me">https://omlx.ai/me</a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#features">Features</a> ·
  <a href="#models">Models</a> ·
  <a href="#cli-configuration">CLI Configuration</a> ·
  <a href="https://omlx.ai/benchmarks">Benchmarks</a> ·
  <a href="https://omlx.ai">oMLX.ai</a>
</p>

<p align="center">
  <b>English</b> ·
  <a href="README.zh.md">中文</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.it.md">Italiano</a>
</p>

---

<p align="center">
  <img src="docs/images/omlx_dashboard.png" alt="oMLX Admin Dashboard" width="800">
</p>

> *Every LLM server I tried made me choose between convenience and control. I wanted to pin everyday models in memory, auto-swap heavier ones on demand, set context limits - and manage it all from a menu bar.*
>
> *oMLX persists KV cache across a hot in-memory tier and cold SSD tier - even when context changes mid-conversation, all past context stays cached and reusable across requests, making local LLMs practical for real coding work with tools like Claude Code. That's why I built it.*

## Install

### macOS App

Download the `.dmg` from [Releases](https://github.com/jundot/omlx/releases), drag to Applications, done. The app includes in-app auto-update, so future upgrades are just one click. The macOS app also installs a lightweight `~/.omlx/bin/omlx` CLI shim so terminal commands and Apple Shortcuts can control the app-managed server.

### Homebrew

```bash
brew tap jundot/omlx https://github.com/jundot/omlx
brew install jundot/omlx/omlx --with-custom-kernel   # With native custom kernels (needs full Xcode)
# No full Xcode? brew install jundot/omlx/omlx installs without the kernels

# Upgrade to the latest version
brew update && brew upgrade omlx

# Run as a background service (auto-restarts on crash)
omlx start

# Optional: MCP (Model Context Protocol) support, then restart to load it
/opt/homebrew/opt/omlx/libexec/bin/pip install mcp
omlx restart

# mlx-vlm image generation and editing support is included with oMLX.
```

### From Source

```bash
git clone https://github.com/jundot/omlx.git
cd omlx
make install                # Editable install with the web UI and native custom kernels
# No full Xcode? make install-no-kernels installs without the kernels
make mcp                    # Optional: MCP support, restart `omlx serve` to load it
```

Image generation and editing use the core `mlx-vlm` dependency. The retained
`image` extra is a no-op compatibility alias; source and released installs do
not need it.

Requires macOS 15.0+ (Sequoia), Python 3.11–3.13, and Apple Silicon (M1/M2/M3/M4/M5).

> **Note on native custom kernels:** GLM-5.2, MiniMax M3, and Qwen3.5 need them.
> Without them those families silently fall back to much slower generic paths --
> for GLM-5.2 the fused DSA prefill is roughly 30x faster with the kernels
> (measured 845 vs ~29 tok/s on an M3 Ultra), and the fallback also uses more
> memory (#2137). `make install` builds them and checks that each one loads. That
> needs full Xcode with the Metal toolchain (`xcodebuild -downloadComponent
> MetalToolchain`); Command Line Tools alone do not provide it (`xcrun: error:
> unable to find utility "metal"`). Without Xcode, use the official DMG, which
> ships the kernels precompiled, or `make install-no-kernels`. A plain
> `pip install -e .` also skips them. `make kernels` rebuilds only the kernels
> from scratch. Homebrew builds them with `--with-custom-kernel`, which also needs
> full Xcode. To verify any install:
>
> ```bash
> python -c "from omlx.custom_kernels import native_kernel_status; print(native_kernel_status())"
> ```

Core installs include text, VLM, embedding, reranker, and mlx-vlm image
generation/editing support. MCP remains optional via the `mcp` extra.

## Quickstart

### macOS App

Launch oMLX from your Applications folder. The Welcome screen guides you through three steps - model directory, server start, and first model download. That's it. To connect OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, or DeepSeek Harness, see [Integrations](#integrations).

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.36.32.png" alt="oMLX Welcome Screen" width="360">
  <img src="docs/images/Screenshot 2026-02-10 at 00.34.30.png" alt="oMLX Menubar" width="240">
</p>

### CLI

```bash
# Managed background server (macOS app or Homebrew install)
omlx start
omlx stop
omlx restart

# Foreground server attached to this terminal
omlx serve --model-dir ~/models
```

The server discovers LLMs, VLMs, embedding models, rerankers, and image model manifests from subdirectories automatically. Any OpenAI-compatible client can connect to `http://localhost:8000/v1`. A built-in chat UI is also available at `http://localhost:8000/admin/chat`.

### Homebrew Service

If you installed via Homebrew, you can run oMLX as a managed background service:

```bash
omlx start                    # Start via brew services
omlx stop                     # Stop
omlx restart                  # Restart

brew services start omlx    # Start (auto-restarts on crash)
brew services stop omlx     # Stop
brew services restart omlx  # Restart
brew services info omlx     # Check status
```

The service runs `omlx serve` with zero-config defaults (`~/.omlx/models`, port 8000). `omlx start`, `omlx stop`, and `omlx restart` are the portable lifecycle commands; Homebrew installs delegate them to `brew services`. To customize, run `omlx serve --model-dir /your/path` once to persist settings to `~/.omlx/settings.json`.

Logs are written to two locations:
- **Service log**: `$(brew --prefix)/var/log/omlx.log` (stdout/stderr)
- **Server log**: `~/.omlx/logs/server.log` (structured application log)

## Features

Supports text LLMs, vision-language models (VLM), OCR models, embeddings,
rerankers, and mlx-vlm image generation/editing models on Apple Silicon.

### Admin Dashboard

Web UI at `/admin` for real-time monitoring, model management, chat, benchmark, and per-model settings. Supports English, Korean, Japanese, Chinese, French, Russian, Spanish, and Brazilian Portuguese. All CDN dependencies are vendored for fully offline operation.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.45.34.png" alt="oMLX Admin Dashboard" width="720">
</p>

### Experimental Multi-Mac Inference

Source builds can split one downloaded language model across unequal-memory Macs
using MLX pipeline ranks over Ring or Thunderbolt RDMA/JACCL. The Cluster
dashboard handles read-only peer discovery, strict SSH/runtime verification,
byte-aware unequal shard planning, measured compute/link rebalancing,
headroom-aware execution tuning, activation, and a live shard/performance map
on both Macs. Interactive, balanced, and throughput profiles expose coalesced
batching, prompt-cache affinity, rotating-KV limits, Ring connection tuning,
and a capability-gated experimental token-only output path. See
[Distributed inference across Macs](docs/experimental/distributed-cluster.md) for setup,
security boundaries, current limitations, and the physical-hardware validation
checklist.

A paired Mac can also speed up prefill without splitting the model: the
[Prefill Accelerator](docs/experimental/prefill-accelerator.md) runs the first
layers of long prompts on the other Mac while the model, its cache and
decoding stay on this one (DeepSeek V4.1, GLM-5.3, Qwen3.8 Flash-Next,
Qwen3.8 27B, MiniMax M3 and Inkling 2). The helper can also be a Linux machine with
NVIDIA GPUs running [omlx-cuda-helper](apps/omlx-cuda-helper/README.md).

### Vision-Language Models

Run VLMs with the same continuous batching and tiered KV cache stack as text LLMs. Supports multi-image chat, base64/URL/file image inputs, and tool calling with vision context. MiMo V2.6 checkpoints with bundled sidecars also accept sampled-frame video and 24 kHz audio. Qwen3.5, Qwen3.6 and Qwen3.8 checkpoints (dense and MoE) accept native video input as base64 `video_url` / `input_video` data URIs; the fork also accepts `input_video: {"data": "<base64>", "format": "mp4"}` and inline video file attachments. Video needs OpenCV (`opencv-python-headless`) and cannot be combined with images or audio in one native-video request. Remote video URLs and local file paths are rejected. oQ conversion of official MiMo V2.6 checkpoints preserves image and audio support. OCR models (DeepSeek-OCR, DOTS-OCR, GLM-OCR) are auto-detected with optimized prompts.

Qwen3.8-Flash-Next (`qwen4_exp`) PLE SSD offloading supports dense/raw-FP8, affine, and native MXFP4 embedding shards, including mixed storage layouts. Native MXFP4 uses packed U32 weights and U8 scales (4 bits, group size 32, no biases). The mmap path reads and dequantizes only requested rows, keeping the full PLE table off the GPU without converting the checkpoint.

### Tiered KV Cache (Hot + Cold)

Block-based KV cache management inspired by vLLM, with prefix sharing and Copy-on-Write. The cache operates across two tiers:

- **Hot tier (RAM)**: Frequently accessed blocks stay in memory for fast access.
- **Cold tier (SSD)**: When the hot cache fills up, blocks are offloaded to SSD in safetensors format. On the next request with a matching prefix, they're restored from disk instead of recomputed from scratch - even after a server restart.

Optional [Affine4](docs/affine4.md) and [Affine8](docs/affine8.md) KV compression add signed 4-bit and 8-bit cache formats with Metal TensorOps decode attention and a portable fallback. Select either under **Model settings → Memory Saving → KV cache compression**.

<p align="center">
  <img src="docs/images/omlx_hot_cold_cache.png" alt="oMLX Hot & Cold Cache" width="720">
</p>

### Continuous Batching

Handles concurrent requests through mlx-lm's BatchGenerator. Max concurrent requests is configurable via CLI or admin panel.

### Claude Code Optimization

Runs smaller context models with Claude Code by reporting the model's real context window to auto-compact instead of scaling token counts, and SSE keep-alive prevents read timeouts during long prefill.

`omlx launch claude` enables [gateway model discovery](https://code.claude.com/docs/en/llm-gateway-protocol#model-discovery).
Claude Code's `/model` picker lists visible chat models and exposed profiles with at least 48K context, or an unknown context limit.
The launcher uses `/claude` as its Anthropic base path.
That path advertises models with an `omlx-claude/` prefix because Claude Code filters out IDs without `claude` or `anthropic`.
Messages and token-count requests on that path remove one prefix before normal model and profile resolution.
The standard `/v1/models` catalog and Claude Desktop configuration stay unchanged.
Use Claude Code v2.1.257 or later for discovery while nonessential traffic is disabled, as it is by default in the launcher.
Context and auto-compact overrides remain process-wide, so the launcher uses the smallest known context limit among the initial model, configured tiers, and discoverable chat models.
If the discovery preflight fails, the launcher warns and caps both overrides at the 48K discovery minimum.
Models added after launch appear at the next Claude Code startup.

### Multi-Model Serving

Load LLMs, VLMs, embedding models, rerankers, and image models within the same server. Models are managed through a combination of automatic and manual controls:

- **LRU eviction**: Least-recently-used models are evicted automatically when memory runs low.
- **Manual load/unload**: Interactive status badges in the admin panel let you load or unload models on demand.
- **Model pinning**: Pin frequently used models to keep them always loaded.
- **Per-model TTL**: Set an idle timeout per model to auto-unload after a period of inactivity.
- **Process memory enforcement**: Total memory limit (default: system RAM - 8GB) prevents system-wide OOM.

### Per-Model Settings

Configure sampling parameters, chat template kwargs, TTL, model alias, model type override, and more per model directly from the admin panel. Changes apply immediately without server restart.

- **Model alias**: set a custom API-visible name. `/v1/models` returns the alias, and requests accept both the alias and directory name.
- **Model type override**: manually set a model as LLM or VLM regardless of auto-detection.
- **External engine**: serve the models [Splash](https://github.com/incoai/splash) supports, including GGUF files, from your model directories on Splash's Metal engine in its own process. See [docs/Splash.md](docs/Splash.md) for the supported models and Splash versions.
- **Profiles**: save named bundles of per-model settings and switch between them from the admin panel. A profile can optionally be exposed as its own model: `/v1/models` then also lists `<model>:<profile>` (e.g. `qwen3-8b:thinking`), which serves on the same engine as the base model with the profile's settings overlaid per request — no extra memory, no reload. When the base model has an alias, the exposed ID is advertised as `<alias>:<profile>`; the directory-name form keeps working, just like for the base model.

<p align="center">
  <img src="docs/images/omlx_ChatTemplateKwargs.png" alt="oMLX Chat Template Kwargs" width="480">
</p>

### LoRA adapters

Download a Hugging Face PEFT LoRA adapter such as [harness-hub/LFM3-1.7B-pi](https://huggingface.co/harness-hub/LFM3-1.7B-pi), or place `adapter_config.json` and `adapter_model.safetensors` together in a folder under your model directories. Each adapter appears as its own model, named after its folder, without writing a merged copy of the base weights.

oMLX matches `base_model_name_or_path` to an exact local repo ID first, then to the same model family. For example, `LiquidAI/LFM3-1.7B` matches `mlx-community/LFM3-1.7B-OptiQ-4bit`. If no base matches or several match, the **Models** tab and `GET /admin/api/models` explain how to resolve the issue. oMLX never guesses between candidates. In the web UI, open the adapter's model settings and choose **LoRA Base Model**, then **Apply base** to persist a preferred local checkpoint, including a different quantization. Unresolved adapters have the same picker in the Models notice. Unload the adapter before changing its base; **Automatic** clears the preference and restores matching. The same setting is available through [`PUT /admin/api/adapters/{adapter_id}/base`](docs/admin-api.md#models).

Adapter entries default to thinking off when the base template has a thinking switch. Applying an adapter adds memory and per-token compute. oMLX does not support DoRA, QA-LoRA, aLoRA, layer replication, `modules_to_save`, rank or alpha patterns, or `.bin`-only adapters. Adapter entries run with native and VLM MTP disabled, without changing saved preferences or the base model's MTP settings. Adapter entries do not support cluster sync, Splash, remote prefill, or ANE prefill.

LoRA targets must belong to numbered language-model layers. Vision and draft layers are not supported. If two adapter folders have the same name, the first keeps the model ID even if its adapter files cannot be loaded.

Dense projections and PEFT `target_parameters` for routed expert `down_proj` weights support oQh bases, including Qwen3.8 Flash-Next. The adapter delta remains in the original input basis; the base projections retain their oQh quantization.

Adapters must contain a standalone delta for the original base. Keep the ordinary PEFT export for initializers such as Gaussian or EVA. If the initializer changed the base weights, as PiSSA and OLoRA do, export a standard LoRA delta with PEFT before serving it on the original base.

Routed-expert adapters can target `down_proj` on compatible MLX MoE bases, including quantized checkpoints. oMLX supports PEFT factors stored on the expert container for the `layers.N.mlp.experts.down_proj` and `layers.N.experts.down_proj` layouts when the base uses a supported MLX switch projection. It applies the delta only to selected experts without dequantizing or rewriting the base. Other expert parameter targets, including fused `gate_up_proj`, are not supported. Routed adapters cannot run with expert offload or DFlash.

### Built-in Chat

Chat directly with any loaded model from the admin panel. Supports conversation history, model switching, dark mode, reasoning model output, and image upload for VLM/OCR models.

Document attachments support PDF, DOCX, PPTX, TXT, and MD. Attachments are accepted by filename extension. If the client reports a MIME type oMLX does not recognize, such as `application/octet-stream`, the converter MIME type is inferred from the extension.

<p align="center">
  <img src="docs/images/ScreenShot_2026-03-14_104350_610.png" alt="oMLX Chat" width="720">
</p>


### Model Downloader

Search and download models from HuggingFace directly in the admin dashboard, in MLX, GGUF or all formats. Browse model cards, then pick the files to download: an MLX checkpoint keeps the files it needs, and a GGUF brings its vision projector.

<p align="center">
  <img src="docs/images/downloader_omlx.png" alt="oMLX Model Downloader" width="720">
</p>

### Model Upload Tracking

Open **Models > Uploader** to view the upload queue, including jobs started before a page refresh or from another client. Tracking does not require revalidating your HuggingFace token. The queue refreshes automatically while the Uploader tab is open; **Refresh uploads** requests a fresh status without restarting an upload. If refresh fails, the last-known tasks remain visible with a warning. The animated upload indicator shows activity, not a byte percentage; pending jobs wait for the current upload to finish.

### Integrations

Set up OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, Pi, Mistral Vibe, and DeepSeek Harness directly from the admin dashboard with a single click. No manual config editing required.

<p align="center">
  <img src="docs/images/omlx_integrations.png" alt="oMLX Integrations" width="720">
</p>

`omlx launch codex` and `omlx launch codex_app` give Codex a catalog of every chat model on the server, so you switch models with `/model` or the app's model picker. `--model`, the saved Codex model, or the server default picks the starting model. This needs Codex 0.148 or newer; relaunch after you add or remove models.

`omlx launch copilot` gives Copilot CLI a catalog of every chat model on the server, so you switch models with `/model`. `--model`, the saved Copilot model, or the server default picks the starting model. The catalog goes into Copilot's `providers.json` next to your other providers, and the file is kept at `0600` because it holds the server's API key. This needs Copilot CLI 1.0.83 or newer; relaunch after you add or remove models.

Install [Mistral Vibe](https://github.com/mistralai/mistral-vibe) 2.26.0 or newer with `uv tool install mistral-vibe`, then run `omlx launch vibe` to select a local model, or `omlx launch vibe --model <model-id>`. Vibe's provider, model, API-key reference and context window are configured for that process through its `VIBE_*` environment overrides. Existing `config.toml`, `VIBE_HOME`, tool permissions and cloud configuration are preserved. Pass Vibe arguments after `--`, for example `omlx launch vibe --model <model-id> -- --resume`.

#### OpenCode model switching

OpenCode 2 is required. Run `omlx launch opencode` to register available chat,
decision, image, embedding, transcription, and supported realtime-only
voice models in its global configuration. OpenCode uses only chat models for
sessions. Use `/models` to switch chat models, or pass `--model <model-id>` to
choose the initial default. Without that flag, oMLX uses the saved OpenCode
model, the server default, or the first available chat model, in that order.
Video models are not auto-registered because OpenCode does not have a built-in
adapter for oMLX's `/v1/videos` job API.

The launcher updates `opencode.jsonc` if it exists, otherwise `opencode.json`
under `$XDG_CONFIG_HOME/opencode` or `~/.config/opencode`. It reads comments and
trailing commas but rewrites the file as plain JSON with two-space indentation.
The launcher attempts to back up the original file, including comments and
formatting, before writing. An existing `.jsonc` filename is retained; plain JSON
is valid JSONC. After successful discovery, the launcher removes stale entries
that it recorded in the adjacent `opencode.json(c).omlx-models.json` file.
It preserves other providers, manual entries, and older entries that predate
ownership tracking. If the removed model was the default and there is no
replacement, OpenCode chooses its own default. If
discovery fails, the existing model list is preserved and an explicitly requested
chat model is added as the default. The output limit leaves at least one quarter
of the context window for input. When a refreshed model has no usable context,
reasoning, or model-type metadata, existing values are preserved because they may
be manually configured. The launcher warns that those values may be stale and retains
configured tool capabilities. The config and backup files use Unix mode `0600`
because they can contain an API key; existing ACLs may grant additional access.
A malformed config stops the launch without replacing it.

Audio-capable chat models also advertise audio input when oMLX recognizes their
checkpoint's audio-encoder weights; this does not load the model. Stripped Gemma
4 checkpoints without audio weights are not advertised as audio-capable.
When audio detection is inconclusive (including older servers), manually
configured audio input is preserved. The running server must use the updated
code to report audio support; updating only the launcher is not sufficient.
The launcher warns when the server does not expose this metadata.

Changed existing configs receive a timestamped `.bak` file using the same
best-effort backup-and-write helper as other integrations. If backup creation
fails, oMLX warns and still writes the config. Concurrent edits are not protected,
so avoid editing the file while launching. Unchanged configs are not rewritten.
Symlinked, hard-linked, and non-owned config files are rejected.

The launcher uses `$OPENCODE_CONFIG_DIR` instead of the default directory when
set. Project, managed, and explicit OpenCode settings can override the global configuration.
Only the current `providers` format is updated; legacy `provider` settings are
left untouched and are not migrated.

An already-running OpenCode 2 shared service may initially use a cached catalog;
its file watcher can refresh the catalog later. Run `opencode reload` after the
launcher writes the configuration, or pass
`-- --standalone` to launch a private OpenCode server with the updated config.
Reload rebuilds every loaded location and cancels pending permissions and forms
in all projects. The launcher does not reload the shared service automatically.
An explicitly selected `--server` may not use this local configuration at all.

#### Codex model switching

```bash
omlx launch codex
omlx launch codex_app
# Optionally select the initial model; other models remain available:
omlx launch codex --model your-model-id
```

Both integrations refresh a Codex model catalog from oMLX's available chat models,
so you can switch models with the CLI's `/model` selector or the desktop app's
model picker instead of selecting just one model before launch. Without `--model`,
oMLX uses the saved Codex integration model when available, otherwise the
oMLX default model (including its served alias). If neither is available,
it falls back to the first chat model returned by the server (favorites first).
The selected model starts loading in the background before Codex opens; launch
does not wait for loading to finish. Warm-up request failures produce a warning
without preventing launch, and normal inference can still load the model on demand.

The catalog preserves served aliases and exposed profiles, includes unloaded
models that oMLX can load on demand, and records each model's context window and
text/image input support. Embedding, reranking, audio, and image-generation models
are excluded when their type is available from the model status endpoint. If
status is unavailable, the public model listing supplies context limits and input
support defaults to text-only. Models with native reasoning-effort metadata
advertise their supported levels. Models without it accept `low`, `medium`, and
`high` as compatibility values; templates without effort controls ignore these
values, and existing thinking defaults remain unchanged. This also lets Codex
Desktop's low-effort background title generator prefer the launch-default model
instead of loading another checkpoint solely for its effort metadata.

Codex App configuration rewrites preserve user-set
`model_auto_compact_token_limit` and `model_post_turn_compact_threshold_percent`
in `config.toml`, including on subsequent launches. Set these to compact earlier
if local memory constraints require extra headroom. These are global Codex
settings, not per-model limits. Each catalog entry records the server's effective
context window as both its context window and override ceiling, with an explicit
auto-compaction threshold of 90% of that window (Codex's default). A lower
user-set compaction limit can trigger earlier compaction. Relaunch Codex after
changing server context limits; already-running sessions can retain older model
metadata.

Deferred tool loading is opt-in. Start the server with `--responses-tool-search`
(or set `server.responses_tool_search` to `true` in `settings.json`), then relaunch
Codex through oMLX to refresh its `supports_search_tool` catalog capability.
Deferred function schemas stay out of the model prompt until discovered.
Hosted `tool_search` runs BM25 search on the server (eight results by default);
explicit `execution: "client"` searches are handed back to Codex. Loaded tools
remain available through `previous_response_id` chains or replayed
`tool_search_output` history. With the setting off, declared functions remain
eagerly loaded and the catalog does not advertise search support.

Requires a Codex version supporting
[`model_catalog_json`](https://developers.openai.com/codex/config-reference/#model_catalog_json).
The catalog is loaded at startup: relaunch through oMLX after adding or removing
models, changing aliases, or updating model settings. Restart an already-running
desktop app to apply the refreshed configuration. The CLI uses process-scoped
provider/catalog overrides without changing your `config.toml`; the desktop
integration backs up and updates that file as before. A custom `CODEX_HOME` is
respected, and oMLX's generated catalogs do not overwrite other catalog files.

#### Copilot CLI model switching

Run `omlx launch copilot` or `omlx launch copilot --model your-model-id`.
Like Codex, Copilot starts with the saved integration model, the oMLX default,
or the first available chat model, and its `/model` picker can switch among
the server's chat models. The launch-time provider registry includes per-model
context limits, image support and available reasoning-effort levels; relaunch
to refresh it after model changes. Explicitly selected models start loading in
the background. When a context limit is unavailable, the registry uses a
32,768-token fallback; this does not increase a model's actual capacity.

oMLX runs Copilot in offline mode using the Responses API and stores its
provider in the CLI's `providers.json` (`~/.copilot/providers.json`, or the
file named by `COPILOT_PROVIDERS_CONFIG`). Relaunches refresh only the
omlx-owned provider/model entries; providers and models you configured
yourself are preserved, and the previous file is backed up before rewriting.
The file is kept at `0600` because it contains the server's bearer token in
plaintext, and it remains after Copilot exits so later CLI sessions can use
the models. This requires a Copilot CLI version supporting `providers.json`.
User-specified global context/reasoning overrides in CLI configuration can still
take precedence over catalog metadata; the desktop integration clears these
overrides so limits follow the selected model.

### Performance Benchmark

One-click benchmarking from the admin panel. Measures prefill (PP) and text generation (TG) tokens per second, with partial prefix cache hit testing for realistic performance numbers.

<p align="center">
  <img src="docs/images/benchmark_omlx.png" alt="oMLX Benchmark Tool" width="720">
</p>

### macOS Menubar App

Native Swift / SwiftUI menubar app (not Electron). Start, stop, and monitor the server without opening a terminal. Includes [local usage history](docs/usage-analytics.md) with per-model totals and an hourly heatmap, persistent serving stats (survives restarts), auto-restart on crash, and built-in auto-update.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.51.54.png" alt="oMLX Menubar Stats" width="400">
</p>

### API Compatibility

Drop-in replacement for OpenAI and Anthropic APIs. Supports streaming usage stats (`stream_options.include_usage`), llama.cpp-style prefill progress (`return_progress`), Anthropic adaptive thinking, and vision inputs (images as base64 or URL, video as base64).

| Endpoint | Description |
|----------|-------------|
| `POST /v1/chat/completions` | Chat completions (streaming) |
| `POST /v1/completions` | Text completions (streaming) |
| `POST /v1/messages` | Anthropic Messages API |
| `POST /v1/embeddings` | Text embeddings |
| `POST /v1/rerank` | Document reranking |
| `POST /v1/systemone` | Typed decisions with decision models or chat models (TypeSafe System One) |
| `POST /v1/images/generations` | Image generation |
| `POST /v1/images/edits` | Image editing |
| `POST /v1/videos` | Create a local video generation job |
| `GET /v1/videos`, `GET /v1/videos/{video_id}` | List and poll video jobs |
| `GET /v1/videos/{video_id}/content` | Download a completed MP4 |
| `DELETE /v1/videos/{video_id}` | Delete a completed or failed video |
| `GET /v1/models` | List available models |
| `GET /v1/models/{model_id}` | Retrieve one model |
| `POST /v1/audio/transcriptions` | Speech-to-text, including speaker labels when supported |
| `WS /v1/realtime` | Spoken conversations, including full-duplex audio with Haru |
| `POST /tokenize`, `POST /detokenize` | vLLM-compatible tokenizer API (also under `/v1`); embedding models take `prompt` only |

The admin API for settings, models, downloads, quantization, and benchmarks takes the main API key as a Bearer token and also works in headless mode. See [Admin API](docs/admin-api.md).

#### Generate video locally

Install the optional video runtime with `uv sync --extra video`. It pins
[mlx-video](https://github.com/Blaizzy/mlx-video/tree/87db56a51758fefb748a359b90a5283bb8ba4837).
Two model families share this backend. Wan2.1 and Wan2.2 serve
text-to-video, image-to-video, and TI2V checkpoints. LTX-2 and LTX-2.3
serve text-to-video and image-to-video.

In the web chat, select a chat model that supports tool calls and ask it
to generate a video. Video tools appear when oMLX has a visible video
model, `mlx-video`, `ffmpeg`, and `ffprobe`. For image-to-video, attach a
source image or reuse an image from the conversation. The chat returns a
queued job without waiting for generation. Use **Check status** on the
job card, then **Download MP4** when the video is ready.

Convert the original Wan checkpoint into a separate model directory before
serving it. Conversion needs PyTorch; inference does not:

```bash
uv run --extra video --with torch python -m mlx_video.models.wan_2.convert \
	--checkpoint-dir ~/.models/Wan-AI/Wan2.2-TI2V-5B \
	--output-dir ~/.models/Wan-AI/Wan2.2-TI2V-5B-MLX
```

The converted directory needs `config.json`, `t5_encoder.safetensors`,
`vae.safetensors`, and either `model.safetensors` or both noise-model files.
Provision the backend's tokenizer before inference with
`uv run --extra video python -c 'from transformers import AutoTokenizer; AutoTokenizer.from_pretrained("google/umt5-xxl")'`.
Video workers run offline and never convert or download model assets.
FFmpeg and FFprobe must be on `PATH`.

LTX-2 needs no conversion when you download a converted checkpoint such as
[prince-canuma/LTX-2-distilled](https://huggingface.co/prince-canuma/LTX-2-distilled).
Its Gemma text encoder must live in the checkpoint's `text_encoder/`
directory. Some converted repositories omit it; copy `google/gemma-3-12b-it`
there. A directory name containing `distilled` selects the two-stage distilled
pipeline, which needs the x2 spatial upscaler, sizes in multiples of 64, and
rejects `steps`, `guidance`, and `negative_prompt`. Other LTX directories use
the dev pipeline with sizes in multiples of 32. LTX audio is not generated.

Restart oMLX or refresh model discovery after conversion. Use the video model
ID returned by `/v1/models`, not a hosted Sora model name:

```bash
curl http://localhost:8000/v1/videos \
	-H "Authorization: Bearer $OMLX_API_KEY" \
	-F model=Wan2.2-TI2V-5B-MLX \
	-F 'prompt=A paper boat drifting across a quiet pond' \
	-F seconds=4 -F size=1280x704
```

Poll `/v1/videos/{id}` until `status` is `completed` or `failed`. Download
the MP4 from `/v1/videos/{id}/content`. Creation accepts JSON and multipart.
Multipart `input_reference=@frame.png` provides an initial image for I2V
or TI2V models. JSON accepts an `input_reference` image URL or data URI
through the same bounded image loader as image editing. File IDs are unsupported.

The routes follow the [historical OpenAI video jobs API](https://developers.openai.com/api/reference/resources/videos),
not Azure's older `/videos/generations/jobs` preview API. `seconds` accepts
`"4"`, `"8"`, or `"12"`. The local default size is `1280x704`.
Requested dimensions must satisfy the checkpoint's alignment and area limits;
Wan TI2V requires multiples of 32. Invalid sizes fail rather than silently
resize. Published MP4 duration exactly matches `seconds`.
`seed`, `steps`, `guidance`, and `negative_prompt` are local extensions.
Otherwise sampling defaults come from the converted checkpoint.

One video job runs at a time under model-pool admission. Each job uses an
isolated process; video weights reload per job rather than remaining resident.
Progress stays at 0 until completion because the backend has no progress callback.
Jobs and assets persist under `<base-path>/videos` until deletion.
Interrupted jobs become `failed` after shutdown or restart, without automatic
regeneration. The queue accepts up to 32 waiting jobs.
Remix, video edits, extensions, audio generation, thumbnails, and spritesheets
are not supported.

#### Full-duplex audio with Haru

With the `audio` extra installed, connect to `/v1/realtime?model=<model-id>` for
a local `higurashi-ai/Haru-4B` checkpoint. Use the ID from `GET /v1/models` and
send the API key as an `Authorization: Bearer` header if authentication is
enabled. `GET /v1/audio/voices?model=<model-id>&realtime=true` advertises
`capabilities.duplex: true`, the default instructions, and an empty voice list.
The built-in push-to-talk client does not use this protocol.

Send `input_audio_buffer.append` events with base64-encoded, mono, 24 kHz
little-endian PCM16 in `audio`. Pace the stream in real time and keep sending
silence when nobody speaks. Each append can carry up to one second of audio.
If the server cannot keep up with incoming audio, it reports an
`audio_buffer_limit` error and closes the session.
The server assembles 3,200-sample frames across appends and sends model audio
in the same format. Read output while sending input. The first append starts
one continuous response with `response.output_audio.delta` and
`response.output_audio_transcript.delta` events.

To replace Haru's default prompt, send `session.update` with
`session.instructions` before the first append. Instructions may contain
up to 8,192 characters. Leave `audio.input.turn_detection` set to `null`.
Haru does not emit voice activity or turn events and rejects
`input_audio_buffer.commit`, `response.create`, and
`conversation.item.truncate`. Named voices, tools, and images are unsupported.

Each loaded Haru model accepts one connection at a time. After 10 minutes
without an event, the server closes the connection. At the model's limit
of 27,000 output frames, about 60 minutes of audio, the server sends
`response.done` and closes the connection. `response.cancel` ends the entire
session. Reconnect to start another conversation. Haru is not available on
`POST /v1/audio/process`.

#### Transcription with speaker labels

Select an installed speech model that supports timed speaker attribution, such as VibeVoice-ASR or Nemotron 3.5 Transcribe. Send a multipart request with the model ID from `GET /v1/models`:

```sh
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer $OMLX_API_KEY" \
  -F "file=@meeting.wav" \
  -F "model=$MODEL_ID" \
  -F "response_format=diarized_json" \
  -F "chunking_strategy=auto"
```

The response includes text, the audio duration, and one segment per speaker turn with `speaker`, `start`, `end`, and `text`. Speaker labels are local to the recording.

Streaming is not supported, and `chunking_strategy` must be `auto` or omitted; the whole file goes to the model. Models without timed speaker labels, including Nemotron checkpoints without the CTC alignment files, return HTTP 400.

### Tool Calling & Structured Output

Supports all function calling formats available in mlx-lm, JSON schema validation, and MCP tool integration. Tool calling requires the model's chat template to support the `tools` parameter. The following model families are auto-detected:

| Model Family | Format |
|---|---|
| Llama, Qwen, DeepSeek, etc. | JSON `<tool_call>` |
| Qwen3.5 Series, Raon-1 mini | XML `<function=...>` |
| Gemma | `<start_function_call>` |
| GLM (4.7, 5) | `<arg_key>/<arg_value>` XML |
| MiniMax | Namespaced `<minimax:tool_call>` |
| Mistral | `[TOOL_CALLS]` |
| IFM K2 Horizon | XML or JSON inside `<ifm\|tool_calls>`. Requires `omlx[grammar]` |
| Kimi K2 | `<\|tool_calls_section_begin\|>` |
| Longcat | `<longcat_tool_call>` |

Models not listed above may still work if their chat template accepts `tools` and their output uses a recognized `<tool_call>` XML format. For tool-enabled streaming, assistant text is emitted incrementally while known tool-call control markup is suppressed from visible content; structured tool calls are emitted after parsing the completed turn.

A bare JSON, EBNF, or regex grammar constrains the answer from the first generated token, so `thinking_budget` is ignored. Configure a compatible `reasoning_parser` to combine constrained output with a separate, budgeted reasoning phase.

## Models

Point `--model-dir` at a directory containing MLX-format model subdirectories. Two-level organization folders (e.g., `mlx-community/model-name/`) are also supported. GGUF files in these folders are listed one model per file and run on an [external engine](docs/Splash.md#gguf-models).

```
~/models/
├── Step-3.5-Flash-8bit/
├── Qwen3-Coder-Next-8bit/
├── gpt-oss-120b-MXFP4-Q8/
├── Qwen3.5-122B-A10B-4bit/
└── bge-m3/
```

Models are auto-detected by type. You can also download models directly from the admin dashboard.

| Type | Models |
|------|--------|
| LLM | Any model supported by [mlx-lm](https://github.com/ml-explore/mlx-lm) |
| VLM | Qwen3.5 Series, GLM-4V, Pixtral, Nemotron Nano Omni / Super VL / Bolt, and other [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) models |
| OCR | DeepSeek-OCR, DOTS-OCR, GLM-OCR |
| Embedding | BERT, BGE-M3, ModernBERT, EmbeddingGemma, EmbeddingGemma 2, Qwen3-Embedding, Qwen3-VL-Embedding, SigLIP (text only) via [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) or native loaders |
| Reranker | ModernBERT, XLM-RoBERTa, Qwen3-Reranker, Qwen3-VL-Reranker |
| Decision | Clef, Clef-Flash, OpenJev, Decision 3.0 (d3, d3-flash, d3-mini, d3-nano, d3-lite, d3-edge) |
| Image | mlx-vlm models: Qwen Image 2.1/base/Turbo, FLUX.2 Klein, Mage-Flow, Ming-Image 0.1 Design, ERNIE-Image, Z-Image, Ideogram 4, Bonsai |

Embedding and reranker models load through mlx-vlm; the separate mlx-embeddings dependency is gone. NomicBERT checkpoints are no longer supported. SigLIP serves text embeddings only and rejects image inputs. Qwen3-VL-Embedding rejects inputs longer than 8192 tokens instead of truncating them.

### Flint

RecursiveSI Flint is a text-only MoE model served through native mlx-vlm
(`model_type: flint`), with reasoning and GLM-style XML tool-call parsing.
Discovery and integrations report text-only capabilities (`model_type: llm`)
while retaining `engine_type: vlm` for loading; image, audio, and video inputs
are not supported.
oQ supports resident calibration and layer-streamed calibration on the original
BF16 checkpoint, including routed/shared experts and normalized output-head
inputs. See [oQ Quantization](docs/oQ_Quantization.md).

### MiniCPM-V 4.7

`MiniCPM-V-4.7-35B-A3B` requires the complete native `minicpmv4_7`
implementation; it cannot be aliased to MiniCPM 4.6. The paired
`MiniCPM-V-4.7-35B-A3B-DSpark` checkpoint is a drafter, not an independently
served chat model. Support uses the existing chat, Anthropic Messages and
Responses APIs; no audio or image/video generation capability is implied.

The model and torch-free processor come from official **mlx-vlm**, pinned
to [commit `4319ef2`](https://github.com/Blaizzy/mlx-vlm/commit/4319ef2c837b7226b758c3dd69edda51b7079785)
(v0.7.10). The former full
vendored implementation and source-hash installation bridge have been removed.
This pin requires Python >=3.10, MLX >=0.32.4 and Transformers >=5.14;
oMLX retains its existing MLX pin and Transformers upper bound.

Small serving hooks in `omlx/patches/minicpm47.py` preserve request-local
positions, padded-prefill behavior and the existing MiniCPM GDN normalization,
including the official exact verifier. They also expose processor controls to
mlx-vlm's signature-based input dispatcher and resolve legacy ViT-merger
quantization paths through its per-model alias hook. The Qwen MTP constructor
leaves foreign subclasses, including MiniCPM, responsible for their own heads.
Vision packing uses the convolution's input dtype and the token embedding's
floating output dtype, not packed quantized token-table storage.
`omlx/speculative/minicpm_dspark.py` extends the official
DSpark drafter with oMLX's proposal-probability/confidence transport and fixed
paired-helper policy. The model, vision encoder, processor, checkpoint loading
and speculative cache transactions remain upstream implementations.
The official target uses normalized top-k routing; `norm_topk_prob=False`
is not supported.

Run `UV_PYTHON=python3.12 uv run --python python3.12 pytest tests/test_minicpm47.py tests/test_minicpm_pairing.py`
for isolated, offline CPU compatibility checks. These exercise tiny strict
HF/canonical/mixed-quantized checkpoints, processor/vision inputs, capture and
cache rollback, and real oMLX greedy/sampled DSpark generation with cancellation
and exception cleanup. Existing converted checkpoints and provenance checks
are preserved; no reconversion or metadata changes are required.
Tiny fixtures do not establish full-checkpoint or deployed GPU compatibility.

The optional `mm_processor_kwargs` request field controls compression and
slicing, separately from `chat_template_kwargs`:

```json
{
  "mm_processor_kwargs": {
    "downsample_mode": "4x",
    "max_slice_nums": 36
  }
}
```

`downsample_mode` accepts `"4x"` or `"16x"`; `max_slice_nums` must be a positive
integer. These controls can also be stored in per-model settings/profiles.
In the admin UI, open **Model Settings > MiniCPM Media** to edit them.
Choose **Default** for compression or clear the slicing limit to remove that
override. Saving a MiniCPM profile with both controls unset records processor
defaults explicitly rather than retaining previously applied media overrides.
Non-null request values override model settings, then checkpoint/processor
defaults. Omitted controls do not change existing defaults. The same effective
compression mode is used for preprocessing, canvas positions and encoding.
Advanced frame stacking (`stack_frames`) is deferred and rejected. Ordinary
video retains the existing frame limit and can be combined with images.

DSpark is explicitly opt-in through per-model `dflash_enabled: true` and
`dflash_draft_model` pointing to its existing local paired checkpoint. The
helper uses the target tokenizer and native sequential Markov proposals,
proposal probabilities and confidence outputs. Verification is fixed-width,
with at most eight proposals plus an anchor; confidence is observational, not
an adaptive controller. Unsupported adaptive modes, sampled batches, stochastic
XTC, constrained grammar decoding, sparse prefill, context-window truncation
and private SSD drafter caching fail
explicitly. Helper activation failures do not silently fall back to ordinary
generation.

Helper admission also checks source provenance, not just matching dimensions.
Original Hugging Face local-directory downloads must retain their
`.cache/huggingface/download/config.json.metadata`. Converted checkpoints
may declare their source in `config.json`:
`"omlx_source": {"repo_id": "...", "revision": "..."}`. The reviewed target
source is `openbmb/MiniCPM-V-4.7-35B-A3B` at
`4c7623a9326e0f74313bbc7292d852a9e3018a70`, and the helper source is
`openbmb/MiniCPM-V-4.7-35B-A3B-DSpark` at
`5facb75c251ffd524524a544c1f5fd97ba0d6c5c`.
Conversion metadata is an explicit origin declaration, not a cryptographic
certification of the trained tensors.

DSpark requests re-prefill the complete prompt because ordinary KV prefix
entries do not contain its target-layer capture history. Base serving without
DSpark retains normal prefix-cache behavior. MiniCPM vision-feature caching is
disabled until crop/position-equivalent reuse is proven. Original weights and
configs are not rewritten; full checkpoint admission and installed-runtime
validation require a separate memory-safe execution slot.

### Nemotron multimodal models

Support uses the official implementation merged in
[Blaizzy/mlx-vlm#2528](https://github.com/Blaizzy/mlx-vlm/pull/2528),
not a vendored architecture. The dependency pin above includes that merge and
requires MLX 0.32.4 or later.

| Family | Serving inputs | Native Lightning MTP |
|--------|----------------|----------------------|
| Nemotron-3 Nano Omni | Text, images, video; audio when the checkpoint includes `sound_config` | Only when native head tensors and configuration are present |
| Nemotron-3.5 Super VL | Text, images, video | Bundled head; singleton and batched verification |
| Nemotron-3.5 Bolt | Text, images, video | No bundled head |

These models use the existing chat, Messages, and Responses APIs. Image and
video inputs must use separate requests; each request accepts one video.
Native paired-frame processing, odd-frame duplication, and pruning are retained,
with an oMLX limit of 64 sampled frames. Pruned token IDs and embeddings share
one retained-position map. API prompt usage reports the original processor token
count; scheduling and cache positions use the compacted length. Cross-request
prefix reuse is disabled for pruned video and native MTP because a KV entry alone
cannot restore their complete media/head history. Audio identities are included
in cache keys even when clips have identical lengths.

Enable **Lightning MTP**, not an external assistant-drafter setting, for Super VL.
Each request owns its native full-prompt head initialization. Batched verification
commits at the earliest mismatch, stop, or token-budget boundary across the
cohort, using the native recurrent-cache rollback transaction.
Grammar-constrained and XTC late joins wait for the active native MTP cohort to
finish; compatible requests still join its batched verification. This preserves
live media-conditioned caches and queued tokens without text-only replay.
Native full-prompt MTP requests cannot be requeued under memory pressure; the
existing abort path applies rather than restarting without their media/head history.

The existing `omlx.oq.quantize_oq_streaming()` Python API and admin oQ/oQe workflow accept floating-point
sources and the native mixed ModelOpt NVFP4/FP8 source format (including NVIDIA's
Super VL NVFP4 export). Per-expert global scales are folded before stacking,
and Bolt's heterogeneous layer geometry is preserved. ModelOpt sensitivity
measurement streams real source layers even when the full model fits in RAM.
Existing MLX affine quants are serving inputs, not supported requantization
sources. Exports remain multimodal: `text_only=True` is rejected before creating
output. With `preserve_mtp=True`, the native head is exported to an associated
`mtp/` sidecar using the official splitter's native format: ModelOpt FP8
projections expand to floating point, while NVFP4 stays packed. The head is not
oQe-calibrated, converted to the target's oQ recipe, or included in its
bit-allocation budget. Size estimates count the exported sidecar
once, including FP8 expansion and FP32 global scales. The official splitter can
hold the complete head in memory.
For sources larger than available RAM, oQe automatically streams native decoder
layers from the original checkpoint for calibration instead of using a lossy
proxy. Explicit `stream_calibration=True` also selects this path for smaller
sources; heterogeneous Bolt layers retain their individual geometry and routing.
Calibration uses the built-in text corpus; vision modules retain the weight-only
oQ recipe rather than image/audio calibration. `oq_imatrix_report.json` records
applied statistics and missing entries; this is not a quality claim.

Coverage includes complete tiny native oQ/oQe checkpoint conversion, strict
reload, mixed-source reconstruction, media alignment, and batched MTP lifecycle
tests. It is not evidence of full-size checkpoint inference, conversion quality,
or performance; those require separate model-specific validation.

### Image model discovery and manifests

Chat at `/admin/chat` includes image tools without a separate image tab.
Ask which image models are available, request an image, or upload an image
and ask for an edit. Text-only chat models can use these tools without
receiving image bytes. Vision models retain their normal image inputs.
Chat omits image tools when the request model reports no tool-calling support.
Chat refreshes unavailable tool support before each new prompt, so loaded
diffusion models can enable image tools without reopening the tab.
Generated images appear inline with download and reuse controls. Reuse
inserts an explicit image reference into the composer for a later edit.
Branching a conversation updates references to copied images for the new chat.
These references are identifiers, not URLs; references in assistant Markdown
render as text, while the tool result contains the image preview.
Chats and uploaded, generated, and MCP images are saved locally in the browser's
IndexedDB storage. Reloaded images remain available for VLM prompts and edits.
Branches own their copied images. Deleting a chat, truncating messages, or
removing a variant removes images no longer owned by that history.
If the history limit would discard an active chat, saving reports a warning
instead; live messages and images remain available for export.
Failed saves remain available for a later retry. If deleting or clearing history
fails, messages received before cancellation remain available for export.
Canceled inference does not restart. Clearing removes only the chats present
when it starts, so chats created while storage is busy remain available.
Download chats includes image bytes in the JSON archive; importing older JSON
archives remains supported. Images stripped by older versions cannot be recovered.
Temporary chats are not saved. Browser storage is not a backup and can be cleared
by the browser or user. Export important chats, especially after a storage warning.
Image inference has a ten-minute browser deadline. Stop prevents later
tool results and follow-up chat requests, but does not guarantee immediate
GPU preemption.

Image generation and editing use the core mlx-vlm dependency. oMLX asks
mlx-vlm whether each local diffusion checkpoint supports generation, editing,
or both. Checkpoint metadata can identify models in renamed directories.
The fork's alias registry does not restrict which families or tasks can be
discovered.

Requests override manifest sampling defaults. Otherwise mlx-vlm resolves
sampling defaults from the loaded model. oMLX does not patch mlx-vlm request
dataclasses or keep a separate family sampling-default table.
With `size=auto`, generation uses mlx-vlm's default request size of 512×512;
editing leaves size selection to the model. Explicit output sizes cannot
exceed 4,194,304 pixels. Edit inputs use a private OS temporary directory
per request, removed after inference or after a cancelled worker finishes.

The fork retains `omlx-image-model.json` for explicit family or task
declarations and per-checkpoint defaults. Add it in a model subdirectory
to expose an mlx-vlm image model through `/v1/images/generations` or
`/v1/images/edits`:

```json
{
  "backend": "mlx-vlm",
  "base_model": "flux2-klein-4b",
  "task": ["generation", "edit"],
  "model_path": ".",
  "default_steps": 28,
  "default_guidance": 3.5,
  "default_image_strength": 0.4,
  "estimated_size": 4294967296
}
```

`model_path`, defaults, and `estimated_size` are optional. When
`estimated_size` is omitted, oMLX uses the local `model_path` size when
available, otherwise a conservative family estimate for memory accounting.
`quantize` is not a valid image manifest setting because mlx-vlm loads the
checkpoint's native weight format directly.

Supported `base_model` aliases include FLUX.2 Klein 4B/9B/base/KV variants
(generation and multi-image edit), Mage-Flow base/aligned/turbo and their edit
variants, Z-Image and Z-Image Turbo, ERNIE-Image and ERNIE-Image Turbo,
Ming-Image 0.1 Design (generation only), Ideogram 4 FP8, and Bonsai Ternary.
The original `Ming-Image-0.1-Design` and quantized variants (such as
`Ming-Image-0.1-Design-mxfp8`) are discovered without a manifest when placed
under the model directory. Native sampling defaults are 12 steps and guidance 1.0;
the output PNG retains its alpha channel. Z-Image
and ERNIE-Image edit modes require
exactly one source image; masks are not supported by the current mlx-vlm image
families.

Qwen Image **2.1 base and 2.1 Turbo** support generation and reference-image
editing. Local multi-component checkpoints are detected from their 2.1
pipeline/transformer/VAE configuration, even after renaming the directory;
a Qwen-looking folder name alone is not sufficient. Older Qwen Image/Edit
architectures are not included in this support. Explicit manifests can use
`qwen-image-2.1` or `qwen-image-2.1-turbo`.

The saved Turbo recipe has eight denoising steps and guidance 1.0. Schedule
precedence is **request `sigmas` > checkpoint `sample_sigmas` > generated
schedule from `steps`**. Setting only `steps`, including a manifest default,
does not replace a saved checkpoint grid. Base checkpoints without saved
grids keep 30 generation steps or 40 editing steps. Finite positive guidance
overrides remain supported.

Custom sigma grids are an API extension, not a chat tool option. Supply a
nonempty, finite, strictly descending JSON array in `(0, 1]`, without terminal
zero; the scheduler applies the checkpoint's shift settings and appends the
terminal zero. For multipart edits, encode the `sigmas` form field as a JSON
array, for example `[1, 0.8, 0.4]`. Each response image includes the backend's
effective `steps` and `guidance` when available, plus its actual output size.
Chat tool results include the actual result steps when the backend returns them.

Qwen 2.1 editing conditions on all supplied reference images; the existing
API/UI upload limits still apply. With automatic size, the backend selects
the output aspect from the last resized reference. Qwen does not implement
mask editing, `image_strength`, or an alternative `scheduler` selection;
explicit unsupported options are rejected rather than ignored.

The Qwen image compatibility patch temporarily backports a local mlx-vlm commit
`9a200804c81b98fd420d1f8a064a6824cec76f4f`'s saved-grid,
static-shift, effective-default/result, and nested processor-config fixes.
It activates for recognized Qwen checkpoints before discovery probes or loading,
refuses unknown upstream source shapes, and
does nothing when the complete native fix is present. Remove the backport once
oMLX's mlx-vlm pin contains the complete fix, retaining registry/API/UI wiring
and regression tests. Full-checkpoint generation/edit validation and deployment
are separate from weight-free tests and require a coordinated GPU memory
budget; no checkpoint conversion or modification is needed.

The source revision above is not yet published in the upstream repository.
The checked-in hunks contain the exact before/after source and AST fingerprints,
normalized across Python versions by omitting only empty type-parameter fields.
Nonempty type parameters and other source changes still affect the fingerprint.
The hunks can be verified without that local commit. Against a public
`Blaizzy/mlx-vlm` checkout containing the original backport base
`4f4634bb813c0298cb1467bed2e957526c71d0b4`, run:

```bash
uv run --python python3.12 python \
  omlx/patches/mlx_vlm_qwen_image_compat/generate_backport.py \
  --source-repo /path/to/mlx-vlm \
  --verify-from-base
```

This reconstructs each target from the public base, verifies every hunk's unique
context and the resulting AST fingerprint, and does not change any files.
To regenerate the backport, a checkout containing the local source commit is
required:

```bash
uv run --python python3.12 python \
  omlx/patches/mlx_vlm_qwen_image_compat/generate_backport.py \
  --source-repo /path/to/mlx-vlm \
  --source-revision 9a200804c81b98fd420d1f8a064a6824cec76f4f
```

## CLI Configuration

```bash
# Managed background server (macOS app or Homebrew install)
omlx start
omlx stop
omlx restart

# Start with default settings (memory guard tier = balanced, manage via admin UI)
omlx serve --model-dir ~/models

# Choose a memory guard tier at startup
omlx serve --model-dir ~/models --memory-guard safe

# Set a custom memory guard ceiling in GB
omlx serve --model-dir ~/models --memory-guard-gb 48

# Enable SSD cache for KV blocks
omlx serve --model-dir ~/models --paged-ssd-cache-dir ~/.omlx/cache

# Set in-memory hot cache size
omlx serve --model-dir ~/models --hot-cache-max-size 20%

# Adjust max concurrent requests (default: 8)
omlx serve --model-dir ~/models --max-concurrent-requests 16

# With MCP tools
omlx serve --model-dir ~/models --mcp-config mcp.json

# HuggingFace mirror endpoint (for restricted regions)
omlx serve --model-dir ~/models --hf-endpoint https://hf-mirror.com

# API key authentication
omlx serve --model-dir ~/models --api-key your-secret-key
# Localhost-only: skip verification via admin panel global settings

# Network access requires authentication
omlx serve --model-dir ~/models --host 0.0.0.0 --api-key your-secret-key

# Inference and admin APIs only, without the web UI (not saved to settings)
omlx serve --model-dir ~/models --headless
```

The default SSD cache limit, `auto`, uses 50% of the sum of free disk space and existing SSD cache files, including GDN sidecars. The budget is refreshed during use and does not shrink simply because the cache grows or the server restarts. Other disk usage can change the budget. Set `--paged-ssd-cache-max-size 20GB` for a fixed limit.


Most settings can also be configured from the web admin panel at `/admin`. Settings are persisted to `~/.omlx/settings.json`, and CLI flags take precedence.
Set the main API key before changing the server host to a LAN address or `0.0.0.0`, or save both settings together. oMLX refuses to start on any non-loopback address without a main API key. "Disable all authentication" (`skip_api_key_verification`) turns off both inference and admin authentication, so it stays restricted to loopback-only binds.

For keyless inference on a network bind, turn on "Allow inference without API key" in the web admin settings or the Security screen of the macOS app. It sets `auth.allow_unauthenticated_inference`, defaults to `false`, and applies without a restart. This allows anyone who can reach the server to use inference (including stored Responses and audio), MCP tools, and web search. Management endpoints still require the main API key or an admin login.

<details>
<summary>Architecture</summary>

```
FastAPI Server (OpenAI / Anthropic API)
    │
    ├── EnginePool (multi-model, LRU eviction, TTL, manual load/unload)
    │   ├── BatchedEngine (LLMs, continuous batching)
    │   ├── VLMEngine (vision-language models)
    │   ├── EmbeddingEngine
    │   ├── RerankerEngine
    │   └── DecisionEngine
    │
    ├── ProcessMemoryEnforcer (total memory limit, TTL checks)
    │
    ├── Scheduler (FCFS, configurable concurrency)
    │   └── mlx-lm BatchGenerator
    │
    └── Cache Stack
        ├── PagedCacheManager (GPU, block-based, CoW, prefix sharing)
        ├── Hot Cache (in-memory tier, write-back)
        └── PagedSSDCacheManager (SSD cold tier, safetensors format)
```

</details>

## Development

### Build commands

| Command | What it does |
|---|---|
| `make install` | Editable install of the server and the web UI, then the native custom kernels |
| `make install-no-kernels` | The same without the kernels, for machines without full Xcode |
| `make mcp` | Add MCP (Model Context Protocol) support |
| `make dev` | Same as `make install`, with dev tools (`make dev-no-kernels` skips the kernels) |
| `make kernels` | Delete any built native custom kernels, compile them again in place, and check that each one loads |
| `make web` | Rebuild the web UI CSS and normalize the translation files |
| `make app` | Stage a runnable `oMLX.app` with freshly compiled native custom kernels |

The native custom kernels need full Xcode with the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`).

### CLI Server

```bash
git clone https://github.com/jundot/omlx.git
cd omlx
make dev
pytest
```

### Web UI

The web admin UI lives in `apps/omlx-web/` and ships in the same package, so `make dev` installs it too. After editing its templates, JavaScript, or translations, run `make web` to rebuild the CSS and normalize the translation files.

### macOS App

The native SwiftUI app lives at `apps/omlx-mac/`. Requires Xcode 26.5+ and Python 3.11+. venvstacks is declared as a dev dependency so `make dev` (or `uv sync --dev`) brings the pinned version in. The build script also falls back to `uvx venvstacks` or `pipx run venvstacks` if you prefer a host-global tool runner.

```bash
# Stage a runnable oMLX.app (xcodebuild + venvstacks Python layers + native kernels + ad-hoc sign)
make app

# Result lands at apps/omlx-mac/build/Stage/oMLX.app
open apps/omlx-mac/build/Stage/oMLX.app

# Force a fresh venvstacks rebuild (otherwise it's cached by fingerprint)
apps/omlx-mac/Scripts/build.sh release --rebuild-donor
```

First cold build takes 10–20 minutes (venvstacks Python layer assembly). Subsequent builds reuse the cached `packaging/_export/` and finish in about 4 minutes. See [packaging/README.md](packaging/README.md) for the layer configuration and [apps/omlx-mac/](apps/omlx-mac/) for the Swift sources.

## Contributing

Contributions are welcome! See [Contributing Guide](docs/CONTRIBUTING.md) for details.

- Bug fixes and improvements
- Performance optimizations
- Documentation improvements

## License

[Apache 2.0](LICENSE)

## Acknowledgments

- [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) by Apple
- [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) - Vision-language model inference on Apple Silicon
- [vllm-mlx](https://github.com/waybarrios/vllm-mlx) - oMLX started from vllm-mlx v0.1.0 and evolved significantly with multi-model serving, tiered KV caching, VLM with full paged cache support, an admin panel, and a macOS menu bar app
- [venvstacks](https://venvstacks.lmstudio.ai) - Portable Python environment layering for the macOS app bundle
- [dflash-mlx](https://github.com/bstnxbt/dflash-mlx) - Block diffusion speculative decoding on Apple Silicon
- [MTPLX](https://github.com/youssofal/mtplx) - Lightning MTP's verify-shape Metal kernels are powered by MTPLX by Youssof Altoukhi, which also inspired the depth-k pipeline
- [mlx-serve](https://github.com/ddalcu/mlx-serve) - Qwen GDN and QSA kernels (one via its mlxfast-challenge port) and the Linux helper's expert kernels and MLX CUDA patches are adapted from its MIT-licensed code
- [TensorFold](https://github.com/ashhart/TensorFold) - The Linux helper's sparse-attention and Gated DeltaNet CUDA kernels for MiniMax M3, GLM-5.3 and Qwen3.8 Flash-Next are adapted from its Apache-2.0 kernels
- [Splash](https://github.com/incoai/splash) - The verify-shape linear and attention kernels and GGUF tokenizer loading are adapted from its Apache-2.0 code, and it can serve models as an external engine
- [SiliconScope](https://github.com/kennss/SiliconScope) - The menu bar statistics take their design and rendering approach from SiliconScope by Kennt Kim, which also inspired the energy-efficient re-render gating
- [m5gpu](https://github.com/beamivalice/m5gpu) - The GPU power limit writes the AGX GPU power target that m5gpu by beamivalice documented (`SetMaxGPUAbsolutePower` with `AbsoluteTarget`, and `-1000` to remove it)
- [ming-tts-serve](https://github.com/sbusso/ming-tts-serve) - Ming-3.0-tts's pipelined decode loop follows Stéphane Busso's ming-tts-serve, and its fused DiT kernels are adapted from ming-tts-serve's MIT-licensed `ming_fused.zig`
- [Wikipedia](https://www.wikipedia.org) - Parts of the built-in oQ and oQe calibration text are truncated excerpts of Wikipedia articles, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
