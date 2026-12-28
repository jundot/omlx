# Splash engine

[Splash](https://github.com/incoai/splash) runs Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.5-122B-A10B (Ornith-1.5-122B), Qwen3.8-Flash-Next, Flint, Inkling-2-Mini, Qwen4-35B-A3B, Muse-Glimmer-1.5-30B and NemoChonk-Nano-95B-A7B (Mistral 5 Nano) on its own Metal engine with DFlash2 speculative decoding. oMLX can serve a model through Splash as an external engine instead of its in-process MLX engines, including GGUF files, which only an external engine runs. The model stays in oMLX's model list, API, dashboard and usage statistics like any other; Splash does the inference in its own process.

## Setup

1. Install Splash 1.3.0 or later (1.4.0 or later for Flash-Next, 1.4.1 or later for Ornith-1.5-122B and Flint, 1.7.3 or later for Inkling-2-Mini, 1.7.6 or later for Qwen4-35B-A3B, 1.9.0 or later for Muse-Glimmer-1.5-30B, 1.9.3 or later for NemoChonk-Nano-95B-A7B):

   | Build | Launcher | Macs | Install |
   | --- | --- | --- | --- |
   | Splash (official) | `splash` | M3 or later | `brew install incoai/tap/splash` |
   | Splash M1 | `splash-m1` | M1 and M2 as well | `install-m1.sh` from [paperniuk/splash releases](https://github.com/paperniuk/splash/releases) |

2. Open **Settings → Integrations → External engines**. oMLX looks for the launcher on `PATH`, then in `/opt/homebrew/bin`, `/usr/local/bin` and `~/.local/bin`, preferring Splash M1 on M1/M2 Macs and the official build elsewhere. When it finds one, the card shows its path and version. Otherwise, enter the launcher's path there (a source checkout's `./splash`, for example).
3. Download the DFlash2 draft Splash pairs with the model's family into a model directory: `incoai/Qwen3.8-27B-DFlash2` (`z-lab/Qwen3.8-27B-DFlash2` holds the same weights), `incoai/Qwen3.6-35B-A3B-DFlash2`, `incoai/Ornith-1.5-122B-DFlash2` (for every Qwen3.5-122B-A10B model), `incoai/Qwen3.8-Flash-Next-DFlash2`, `incoai/Flint-DFlash2`, `incoai/Inkling-2-Mini-DFlash2`, `incoai/Qwen4-35B-A3B-DFlash2`, `meta-models/Muse-Glimmer-1.5-30B-assistant` or `tlwu/NemoChonk-Nano-95B-A7B-DFlash2`. The model's **Model Settings → Advanced** offers a button that downloads it.
4. In the model's **Model Settings → Advanced**, turn on **Use external engine** and pick Splash. A GGUF model has it on already.

The toggle stays off, with the reason shown, until all of this is in place. The macOS app has the same settings under Integrations and the model's Advanced tab. In the model list, a model Splash can serve carries a Splash badge.

## What runs on Splash

Quantized checkpoints of the families Splash supports:

- MLX checkpoints with affine quantization. Splash 1.3.0 (and Splash M1 1.3.0) serves affine 4-bit/group-64 checkpoints, for example `mlx-community/Qwen3.8-27B-4bit`. Splash 1.3.1 also serves mixed-bit checkpoints, and checks the bit widths itself when it loads the model.
- GGUF files, for example a variant of `unsloth/Qwen3.8-27B-GGUF` (see [GGUF models](#gguf-models)). Splash checks the file's tensor types itself. Split GGUFs (`-00001-of-0000N`) need Splash 1.4.0 or later and all parts in the same folder.
- Splash 1.3.2 also serves NVFP4 and FP8 checkpoints from NVIDIA Model Optimizer and compressed-tensors, for example `nvidia/Qwen3.8-27B-NVFP4` and `unsloth/Qwen3.8-27B-NVFP4`.
- Qwen3.8-Flash-Next GGUFs need Splash 1.4.0 or later, for example the Q2_0 variant of `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` or an Unsloth GGUF. Flash-Next MLX checkpoints do not run on Splash. Its DFlash2 draft is `incoai/Qwen3.8-Flash-Next-DFlash2`.
- Qwen3.5-122B-A10B models, such as Ornith-1.5-122B, need Splash 1.4.1 or later, as MLX checkpoints (`ornith-ai/Ornith-1.5-122B-MLX-4bit`, with its vision tower) or GGUFs (`unsloth/Ornith-1.5-122B-GGUF`, with a vision projector for image input). Their DFlash2 draft is `incoai/Ornith-1.5-122B-DFlash2`.
- Flint GGUFs need Splash 1.4.1 or later, for example a variant of `unsloth/flint-GGUF`. Flint MLX checkpoints, such as `mlx-community/flint-mixed-3-4bit`, need Splash 1.7.1 or later. Flint has no vision tower, so it always serves text only. Its DFlash2 draft is `incoai/Flint-DFlash2`.
- Inkling-2-Mini needs Splash 1.7.3 or later, as GGUFs (`unsloth/Inkling-2-Mini-GGUF`, with a vision projector for image input), MLX conversions such as `mlx-community/Inkling-2-Mini-4bit`, or the original mixed NVFP4/MXFP8 weights in `thinkingmachines/Inkling-2-Mini`. Its draft is `incoai/Inkling-2-Mini-DFlash2`.
- Qwen4-35B-A3B needs Splash 1.7.6 or later, as MLX checkpoints such as `mlx-community/Qwen4-35B-A3B-4bit`, with the tokenizer files in the model folder or in the original release's `tokenizer-compat/` directory, or as GGUFs (`unsloth/Qwen4-35B-A3B-GGUF`, with a vision projector for image input). Its native context is 1,048,576 tokens, without YaRN. Its draft is `incoai/Qwen4-35B-A3B-DFlash2`.
- Muse-Glimmer-1.5-30B needs Splash 1.9.0 or later, as the BF16 release `meta-models/Muse-Glimmer-1.5-30B`, its packed INT4 or NVFP4 checkpoints, MLX conversions such as `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`, or GGUFs (`meta-models/Muse-Glimmer-1.5-30B-GGUF`, with a matching projector for image and video input). Its native context is 1,048,576 tokens, without YaRN. Its draft is `meta-models/Muse-Glimmer-1.5-30B-assistant`.
- NemoChonk-Nano-95B-A7B (Mistral 5 Nano) needs Splash 1.9.3 or later, as MLX conversions using `model_type: "mistral_large5"` such as `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` (excluding oQh checkpoints) or as GGUFs (`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`, `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`, with a matching Pixtral projector for image input). Its native context is 1,048,576 tokens, without YaRN. Its draft is `tlwu/NemoChonk-Nano-95B-A7B-DFlash2`.
- MoE GGUFs pruned to fewer routed experts than their family need Splash 1.4.1 or later, for example `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`, which keeps 256 of Flash-Next's 512 experts. The expert count must be a multiple of 8; Splash checks the rest when it loads the file. Pruned MLX checkpoints do not run on Splash.

Prebuilt Splash packages (`incoai/*-Splash`) are not supported; Splash 1.3.1 replaced them with the MLX checkpoints above. The model downloader refuses them and names the MLX model that holds the same weights.

## GGUF models

In the model downloader, the **GGUF only** view lists GGUF repositories. Downloading one opens its file list: check the GGUF to download, and its vision projector (`mmproj-*.gguf`) is checked with it. Only the checked files are fetched, into `<model dir>/<owner>/<repo>/`.

oMLX lists each GGUF in a model directory, an organization folder (`<owner>/<repo>/`, as the downloader and LM Studio lay them out) or the Hugging Face cache as its own model, named by its file, for example `Qwen3.8-27B-UD-Q4_K_M`. Split GGUFs can also be in a folder named for their variant, such as `Q2_0/Model-Q2_0-00001-of-00002.gguf`. All parts must be present; a vision projector at the repository root is paired with them. Vision projectors, imatrix files, GGUF drafts and draft subfolders are not models. For each GGUF oMLX generates a folder under `<base path>/gguf` with a `config.json` derived from the file's header and links to the file and its projectors; for the Qwen families (Qwen4 included), Flint, Inkling-2-Mini, Muse Glimmer and NemoChonk the folder also holds the tokenizer the header defines. A GGUF runs only on an external engine: it never loads in oMLX's MLX engines, and `/v1/models` lists it only while an engine can serve it. Deleting a GGUF in the model manager removes its parts, and the folder goes with its last GGUF.

PLE variants such as `Q4-PLE8/` can keep their lookup table in a separately named last shard. oMLX groups the complete numbered set as one model and includes the variant name in its model ID, so `Q4-PLE4` and `Q4-PLE8` remain separate even when their body files have the same names. Pick any shard in the downloader to select the whole set and its projector.

## How it works

Splash finds models by Hugging Face repository ID in a Hugging Face cache. oMLX presents the model folder to it as an entry of a private cache under `<base path>/splash/hub`: a snapshot made of symlinks to the model's files. For a GGUF that is the GGUF and its projectors, and Splash reads the tokenizer and configuration from the GGUF itself. Splash starts with `--offline` against that cache, so it never downloads the model, and the files it reads are the ones in your model directory. The draft is passed with `--draft-model`.

On the first start Splash hashes the model files once (about one full read of the weights); later starts only check their sizes and times. A model folder that is itself a Hugging Face cache snapshot skips the hashing. Splash keeps its own selection links under `~/Library/Application Support/Splash/models/omlx/`.

Loading the model starts `splash serve` from the selected launcher on a free loopback port with a random API key, which travels in the environment rather than on the command line. Requests are forwarded to Splash's OpenAI-compatible API. Reasoning comes back inside `<think>` tags for oMLX's reasoning parser, and tool calls come back structured, so chat completions, the Responses API and the Anthropic Messages API all work. Text completions (`/v1/completions`) go to Splash's own text completions endpoint. The dashboard's active-models card shows Splash requests live (prefill progress from Splash's progress events, then generation speed), and the cache block lists Splash models next to MLX ones with Splash's own counters.

Unloading the model stops the Splash process. Splash runs in its own process group under a small watchdog shell: if oMLX exits without unloading, even from `kill -9`, the watchdog stops Splash within two seconds. Splash's log is in oMLX's log directory under `splash/`.

## Settings

| oMLX | Splash |
| --- | --- |
| Model's max context window, when set | `--max-context`, at most 256K for Flint and for Qwen models before Splash 1.4.0, and up to 1,010,000 for Inkling-2-Mini and for Qwen models from Splash 1.4.0 on, and 1,048,576 for Qwen4-35B-A3B, Muse-Glimmer-1.5-30B and NemoChonk-Nano-95B-A7B. Qwen models use YaRN past 256K, which changes answers at every length. When the memory budget cannot hold it, Splash fits the context to the budget |
| Integrations → Memory limit (empty: enough for the model's context window) | `--max-memory`, never more than the oMLX memory limit leaves free |
| Integrations → KV cache precision | `--kv-format` |
| Integrations → Activation precision (Splash 1.6.1+) | `--activations`, `auto` included; `bf16` pins attention to bf16 on M5 and later |
| Integrations → SSD cache, per Splash model (empty: the oMLX SSD cache size, 0: off) | `--max-cache-disk` with `--persistent-cache` under `<SSD cache dir>/splash/<model>/`; `--max-cache-disk 0` when it is 0 or the oMLX SSD cache is off (cache disabled or hot cache only) |
| Integrations → Neural Engine prefill | off adds `--disable-ane` |
| Integrations → Exact cached states (Splash 1.7.0+) | on adds `--cached-states exact`, which restores a cached recurrent state bit for bit instead of from int8 codes. A state takes about four times the memory and SSD space, and the SSD cache starts cold after a switch. Models without recurrent state are unaffected |
| Integrations → Concurrent requests (Splash 1.7.1+; Auto: Splash's default of 4) | `--max-concurrent-requests`, 1-8 before Splash 1.9.0 and 1-64 from that release on; requests beyond it wait in Splash's queue |
| Model's LoRA adapter (Splash 1.8.1+) | `--lora`; PEFT adapters only. With an older Splash the model does not load while an adapter is set |
| `reasoning_effort`, `enable_thinking: false` | `reasoning_effort` (`enable_thinking: false` becomes `none`); Flint and Inkling-2-Mini can still reason with thinking off |
| Anthropic `output_config.effort` | `reasoning_effort`, only at the levels Splash knows (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) and their aliases; a numeric effort is ignored, and `thinking: disabled` or `enable_thinking: false` makes it `none` |
| `response_format` (JSON object / JSON schema) | enforced by Splash itself, no prompt injection |

The SSD cache size is a limit for each Splash model, not a shared total. Each Splash process enforces it on its own folder, and a model's folder stays after the model unloads. Three Splash models with a 100 GB limit can therefore hold up to 300 GB, in addition to oMLX's own SSD cache. Left empty, every Splash model may use the whole oMLX SSD cache size (with `auto`, about half the free disk space), so set a size when you use more than one Splash model. The dashboard's SSD cache Delete button clears these folders too.

oMLX unloads idle models itself, so Splash starts with `--idle-release off`.

## Memory

The dashboard's SSD cache Delete button also clears Splash's persistent cache, including cache left by unloaded models. Idle Splash models unload first so their cache files can be removed safely; the next request loads them again. If a Splash model is serving a request, wait for it to finish before deleting the cache.

Splash spends whatever memory budget it gets beyond the weights on KV pages, and keeps the pages it no longer needs as a prefix cache. Its context window is the whole KV pool, and concurrent requests that outgrow the pool wait for pages. With the memory limit empty, oMLX sizes the budget for the model's context window: the weights, the draft, scratch and one window of KV pages (about 29 GB for Qwen3.8-27B at 256K with int8 KV). A larger limit gives the prefix cache more room.

When the memory left under the oMLX limit cannot hold the full window (a 32 GB Mac, say), Splash fits a shorter context to it, and oMLX takes that as the model's context limit: longer prompts get the usual context overflow error, and `/v1/models` reports the shorter `max_model_len`. Below the memory Splash needs for the weights and one request (about 18 GiB for Qwen3.8-27B), Splash cannot start.

After Splash starts, oMLX counts the budget Splash planned as the model's size, and the memory guard counts the Splash process's memory as oMLX's own. Loading other models therefore sees Splash's share, and evicting the Splash model frees it.

With Splash 1.4.0 or later, MoE models can stream their experts from SSD when they do not fit in memory, so Ornith-1.5-122B and NemoChonk-Nano-95B-A7B run within a 64 GB Mac's limit. Flash-Next can also stream its n-gram table, and spill active KV cache to SSD when a writable SSD cache has room. Flint keeps only its 14 full-attention layers' KV for the whole context; its other layers hold a 513-token window. Splash plans these stores within the memory limit oMLX passes; no extra oMLX setting is needed.

## Benchmarks

The admin benchmark runs on Splash models through Splash's chat API, with thinking off (Flint and Inkling-2-Mini may still reason), a unique prefix on every prompt so Splash's prefix cache cannot skew prefill, and the Splash process group's peak memory. Splash results are not uploaded to omlx.ai.

## Limits

- Text completions send the prompt as raw text, without the chat template. Nothing splits reasoning out of the reply, so the thinking budget does not apply to them.
- Image input works for checkpoints with a vision tower (`vision_config` in `config.json`): oMLX passes image parts through to Splash, in chat completions, the Responses API and the Anthropic Messages API. Flint and checkpoints without a vision tower start with `--language-only`. Muse-Glimmer-1.5-30B on Splash 1.9.0 also takes inline MP4 or QuickTime `video_url` parts. Splash does not read audio input.
- The other acceleration settings (MTP, DFlash, TurboQuant, ANE prefill, and so on) configure oMLX's MLX engines and do not apply while Splash serves the model.
