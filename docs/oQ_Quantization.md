# oQ: oMLX Quantization

oQ makes a full-precision model smaller. It comes in three grades.

| Grade | Format | Runs in | Choose it for |
|---|---|---|---|
| oQ | MLX affine | oMLX, mlx-lm, mlx-vlm, other MLX apps | Quick builds, widest compatibility |
| oQe (enhanced) | MLX affine, better rounding | Same as oQ | Better quality, still standard MLX |
| oQh (high precision) | oQh trellis codes | oMLX only | Best quality per size at low bits |

- oQ and oQe are standard MLX models. Any MLX app can load them.
- oQh is more accurate than oQe at the same size, most of all at 2 to 3.5 bits.
- Only oMLX can run oQh.

All grades are mixed precision. oQ measures each layer and gives more bits to the layers that need them. The total size stays close to the level you pick.

## Quick start

1. Open the admin dashboard and go to **Models > oQ Quantization**.
2. Pick a **Source Model** and an **oQ Level**.
3. Pick a **Precision**: oQ, oQe or oQh. oQe is the default. oQh shows only for models that support it.
4. Press **Start**. The queue shows progress and time left.

The output goes to your model directory, for example `Qwen3.5-9B-oQ4e`. Start with **oQ4e** for most models. For low bits, use oQh if your model supports it.

## Levels

| Level | Bits per weight | When to use |
|---|---|---|
| oQ2 | about 2.8 to 3.0 | Very large MoE models |
| oQ2.5 | about 3.1 to 3.3 | Large MoE models |
| oQ2.7 | about 3.25 to 3.35 | oQ2.5 with more 3-bit experts |
| oQ3 | about 3.6 to 3.8 | Tight memory |
| oQ3.5 | about 3.8 to 4.0 | oQ3 with 4-bit expert down projections |
| oQ4 | about 4.7 to 4.8 | Recommended default |
| oQ5 | about 5.5 to 5.7 | Higher quality |
| oQ6 | about 6.5 to 6.7 | Very close to the original |
| oQ8 | about 8.5 | Everything at 8-bit |

Size in GB is about parameters × bits per weight ÷ 8. A 9B model at oQ4 is about 5.6 GB. Use the 2-bit levels for large MoE models. Start dense models at oQ3 or higher.

## How it works

1. Reads the model one tensor at a time.
2. Measures how much the bits it plans for each layer change the model's next-token predictions.
3. Plans the bits. Sensitive tensors get extra bits.
4. Rounds and writes each tensor.

**oQe** rounds more carefully:

- It finds which input channels matter most (an imatrix).
- It picks scales that keep those channels accurate.
- It refits the scales by least squares.
- After writing, it checks each layer's output and fixes a few values.

The imatrix is saved in `.oqe_imatrix` and reused by later builds. On an M3 Ultra, Qwen3.5-9B takes about 7 minutes.

**oQh** uses the same bit plan but stores weights as trellis codes:

- It rotates each layer's input and output with Hadamard transforms.
- A GPU search turns each 16 x 16 tile into a short bit stream.
- Each tile's error is carried into the next tiles.
- Each planned width maps to a code of the same size, from 2 to 6 bits.
- Tensors planned at 8-bit become 6-bit codes. The saved bytes go to sensitive layers.

The file stays the size of the plan. Building takes longer than oQe, under an hour for Qwen3.5-9B on an M5 Ultra.

### What gets protected

- Output head and embeddings: 8-bit when the budget allows.
- MoE routers and norms: full precision.
- Shared-expert gates: 8-bit.
- Vision and audio encoders: not quantized.
- Routed experts: base bits. Some levels lift them by one bit.
- MTP heads (with **Preserve MTP weights**): kept at 4-bit or more.

### Calibration data

All calibration data ships with oMLX. Nothing is downloaded. It covers code, chat, tool calling, reasoning, and English, Korean, Chinese, Japanese, German, French and Spanish text. Sampling uses a fixed seed, so runs are repeatable.

## oQh

oQh stores weights as trellis codes. oMLX's own engine, built for Apple GPUs, handles them:

- A Metal tile search encodes the weights.
- Metal kernels decode them in decode, prefill and MoE.
- Qwen4, GLM-5.3 and DeepSeek V4.1 keep fused fast paths.

The code types follow the FITQ specification.

- **Models:** Qwen3.5, Qwen3.6, Qwen3.8, Qwen4, Qwen3.8-Flash-Next, GLM-5.3, DeepSeek V4.1, Hy4, Hy4-flash, ERNIE 5.5 Flash, Inkling 2 Mini, LFM3 (text only), Muse Glimmer 1.5 and RecursiveSI Flint.
- **Flint:** oQh encodes the routed experts. The dense layers, router and shared experts use the ordinary oQ plan. MoE expert offload supports Flint oQ, oQe and oQh v2 builds.
- **Other models:** oQh stops with an error that names the model type.
- **What changes:** every decoder linear the kernels can take, attention and experts alike.
- **What stays:** embeddings, the output head, routers, norms, MTP heads and a few odd-shaped tensors.
- **Levels:** oQh goes up to oQ6h. At oQ8 every target would take affine 8-bit anyway, so oQ8 builds use oQe.
- **Spare bytes:** when targets reach the top trellis code with bytes to spare, as at oQ6h, those bytes turn whole blocks into 8-bit, affine or the source's own 8-bit format. Attention blocks go first, then the MoE blocks of the most sensitive layers.
- **FP4 sources:** DeepSeek V4.1 and ERNIE 5.5 Flash take oQh below oQ4 only.
- **Inkling 2 Mini:** only the routed experts change. From oQ4 up, the experts the release ships in NVFP4 stay as they are.
- [MoE expert offload](experimental/MoE_Expert_Offload.md#supported-models) supports oQh v2 builds with trellis experts, including Qwen4 builds with affine expert layers and Inkling 2 builds with NVFP4 expert layers.
- **A8 prefill:** dense Qwen3.5-type builds and the experts of DeepSeek V4.1 builds support it on M5 and newer. The activations are quantized after the input rotation. Other MoE builds do not support it.
- **Not supported:** mlx-lm, mlx-vlm, Splash, ANE prefill and cluster tensor parallel.
- **Older builds:** oQh version 1 models still load.

| Model | Level | Size | oQh v1 KL | oQh KL |
|---|---|---|---|---|
| Qwen3.5-9B | oQ2.5 | 3.8 GB | 0.118 | 0.061 |

KL divergence from the original on general text (FLORES). Lower is better. Same plan and size.

## Options

| Option | What it does |
|---|---|
| oQ Level | Size and quality level |
| Precision | oQ, oQe (default) or oQh. oQh runs only in oMLX |
| Text Only | Drops the vision encoder |
| Preserve MTP weights | Keeps MTP heads for Lightning MTP. On by default when the model has them. Adds `-mtp` |
| Keep original Engram tables | DeepSeek V4.1 and Qwen4 (qwen4_exp/qwen4_moe). Keeps the Engram tables, or the Qwen4 n-gram PLE table, at original precision. Adds `-ngram` |
| Combine other model's MTP head | Adds an MTP head from another checkpoint of the same model |
| Non-quant weight dtype | bfloat16 (default) or float16. float16 adds `-fp16` |
| Sensitivity Model | Measures on a quantized copy. Uses about 4x less memory |
| Reuse imatrix cache, Imatrix cache path | Where the imatrix is saved and reused |
| Calibration samples, Sequence length | How much text oQe uses |
| Strict imatrix coverage | Stops if a tensor has no imatrix entry |

Qwen3.8-Flash-Next text-only exports use the mlx-vlm engine to serve text requests. The exported model advertises text input only.

## Memory and disk

- Writing needs little memory. Tensors are handled one at a time.
- Calibration needs the model in memory.
- If the model does not fit, oQ calibrates on a temporary 4-bit copy. This needs extra disk space while it runs.
- MiniMax M3 and Qwen4-Exp calibrate one layer at a time.
- If the model does not fit, some models skip oQe's output check. `oq_imatrix_report.json` records it.

## Supported models

oQ works with models that mlx-lm or mlx-vlm can load. The source must be the original BF16, FP16, FP8, MXFP8 or Gemma 4 QAT checkpoint. Already quantized MLX models do not work.

- **DeepSeek V4.1:** oQ3, oQ3e, oQ4 and oQ4e, bfloat16 output. oQ4 keeps the original FP4 and FP8 projections.
- **DeepSeek V4:** no float16 output.
- **Muse Spark Open:** uses mlx-lm's layout and keeps the LM head in BF16. NVFP4 experts stay as they are at oQ4 and above.
- **Inkling 2 with a DSpark drafter:** the drafter is always kept.
- **Ling 3.3 Flash:** For oQh v2, start from the original BF16 or block-scaled FP8 checkpoint. Choose level 2, 2.5, 3, 3.5, 4, 5, or 6. The level sets the routed expert precision, not the average bits per weight. Levels 2.7 and 8 are not supported for Ling oQh.

### Ling 3.3 Flash

Ling oQh keeps the vision tower. If calibration reaches an expert fewer than four times, increase the calibration sample count and start a new conversion in a fresh directory. To resume an interrupted conversion, use the same source, converter, settings, and output directory. The writer checks the saved shards before continuing.

For optional Lightning MTP, place the matching BF16 DSpark bundle in `dspark/` under the model directory. It needs `config.json`, `draft_model.safetensors`, and `draft_model.safetensors.index.json`. Enable Lightning MTP and reload the model. Ordinary generation does not require a draft.

## Benchmarks

Greedy decoding, thinking off. oQe with the least-squares refit ([#4385](https://github.com/jundot/omlx/pull/4385)). MMLU, Winogrande, MBPP and GSM8K, 1,900 questions:

| Model | Original | oQ3e | oQ4e |
|---|---|---|---|
| Qwen3.5-9B | 76.53 (18 GB) | 73.79 (4.6 GB) | 77.05 (5.6 GB) |
| Qwen3.6-35B-A3B | 82.68 (67 GB) | 82.68 (16 GB) | 83.05 (20 GB) |

oQ and oQe against uniform 4-bit, before the refit ([#2057](https://github.com/jundot/omlx/pull/2057)). MMLU, Winogrande and MBPP, 1,600 questions:

| Model | Original | mlx-lm 4-bit | oQ4 | oQ4e |
|---|---|---|---|---|
| gemma-4-26B-A4B-it | 82.75 | 79.88 (15.4 GB) | 80.06 (15.8 GB) | 81.62 (15.8 GB) |
| Qwen3.5-9B | 74.25 | 70.12 (6.0 GB) | 70.31 (6.1 GB) | 72.38 (6.1 GB) |
| Qwen3.6-35B-A3B | 80.44 | 81.00 (19.5 GB) | 80.75 (21.1 GB) | 81.00 (21.1 GB) |

## Acknowledgments

- The imatrix follows llama.cpp.
- The least-squares refit was prompted by @tacos8me's m5-ultra project.
- The output check follows the Flip-Refinement step of [MACaQ](https://arxiv.org/abs/2611.10649) (Huawei Computing Systems Lab).
- oQh builds on QTIP's trellis quantization for LLMs.
- oQh code types follow the [FITQ](https://github.com/Morrowmake/fitq) spec by Morrowmake (CC BY 4.0). Its tile search rules and rounding are adapted from the FITQ converter (Apache-2.0) and rewritten for Metal.
