# Custom kernels

oMLX has optional native Metal kernels in `omlx/custom_kernels`. They make some models faster. If a kernel is not built, the model uses the normal MLX path instead. That path works but can be much slower and use more memory.

## Which installs have them

| Install | Kernels |
|---|---|
| macOS app (DMG) | included |
| Homebrew | only with `--with-custom-kernel` |
| `make install`, `make dev` | built |
| `make install-no-kernels`, `pip install -e .` | not built |

Building them needs full Xcode with the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`).

## Layout

Kernels are grouped by what they do, not by model.

```
omlx/custom_kernels/
  attention/       attention kernels
  sparse_index/    indexer and top-k kernels
  quant_matmul/    quantized matmul kernels, ANE offload
  lowbit/          T5 ternary kernels
  oqh/             oQh rotated row-scale weights
  moe_staging/     MoE offload read buffers (native part is in quant_matmul)
  include/omlx/    shared C++ helpers
  _loader.py       loads each extension
  nax.py           M5 tensor unit (NAX) check
```

| Package | What goes here | Used by |
|---|---|---|
| `attention` | attention over KV (sparse, block-mask, FA-256, decode SDPA) | GLM, DeepSeek V4/V4.1, Qwen3.5/3.6, Qwen4, Hy4 |
| `sparse_index` | choosing which KV blocks to attend to (indexer scores, top-k) | GLM, DeepSeek V4, Qwen4, MiniMax M3, Hy4 |
| `quant_matmul` | matmuls on quantized weights, MoE combine, ANE offload | Qwen3.5/3.6, GLM, DeepSeek V4/V4.1, MiMo, K2, MiniMax M3, Hy4 |
| `lowbit` | T5 (base-3 ternary) weights; 1-bit and 2-bit affine run on stock MLX | Bonsai T5 checkpoints |
| `oqh` | oQh weights: row-scale GEMV and gather GEMV, and the norm / activation kernels that also write the Hadamard-rotated input | oQh checkpoints (Qwen3.5/3.6/3.8, Flash-Next, GLM-5.3, DeepSeek V4.1, Hy4, ERNIE 5.5, Inkling 2 Mini) |

Each package has:

- `fast.py`: the Python functions to call.
- `csrc/`: the C++ and Metal source.
- `_ext*.so` and `omlx_<package>_kernels.metallib`: the build output.

ANE offload is off by default. See [Qwen ANE/GPU prefill](experimental/qwen35_ane_prefill.md).

Some kernels are not in this directory. Small JIT kernels (`mx.fast.metal_kernel`) live next to the model code in `omlx/patches`. They compile at runtime and need no build.

## Muse Glimmer INT8 prefill attention

On a Mac with NAX tensor units, open **Model Settings → Acceleration → INT8 Prefill Attention**. The setting is off by default and takes effect on reload. It is independent of **INT8 Activation Prefill**, which handles linear projections. No checkpoint conversion is needed.

For Muse Glimmer with 32 query heads, 2 KV heads and head dimension 128, the first 32,768 tokens use the existing attention path. Later single-request prefill chunks with two or more rows can use INT8 for both attention products over past blocks. Each layer packs a temporary copy from the BF16 cache. The current 64-token block uses BF16 to preserve causality. The kernel compiles at runtime.

For short continuations, the GPU can process 8,192-key windows in parallel and merge them in the same order in FP32. Very short continuations can still cost more than the default attention path.

When both settings are on, a multi-token continuation after a cached prefix of at least 32,768 tokens keeps using A8 projections if the prefix already meets the A8 minimum. This keeps a short final chunk on the same path as a longer one.

This changes numerical results and may affect generated text. Switching the setting separates cached prefixes. Sliding-window layers, decode, speculative verification, padded batches and unsupported masks keep their existing paths. The setting is inactive with Float16 Activations, KV compression or a Prefill Accelerator.

## Build

```bash
make kernels
```

This removes old builds, builds every package and checks that each one loads.

- Build output is not in git. A new checkout or worktree needs its own `make kernels`.
- Run `make kernels` again after you change anything in `csrc/`.
- The M5 (NAX) kernels are built only with macOS SDK 26.2 or newer.

## Check what loaded

```bash
python -c "from omlx.custom_kernels import native_kernel_status; print(native_kernel_status())"
```

The same data is in `GET /api/status` under `custom_kernels`.

## How loading works

- If a package is not built, its kernels are skipped and the model uses MLX.
- If a build fails to load, the server log shows a warning.
- Code checks `fast.has_symbol(name)` before it uses a kernel.

## Adding a kernel

1. Put it in the package that matches what it does.
2. Name it after what it does, not after a model.
3. Add the source to `csrc/`, bind it in `csrc/bindings.cpp` and list it in `setup.py`.
4. Add a wrapper in `fast.py`.
5. Call it from the model patch only when `has_symbol()` is true.
6. Add a test that compares it with MLX and skips when the kernel is missing.

A wrapper in `fast.py` and its caller look like this:

```python
# quant_matmul/fast.py
def my_qmm(x, w, *, stream=None):
    if _ext is None or not hasattr(_ext, "my_qmm"):
        raise RuntimeError("my_qmm native kernel is unavailable")
    return _ext.my_qmm(x, w, **_native_stream_kwargs(stream))


# model patch
from omlx.custom_kernels.quant_matmul import fast

if fast.has_symbol("my_qmm"):
    y = fast.my_qmm(x, w)
else:
    y = mx.matmul(x, w)
```

## Testing

CI does not build the kernels, so kernel tests skip there. Run them on a Mac after `make kernels`. Test NAX paths on an M5.

## Troubleshooting

- After the kernel files move, run `make clean-kernels` and then `make kernels`.
- If a package shows `available: False`, read its `import_error`.
