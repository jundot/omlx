# SPDX-License-Identifier: Apache-2.0
"""Optional INT8 history for Glimmer global attention during long prefills.

The BF16 KV cache stays authoritative. Pack only completed key blocks for
this call, then use the original BF16 rows for each query's causal block.
"""

from contextlib import nullcontext

import mlx.core as mx

from omlx.custom_kernels.launch import launches
from omlx.custom_kernels.nax import is_nax_available
from omlx.patches.mlx_lm_mtp import packed_rows
from omlx.patches.mlx_vlm_mtp.qwen35_verify_linear import verify_is_armed

from .int8_kernels import kernels

START = 32768
_CENTER = 4096
_SPAN = 8192
_BK = 64
_BQ = 16
_D = 128
_LOG2E = 1.4426950408889634
_MAX_PARTIAL_BYTES = 128 << 20


def attend(q, k, v, scale):
    """Attend to the complete history and the current causal block."""
    query, pack, history, diagonal = kernels()
    n = k.shape[2]
    heads, rows = q.shape[1:3]
    kv_heads = k.shape[1]
    offset = n - rows
    # Keep every 16-row tile within one 64-token causal block, even after a prefix hit.
    left, right = offset % _BQ, -n % _BQ
    if left or right:
        q = mx.pad(q, [(0, 0), (0, 0), (left, right), (0, 0)])
    factor = mx.array([_LOG2E * scale], mx.float32)
    # Two heads can share a history tile when every row sees the same completed blocks.
    pair = rows <= _BQ // 2 and offset % _BK + rows <= _BK
    per_head = _BQ // 2 if pair else q.shape[2]
    skip = min(left, q.shape[2] - per_head)
    x = q[:, :, skip : skip + per_head].reshape(1, heads // 2, _BQ, _D) if pair else q
    codes, scales = query(
        inputs=[x, factor],
        template=[("D", _D)],
        grid=(x.size // _D * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[x.shape, x.shape[:-1]],
        output_dtypes=[mx.int8, mx.float32],
    )
    blocks = (n - 1) // _BK
    end = blocks * _BK
    km = mx.mean(k[:, :, :_CENTER].astype(mx.float32), axis=2)
    vm = mx.mean(v[:, :, :_CENTER].astype(mx.float32), axis=2)
    packed = pack(
        inputs=[k[:, :, :end], km, v[:, :, :end], vm],
        template=[("BK", _BK), ("D", _D)],
        grid=(kv_heads * blocks * _D, 1, 1),
        threadgroup=(_D, 1, 1),
        output_shapes=[(kv_heads, blocks, d) for d in (_BK * _D, _BK, _BK * _D, _D)],
        output_dtypes=[mx.int8, mx.float32, mx.int8, mx.float16],
    )
    tile = [("BQ", _BQ), ("BK", _BK), ("D", _D)]
    windows = (end + _SPAN - 1) // _SPAN
    # Short tails have too few query tiles to occupy the GPU. Both schedules
    # merge windows in key order, so the last chunk's length cannot change a row.
    partial_bytes = windows * heads * per_head * _D * 4
    parts = windows if q.shape[2] <= 256 and partial_bytes <= _MAX_PARTIAL_BYTES else 1
    shape = (parts, heads, per_head, _D)
    values, stats = km, vm
    for lo in range(0, end, _SPAN * parts):
        position = mx.array([offset - left, lo, skip], mx.int32)
        values, stats = history(
            inputs=[codes, scales, *packed, position, values, stats],
            template=[("SPAN", _SPAN), ("GQA", x.shape[1] // kv_heads), *tile],
            grid=(x.size // (_D * _BQ) * 32, parts, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[shape, (*shape[:-1], 2)],
            output_dtypes=[mx.float32, mx.float32],
        )

    start = offset // _BK * _BK
    keys, vals = k[:, :, start:], v[:, :, start:]
    if n % _BK:
        pad = [(0, 0), (0, 0), (0, -n % _BK), (0, 0)]
        keys, vals = mx.pad(keys, pad), mx.pad(vals, pad)
    result = diagonal(
        inputs=[q, keys, vals, km, vm, values, stats, position, factor],
        template=[("GQA", heads // kv_heads), *tile],
        grid=(q.size // (_D * _BQ) * 32, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[mx.bfloat16],
    )[0]
    return result[:, :, left : left + rows]


def _probe():
    q = mx.zeros((1, 32, _BQ, _D), dtype=mx.bfloat16)
    kv = mx.zeros((1, 2, _CENTER + _BQ, _D), dtype=mx.bfloat16)
    return attend(q, kv, kv, _D**-0.5)


def enable(model) -> int:
    """Opt the loaded Glimmer model's supported global layers into INT8 prefill."""
    if not is_nax_available():
        return 0
    blocks = model.language_model.layers
    layers = [layer.self_attn for layer in blocks if not layer.is_sliding]
    shapes = {(a.n_heads, a.n_kv_heads, a.head_dim) for a in layers}
    if shapes != {(32, 2, _D)} or not launches("glimmer_int8_prefill", _probe):
        return 0
    for attn in layers:
        attn.glimmer_int8_prefill = True
    return len(layers)


def _prefill(batch, rows, dtype, mask, end):
    if batch != 1 or rows <= 1 or dtype != mx.bfloat16 or end <= START or rows > end:
        return False
    if verify_is_armed() or packed_rows.sharing():
        return False
    if isinstance(mask, list):
        return mask == [(0, end)]
    return isinstance(mask, str) and mask == "causal"


def prefill_window(attn, x, cache, mask):
    """Count cached rows towards the A8 minimum on long Glimmer continuations."""
    config = getattr(attn, "_omlx_oq_a8_config", None)
    batch, rows, _ = x.shape
    if not attn.glimmer_int8_prefill or config is None or rows >= config.min_tokens:
        return nullcontext()
    offset = getattr(cache, "_idx", cache.offset) if cache is not None else 0
    keys = getattr(cache, "keys", None)
    if (
        isinstance(offset, int)
        and offset >= max(START, config.min_tokens)
        and isinstance(keys, mx.array)
        and keys.dtype == x.dtype
        and _prefill(batch, rows, x.dtype, mask, offset + rows)
    ):
        return config.continuation()
    return nullcontext()


def fits(q, k, v, mask) -> bool:
    """Only accelerate unpadded, single-request causal BF16 prefill."""
    return (
        isinstance(k, mx.array)
        and isinstance(v, mx.array)
        and k.shape == v.shape
        and k.dtype == v.dtype == q.dtype
        and _prefill(q.shape[0], q.shape[2], q.dtype, mask, k.shape[2])
    )
