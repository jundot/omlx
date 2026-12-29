# SPDX-License-Identifier: Apache-2.0
"""Load-time compaction for group-32 MXFP4 routed experts."""

from functools import cache

import mlx.core as mx

from .column_down import column_scales, pack_columns

MIN_SAVING = 0.10

_MASK = """
    const uint word = thread_position_in_grid.x;
    const uint part = thread_position_in_grid.y;
    const uint e = thread_position_in_grid.z;
    const uint lane = word & 31u;
    uint bits = 0;
    for (uint row = part; row < 1536u; row += 8u) {
        bits |= w2[(e * 1536u + row) * 896u + word];
    }
    threadgroup uint partial[256];
    partial[part * 32u + lane] = bits;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part != 0u || (lane & 1u)) return;

    uint lo = 0, hi = 0;
    for (uint p = lane; p < 256u; p += 32u) {
        lo |= partial[p];
        hi |= partial[p + 1u];
    }
    // E2M1 nibbles 0 and 8 both represent zero.
    uint mask = 0;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        mask |= uint(((lo >> (4u * k)) & 7u) != 0u) << k;
        mask |= uint(((hi >> (4u * k)) & 7u) != 0u) << (k + 8u);
    }
    const uint i = e * 448u + word / 2u;
    masks[i] = mask;
    counts[i] = int(popcount(mask));
"""

_INDEX = """
    const uint p = thread_position_in_grid.x;
    const uint e = thread_position_in_grid.y;
    const uint i = e * 448u + p;
    const uint mask = masks[i];
    const uint begin = p == 0u ? 0u : uint(prefix[i - 1u]);
    const uint start = uint(offsets[e]);
    segments[i] = (mask << 16u) | begin;
    #pragma unroll
    for (uint k = 0; k < 16u; ++k) {
        const uint bit = 1u << k;
        const uint row = i * 16u + k;
        const uint rank = begin + popcount(mask & (bit - 1u));
        ranks[row] = (mask & bit) ? int(rank) : -1;
        if (mask & bit) sources[start + rank] = int(row);
    }
    if (p == 447u) {
        for (uint r = start + uint(prefix[i]); r < uint(offsets[e + 1u]); ++r) {
            sources[r] = -1;
        }
    }
"""

_UP = """
    const uint i = thread_position_in_grid.x;
    const uint row = i / 192u, col = i % 192u;
    const int src = sources[row];
    packed_w1[i] = src < 0 ? 0u : w1[uint(src) * 192u + col];
    if (col < 48u) {
        packed_s1[row * 48u + col] = src < 0 ? 0 : s1[uint(src) * 48u + col];
    }
"""

_DOWN = """
    const uint word = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y * 4u;
    const uint e = thread_position_in_grid.z;
    const uint start = uint(offsets[e]);
    const uint words = (uint(offsets[e + 1u]) - start) / 8u;
    if (word >= words) return;

    uint result[4] = {};
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        const int src = sources[start + word * 8u + k];
        if (src < 0) continue;
        const uint col = uint(src) - e * 7168u;
        const uint base = (e * 1536u + row) * 896u + col / 8u;
        const uint shift = (col & 7u) * 4u;
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            const uint code = (w2[base + j * 896u] >> shift) & 15u;
            result[j] |= code << (k * 4u);
        }
    }
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        packed_w2[start * 192u + (row + j) * words + word] = result[j];
    }
"""


@cache
def _kernels():
    mask = mx.fast.metal_kernel(
        name="ml5_compact_mask",
        input_names=["w2"],
        output_names=["masks", "counts"],
        source=_MASK,
    )
    index = mx.fast.metal_kernel(
        name="ml5_compact_index",
        input_names=["masks", "prefix", "offsets"],
        output_names=["segments", "ranks", "sources"],
        source=_INDEX,
    )
    up = mx.fast.metal_kernel(
        name="ml5_compact_up",
        input_names=["w1", "s1", "sources"],
        output_names=["packed_w1", "packed_s1"],
        source=_UP,
    )
    down = mx.fast.metal_kernel(
        name="ml5_pack_down",
        input_names=["w2", "sources", "offsets"],
        output_names=["packed_w2"],
        source=_DOWN,
    )
    return mask, index, up, down


def packed_saving(experts: int, rows: int, min_saving: float) -> int:
    """Bytes packing frees, or 0 when the bank keeps its original layout."""
    full = experts * 7168
    original = full * (2 * 192 * 4 + 2 * 48)
    metadata = 4 * (full + experts * 448 + experts + 1)
    saved = (full - rows) * (2 * 192 * 4 + 48) - metadata
    return saved if saved > 0 and saved / original >= min_saving else 0


def pack_experts(
    w1: mx.array,
    s1: mx.array,
    w2: mx.array,
    s2: mx.array,
    *,
    min_saving: float = 0.05,
    columns: bool = False,
) -> (
    tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, int]
    | None
):
    """Pack a contiguous MXFP4 bank, or return None to retain the original layout.

    Offsets count padded W1 rows. Ranks are local to each expert. Each 16-column
    segment stores its presence mask above the rank of its first live column.
    With ``columns`` the down-projection and its scales come back column-major
    (see ``column_down``).
    """
    arrays = (w1, s1, w2, s2)
    if not all(isinstance(a, mx.array) and a.ndim == 3 for a in arrays):
        return None
    experts = w1.shape[0]
    if (
        not 1 <= experts <= 512
        or w1.shape != (experts, 7168, 192)
        or s1.shape != (experts, 7168, 48)
        or w2.shape != (experts, 1536, 896)
        or s2.shape != (experts, 1536, 224)
        or w1.dtype != mx.uint32
        or w2.dtype != mx.uint32
        or s1.dtype != mx.uint8
        or s2.dtype != mx.uint8
        or not isinstance(min_saving, (int, float))
        or not 0 <= min_saving <= 1
        or not mx.metal.is_available()
    ):
        return None

    # mlx: metal_kernel copies non-contiguous inputs to row-contiguous arrays.
    mx.eval(*arrays)
    if not all(memoryview(a).c_contiguous for a in arrays):
        return None
    mask, index, up, down = _kernels()
    masks, counts = mask(
        inputs=[w2],
        grid=(896, 8, experts),
        threadgroup=(32, 8, 1),
        output_shapes=[(experts, 448), (experts, 448)],
        output_dtypes=[mx.uint32, mx.int32],
        stream=mx.gpu,
    )
    prefix = mx.cumsum(counts, axis=1, stream=mx.gpu)
    widths = ((prefix[:, -1] + 7) // 8) * 8
    offsets = mx.concatenate([mx.zeros((1,), dtype=mx.int32), mx.cumsum(widths)])
    low, high, total = mx.min(widths), mx.max(widths), offsets[-1]
    scale1 = mx.max(s1, stream=mx.gpu)
    scale2 = mx.max(s2, stream=mx.gpu)
    mx.eval(masks, prefix, offsets, low, high, total, scale1, scale2)
    if scale1.item() == 255 or scale2.item() == 255 or low.item() == 0:
        return None
    # The column-major prefill loader needs exponent bytes of at most 240.
    columns = columns and scale2.item() <= 240
    rows = int(total.item())
    cap = int(high.item())
    if not packed_saving(experts, rows, min_saving):
        return None

    segments, ranks, sources = index(
        inputs=[masks, prefix, offsets],
        grid=(448, experts, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(experts, 448), (experts, 7168), (rows,)],
        output_dtypes=[mx.uint32, mx.int32, mx.int32],
        stream=mx.gpu,
    )
    packed_w1, packed_s1 = up(
        inputs=[w1, s1, sources],
        grid=(rows * 192, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, 192), (rows, 48)],
        output_dtypes=[mx.uint32, mx.uint8],
        stream=mx.gpu,
    )
    if columns:
        packed_w2 = pack_columns(w2, sources)
        s2 = column_scales(s2)
    else:
        (packed_w2,) = down(
            inputs=[w2, sources, offsets],
            grid=(cap // 8, 384, experts),
            threadgroup=(32, 4, 1),
            output_shapes=[(rows * 192,)],
            output_dtypes=[mx.uint32],
            stream=mx.gpu,
        )
    mx.eval(packed_w1, packed_s1, packed_w2, s2, segments, ranks)
    return packed_w1, packed_s1, packed_w2, s2, offsets, segments, ranks, cap
