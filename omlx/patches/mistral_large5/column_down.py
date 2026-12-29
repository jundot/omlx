# SPDX-License-Identifier: Apache-2.0
"""Column-major packed down-projections read only where the activation is non-zero.

After the clamped squared ReLU about two thirds of a packed expert's live
activations are exactly zero, yet a row-major down-projection reads every
weight. Here the packed bank is stored by hidden column:

  weight  uint32 [rows, 192]: the 4-bit codes of one live column for all 1536
          outputs, each expert's columns from ``offsets[e]`` in rank order: the
          rows ``pack_experts`` already uses for the up-projection.
  scales  uint8 [512, 224, 1536]: the scale exponents by 32-column group.

A decode kernel then visits only the columns whose activation is non-zero. The
skipped terms are exact zeros and every product is exact in float32, so the
kernel keeps the row-major kernel's order of additions and returns its bits.
Prefill reads the same bank through the NAX tile loader in ``compact_down`` and
is bit-identical too.
"""

from functools import cache

import mlx.core as mx

_K = 7168
_N = 1536

_HEADER = """
inline float ml5_fp4(uint q) {
    const ushort bits = ushort(((q & 7u) << 9u) | ((q & 8u) << 12u));
    return float(as_type<half>(bits) * half(16384));
}

inline float ml5_e8m0(uint e) {
    return as_type<float>(e == 0u ? 0x400000u : (e == 255u ? 0x7fc00000u : e << 23u));
}
"""

_PACK_COLUMNS = """
    const uint i = thread_position_in_grid.x;
    const uint word = i % 192u;
    const int src = sources[i / 192u];
    uint v = 0u;
    if (src >= 0) {
        const uint e = uint(src) / 7168u, col = uint(src) % 7168u;
        const uint base = (e * 1536u + word * 8u) * 896u + col / 8u;
        const uint shift = (col & 7u) * 4u;
        #pragma unroll
        for (uint q = 0; q < 8u; ++q) {
            v |= ((w2[base + q * 896u] >> shift) & 15u) << (4u * q);
        }
    }
    dst[i] = v;
"""

_RESTORE = """
    // Packed columns back to dense [E, 1536, 896] rows in original column order.
    const uint i = thread_position_in_grid.x;
    const uint row = i / 896u;
    const uint e = row / 1536u, n = row % 1536u;
    const uint start = uint(offsets[e]);
    const uint col = e * 7168u + (i % 896u) * 8u;
    const uint shift = (n & 7u) * 4u;
    uint value = 0u;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        const int rank = ranks[col + k];
        if (rank >= 0) {
            const uint word = src[(start + uint(rank)) * 192u + (n >> 3u)];
            value |= ((word >> shift) & 15u) << (4u * k);
        }
    }
    dst[i] = value;
"""


@cache
def _layout_kernels():
    def kernel(name, inputs, source):
        return mx.fast.metal_kernel(
            name=name, input_names=inputs, output_names=["dst"], source=source
        )

    return (
        kernel("ml5_column_pack", ["w2", "sources"], _PACK_COLUMNS),
        kernel("ml5_column_restore", ["src", "ranks", "offsets"], _RESTORE),
    )


def pack_columns(w2: mx.array, sources: mx.array) -> mx.array:
    """Column-major [rows, 192] bank of the packer's live columns."""
    rows = sources.size
    return _layout_kernels()[0](
        inputs=[w2, sources],
        grid=(rows * 192, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, 192)],
        output_dtypes=[mx.uint32],
        stream=mx.gpu,
    )[0]


def restore_rows(weight: mx.array, ranks: mx.array, offsets: mx.array) -> mx.array:
    """Dense row-major [E, 1536, 896] bank from packed columns."""
    experts = ranks.shape[0]
    return _layout_kernels()[1](
        inputs=[weight, ranks, offsets],
        grid=(experts * _N * (_K // 8), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(experts, _N, _K // 8)],
        output_dtypes=[mx.uint32],
    )[0]


def column_scales(s2: mx.array) -> mx.array:
    """[E, 1536, 224] scale bytes -> [E, 224, 1536], contiguous."""
    return mx.contiguous(s2.transpose(0, 2, 1))


def row_scales(scales: mx.array) -> mx.array:
    """The inverse of ``column_scales``."""
    return mx.contiguous(scales.transpose(0, 2, 1))


def _source(outs: int) -> str:
    """The sums of ``ml5_compact_down``, zero terms skipped.

    That kernel (as mlx's fp_qmv_fast) gives lane l the 16-column segments
    l, l + 32, ...; a segment's dot adds its four-column sums in order, each
    ((p0 + p1) + p2) + p3, the lane adds dot * scale by segment, and simd_sum
    adds the 32 lanes. The products are exact and adding an exact zero changes
    no sum, so the same additions over the non-zero activations alone return
    the same bits.

    A threadgroup computes 32 slices of ``outs`` outputs (4 or 8). While the
    lanes add, a SIMD group holds the 32 slices of one lane: its threads share
    the lane's masks, so none idles while another loops, and they read adjacent
    words of a column. The lane sums then cross threadgroup memory, after which
    a SIMD group holds the 32 lanes of one slice for simd_sum.
    """
    if outs == 4:
        setup = """
    const uint sbase = e * 86016u + slice;
    const device ushort* wq = (const device ushort*)weight;"""
        load = "const uint v = wq[at * 2u + slice];"
        scale_load = "const uint s0 = st[sat];"
    else:
        setup = """
    const uint sbase = e * 86016u + slice * 2u;"""
        load = "const uint v = weight[at + slice];"
        scale_load = "const uint s0 = st[sat]; const uint s1 = st[sat + 1u];"
    adds = "\n".join(
        f"                {{ const float t = (first ? 0.f : tmp[{q}])"
        f" + a * ml5_fp4(v >> {4 * q}u);"
        f" dot[{q}] += last ? t : 0.f; tmp[{q}] = t; }}"
        for q in range(outs)
    )
    scale_adds = "\n".join(
        f"            sums[{q}] += dot[{q}]"
        f" * ml5_e8m0((s{q // 4} >> {8 * (q % 4)}u) & 255u);"
        for q in range(outs)
    )
    setup += """
    const uint cap = uint(x_shape[1]);
    const uint xrow = slot * cap;
    const uint wbase = uint(offsets[e]) * 192u;
    const device ushort* xs = (const device ushort*)x;"""
    build = """
        const uint seg = segments[e * 448u + tid];
        const uint begin = seg & 65535u;
        const uint live = seg >> 16u;
        uint mask = 0u;
        #pragma unroll
        for (uint b = 0; b < 16u; ++b) {
            // A dead column's read stays inside the slot's row.
            const uint rank = begin + popcount(live & ((1u << b) - 1u));
            const uint xv = xs[xrow + min(rank, cap - 1u)];
            mask |= uint(((live >> b) & 1u) != 0u && (xv & 0x7fffu) != 0u) << b;
        }"""
    segment = """
            const uint seg = segments[e * 448u + p];
            const uint begin = seg & 65535u;
            const uint live = seg >> 16u;"""
    column = """
                const uint rank = begin + popcount(live & ((1u << j) - 1u));
                const float a = float(x[xrow + rank]);
                const uint at = wbase + rank * 192u;"""
    fold = ""
    for part in range(0, outs, 4):
        fold += f"""
    #pragma unroll
    for (uint q = 0; q < 4u; ++q) lanes[(g * 32u + i) * 4u + q] = sums[{part}u + q];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint q = 0; q < 4u; ++q) {{
        const float v = simd_sum(lanes[(i * 32u + g) * 4u + q]);
        if (i == 0u) out[slot * 1536u + (group * 32u + g) * {outs}u + {part}u + q] = bfloat(v);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);"""
    return f"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint g = tid >> 5u;
    const uint i = tid & 31u;
    const uint group = thread_position_in_grid.x >> 10u;
    const uint slice = group * 32u + i;
    const uint slot = thread_position_in_grid.y;
    const uint e = ids[slot];
    const device uint* st = (const device uint*)scales;{setup}
    threadgroup ushort masks[448];
    threadgroup float lanes[4096];
    if (tid < 448u) {{{build}
        masks[tid] = ushort(mask);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // SIMD group g is lane g here.
    float sums[{outs}];
    #pragma unroll
    for (int q = 0; q < {outs}; ++q) sums[q] = 0.f;
    for (uint p = g; p < 448u; p += 32u) {{
        uint mask = masks[p];
        if (mask != 0u) {{{segment}
            float dot[{outs}], tmp[{outs}];
            #pragma unroll
            for (int q = 0; q < {outs}; ++q) {{
                dot[q] = 0.f;
                tmp[q] = 0.f;
            }}
            uint four = 4u;
            do {{
                const uint j = ctz(mask);
                mask &= mask - 1u;
                // tmp restarts at a four's first non-zero term and joins dot at its last.
                const bool first = (j >> 2u) != four;
                four = j >> 2u;
                const bool last = (mask & (15u << (j & 12u))) == 0u;{column}
                {load}
{adds}
            }} while (mask != 0u);
            const uint sat = sbase + (p >> 1u) * 384u;
            {scale_load}
{scale_adds}
        }}
    }}
    // From here SIMD group g is slice g and thread i is lane i.{fold}
"""


@cache
def _kernel(outs: int):
    return mx.fast.metal_kernel(
        name=f"ml5_column_down_{outs}",
        input_names=["x", "weight", "scales", "ids", "offsets", "segments"],
        output_names=["out"],
        header=_HEADER,
        source=_source(outs),
        ensure_row_contiguous=True,
    )


def sparse_down(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    ids: mx.array,
    offsets: mx.array,
    segments: mx.array,
) -> mx.array:
    """Down-project BF16 ``h`` [slots, cap] through each slot's packed expert.

    ``h`` holds each slot's live columns in rank order, zero past the expert's
    width; ``offsets`` and ``segments`` come from ``pack_experts``. Returns BF16
    ``[*ids.shape, 1536]`` with the bits of the row-major kernel.
    """
    flat = ids.reshape(-1)
    # One row's slots leave the GPU short of threads; narrower slices give more.
    outs = 4 if flat.size <= 10 else 8
    return _kernel(outs)(
        inputs=[h, weight, scales, flat, offsets, segments],
        grid=(_N // outs * 32, flat.size, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(*ids.shape, _N)],
        output_dtypes=[mx.bfloat16],
    )[0]
