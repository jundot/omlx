# SPDX-License-Identifier: MIT
"""Index scores of up to 16 decode or verify rows on the M5 tensor units.

A threadgroup decodes 32 packed keys once and multiplies them with every row's heads, 16
heads at a time. FP4 products are exact in fp32; a head's dot product and its weighted
share round to bf16 as in the reference, the sum over heads is fp32 in head order by
sixteens and rounds to bf16. A row's scores do not depend on the rows beside it."""

from functools import cache

import mlx.core as mx

from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER

from . import decode_nax

_KEYS, _HEADS = 32, 16
_SOURCE = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int HALVES = H / 16, ROWS = CAND ? 1 : NB;
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint first = threadgroup_position_in_grid.x * 32, own = threadgroup_position_in_grid.y;
    const int keys_held = meta[0], width = meta[1], start = meta[2];
    threadgroup bfloat16_t tile[32][D];
    threadgroup float totals[ROWS * HALVES][32];
    {
        const uint k = tid / 4, part = tid % 4, at = first + k;
        const int row = int(at) < width ? (CAND ? candidates[size_t(own) * width + at] : int(at)) : -1;
        if (row >= 0 && row < keys_held) {
            const device uchar* packed = keys + size_t(row) * (D / 2 + D / 32);
            const float scale = as_type<float>(uint(packed[D / 2 + part]) << 23) * 16384.0f;
            const device uint* codes = (const device uint*)(packed + part * 16);
            for (int i = 0; i < 4; ++i) {
                float v[8];
                fp4_decode8(codes[i], v);
                for (int j = 0; j < 8; ++j) tile[k][part * 32 + 8 * i + j] = bfloat16_t(v[j] * scale);
            }
        } else {
            for (int j = 0; j < 32; ++j) tile[k][part * 32 + j] = bfloat16_t(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x;
    for (int p = int(sg); p < ROWS * HALVES; p += 4) {
        const int h0 = ((CAND ? int(own) : p / HALVES) * HALVES + p % HALVES) * 16;
        Frag::dtype_frag_t<float> acc[2];
        acc[0] = Frag::dtype_frag_t<float>(0);
        acc[1] = Frag::dtype_frag_t<float>(0);
        OMLX_NAX_UNROLL
        for (int k = 0; k < D; k += 16) {
            Frag::dtype_frag_t<bfloat16_t> A, B[2];
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> qv = *(const device vec<bfloat16_t, 4>*)(q + size_t(h0 + fm + 8 * i) * D + k + fn);
                for (int c = 0; c < 4; ++c) {
                    A[4 * i + c] = qv[c];
                    B[0][4 * i + c] = tile[fm + 8 * i][k + fn + c];
                    B[1][4 * i + c] = tile[16 + fm + 8 * i][k + fn + c];
                }
            }
            Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
        }
        for (int f = 0; f < 2; ++f) {
            float4 v = 0.0f;
            for (int i = 0; i < 2; ++i) {
                const float share = weights[h0 + fm + 8 * i];
                for (int c = 0; c < 4; ++c) v[c] += float(bfloat16_t(max(float(bfloat16_t(acc[f][4 * i + c])), 0.0f) * share));
            }
            v += simd_shuffle_xor(v, 2u);
            v += simd_shuffle_xor(v, 4u);
            v += simd_shuffle_xor(v, 16u);
            if (fm == 0) for (int c = 0; c < 4; ++c) totals[p][16 * f + fn + c] = v[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = int(sg); r < ROWS; r += 4) {
        const int at = int(first + lane), query = CAND ? int(own) : r;
        if (at >= width) continue;
        const int row = CAND ? candidates[size_t(own) * width + at] : at;
        float total = 0.0f;
        for (int p = 0; p < HALVES; ++p) total += totals[r * HALVES + p][lane];
        const bool seen = row >= 0 && row < keys_held && row < (start + query + 1) / RATIO;
        scores[size_t(query) * width + at] = seen ? float(bfloat16_t(total)) : -INFINITY;
    }
"""


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="v41_index_rows_nax",
        input_names=["q", "keys", "weights", "candidates", "meta"],
        output_names=["scores"],
        source=_SOURCE,
        header=NAX_TILE_HEADER + decode_nax.ACT_QUANT_HEADER,
    )


def supported(q):
    """Whether index_row_scores reads the queries q [1, R, H, D]."""
    _, rows, heads, dim = q.shape
    return (
        decode_nax.nax_enabled()
        and rows <= decode_nax.MAX_ROWS
        and heads % _HEADS == 0
        and dim == 128
        and q.dtype == mx.bfloat16
    )


def index_row_scores(q, keys, weights, start, ratio, candidates=None):
    """fp32 scores [1, R, N] of the query rows q (row r at start + r) over the packed keys
    [1, N, 68], or over each row's candidate key ids [1, R, N]; -inf where a row sees no key."""
    _, rows, heads, dim = q.shape
    width = keys.shape[1] if candidates is None else candidates.shape[-1]
    meta = mx.array([keys.shape[1], width, start, 0, 0, 0, 0, 0], mx.int32)
    return _kernel()(
        inputs=[q, keys, weights, meta if candidates is None else candidates, meta],
        template=[("H", heads), ("D", dim), ("NB", rows if candidates is None else 1), ("RATIO", ratio), ("CAND", candidates is not None)],
        grid=((width + _KEYS - 1) // _KEYS * 128, 1 if candidates is None else rows, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, rows, width)],
        output_dtypes=[mx.float32],
    )[0]
