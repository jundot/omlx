# SPDX-License-Identifier: Apache-2.0
"""Paired BF16 rows for Mistral Large 5 Nano prefill on M3 Ultra and M4 Max."""

from functools import cache

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.switch_layers import QuantizedSwitchLinear

from ..deepseek_v4.switch_layers import _build_mxfp4_blocks

_CHIP = mx.device_info()["device_name"] if mx.metal.is_available() else ""
# The M4 Max minimum stays above the 256-row MTP verify windows.
_MIN_ROWS = {"Apple M3 Ultra": 1536, "Apple M4 Max": 257}


def eligible(x):
    """Whether a single long prefill tile can use the paired layout."""
    return (
        _CHIP in _MIN_ROWS
        and x.ndim == 3
        and x.shape[0] == 1
        and _MIN_ROWS[_CHIP] <= x.shape[1] <= 2048
        and x.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
    )


@cache
def _pair_input_kernel():
    # Each 32-column group stores four pairs per lane, at k, k+8, k+16, k+24.
    # The last odd row is its own partner until the final store.
    return mx.fast.metal_kernel(
        name="ml5_m3_pack_rows",
        input_names=["x"],
        output_names=["out"],
        source=r"""
            const uint tid = thread_position_in_grid.x;
            const uint pair = tid / (K / 4), part = tid % (K / 4);
            const uint left = pair * 2 * K;
            const uint right = min(pair * 2 + 1, uint(x_shape[1]) - 1) * K;
            const uint off = (part / 8) * 32 + part % 8;
            uint4 result;
            #pragma clang loop unroll(full)
            for (ushort u = 0; u < 4; ++u) {
                uint col = off + 8 * u;
                result[u] = as_type<uint>(bfloat2(x[left + col], x[right + col]));
            }
            ((device uint4*)out)[tid] = result;
        """,
        ensure_row_contiguous=True,
    )


def _pack_pairs(x):
    rows, k = x.shape[1:]
    size = rows + (rows & 1)
    return _pair_input_kernel()(
        inputs=[x],
        template=[("K", k)],
        grid=(size * k // 8, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, size, k)],
        output_dtypes=[mx.bfloat16],
    )[0]


_PREFILL_PAIRED_Q8 = r"""
    constexpr ushort MR = BM / 8, NR = BN / 8;
    const uint n0 = thread_position_in_grid.x / 32 * BN;
    const uint m0 = threadgroup_position_in_grid.y * BM;
    const uint M = rows[0];
    const ushort lane = thread_position_in_grid.x % 32, qid = lane >> 2;
    const ushort fm = (qid & 4) + ((lane >> 1) & 3);
    const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;
    const device bfloat2* xp = (const device bfloat2*)x;
    const device uchar* codes = (const device uchar*)w;

    uint ri[MR];
    simdgroup_matrix<float,8,8> mat[MR][NR];
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < MR; ++i) {
        ri[i] = min((M - 1) / 2, (m0 + 8*i + fn) / 2) * K;
        for (ushort j = 0; j < NR; ++j)
            mat[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    for (uint step = 0; step < K; step += 64) {
        bfloat sc[NR], bias[NR];
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < NR; ++j) {
            uint at = (n0 + j*8 + fm) * (K/64) + step/64;
            sc[j] = scales[at];
            bias[j] = zeros[at];
        }
        // Each lane needs the same two rows for all eight K steps in this group.
        uint4 av[MR][2];
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < MR; ++i)
            for (ushort h = 0; h < 2; ++h)
                av[i][h] = *(const device uint4*)(xp + ri[i] + step + h*32 + 4*fm);
        #pragma clang loop unroll(full)
        for (ushort u = 0; u < 8; ++u) {
            simdgroup_matrix<bfloat,8,8> A[MR], B[NR];
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < MR; ++i) {
                bfloat2 v = as_type<bfloat2>(av[i][u/4][u%4]);
                A[i].thread_elements()[0] = v.x;
                A[i].thread_elements()[1] = v.y;
            }
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < NR; ++j) {
                uint wi = (n0 + j*8 + fm) * K + step + 8*u + fn;
                uchar2 d = *(const device uchar2*)(codes + wi);
                bfloat2 v = bfloat2(float2(d) * float(sc[j]) + float(bias[j]));
                B[j].thread_elements()[0] = v.x;
                B[j].thread_elements()[1] = v.y;
            }
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < MR; ++i)
                for (ushort j = 0; j < NR; ++j)
                    simdgroup_multiply_accumulate(mat[i][j], B[j], A[i], mat[i][j]);
        }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < MR; ++i) {
        uint row = m0 + i*8 + fn;
        if (row >= M) continue;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < NR; ++j) {
            const uint c = n0 + 8*j + fm;
            if constexpr (ACT) {
                // Round both before and after clamping, as in clamped_relu2_fast.
                bfloat2 y;
                for (ushort b = 0; b < 2; ++b) {
                    float v = float(bfloat(mat[i][j].thread_elements()[b]));
                    float z = float(bfloat(limit[0] * tanh(v / limit[0])));
                    float rel = z > 0.f ? z : 0.f;
                    y[b] = bfloat(rel * rel);
                }
                uint co = (c / 32) * 32 + (c % 8) * 4 + (c % 32) / 8;
                ((device bfloat2*)out)[row/2*N + co] = y;
            } else {
                out[row*N + c] = bfloat(mat[i][j].thread_elements()[0]);
                if (row + 1 < M)
                    out[(row + 1)*N + c] = bfloat(mat[i][j].thread_elements()[1]);
            }
        }
    }
"""


@cache
def _paired_kernel():
    return mx.fast.metal_kernel(
        name="ml5_m3_affine_q8",
        input_names=["x", "w", "scales", "zeros", "rows", "limit"],
        output_names=["out"],
        header="#include <metal_simdgroup_matrix>\n",
        source=_PREFILL_PAIRED_Q8,
        ensure_row_contiguous=True,
    )


def _q8_layer(w, k, n):
    return (
        type(w) is nn.QuantizedLinear
        and not w.training
        and "bias" not in w
        and w.bits == 8
        and w.group_size == 64
        and w.mode == "affine"
        and w.weight.shape == (n, k // 4)
        and w.weight.dtype == mx.uint32
        and w.biases is not None
        and w.scales.shape == w.biases.shape == (n, k // 64)
        and w.scales.dtype == w.biases.dtype == mx.bfloat16
    )


def _paired_q8(w, pairs, rows, *, activate=False):
    k, n = pairs.shape[-1], w.weight.shape[0]
    bm, bn = 64, 16
    size = rows + (rows & 1) if activate else rows
    return _paired_kernel()(
        inputs=[
            pairs,
            w.weight,
            w.scales,
            w.biases,
            mx.array([rows], mx.uint32),
            mx.array([16.0], mx.float32),
        ],
        template=[("K", k), ("N", n), ("BM", bm), ("BN", bn), ("ACT", activate)],
        grid=(32 * (n // bn), (rows + bm - 1) // bm, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1, size, n)],
        output_dtypes=[mx.bfloat16],
    )[0]


def linear(w, x):
    """Project a long BF16 tile, or return None for other weight formats."""
    if type(w) is not nn.QuantizedLinear:
        return None
    k, n = x.shape[-1], w.weight.shape[0]
    if (k, n) not in (
        (3072, 18432),
        (3072, 4608),
        (4096, 3072),
        (1536, 3072),
        (768, 3072),
    ) or not _q8_layer(w, k, n):
        return None
    return _paired_q8(w, _pack_pairs(x), x.shape[1])


def feed_forward(layer, x):
    """Pass the packed, clamped W1 output directly to W2."""
    if (
        x.shape[-1] != 3072
        or layer.training
        or layer.clamp_scale != 16.0
        or type(layer.w1) is not nn.QuantizedLinear
    ):
        return None
    n = layer.w1.weight.shape[0]
    if n not in (4096, 12288) or not (
        _q8_layer(layer.w1, 3072, n) and _q8_layer(layer.w2, n, 3072)
    ):
        return None
    h = _paired_q8(layer.w1, _pack_pairs(x), x.shape[1], activate=True)
    return _paired_q8(layer.w2, h, x.shape[1])


@cache
def _route_kernel():
    # Offsetting each run by its expert ID reserves one spare row per expert.
    # Only its last 32-row block can need that row.
    return mx.fast.metal_kernel(
        name="ml5_m3_pack_routes",
        input_names=["x", "row_map", "meta", "nblocks"],
        output_names=["out"],
        source=r"""
            constexpr uint K = 768;
            const uint block = threadgroup_position_in_grid.y;
            if (block >= uint(nblocks[0])) return;
            const uint start = meta[block*3], expert = meta[block*3+1];
            const uint live = meta[block*3+2];
            const uint tid = thread_position_in_grid.x;
            const uint off = tid / (K/4) * 2, lane = tid % (K/4);
            if (off >= live) return;
            const uint x0 = row_map[start + off] * K;
            const uint x1 = row_map[start + min(off + 1, live - 1)] * K;
            const uint k = lane / 8 * 32 + lane % 8;
            uint4 p;
            #pragma clang loop unroll(full)
            for (ushort u = 0; u < 4; ++u)
                p[u] = as_type<uint>(bfloat2(x[x0+k+8*u], x[x1+k+8*u]));
            *(device uint4*)(out + (start + expert + off) * K + 8 * lane) = p;
        """,
        ensure_row_contiguous=True,
    )


_EXPERT_SETUP = r"""
    constexpr uint NR = UP ? 4 : 2;
    constexpr uint SPAN = UP ? 8 : 1;
    const uint block = threadgroup_position_in_grid.y * SPAN
                     + threadgroup_position_in_grid.x % SPAN;
    if (block >= uint(nblocks[0])) return;
    const uint r0 = meta[block * 3];
    const uint expert = meta[block * 3 + 1];
    const uint count = meta[block * 3 + 2];
    const uint n0 = (thread_position_in_grid.x / 32 / SPAN) * (NR * 8);
    const ushort lane = thread_position_in_threadgroup.x % 32;
    const ushort qid = lane / 4;
    const ushort fm = (qid & 4) + ((lane / 2) % 4);
    const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;
    const device uint* base = weight + size_t(expert * N + n0 + fm) * (K / 8);
    const device uchar* sl = scales + size_t(expert * N + n0 + fm) * (K / 32);
"""

_EXPERT_BODY = r"""
    simdgroup_matrix<float,8,8> accum[MR][NR];
    uint ri[MR];
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < MR; ++i) {
        for (ushort j = 0; j < NR; ++j)
            accum[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        uint local = min(uint(8*i + fn), (count - 1) & ~1u);
        ri[i] = (r0 + expert + local) * K;
    }
    for (int k = 0; k < K; k += 32) {
        float ss[NR];
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < NR; ++j) {
            uint ix = j * 8 * (K / 32) + k / 32;
            uint e = sl[ix];
            ss[j] = as_type<float>(e == 0u ? 0x00400000u :
                                   (e == 255u ? 0x7fc00000u : (e << 23)));
        }
        uint4 pairs[MR];
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < MR; ++i)
            pairs[i] = *(const device uint4*)(x + ri[i] + 2*(k + 4*fm));
        #pragma clang loop unroll(full)
        for (ushort u = 0; u < 4; ++u) {
            simdgroup_matrix<bfloat,8,8> A[MR], B[NR];
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < MR; ++i) {
                bfloat2 v = as_type<bfloat2>(pairs[i][u]);
                A[i].thread_elements()[0] = v[0];
                A[i].thread_elements()[1] = v[1];
            }
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < NR; ++j) {
                // Shift a copy of the high nibble into the next half word.
                uint d = ((const device uchar*)base)[j*K*4 + k/2 + u*4 + fn/2];
                uint both = d * 0x1001u;
                uint bits = ((both << 9) & 0x0e000e00u) | ((both << 12) & 0x80008000u);
                bfloat2 v = bfloat2(ss[j] * float2(as_type<half2>(bits) * half(16384)));
                B[j].thread_elements()[0] = v[0];
                B[j].thread_elements()[1] = v[1];
            }
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < MR; ++i) {
                #pragma clang loop unroll(full)
                for (ushort j = 0; j < NR; ++j)
                    simdgroup_multiply_accumulate(accum[i][j], B[j], A[i], accum[i][j]);
            }
        }
    }
    // W1 keeps pairs together. W2 returns canonical sorted rows to the reducer.
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < MR; ++i) {
        const uint local = 8*i + fn;
        if constexpr (UP) {
            if (local >= count) continue;
            uint4 group;
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < NR; ++j) {
                bfloat2 pair;
                #pragma clang loop unroll(full)
                for (ushort b = 0; b < 2; ++b) {
                    bfloat result = bfloat(accum[i][j].thread_elements()[b]);
                    float z = float(bfloat(limit[0] * tanh(float(result) / limit[0])));
                    float rel = z > 0.f ? z : 0.f;
                    pair[b] = bfloat(rel * rel);
                }
                group[j] = as_type<uint>(pair);
            }
            const uint offset = (r0 + expert + local)*N + 2*(n0 + 4*fm);
            *(device uint4*)(out + offset) = group;
        } else {
            #pragma clang loop unroll(full)
            for (ushort b = 0; b < 2; ++b) {
                if (local + b >= count) continue;
                device bfloat* row = out + (r0 + local + b) * N + n0;
                #pragma clang loop unroll(full)
                for (ushort j = 0; j < NR; ++j) {
                    bfloat result = bfloat(accum[i][j].thread_elements()[b]);
                    row[8*j + fm] = result;
                }
            }
        }
    }
"""


@cache
def _expert_kernel():
    # The number of simdgroup registers must be known at compile time.
    source = _EXPERT_SETUP + " else ".join(
        (f"if (count <= {8 * rows}u) " if rows < 4 else "")
        + "{\n"
        + f"    constexpr uint MR = {rows};\n"
        + _EXPERT_BODY
        + "}\n"
        for rows in (1, 2, 3, 4)
    )
    return mx.fast.metal_kernel(
        name="ml5_m3_mxfp4",
        input_names=["x", "weight", "scales", "meta", "nblocks", "limit"],
        output_names=["out"],
        header="#include <metal_simdgroup_matrix>\n",
        source=source,
        ensure_row_contiguous=True,
    )


def _expert_projection(x, w, blocks, count, limit, rows, up):
    n = w.weight.shape[1]
    if up:
        width, height, threads = n * 8, (blocks.shape[0] + 7) // 8, 32
    else:
        width, height, threads = (n // 16) * 32, blocks.shape[0], 64
    return _expert_kernel()(
        inputs=[x, w.weight, w.scales, blocks, count, limit],
        template=[("K", x.shape[-1]), ("N", n), ("UP", up)],
        grid=(width, height, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, 1, n)],
        output_dtypes=[mx.bfloat16],
    )[0]


def _mxfp4(w, n, k):
    return (
        type(w) is QuantizedSwitchLinear
        and "bias" not in w
        and w.global_scale is None
        and w.biases is None
        and w.group_size == 32
        and w.mode == "mxfp4"
        and w.bits == 4
        and w.weight.shape == (512, n, k // 8)
        and w.weight.dtype == mx.uint32
        and w.scales.shape == (512, n, k // 32)
        and w.scales.dtype == mx.uint8
    )


def can_pair_experts(layer, x, indices):
    """Check the resident Nano expert layout before using both projections."""
    return (
        eligible(x)
        and x.shape[-1] == 768
        and indices.shape == (*x.shape[:2], 10)
        and indices.dtype in (mx.uint32, mx.int32)
        and not layer.training
        and not layer.offloaded
        and _mxfp4(layer.w1, 4096, 768)
        and _mxfp4(layer.w2, 768, 4096)
    )


def experts_up(layer, tokens, row_map, ids):
    """Run routed W1 and its activation. Return paired rows and their blocks."""
    num_experts = layer.w1.num_experts
    blocks, count = _build_mxfp4_blocks(ids, num_experts, 32)
    rows = ids.size + num_experts
    x = _route_kernel()(
        inputs=[tokens, row_map, blocks, count],
        grid=(768 * 4, blocks.shape[0], 1),
        threadgroup=(192, 1, 1),
        output_shapes=[(rows, 1, 768)],
        output_dtypes=[mx.bfloat16],
    )[0]
    limit = mx.array([layer.clamp_scale], mx.float32)
    h = _expert_projection(x, layer.w1, blocks, count, limit, rows, True)
    return h, (blocks, count, limit, ids.size)


def experts_down(layer, h, blocks):
    """Return the sorted MXFP4 expert outputs without padding between experts."""
    return _expert_projection(h, layer.w2, *blocks, False)


def experts(layer, tokens, row_map, ids):
    """Run both routed projections back to back."""
    return experts_down(layer, *experts_up(layer, tokens, row_map, ids))
