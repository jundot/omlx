# SPDX-License-Identifier: MIT
"""Vocabulary projection with BF16 storage and FP32 accumulation/output."""

from functools import cache

import mlx.core as mx

from . import decode_nax

# Address-space-agnostic 128-bit vector load helpers so Metal kernels work identically
# whether MLX binds an input tensor in `device` or `constant` address space.
_ARGMAX_HEADER = r"""
template <typename T>
inline uint4 head_load_u4(const device T* p) {
    return *reinterpret_cast<const device uint4*>(p);
}
template <typename T>
inline uint4 head_load_u4(const constant T* p) {
    return *reinterpret_cast<const constant uint4*>(p);
}
template <typename T>
inline float4 head_load_f4(const device T* p) {
    return *reinterpret_cast<const device float4*>(p);
}
template <typename T>
inline float4 head_load_f4(const constant T* p) {
    return *reinterpret_cast<const constant float4*>(p);
}
"""

# Each output row: KL lanes stride the K dimension four elements at a time and reduce with
# simd_shuffle_down. All NQ query rows share each weight load (the weight matrix is read once
# per call); every query keeps that same per-row accumulation order, so a row's logits do
# not depend on how many rows are projected with it.
_SOURCE = r"""
    const uint row = thread_position_in_grid.x / KL;
    if (row >= N) return;
    const uint lane = thread_index_in_simdgroup % KL;
    float sum[NQ];
    for (int q = 0; q < NQ; ++q) sum[q] = 0;
    for (uint k = lane * 4; k < K; k += KL * 4) {
        const size_t offset = size_t(row) * K + k;
        const float4 a = float4(w[offset], w[offset + 1],
                                w[offset + 2], w[offset + 3]);
        for (int q = 0; q < NQ; ++q) {
            const float4 b = float4(x[q * K + k], x[q * K + k + 1], x[q * K + k + 2], x[q * K + k + 3]);
            sum[q] += dot(a, b);
        }
    }
    for (uint offset = KL / 2; offset > 0; offset /= 2) {
        for (int q = 0; q < NQ; ++q) sum[q] += simd_shuffle_down(sum[q], offset);
    }
    if (lane == 0) for (int q = 0; q < NQ; ++q) y[q * N + row] = sum[q];
"""

# Fused 2-stage LM-head top-1 argmax (BF16 weights -> FP32 dot -> per-TG top-1 reduction).
# Uses K-tiled (256-elem) threadgroup-cached x, 128-bit uint4 weight loads, R in {2, 4} rows
# per simdgroup, and STRIPES sequential row stripes per TG so Stage 1 writes only [NQ, NTG]
# partials (~64 KB at V=129280, NQ=8) instead of [NQ, V] float32 logits (~4.14 MB) and skips
# the separate mx.argmax pass. Per-row dot and simd_sum order is strictly batch-invariant
# across NQ=1..16 and tie-breaks strictly toward the lowest vocabulary index.
_SOURCE_ARGMAX_STAGE1_BF16 = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint tg_id = threadgroup_position_in_grid.x;
    alignas(16) threadgroup bfloat16_t xs[NQ * 256];

    float best_v[NQ];
    uint best_i[NQ];
    #pragma clang loop unroll(full)
    for (int q = 0; q < NQ; ++q) {
        best_v[q] = -INFINITY;
        best_i[q] = 0xFFFFFFFFu;
    }

    const uint tg_row_base = tg_id * uint(NSG * R * STRIPES);
    for (uint st = 0u; st < uint(STRIPES); ++st) {
        const uint stripe_base = tg_row_base + st * uint(NSG * R);
        if (stripe_base >= uint(N)) break;
        const uint row0 = stripe_base + sg * uint(R);
        const bool v0 = row0 < uint(N);
        const bool v1 = (row0 + 1u) < uint(N);
        const bool v2 = (R == 4) && ((row0 + 2u) < uint(N));
        const bool v3 = (R == 4) && ((row0 + 3u) < uint(N));

        float s0[NQ], s1[NQ], s2[NQ], s3[NQ];
        #pragma clang loop unroll(full)
        for (int q = 0; q < NQ; ++q) {
            s0[q] = 0.0f; s1[q] = 0.0f; s2[q] = 0.0f; s3[q] = 0.0f;
        }

        for (uint kb = 0u; kb < uint(K); kb += 256u) {
            if (kb > 0u || st > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid * 8u; i < uint(NQ * 256); i += uint(NSG) * 32u * 8u) {
                const uint k_off = kb + (i & 255u);
                if (k_off < uint(K)) {
                    *reinterpret_cast<threadgroup uint4*>(xs + i) =
                        head_load_u4(x + size_t(i >> 8) * uint(K) + k_off);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint k = kb + lane * 8u;
            if (v0 && k < uint(K)) {
                const uint4 w0 = head_load_u4(w + size_t(row0) * uint(K) + k);
                const uint4 w1 = v1 ? head_load_u4(w + size_t(row0 + 1u) * uint(K) + k) : uint4(0u);
                const float4 a0 = float4(as_type<bfloat4>(w0.xy)), a1 = float4(as_type<bfloat4>(w0.zw));
                const float4 b0 = float4(as_type<bfloat4>(w1.xy)), b1 = float4(as_type<bfloat4>(w1.zw));
                float4 c0 = float4(0.0f), c1 = float4(0.0f), d0 = float4(0.0f), d1 = float4(0.0f);
                if constexpr (R == 4) {
                    const uint4 w2 = v2 ? head_load_u4(w + size_t(row0 + 2u) * uint(K) + k) : uint4(0u);
                    const uint4 w3 = v3 ? head_load_u4(w + size_t(row0 + 3u) * uint(K) + k) : uint4(0u);
                    c0 = float4(as_type<bfloat4>(w2.xy)); c1 = float4(as_type<bfloat4>(w2.zw));
                    d0 = float4(as_type<bfloat4>(w3.xy)); d1 = float4(as_type<bfloat4>(w3.zw));
                }
                #pragma clang loop unroll(full)
                for (int q = 0; q < NQ; ++q) {
                    const uint4 xr = *reinterpret_cast<const threadgroup uint4*>(xs + uint(q) * 256u + lane * 8u);
                    const float4 x0 = float4(as_type<bfloat4>(xr.xy));
                    const float4 x1 = float4(as_type<bfloat4>(xr.zw));
                    s0[q] += dot(a0, x0) + dot(a1, x1);
                    if (v1) s1[q] += dot(b0, x0) + dot(b1, x1);
                    if constexpr (R == 4) {
                        if (v2) s2[q] += dot(c0, x0) + dot(c1, x1);
                        if (v3) s3[q] += dot(d0, x0) + dot(d1, x1);
                    }
                }
            }
        }

        if (v0) {
            #pragma clang loop unroll(full)
            for (int q = 0; q < NQ; ++q) {
                const float r0 = simd_sum(s0[q]);
                const float r1 = v1 ? simd_sum(s1[q]) : -INFINITY;
                float r2 = -INFINITY, r3 = -INFINITY;
                if constexpr (R == 4) {
                    if (v2) r2 = simd_sum(s2[q]);
                    if (v3) r3 = simd_sum(s3[q]);
                }
                if (lane == 0u) {
                    if (r0 > best_v[q] || (r0 == best_v[q] && row0 < best_i[q])) {
                        best_v[q] = r0; best_i[q] = row0;
                    }
                    if (v1 && (r1 > best_v[q] || (r1 == best_v[q] && (row0 + 1u) < best_i[q]))) {
                        best_v[q] = r1; best_i[q] = row0 + 1u;
                    }
                    if constexpr (R == 4) {
                        if (v2 && (r2 > best_v[q] || (r2 == best_v[q] && (row0 + 2u) < best_i[q]))) {
                            best_v[q] = r2; best_i[q] = row0 + 2u;
                        }
                        if (v3 && (r3 > best_v[q] || (r3 == best_v[q] && (row0 + 3u) < best_i[q]))) {
                            best_v[q] = r3; best_i[q] = row0 + 3u;
                        }
                    }
                }
            }
        }
    }

    threadgroup float tg_val[NQ][NSG];
    threadgroup uint tg_idx[NQ][NSG];
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (int q = 0; q < NQ; ++q) {
            tg_val[q][sg] = best_v[q];
            tg_idx[q][sg] = best_i[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint q = sg; q < uint(NQ); q += uint(NSG)) {
        float v = (lane < uint(NSG)) ? tg_val[q][lane] : -INFINITY;
        uint idx = (lane < uint(NSG)) ? tg_idx[q][lane] : 0xFFFFFFFFu;
        for (uint off = uint(NSG) >> 1; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_down(v, off);
            const uint oidx = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oidx < idx)) {
                v = ov; idx = oidx;
            }
        }
        if (lane == 0u) {
            out_val[size_t(q) * uint(NTG) + tg_id] = v;
            out_idx[size_t(q) * uint(NTG) + tg_id] = idx;
        }
    }
"""

_SOURCE_ARGMAX_STAGE1_FP32 = _SOURCE_ARGMAX_STAGE1_BF16.replace(
    "alignas(16) threadgroup bfloat16_t xs[NQ * 256];",
    "alignas(16) threadgroup float xs[NQ * 256];",
).replace(
    """            for (uint i = tid * 8u; i < uint(NQ * 256); i += uint(NSG) * 32u * 8u) {
                const uint k_off = kb + (i & 255u);
                if (k_off < uint(K)) {
                    *reinterpret_cast<threadgroup uint4*>(xs + i) =
                        head_load_u4(x + size_t(i >> 8) * uint(K) + k_off);
                }
            }""",
    """            for (uint i = tid * 4u; i < uint(NQ * 256); i += uint(NSG) * 32u * 4u) {
                const uint k_off = kb + (i & 255u);
                if (k_off < uint(K)) {
                    *reinterpret_cast<threadgroup float4*>(xs + i) =
                        head_load_f4(x + size_t(i >> 8) * uint(K) + k_off);
                }
            }""",
).replace(
    """                    const uint4 xr = *reinterpret_cast<const threadgroup uint4*>(xs + uint(q) * 256u + lane * 8u);
                    const float4 x0 = float4(as_type<bfloat4>(xr.xy));
                    const float4 x1 = float4(as_type<bfloat4>(xr.zw));""",
    """                    const float4 x0 = *reinterpret_cast<const threadgroup float4*>(xs + uint(q) * 256u + lane * 8u);
                    const float4 x1 = *reinterpret_cast<const threadgroup float4*>(xs + uint(q) * 256u + lane * 8u + 4u);""",
)

# Stage 2: one 256-thread TG per query reduces [NQ, NTG] (val, idx) partials -> [NQ].
_SOURCE_ARGMAX_STAGE2 = r"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint q = threadgroup_position_in_grid.y;
    const size_t base = size_t(q) * uint(NTG);

    float v = -INFINITY;
    uint idx = 0xFFFFFFFFu;
    for (uint i = tid; i < uint(NTG); i += 256u) {
        const float cv = in_val[base + i];
        const uint ci = in_idx[base + i];
        if (cv > v || (cv == v && ci < idx)) {
            v = cv; idx = ci;
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_down(v, off);
        const uint oidx = simd_shuffle_down(idx, off);
        if (ov > v || (ov == v && oidx < idx)) {
            v = ov; idx = oidx;
        }
    }
    threadgroup float tg_val[8];
    threadgroup uint tg_idx[8];
    if (lane == 0u) {
        tg_val[sg] = v;
        tg_idx[sg] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float sv = (lane < 8u) ? tg_val[lane] : -INFINITY;
        uint sidx = (lane < 8u) ? tg_idx[lane] : 0xFFFFFFFFu;
        for (uint off = 4u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_down(sv, off);
            const uint oidx = simd_shuffle_down(sidx, off);
            if (ov > sv || (ov == sv && oidx < sidx)) {
                sv = ov; sidx = oidx;
            }
        }
        if (lane == 0u) {
            out_idx[q] = sidx;
            out_val[q] = sv;
        }
    }
"""

MAX_ROWS = decode_nax.MAX_ROWS


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="v41_bf16_head_fp32_output",
        input_names=["x", "w"],
        output_names=["y"],
        source=_SOURCE,
    )


@cache
def _argmax_stage1_kernel(bf16_x=False):
    return mx.fast.metal_kernel(
        name=(
            "v41_bf16_head_argmax_stage1_bf16x"
            if bf16_x
            else "v41_bf16_head_argmax_stage1_fp32x"
        ),
        input_names=["x", "w"],
        output_names=["out_val", "out_idx"],
        header=_ARGMAX_HEADER,
        source=_SOURCE_ARGMAX_STAGE1_BF16 if bf16_x else _SOURCE_ARGMAX_STAGE1_FP32,
    )


@cache
def _argmax_stage2_kernel():
    return mx.fast.metal_kernel(
        name="v41_bf16_head_argmax_stage2",
        input_names=["in_val", "in_idx"],
        output_names=["out_idx", "out_val"],
        source=_SOURCE_ARGMAX_STAGE2,
    )


def project_logits(x, weight):
    """Keep the full logits contract for prefill and multi-token verification."""
    y = decode_nax.head_bf16_nax(x, weight)
    if y is not None:
        return y
    rows, width = weight.shape
    if (
        weight.dtype != mx.bfloat16
        or x.shape[-1] != width
        or not 1 <= x.size // width <= MAX_ROWS
        or width % 4
        or width < 256
        or mx.default_device() == mx.cpu
    ):
        return x.astype(mx.float32) @ weight.astype(mx.float32).T
    lanes = 16
    return _kernel()(
        inputs=[x.astype(mx.float32), weight],
        template=[("N", rows), ("K", width), ("KL", lanes), ("NQ", x.size // width)],
        grid=(((rows * lanes + 63) // 64) * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(*x.shape[:-1], rows)],
        output_dtypes=[mx.float32],
    )[0]


def project_argmax(x, weight, *, return_max=False):
    """Fused greedy LM-head top-1 argmax without materializing [NQ, V] float32 logits.

    Returns ``argmax`` (uint32, shape ``x.shape[:-1]``), or ``(argmax, max_val)``
    when ``return_max=True``. Falls back to ``project_logits`` + ``mx.argmax`` on
    unsupported shapes/dtypes, CPU, or NAX devices.
    """
    rows, width = weight.shape
    nq = x.size // width if width > 0 else 0
    if (
        weight.dtype != mx.bfloat16
        or x.shape[-1] != width
        or rows <= 0
        or not 1 <= nq <= MAX_ROWS
        or width % 8 != 0
        or width < 256
        or mx.default_device() == mx.cpu
        or decode_nax.nax_enabled()
    ):
        logits = project_logits(x, weight)
        idx = mx.argmax(logits, axis=-1).astype(mx.uint32)
        if return_max:
            return idx, mx.max(logits, axis=-1)
        return idx

    bf16_x = x.dtype == mx.bfloat16
    x_in = x if (bf16_x or x.dtype == mx.float32) else x.astype(mx.float32)
    if nq <= 6:
        r_per_sg, nsg = 4, 8
    elif nq <= 8:
        r_per_sg, nsg = 4, 4
    else:
        r_per_sg, nsg = 2, 8

    rows_per_stripe = nsg * r_per_sg
    if rows >= rows_per_stripe * 512:
        stripes = 4
    elif rows >= rows_per_stripe * 256:
        stripes = 2
    else:
        stripes = 1
    rows_per_tg = rows_per_stripe * stripes
    n_tg = (rows + rows_per_tg - 1) // rows_per_tg

    p_val, p_idx = _argmax_stage1_kernel(bf16_x)(
        inputs=[x_in, weight],
        template=[
            ("N", rows),
            ("K", width),
            ("NQ", nq),
            ("NSG", nsg),
            ("R", r_per_sg),
            ("STRIPES", stripes),
            ("NTG", n_tg),
        ],
        grid=(n_tg * nsg * 32, 1, 1),
        threadgroup=(nsg * 32, 1, 1),
        output_shapes=[(nq, n_tg), (nq, n_tg)],
        output_dtypes=[mx.float32, mx.uint32],
    )
    out_idx, out_val = _argmax_stage2_kernel()(
        inputs=[p_val, p_idx],
        template=[("NTG", n_tg)],
        grid=(256, nq, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(nq,), (nq,)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    out_idx = out_idx.reshape(x.shape[:-1])
    if return_max:
        return out_idx, out_val.reshape(x.shape[:-1])
    return out_idx
