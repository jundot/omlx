# SPDX-License-Identifier: Apache-2.0
"""M5 tensor-unit (NAX) split-operand causal sliding-window attention (D=256)."""

from __future__ import annotations

import logging
from functools import lru_cache

import mlx.core as mx

from ...custom_kernels.nax import is_nax_available

logger = logging.getLogger(__name__)

_D = 256
_DN = 192
_DP = 64
_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_SPLIT_SOURCE = """
    constexpr int D = 256;
    constexpr int DN = 192;
    constexpr int DP = 64;
    constexpr int BQ = 32;
    constexpr int BK = 128;
    const int L = params[0];
    const int Kn = params[1];
    const int W = params[2];
    const int q_off = params[3];
    const int H = params[4];
    const float scale_log2 = scale[0] * 1.44269504088896341f;

    const int q_tile = int(threadgroup_position_in_grid.x);
    const int head = int(threadgroup_position_in_grid.y);
    const int batch = int(threadgroup_position_in_grid.z);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int qg = int(sg) / 4;
    const int j4 = int(sg) % 4;

    const int lp = max(0, left_pad[batch]);
    const int q_base = q_tile * BQ;
    const int q_group0 = q_base + qg * 16;
    const int q_abs_tg_lo = q_off + q_base;
    const int q_abs_tg_hi = q_off + min(q_base + BQ, L) - 1;
    const int k_lo = max(lp, q_abs_tg_lo - (W - 1));
    const int k_hi = min(Kn - 1, q_abs_tg_hi);

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const bool row_writer = (lane & 9u) == 0u;

    const int qr0_i = q_group0 + int(fm);
    const int qr1_i = q_group0 + int(fm) + 8;
    const bool r0_ok = qr0_i < L;
    const bool r1_ok = qr1_i < L;
    const int q_abs0 = q_off + qr0_i;
    const int q_abs1 = q_off + qr1_i;

    threadgroup float red_max[2][4][16];
    threadgroup float red_sum[2][4][16];
    threadgroup vec<half, 8> p_hi[2][BK / 16][32];
    threadgroup vec<half, 8> p_lo[2][BK / 16][32];

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.template get_left_input_cooperative_tensor<half, T, float>();
    auto pm = pv_op.template get_left_input_cooperative_tensor<half, T, float>();
    auto pb = pv_op.template get_right_input_cooperative_tensor<half, T, float>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = o0;
    for (short e = 0; e < 16; ++e) {
        o0[e] = 0.0f;
        o1[e] = 0.0f;
    }

    float m_run[2] = {-FLT_MAX, -FLT_MAX};
    float l_run[2] = {0.0f, 0.0f};
#if HAS_SINKS
    const float s_val = float(sinks[head]) * 1.44269504088896341f;
    m_run[0] = s_val;
    m_run[1] = s_val;
    l_run[0] = 1.0f;
    l_run[1] = 1.0f;
#endif

    const ulong bh = ulong(batch) * ulong(H) + ulong(head);
    const device T* qn_head = q_nope + bh * ulong(L) * DN;
    const device T* qp_head = q_pe + bh * ulong(L) * DP;
    const device T* kn_head = k_nope + bh * ulong(Kn) * DN;
    const device T* kp_head = k_pe + ulong(batch) * ulong(Kn) * DP;
    const device T* v_head = v + bh * ulong(Kn) * D;
    const ulong qr0_idx = ulong(min(qr0_i, L - 1));
    const ulong qr1_idx = ulong(min(qr1_i, L - 1));
    const device T* qnr0 = qn_head + qr0_idx * DN + fn;
    const device T* qnr1 = qn_head + qr1_idx * DN + fn;
    const device T* qpr0 = qp_head + qr0_idx * DP + fn;
    const device T* qpr1 = qp_head + qr1_idx * DP + fn;

    const int t_start = (k_lo / BK) * BK;
    for (int t0 = t_start; t0 <= k_hi; t0 += BK) {
        auto qa = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
        auto kb = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
        auto sc = qk_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        for (short e = 0; e < 16; ++e) {
            sc[e] = 0.0f;
        }
        const int kj_base = t0 + j4 * 32;
        const bool quarter_live = kj_base <= k_hi && (kj_base + 31) >= k_lo;
        if (quarter_live) {
            const ulong ki0 = ulong(min(max(kj_base + int(fm), 0), Kn - 1));
            const ulong ki1 = ulong(min(max(kj_base + int(fm) + 8, 0), Kn - 1));
            const ulong ki2 = ulong(min(max(kj_base + 16 + int(fm), 0), Kn - 1));
            const ulong ki3 = ulong(min(max(kj_base + 16 + int(fm) + 8, 0), Kn - 1));
            const device T* knr0 = kn_head + ki0 * DN + fn;
            const device T* knr1 = kn_head + ki1 * DN + fn;
            const device T* knr2 = kn_head + ki2 * DN + fn;
            const device T* knr3 = kn_head + ki3 * DN + fn;
            _Pragma("clang loop unroll_count(4)")
            for (short kk = 0; kk < DN; kk += 16) {
                for (short j = 0; j < 4; ++j) {
                    qa[j] = qnr0[kk + j];
                    qa[4 + j] = qnr1[kk + j];
                }
                for (short j = 0; j < 4; ++j) {
                    kb[j] = knr0[kk + j];
                    kb[4 + j] = knr1[kk + j];
                    kb[8 + j] = knr2[kk + j];
                    kb[12 + j] = knr3[kk + j];
                }
                qk_op.run(qa, kb, sc);
            }
            const device T* kpr0 = kp_head + ki0 * DP + fn;
            const device T* kpr1 = kp_head + ki1 * DP + fn;
            const device T* kpr2 = kp_head + ki2 * DP + fn;
            const device T* kpr3 = kp_head + ki3 * DP + fn;
            _Pragma("clang loop unroll_count(4)")
            for (short kk = 0; kk < DP; kk += 16) {
                for (short j = 0; j < 4; ++j) {
                    qa[j] = qpr0[kk + j];
                    qa[4 + j] = qpr1[kk + j];
                }
                for (short j = 0; j < 4; ++j) {
                    kb[j] = kpr0[kk + j];
                    kb[4 + j] = kpr1[kk + j];
                    kb[8 + j] = kpr2[kk + j];
                    kb[12 + j] = kpr3[kk + j];
                }
                qk_op.run(qa, kb, sc);
            }
        }
        const bool full_inside = (kj_base >= max(lp, q_abs_tg_hi - (W - 1)))
            && ((kj_base + 31) <= q_abs_tg_lo)
            && ((kj_base + 31) < Kn)
            && r0_ok && r1_ok;
        bool ok[2][2][4];
        if (!full_inside) {
            for (short tn = 0; tn < 2; ++tn) {
                for (short j = 0; j < 4; ++j) {
                    const int kp = kj_base + tn * 16 + int(fn) + j;
                    const bool k_ok = (kp >= lp) && (kp < Kn);
                    ok[0][tn][j] = r0_ok && k_ok && (kp <= q_abs0) && (q_abs0 - kp < W);
                    ok[1][tn][j] = r1_ok && k_ok && (kp <= q_abs1) && (q_abs1 - kp < W);
                }
            }
        }
        float pmx[2];
        for (short i = 0; i < 2; ++i) {
            float m = -FLT_MAX;
            if (quarter_live) {
                for (short tn = 0; tn < 2; ++tn) {
                    for (short j = 0; j < 4; ++j) {
                        if (full_inside || ok[i][tn][j]) {
                            m = max(m, float(sc[tn * 8 + i * 4 + j]));
                        }
                    }
                }
            }
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if (row_writer) {
            red_max[qg][j4][fm] = pmx[0];
            red_max[qg][j4][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float factor[2];
        float mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[qg][0][r], red_max[qg][1][r]),
                                max(red_max[qg][2][r], red_max[qg][3][r]));
            const float cand = m == -FLT_MAX ? -FLT_MAX : m * scale_log2;
            mnew[i] = max(m_run[i], cand);
            factor[i] = (m_run[i] == -FLT_MAX) ? 0.0f : fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }

        float rs[2] = {0.0f, 0.0f};
        for (short tn = 0; tn < 2; ++tn) {
            vec<half, 8> h, lo;
            for (short i = 0; i < 2; ++i) {
                for (short j = 0; j < 4; ++j) {
                    const float e = (quarter_live && (full_inside || ok[i][tn][j]))
                        ? fast::exp2(float(sc[tn * 8 + i * 4 + j]) * scale_log2 - mnew[i])
                        : 0.0f;
                    const half hi = half(e);
                    h[i * 4 + j] = hi;
                    lo[i * 4 + j] = half(e - float(hi));
                    rs[i] += e;
                }
            }
            const int ks = j4 * 2 + tn;
            p_hi[qg][ks][lane] = h;
            p_lo[qg][ks][lane] = lo;
        }
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) {
            red_sum[qg][j4][fm] = rs[0];
            red_sum[qg][j4][fm + 8] = rs[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f;
                o1[e] *= f;
            }
        }
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float tsum = ((red_sum[qg][0][r] + red_sum[qg][1][r]) + red_sum[qg][2][r]) + red_sum[qg][3][r];
            l_run[i] = l_run[i] * factor[i] + tsum;
        }
        const int n_ks = min(BK / 16, (k_hi - t0 + 16) / 16);
        const int k_skip_front = max(0, (k_lo - t0) / 16);
        for (short ks = short(k_skip_front); ks < n_ks; ++ks) {
            const vec<half, 8> h = p_hi[qg][ks][lane];
            const vec<half, 8> lo = p_lo[qg][ks][lane];
            for (short e = 0; e < 8; ++e) {
                pa[e] = h[e];
                pm[e] = lo[e];
            }
            const int kp0 = min(max(t0 + ks * 16 + int(fm), 0), Kn - 1);
            const int kp1 = min(max(t0 + ks * 16 + int(fm) + 8, 0), Kn - 1);
            const device T* v0 = v_head + ulong(kp0) * D + j4 * 64 + fn;
            const device T* v1 = v_head + ulong(kp1) * D + j4 * 64 + fn;
            for (short j = 0; j < 4; ++j) {
                pb[j] = v0[j];
                pb[4 + j] = v1[j];
                pb[8 + j] = v0[16 + j];
                pb[12 + j] = v1[16 + j];
            }
            pv_op.run(pa, pb, o0);
            pv_op.run(pm, pb, o0);
            for (short j = 0; j < 4; ++j) {
                pb[j] = v0[32 + j];
                pb[4 + j] = v1[32 + j];
                pb[8 + j] = v0[48 + j];
                pb[12 + j] = v1[48 + j];
            }
            pv_op.run(pa, pb, o1);
            pv_op.run(pm, pb, o1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device T* o_head = out + bh * ulong(L) * D;
    for (short i = 0; i < 2; ++i) {
        const int r = q_group0 + int(fm) + i * 8;
        if (r >= L) continue;
        device T* orow = o_head + ulong(r) * D + j4 * 64 + fn;
        const float denom = l_run[i] > 0.0f ? l_run[i] : 1.0f;
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                orow[tn * 16 + j] = T(o0[e] / denom);
                orow[32 + tn * 16 + j] = T(o1[e] / denom);
            }
        }
    }
"""


@lru_cache(maxsize=4)
def _split_kernel(has_sinks: bool):
    inputs = ["q_nope", "q_pe", "k_nope", "k_pe", "v", "params", "scale", "left_pad"]
    if has_sinks:
        inputs.append("sinks")
    hdr = _HEADER + f"#define HAS_SINKS {1 if has_sinks else 0}\n"
    return mx.fast.metal_kernel(
        name=f"omlx_hy4_swa_nax_split_s{int(has_sinks)}",
        input_names=inputs,
        output_names=["out"],
        header=hdr,
        source=_SPLIT_SOURCE,
    )


@lru_cache(maxsize=1)
def available() -> bool:
    if not is_nax_available():
        return False
    try:
        with mx.stream(mx.gpu):
            q_nope = mx.zeros((1, 1, 16, _DN), dtype=mx.bfloat16)
            q_pe = mx.zeros((1, 1, 16, _DP), dtype=mx.bfloat16)
            k_nope = mx.zeros((1, 1, 16, _DN), dtype=mx.bfloat16)
            k_pe = mx.zeros((1, 1, 16, _DP), dtype=mx.bfloat16)
            v = mx.zeros((1, 1, 16, _D), dtype=mx.bfloat16)
            params = mx.array([16, 16, 16, 0, 1], dtype=mx.int32)
            scale = mx.array([256**-0.5], dtype=mx.float32)
            left_pad = mx.zeros((1,), dtype=mx.int32)
            sinks = mx.zeros((1,), dtype=mx.float32)
            out = _split_kernel(True)(
                inputs=[q_nope, q_pe, k_nope, k_pe, v, params, scale, left_pad, sinks],
                template=[("T", mx.bfloat16)],
                grid=(256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(1, 1, 16, _D)],
                output_dtypes=[mx.bfloat16],
            )[0]
            mx.eval(out)
        return True
    except (RuntimeError, ValueError, TypeError) as exc:
        logger.warning("Hy4 SWA NAX kernel probe failed: %s", exc)
        return False


def swa_attention_nax_split(
    q_nope: mx.array,
    q_pe: mx.array,
    k_nope: mx.array,
    k_pe: mx.array,
    values: mx.array,
    scale: float,
    window: int,
    sinks: mx.array | None = None,
    *,
    q_offset: int | None = None,
    left_padding: mx.array | None = None,
) -> mx.array | None:
    if mx.default_device() != mx.gpu or not available():
        return None
    if (
        q_nope.ndim != 4
        or q_pe.ndim != 4
        or k_nope.ndim != 4
        or k_pe.ndim != 4
        or values.ndim != 4
    ):
        return None
    b, h, length, dn = q_nope.shape
    kn = k_nope.shape[2]
    if (
        dn != _DN
        or q_pe.shape != (b, h, length, _DP)
        or k_nope.shape != (b, h, kn, _DN)
        or k_pe.shape != (b, 1, kn, _DP)
        or values.shape != (b, h, kn, _D)
        or b <= 0
        or length <= 0
        or kn <= 0
        or window <= 0
        or q_nope.dtype not in (mx.bfloat16, mx.float16)
        or q_pe.dtype != q_nope.dtype
        or k_nope.dtype != q_nope.dtype
        or k_pe.dtype != q_nope.dtype
        or values.dtype != q_nope.dtype
    ):
        return None
    if q_offset is None:
        q_offset = kn - length
    if q_offset < 0 or q_offset + length > kn:
        return None
    if sinks is not None and (sinks.ndim != 1 or sinks.shape != (h,)):
        return None
    if left_padding is None:
        left_pad = mx.zeros((b,), dtype=mx.int32)
    else:
        if left_padding.ndim != 1 or left_padding.shape != (b,):
            return None
        left_pad = mx.contiguous(left_padding.astype(mx.int32))
    params = mx.array([length, kn, int(window), int(q_offset), h], dtype=mx.int32)
    scale_arr = mx.array([float(scale)], dtype=mx.float32)
    has_sinks = sinks is not None
    inputs = [
        mx.contiguous(q_nope),
        mx.contiguous(q_pe),
        mx.contiguous(k_nope),
        mx.contiguous(k_pe),
        mx.contiguous(values),
        params,
        scale_arr,
        left_pad,
    ]
    if has_sinks:
        inputs.append(mx.contiguous(sinks.astype(mx.float32)))
    tiles = (length + 31) // 32
    return _split_kernel(has_sinks)(
        inputs=inputs,
        template=[("T", q_nope.dtype)],
        grid=(tiles * 256, h, b),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, h, length, _D)],
        output_dtypes=[q_nope.dtype],
    )[0]
