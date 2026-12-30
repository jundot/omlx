# SPDX-License-Identifier: Apache-2.0
"""Metal 3 simdgroup_matrix sparse MQA and indexer prefill kernels for GPUs without NAX."""

from __future__ import annotations

import functools

import mlx.core as mx

from . import prefill_m3

HEAD_DIM = 256
HEADS_PER_TILE = 16
INDEXER_HEADS = 4
INDEXER_HEAD_DIM = 128

_METAL3_SG_HEADER = r"""
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;
"""

_SPARSE_MQA_SG4_BK32_SOURCE = r"""
    constexpr int D = 256;
    constexpr int DH = 128;
    constexpr int BK = 32;
    constexpr int NT = 128;
    constexpr int LDK = BK + 8;
    constexpr int LDV = D + 8;
    constexpr float LOG2E = 1.4426950408889634f;

    threadgroup T kv_s[D * LDK];
    threadgroup float xchg[2][2][32 * 8];

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint sg_h = sg >> 1;
    const uint sg_d = sg & 1u;
    const int d_off = int(sg_d) * DH;

    const int tq = int(threadgroup_position_in_grid.x);
    const int hg = int(threadgroup_position_in_grid.y);

    const short qid = short(lane >> 2);
    const short fm = (qid & 4) + ((short(lane) >> 1) & 3);
    const short fn = ((qid & 2) << 1) + ((short(lane) & 1) << 1);

    const int q_offset = params[0];
    const int kL = params[1];
    const int H = params[2];
    const float scale2 = scale[0] * LOG2E;
    const int p = q_offset + tq;
    const int h = hg * 16 + int(sg_h) * 8 + int(fm);

    const size_t sqh = size_t(q_strides[1]);
    const size_t sql = size_t(q_strides[2]);
    const size_t skl = size_t(k_strides[2]);
    const size_t svl = size_t(v_strides[2]);
    const device int* sel = idx + size_t(tq) * TOPK;

    simdgroup_matrix<T, 8, 8> Qf[DH / 8];
    const device T* q_row = q + size_t(h) * sqh + size_t(tq) * sql + d_off;
    #pragma clang loop unroll(full)
    for (int db = 0; db < DH / 8; ++db) {
        const device T* qp = q_row + db * 8 + fn;
        Qf[db].thread_elements()[0] = qp[0];
        Qf[db].thread_elements()[1] = qp[1];
    }

    simdgroup_matrix<float, 8, 8> Of[DH / 8];
    #pragma clang loop unroll(full)
    for (int db = 0; db < DH / 8; ++db) {
        Of[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m = -INFINITY;
    float l = 0.0f;

    for (int s0 = 0; s0 < TOPK; s0 += BK) {
        for (int c = int(tid); c < BK * (D / 4); c += NT) {
            const int r = c >> 6;
            const int col = (c & 63) * 4;
            const int raw = sel[s0 + r];
            const int krow = clamp(raw, 0, kL - 1);
            const vec<T, 4> kv = *(const device vec<T, 4>*)(k + size_t(krow) * skl + col);
            kv_s[(col + 0) * LDK + r] = kv[0];
            kv_s[(col + 1) * LDK + r] = kv[1];
            kv_s[(col + 2) * LDK + r] = kv[2];
            kv_s[(col + 3) * LDK + r] = kv[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 Sf[BK / 8];
        #pragma clang loop unroll(full)
        for (int kb = 0; kb < BK / 8; ++kb) {
            Sf[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma clang loop unroll(full)
        for (int db = 0; db < DH / 8; ++db) {
            #pragma clang loop unroll(full)
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_matrix<T, 8, 8> Kt;
                simdgroup_load(Kt, kv_s + (d_off + db * 8) * LDK + kb * 8, LDK);
                simdgroup_multiply_accumulate(Sf[kb], Qf[db], Kt, Sf[kb]);
            }
        }
        #pragma clang loop unroll(full)
        for (int kb = 0; kb < BK / 8; ++kb) {
            xchg[sg_h][sg_d][lane * 8 + kb * 2 + 0] = Sf[kb].thread_elements()[0];
            xchg[sg_h][sg_d][lane * 8 + kb * 2 + 1] = Sf[kb].thread_elements()[1];
        }
        // Barrier makes xchg visible AND guarantees all K reads from kv_s completed.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int kb = 0; kb < BK / 8; ++kb) {
            Sf[kb].thread_elements()[0] += xchg[sg_h][1 - sg_d][lane * 8 + kb * 2 + 0];
            Sf[kb].thread_elements()[1] += xchg[sg_h][1 - sg_d][lane * 8 + kb * 2 + 1];
        }

        for (int c = int(tid); c < BK * (D / 4); c += NT) {
            const int r = c >> 6;
            const int col = (c & 63) * 4;
            const int raw = sel[s0 + r];
            const int krow = clamp(raw, 0, kL - 1);
            *(threadgroup vec<T, 4>*)(kv_s + r * LDV + col) =
                *(const device vec<T, 4>*)(v + size_t(krow) * svl + col);
        }

        float rmax = -INFINITY;
        #pragma clang loop unroll(full)
        for (int kb = 0; kb < BK / 8; ++kb) {
            #pragma clang loop unroll(full)
            for (int e = 0; e < 2; ++e) {
                const int raw = sel[s0 + kb * 8 + fn + e];
                const bool ok = (raw >= 0 && raw <= p && raw < kL);
                const float sv = ok ? (Sf[kb].thread_elements()[e] * scale2) : -INFINITY;
                Sf[kb].thread_elements()[e] = sv;
                rmax = max(rmax, sv);
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, ushort(1)));
        rmax = max(rmax, simd_shuffle_xor(rmax, ushort(8)));
        const float m_new = max(m, rmax);
        const float factor = (m_new > -INFINITY) ? fast::exp2(m - m_new) : 1.0f;

        float rsum = 0.0f;
        simdgroup_matrix<T, 8, 8> Pf[BK / 8];
        #pragma clang loop unroll(full)
        for (int kb = 0; kb < BK / 8; ++kb) {
            #pragma clang loop unroll(full)
            for (int e = 0; e < 2; ++e) {
                const float sv = Sf[kb].thread_elements()[e];
                const float pv = (sv > -INFINITY) ? fast::exp2(sv - m_new) : 0.0f;
                Pf[kb].thread_elements()[e] = T(pv);
                rsum += pv;
            }
        }
        rsum += simd_shuffle_xor(rsum, ushort(1));
        rsum += simd_shuffle_xor(rsum, ushort(8));
        l = l * factor + rsum;
        m = m_new;

        // Barrier makes V visible in kv_s AND ensures xchg reads completed.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool need_rescale = simd_any(factor != 1.0f);
        #pragma clang loop unroll(full)
        for (int db = 0; db < DH / 8; ++db) {
            if (need_rescale) {
                Of[db].thread_elements()[0] *= factor;
                Of[db].thread_elements()[1] *= factor;
            }
            #pragma clang loop unroll(full)
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_matrix<T, 8, 8> Vm;
                simdgroup_load(Vm, kv_s + kb * 8 * LDV + d_off + db * 8, LDV);
                simdgroup_multiply_accumulate(Of[db], Pf[kb], Vm, Of[db]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device T* op = out + (size_t(tq) * H + h) * D + d_off;
    #pragma clang loop unroll(full)
    for (int db = 0; db < DH / 8; ++db) {
        op[db * 8 + fn]     = T(Of[db].thread_elements()[0] * inv);
        op[db * 8 + fn + 1] = T(Of[db].thread_elements()[1] * inv);
    }
"""

# One simdgroup owns eight heads and all 256 columns of a query. It reads K and V
# rows straight from device memory, so it needs no threadgroup copy or barrier.
_SPARSE_MQA_DIRECT_SOURCE = r"""
    constexpr int D = 256, DB = D / 32, KB = 2, BK = KB * 8;
    constexpr float LOG2E = 1.4426950408889634f;
    const ushort lane = thread_position_in_threadgroup.x;
    const ushort fm = ((lane >> 4) << 2) | ((lane >> 1) & 3);
    const ushort fn = (((lane >> 3) & 1) << 2) | ((lane & 1) << 1);
    // Lanes holding the transposed pair, and which half of it.
    const ushort t0 = ((fn >> 2) << 4) | ((fm >> 2) << 3) | ((fn & 3) << 1) | ((fm >> 1) & 1);
    const ushort t1 = t0 + 2, tb = fm & 1;
    const int tq = int(threadgroup_position_in_grid.x);
    const int h0 = int(threadgroup_position_in_grid.y) * 8;
    const int kL = params[1], H = params[2], p = params[0] + tq;
    const float scale2 = scale[0] * LOG2E;
    const size_t sqh = q_strides[1], sql = q_strides[2], skl = k_strides[2], svl = v_strides[2];
    const device int* sel = idx + size_t(tq) * TOPK;
    // Each lane reads eight adjacent columns, so column c of matrix u is
    // 8 * (c / 2) + 2 * u + c % 2. Q, K, V and the output share this order.
    const ushort co = fn * 4;

    simdgroup_matrix<T, 8, 8> Qt[D / 8];
    #pragma clang loop unroll(full)
    for (ushort b = 0; b < DB; ++b)
        #pragma clang loop unroll(full)
        for (ushort u = 0; u < 4; ++u) {
            // Transposed: row fm is a column of Q, columns fn, fn + 1 are heads.
            const uint col = b * 32 + (fm / 2) * 8 + 2 * u + (fm & 1);
            const device T* a = q + size_t(h0 + fn) * sqh + size_t(tq) * sql + col;
            Qt[b * 4 + u].thread_elements()[0] = a[0];
            Qt[b * 4 + u].thread_elements()[1] = a[sqh];
        }
    simdgroup_matrix<float, 8, 8> O[D / 8];
    #pragma clang loop unroll(full)
    for (ushort b = 0; b < D / 8; ++b) O[b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m = -INFINITY, l = 0.0f;

    for (int s0 = 0; s0 < TOPK; s0 += BK) {
        size_t row[KB];
        simdgroup_matrix<T, 8, 8> Pm[KB];
        float2 sv[KB];
        float rmax = -INFINITY;
        #pragma clang loop unroll(full)
        for (ushort g = 0; g < KB; ++g) {
            row[g] = size_t(clamp(sel[s0 + g * 8 + fm], 0, kL - 1));
            simdgroup_matrix<float, 8, 8> S = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            const device T* kp = k + row[g] * skl + co;
            #pragma clang loop unroll(full)
            for (ushort b = 0; b < DB; ++b) {
                const uint4 r = *(const device uint4*)(kp + b * 32);
                #pragma clang loop unroll(full)
                for (ushort u = 0; u < 4; ++u) {
                    simdgroup_matrix<T, 8, 8> K;
                    const vec<T, 2> e = as_type<vec<T, 2>>(r[u]);
                    K.thread_elements()[0] = e[0];
                    K.thread_elements()[1] = e[1];
                    simdgroup_multiply_accumulate(S, K, Qt[b * 4 + u], S);
                }
            }
            const float2 s = float2(S.thread_elements()[0], S.thread_elements()[1]);
            const float2 a = float2(simd_shuffle(s, t0)[tb], simd_shuffle(s, t1)[tb]);
            #pragma clang loop unroll(full)
            for (ushort e = 0; e < 2; ++e) {
                const int raw = sel[s0 + g * 8 + fn + e];
                sv[g][e] = (raw >= 0 && raw <= p && raw < kL) ? a[e] * scale2 : -INFINITY;
                rmax = max(rmax, sv[g][e]);
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, ushort(1)));
        rmax = max(rmax, simd_shuffle_xor(rmax, ushort(8)));
        const float m_new = max(m, rmax);
        const float factor = (m_new > -INFINITY) ? fast::exp2(m - m_new) : 1.0f;
        float rsum = 0.0f;
        #pragma clang loop unroll(full)
        for (ushort g = 0; g < KB; ++g)
            #pragma clang loop unroll(full)
            for (ushort e = 0; e < 2; ++e) {
                const float pv = (sv[g][e] > -INFINITY) ? fast::exp2(sv[g][e] - m_new) : 0.0f;
                Pm[g].thread_elements()[e] = T(pv);
                rsum += pv;
            }
        rsum += simd_shuffle_xor(rsum, ushort(1));
        rsum += simd_shuffle_xor(rsum, ushort(8));
        l = l * factor + rsum;
        m = m_new;
        if (simd_any(factor != 1.0f)) {
            #pragma clang loop unroll(full)
            for (ushort b = 0; b < D / 8; ++b) {
                O[b].thread_elements()[0] *= factor;
                O[b].thread_elements()[1] *= factor;
            }
        }
        #pragma clang loop unroll(full)
        for (ushort g = 0; g < KB; ++g) {
            const device T* vp = v + row[g] * svl + co;
            #pragma clang loop unroll(full)
            for (ushort b = 0; b < DB; ++b) {
                const uint4 r = *(const device uint4*)(vp + b * 32);
                #pragma clang loop unroll(full)
                for (ushort u = 0; u < 4; ++u) {
                    simdgroup_matrix<T, 8, 8> V;
                    const vec<T, 2> e = as_type<vec<T, 2>>(r[u]);
                    V.thread_elements()[0] = e[0];
                    V.thread_elements()[1] = e[1];
                    simdgroup_multiply_accumulate(O[b * 4 + u], Pm[g], V, O[b * 4 + u]);
                }
            }
        }
    }
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device T* op = out + (size_t(tq) * H + h0 + fm) * D + co;
    #pragma clang loop unroll(full)
    for (ushort b = 0; b < DB; ++b)
        #pragma clang loop unroll(full)
        for (ushort u = 0; u < 4; ++u) {
            op[b * 32 + 2 * u] = T(O[b * 4 + u].thread_elements()[0] * inv);
            op[b * 32 + 2 * u + 1] = T(O[b * 4 + u].thread_elements()[1] * inv);
        }
"""

_INDEXER_TILED_32X32_SOURCE = r"""
    constexpr int D = 128;
    constexpr int H = 4;
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int WM = 2;
    constexpr int WN = 2;
    constexpr int NT = 128;
    constexpr int TM_STRIDE = 16;
    constexpr int TN_STRIDE = 16;
    constexpr int kTileRows = 2;
    constexpr int kTileCols = 2;
    constexpr int kSubTiles = 4;
    constexpr int BT_STRIDE = 40;

    const int M = params[0];
    const int N = params[1];
    const int q_offset = params[2];

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    const int c_col = int(threadgroup_position_in_grid.x) * BN;
    const int c_row = int(threadgroup_position_in_grid.y) * BM;
    if (c_row >= M || c_col >= N) return;

    const T_OUT sent = T_OUT(sentinel[0]);

    const int max_q_pos = q_offset + min(c_row + BM - 1, M - 1);
    if (c_col > max_q_pos) {
        for (int idx = int(tid); idx < BM * BN; idx += NT) {
            const int r = c_row + idx / BN;
            const int c = c_col + idx % BN;
            if (r < M && c < N) {
                out[size_t(r) * N + c] = sent;
            }
        }
        return;
    }

    const short qid = short(lane >> 2);
    const short fm = (qid & 4) + ((short(lane) >> 1) & 3);
    const short fn = ((qid & 2) << 1) + ((short(lane) & 1) << 1);
    const int sm = 8 * int(sg / WN) + int(fm);
    const int sn = 8 * int(sg % WN) + int(fn);

    threadgroup T buf_bt[D * BT_STRIDE];
    for (int c = int(tid); c < BN * (D / 4); c += NT) {
        const int n = c >> 5;
        const int k4 = (c & 31) * 4;
        const int ns = min(c_col + n, N - 1);
        const vec<T, 4> kv = *(const device vec<T, 4>*)(k + size_t(ns) * D + k4);
        buf_bt[(k4 + 0) * BT_STRIDE + n] = kv[0];
        buf_bt[(k4 + 1) * BT_STRIDE + n] = kv[1];
        buf_bt[(k4 + 2) * BT_STRIDE + n] = kv[2];
        buf_bt[(k4 + 3) * BT_STRIDE + n] = kv[3];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float accum[kSubTiles * 2];
    #pragma clang loop unroll(full)
    for (int i = 0; i < kSubTiles * 2; ++i) {
        accum[i] = 0.0f;
    }

    simdgroup_matrix<float, 8, 8> c_tiles[kSubTiles];

    #pragma clang loop unroll(full)
    for (int h = 0; h < H; ++h) {
        #pragma clang loop unroll(full)
        for (int kk = 0; kk < D / 8; ++kk) {
            const int kidx = kk * 8 + int(fn);
            simdgroup_matrix<T, 8, 8> a_frags[kTileRows];
            #pragma clang loop unroll(full)
            for (int ti = 0; ti < kTileRows; ++ti) {
                const int ar = min(c_row + sm + ti * TM_STRIDE, M - 1);
                const device T* ap = q + (size_t(ar) * H + h) * D + kidx;
                a_frags[ti].thread_elements()[0] = ap[0];
                a_frags[ti].thread_elements()[1] = ap[1];
            }

            simdgroup_matrix<T, 8, 8> b_frags[kTileCols];
            const threadgroup T* brow = buf_bt + size_t(kk * 8 + int(fm)) * BT_STRIDE;
            #pragma clang loop unroll(full)
            for (int tj = 0; tj < kTileCols; ++tj) {
                const int b_col = sn + tj * TN_STRIDE;
                b_frags[tj].thread_elements()[0] = brow[b_col];
                b_frags[tj].thread_elements()[1] = brow[b_col + 1];
            }

            if (kk == 0) {
                #pragma clang loop unroll(full)
                for (int ti = 0; ti < kTileRows; ++ti) {
                    #pragma clang loop unroll(full)
                    for (int tj = 0; tj < kTileCols; ++tj) {
                        simdgroup_multiply(
                            c_tiles[ti * kTileCols + tj], a_frags[ti], b_frags[tj]);
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (int ti = 0; ti < kTileRows; ++ti) {
                    #pragma clang loop unroll(full)
                    for (int tj = 0; tj < kTileCols; ++tj) {
                        simdgroup_multiply_accumulate(
                            c_tiles[ti * kTileCols + tj],
                            a_frags[ti],
                            b_frags[tj],
                            c_tiles[ti * kTileCols + tj]);
                    }
                }
            }
        }

        #pragma clang loop unroll(full)
        for (int ti = 0; ti < kTileRows; ++ti) {
            const int row = c_row + sm + ti * TM_STRIDE;
            const float wv = (row < M) ? w[size_t(row) * H + h] : 0.0f;
            #pragma clang loop unroll(full)
            for (int tj = 0; tj < kTileCols; ++tj) {
                const int sidx = ti * kTileCols + tj;
                const float c0 = c_tiles[sidx].thread_elements()[0];
                const float c1 = c_tiles[sidx].thread_elements()[1];
                accum[sidx * 2 + 0] += (c0 > 0.0f ? c0 : 0.0f) * wv;
                accum[sidx * 2 + 1] += (c1 > 0.0f ? c1 : 0.0f) * wv;
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int ti = 0; ti < kTileRows; ++ti) {
        const int row = c_row + sm + ti * TM_STRIDE;
        if (row >= M) continue;
        const int q_pos = q_offset + row;
        device T_OUT* orow = out + size_t(row) * N;
        #pragma clang loop unroll(full)
        for (int tj = 0; tj < kTileCols; ++tj) {
            const int sidx = ti * kTileCols + tj;
            const int col0 = c_col + sn + tj * TN_STRIDE;
            if (col0 < N) {
                orow[col0] = (col0 <= q_pos) ? T_OUT(accum[sidx * 2 + 0]) : sent;
            }
            if (col0 + 1 < N) {
                orow[col0 + 1] = (col0 + 1 <= q_pos) ? T_OUT(accum[sidx * 2 + 1]) : sent;
            }
        }
    }
"""


@functools.cache
def _sparse_mqa_kernel():
    return mx.fast.metal_kernel(
        name="ml5_sparse_mqa_metal3_sg4_bk32",
        input_names=["q", "k", "v", "idx", "params", "scale"],
        output_names=["out"],
        source=_SPARSE_MQA_SG4_BK32_SOURCE,
        header=_METAL3_SG_HEADER,
        ensure_row_contiguous=False,
    )


@functools.cache
def _sparse_mqa_direct_kernel():
    return mx.fast.metal_kernel(
        name="ml5_sparse_mqa_metal3_direct",
        input_names=["q", "k", "v", "idx", "params", "scale"],
        output_names=["out"],
        source=_SPARSE_MQA_DIRECT_SOURCE,
        header=_METAL3_SG_HEADER,
        ensure_row_contiguous=False,
    )


@functools.cache
def _indexer_tiled_kernel():
    return mx.fast.metal_kernel(
        name="ml5_indexer_metal3_tiled_32x32",
        input_names=["q", "k", "w", "params", "sentinel"],
        output_names=["out"],
        source=_INDEXER_TILED_32X32_SOURCE,
        header=_METAL3_SG_HEADER,
    )


def sparse_mqa_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    topk_idx: mx.array,
    scale: float,
) -> mx.array:
    n_heads, q_len = queries.shape[1], queries.shape[2]
    kv_len = keys.shape[2]
    topk = topk_idx.shape[-1]
    idx = mx.contiguous(topk_idx.reshape(q_len, topk).astype(mx.int32))
    params = mx.array([kv_len - q_len, kv_len, n_heads], dtype=mx.int32)
    # Measured on the M4 Max only. MTP verify windows keep the other kernel.
    direct = (
        prefill_m3._CHIP == "Apple M4 Max"
        and q_len >= prefill_m3._MIN_ROWS["Apple M4 Max"]
    )
    kernel = _sparse_mqa_direct_kernel() if direct else _sparse_mqa_kernel()
    (out,) = kernel(
        inputs=[
            queries,
            keys,
            values,
            idx,
            params,
            mx.array([scale], dtype=mx.float32),
        ],
        template=[("T", queries.dtype), ("TOPK", topk)],
        grid=(q_len * 32, n_heads // 8, 1)
        if direct
        else (q_len * 128, n_heads // HEADS_PER_TILE, 1),
        threadgroup=(32 if direct else 128, 1, 1),
        output_shapes=[(1, q_len, n_heads, HEAD_DIM)],
        output_dtypes=[queries.dtype],
    )
    return out.transpose(0, 2, 1, 3)


def supports_indexer(q_chunk: mx.array, k: mx.array, w_chunk: mx.array) -> bool:
    return (
        q_chunk.ndim == 4
        and k.ndim == 4
        and w_chunk.ndim == 3
        and q_chunk.shape[0] == 1
        and k.shape[0] == 1
        and k.shape[1] == 1
        and q_chunk.shape[1] > 0
        and k.shape[2] > 0
        and q_chunk.shape[2] == INDEXER_HEADS
        and q_chunk.shape[3] == INDEXER_HEAD_DIM
        and k.shape[3] == INDEXER_HEAD_DIM
        and w_chunk.shape == (1, q_chunk.shape[1], INDEXER_HEADS)
        and q_chunk.dtype == mx.bfloat16
        and k.dtype == mx.bfloat16
    )


def indexer_scores_tiled(
    q_chunk: mx.array,
    k: mx.array,
    w_chunk: mx.array,
    q_offset: int,
    *,
    out_dtype: mx.Dtype,
    sentinel: float,
) -> mx.array:
    _, lc, _, _ = q_chunk.shape
    kv_len = k.shape[2]
    nt = 128
    tiles_m = (lc + 31) // 32
    tiles_n = (kv_len + 31) // 32
    params = mx.array([lc, kv_len, q_offset], dtype=mx.int32)
    (out,) = _indexer_tiled_kernel()(
        inputs=[
            q_chunk,
            k.squeeze(1),
            w_chunk.astype(mx.float32),
            params,
            mx.array([sentinel], dtype=mx.float32),
        ],
        template=[("T", q_chunk.dtype), ("T_OUT", out_dtype)],
        grid=(tiles_n * nt, tiles_m, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(1, lc, kv_len)],
        output_dtypes=[out_dtype],
    )
    return out
