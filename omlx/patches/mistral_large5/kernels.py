# SPDX-License-Identifier: Apache-2.0
"""Fused Metal kernels for Mistral Large 5 wide residuals, norms, and activations."""

from typing import Any

import mlx.core as mx

_WIDE_READ_RMS_SOURCE = """
    // Grid: (256, N, 1), threadgroup: (256, 1, 1)
    // streams: [N, S, D], read_logit: [S], weight: [D] -> out: [N, D]
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];
    if (row >= N) return;

    float factors[8];
    for (uint s = 0; s < S; ++s) {
        float rl = read_logit[s];
        factors[s] = float(T_IO(1.0f / (1.0f + exp(-rl))));
    }

    const uint base = row * S * D;
    float sum_sq = 0.0f;
    for (uint col = tid; col < D; col += 256) {
        float mix = 0.0f;
        for (uint s = 0; s < S; ++s) {
            mix = fma(factors[s], float(streams[base + s * D + col]), mix);
        }
        float m_cast = float(T_IO(mix));
        sum_sq = fma(m_cast, m_cast, sum_sq);
    }

    threadgroup float sg_sums[8];
    float sg_sum = simd_sum(sum_sq);
    if ((tid & 31) == 0) {
        sg_sums[tid >> 5] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (tid < 8) {
        total = sg_sums[tid];
    }
    total = simd_sum(total);
    if (tid == 0) {
        sg_sums[0] = rsqrt(total / float(D) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    const uint out_base = row * D;
    for (uint col = tid; col < D; col += 256) {
        float mix = 0.0f;
        for (uint s = 0; s < S; ++s) {
            mix = fma(factors[s], float(streams[base + s * D + col]), mix);
        }
        float m_cast = float(T_IO(mix));
        out[out_base + col] = T_IO(m_cast * inv_rms * float(weight[col]));
    }
"""

_WIDE_READ_RMS_1PASS_SOURCE = """
    // Single-pass register-cached wide read + RMSNorm for D <= 8192 (<=32 elems/thread).
    // Grid: (256, N, 1), threadgroup: (256, 1, 1)
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];
    if (row >= N) return;

    float factors[8];
    for (uint s = 0; s < S; ++s) {
        float rl = read_logit[s];
        factors[s] = float(T_IO(1.0f / (1.0f + exp(-rl))));
    }

    const uint base = row * S * D;
    float m_buf[MAX_K];
    float sum_sq = 0.0f;
    uint k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        float mix = 0.0f;
        for (uint s = 0; s < S; ++s) {
            mix = fma(factors[s], float(streams[base + s * D + col]), mix);
        }
        float m_cast = float(T_IO(mix));
        m_buf[k] = m_cast;
        sum_sq = fma(m_cast, m_cast, sum_sq);
    }

    threadgroup float sg_sums[8];
    float sg_sum = simd_sum(sum_sq);
    if ((tid & 31) == 0) {
        sg_sums[tid >> 5] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = (tid < 8) ? sg_sums[tid] : 0.0f;
    total = simd_sum(total);
    if (tid == 0) {
        sg_sums[0] = rsqrt(total / float(D) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    const uint out_base = row * D;
    k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        out[out_base + col] = T_IO(m_buf[k] * inv_rms * float(weight[col]));
    }
"""

_WIDE_READ2_RMS_SOURCE = """
    // Grid: (256, N, 1), threadgroup: (256, 1, 1)
    // Reads streams ONCE to produce two wide-read + RMSNorm outputs (mixer_in, shortcut_in).
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];
    if (row >= N) return;

    float f1[8];
    float f2[8];
    for (uint s = 0; s < S; ++s) {
        f1[s] = float(T_IO(1.0f / (1.0f + exp(-read_logit1[s]))));
        f2[s] = float(T_IO(1.0f / (1.0f + exp(-read_logit2[s]))));
    }

    const uint base = row * S * D;
    float sum_sq1 = 0.0f;
    float sum_sq2 = 0.0f;
    for (uint col = tid; col < D; col += 256) {
        float m1 = 0.0f;
        float m2 = 0.0f;
        for (uint s = 0; s < S; ++s) {
            float xv = float(streams[base + s * D + col]);
            m1 = fma(f1[s], xv, m1);
            m2 = fma(f2[s], xv, m2);
        }
        float c1 = float(T_IO(m1));
        float c2 = float(T_IO(m2));
        sum_sq1 = fma(c1, c1, sum_sq1);
        sum_sq2 = fma(c2, c2, sum_sq2);
    }

    threadgroup float sg1[8];
    threadgroup float sg2[8];
    float s1 = simd_sum(sum_sq1);
    float s2 = simd_sum(sum_sq2);
    if ((tid & 31) == 0) {
        sg1[tid >> 5] = s1;
        sg2[tid >> 5] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot1 = (tid < 8) ? sg1[tid] : 0.0f;
    float tot2 = (tid < 8) ? sg2[tid] : 0.0f;
    tot1 = simd_sum(tot1);
    tot2 = simd_sum(tot2);
    if (tid == 0) {
        sg1[0] = rsqrt(tot1 / float(D) + eps[0]);
        sg2[0] = rsqrt(tot2 / float(D) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = sg1[0];
    float inv2 = sg2[0];

    const uint out_base = row * D;
    for (uint col = tid; col < D; col += 256) {
        float m1 = 0.0f;
        float m2 = 0.0f;
        for (uint s = 0; s < S; ++s) {
            float xv = float(streams[base + s * D + col]);
            m1 = fma(f1[s], xv, m1);
            m2 = fma(f2[s], xv, m2);
        }
        out1[out_base + col] = T_IO(float(T_IO(m1)) * inv1 * float(weight1[col]));
        out2[out_base + col] = T_IO(float(T_IO(m2)) * inv2 * float(weight2[col]));
    }
"""

_WIDE_READ2_RMS_1PASS_SOURCE = """
    // Single-pass register-cached dual wide read + RMSNorm for D <= 8192.
    // Grid: (256, N, 1), threadgroup: (256, 1, 1)
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];
    if (row >= N) return;

    float f1[8];
    float f2[8];
    for (uint s = 0; s < S; ++s) {
        f1[s] = float(T_IO(1.0f / (1.0f + exp(-read_logit1[s]))));
        f2[s] = float(T_IO(1.0f / (1.0f + exp(-read_logit2[s]))));
    }

    const uint base = row * S * D;
    float m1_buf[MAX_K];
    float m2_buf[MAX_K];
    float sum_sq1 = 0.0f;
    float sum_sq2 = 0.0f;
    uint k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        float m1 = 0.0f;
        float m2 = 0.0f;
        for (uint s = 0; s < S; ++s) {
            float xv = float(streams[base + s * D + col]);
            m1 = fma(f1[s], xv, m1);
            m2 = fma(f2[s], xv, m2);
        }
        float c1 = float(T_IO(m1));
        float c2 = float(T_IO(m2));
        m1_buf[k] = c1;
        m2_buf[k] = c2;
        sum_sq1 = fma(c1, c1, sum_sq1);
        sum_sq2 = fma(c2, c2, sum_sq2);
    }

    threadgroup float sg1[8];
    threadgroup float sg2[8];
    float s1 = simd_sum(sum_sq1);
    float s2 = simd_sum(sum_sq2);
    if ((tid & 31) == 0) {
        sg1[tid >> 5] = s1;
        sg2[tid >> 5] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot1 = (tid < 8) ? sg1[tid] : 0.0f;
    float tot2 = (tid < 8) ? sg2[tid] : 0.0f;
    tot1 = simd_sum(tot1);
    tot2 = simd_sum(tot2);
    if (tid == 0) {
        sg1[0] = rsqrt(tot1 / float(D) + eps[0]);
        sg2[0] = rsqrt(tot2 / float(D) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = sg1[0];
    float inv2 = sg2[0];

    const uint out_base = row * D;
    k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        out1[out_base + col] = T_IO(m1_buf[k] * inv1 * float(weight1[col]));
        out2[out_base + col] = T_IO(m2_buf[k] * inv2 * float(weight2[col]));
    }
"""

_WIDE_WRITE_SOURCE = """
    // Grid: (D, N, 1), threadgroup: (256, 1, 1)
    // streams: [N, S, D], update: [N, D] -> out: [N, S, D]
    const uint tid = thread_position_in_threadgroup.x;
    const uint col = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];

    threadgroup float w_sh[8];
    threadgroup float ret_sh[8];
    if (tid < S && S <= 8) {
        const float mf = max_forget[0];
        w_sh[tid] = 2.0f / (1.0f + exp(-write_logit[tid]));
        ret_sh[tid] = 1.0f - mf / (1.0f + exp(retention_logit[tid]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row >= N || col >= D) return;

    const float u = float(update[row * D + col]);
    const uint base = row * S * D + col;
    if (S <= 8) {
        for (uint s = 0; s < S; ++s) {
            float x = float(streams[base + s * D]);
            out[base + s * D] = T_IO(fma(u, w_sh[s], x * ret_sh[s]));
        }
    } else {
        const float mf = max_forget[0];
        for (uint s = 0; s < S; ++s) {
            float w = 2.0f / (1.0f + exp(-write_logit[s]));
            float ret = 1.0f - mf / (1.0f + exp(retention_logit[s]));
            float x = float(streams[base + s * D]);
            out[base + s * D] = T_IO(fma(u, w, x * ret));
        }
    }
"""

_WIDE_WRITE_ADD_SOURCE = """
    // Grid: (D, N, 1), threadgroup: (256, 1, 1)
    // Fuses u = T_IO(update1 + update2) into retention-discounted wide write.
    const uint tid = thread_position_in_threadgroup.x;
    const uint col = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];

    threadgroup float w_sh[8];
    threadgroup float ret_sh[8];
    if (tid < S && S <= 8) {
        const float mf = max_forget[0];
        w_sh[tid] = 2.0f / (1.0f + exp(-write_logit[tid]));
        ret_sh[tid] = 1.0f - mf / (1.0f + exp(retention_logit[tid]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row >= N || col >= D) return;

    const uint u_idx = row * D + col;
    const float u = float(T_IO(float(update1[u_idx]) + float(update2[u_idx])));
    const uint base = row * S * D + col;
    if (S <= 8) {
        for (uint s = 0; s < S; ++s) {
            float x = float(streams[base + s * D]);
            out[base + s * D] = T_IO(fma(u, w_sh[s], x * ret_sh[s]));
        }
    } else {
        const float mf = max_forget[0];
        for (uint s = 0; s < S; ++s) {
            float w = 2.0f / (1.0f + exp(-write_logit[s]));
            float ret = 1.0f - mf / (1.0f + exp(retention_logit[s]));
            float x = float(streams[base + s * D]);
            out[base + s * D] = T_IO(fma(u, w, x * ret));
        }
    }
"""

_WIDE_WRITE_READ_RMS_1PASS_SOURCE = """
    // Single-pass fused wide_write + wide_read_rms_norm for D <= 8192, S <= 8.
    // Reads streams and update once, writes updated streams_out, and computes
    // the post-write wide-read + RMSNorm in registers (0.0-ULP identical to
    // wide_write followed by wide_read_rms_norm).
    // Grid: (256, N, 1), threadgroup: (256, 1, 1)
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];
    if (row >= N) return;

    const float mf = max_forget[0];
    float w_f[8];
    float ret_f[8];
    float r_f[8];
    for (uint s = 0; s < S; ++s) {
        w_f[s] = 2.0f / (1.0f + exp(-write_logit[s]));
        ret_f[s] = 1.0f - mf / (1.0f + exp(retention_logit[s]));
        r_f[s] = float(T_IO(1.0f / (1.0f + exp(-read_logit[s]))));
    }

    const uint base = row * S * D;
    const uint u_base = row * D;
    float m_buf[MAX_K];
    float sum_sq = 0.0f;
    uint k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        const float u = float(update[u_base + col]);
        float mix = 0.0f;
        for (uint s = 0; s < S; ++s) {
            float x = float(streams[base + s * D + col]);
            T_IO ns = T_IO(fma(u, w_f[s], x * ret_f[s]));
            streams_out[base + s * D + col] = ns;
            mix = fma(r_f[s], float(ns), mix);
        }
        float m_cast = float(T_IO(mix));
        m_buf[k] = m_cast;
        sum_sq = fma(m_cast, m_cast, sum_sq);
    }

    threadgroup float sg_sums[8];
    float sg_sum = simd_sum(sum_sq);
    if ((tid & 31) == 0) {
        sg_sums[tid >> 5] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = (tid < 8) ? sg_sums[tid] : 0.0f;
    total = simd_sum(total);
    if (tid == 0) {
        sg_sums[0] = rsqrt(total / float(D) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        norm_out[u_base + col] = T_IO(m_buf[k] * inv_rms * float(norm_weight[col]));
    }
"""

_GDP_CONV_SILU_SPLIT_SOURCE = """
    // Fused GDP short-conv (kernel_size=4) + SiLU + Q/K/V split + conv_state
    // roll for decode and short verify blocks (1 <= TOK <= 16).
    // Reads qkv_gate [B, TOK, IN_STRIDE] in place without slicing, writes
    // contiguous q/k/v and either next conv_state [B, 3, CONV_DIM] or full
    // conv_input [B, 3 + TOK, CONV_DIM] (for MTP snapshot rollback).
    // Grid: (ceil(CONV_DIM / 256) * 256, B, 1), threadgroup: (256, 1, 1)
    const uint ch = thread_position_in_grid.x;
    const uint b = threadgroup_position_in_grid.y;
    if (ch >= uint(CONV_DIM)) return;

    constexpr int NKEEP = 3;
    constexpr int NROW = NKEEP + TOK;
    T_IO win[NROW];
    const size_t cs_base = size_t(b) * NKEEP * CONV_DIM + ch;
    for (int r = 0; r < NKEEP; ++r) {
        win[r] = conv_state[cs_base + size_t(r) * CONV_DIM];
    }
    const size_t in_base = size_t(b) * TOK * IN_STRIDE + ch;
    for (int t = 0; t < TOK; ++t) {
        win[NKEEP + t] = qkv_gate[in_base + size_t(t) * IN_STRIDE];
    }
    if (CAPTURE_INPUT) {
        const size_t ci_base = size_t(b) * NROW * CONV_DIM + ch;
        for (int r = 0; r < NROW; ++r) {
            conv_out[ci_base + size_t(r) * CONV_DIM] = win[r];
        }
    } else {
        for (int r = 0; r < NKEEP; ++r) {
            conv_out[cs_base + size_t(r) * CONV_DIM] = win[TOK + r];
        }
    }

    const size_t w_base = size_t(ch) * 4;
    const float w0 = float(conv_w[w_base + 0]);
    const float w1 = float(conv_w[w_base + 1]);
    const float w2 = float(conv_w[w_base + 2]);
    const float w3 = float(conv_w[w_base + 3]);
    for (int t = 0; t < TOK; ++t) {
        float acc = 0.0f;
        acc += float(win[t + 0]) * w0;
        acc += float(win[t + 1]) * w1;
        acc += float(win[t + 2]) * w2;
        acc += float(win[t + 3]) * w3;
        T_IO co = T_IO(acc);
        auto sy = 1 / (1 + metal::precise::exp(metal::abs(co)));
        T_IO sgm = (co < T_IO(0)) ? T_IO(sy) : T_IO(1 - sy);
        T_IO sv = co * sgm;
        if (ch < uint(Q_DIM)) {
            q_out[(size_t(b) * TOK + t) * Q_DIM + ch] = sv;
        } else if (ch < uint(Q_DIM + K_DIM)) {
            k_out[(size_t(b) * TOK + t) * K_DIM + (ch - uint(Q_DIM))] = sv;
        } else {
            v_out[(size_t(b) * TOK + t) * V_DIM + (ch - uint(Q_DIM + K_DIM))] = sv;
        }
    }
"""

_INDEXER_SCORES_D128_SOURCE = """
    // Fused NoPE DSA indexer score kernel for H heads of D=128 (decode, MTP verify & non-NAX).
    // Grid: (32, ceil(kv_len / 16), B * L), threadgroup: (32, 1, 1).
    // q: [B, L, H, 128], k: [B, kv_len, 128], w: [B, L, H] (fp32)
    // out: [B, L, kv_len] (T_OUT)
    const uint lane = thread_position_in_threadgroup.x; // 0..31
    const uint tile = threadgroup_position_in_grid.y;
    const uint bl = threadgroup_position_in_grid.z;

    const uint B = q_shape[0];
    const uint L = q_shape[1];
    const uint kv_len = k_shape[1];
    if (bl >= B * L) return;

    const uint b = bl / L;
    const uint l = bl % L;
    const uint k_start = tile * 16;
    if (k_start >= kv_len) return;

    const uint q_pos = uint(q_offset[0]) + l;

    // Load every head of q[b, l, :, lane*4..lane*4+3] and w[b, l, :] into registers.
    float qh[H][4];
    float wh[H];
    const uint q_base = (bl * H) * 128 + lane * 4;
    for (uint h = 0; h < H; ++h) {
        for (uint i = 0; i < 4; ++i) {
            qh[h][i] = float(q[q_base + h * 128 + i]);
        }
        wh[h] = w[bl * H + h];
    }

    const uint k_end = min(k_start + 16, kv_len);
    const uint k_batch_base = b * kv_len * 128;
    const uint out_base = bl * kv_len;

    for (uint kp = k_start; kp < k_end; ++kp) {
        if (kp > q_pos) {
            if (lane == 0) {
                out[out_base + kp] = T_OUT(sentinel[0]);
            }
            continue;
        }
        const uint k_off = k_batch_base + kp * 128 + lane * 4;
        float k0 = float(k[k_off + 0]);
        float k1 = float(k[k_off + 1]);
        float k2 = float(k[k_off + 2]);
        float k3 = float(k[k_off + 3]);

        float d[H];
        for (uint h = 0; h < H; ++h) {
            d[h] = simd_sum(
                fma(qh[h][0], k0, fma(qh[h][1], k1, fma(qh[h][2], k2, qh[h][3] * k3))));
        }

        if (lane == 0) {
            float sc = (d[0] > 0.0f ? d[0] : 0.0f) * wh[0]
                     + (d[1] > 0.0f ? d[1] : 0.0f) * wh[1]
                     + (d[2] > 0.0f ? d[2] : 0.0f) * wh[2]
                     + (d[3] > 0.0f ? d[3] : 0.0f) * wh[3];
            for (uint h = 4; h < H; ++h) {
                sc += (d[h] > 0.0f ? d[h] : 0.0f) * wh[h];
            }
            out[out_base + kp] = T_OUT(sc);
        }
    }
"""

_RMS_NORM_GATED_64_SOURCE = """
    // Grid: (32, G, N), threadgroup: (32, 4, 1)
    // x, gate: [N, G, 64], weight: [G * 64] -> out: [N, G, 64]
    const uint lane = thread_position_in_grid.x;
    const uint g = thread_position_in_grid.y;
    const uint row = thread_position_in_grid.z;
    const uint N = x_shape[0];
    const uint G = x_shape[1];
    if (row >= N || g >= G) return;

    const uint base = (row * G + g) * 64;
    const uint wbase = g * 64;

    float x0 = float(x[base + lane]);
    float g0 = float(gate[base + lane]);
    float v0 = x0 * (g0 / (1.0f + exp(-g0)));

    float x1 = float(x[base + lane + 32]);
    float g1 = float(gate[base + lane + 32]);
    float v1 = x1 * (g1 / (1.0f + exp(-g1)));

    float sq = simd_sum(v0 * v0 + v1 * v1);
    float inv_rms = rsqrt(sq * (1.0f / 64.0f) + eps[0]);

    out[base + lane] = T_IO(v0 * inv_rms * float(weight[wbase + lane]));
    out[base + lane + 32] = T_IO(v1 * inv_rms * float(weight[wbase + lane + 32]));
"""

_DUAL_RMS_NORM_CONCAT_SOURCE = """
    // Single-pass dual RMSNorm + last-axis concat for MTP (enorm(a) || hnorm(b)).
    // a, b: [N, D], wa, wb: [D] -> out: [N, 2 * D]
    // Grid: (256, N, 1), threadgroup: (256, 1, 1)
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = a_shape[0];
    const uint D = a_shape[1];
    if (row >= N) return;

    const size_t in_base = size_t(row) * D;
    float a_buf[MAX_K];
    float b_buf[MAX_K];
    float sum_a = 0.0f;
    float sum_b = 0.0f;
    uint k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        float av = float(a[in_base + col]);
        float bv = float(b[in_base + col]);
        a_buf[k] = av;
        b_buf[k] = bv;
        sum_a = fma(av, av, sum_a);
        sum_b = fma(bv, bv, sum_b);
    }

    threadgroup float sg_a[8];
    threadgroup float sg_b[8];
    float sa = simd_sum(sum_a);
    float sb = simd_sum(sum_b);
    if ((tid & 31) == 0) {
        sg_a[tid >> 5] = sa;
        sg_b[tid >> 5] = sb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_a = (tid < 8) ? sg_a[tid] : 0.0f;
    float tot_b = (tid < 8) ? sg_b[tid] : 0.0f;
    tot_a = simd_sum(tot_a);
    tot_b = simd_sum(tot_b);
    if (tid == 0) {
        sg_a[0] = rsqrt(tot_a / float(D) + eps[0]);
        sg_b[0] = rsqrt(tot_b / float(D) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_a = sg_a[0];
    const float inv_b = sg_b[0];

    const size_t out_base = size_t(row) * (2 * D);
    k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        out[out_base + col] = T_IO(a_buf[k] * inv_a * float(wa[col]));
        out[out_base + D + col] = T_IO(b_buf[k] * inv_b * float(wb[col]));
    }
"""

_CLAMPED_RELU2_SOURCE = """
    const uint idx = thread_position_in_grid.x;
    const uint total = x_shape[0];
    if (idx >= total) return;

    const float sc = clamp_scale[0];
    float xv = float(x[idx]);
    float clamped = float(T_IO(sc * tanh(xv / sc)));
    float r = clamped > 0.0f ? clamped : 0.0f;
    out[idx] = T_IO(r * r);
"""

_KERNELS: dict[str, Any] = {}


def _get_kernel(
    name: str,
    inputs: list[str],
    outputs: list[str],
    source: str,
    header: str = "",
) -> Any:
    k = _KERNELS.get(name)
    if k is None:
        k = mx.fast.metal_kernel(
            name=name,
            input_names=inputs,
            output_names=outputs,
            source=source,
            header=header,
        )
        _KERNELS[name] = k
    return k


def wide_read_rms_norm(
    streams: mx.array, read_logit: mx.array, weight: mx.array, eps: float
) -> mx.array:
    """Fused wide-residual stream readout + RMSNorm."""
    orig_shape = streams.shape
    num_rows = orig_shape[0] * orig_shape[1]
    num_streams, hidden = orig_shape[2], orig_shape[3]
    if mx.default_device() != mx.gpu or num_streams > 8 or num_rows == 0:
        factors = mx.sigmoid(read_logit.astype(mx.float32)).astype(streams.dtype)
        mix = mx.sum(
            streams.astype(mx.float32) * factors.astype(mx.float32)[None, None, :, None],
            axis=-2,
        ).astype(streams.dtype)
        return mx.fast.rms_norm(mix, weight, eps)

    use_1pass = hidden <= 8192
    kernel = _get_kernel(
        "ml5_wide_read_rms_1p" if use_1pass else "ml5_wide_read_rms",
        ["streams", "read_logit", "weight", "eps"],
        ["out"],
        _WIDE_READ_RMS_1PASS_SOURCE if use_1pass else _WIDE_READ_RMS_SOURCE,
    )
    flat = mx.contiguous(streams.reshape(num_rows, num_streams, hidden))
    template = [("T_IO", streams.dtype)]
    if use_1pass:
        template.append(("MAX_K", 16 if hidden <= 4096 else 32))
    (out,) = kernel(
        inputs=[
            flat,
            mx.contiguous(read_logit.astype(mx.float32)),
            mx.contiguous(weight),
            mx.array([eps], dtype=mx.float32),
        ],
        template=template,
        grid=(256, num_rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(num_rows, hidden)],
        output_dtypes=[streams.dtype],
    )
    return out.reshape(orig_shape[0], orig_shape[1], hidden)


def wide_read2_rms_norm(
    streams: mx.array,
    read_logit1: mx.array,
    weight1: mx.array,
    read_logit2: mx.array,
    weight2: mx.array,
    eps: float,
) -> tuple[mx.array, mx.array]:
    """Fused dual wide-residual readout + RMSNorm (mixer + MoE shortcut in one pass)."""
    orig_shape = streams.shape
    num_rows = orig_shape[0] * orig_shape[1]
    num_streams, hidden = orig_shape[2], orig_shape[3]
    if mx.default_device() != mx.gpu or num_streams > 8 or num_rows == 0:
        return (
            wide_read_rms_norm(streams, read_logit1, weight1, eps),
            wide_read_rms_norm(streams, read_logit2, weight2, eps),
        )

    use_1pass = hidden <= 8192
    kernel = _get_kernel(
        "ml5_wide_read2_rms_1p" if use_1pass else "ml5_wide_read2_rms",
        ["streams", "read_logit1", "weight1", "read_logit2", "weight2", "eps"],
        ["out1", "out2"],
        _WIDE_READ2_RMS_1PASS_SOURCE if use_1pass else _WIDE_READ2_RMS_SOURCE,
    )
    flat = mx.contiguous(streams.reshape(num_rows, num_streams, hidden))
    template = [("T_IO", streams.dtype)]
    if use_1pass:
        template.append(("MAX_K", 16 if hidden <= 4096 else 32))
    out1, out2 = kernel(
        inputs=[
            flat,
            mx.contiguous(read_logit1.astype(mx.float32)),
            mx.contiguous(weight1),
            mx.contiguous(read_logit2.astype(mx.float32)),
            mx.contiguous(weight2),
            mx.array([eps], dtype=mx.float32),
        ],
        template=template,
        grid=(256, num_rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(num_rows, hidden), (num_rows, hidden)],
        output_dtypes=[streams.dtype, streams.dtype],
    )
    out_shape = (orig_shape[0], orig_shape[1], hidden)
    return out1.reshape(out_shape), out2.reshape(out_shape)


def wide_write(
    streams: mx.array,
    update: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    max_forget: float,
) -> mx.array:
    """Fused retention-discounted wide-residual stream write."""
    orig_shape = streams.shape
    num_rows = orig_shape[0] * orig_shape[1]
    num_streams, hidden = orig_shape[2], orig_shape[3]
    if mx.default_device() != mx.gpu or num_rows == 0:
        write_w = 2.0 * mx.sigmoid(write_logit.astype(mx.float32))
        retention = 1.0 - max_forget * mx.sigmoid(-retention_logit.astype(mx.float32))
        out = (
            streams.astype(mx.float32) * retention[None, None, :, None]
            + update.astype(mx.float32)[:, :, None, :] * write_w[None, None, :, None]
        )
        return out.astype(streams.dtype)

    kernel = _get_kernel(
        "ml5_wide_write",
        ["streams", "update", "write_logit", "retention_logit", "max_forget"],
        ["out"],
        _WIDE_WRITE_SOURCE,
    )
    flat_s = mx.contiguous(streams.reshape(num_rows, num_streams, hidden))
    flat_u = mx.contiguous(update.reshape(num_rows, hidden))
    tg_x = min(256, hidden)
    grid_x = ((hidden + tg_x - 1) // tg_x) * tg_x
    (out,) = kernel(
        inputs=[
            flat_s,
            flat_u,
            mx.contiguous(write_logit.astype(mx.float32)),
            mx.contiguous(retention_logit.astype(mx.float32)),
            mx.array([max_forget], dtype=mx.float32),
        ],
        template=[("T_IO", streams.dtype)],
        grid=(grid_x, num_rows, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(num_rows, num_streams, hidden)],
        output_dtypes=[streams.dtype],
    )
    return out.reshape(orig_shape)


def wide_write_add(
    streams: mx.array,
    update1: mx.array,
    update2: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    max_forget: float,
) -> mx.array:
    """Fused (update1 + update2) and retention-discounted wide-residual write."""
    orig_shape = streams.shape
    num_rows = orig_shape[0] * orig_shape[1]
    num_streams, hidden = orig_shape[2], orig_shape[3]
    if (
        mx.default_device() != mx.gpu
        or num_rows == 0
        or update1.dtype != streams.dtype
        or update2.dtype != streams.dtype
    ):
        return wide_write(
            streams, update1 + update2, write_logit, retention_logit, max_forget
        )

    kernel = _get_kernel(
        "ml5_wide_write_add",
        ["streams", "update1", "update2", "write_logit", "retention_logit", "max_forget"],
        ["out"],
        _WIDE_WRITE_ADD_SOURCE,
    )
    flat_s = mx.contiguous(streams.reshape(num_rows, num_streams, hidden))
    flat_u1 = mx.contiguous(update1.reshape(num_rows, hidden))
    flat_u2 = mx.contiguous(update2.reshape(num_rows, hidden))
    tg_x = min(256, hidden)
    grid_x = ((hidden + tg_x - 1) // tg_x) * tg_x
    (out,) = kernel(
        inputs=[
            flat_s,
            flat_u1,
            flat_u2,
            mx.contiguous(write_logit.astype(mx.float32)),
            mx.contiguous(retention_logit.astype(mx.float32)),
            mx.array([max_forget], dtype=mx.float32),
        ],
        template=[("T_IO", streams.dtype)],
        grid=(grid_x, num_rows, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(num_rows, num_streams, hidden)],
        output_dtypes=[streams.dtype],
    )
    return out.reshape(orig_shape)


def wide_write_read_rms_norm(
    streams: mx.array,
    update: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    max_forget: float,
    read_logit: mx.array,
    norm_weight: mx.array,
    eps: float,
) -> tuple[mx.array, mx.array]:
    """Fused wide_write + wide_read_rms_norm in one single-pass Metal dispatch."""
    orig_shape = streams.shape
    num_rows = orig_shape[0] * orig_shape[1]
    num_streams, hidden = orig_shape[2], orig_shape[3]
    if (
        mx.default_device() != mx.gpu
        or num_streams > 8
        or hidden > 8192
        or num_rows == 0
    ):
        updated = wide_write(streams, update, write_logit, retention_logit, max_forget)
        normed = wide_read_rms_norm(updated, read_logit, norm_weight, eps)
        return updated, normed

    kernel = _get_kernel(
        "ml5_wide_write_read_rms_1p",
        [
            "streams",
            "update",
            "write_logit",
            "retention_logit",
            "max_forget",
            "read_logit",
            "norm_weight",
            "eps",
        ],
        ["streams_out", "norm_out"],
        _WIDE_WRITE_READ_RMS_1PASS_SOURCE,
    )
    flat_s = mx.contiguous(streams.reshape(num_rows, num_streams, hidden))
    flat_u = mx.contiguous(update.reshape(num_rows, hidden))
    streams_out, norm_out = kernel(
        inputs=[
            flat_s,
            flat_u,
            mx.contiguous(write_logit.astype(mx.float32)),
            mx.contiguous(retention_logit.astype(mx.float32)),
            mx.array([max_forget], dtype=mx.float32),
            mx.contiguous(read_logit.astype(mx.float32)),
            mx.contiguous(norm_weight),
            mx.array([eps], dtype=mx.float32),
        ],
        template=[
            ("T_IO", streams.dtype),
            ("MAX_K", 16 if hidden <= 4096 else 32),
        ],
        grid=(256, num_rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(num_rows, num_streams, hidden), (num_rows, hidden)],
        output_dtypes=[streams.dtype, streams.dtype],
    )
    return streams_out.reshape(orig_shape), norm_out.reshape(
        orig_shape[0], orig_shape[1], hidden
    )


def gdp_conv_silu_split(
    qkv_gate: mx.array,
    conv_state: mx.array,
    conv_weight: mx.array,
    *,
    q_dim: int,
    k_dim: int,
    v_dim: int,
    capture_input: bool = False,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Fused 4-tap depthwise conv1d + SiLU + Q/K/V split + conv_state roll.

    Reads ``qkv_gate`` [B, T, >=conv_dim] in place (1 <= T <= 16) and returns
    ``(q [B, T, q_dim], k [B, T, k_dim], v [B, T, v_dim], conv_out)`` where
    ``conv_out`` is either ``conv_input`` [B, 3 + T, conv_dim] (when
    ``capture_input=True`` for MTP rollback) or ``next_conv_state``
    [B, 3, conv_dim].
    """
    batch, seq_len, in_stride = qkv_gate.shape
    conv_dim = q_dim + k_dim + v_dim
    kernel = _get_kernel(
        "ml5_gdp_conv_silu_split",
        ["qkv_gate", "conv_state", "conv_w"],
        ["q_out", "k_out", "v_out", "conv_out"],
        _GDP_CONV_SILU_SPLIT_SOURCE,
    )
    grid_x = ((conv_dim + 255) // 256) * 256
    conv_out_len = (3 + seq_len) if capture_input else 3
    q_out, k_out, v_out, conv_out = kernel(
        inputs=[
            mx.contiguous(qkv_gate),
            mx.contiguous(conv_state),
            mx.contiguous(conv_weight),
        ],
        template=[
            ("T_IO", qkv_gate.dtype),
            ("TOK", seq_len),
            ("Q_DIM", q_dim),
            ("K_DIM", k_dim),
            ("V_DIM", v_dim),
            ("CONV_DIM", conv_dim),
            ("IN_STRIDE", in_stride),
            ("CAPTURE_INPUT", int(capture_input)),
        ],
        grid=(grid_x, batch, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (batch, seq_len, q_dim),
            (batch, seq_len, k_dim),
            (batch, seq_len, v_dim),
            (batch, conv_out_len, conv_dim),
        ],
        output_dtypes=[qkv_gate.dtype] * 4,
    )
    return q_out, k_out, v_out, conv_out


def rms_norm_gated_64(
    x: mx.array, gate: mx.array, weight: mx.array, eps: float
) -> mx.array:
    """Fused Mamba2-order grouped RMSNorm (group_size=64): rms_norm(x * silu(gate)) * w."""
    orig_shape = x.shape
    dim = orig_shape[-1]
    num_groups = dim // 64
    num_rows = x.size // dim
    if mx.default_device() != mx.gpu or dim % 64 != 0 or num_rows == 0:
        xf = x.astype(mx.float32) * (
            gate.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))
        )
        xg = xf.reshape(*orig_shape[:-1], -1, 64)
        var = mx.mean(xg * xg, axis=-1, keepdims=True)
        normed = (xg * mx.rsqrt(var + eps)).reshape(orig_shape)
        return (normed * weight.astype(mx.float32)).astype(x.dtype)

    kernel = _get_kernel(
        "ml5_rms_norm_gated_64",
        ["x", "gate", "weight", "eps"],
        ["out"],
        _RMS_NORM_GATED_64_SOURCE,
    )
    x_3d = mx.contiguous(x.reshape(num_rows, num_groups, 64))
    g_3d = mx.contiguous(gate.reshape(num_rows, num_groups, 64))
    tg_y = min(4, num_groups)
    grid_y = ((num_groups + tg_y - 1) // tg_y) * tg_y
    (out,) = kernel(
        inputs=[
            x_3d,
            g_3d,
            mx.contiguous(weight),
            mx.array([eps], dtype=mx.float32),
        ],
        template=[("T_IO", x.dtype)],
        grid=(32, grid_y, num_rows),
        threadgroup=(32, tg_y, 1),
        output_shapes=[(num_rows, num_groups, 64)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(orig_shape)


_MXFP4_HEADER = """
#include <metal_stdlib>
using namespace metal;

inline float e8m0_to_float(uint e) {
    // E8M0: 0 -> 2^-127, 255 -> qNaN, else 2^(e - 127).
    return as_type<float>(e == 0u ? 0x00400000u : (e == 255u ? 0x7fc00000u : (e << 23)));
}

inline void acc8_fp4_f4(uint word, float4 lo, float4 hi, thread float4 &s) {
    uint u0 = word;
    ushort4 h0 = ushort4(
        ushort(((u0 & 0x0007u) << 9) | ((u0 & 0x0008u) << 12)),
        ushort(((u0 & 0x0070u) << 5) | ((u0 & 0x0080u) <<  8)),
        ushort(((u0 & 0x0700u) << 1) | ((u0 & 0x0800u) <<  4)),
        ushort(((u0 & 0x7000u) >> 3) |  (u0 & 0x8000u))
    );
    uint u1 = word >> 16;
    ushort4 h1 = ushort4(
        ushort(((u1 & 0x0007u) << 9) | ((u1 & 0x0008u) << 12)),
        ushort(((u1 & 0x0070u) << 5) | ((u1 & 0x0080u) <<  8)),
        ushort(((u1 & 0x0700u) << 1) | ((u1 & 0x0800u) <<  4)),
        ushort(((u1 & 0x7000u) >> 3) |  (u1 & 0x8000u))
    );
    s = fma(lo, float4(as_type<half4>(h0)), s);
    s = fma(hi, float4(as_type<half4>(h1)), s);
}

inline float dot32_fp4_f4(
    uint4 w,
    float4 a0, float4 a1, float4 a2, float4 a3,
    float4 a4, float4 a5, float4 a6, float4 a7
) {
    float4 s = float4(0.0f);
    acc8_fp4_f4(w.x, a0, a1, s);
    acc8_fp4_f4(w.y, a2, a3, s);
    acc8_fp4_f4(w.z, a4, a5, s);
    acc8_fp4_f4(w.w, a6, a7, s);
    return (s.x + s.y) + (s.z + s.w);
}

inline void decode8_fp4_f4(uint word, thread float4 &lo, thread float4 &hi) {
    uint u0 = word;
    ushort4 h0 = ushort4(
        ushort(((u0 & 0x0007u) << 9) | ((u0 & 0x0008u) << 12)),
        ushort(((u0 & 0x0070u) << 5) | ((u0 & 0x0080u) <<  8)),
        ushort(((u0 & 0x0700u) << 1) | ((u0 & 0x0800u) <<  4)),
        ushort(((u0 & 0x7000u) >> 3) |  (u0 & 0x8000u))
    );
    uint u1 = word >> 16;
    ushort4 h1 = ushort4(
        ushort(((u1 & 0x0007u) << 9) | ((u1 & 0x0008u) << 12)),
        ushort(((u1 & 0x0070u) << 5) | ((u1 & 0x0080u) <<  8)),
        ushort(((u1 & 0x0700u) << 1) | ((u1 & 0x0800u) <<  4)),
        ushort(((u1 & 0x7000u) >> 3) |  (u1 & 0x8000u))
    );
    lo = float4(as_type<half4>(h0));
    hi = float4(as_type<half4>(h1));
}

inline float dot32_decoded_f4(
    float4 d0, float4 d1, float4 d2, float4 d3,
    float4 d4, float4 d5, float4 d6, float4 d7,
    float4 a0, float4 a1, float4 a2, float4 a3,
    float4 a4, float4 a5, float4 a6, float4 a7
) {
    float4 s = float4(0.0f);
    s = fma(a0, d0, s);
    s = fma(a1, d1, s);
    s = fma(a2, d2, s);
    s = fma(a3, d3, s);
    s = fma(a4, d4, s);
    s = fma(a5, d5, s);
    s = fma(a6, d6, s);
    s = fma(a7, d7, s);
    return (s.x + s.y) + (s.z + s.w);
}

inline void unpack_bf16x8(uint4 u, thread float4 &lo, thread float4 &hi) {
    lo = float4(
        as_type<float>(u.x << 16),
        as_type<float>(u.x & 0xFFFF0000u),
        as_type<float>(u.y << 16),
        as_type<float>(u.y & 0xFFFF0000u)
    );
    hi = float4(
        as_type<float>(u.z << 16),
        as_type<float>(u.z & 0xFFFF0000u),
        as_type<float>(u.w << 16),
        as_type<float>(u.w & 0xFFFF0000u)
    );
}
"""

_MXFP4_RELU2 = """
    constexpr uint NUM_SG = 4;
    constexpr uint R_PER_LG = 2;
    constexpr uint TGS = NUM_SG * 32;
    constexpr uint ROWS_PER_TG = NUM_SG * 4 * R_PER_LG;
    constexpr uint G = K / 32;
    constexpr uint X_F4 = K / 4;
    constexpr uint G_ITERS = G / 8;

    const uint tid = thread_position_in_threadgroup.x;
    const uint tg_x = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;

    const uint sg = tid >> 5;
    const uint lane = tid & 31;
    const uint lg = lane >> 3;
    const uint rlane = lane & 7;

    const uint tok = slot / TOPK;
    const uint expert = uint(indices[slot]);

    threadgroup float4 x_sh[G][9];
    const device bfloat4* x4 = (const device bfloat4*)(x + size_t(tok) * K);
    for (uint idx4 = tid; idx4 < X_F4; idx4 += TGS) {
        x_sh[idx4 >> 3][idx4 & 7] = float4(x4[idx4]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row_base = tg_x * ROWS_PER_TG + (sg * 4 + lg) * R_PER_LG;
    const size_t exp_row_base = size_t(expert) * N + row_base;
    const device uint4* w4 = (const device uint4*)weight;

    float acc[R_PER_LG];
    #pragma unroll
    for (uint r = 0; r < R_PER_LG; ++r) {
        acc[r] = 0.0f;
    }

    #pragma unroll
    for (uint gi = 0; gi < G_ITERS; ++gi) {
        const uint g = rlane + gi * 8;
        float4 a0 = x_sh[g][0];
        float4 a1 = x_sh[g][1];
        float4 a2 = x_sh[g][2];
        float4 a3 = x_sh[g][3];
        float4 a4 = x_sh[g][4];
        float4 a5 = x_sh[g][5];
        float4 a6 = x_sh[g][6];
        float4 a7 = x_sh[g][7];

        #pragma unroll
        for (uint r = 0; r < R_PER_LG; ++r) {
            const size_t idx = (exp_row_base + r) * G + g;
            const uint4 w = w4[idx];
            const float scale = e8m0_to_float(uint(scales[idx]));
            const float dot = dot32_fp4_f4(w, a0, a1, a2, a3, a4, a5, a6, a7);
            acc[r] = fma(dot * 16384.0f, scale, acc[r]);
        }
    }

    const float lim = limit[0];
    const float inv_lim = 1.0f / lim;
    const size_t out_base = size_t(slot) * N + row_base;

    #pragma unroll
    for (uint r = 0; r < R_PER_LG; ++r) {
        float v = acc[r];
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (rlane == 0) {
            // Both the projection and tanh clamp round to bfloat before the square.
            float z = float(bfloat(v));
            if (z > 0.0f) {
                z = float(bfloat(lim * tanh(z * inv_lim)));
                out[out_base + r] = bfloat(z * z);
            } else {
                out[out_base + r] = bfloat(0.0f);
            }
        }
    }
"""

_MXFP4_W2_WEIGHTED_SUM = """
    constexpr uint K_SG = 5;
    constexpr uint K_PER_SG = 2;
    constexpr uint R_PER_TG = 2;
    constexpr uint G_IN = K_IN / 32;
    constexpr uint G_ITERS = G_IN / 32;

    const uint tid = thread_position_in_threadgroup.x;
    const uint tg_x = threadgroup_position_in_grid.x;
    const uint tok = threadgroup_position_in_grid.y;

    const uint sg = tid >> 5;
    const uint lane = tid & 31;

    const uint row_base = tg_x * R_PER_TG;
    const device uint4* w4 = (const device uint4*)weight;

    float acc[R_PER_TG];
    #pragma unroll
    for (uint r = 0; r < R_PER_TG; ++r) {
        acc[r] = 0.0f;
    }

    const size_t idx_tok_base = size_t(tok) * 10;
    const uint k_start = sg * K_PER_SG;
    const uint k_end = k_start + K_PER_SG;

    for (uint k = k_start; k < k_end; ++k) {
        const uint expert = uint(indices[idx_tok_base + k]);
        const float sc = float(scores[idx_tok_base + k]);
        const device uint4* hu4 = (const device uint4*)(h + (idx_tok_base + k) * K_IN);
        const size_t exp_row_base = size_t(expert) * N_OUT + row_base;

        #pragma unroll
        for (uint gi = 0; gi < G_ITERS; ++gi) {
            const uint g = lane + gi * 32;
            const uint4 u0 = hu4[g * 4 + 0];
            const uint4 u1 = hu4[g * 4 + 1];
            const uint4 u2 = hu4[g * 4 + 2];
            const uint4 u3 = hu4[g * 4 + 3];

            float4 a0, a1, a2, a3, a4, a5, a6, a7;
            unpack_bf16x8(u0, a0, a1);
            unpack_bf16x8(u1, a2, a3);
            unpack_bf16x8(u2, a4, a5);
            unpack_bf16x8(u3, a6, a7);

            #pragma unroll
            for (uint r = 0; r < R_PER_TG; ++r) {
                const size_t idx = (exp_row_base + r) * G_IN + g;
                const uint4 w = w4[idx];
                const float scale = e8m0_to_float(uint(scales[idx]));
                const float dot = dot32_fp4_f4(w, a0, a1, a2, a3, a4, a5, a6, a7);
                acc[r] = fma((dot * 16384.0f) * scale, sc, acc[r]);
            }
        }
    }

    threadgroup float sg_partial[K_SG][R_PER_TG];
    #pragma unroll
    for (uint r = 0; r < R_PER_TG; ++r) {
        float sum_r = simd_sum(acc[r]);
        if (lane == 0) {
            sg_partial[sg][r] = sum_r;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0 && lane < R_PER_TG) {
        float total = 0.0f;
        #pragma unroll
        for (uint s = 0; s < K_SG; ++s) {
            total += sg_partial[s][lane];
        }
        out[size_t(tok) * N_OUT + row_base + lane] = bfloat(total);
    }
"""


def mxfp4_relu2(
    x: mx.array, weight: mx.array, scales: mx.array, indices: mx.array, limit: float
) -> mx.array:
    """Project selected expert inputs through MXFP4 w1 and apply clamped ReLU2."""
    k = x.shape[-1]
    n = weight.shape[1]
    top_k = indices.shape[-1]
    kernel = _get_kernel(
        "ml5_mxfp4_relu2_v2",
        ["x", "weight", "scales", "indices", "limit"],
        ["out"],
        _MXFP4_RELU2,
        header=_MXFP4_HEADER,
    )
    return kernel(
        inputs=[x, weight, scales, indices, mx.array([limit], dtype=mx.float32)],
        template=[("K", k), ("N", n), ("TOPK", top_k)],
        grid=((n // 32) * 128, indices.size, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(*indices.shape, 1, n)],
        output_dtypes=[mx.bfloat16],
    )[0]


_MXFP4_DOWN = """
    constexpr uint R = 8;
    constexpr uint V = 16;
    const uint lane = thread_position_in_grid.x % 32;
    const size_t slot = size_t(thread_position_in_grid.y);
    const uint base = (thread_position_in_grid.x / 32) * R;
    const size_t row = size_t(indices[slot]) * N + base;
    float acc[R] = {};
    for (uint p = lane * V; p < K; p += 32 * V) {
        float a[V];
        for (uint i = 0; i < V; ++i)
            a[i] = float(x[slot * K + p + i]);
        for (uint r = 0; r < R; ++r) {
            size_t word_offset = (row + r) * (K / 8) + p / 8;
            uint e = scales[word_offset / 4];
            float scale = as_type<float>(e == 0 ? 0x400000u :
                                         (e == 255 ? 0x7fc00000u : e << 23));
            float d[V];
            for (uint j = 0; j < V; j += 8) {
                uint word = weight[word_offset + j / 8];
                for (uint i = 0; i < 4; ++i) {
                    uint bits = word >> (4 * i);
                    uint pair = ((bits & 0x00070007u) << 9) | ((bits & 0x00080008u) << 12);
                    half2 vals = as_type<half2>(pair) * half(16384);
                    d[j + i] = float(vals.x);
                    d[j + i + 4] = float(vals.y);
                }
            }
            float dot = (a[0]*d[0] + a[1]*d[1] + a[2]*d[2] + a[3]*d[3])
                      + (a[4]*d[4] + a[5]*d[5] + a[6]*d[6] + a[7]*d[7])
                      + (a[8]*d[8] + a[9]*d[9] + a[10]*d[10] + a[11]*d[11])
                      + (a[12]*d[12] + a[13]*d[13] + a[14]*d[14] + a[15]*d[15]);
            acc[r] += dot * scale;
        }
    }
    for (uint r = 0; r < R; ++r) {
        float value = simd_sum(acc[r]);
        if (lane == 0)
            out[slot * N + base + r] = bfloat(value);
    }
"""


def mxfp4_down(
    x: mx.array, weight: mx.array, scales: mx.array, indices: mx.array
) -> mx.array:
    """Project routed activations back to the latent width through MXFP4 w2."""
    k = x.shape[-1]
    n = weight.shape[1]
    kernel = _get_kernel(
        "ml5_mxfp4_down", ["x", "weight", "scales", "indices"], ["out"], _MXFP4_DOWN
    )
    return kernel(
        inputs=[x, weight, scales, indices],
        template=[("K", k), ("N", n)],
        grid=((n // 8) * 32, indices.size, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(*indices.shape, 1, n)],
        output_dtypes=[mx.bfloat16],
    )[0]


def mxfp4_w2_weighted_sum(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    scores: mx.array,
) -> mx.array:
    """Fused MXFP4 w2 down-projection + weighted sum over top_k=10 experts."""
    b, t = indices.shape[:2]
    m = b * t
    k_in = h.shape[-1]
    n_out = weight.shape[1]
    kernel = _get_kernel(
        "ml5_mxfp4_w2_weighted_sum",
        ["h", "weight", "scales", "indices", "scores"],
        ["out"],
        _MXFP4_W2_WEIGHTED_SUM,
        header=_MXFP4_HEADER,
    )
    return kernel(
        inputs=[h, weight, scales, indices, scores],
        template=[("K_IN", k_in), ("N_OUT", n_out)],
        grid=((n_out // 2) * 160, m, 1),
        threadgroup=(160, 1, 1),
        output_shapes=[(b, t, n_out)],
        output_dtypes=[mx.bfloat16],
    )[0]


_GROUP_EXPERT_ROUTES_SOURCE = """
    // Zero-sync single-threadgroup bitonic sort grouping route slots by expert.
    // Grid: (NT, 1, 1), threadgroup: (NT, 1, 1), NT in {64, 128, 256}, S <= NT.
    const uint tid = thread_position_in_threadgroup.x;
    threadgroup uint64_t keys[NT];
    if (tid < uint(S)) {
        uint exp_id = uint(indices[tid]);
        keys[tid] = (uint64_t(exp_id) << 16) | uint64_t(tid);
    } else {
        keys[tid] = 0xFFFFFFFFFFFFFFFFULL;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint size = 2u; size <= uint(NT); size <<= 1) {
        const bool asc = ((tid & size) == 0u);
        for (uint stride = size >> 1; stride > 0u; stride >>= 1) {
            const uint partner = tid ^ stride;
            if (partner > tid) {
                uint64_t a = keys[tid];
                uint64_t b = keys[partner];
                if (asc ? (a > b) : (a < b)) {
                    keys[tid] = b;
                    keys[partner] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup uint is_start[NT];
    uint my_exp = 0xFFFFFFFFu;
    if (tid < uint(S)) {
        uint64_t kv = keys[tid];
        my_exp = uint(kv >> 16);
        sorted_slots[tid] = uint(kv & 0xFFFFu);
        uint prev_exp = (tid == 0u) ? 0xFFFFFFFFu : uint(keys[tid - 1u] >> 16);
        is_start[tid] = (tid == 0u || my_exp != prev_exp) ? 1u : 0u;
    } else {
        is_start[tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint NSG = uint(NT) / 32u;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint v = is_start[tid];
    const uint sg_incl = simd_prefix_inclusive_sum(v);
    threadgroup uint sg_totals[8];
    if (lane == 31u) {
        sg_totals[sg] = sg_incl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_offset = 0u;
    for (uint s = 0u; s < sg; ++s) {
        sg_offset += sg_totals[s];
    }
    const uint incl = sg_offset + sg_incl;
    uint total_groups = 0u;
    for (uint s = 0u; s < NSG; ++s) {
        total_groups += sg_totals[s];
    }

    if (tid < uint(S) && tid >= total_groups) {
        unique_experts[tid] = 0xFFFFFFFFu;
        group_offsets[tid] = uint(S);
    }
    if (tid == 0u) {
        group_offsets[S] = uint(S);
        group_count[0] = total_groups;
    }
    if (tid < uint(S) && v == 1u) {
        const uint g = incl - 1u;
        unique_experts[g] = my_exp;
        group_offsets[g] = tid;
    }
"""

_MXFP4_RELU2_GROUPED_SOURCE = """
    // Zero-sync expert-grouped MXFP4 w1 + clamped ReLU2 across co-activated tokens.
    // Loads each unique expert's quantized weight once per tile of up to TILE_C=4 tokens.
    // 0.0-ULP bit-identical to _MXFP4_RELU2.
    constexpr uint TILE_C = 4;
    constexpr uint NUM_SG = 4;
    constexpr uint R_PER_LG = 2;
    constexpr uint TGS = NUM_SG * 32;
    constexpr uint ROWS_PER_TG = NUM_SG * 4 * R_PER_LG;
    constexpr uint G = K / 32;
    constexpr uint X_F4 = K / 4;
    constexpr uint G_ITERS = G / 8;

    const uint g_idx_tg = threadgroup_position_in_grid.y;
    if (g_idx_tg >= group_count[0]) return;

    const uint tid = thread_position_in_threadgroup.x;
    const uint tg_x = threadgroup_position_in_grid.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31;
    const uint lg = lane >> 3;
    const uint rlane = lane & 7;

    const uint expert = unique_experts[g_idx_tg];
    const uint start = group_offsets[g_idx_tg];
    const uint end = group_offsets[g_idx_tg + 1u];

    const uint row_base = tg_x * ROWS_PER_TG + (sg * 4 + lg) * R_PER_LG;
    const size_t exp_row_base = size_t(expert) * N + row_base;
    const device uint4* w4 = (const device uint4*)weight;
    const float lim = limit[0];
    const float inv_lim = 1.0f / lim;

    threadgroup bfloat4 x_sh[TILE_C][G][8];

    for (uint c0 = start; c0 < end; c0 += TILE_C) {
        const uint tc = min(TILE_C, end - c0);
        uint slots_c[TILE_C];
        for (uint c = 0; c < tc; ++c) {
            const uint sl = sorted_slots[c0 + c];
            slots_c[c] = sl;
            const uint tok = sl / TOPK;
            const device bfloat4* x4 = (const device bfloat4*)(x + size_t(tok) * K);
            for (uint idx4 = tid; idx4 < X_F4; idx4 += TGS) {
                x_sh[c][idx4 >> 3][idx4 & 7] = x4[idx4];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float acc[R_PER_LG][TILE_C];
        #pragma unroll
        for (uint r = 0; r < R_PER_LG; ++r) {
            #pragma unroll
            for (uint c = 0; c < TILE_C; ++c) {
                acc[r][c] = 0.0f;
            }
        }

        #pragma unroll
        for (uint gi = 0; gi < G_ITERS; ++gi) {
            const uint g = rlane + gi * 8;
            #pragma unroll
            for (uint r = 0; r < R_PER_LG; ++r) {
                const size_t idx = (exp_row_base + r) * G + g;
                const uint4 w = w4[idx];
                const float scale = e8m0_to_float(uint(scales[idx]));
                float4 d0, d1, d2, d3, d4, d5, d6, d7;
                decode8_fp4_f4(w.x, d0, d1);
                decode8_fp4_f4(w.y, d2, d3);
                decode8_fp4_f4(w.z, d4, d5);
                decode8_fp4_f4(w.w, d6, d7);
                for (uint c = 0; c < tc; ++c) {
                    const float dot = dot32_decoded_f4(
                        d0, d1, d2, d3, d4, d5, d6, d7,
                        float4(x_sh[c][g][0]), float4(x_sh[c][g][1]),
                        float4(x_sh[c][g][2]), float4(x_sh[c][g][3]),
                        float4(x_sh[c][g][4]), float4(x_sh[c][g][5]),
                        float4(x_sh[c][g][6]), float4(x_sh[c][g][7])
                    );
                    acc[r][c] = fma(dot * 16384.0f, scale, acc[r][c]);
                }
            }
        }

        #pragma unroll
        for (uint r = 0; r < R_PER_LG; ++r) {
            for (uint c = 0; c < tc; ++c) {
                float v = acc[r][c];
                v += simd_shuffle_xor(v, 4);
                v += simd_shuffle_xor(v, 2);
                v += simd_shuffle_xor(v, 1);
                if (rlane == 0) {
                    float z = float(bfloat(v));
                    const size_t out_pos = size_t(slots_c[c]) * N + row_base + r;
                    if (z > 0.0f) {
                        z = float(bfloat(lim * tanh(z * inv_lim)));
                        out[out_pos] = bfloat(z * z);
                    } else {
                        out[out_pos] = bfloat(0.0f);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_MXFP4_DOWN_GROUPED_SOURCE = """
    // Zero-sync expert-grouped MXFP4 w2 down-projection across co-activated tokens.
    // Streams K_IN in 32-group (1024-bf16) TG-cached tiles, loading w2 once per
    // tile of up to TILE_C=4 co-activated tokens.
    constexpr uint TILE_C = 4;
    constexpr uint NUM_SG = 4;
    constexpr uint R_PER_SG = 4;
    constexpr uint ROWS_PER_TG = NUM_SG * R_PER_SG;
    constexpr uint G_IN = K_IN / 32;
    constexpr uint G_ITERS = G_IN / 32;

    const uint g_idx_tg = threadgroup_position_in_grid.y;
    if (g_idx_tg >= group_count[0]) return;

    const uint tid = thread_position_in_threadgroup.x;
    const uint tg_x = threadgroup_position_in_grid.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31;

    const uint expert = unique_experts[g_idx_tg];
    const uint start = group_offsets[g_idx_tg];
    const uint end = group_offsets[g_idx_tg + 1u];

    const uint row_base = tg_x * ROWS_PER_TG + sg * R_PER_SG;
    const size_t exp_row_base = size_t(expert) * N_OUT + row_base;
    const device uint4* w4 = (const device uint4*)weight;

    threadgroup uint4 h_sh[TILE_C][32][4];

    for (uint c0 = start; c0 < end; c0 += TILE_C) {
        const uint tc = min(TILE_C, end - c0);
        uint slots_c[TILE_C];
        for (uint c = 0; c < tc; ++c) {
            slots_c[c] = sorted_slots[c0 + c];
        }

        float acc[R_PER_SG][TILE_C];
        #pragma unroll
        for (uint r = 0; r < R_PER_SG; ++r) {
            #pragma unroll
            for (uint c = 0; c < TILE_C; ++c) {
                acc[r][c] = 0.0f;
            }
        }

        #pragma unroll
        for (uint gi = 0; gi < G_ITERS; ++gi) {
            for (uint c = 0; c < tc; ++c) {
                const device uint4* hu4 = (const device uint4*)(h + size_t(slots_c[c]) * K_IN);
                h_sh[c][tid >> 2][tid & 3] = hu4[gi * 128 + tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint g = lane + gi * 32;
            #pragma unroll
            for (uint r = 0; r < R_PER_SG; ++r) {
                const size_t idx = (exp_row_base + r) * G_IN + g;
                const uint4 w = w4[idx];
                const float scale = e8m0_to_float(uint(scales[idx]));
                float4 d0, d1, d2, d3, d4, d5, d6, d7;
                decode8_fp4_f4(w.x, d0, d1);
                decode8_fp4_f4(w.y, d2, d3);
                decode8_fp4_f4(w.z, d4, d5);
                decode8_fp4_f4(w.w, d6, d7);
                for (uint c = 0; c < tc; ++c) {
                    float4 a0, a1, a2, a3, a4, a5, a6, a7;
                    unpack_bf16x8(h_sh[c][lane][0], a0, a1);
                    unpack_bf16x8(h_sh[c][lane][1], a2, a3);
                    unpack_bf16x8(h_sh[c][lane][2], a4, a5);
                    unpack_bf16x8(h_sh[c][lane][3], a6, a7);
                    const float dot = dot32_decoded_f4(
                        d0, d1, d2, d3, d4, d5, d6, d7,
                        a0, a1, a2, a3, a4, a5, a6, a7
                    );
                    acc[r][c] = fma(dot * 16384.0f, scale, acc[r][c]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint r = 0; r < R_PER_SG; ++r) {
            for (uint c = 0; c < tc; ++c) {
                const float v = simd_sum(acc[r][c]);
                if (lane == 0) {
                    y_slots[size_t(slots_c[c]) * N_OUT + row_base + r] = bfloat(v);
                }
            }
        }
    }
"""

_MXFP4_SLOT_WEIGHTED_SUM_SOURCE = """
    // Exact slot-order weighted sum over top_k routed outputs [M, TOPK, N_OUT].
    // Grid: (ceil(N_OUT / 256) * 256, M, 1), threadgroup: (256, 1, 1).
    const uint col = thread_position_in_grid.x;
    const uint tok = threadgroup_position_in_grid.y;
    if (col >= uint(N_OUT)) return;

    float total = 0.0f;
    const size_t base = size_t(tok) * TOPK;
    for (uint k = 0; k < uint(TOPK); ++k) {
        const float yv = float(y_slots[(base + k) * N_OUT + col]);
        const float sv = float(scores[base + k]);
        total = fma(yv, sv, total);
    }
    out[size_t(tok) * N_OUT + col] = bfloat(total);
"""


def group_expert_routes(
    indices: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Group route slots by expert ID on GPU without host synchronization.

    Returns ``(unique_experts [S], group_offsets [S+1], sorted_slots [S],
    group_count [1])`` for ``S = indices.size <= 256``.
    """
    s = int(indices.size)
    if not 1 <= s <= 256:
        raise ValueError(f"group_expert_routes expects 1 <= S <= 256, got {s}")
    nt = 64 if s <= 64 else (128 if s <= 128 else 256)
    kernel = _get_kernel(
        "ml5_group_expert_routes",
        ["indices"],
        ["unique_experts", "group_offsets", "sorted_slots", "group_count"],
        _GROUP_EXPERT_ROUTES_SOURCE,
    )
    unique_experts, group_offsets, sorted_slots, group_count = kernel(
        inputs=[mx.contiguous(indices.reshape(-1).astype(mx.uint32))],
        template=[("NT", nt), ("S", s)],
        grid=(nt, 1, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(s,), (s + 1,), (s,), (1,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.uint32],
    )
    return unique_experts, group_offsets, sorted_slots, group_count


def mxfp4_relu2_grouped(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    limit: float,
    grouped: tuple[mx.array, mx.array, mx.array, mx.array] | None = None,
) -> mx.array:
    """Zero-sync expert-grouped MXFP4 w1 + clamped ReLU2 for T=2..16 verify rows."""
    if grouped is None:
        grouped = group_expert_routes(indices)
    unique_experts, group_offsets, sorted_slots, group_count = grouped
    k = x.shape[-1]
    n = weight.shape[1]
    top_k = indices.shape[-1]
    s = int(indices.size)
    kernel = _get_kernel(
        "ml5_mxfp4_relu2_grouped",
        [
            "x",
            "weight",
            "scales",
            "unique_experts",
            "group_offsets",
            "sorted_slots",
            "group_count",
            "limit",
        ],
        ["out"],
        _MXFP4_RELU2_GROUPED_SOURCE,
        header=_MXFP4_HEADER,
    )
    return kernel(
        inputs=[
            x,
            weight,
            scales,
            unique_experts,
            group_offsets,
            sorted_slots,
            group_count,
            mx.array([limit], dtype=mx.float32),
        ],
        template=[("K", k), ("N", n), ("TOPK", top_k)],
        grid=((n // 32) * 128, s, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(*indices.shape, 1, n)],
        output_dtypes=[mx.bfloat16],
    )[0]


def mxfp4_down_grouped(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    grouped: tuple[mx.array, mx.array, mx.array, mx.array] | None = None,
) -> mx.array:
    """Zero-sync expert-grouped MXFP4 w2 down-projection returning (*indices.shape, 1, n_out)."""
    if grouped is None:
        grouped = group_expert_routes(indices)
    unique_experts, group_offsets, sorted_slots, group_count = grouped
    s = int(indices.size)
    k_in = h.shape[-1]
    n_out = weight.shape[1]
    down_kernel = _get_kernel(
        "ml5_mxfp4_down_grouped",
        [
            "h",
            "weight",
            "scales",
            "unique_experts",
            "group_offsets",
            "sorted_slots",
            "group_count",
        ],
        ["y_slots"],
        _MXFP4_DOWN_GROUPED_SOURCE,
        header=_MXFP4_HEADER,
    )
    (y_slots,) = down_kernel(
        inputs=[
            h,
            weight,
            scales,
            unique_experts,
            group_offsets,
            sorted_slots,
            group_count,
        ],
        template=[("K_IN", k_in), ("N_OUT", n_out)],
        grid=((n_out // 16) * 128, s, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(*indices.shape, 1, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return y_slots


def mxfp4_w2_grouped_weighted_sum(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    scores: mx.array,
    grouped: tuple[mx.array, mx.array, mx.array, mx.array] | None = None,
) -> mx.array:
    """Zero-sync expert-grouped MXFP4 w2 + exact slot-order weighted sum."""
    if grouped is None:
        grouped = group_expert_routes(indices)
    b, t, top_k = indices.shape
    m = b * t
    n_out = weight.shape[1]
    y_slots = mxfp4_down_grouped(h, weight, scales, indices, grouped=grouped)
    sum_kernel = _get_kernel(
        "ml5_mxfp4_slot_weighted_sum",
        ["y_slots", "scores"],
        ["out"],
        _MXFP4_SLOT_WEIGHTED_SUM_SOURCE,
    )
    grid_x = ((n_out + 255) // 256) * 256
    (out,) = sum_kernel(
        inputs=[y_slots, mx.contiguous(scores.astype(mx.float32))],
        template=[("N_OUT", n_out), ("TOPK", top_k)],
        grid=(grid_x, m, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, t, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def dual_rms_norm_concat(
    a: mx.array,
    wa: mx.array,
    b: mx.array,
    wb: mx.array,
    eps: float,
) -> mx.array:
    """Fused RMSNorm(a, wa) || RMSNorm(b, wb) along the last axis in one pass."""
    orig_shape = a.shape
    hidden = orig_shape[-1]
    num_rows = a.size // hidden
    if (
        mx.default_device() != mx.gpu
        or hidden > 8192
        or num_rows == 0
        or a.dtype != b.dtype
        or a.shape != b.shape
    ):
        return mx.concatenate(
            [mx.fast.rms_norm(a, wa, eps), mx.fast.rms_norm(b, wb, eps)], axis=-1
        )
    kernel = _get_kernel(
        "ml5_dual_rms_norm_concat",
        ["a", "wa", "b", "wb", "eps"],
        ["out"],
        _DUAL_RMS_NORM_CONCAT_SOURCE,
    )
    (out,) = kernel(
        inputs=[
            mx.contiguous(a.reshape(num_rows, hidden)),
            mx.contiguous(wa),
            mx.contiguous(b.reshape(num_rows, hidden)),
            mx.contiguous(wb),
            mx.array([eps], dtype=mx.float32),
        ],
        template=[
            ("T_IO", a.dtype),
            ("MAX_K", 16 if hidden <= 4096 else 32),
        ],
        grid=(256, num_rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(num_rows, 2 * hidden)],
        output_dtypes=[a.dtype],
    )
    return out.reshape(*orig_shape[:-1], 2 * hidden)


_AFFINE_HEAD_M1_U4 = """
    constexpr uint R = 2;
    constexpr uint P_END = K / 16;
    constexpr uint N_GRP = K / 64;
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint base = (tid >> 5) * R;
    const uint vocab = uint(weight_shape[0]);
    if (base >= vocab) return;

    const device uint4 *packed4 = (const device uint4 *)weight;
    const device float4 *x4 = (const device float4 *)x;

    float acc[R] = {};

    for (uint p = lane; p < P_END; p += 32) {
        const uint g = p >> 2;
        uint xm = p * 4;
        float4 a0 = x4[xm + 0];
        float4 a1 = x4[xm + 1];
        float4 a2 = x4[xm + 2];
        float4 a3 = x4[xm + 3];
        float4 s = (a0 + a1) + (a2 + a3);
        float sx = (s.x + s.y) + (s.z + s.w);

        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            size_t row = size_t(base + r);
            uint4 u = packed4[row * P_END + p];
            float4 d0 = float4(as_type<uchar4>(u.x));
            float4 d1 = float4(as_type<uchar4>(u.y));
            float4 d2 = float4(as_type<uchar4>(u.z));
            float4 d3 = float4(as_type<uchar4>(u.w));
            float dp = (dot(a0, d0) + dot(a1, d1)) + (dot(a2, d2) + dot(a3, d3));
            size_t sb = row * N_GRP + g;
            acc[r] = fma(float(scales[sb]), dp, fma(float(biases[sb]), sx, acc[r]));
        }
    }

    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        float val = simd_sum(acc[r]);
        if (lane == 0) out[base + r] = val;
    }
"""

_AFFINE_HEAD_MULTI_U2 = """
    constexpr uint R = 2;
    constexpr uint P_END = K / 8;
    constexpr uint N_GRP = K / 64;
    constexpr uint X_F4 = K / 4;
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint base = (tid >> 5) * R;
    const uint vocab = uint(weight_shape[0]);
    if (base >= vocab) return;

    const device uint2 *packed = (const device uint2 *)weight;
    const device float4 *x4 = (const device float4 *)x;

    float acc[R][M] = {};

    for (uint p = lane; p < P_END; p += 32) {
        const uint g = p >> 3;
        float4 d0[R], d1[R];
        float sc[R], bi[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            size_t row = size_t(base + r);
            uint2 u = packed[row * P_END + p];
            d0[r] = float4(as_type<uchar4>(u.x));
            d1[r] = float4(as_type<uchar4>(u.y));
            size_t sb = row * N_GRP + g;
            sc[r] = float(scales[sb]);
            bi[r] = float(biases[sb]);
        }
        #pragma unroll
        for (uint m = 0; m < M; ++m) {
            uint xm = m * X_F4 + p * 2;
            float4 a0 = x4[xm];
            float4 a1 = x4[xm + 1];
            float4 s = a0 + a1;
            float sx = (s.x + s.y) + (s.z + s.w);
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                float dp = dot(a0, d0[r]) + dot(a1, d1[r]);
                acc[r][m] = fma(sc[r], dp, fma(bi[r], sx, acc[r][m]));
            }
        }
    }

    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        #pragma unroll
        for (uint m = 0; m < M; ++m) {
            float val = simd_sum(acc[r][m]);
            if (lane == 0) out[size_t(m) * vocab + base + r] = val;
        }
    }
"""

_AFFINE_Q4_HEADER = """
static inline void unpack_u4x8(uint w, thread float4 &lo, thread float4 &hi) {
    lo = float4(
        float(w & 15u),
        float((w >> 4) & 15u),
        float((w >> 8) & 15u),
        float((w >> 12) & 15u)
    );
    hi = float4(
        float((w >> 16) & 15u),
        float((w >> 20) & 15u),
        float((w >> 24) & 15u),
        float(w >> 28)
    );
}
"""

_AFFINE_Q4_HEAD_M1_U2 = """
    constexpr uint R = 2;
    constexpr uint P_END = K / 16;
    constexpr uint N_GRP = K / 64;
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint base = (tid >> 5) * R;
    const uint vocab = uint(weight_shape[0]);
    if (base >= vocab) return;

    const device uint2 *packed2 = (const device uint2 *)weight;
    const device float4 *x4 = (const device float4 *)x;
    float acc[R] = {};

    for (uint p = lane; p < P_END; p += 32) {
        const uint g = p >> 2;
        const uint x_off = p * 4;
        float4 a0 = x4[x_off + 0];
        float4 a1 = x4[x_off + 1];
        float4 a2 = x4[x_off + 2];
        float4 a3 = x4[x_off + 3];
        float4 s = (a0 + a1) + (a2 + a3);
        float sx = (s.x + s.y) + (s.z + s.w);

        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            size_t row = size_t(base + r);
            uint2 u = packed2[row * P_END + p];
            float4 d0, d1, d2, d3;
            unpack_u4x8(u.x, d0, d1);
            unpack_u4x8(u.y, d2, d3);
            float dp = (dot(a0, d0) + dot(a1, d1)) + (dot(a2, d2) + dot(a3, d3));
            size_t sb = row * N_GRP + g;
            acc[r] = fma(float(scales[sb]), dp, fma(float(biases[sb]), sx, acc[r]));
        }
    }

    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        float val = simd_sum(acc[r]);
        if (lane == 0) out[base + r] = val;
    }
"""

_AFFINE_Q4_HEAD_MULTI_U2 = """
    constexpr uint R = 2;
    constexpr uint P_END = K / 16;
    constexpr uint N_GRP = K / 64;
    constexpr uint X_F4 = K / 4;
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint base = (tid >> 5) * R;
    const uint vocab = uint(weight_shape[0]);
    if (base >= vocab) return;

    const device uint2 *packed2 = (const device uint2 *)weight;
    const device float4 *x4 = (const device float4 *)x;
    float acc[R][M] = {};

    for (uint p = lane; p < P_END; p += 32) {
        const uint g = p >> 2;
        float4 d0[R], d1[R], d2[R], d3[R];
        float sc[R], bi[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            size_t row = size_t(base + r);
            uint2 u = packed2[row * P_END + p];
            unpack_u4x8(u.x, d0[r], d1[r]);
            unpack_u4x8(u.y, d2[r], d3[r]);
            size_t sb = row * N_GRP + g;
            sc[r] = float(scales[sb]);
            bi[r] = float(biases[sb]);
        }
        #pragma unroll
        for (uint m = 0; m < M; ++m) {
            uint xm = m * X_F4 + p * 4;
            float4 a0 = x4[xm + 0];
            float4 a1 = x4[xm + 1];
            float4 a2 = x4[xm + 2];
            float4 a3 = x4[xm + 3];
            float4 s = (a0 + a1) + (a2 + a3);
            float sx = (s.x + s.y) + (s.z + s.w);
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                float dp = (dot(a0, d0[r]) + dot(a1, d1[r]))
                         + (dot(a2, d2[r]) + dot(a3, d3[r]));
                acc[r][m] = fma(sc[r], dp, fma(bi[r], sx, acc[r][m]));
            }
        }
    }

    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        #pragma unroll
        for (uint m = 0; m < M; ++m) {
            float val = simd_sum(acc[r][m]);
            if (lane == 0) out[size_t(m) * vocab + base + r] = val;
        }
    }
"""


def affine_decode_head(
    x: mx.array, weight: mx.array, scales: mx.array, biases: mx.array
) -> mx.array:
    """Project one decode block with BF16 metadata and FP32 accumulation."""
    rows, hidden, vocab = x.shape[1], x.shape[2], weight.shape[0]
    grid_x = (((vocab // 2) * 32 + 127) // 128) * 128
    if rows == 1:
        kernel = _get_kernel(
            "ml5_affine_head_m1_u4",
            ["x", "weight", "scales", "biases"],
            ["out"],
            _AFFINE_HEAD_M1_U4,
        )
        return kernel(
            inputs=[x, weight, scales, biases],
            template=[("K", hidden)],
            grid=(grid_x, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, 1, vocab)],
            output_dtypes=[mx.float32],
        )[0]
    kernel = _get_kernel(
        "ml5_affine_head_multi_u2",
        ["x", "weight", "scales", "biases"],
        ["out"],
        _AFFINE_HEAD_MULTI_U2,
    )
    return kernel(
        inputs=[x, weight, scales, biases],
        template=[("M", rows), ("K", hidden)],
        grid=(grid_x, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, rows, vocab)],
        output_dtypes=[mx.float32],
    )[0]


def affine_q4_decode_head(
    x: mx.array, weight: mx.array, scales: mx.array, biases: mx.array
) -> mx.array:
    """Project 1..8 MTP draft rows through a 4-bit affine head with FP32 I/O."""
    rows, hidden, vocab = x.shape[1], x.shape[2], weight.shape[0]
    if rows == 1:
        grid_x = (((vocab // 2) * 32 + 63) // 64) * 64
        kernel = _get_kernel(
            "ml5_affine_q4_head_m1_u2",
            ["x", "weight", "scales", "biases"],
            ["out"],
            _AFFINE_Q4_HEAD_M1_U2,
            header=_AFFINE_Q4_HEADER,
        )
        return kernel(
            inputs=[x, weight, scales, biases],
            template=[("K", hidden)],
            grid=(grid_x, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(1, 1, vocab)],
            output_dtypes=[mx.float32],
        )[0]
    grid_x = (((vocab // 2) * 32 + 127) // 128) * 128
    kernel = _get_kernel(
        "ml5_affine_q4_head_multi_u2",
        ["x", "weight", "scales", "biases"],
        ["out"],
        _AFFINE_Q4_HEAD_MULTI_U2,
        header=_AFFINE_Q4_HEADER,
    )
    return kernel(
        inputs=[x, weight, scales, biases],
        template=[("M", rows), ("K", hidden)],
        grid=(grid_x, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, rows, vocab)],
        output_dtypes=[mx.float32],
    )[0]


def clamped_relu2_fast(x: mx.array, clamp_scale: float) -> mx.array:
    """Fused tanh-clamped squared ReLU Metal kernel."""
    total = x.size
    if mx.default_device() != mx.gpu or total == 0:
        clamped = (clamp_scale * mx.tanh(x.astype(mx.float32) / clamp_scale)).astype(
            x.dtype
        )
        relu = mx.maximum(clamped, 0)
        return relu * relu

    kernel = _get_kernel(
        "ml5_clamped_relu2",
        ["x", "clamp_scale"],
        ["out"],
        _CLAMPED_RELU2_SOURCE,
    )
    tg = 256
    grid_x = ((total + tg - 1) // tg) * tg
    (out,) = kernel(
        inputs=[
            mx.contiguous(x.reshape(-1)),
            mx.array([clamp_scale], dtype=mx.float32),
        ],
        template=[("T_IO", x.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(total,)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(x.shape)


def indexer_scores_d128(
    q_chunk: mx.array,
    k: mx.array,
    w_chunk: mx.array,
    q_offset: int,
    *,
    out_dtype: mx.Dtype,
    sentinel: float,
) -> mx.array:
    """Fused NoPE DSA indexer score kernel for H=4 or H=8, D=128.

    Args:
        q_chunk: [B, lc, H, 128]
        k: [B, 1, kv_len, 128]
        w_chunk: [B, lc, H] (float32)
        q_offset: causal starting position of q_chunk[:, 0]
        out_dtype: bfloat16/float16 (for native topk) or float32
        sentinel: causal mask fill value (-1e30 for bf16/fp16, -inf for fp32)
    """
    batch, lc, n_heads, head_dim = q_chunk.shape
    kv_len = k.shape[2]
    assert n_heads in (4, 8) and head_dim == 128
    kernel = _get_kernel(
        "ml5_indexer_scores_d128",
        ["q", "k", "w", "q_offset", "sentinel"],
        ["out"],
        _INDEXER_SCORES_D128_SOURCE,
    )
    n_tiles = (kv_len + 15) // 16
    (out,) = kernel(
        inputs=[
            mx.contiguous(q_chunk),
            k.squeeze(1),
            mx.contiguous(w_chunk.astype(mx.float32)),
            mx.array([q_offset], dtype=mx.int32),
            mx.array([sentinel], dtype=mx.float32),
        ],
        template=[("T_IO", q_chunk.dtype), ("T_OUT", out_dtype), ("H", n_heads)],
        grid=(32, n_tiles, batch * lc),
        threadgroup=(32, 1, 1),
        output_shapes=[(batch, lc, kv_len)],
        output_dtypes=[out_dtype],
    )
    return out
