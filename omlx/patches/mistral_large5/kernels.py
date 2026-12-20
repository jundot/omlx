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
    // Single-pass register-cached wide read + RMSNorm for D <= 4096 (<=16 elems/thread).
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
    float m_buf[16];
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
    // Single-pass register-cached dual wide read + RMSNorm for D <= 4096.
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
    float m1_buf[16];
    float m2_buf[16];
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

_INDEXER_SHARED_KEYS = """
    const uint lane = thread_position_in_threadgroup.x;
    const uint N = k_shape[1];
    const uint start = threadgroup_position_in_grid.y * TILE;
    const uint end = min(start + uint(TILE), N);
    float query[ROWS][4][4];
    float weights[ROWS][4];
    for (uint r = 0; r < ROWS; ++r) {
        for (uint h = 0; h < 4; ++h) {
            weights[r][h] = w[r * 4 + h];
            for (uint i = 0; i < 4; ++i) {
                query[r][h][i] = float(q[(r * 4 + h) * 128 + lane * 4 + i]);
            }
        }
    }
    for (uint kp = start; kp < end; ++kp) {
        const uint off = kp * 128 + lane * 4;
        float a = float(k[off]), b = float(k[off + 1]);
        float c = float(k[off + 2]), d = float(k[off + 3]);
        for (uint r = 0; r < ROWS; ++r) {
            float dots[4];
            for (uint h = 0; h < 4; ++h) {
                dots[h] = simd_sum(fma(query[r][h][0], a,
                    fma(query[r][h][1], b, fma(query[r][h][2], c, query[r][h][3] * d))));
            }
            if (lane == 0) {
                float sc = (dots[0] > 0.0f ? dots[0] : 0.0f) * weights[r][0]
                         + (dots[1] > 0.0f ? dots[1] : 0.0f) * weights[r][1]
                         + (dots[2] > 0.0f ? dots[2] : 0.0f) * weights[r][2]
                         + (dots[3] > 0.0f ? dots[3] : 0.0f) * weights[r][3];
                out[r * N + kp] = T_OUT(kp > uint(q_offset[0]) + r ? sentinel[0] : sc);
            }
        }
    }
"""

_INDEXER_SCORES_H4_D128_SOURCE = """
    // Fused NoPE DSA indexer score kernel for H=4, D=128 (decode, MTP verify & non-NAX).
    // Grid: (32, ceil(kv_len / 16), B * L), threadgroup: (32, 1, 1).
    // q: [B, L, 4, 128], k: [B, kv_len, 128], w: [B, L, 4] (fp32), meta: [q_offset, sentinel_mode]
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

    // Load all 4 heads of q[b, l, :, lane*4..lane*4+3] and w[b, l, :] into registers.
    float q0[4], q1[4], q2[4], q3[4];
    const uint q_base = (bl * 4) * 128 + lane * 4;
    for (uint i = 0; i < 4; ++i) {
        q0[i] = float(q[q_base + 0 * 128 + i]);
        q1[i] = float(q[q_base + 1 * 128 + i]);
        q2[i] = float(q[q_base + 2 * 128 + i]);
        q3[i] = float(q[q_base + 3 * 128 + i]);
    }
    const float w0 = w[bl * 4 + 0];
    const float w1 = w[bl * 4 + 1];
    const float w2 = w[bl * 4 + 2];
    const float w3 = w[bl * 4 + 3];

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

        float d0 = fma(q0[0], k0, fma(q0[1], k1, fma(q0[2], k2, q0[3] * k3)));
        float d1 = fma(q1[0], k0, fma(q1[1], k1, fma(q1[2], k2, q1[3] * k3)));
        float d2 = fma(q2[0], k0, fma(q2[1], k1, fma(q2[2], k2, q2[3] * k3)));
        float d3 = fma(q3[0], k0, fma(q3[1], k1, fma(q3[2], k2, q3[3] * k3)));

        d0 = simd_sum(d0);
        d1 = simd_sum(d1);
        d2 = simd_sum(d2);
        d3 = simd_sum(d3);

        if (lane == 0) {
            float sc = (d0 > 0.0f ? d0 : 0.0f) * w0
                     + (d1 > 0.0f ? d1 : 0.0f) * w1
                     + (d2 > 0.0f ? d2 : 0.0f) * w2
                     + (d3 > 0.0f ? d3 : 0.0f) * w3;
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


def _get_kernel(name: str, inputs: list[str], outputs: list[str], source: str) -> Any:
    k = _KERNELS.get(name)
    if k is None:
        k = mx.fast.metal_kernel(
            name=name,
            input_names=inputs,
            output_names=outputs,
            source=source,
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

    use_1pass = hidden <= 4096
    kernel = _get_kernel(
        "ml5_wide_read_rms_1p" if use_1pass else "ml5_wide_read_rms",
        ["streams", "read_logit", "weight", "eps"],
        ["out"],
        _WIDE_READ_RMS_1PASS_SOURCE if use_1pass else _WIDE_READ_RMS_SOURCE,
    )
    flat = mx.contiguous(streams.reshape(num_rows, num_streams, hidden))
    (out,) = kernel(
        inputs=[
            flat,
            mx.contiguous(read_logit.astype(mx.float32)),
            mx.contiguous(weight),
            mx.array([eps], dtype=mx.float32),
        ],
        template=[("T_IO", streams.dtype)],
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

    use_1pass = hidden <= 4096
    kernel = _get_kernel(
        "ml5_wide_read2_rms_1p" if use_1pass else "ml5_wide_read2_rms",
        ["streams", "read_logit1", "weight1", "read_logit2", "weight2", "eps"],
        ["out1", "out2"],
        _WIDE_READ2_RMS_1PASS_SOURCE if use_1pass else _WIDE_READ2_RMS_SOURCE,
    )
    flat = mx.contiguous(streams.reshape(num_rows, num_streams, hidden))
    out1, out2 = kernel(
        inputs=[
            flat,
            mx.contiguous(read_logit1.astype(mx.float32)),
            mx.contiguous(weight1),
            mx.contiguous(read_logit2.astype(mx.float32)),
            mx.contiguous(weight2),
            mx.array([eps], dtype=mx.float32),
        ],
        template=[("T_IO", streams.dtype)],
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


_MXFP4_RELU2 = """
    const uint lane = thread_position_in_grid.x % 32;
    const uint slot = thread_position_in_grid.y;
    const uint base = thread_position_in_grid.x / 32 * 4;
    const uint row = uint(indices[slot]) * 4096 + base;
    float acc[4] = {};
    for (uint p = lane; p < 96; p += 32) {
        float a[8];
        for (uint i = 0; i < 8; ++i)
            a[i] = float(x[slot / 10 * 768 + p * 8 + i]);
        for (uint r = 0; r < 4; ++r) {
            uint word = weight[(row + r) * 96 + p];
            uint e = scales[(row + r) * 24 + p / 4];
            // E8M0 encodes 2^-127 at zero and NaN at 255.
            float scale = as_type<float>(e == 0 ? 0x400000u :
                                         (e == 255 ? 0x7fc00000u : e << 23));
            float d[8];
            for (uint i = 0; i < 8; ++i) {
                uint bits = word >> (4 * i);
                ushort h = ushort(((bits & 7) << 9) | ((bits & 8) << 12));
                d[i] = float(as_type<half>(h) * half(16384));
            }
            float dot = (a[0]*d[0] + a[1]*d[1] + a[2]*d[2] + a[3]*d[3])
                      + (a[4]*d[4] + a[5]*d[5] + a[6]*d[6] + a[7]*d[7]);
            acc[r] += dot * scale;
        }
    }
    for (uint r = 0; r < 4; ++r) {
        float value = simd_sum(acc[r]);
        if (lane == 0) {
            // Both the projection and tanh clamp round before the square.
            float z = float(bfloat(value));
            z = float(bfloat(limit[0] * tanh(z / limit[0])));
            z = z > 0.0f ? z : 0.0f;
            out[slot * 4096 + base + r] = bfloat(z * z);
        }
    }
"""


def mxfp4_relu2(
    x: mx.array, weight: mx.array, scales: mx.array, indices: mx.array, limit: float
) -> mx.array:
    """Project ten selected 768-wide expert inputs and apply clamped ReLU2."""
    kernel = _get_kernel(
        "ml5_mxfp4_relu2",
        ["x", "weight", "scales", "indices", "limit"],
        ["out"],
        _MXFP4_RELU2,
    )
    return kernel(
        inputs=[x, weight, scales, indices, mx.array([limit], dtype=mx.float32)],
        grid=(4096 // 4 * 32, indices.size, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(*indices.shape, 1, 4096)],
        output_dtypes=[mx.bfloat16],
    )[0]


# mlx: one-row qmv adds bias * sum(x); wider qmv dequantizes first, 8-lane sums.
_AFFINE_HEAD = """
    const uint tid = thread_position_in_grid.x;
    const device uint2 *packed = (const device uint2 *)weight;
    if constexpr (M == 1) {
        const uint lane = tid % 32;
        const uint base = tid / 32 * 2;
        float acc[2] = {};
        for (uint p = lane; p < 384; p += 32) {
            float a[8], sum = 0;
            for (uint j = 0; j < 8; ++j) {
                a[j] = x[p * 8 + j];
                sum += a[j];
            }
            for (uint r = 0; r < 2; ++r) {
                uint offset = (base + r) * 384 + p;
                uint2 u = packed[offset];
                float dot = 0;
                for (uint j = 0; j < 8; ++j)
                    dot += a[j] * float((u[j/4] >> (8*(j%4))) & 255);
                acc[r] += float(scales[offset/8]) * dot + float(biases[offset/8]) * sum;
            }
        }
        for (uint r = 0; r < 2; ++r) {
            float value = simd_sum(acc[r]);
            if (!lane) out[base + r] = value;
        }
    } else {
        const uint lane = tid % 8;
        const uint row = tid / 8;
        float acc[M] = {};
        for (uint g = lane; g < 48; g += 8) {
            uint offset = row * 48 + g;
            float scale = float(scales[offset]), bias = float(biases[offset]);
            for (uint p = 0; p < 8; ++p) {
                uint2 u = packed[offset * 8 + p];
                float d[8];
                for (uint j = 0; j < 8; ++j)
                    d[j] = scale * float((u[j/4] >> (8*(j%4))) & 255) + bias;
                for (uint m = 0; m < M; ++m) {
                    float dot = 0;
                    for (uint j = 0; j < 8; ++j)
                        dot += x[m * 3072 + g * 64 + p * 8 + j] * d[j];
                    acc[m] += dot;
                }
            }
        }
        for (uint m = 0; m < M; ++m) {
            for (uint i = 4; i > 0; i /= 2)
                acc[m] += simd_shuffle_down(acc[m], i);
            if (!lane) out[m * weight_shape[0] + row] = acc[m];
        }
    }
"""


def affine_decode_head(
    x: mx.array, weight: mx.array, scales: mx.array, biases: mx.array
) -> mx.array:
    """Project one decode block with BF16 metadata and FP32 accumulation."""
    rows, vocab = x.shape[1], weight.shape[0]
    kernel = _get_kernel(
        "ml5_affine_head", ["x", "weight", "scales", "biases"], ["out"], _AFFINE_HEAD
    )
    return kernel(
        inputs=[x, weight, scales, biases],
        template=[("M", rows)],
        grid=(vocab * (16 if rows == 1 else 8), 1, 1),
        threadgroup=(64, 1, 1),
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


def indexer_scores_h4_d128(
    q_chunk: mx.array,
    k: mx.array,
    w_chunk: mx.array,
    q_offset: int,
    *,
    out_dtype: mx.Dtype,
    sentinel: float,
) -> mx.array:
    """Fused NoPE DSA indexer score kernel for H=4, D=128.

    Args:
        q_chunk: [B, lc, 4, 128]
        k: [B, 1, kv_len, 128]
        w_chunk: [B, lc, 4] (float32)
        q_offset: causal starting position of q_chunk[:, 0]
        out_dtype: bfloat16/float16 (for native topk) or float32
        sentinel: causal mask fill value (-1e30 for bf16/fp16, -inf for fp32)
    """
    batch, lc, n_heads, head_dim = q_chunk.shape
    kv_len = k.shape[2]
    assert n_heads == 4 and head_dim == 128
    if batch == 1 and 1 <= lc <= 4 and kv_len >= 53248 and q_chunk.dtype == mx.bfloat16:
        tile = 8
        kernel = _get_kernel(
            "ml5_indexer_shared_keys",
            ["q", "k", "w", "q_offset", "sentinel"],
            ["out"],
            _INDEXER_SHARED_KEYS,
        )
        return kernel(
            inputs=[
                q_chunk,
                k.squeeze(1),
                w_chunk.astype(mx.float32),
                mx.array([q_offset], dtype=mx.int32),
                mx.array([sentinel], dtype=mx.float32),
            ],
            template=[("T_OUT", out_dtype), ("ROWS", lc), ("TILE", tile)],
            grid=(32, (kv_len + tile - 1) // tile, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(1, lc, kv_len)],
            output_dtypes=[out_dtype],
        )[0]

    kernel = _get_kernel(
        "ml5_indexer_scores_h4_d128",
        ["q", "k", "w", "q_offset", "sentinel"],
        ["out"],
        _INDEXER_SCORES_H4_D128_SOURCE,
    )
    n_tiles = (kv_len + 15) // 16
    (out,) = kernel(
        inputs=[
            mx.contiguous(q_chunk),
            mx.contiguous(k.squeeze(1)),
            mx.contiguous(w_chunk.astype(mx.float32)),
            mx.array([q_offset], dtype=mx.int32),
            mx.array([sentinel], dtype=mx.float32),
        ],
        template=[("T_IO", q_chunk.dtype), ("T_OUT", out_dtype)],
        grid=(32, n_tiles, batch * lc),
        threadgroup=(32, 1, 1),
        output_shapes=[(batch, lc, kv_len)],
        output_dtypes=[out_dtype],
    )
    return out
