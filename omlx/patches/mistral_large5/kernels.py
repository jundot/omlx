# SPDX-License-Identifier: Apache-2.0
"""Fused Metal kernels for Mistral Large 5 wide residuals, norms, and activations."""

from collections.abc import Callable
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .. import qwen35_verify_qmm, row_exact_gemv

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


A8_CALL = "_omlx_ml5_a8"


def a8_or_none(projection, *args):
    """The A8 result of a projection that ``a8.tag`` tagged, or None for A16."""
    call = getattr(projection, A8_CALL, None)
    return None if call is None else call(projection, *args)


def project(projection, x):
    """``projection(x)``, through the A8 GEMM when tagged and long enough."""
    y = a8_or_none(projection, x)
    return decode_exact_linear(projection, x) if y is None else y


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


def decode_exact_linear(proj: Callable[[mx.array], mx.array], x: mx.array) -> mx.array:
    """Run a bias-free dense projection with one-token arithmetic during verification."""
    if type(proj) is nn.Linear and x.dtype != proj.weight.dtype:
        out = row_exact_gemv.linear(proj.weight, x)
        if out is not None:
            return out
    if (
        type(proj) is nn.QuantizedLinear
        or x.shape[1] == 1
        or not qwen35_verify_qmm.is_row_exact_armed()
    ):
        return proj(x)
    if type(proj) is nn.Linear:
        out = row_exact_gemv.linear(proj.weight, x)
        if out is not None:
            return out
    return mx.concatenate([proj(x[:, i : i + 1]) for i in range(x.shape[1])], axis=1)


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


_WIDE_WRITE_READ_RMS_1PASS_SOURCE = """
    // Single-pass register-cached wide_write + wide_read_rms_norm for D <= 4096.
    // Grid: (256, N, 1), threadgroup: (256, 1, 1)
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];
    if (row >= N) return;

    const float mf = max_forget[0];
    float wf[8], rf[8], read_f[8];
    for (uint s = 0; s < S; ++s) {
        wf[s] = 2.0f / (1.0f + exp(-write_logit[s]));
        rf[s] = 1.0f - mf / (1.0f + exp(retention_logit[s]));
        read_f[s] = float(T_IO(1.0f / (1.0f + exp(-read_logit[s]))));
    }

    const uint base = row * S * D;
    const uint u_base = row * D;
    float m_buf[16];
    float sum_sq = 0.0f;
    uint k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        const float u = float(update[u_base + col]);
        float mix = 0.0f;
        for (uint s = 0; s < S; ++s) {
            const uint idx = base + s * D + col;
            const float x = float(streams[idx]);
            const T_IO ns = T_IO(fma(u, wf[s], x * rf[s]));
            streams_out[idx] = ns;
            mix = fma(read_f[s], float(ns), mix);
        }
        const float m_cast = float(T_IO(mix));
        m_buf[k] = m_cast;
        sum_sq = fma(m_cast, m_cast, sum_sq);
    }

    threadgroup float sg_sums[8];
    float sg_sum = simd_sum(sum_sq);
    if ((tid & 31) == 0) sg_sums[tid >> 5] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = simd_sum((tid < 8) ? sg_sums[tid] : 0.0f);
    if (tid == 0) sg_sums[0] = rsqrt(total / float(D) + eps[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sums[0];

    k = 0;
    for (uint col = tid; col < D; col += 256, ++k) {
        normed_out[u_base + col] = T_IO(m_buf[k] * inv_rms * float(weight[col]));
    }
"""


def wide_write_read_rms_norm(
    streams: mx.array,
    update: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    max_forget: float,
    read_logit: mx.array,
    weight: mx.array,
    eps: float,
) -> tuple[mx.array, mx.array]:
    """Fused wide_write followed by wide_read_rms_norm in one GPU pass."""
    orig_shape = streams.shape
    num_rows = orig_shape[0] * orig_shape[1]
    num_streams, hidden = orig_shape[2], orig_shape[3]
    if (
        mx.default_device() != mx.gpu
        or num_rows == 0
        or num_streams > 8
        or hidden > 4096
    ):
        updated = wide_write(streams, update, write_logit, retention_logit, max_forget)
        normed = wide_read_rms_norm(updated, read_logit, weight, eps)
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
            "weight",
            "eps",
        ],
        ["streams_out", "normed_out"],
        _WIDE_WRITE_READ_RMS_1PASS_SOURCE,
    )
    flat_s = mx.contiguous(streams.reshape(num_rows, num_streams, hidden))
    flat_u = mx.contiguous(update.reshape(num_rows, hidden))
    streams_out, normed_out = kernel(
        inputs=[
            flat_s,
            flat_u,
            mx.contiguous(write_logit.astype(mx.float32)),
            mx.contiguous(retention_logit.astype(mx.float32)),
            mx.array([max_forget], dtype=mx.float32),
            mx.contiguous(read_logit.astype(mx.float32)),
            mx.contiguous(weight),
            mx.array([eps], dtype=mx.float32),
        ],
        template=[("T_IO", streams.dtype)],
        grid=(256, num_rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(num_rows, num_streams, hidden), (num_rows, hidden)],
        output_dtypes=[streams.dtype, streams.dtype],
    )
    return streams_out.reshape(orig_shape), normed_out.reshape(
        orig_shape[0], orig_shape[1], hidden
    )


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

    const uint tid = thread_position_in_threadgroup.x;
    const uint tg_x = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;

    const uint sg = tid >> 5;
    const uint lane = tid & 31;
    const uint lg = lane >> 3;
    const uint rlane = lane & 7;

    const uint tok = slot / 10;
    const uint expert = uint(indices[slot]);

    threadgroup float4 x_sh[24][9];
    const device bfloat4* x4 = (const device bfloat4*)(x + size_t(tok) * 768);
    for (uint idx4 = tid; idx4 < 192; idx4 += TGS) {
        x_sh[idx4 >> 3][idx4 & 7] = float4(x4[idx4]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row_base = tg_x * ROWS_PER_TG + (sg * 4 + lg) * R_PER_LG;
    const size_t exp_row_base = size_t(expert) * 4096 + row_base;
    const device uint4* w4 = (const device uint4*)weight;

    float acc[R_PER_LG];
    #pragma unroll
    for (uint r = 0; r < R_PER_LG; ++r) {
        acc[r] = 0.0f;
    }

    #pragma unroll
    for (uint gi = 0; gi < 3; ++gi) {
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
            const size_t idx = (exp_row_base + r) * 24 + g;
            const uint4 w = w4[idx];
            const float scale = e8m0_to_float(uint(scales[idx]));
            const float dot = dot32_fp4_f4(w, a0, a1, a2, a3, a4, a5, a6, a7);
            acc[r] = fma(dot * 16384.0f, scale, acc[r]);
        }
    }

    const float lim = limit[0];
    const float inv_lim = 1.0f / lim;
    const size_t out_base = size_t(slot) * 4096 + row_base;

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
        const device uint4* hu4 = (const device uint4*)(h + (idx_tok_base + k) * 4096);
        const size_t exp_row_base = size_t(expert) * 768 + row_base;

        #pragma unroll
        for (uint gi = 0; gi < 4; ++gi) {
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
                const size_t idx = (exp_row_base + r) * 128 + g;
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
        out[size_t(tok) * 768 + row_base + lane] = bfloat(total);
    }
"""


_PAIR_SORT_SLOTS_SOURCE = """
    // Sort S <= 160 route slots by expert id in 1 threadgroup and pair adjacent duplicates.
    const uint tid = thread_position_in_threadgroup.x;
    const uint S = uint(indices_shape[0]);
    threadgroup uint keys[256];
    threadgroup uint vals[256];
    if (tid < S) {
        keys[tid] = uint(indices[tid]);
        vals[tid] = tid;
    } else {
        keys[tid] = 0xFFFFFFFFu;
        vals[tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 2u; k <= 256u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            uint ixj = tid ^ j;
            if (ixj > tid) {
                bool asc = ((tid & k) == 0u);
                uint ka = keys[tid], kb = keys[ixj];
                if (asc ? (ka > kb) : (ka < kb)) {
                    keys[tid] = kb;
                    keys[ixj] = ka;
                    uint va = vals[tid];
                    vals[tid] = vals[ixj];
                    vals[ixj] = va;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid == 0u) {
        uint p = 0u;
        uint i = 0u;
        while (i < S) {
            uint e = keys[i];
            if (i + 1u < S && keys[i + 1u] == e) {
                p_exp[p] = e;
                p_s0[p] = vals[i];
                p_s1[p] = vals[i + 1u];
                i += 2u;
            } else {
                p_exp[p] = e;
                p_s0[p] = vals[i];
                p_s1[p] = 0xFFFFFFFFu;
                i += 1u;
            }
            ++p;
        }
        n_pairs[0] = p;
    }
"""

_MXFP4_RELU2_PAIRED = """
    // Bit-exact pair-grouped MXFP4 w1 + clamped ReLU2 for 8 <= M <= 16.
    // Loads each shared expert's w1 ONCE for two slots without register spills.
    constexpr uint NUM_SG = 4;
    constexpr uint R_PER_LG = 2;
    constexpr uint TGS = NUM_SG * 32;
    constexpr uint ROWS_PER_TG = NUM_SG * 4 * R_PER_LG;

    const uint p = threadgroup_position_in_grid.y;
    if (p >= n_pairs[0]) return;

    const uint tid = thread_position_in_threadgroup.x;
    const uint tg_x = threadgroup_position_in_grid.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31;
    const uint lg = lane >> 3;
    const uint rlane = lane & 7;

    const uint expert = p_exp[p];
    const uint sl0 = p_s0[p];
    const uint sl1 = p_s1[p];
    const bool has_two = (sl1 != 0xFFFFFFFFu);

    threadgroup float4 x0_sh[24][9];
    threadgroup float4 x1_sh[24][9];
    const device bfloat4* ptr0 = (const device bfloat4*)(x + size_t(sl0 / 10u) * 768);
    for (uint idx4 = tid; idx4 < 192; idx4 += TGS) {
        x0_sh[idx4 >> 3][idx4 & 7] = float4(ptr0[idx4]);
    }
    if (has_two) {
        const device bfloat4* ptr1 = (const device bfloat4*)(x + size_t(sl1 / 10u) * 768);
        for (uint idx4 = tid; idx4 < 192; idx4 += TGS) {
            x1_sh[idx4 >> 3][idx4 & 7] = float4(ptr1[idx4]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row_base = tg_x * ROWS_PER_TG + (sg * 4 + lg) * R_PER_LG;
    const size_t exp_row_base = size_t(expert) * 4096 + row_base;
    const device uint4* w4 = (const device uint4*)weight;
    const float lim = limit[0];
    const float inv_lim = 1.0f / lim;

    if (!has_two) {
        float acc[R_PER_LG] = {};
        #pragma unroll
        for (uint gi = 0; gi < 3; ++gi) {
            const uint g = rlane + gi * 8;
            float4 a0 = x0_sh[g][0], a1 = x0_sh[g][1], a2 = x0_sh[g][2], a3 = x0_sh[g][3];
            float4 a4 = x0_sh[g][4], a5 = x0_sh[g][5], a6 = x0_sh[g][6], a7 = x0_sh[g][7];
            #pragma unroll
            for (uint r = 0; r < R_PER_LG; ++r) {
                const size_t idx = (exp_row_base + r) * 24 + g;
                const uint4 w = w4[idx];
                const float scale = e8m0_to_float(uint(scales[idx]));
                const float dot = dot32_fp4_f4(w, a0, a1, a2, a3, a4, a5, a6, a7);
                acc[r] = fma(dot * 16384.0f, scale, acc[r]);
            }
        }
        const size_t out0 = size_t(sl0) * 4096 + row_base;
        #pragma unroll
        for (uint r = 0; r < R_PER_LG; ++r) {
            float v = acc[r];
            v += simd_shuffle_xor(v, 4);
            v += simd_shuffle_xor(v, 2);
            v += simd_shuffle_xor(v, 1);
            if (rlane == 0) {
                float z = float(bfloat(v));
                if (z > 0.0f) {
                    z = float(bfloat(lim * tanh(z * inv_lim)));
                    out[out0 + r] = bfloat(z * z);
                } else {
                    out[out0 + r] = bfloat(0.0f);
                }
            }
        }
    } else {
        float acc0[R_PER_LG] = {};
        float acc1[R_PER_LG] = {};
        #pragma unroll
        for (uint gi = 0; gi < 3; ++gi) {
            const uint g = rlane + gi * 8;
            float4 a0 = x0_sh[g][0], a1 = x0_sh[g][1], a2 = x0_sh[g][2], a3 = x0_sh[g][3];
            float4 a4 = x0_sh[g][4], a5 = x0_sh[g][5], a6 = x0_sh[g][6], a7 = x0_sh[g][7];
            float4 b0 = x1_sh[g][0], b1 = x1_sh[g][1], b2 = x1_sh[g][2], b3 = x1_sh[g][3];
            float4 b4 = x1_sh[g][4], b5 = x1_sh[g][5], b6 = x1_sh[g][6], b7 = x1_sh[g][7];
            #pragma unroll
            for (uint r = 0; r < R_PER_LG; ++r) {
                const size_t idx = (exp_row_base + r) * 24 + g;
                const uint4 w = w4[idx];
                const float scale = e8m0_to_float(uint(scales[idx])) * 16384.0f;
                acc0[r] = fma(dot32_fp4_f4(w, a0, a1, a2, a3, a4, a5, a6, a7), scale, acc0[r]);
                acc1[r] = fma(dot32_fp4_f4(w, b0, b1, b2, b3, b4, b5, b6, b7), scale, acc1[r]);
            }
        }
        const size_t out0 = size_t(sl0) * 4096 + row_base;
        const size_t out1 = size_t(sl1) * 4096 + row_base;
        #pragma unroll
        for (uint r = 0; r < R_PER_LG; ++r) {
            float v0 = acc0[r], v1 = acc1[r];
            v0 += simd_shuffle_xor(v0, 4);
            v0 += simd_shuffle_xor(v0, 2);
            v0 += simd_shuffle_xor(v0, 1);
            v1 += simd_shuffle_xor(v1, 4);
            v1 += simd_shuffle_xor(v1, 2);
            v1 += simd_shuffle_xor(v1, 1);
            if (rlane == 0) {
                float z0 = float(bfloat(v0));
                if (z0 > 0.0f) {
                    z0 = float(bfloat(lim * tanh(z0 * inv_lim)));
                    out[out0 + r] = bfloat(z0 * z0);
                } else {
                    out[out0 + r] = bfloat(0.0f);
                }
                float z1 = float(bfloat(v1));
                if (z1 > 0.0f) {
                    z1 = float(bfloat(lim * tanh(z1 * inv_lim)));
                    out[out1 + r] = bfloat(z1 * z1);
                } else {
                    out[out1 + r] = bfloat(0.0f);
                }
            }
        }
    }
"""


def mxfp4_relu2(
    x: mx.array, weight: mx.array, scales: mx.array, indices: mx.array, limit: float
) -> mx.array:
    """Project ten selected 768-wide expert inputs and apply clamped ReLU2."""
    n_slots = int(indices.size)
    if 80 <= n_slots <= 160:
        sort_kernel = _get_kernel(
            "ml5_pair_sort_slots",
            ["indices"],
            ["p_exp", "p_s0", "p_s1", "n_pairs"],
            _PAIR_SORT_SLOTS_SOURCE,
        )
        p_exp, p_s0, p_s1, n_pairs = sort_kernel(
            inputs=[mx.contiguous(indices.reshape(-1))],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_slots,), (n_slots,), (n_slots,), (1,)],
            output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.uint32],
        )
        pair_kernel = _get_kernel(
            "ml5_mxfp4_relu2_paired",
            ["x", "weight", "scales", "p_exp", "p_s0", "p_s1", "n_pairs", "limit"],
            ["out"],
            _MXFP4_RELU2_PAIRED,
            header=_MXFP4_HEADER,
        )
        return pair_kernel(
            inputs=[
                x,
                weight,
                scales,
                p_exp,
                p_s0,
                p_s1,
                n_pairs,
                mx.array([limit], dtype=mx.float32),
            ],
            grid=((4096 // 32) * 128, n_slots, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(*indices.shape, 1, 4096)],
            output_dtypes=[mx.bfloat16],
        )[0]
    kernel = _get_kernel(
        "ml5_mxfp4_relu2_v2",
        ["x", "weight", "scales", "indices", "limit"],
        ["out"],
        _MXFP4_RELU2,
        header=_MXFP4_HEADER,
    )
    return kernel(
        inputs=[x, weight, scales, indices, mx.array([limit], dtype=mx.float32)],
        grid=((4096 // 32) * 128, n_slots, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(*indices.shape, 1, 4096)],
        output_dtypes=[mx.bfloat16],
    )[0]


_MXFP4_PROJECT = """
    constexpr uint K = UP ? 768 : 4096;
    constexpr uint N = UP ? 4096 : 768;
    constexpr uint R = UP ? 4 : 8;
    constexpr uint V = UP ? 8 : 16;
    const uint lane = thread_position_in_grid.x % 32;
    const uint slot = thread_position_in_grid.y + 10 * thread_position_in_grid.z;
    const uint base = thread_position_in_grid.x / 32 * R;
    const uint row = uint(indices[slot]) * N + base;
    float acc[R] = {};
    for (uint p = lane * V; p < K; p += 32 * V) {
        float a[V];
        for (uint i = 0; i < V; ++i)
            a[i] = float(x[(UP ? slot / 10 : slot) * K + p + i]);
        for (uint r = 0; r < R; ++r) {
            uint word_offset = (row + r) * (K / 8) + p / 8;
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
            // mlx: split expert reads use qdot's four-product groups before scaling.
            float dot = (a[0]*d[0] + a[1]*d[1] + a[2]*d[2] + a[3]*d[3])
                      + (a[4]*d[4] + a[5]*d[5] + a[6]*d[6] + a[7]*d[7]);
            if constexpr (!UP) {
                dot += (a[8]*d[8] + a[9]*d[9] + a[10]*d[10] + a[11]*d[11]);
                dot += (a[12]*d[12] + a[13]*d[13] + a[14]*d[14] + a[15]*d[15]);
            }
            acc[r] += dot * scale;
        }
    }
"""

_MXFP4_OFFLOAD_RELU2 = (
    _MXFP4_PROJECT
    + """
    for (uint r = 0; r < R; ++r) {
        float value = simd_sum(acc[r]);
        if (lane == 0) {
            float z = float(bfloat(value));
            z = float(bfloat(limit[0] * tanh(z / limit[0])));
            z = z > 0.0f ? z : 0.0f;
            out[slot * N + base + r] = bfloat(z * z);
        }
    }
"""
)


def mxfp4_offload_relu2(
    x: mx.array, weight: mx.array, scales: mx.array, indices: mx.array, limit: float
) -> mx.array:
    """Project cached experts with the same rounding as split route gathers."""
    kernel = _get_kernel(
        "ml5_mxfp4_offload_relu2",
        ["x", "weight", "scales", "indices", "limit"],
        ["out"],
        _MXFP4_OFFLOAD_RELU2,
    )
    return kernel(
        inputs=[x, weight, scales, indices, mx.array([limit], dtype=mx.float32)],
        template=[("UP", True)],
        grid=(4096 // 4 * 32, indices.size, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(*indices.shape, 1, 4096)],
        output_dtypes=[mx.bfloat16],
    )[0]


_MXFP4_DOWN = (
    _MXFP4_PROJECT
    + """
    for (uint r = 0; r < R; ++r) {
        float value = simd_sum(acc[r]);
        if (lane == 0)
            out[slot * N + base + r] = bfloat(value);
    }
"""
)


def mxfp4_down(
    x: mx.array, weight: mx.array, scales: mx.array, indices: mx.array
) -> mx.array:
    """Project ten routed activations per token back to the 768-wide latent."""
    kernel = _get_kernel(
        "ml5_mxfp4_down", ["x", "weight", "scales", "indices"], ["out"], _MXFP4_DOWN
    )
    return kernel(
        inputs=[x, weight, scales, indices],
        template=[("UP", False)],
        grid=(768 // 8 * 32, 10, indices.size // 10),
        threadgroup=(32, 1, 1),
        output_shapes=[(*indices.shape, 1, 768)],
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
    kernel = _get_kernel(
        "ml5_mxfp4_w2_weighted_sum",
        ["h", "weight", "scales", "indices", "scores"],
        ["out"],
        _MXFP4_W2_WEIGHTED_SUM,
        header=_MXFP4_HEADER,
    )
    return kernel(
        inputs=[h, weight, scales, indices, scores],
        grid=((768 // 2) * 160, m, 1),
        threadgroup=(160, 1, 1),
        output_shapes=[(b, t, 768)],
        output_dtypes=[mx.bfloat16],
    )[0]


_SPARSE_MXFP4_W2_HEADER = """
inline float e8m0_to_float(uint e) {
    return as_type<float>(e == 0u ? 0x400000u : (e == 255u ? 0x7fc00000u : (e << 23)));
}

inline void unpack_fp4x8(uint w, thread float4 &lo, thread float4 &hi) {
    uint b0 = ((w & 0x00070007u) << 9) | ((w & 0x00080008u) << 12);
    half2 h0 = as_type<half2>(b0) * half(16384);
    uint w1 = w >> 4;
    uint b1 = ((w1 & 0x00070007u) << 9) | ((w1 & 0x00080008u) << 12);
    half2 h1 = as_type<half2>(b1) * half(16384);
    uint w2 = w >> 8;
    uint b2 = ((w2 & 0x00070007u) << 9) | ((w2 & 0x00080008u) << 12);
    half2 h2 = as_type<half2>(b2) * half(16384);
    uint w3 = w >> 12;
    uint b3 = ((w3 & 0x00070007u) << 9) | ((w3 & 0x00080008u) << 12);
    half2 h3 = as_type<half2>(b3) * half(16384);
    lo = float4(float(h0.x), float(h1.x), float(h2.x), float(h3.x));
    hi = float4(float(h0.y), float(h1.y), float(h2.y), float(h3.y));
}
"""

_REPACK_MXFP4_W2_SPARSE_SOURCE = """
    // Repack MXFP4 w2 [E, 768, 512] uint32 -> [E, 3, 4096, 32] uint32.
    // Each active neuron k becomes 3 x 128-byte coalesced cache lines (256 rows/block).
    const uint x = thread_position_in_grid.x;
    const uint blk = thread_position_in_grid.y;
    const uint e = thread_position_in_grid.z;
    const uint lane = x & 31u;
    const uint kw = x >> 5;
    if (kw >= 512u) return;

    const uint row0 = blk * 256u + lane * 8u;
    uint src[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        src[r] = w_in[(size_t(e) * 768u + row0 + r) * 512u + kw];
    }

    const size_t dst_base = (size_t(e) * 3u + blk) * 4096u * 32u + size_t(kw * 8u) * 32u + lane;
    #pragma unroll
    for (uint kb = 0u; kb < 8u; ++kb) {
        uint sh = kb * 4u;
        uint out_w = ((src[0] >> sh) & 0xFu)
                   | (((src[1] >> sh) & 0xFu) << 4u)
                   | (((src[2] >> sh) & 0xFu) << 8u)
                   | (((src[3] >> sh) & 0xFu) << 12u)
                   | (((src[4] >> sh) & 0xFu) << 16u)
                   | (((src[5] >> sh) & 0xFu) << 20u)
                   | (((src[6] >> sh) & 0xFu) << 24u)
                   | (((src[7] >> sh) & 0xFu) << 28u);
        w_out[dst_base + size_t(kb) * 32u] = out_w;
    }
"""

_SPARSE_MXFP4_W2_10SG_SOURCE = """
    // Bit-exact ClampedReLU2 zero-skipping MXFP4 w2 weighted sum (top_k=10).
    // Uses simd_ballot + ctz to skip exact-zero ReLU2 neurons without divergence.
    constexpr uint G_PER_SPLIT = 128u / K_SPLITS;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint tg_x = threadgroup_position_in_grid.x;
    const uint tok = threadgroup_position_in_grid.y;

    const uint blk = tg_x % 3u;
    const uint ksp = tg_x / 3u;
    const uint g_start = ksp * G_PER_SPLIT;
    const uint g_end = g_start + G_PER_SPLIT;

    const size_t slot = size_t(tok) * 10u + sg;
    const uint expert = uint(indices[slot]);
    const float r_sc = float(scores[slot]);
    const device bfloat* h_ptr = h + slot * 4096u;
    const size_t w_eb = (size_t(expert) * 3u + blk) * 4096u * 32u;
    const size_t s_eb = (size_t(expert) * 3u + blk) * 128u * 64u;
    const device uchar4* sc4 = (const device uchar4*)scales_t;

    float4 acc_lo = float4(0.0f);
    float4 acc_hi = float4(0.0f);

    for (uint g = g_start; g < g_end; ++g) {
        const float hv = float(h_ptr[g * 32u + lane]);
        uint mask = uint(simd_vote::vote_t(simd_ballot(hv != 0.0f)));
        if (mask == 0u) continue;

        const uchar4 sb0 = sc4[s_eb + g * 64u + lane * 2u + 0u];
        const uchar4 sb1 = sc4[s_eb + g * 64u + lane * 2u + 1u];
        const float4 sc0 = float4(
            e8m0_to_float(uint(sb0.x)), e8m0_to_float(uint(sb0.y)),
            e8m0_to_float(uint(sb0.z)), e8m0_to_float(uint(sb0.w))
        ) * r_sc;
        const float4 sc1 = float4(
            e8m0_to_float(uint(sb1.x)), e8m0_to_float(uint(sb1.y)),
            e8m0_to_float(uint(sb1.z)), e8m0_to_float(uint(sb1.w))
        ) * r_sc;

        float4 g_lo = float4(0.0f);
        float4 g_hi = float4(0.0f);
        while (mask != 0u) {
            const uint bit = ctz(mask);
            mask &= (mask - 1u);
            const float a = simd_broadcast(hv, ushort(bit));
            const uint k = g * 32u + bit;
            const uint w32 = w2_t[w_eb + size_t(k) * 32u + lane];
            float4 wlo, whi;
            unpack_fp4x8(w32, wlo, whi);
            g_lo = fma(wlo, a, g_lo);
            g_hi = fma(whi, a, g_hi);
        }
        acc_lo = fma(g_lo, sc0, acc_lo);
        acc_hi = fma(g_hi, sc1, acc_hi);
    }

    threadgroup float4 sg_lo[10][32];
    threadgroup float4 sg_hi[10][32];
    sg_lo[sg][lane] = acc_lo;
    sg_hi[sg][lane] = acc_hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float4 t_lo = sg_lo[0][lane] + sg_lo[1][lane] + sg_lo[2][lane] + sg_lo[3][lane] + sg_lo[4][lane]
                    + sg_lo[5][lane] + sg_lo[6][lane] + sg_lo[7][lane] + sg_lo[8][lane] + sg_lo[9][lane];
        float4 t_hi = sg_hi[0][lane] + sg_hi[1][lane] + sg_hi[2][lane] + sg_hi[3][lane] + sg_hi[4][lane]
                    + sg_hi[5][lane] + sg_hi[6][lane] + sg_hi[7][lane] + sg_hi[8][lane] + sg_hi[9][lane];
        const size_t out_row = (size_t(tok) * K_SPLITS + ksp) * 768u + blk * 256u + lane * 8u;
        out[out_row + 0] = t_lo.x;
        out[out_row + 1] = t_lo.y;
        out[out_row + 2] = t_lo.z;
        out[out_row + 3] = t_lo.w;
        out[out_row + 4] = t_hi.x;
        out[out_row + 5] = t_hi.y;
        out[out_row + 6] = t_hi.z;
        out[out_row + 7] = t_hi.w;
    }
"""

_SPARSE_MXFP4_W2_REDUCE_SOURCE = """
    const uint col = thread_position_in_grid.x;
    const uint tok = thread_position_in_grid.y;
    if (col >= 768u) return;
    float acc = 0.0f;
    const size_t base = size_t(tok) * P * 768u + col;
    for (uint p = 0u; p < P; ++p) {
        acc += part[base + size_t(p) * 768u];
    }
    out[size_t(tok) * 768u + col] = bfloat(acc);
"""


def repack_mxfp4_w2_for_sparse(
    weight: mx.array, scales: mx.array
) -> tuple[mx.array, mx.array]:
    """Repack MXFP4 w2 [E, 768, 512] + scales [E, 768, 128] for column-major sparse decode."""
    num_experts = int(weight.shape[0])
    kernel = _get_kernel(
        "ml5_repack_mxfp4_w2_sparse",
        ["w_in"],
        ["w_out"],
        _REPACK_MXFP4_W2_SPARSE_SOURCE,
    )
    w2_t = kernel(
        inputs=[mx.contiguous(weight)],
        grid=(32 * 512, 3, num_experts),
        threadgroup=(128, 1, 1),
        output_shapes=[(num_experts, 3, 4096, 32)],
        output_dtypes=[mx.uint32],
    )[0]
    scales_t = mx.contiguous(
        scales.reshape(num_experts, 3, 256, 128).transpose(0, 1, 3, 2)
    )
    return w2_t, scales_t


_SPARSE_MXFP4_W2_SORTED_SOURCE = """
    // Bit-exact ReLU2 zero-skipping MXFP4 w2 for sorted/arbitrary-M prefill & batch paths.
    // 1 SIMDgroup (32 lanes) per (blk in 0..2, slot in 0..S-1); adjacent sorted slots share expert in L2!
    const uint lane = thread_position_in_threadgroup.x;
    const uint blk = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;

    const uint expert = uint(indices[slot]);
    const device bfloat* h_ptr = h + size_t(slot) * 4096u;
    const size_t w_eb = (size_t(expert) * 3u + blk) * 4096u * 32u;
    const size_t s_eb = (size_t(expert) * 3u + blk) * 128u * 64u;
    const device uchar4* sc4 = (const device uchar4*)scales_t;

    float4 acc_lo = float4(0.0f);
    float4 acc_hi = float4(0.0f);

    for (uint g = 0u; g < 128u; ++g) {
        const float hv = float(h_ptr[g * 32u + lane]);
        uint mask = uint(simd_vote::vote_t(simd_ballot(hv != 0.0f)));
        if (mask == 0u) continue;

        const uchar4 sb0 = sc4[s_eb + g * 64u + lane * 2u + 0u];
        const uchar4 sb1 = sc4[s_eb + g * 64u + lane * 2u + 1u];
        const float4 sc0 = float4(
            e8m0_to_float(uint(sb0.x)), e8m0_to_float(uint(sb0.y)),
            e8m0_to_float(uint(sb0.z)), e8m0_to_float(uint(sb0.w))
        );
        const float4 sc1 = float4(
            e8m0_to_float(uint(sb1.x)), e8m0_to_float(uint(sb1.y)),
            e8m0_to_float(uint(sb1.z)), e8m0_to_float(uint(sb1.w))
        );

        float4 g_lo = float4(0.0f);
        float4 g_hi = float4(0.0f);
        while (mask != 0u) {
            const uint bit = ctz(mask);
            mask &= (mask - 1u);
            const float a = simd_broadcast(hv, ushort(bit));
            const uint k = g * 32u + bit;
            const uint w32 = w2_t[w_eb + size_t(k) * 32u + lane];
            float4 wlo, whi;
            unpack_fp4x8(w32, wlo, whi);
            g_lo = fma(wlo, a, g_lo);
            g_hi = fma(whi, a, g_hi);
        }
        acc_lo = fma(g_lo, sc0, acc_lo);
        acc_hi = fma(g_hi, sc1, acc_hi);
    }

    const size_t out_row = size_t(slot) * 768u + blk * 256u + lane * 8u;
    out[out_row + 0] = bfloat(acc_lo.x);
    out[out_row + 1] = bfloat(acc_lo.y);
    out[out_row + 2] = bfloat(acc_lo.z);
    out[out_row + 3] = bfloat(acc_lo.w);
    out[out_row + 4] = bfloat(acc_hi.x);
    out[out_row + 5] = bfloat(acc_hi.y);
    out[out_row + 6] = bfloat(acc_hi.z);
    out[out_row + 7] = bfloat(acc_hi.w);
"""


def mxfp4_w2_sparse_slots(
    h: mx.array,
    w2_t: mx.array,
    scales_t: mx.array,
    indices: mx.array,
) -> mx.array:
    """Bit-exact ReLU2 zero-skipping MXFP4 w2 per expert slot (sorted prefill/batch path)."""
    n_slots = int(indices.size)
    kernel = _get_kernel(
        "ml5_mxfp4_w2_sparse_slots",
        ["h", "w2_t", "scales_t", "indices"],
        ["out"],
        _SPARSE_MXFP4_W2_SORTED_SOURCE,
        header=_SPARSE_MXFP4_W2_HEADER,
    )
    out = kernel(
        inputs=[mx.contiguous(h), w2_t, scales_t, mx.contiguous(indices.reshape(-1))],
        grid=(3 * 32, n_slots, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(n_slots, 1, 768)],
        output_dtypes=[mx.bfloat16],
    )[0]
    if h.ndim > 3:
        return out.reshape(*indices.shape, 1, 768)
    return out


def mxfp4_w2_sparse_weighted_sum(
    h: mx.array,
    w2_t: mx.array,
    scales_t: mx.array,
    indices: mx.array,
    scores: mx.array,
    *,
    k_splits: int = 32,
) -> mx.array:
    """Bit-exact ReLU2 zero-skipping MXFP4 w2 down-projection + weighted sum."""
    b, t = indices.shape[:2]
    m = b * t
    main_kernel = _get_kernel(
        "ml5_mxfp4_w2_sparse_10sg",
        ["h", "w2_t", "scales_t", "indices", "scores"],
        ["out"],
        _SPARSE_MXFP4_W2_10SG_SOURCE,
        header=_SPARSE_MXFP4_W2_HEADER,
    )
    reduce_kernel = _get_kernel(
        "ml5_mxfp4_w2_sparse_reduce",
        ["part"],
        ["out"],
        _SPARSE_MXFP4_W2_REDUCE_SOURCE,
    )
    part = main_kernel(
        inputs=[h, w2_t, scales_t, indices, scores],
        template=[("K_SPLITS", k_splits)],
        grid=(3 * k_splits * 320, m, 1),
        threadgroup=(320, 1, 1),
        output_shapes=[(m, k_splits, 768)],
        output_dtypes=[mx.float32],
    )[0]
    return reduce_kernel(
        inputs=[part],
        template=[("P", k_splits)],
        grid=(768, m, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, t, 768)],
        output_dtypes=[mx.bfloat16],
    )[0]


_AFFINE_HEAD_M1_U4 = """
    constexpr uint R = 2;
    constexpr uint P_END = K / 16;
    constexpr uint N_GRP = K / 64;
    const uint tid = thread_position_in_grid.x;
    const uint m = thread_position_in_grid.y;
    const uint lane = tid & 31u;
    const uint base = (tid >> 5) * R;
    const uint vocab = uint(weight_shape[0]);
    if (base >= vocab) return;

    const device uint4 *packed4 = (const device uint4 *)weight;
    const device float4 *x4 = (const device float4 *)x;

    float acc[R] = {};

    for (uint p = lane; p < P_END; p += 32) {
        const uint g = p >> 2;
        uint xm = m * (K / 4) + p * 4;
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
        if (lane == 0) out[m * vocab + base + r] = val;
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

_AFFINE_Q4_HEAD_M1_U4 = """
    constexpr uint R = 2;
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint base = (tid >> 5) * R;
    const uint vocab = uint(weight_shape[0]);
    if (base >= vocab) return;

    const device uint4 *packed4 = (const device uint4 *)weight;
    const device float4 *x4 = (const device float4 *)x;
    float acc[R] = {};

    for (uint p = lane; p < 96u; p += 32u) {
        const uint g = p >> 1;
        const uint x_off = p * 8u;
        float4 a0 = x4[x_off + 0u];
        float4 a1 = x4[x_off + 1u];
        float4 a2 = x4[x_off + 2u];
        float4 a3 = x4[x_off + 3u];
        float4 a4 = x4[x_off + 4u];
        float4 a5 = x4[x_off + 5u];
        float4 a6 = x4[x_off + 6u];
        float4 a7 = x4[x_off + 7u];
        float4 s = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
        float sx = (s.x + s.y) + (s.z + s.w);

        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            size_t row = size_t(base + r);
            uint4 u = packed4[row * 96u + p];
            float4 d0, d1, d2, d3, d4, d5, d6, d7;
            unpack_u4x8(u.x, d0, d1);
            unpack_u4x8(u.y, d2, d3);
            unpack_u4x8(u.z, d4, d5);
            unpack_u4x8(u.w, d6, d7);
            float dp = ((dot(a0, d0) + dot(a1, d1)) + (dot(a2, d2) + dot(a3, d3)))
                     + ((dot(a4, d4) + dot(a5, d5)) + (dot(a6, d6) + dot(a7, d7)));
            size_t sb = row * 48u + g;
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
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint base = (tid >> 5) * R;
    const uint vocab = uint(weight_shape[0]);
    if (base >= vocab) return;

    const device uint2 *packed2 = (const device uint2 *)weight;
    const device float4 *x4 = (const device float4 *)x;
    float acc[R][M] = {};

    for (uint p = lane; p < 192; p += 32) {
        const uint g = p >> 2;
        float4 d0[R], d1[R], d2[R], d3[R];
        float sc[R], bi[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            size_t row = size_t(base + r);
            uint2 u = packed2[row * 192 + p];
            unpack_u4x8(u.x, d0[r], d1[r]);
            unpack_u4x8(u.y, d2[r], d3[r]);
            size_t sb = row * 48 + g;
            sc[r] = float(scales[sb]);
            bi[r] = float(biases[sb]);
        }
        #pragma unroll
        for (uint m = 0; m < M; ++m) {
            uint xm = m * 768 + p * 4;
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
    if rows == 1 or qwen35_verify_qmm.is_row_exact_armed():
        kernel = _get_kernel(
            "ml5_affine_head_m1_u4",
            ["x", "weight", "scales", "biases"],
            ["out"],
            _AFFINE_HEAD_M1_U4,
        )
        return kernel(
            inputs=[x, weight, scales, biases],
            template=[("K", hidden)],
            grid=(grid_x, rows, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, rows, vocab)],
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
    rows, vocab = x.shape[1], weight.shape[0]
    if rows == 1:
        grid_x = (((vocab // 2) * 32 + 127) // 128) * 128
        kernel = _get_kernel(
            "ml5_affine_q4_head_m1_u4",
            ["x", "weight", "scales", "biases"],
            ["out"],
            _AFFINE_Q4_HEAD_M1_U4,
            header=_AFFINE_Q4_HEADER,
        )
        return kernel(
            inputs=[x, weight, scales, biases],
            grid=(grid_x, 1, 1),
            threadgroup=(128, 1, 1),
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
        template=[("M", rows)],
        grid=(grid_x, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, rows, vocab)],
        output_dtypes=[mx.float32],
    )[0]


DRAFT_SCAN_GROUP = 128
DRAFT_SCAN_BLOCK = 128

# Invariant: one 32-input word is 10 uints, eight bit planes then step and sum.
_DRAFT_SCAN_PLANES = """
    const uint p = thread_position_in_grid.x;
    const uint m = thread_position_in_grid.y;
    const device float *row = x + m * uint(K) + p * 32u;
    float top = 0.f, total = 0.f;
    for (uint i = 0; i < 32; ++i) {
        top = max(top, fabs(row[i]));
        total += row[i];
    }
    const float step = top > 0.f ? top / 127.f : 1.f;
    uint plane[8] = {};
    for (uint i = 0; i < 32; ++i) {
        const uint y = uint(int(rint(row[i] / step)) + 128);
        #pragma unroll
        for (uint b = 0; b < 8; ++b) plane[b] |= ((y >> b) & 1u) << i;
    }
    const size_t o = (size_t(m) * uint(K / 32) + p) * 10u;
    #pragma unroll
    for (uint b = 0; b < 8; ++b) out[o + b] = plane[b];
    out[o + 8] = as_type<uint>(step);
    out[o + 9] = as_type<uint>(total);
"""

_DRAFT_SCAN = """
    constexpr uint R = 4;
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint base = (tid >> 5) * R;
    const uint vocab = uint(bits_shape[0]);
    if (base >= vocab) return;
    float acc[R][M] = {};
    for (uint p = lane; p < uint(K / 32); p += 32u) {
        uint plane[M][8];
        float step[M], total[M];
        #pragma unroll
        for (uint m = 0; m < M; ++m) {
            const size_t o = (size_t(m) * uint(K / 32) + p) * 10u;
            #pragma unroll
            for (uint b = 0; b < 8; ++b) plane[m][b] = planes[o + b];
            step[m] = as_type<float>(planes[o + 8]);
            total[m] = as_type<float>(planes[o + 9]);
        }
        const uint g = p / uint(G / 32);
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            const size_t row = size_t(base + r);
            const uint u = bits[row * uint(K / 32) + p];
            const int offset = int(popcount(u)) << 7;
            const size_t at = row * uint(2 * K / G) + 2u * g;
            const float gap = float(meta[at]);
            const float low = float(meta[at + 1]);
            #pragma unroll
            for (uint m = 0; m < M; ++m) {
                uint c = 0u;
                #pragma unroll
                for (uint b = 0; b < 8; ++b) c += popcount(u & plane[m][b]) << b;
                const float picked = step[m] * float(int(c) - offset);
                acc[r][m] = fma(gap, picked, fma(low, total[m], acc[r][m]));
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        #pragma unroll
        for (uint m = 0; m < M; ++m) {
            const float v = simd_sum(acc[r][m]);
            if (lane == 0u) out[size_t(m) * vocab + base + r] = v;
        }
    }
"""

_AFFINE_HEAD_GATED = """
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

    for (uint m = 0; m < M; ++m) {
        const size_t o = size_t(m) * vocab + base;
        const bool on0 = score[o] >= cut[m], on1 = score[o + 1] >= cut[m];
        if (!(on0 || on1)) {
            if (lane == 0) {
                out[o] = -INFINITY;
                out[o + 1] = -INFINITY;
            }
            continue;
        }
        float acc[R] = {};
        for (uint p = lane; p < P_END; p += 32) {
            const uint g = p >> 2;
            uint xm = m * (K / 4) + p * 4;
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
        const float v0 = simd_sum(acc[0]);
        const float v1 = simd_sum(acc[1]);
        if (lane == 0) {
            out[o] = on0 ? v0 : -INFINITY;
            out[o + 1] = on1 ? v1 : -INFINITY;
        }
    }
"""


def draft_scan_rows(weight: mx.array) -> tuple[mx.array, mx.array]:
    """The one-bit copy of float rows ``[rows, K]`` that ``draft_scan`` reads.

    Returns the bits, 32 a word, and per group the gap between the mean of the
    weights above the group's mean and the mean of the rest, then that lower mean.
    """
    rows, width = weight.shape
    group = DRAFT_SCAN_GROUP
    w = weight.astype(mx.float32).reshape(rows, width // group, group)
    high = w > mx.mean(w, axis=-1, keepdims=True)
    count = mx.sum(high.astype(mx.float32), axis=-1)
    above = mx.sum(mx.where(high, w, 0.0), axis=-1)
    upper = above / mx.maximum(count, 1.0)
    lower = (mx.sum(w, axis=-1) - above) / mx.maximum(group - count, 1.0)
    meta = mx.stack([upper - lower, lower], axis=-1).reshape(rows, -1)
    place = mx.left_shift(mx.array(1, dtype=mx.uint32), mx.arange(32, dtype=mx.uint32))
    zero = mx.array(0, dtype=mx.uint32)
    bits = mx.sum(
        mx.where(high.reshape(rows, width // 32, 32), place, zero), axis=-1
    )
    return bits, meta.astype(mx.bfloat16)


def draft_scan(x: mx.array, bits: mx.array, meta: mx.array) -> mx.array:
    """Approximate logits ``[M, vocab]`` of FP32 rows ``[1, M, K]``.

    ``bits`` and ``meta`` come from ``draft_scan_rows``. Each row is rounded to
    eight bits a 32-input word before it meets the bits, which moves a score by
    a few percent of the scores' spread.
    """
    rows, width, vocab = x.shape[1], x.shape[2], bits.shape[0]
    planes = _get_kernel("ml5_draft_scan_planes", ["x"], ["out"], _DRAFT_SCAN_PLANES)(
        inputs=[x],
        template=[("K", width)],
        grid=(width // 32, rows, 1),
        threadgroup=(width // 32, 1, 1),
        output_shapes=[(rows, width // 32, 10)],
        output_dtypes=[mx.uint32],
    )[0]
    kernel = _get_kernel(
        "ml5_draft_scan", ["planes", "bits", "meta"], ["out"], _DRAFT_SCAN
    )
    return kernel(
        inputs=[planes, bits, meta],
        template=[("K", width), ("G", DRAFT_SCAN_GROUP), ("M", rows)],
        grid=((((vocab // 4) * 32 + 63) // 64) * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(rows, vocab)],
        output_dtypes=[mx.float32],
    )[0]


def draft_candidate_head(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    bits: mx.array,
    meta: mx.array,
) -> mx.array:
    """MTP draft rows through the 8-bit head, for each row's best scan rows only.

    ``x`` is ``[1, M, K]`` FP32. Returns ``[1, M, vocab]``: what
    ``affine_decode_head`` gives one row at a time for every head row whose scan
    score reaches that draft row's cut, -inf for the rest. The cut is the upper
    quartile of the maxima over blocks of ``DRAFT_SCAN_BLOCK`` head rows, so at
    least a quarter as many rows as blocks pass, the scan's own best among them.
    """
    rows, vocab = x.shape[1], weight.shape[0]
    score = draft_scan(x, bits, meta)
    blocks = vocab // DRAFT_SCAN_BLOCK
    peaks = mx.max(score.reshape(rows, blocks, DRAFT_SCAN_BLOCK), axis=-1)
    cut = mx.sort(peaks, axis=-1)[:, blocks - blocks // 4]
    kernel = _get_kernel(
        "ml5_affine_head_gated",
        ["x", "weight", "scales", "biases", "score", "cut"],
        ["out"],
        _AFFINE_HEAD_GATED,
    )
    return kernel(
        inputs=[x, weight, scales, biases, score, cut],
        template=[("K", x.shape[-1]), ("M", rows)],
        grid=((((vocab // 2) * 32 + 127) // 128) * 128, 1, 1),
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
