# SPDX-License-Identifier: Apache-2.0
"""Gated DeltaProduct (GDP) linear-attention layer for Mistral Large 5."""

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .config import TextConfig
from .kernels import rms_norm_gated_64

_GDP_METAL_SOURCE = """
    uint lane = thread_position_in_threadgroup.x;       // 0..31
    uint sg = thread_position_in_threadgroup.y;         // 0..3
    uint v_tile = threadgroup_position_in_grid.y;       // 0..(Dv/16 - 1)
    uint bh = threadgroup_position_in_grid.z;           // 0..(B*Hv - 1)

    const uint T = q_shape[1];
    const uint HV = q_shape[2];
    const uint B_HV = q_shape[0] * HV;
    if (bh >= B_HV) return;

    uint b = bh / HV;
    uint h = bh % HV;
    uint v_base = v_tile * 16 + sg * 4;

    // Load initial state slice s[4][K_PER_LANE] into registers (fp32).
    // State layout: [B, HV, DV, DK]
    const uint state_bh_off = bh * DV * DK;
    float s[4][K_PER_LANE];
    for (uint vi = 0; vi < 4; ++vi) {
        uint v_row = v_base + vi;
        const uint row_off = state_bh_off + v_row * DK;
        for (uint ki = 0; ki < K_PER_LANE; ++ki) {
            uint k_col = lane + ki * 32;
            s[vi][ki] = state_in[row_off + k_col];
        }
    }

    const float q_scale = rsqrt(float(DK));
    const float eps = 1e-6f;

    for (uint t = 0; t < T; ++t) {
__MASK_CHECK__

        // 1. Apply per-token scalar decay once before Householder updates.
        float g_val = g[(b * T + t) * HV + h];
        for (uint vi = 0; vi < 4; ++vi) {
            for (uint ki = 0; ki < K_PER_LANE; ++ki) {
                s[vi][ki] *= g_val;
            }
        }

        // 2. Apply H_STEPS sequential rank-1 Householder delta updates.
        // k layout: [B, T, HV, H_STEPS, DK]
        // v layout: [B, T, HV, H_STEPS, DV]
        // beta layout: [B, T, HV, H_STEPS]
        const uint bth = (b * T + t) * HV + h;
        for (uint m = 0; m < H_STEPS; ++m) {
            const uint bthm = bth * H_STEPS + m;
            const uint k_off = bthm * DK;
            float kv[K_PER_LANE];
            float k_sq = 0.0f;
            for (uint ki = 0; ki < K_PER_LANE; ++ki) {
                float val = float(k[k_off + lane + ki * 32]);
                kv[ki] = val;
                k_sq += val * val;
            }
            k_sq = simd_sum(k_sq);
            float k_inv = rsqrt(k_sq + eps);
            for (uint ki = 0; ki < K_PER_LANE; ++ki) {
                kv[ki] *= k_inv;
            }

            float beta_val = beta[bthm];
            const uint v_off = bthm * DV + v_base;
            for (uint vi = 0; vi < 4; ++vi) {
                float pred = 0.0f;
                for (uint ki = 0; ki < K_PER_LANE; ++ki) {
                    pred += s[vi][ki] * kv[ki];
                }
                pred = simd_sum(pred);
                float v_val = float(v[v_off + vi]);
                float delta = beta_val * (v_val - pred);
                for (uint ki = 0; ki < K_PER_LANE; ++ki) {
                    s[vi][ki] = fma(delta, kv[ki], s[vi][ki]);
                }
            }
        }

        // 3. Read output with L2-normalized & scaled q after all updates.
        // q layout: [B, T, HV, DK]
        const uint q_off = bth * DK;
        float qv[K_PER_LANE];
        float q_sq = 0.0f;
        for (uint ki = 0; ki < K_PER_LANE; ++ki) {
            float val = float(q[q_off + lane + ki * 32]);
            qv[ki] = val;
            q_sq += val * val;
        }
        q_sq = simd_sum(q_sq);
        float q_inv = rsqrt(q_sq + eps) * q_scale;
        for (uint ki = 0; ki < K_PER_LANE; ++ki) {
            qv[ki] *= q_inv;
        }

        const uint y_off = bth * DV + v_base;
        for (uint vi = 0; vi < 4; ++vi) {
            float acc = 0.0f;
            for (uint ki = 0; ki < K_PER_LANE; ++ki) {
                acc += s[vi][ki] * qv[ki];
            }
            acc = simd_sum(acc);
            if (lane == 0) {
                y[y_off + vi] = T_IO(acc);
            }
        }
    }

    // Store final state slice back to global memory.
    for (uint vi = 0; vi < 4; ++vi) {
        uint v_row = v_base + vi;
        const uint row_off = state_bh_off + v_row * DK;
        for (uint ki = 0; ki < K_PER_LANE; ++ki) {
            uint k_col = lane + ki * 32;
            state_out[row_off + k_col] = s[vi][ki];
        }
    }
"""

_GDP_MASK_CHECK = """
        if (!mask[b * T + t]) {
            if (lane == 0) {
                const uint y_off = ((b * T + t) * HV + h) * DV + v_base;
                for (uint vi = 0; vi < 4; ++vi) {
                    y[y_off + vi] = T_IO(0.0f);
                }
            }
            continue;
        }
"""

_GDP_KERNEL_CACHE: dict[tuple[bool, int], Any] = {}


def _get_gdp_kernel(has_mask: bool, k_per_lane: int) -> Any:
    key = (has_mask, k_per_lane)
    kernel = _GDP_KERNEL_CACHE.get(key)
    if kernel is None:
        inputs = ["q", "k", "v", "g", "beta", "state_in"]
        if has_mask:
            inputs.append("mask")
        source = _GDP_METAL_SOURCE.replace(
            "__MASK_CHECK__", _GDP_MASK_CHECK if has_mask else ""
        )
        kernel = mx.fast.metal_kernel(
            name=f"ml5_gdp_recur_m{int(has_mask)}_k{k_per_lane}",
            input_names=inputs,
            output_names=["y", "state_out"],
            source=source,
        )
        _GDP_KERNEL_CACHE[key] = kernel
    return kernel


def gdp_recurrence_ref(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | None = None,
    mask: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Pure-MLX reference implementation of Gated DeltaProduct recurrence."""
    batch, seq_len, n_heads, head_k = q.shape
    h_steps = k.shape[3]
    head_v = v.shape[-1]
    io_dtype = q.dtype
    scale = head_k**-0.5

    if state is None:
        s = mx.zeros((batch, n_heads, head_v, head_k), dtype=mx.float32)
    else:
        s = state.astype(mx.float32)

    q_f = q.astype(mx.float32)
    k_f = k.astype(mx.float32)
    v_f = v.astype(mx.float32)
    g_f = g.astype(mx.float32)
    beta_f = beta.astype(mx.float32)

    q_f = q_f * mx.rsqrt(mx.sum(q_f * q_f, axis=-1, keepdims=True) + 1e-6) * scale
    k_f = k_f * mx.rsqrt(mx.sum(k_f * k_f, axis=-1, keepdims=True) + 1e-6)

    outs = []
    for t in range(seq_len):
        s_prev = s
        s = s * g_f[:, t, :, None, None]
        for m in range(h_steps):
            km = k_f[:, t, :, m, :]
            vm = v_f[:, t, :, m, :]
            bm = beta_f[:, t, :, m]
            pred = mx.sum(s * km[:, :, None, :], axis=-1)
            delta = bm[:, :, None] * (vm - pred)
            s = s + delta[:, :, :, None] * km[:, :, None, :]
        qt = q_f[:, t, :, :]
        yt = mx.sum(s * qt[:, :, None, :], axis=-1)
        if mask is not None:
            mt = mask[:, t].astype(mx.bool_)[:, None, None]
            s = mx.where(mt[:, :, :, None], s, s_prev)
            yt = mx.where(mt, yt, mx.zeros_like(yt))
        outs.append(yt)

    return mx.stack(outs, axis=1).astype(io_dtype), s


def gdp_recurrence(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | None = None,
    mask: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Run Gated DeltaProduct recurrence on Metal when dimensions align, else fallback."""
    batch, seq_len, n_heads, head_k = q.shape
    h_steps = k.shape[3]
    head_v = v.shape[-1]
    if head_k % 32 != 0 or head_v % 16 != 0 or not mx.metal.is_available():
        return gdp_recurrence_ref(q, k, v, g, beta, state=state, mask=mask)

    io_dtype = q.dtype
    if state is None:
        state_in = mx.zeros((batch, n_heads, head_v, head_k), dtype=mx.float32)
    else:
        state_in = state.astype(mx.float32)

    k_per_lane = head_k // 32
    has_mask = mask is not None
    kernel = _get_gdp_kernel(has_mask, k_per_lane)

    inputs = [
        mx.contiguous(q),
        mx.contiguous(k),
        mx.contiguous(v),
        mx.contiguous(g.astype(mx.float32)),
        mx.contiguous(beta.astype(mx.float32)),
        mx.contiguous(state_in),
    ]
    if has_mask:
        inputs.append(mx.contiguous(mask.astype(mx.bool_)))

    v_tiles = head_v // 16
    y, state_out = kernel(
        inputs=inputs,
        template=[
            ("T_IO", io_dtype),
            ("DV", head_v),
            ("DK", head_k),
            ("H_STEPS", h_steps),
            ("K_PER_LANE", k_per_lane),
        ],
        grid=(32, v_tiles * 4, batch * n_heads),
        threadgroup=(32, 4, 1),
        output_shapes=[(batch, seq_len, n_heads, head_v), (batch, n_heads, head_v, head_k)],
        output_dtypes=[io_dtype, mx.float32],
    )
    return y, state_out


class RMSNormGated(nn.Module):
    """Mamba2-style grouped RMSNorm with SiLU gating before normalization."""

    def __init__(self, hidden_size: int, group_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = mx.ones((hidden_size,))
        self.group_size = group_size
        self.eps = eps

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        if self.group_size == 64:
            return rms_norm_gated_64(x, gate, self.weight, self.eps)
        orig_dtype = x.dtype
        xf = x.astype(mx.float32) * nn.silu(gate.astype(mx.float32))
        shape = xf.shape
        xg = xf.reshape(*shape[:-1], -1, self.group_size)
        var = mx.mean(xg * xg, axis=-1, keepdims=True)
        normed = (xg * mx.rsqrt(var + self.eps)).reshape(shape)
        return (normed * self.weight.astype(mx.float32)).astype(orig_dtype)


class MistralGDPAttention(nn.Module):
    """Mistral Large 5 Gated DeltaProduct linear-attention mixer."""

    def __init__(self, config: TextConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.num_householder = config.linear_num_householder
        self.decay_lower_bound = config.linear_decay_lower_bound

        self.q_dim = self.num_k_heads * self.head_k_dim
        self.k_dim = self.num_k_heads * self.num_householder * self.head_k_dim
        self.v_dim = self.num_v_heads * self.num_householder * self.head_v_dim
        self.conv_dim = self.q_dim + self.k_dim + self.v_dim
        self.output_dim = self.num_v_heads * self.head_v_dim

        self.wqkv_gate = nn.Linear(
            self.hidden_size, self.conv_dim + self.output_dim, bias=False
        )
        self.w_decay_beta = nn.Linear(
            self.hidden_size,
            self.num_v_heads * (1 + self.num_householder),
            bias=False,
        )
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.A_log = mx.zeros((self.num_v_heads,), dtype=mx.float32)
        self.dt_bias = mx.zeros((self.num_v_heads,), dtype=mx.float32)
        self.o_norm = RMSNormGated(
            self.output_dim, group_size=self.head_v_dim, eps=config.rms_norm_eps
        )
        self.o_proj = nn.Linear(self.output_dim, self.hidden_size, bias=False)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
        gdn_sink: list[Any] | None = None,
    ) -> mx.array:
        batch, seq_len, _ = x.shape

        qkv_gate = self.wqkv_gate(x)
        mixed_qkv = qkv_gate[..., : self.conv_dim]
        gate = qkv_gate[..., self.conv_dim :]

        decay_beta = self.w_decay_beta(x)
        decay = decay_beta[..., : self.num_v_heads]
        beta_logits = decay_beta[..., self.num_v_heads :].reshape(
            batch, seq_len, self.num_v_heads, self.num_householder
        )

        # Causal depthwise conv1d + SiLU over [q, k, v]
        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
            if conv_state.shape[0] != batch:
                conv_state = mx.zeros(
                    (batch, self.conv_kernel_size - 1, self.conv_dim), dtype=x.dtype
                )
        else:
            conv_state = mx.zeros(
                (batch, self.conv_kernel_size - 1, self.conv_dim), dtype=x.dtype
            )

        if mask is not None:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)

        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if cache is not None:
            cache[0] = conv_input[:, -(self.conv_kernel_size - 1) :, :]
        mixed_qkv = nn.silu(self.conv1d(conv_input))

        q, k, v = mx.split(
            mixed_qkv, [self.q_dim, self.q_dim + self.k_dim], axis=-1
        )
        q = q.reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
        k = k.reshape(
            batch, seq_len, self.num_k_heads, self.num_householder, self.head_k_dim
        )
        v = v.reshape(
            batch, seq_len, self.num_v_heads, self.num_householder, self.head_v_dim
        )

        log_decay = -mx.exp(self.A_log.astype(mx.float32)) * nn.softplus(
            decay.astype(mx.float32) + self.dt_bias.astype(mx.float32)
        )
        if self.decay_lower_bound is not None:
            log_decay = mx.maximum(log_decay, self.decay_lower_bound)
        g = mx.exp(log_decay)
        beta = mx.sigmoid(beta_logits.astype(mx.float32))

        state = cache[1] if cache is not None else None
        if gdn_sink is not None:
            gdn_sink.append(
                (q, k, v, g, beta, state, conv_input, self.conv_kernel_size, mask)
            )
        out, new_state = gdp_recurrence(q, k, v, g, beta, state=state, mask=mask)
        if cache is not None:
            cache[1] = new_state

        out = out.reshape(batch, seq_len, self.output_dim)
        out = self.o_norm(out, gate)
        return self.o_proj(out)
