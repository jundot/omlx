# SPDX-License-Identifier: Apache-2.0
"""Self-contained NemoChonk model implementation for oMLX (compatible with mlx-lm 0.32+)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.base import BaseModelArgs, create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

try:
    from mlx_lm.layers.recurrent import compute_g, gated_delta_ops, normalize_qk
    from mlx_lm.layers.moe import SwitchLinear, _gather_sort, _scatter_unsort
except ImportError:
    from mlx_lm.models.gated_delta import compute_g, gated_delta_ops, normalize_qk
    from mlx_lm.models.switch_layers import SwitchLinear, _gather_sort, _scatter_unsort

try:
    from mlx_lm.layers.attention import head_sum as _mlx_head_sum
except ImportError:
    _mlx_head_sum = None


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "nemochonk"
    vocab_size: int = 262144
    hidden_size: int = 3072
    intermediate_size: int = 12288
    num_hidden_layers: int = 72
    num_attention_heads: int = 16
    num_key_value_heads: int = 1
    head_dim: int = 256
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 1048576
    tie_word_embeddings: bool = False
    hybrid_layer_pattern: str = (
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    )
    squared_relu_tanh_clamp_scale: float = 16.0
    unemb_logits_in_fp32: bool = True

    gdp: Dict[str, Any] = field(default_factory=dict)
    dsa: Dict[str, Any] = field(default_factory=dict)
    moe: Dict[str, Any] = field(default_factory=dict)
    residual: Dict[str, Any] = field(default_factory=dict)
    mtp: Dict[str, Any] = field(default_factory=dict)

    dim: Optional[int] = None
    hidden_dim: Optional[int] = None
    n_layers: Optional[int] = None
    n_heads: Optional[int] = None
    n_kv_heads: Optional[int] = None
    norm_eps: Optional[float] = None
    tied_embeddings: Optional[bool] = None
    num_nextn_predict_layers: int = 0

    blocks: List[str] = field(default_factory=list)

    def __post_init__(self):
        if self.dim is not None:
            self.hidden_size = self.dim
        if self.hidden_dim is not None:
            self.intermediate_size = self.hidden_dim
        if self.n_layers is not None:
            self.num_hidden_layers = self.n_layers
        if self.n_heads is not None:
            self.num_attention_heads = self.n_heads
        if self.n_kv_heads is not None:
            self.num_key_value_heads = self.n_kv_heads
        if self.norm_eps is not None:
            self.rms_norm_eps = self.norm_eps
        if self.tied_embeddings is not None:
            self.tie_word_embeddings = self.tied_embeddings

        self.blocks = re.findall(r"[M*][-E]?", self.hybrid_layer_pattern)
        if "".join(self.blocks) != self.hybrid_layer_pattern:
            raise ValueError(
                f"Invalid hybrid_layer_pattern: {self.hybrid_layer_pattern!r}"
            )

        gdp = self.gdp or {}
        self.gdp_n_qk_heads: int = gdp.get("n_qk_heads", 24)
        self.gdp_n_v_heads: int = gdp.get("n_v_heads", 24)
        self.gdp_qk_head_dim: int = gdp.get("qk_head_dim", 128)
        self.gdp_v_head_dim: int = gdp.get("v_head_dim", 64)
        self.gdp_conv_kernel_size: int = gdp.get("conv_kernel_size", 4)
        self.gdp_num_householder: int = gdp.get("num_householder", 3)
        decay = gdp.get("decay") or {}
        self.gdp_decay_lower_bound: Optional[float] = decay.get("lower_bound")

        dsa = self.dsa or {}
        self.dsa_topk: int = dsa.get("topk", 2048)
        self.dsa_n_heads: int = dsa.get("n_heads", 4)
        self.dsa_head_dim: int = dsa.get("head_dim", 128)
        self.dsa_norm_eps: float = dsa.get("norm_eps", 1e-6)

        moe = self.moe or {}
        self.moe_num_experts: int = moe.get("num_experts", 512)
        self.moe_num_experts_per_tok: int = moe.get("num_experts_per_tok", 10)
        self.moe_routed_scale: float = moe.get("routed_scale", 3.16)
        self.moe_expert_hidden_dim: int = moe.get("expert_hidden_dim", 4096)
        self.moe_expert_latent_dim: int = moe.get("expert_latent_dim", 768)
        self.moe_renorm_strategy: str = moe.get(
            "renorm_strategy", "NORMALIZED_SIGMOID"
        )
        self.moe_router_bias_space: str = moe.get("router_bias_space", "score")

        wr = (self.residual or {}).get("wide_residual") or {}
        self.num_residuals: int = wr.get("num_residuals", 3)
        retention = wr.get("retention") or {}
        self.max_forget: float = retention.get("max_forget", 0.1)

        if self.mtp and self.num_nextn_predict_layers == 0:
            self.num_nextn_predict_layers = int(self.mtp.get("n_layers", 0))


@partial(mx.compile, shapeless=True)
def clamped_squared_relu(x: mx.array, limit: float = 16.0) -> mx.array:
    if limit > 0.0:
        x = limit * mx.tanh(x * (1.0 / limit))
    x = mx.maximum(x, 0.0)
    return x * x


@partial(mx.compile, shapeless=True)
def _wide_read_norm(
    streams: mx.array, read_weight: mx.array, norm_weight: mx.array, eps: float
) -> mx.array:
    w = read_weight.astype(streams.dtype)[None, None, :, None]
    return mx.fast.rms_norm(mx.sum(streams * w, axis=2), norm_weight, eps)


@partial(mx.compile, shapeless=True)
def _wide_write(
    streams: mx.array,
    retain_weight: mx.array,
    write_weight: mx.array,
    update: mx.array,
) -> mx.array:
    r = retain_weight.astype(streams.dtype)[None, None, :, None]
    w = write_weight.astype(streams.dtype)[None, None, :, None]
    return streams * r + update[:, :, None, :] * w


@partial(mx.compile, shapeless=True)
def _gdp_gate_norm(
    y: mx.array,
    gate_in: mx.array,
    o_norm: mx.array,
    num_heads: int,
    head_dim: int,
    eps: float,
) -> mx.array:
    y = mx.unflatten(y * nn.silu(gate_in), -1, (num_heads, head_dim))
    y = mx.flatten(mx.fast.rms_norm(y, None, eps), -2)
    return y * o_norm


def _make_gdp_householder_kernel():
    if not mx.metal.is_available():
        return None
    source = """
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        auto q_ = q_tok + b_idx * Ntok * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * Ntok * R * Hk * Dk + hk_idx * Dk;
        auto v_ = v + b_idx * Ntok * R * Hv * Dv + hv_idx * Dv;
        auto g_ = g_tok + b_idx * Ntok * Hv;
        auto beta_ = beta + b_idx * Ntok * R * Hv;
        y += b_idx * Ntok * Hv * Dv + hv_idx * Dv;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;

        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        const size_t snap_stride = (size_t)B_tot * Hv * Dv * Dk;
        auto o_snap = state_out + (n * Dv + dv_idx) * Dk;

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          state[i] = static_cast<float>(i_state[n_per_t * dk_idx + i]);
        }

        for (int tok = 0; tok < Ntok; ++tok) {
          float g_val = static_cast<float>(g_[hv_idx]);
          for (int i = 0; i < n_per_t; ++i) {
            state[i] = state[i] * g_val;
          }

          for (int r = 0; r < R; ++r) {
            float kv_mem = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
              auto s_idx = n_per_t * dk_idx + i;
              kv_mem += state[i] * static_cast<float>(k_[s_idx]);
            }
            kv_mem = simd_sum(kv_mem);

            float delta =
                (static_cast<float>(v_[dv_idx]) - kv_mem) *
                static_cast<float>(beta_[hv_idx]);

            for (int i = 0; i < n_per_t; ++i) {
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] + static_cast<float>(k_[s_idx]) * delta;
            }
            k_ += Hk * Dk;
            v_ += Hv * Dv;
            beta_ += Hv;
          }

          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            out += state[i] * static_cast<float>(q_[s_idx]);
          }
          out = simd_sum(out);
          if (thread_index_in_simdgroup == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }

          if (SaveSnaps == 1) {
            for (int i = 0; i < n_per_t; ++i) {
              o_snap[n_per_t * dk_idx + i] = static_cast<StT>(state[i]);
            }
            o_snap += snap_stride;
          }

          q_ += Hk * Dk;
          g_ += Hv;
          y += Hv * Dv;
        }

        if (SaveSnaps == 0) {
          for (int i = 0; i < n_per_t; ++i) {
            o_snap[n_per_t * dk_idx + i] = static_cast<StT>(state[i]);
          }
        }
    """
    return mx.fast.metal_kernel(
        name="omlx_nemochonk_gdp_householder",
        input_names=["q_tok", "k", "v", "g_tok", "beta", "state_in", "Ntok", "B_tot"],
        output_names=["y", "state_out"],
        source=source,
    )


_GDP_HOUSEHOLDER_KERNEL = _make_gdp_householder_kernel()


def gdp_householder_update(
    q_tok: mx.array,
    k: mx.array,
    v: mx.array,
    g_tok: mx.array,
    beta: mx.array,
    state: mx.array,
    num_householder: int,
    save_snaps: bool = False,
) -> Tuple[mx.array, mx.array]:
    B, T, Hk, Dk = q_tok.shape
    Hv, Dv = v.shape[2], v.shape[3]
    out_state_shape = (T, B, Hv, Dv, Dk) if save_snaps else state.shape
    if (
        _GDP_HOUSEHOLDER_KERNEL is not None
        and mx.default_device() == mx.gpu
        and Dk >= 32
        and Dk % 32 == 0
    ):
        return _GDP_HOUSEHOLDER_KERNEL(
            inputs=[q_tok, k, v, g_tok, beta, state, T, B],
            template=[
                ("InT", q_tok.dtype),
                ("StT", state.dtype),
                ("Dk", Dk),
                ("Dv", Dv),
                ("Hk", Hk),
                ("Hv", Hv),
                ("R", num_householder),
                ("SaveSnaps", 1 if save_snaps else 0),
            ],
            grid=(32, Dv, B * Hv),
            threadgroup=(32, 4, 1),
            output_shapes=[(B, T, Hv, Dv), out_state_shape],
            output_dtypes=[q_tok.dtype, state.dtype],
        )

    R = num_householder
    q_zeros = mx.zeros((B, T, R - 1, Hk, Dk), dtype=q_tok.dtype)
    q_exp = mx.concatenate([q_zeros, q_tok[:, :, None, :, :]], axis=2).reshape(
        B, T * R, Hk, Dk
    )
    g_ones = mx.ones((B, T, R - 1, Hv), dtype=g_tok.dtype)
    g_exp = mx.concatenate([g_tok[:, :, None, :], g_ones], axis=2).reshape(
        B, T * R, Hv
    )
    if not save_snaps:
        y_exp, new_state = gated_delta_ops(q_exp, k, v, g_exp, beta, state)
        return y_exp[:, R - 1 :: R, :, :], new_state
    ys = []
    snaps = []
    cur = state
    for ti in range(T):
        s0, s1 = ti * R, (ti + 1) * R
        yi, cur = gated_delta_ops(
            q_exp[:, s0:s1], k[:, s0:s1], v[:, s0:s1], g_exp[:, s0:s1], beta[:, s0:s1], cur
        )
        ys.append(yi[:, -1:, :, :])
        snaps.append(cur)
    return mx.concatenate(ys, axis=1), mx.stack(snaps, axis=0)


class WideResidualConnection(nn.Module):
    def __init__(self, num_residuals: int = 3):
        super().__init__()
        self.read_weight = mx.ones((num_residuals,), dtype=mx.float32) / num_residuals
        self.write_weight = mx.ones((num_residuals,), dtype=mx.float32)
        self.retain_weight = mx.ones((num_residuals,), dtype=mx.float32)

    def read(self, streams: mx.array, norm: nn.RMSNorm) -> mx.array:
        return _wide_read_norm(streams, self.read_weight, norm.weight, norm.eps)

    def write(self, streams: mx.array, update: mx.array) -> mx.array:
        return _wide_write(streams, self.retain_weight, self.write_weight, update)


class GDPAttention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_heads = args.gdp_n_qk_heads
        self.dk = args.gdp_qk_head_dim
        self.dv = args.gdp_v_head_dim
        self.num_householder = args.gdp_num_householder
        self.conv_kernel_size = args.gdp_conv_kernel_size
        self.rms_norm_eps = args.rms_norm_eps
        self.decay_lower_bound = args.gdp_decay_lower_bound

        self.d_q = self.num_heads * self.dk
        self.d_k = self.num_heads * self.dk * self.num_householder
        self.d_v = self.num_heads * self.dv * self.num_householder
        self.conv_dim = self.d_q + self.d_k + self.d_v
        self.v_inner = self.num_heads * self.dv

        self.q_proj = nn.Linear(args.hidden_size, self.d_q, bias=False)
        self.k_proj = nn.Linear(args.hidden_size, self.d_k, bias=False)
        self.v_proj = nn.Linear(args.hidden_size, self.d_v, bias=False)
        self.o_gate = nn.Linear(args.hidden_size, self.v_inner, bias=False)
        self.o_proj = nn.Linear(self.v_inner, args.hidden_size, bias=False)
        self.decay_proj = nn.Linear(args.hidden_size, self.num_heads, bias=False)
        self.beta_proj = nn.Linear(
            args.hidden_size, self.num_heads * self.num_householder, bias=False
        )

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.A_log = mx.zeros((self.num_heads,), dtype=mx.float32)
        self.dt_bias = mx.zeros((self.num_heads,), dtype=mx.float32)
        self.o_norm = mx.ones((self.v_inner,), dtype=mx.bfloat16)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        record_snapshots: bool = False,
    ) -> mx.array:
        B, T, _ = x.shape
        H, Dk, Dv, R = self.num_heads, self.dk, self.dv, self.num_householder

        qkv = mx.concatenate([self.q_proj(x), self.k_proj(x), self.v_proj(x)], axis=-1)

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (B, self.conv_kernel_size - 1, self.conv_dim), dtype=qkv.dtype
            )

        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        conv_in = mx.concatenate([conv_state, qkv], axis=1)
        save_snaps = bool(cache is not None and record_snapshots and T > 1)
        if cache is not None:
            if save_snaps:
                k_prev = self.conv_kernel_size - 1
                cache._mtp_conv_snaps = [
                    conv_in[:, i + 1 : i + 1 + k_prev, :] for i in range(T)
                ]
            else:
                cache._mtp_conv_snaps = None
            cache[0] = conv_in[:, -(self.conv_kernel_size - 1) :, :]

        mixed = nn.silu(self.conv1d(conv_in))

        q_raw = mixed[..., : self.d_q].reshape(B, T, 1, H, Dk)
        k_raw = mixed[..., self.d_q : self.d_q + self.d_k].reshape(B, T, R, H, Dk)
        v_raw = mixed[..., self.d_q + self.d_k :].reshape(B, T, R, H, Dv)

        q_norm, k_norm = normalize_qk(q_raw, k_raw, inv_scale=Dk**-0.5, eps=1e-6)
        q_tok = q_norm.reshape(B, T, H, Dk)
        k_exp = k_norm.reshape(B, T * R, H, Dk)
        v_exp = v_raw.reshape(B, T * R, H, Dv)

        g_tok = compute_g(self.A_log, self.decay_proj(x), self.dt_bias)
        if self.decay_lower_bound is not None:
            g_tok = mx.clip(g_tok, math.exp(self.decay_lower_bound), 1.0)
        beta_exp = mx.sigmoid(self.beta_proj(x).astype(mx.float32)).reshape(
            B, T * R, H
        )

        state = cache[1] if cache is not None and cache[1] is not None else None
        if state is None:
            state = mx.zeros((B, H, Dv, Dk), dtype=mx.float32)

        y_tok, s_out = gdp_householder_update(
            q_tok,
            k_exp,
            v_exp,
            g_tok.astype(q_tok.dtype),
            beta_exp.astype(q_tok.dtype),
            state,
            R,
            save_snaps=save_snaps,
        )
        if cache is not None:
            if save_snaps:
                cache._mtp_ssm_snaps = s_out
                cache[1] = s_out[-1]
            else:
                cache._mtp_ssm_snaps = None
                cache[1] = s_out

        y = _gdp_gate_norm(
            y_tok.reshape(B, T, self.v_inner),
            self.o_gate(x),
            self.o_norm,
            H,
            Dv,
            self.rms_norm_eps,
        )
        return self.o_proj(y)


class LightningIndexer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        n_heads: int,
        head_dim: int,
        topk: int,
        norm_eps: float,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.topk = topk
        self.weight_scale = (self.head_dim * self.n_heads) ** -0.5

        self.q_input_norm = nn.LayerNorm(hidden_size, eps=norm_eps)
        self.wq_b = nn.Linear(hidden_size, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=norm_eps)
        self.weights_proj = nn.Linear(hidden_size, self.n_heads, bias=False)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[Any],
        cache: Optional[Any] = None,
    ) -> Optional[mx.array]:
        B, T, _ = x.shape
        k = self.k_norm(self.wk(x)).reshape(B, 1, T, self.head_dim)
        if cache is not None:
            k, _ = cache.update_and_fetch(k, k)
            cache.values = mx.zeros_like(cache.keys)
        if k.shape[2] <= self.topk:
            return None

        q = self.wq_b(self.q_input_norm(x)).reshape(B, T, self.n_heads, self.head_dim)
        q = q.swapaxes(1, 2)
        scores = q.astype(mx.float32) @ k.astype(mx.float32).swapaxes(-1, -2)
        weights = (
            self.weights_proj(x).astype(mx.float32) * self.weight_scale
        ).swapaxes(-1, -2)[..., None]
        if T > 1 and _mlx_head_sum is not None:
            scores = _mlx_head_sum(scores, weights)
        else:
            scores = (mx.maximum(scores, 0) * weights).sum(axis=1, keepdims=True)
        if isinstance(mask, mx.array):
            if mask.dtype == mx.bool_:
                scores = mx.where(mask, scores, -float("inf"))
            else:
                scores = scores + mask
        return mx.argpartition(scores, kth=-self.topk, axis=-1)[..., -self.topk :]


class DSAAttention(nn.Module):
    def __init__(
        self,
        args: ModelArgs,
        topk: Optional[int] = None,
        idx_heads: Optional[int] = None,
        idx_head_dim: Optional[int] = None,
        idx_norm_eps: Optional[float] = None,
    ):
        super().__init__()
        self.num_heads = args.num_attention_heads
        self.num_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(
            args.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            args.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            args.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, args.hidden_size, bias=False
        )
        self.indexer = LightningIndexer(
            args.hidden_size,
            args.dsa_n_heads if idx_heads is None else idx_heads,
            args.dsa_head_dim if idx_head_dim is None else idx_head_dim,
            args.dsa_topk if topk is None else topk,
            args.dsa_norm_eps if idx_norm_eps is None else idx_norm_eps,
        )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, T, _ = x.shape
        kv_cache = cache[0] if cache is not None else None
        idx_cache = cache[1] if cache is not None else None

        q = self.q_proj(x).reshape(B, T, self.num_heads, self.head_dim).swapaxes(1, 2)
        k = self.k_proj(x).reshape(B, T, self.num_kv_heads, self.head_dim).swapaxes(1, 2)
        v = self.v_proj(x).reshape(B, T, self.num_kv_heads, self.head_dim).swapaxes(1, 2)

        if kv_cache is not None:
            k, v = kv_cache.update_and_fetch(k, v)

        topk_indices = self.indexer(x, mask=mask, cache=idx_cache)
        if topk_indices is None:
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=mask
            )
        elif T == 1:
            idx = topk_indices[:, :, 0, :]
            k_sel = mx.take_along_axis(k, idx[..., None], axis=2)
            v_sel = mx.take_along_axis(v, idx[..., None], axis=2)
            out = mx.fast.scaled_dot_product_attention(
                q, k_sel, v_sel, scale=self.scale, mask=None
            )
        else:
            S = k.shape[2]
            sel_mask = mx.full((B, 1, T, S), -float("inf"), dtype=q.dtype)
            sel_mask = mx.put_along_axis(
                sel_mask,
                topk_indices,
                mx.zeros(topk_indices.shape, dtype=q.dtype),
                axis=-1,
            )
            if isinstance(mask, mx.array):
                if mask.dtype == mx.bool_:
                    sel_mask = mx.where(mask, sel_mask, -float("inf"))
                else:
                    sel_mask = sel_mask + mask.astype(q.dtype)
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=sel_mask
            )

        out = out.swapaxes(1, 2).reshape(B, T, self.num_heads * self.head_dim)
        return self.o_proj(out)


class DenseFFN(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.clamp_limit = args.squared_relu_tanh_clamp_scale
        self.w1 = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.w2 = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(clamped_squared_relu(self.w1(x), self.clamp_limit))


class SharedFFN(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.clamp_limit = args.squared_relu_tanh_clamp_scale
        self.w1 = nn.Linear(args.hidden_size, args.moe_expert_hidden_dim, bias=False)
        self.w2 = nn.Linear(args.moe_expert_hidden_dim, args.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(clamped_squared_relu(self.w1(x), self.clamp_limit))


class SwitchSquaredReluMLP(nn.Module):
    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        clamp_limit: float = 16.0,
    ):
        super().__init__()
        self.clamp_limit = clamp_limit
        self.w1 = SwitchLinear(input_dims, hidden_dims, num_experts, bias=False)
        self.w2 = SwitchLinear(hidden_dims, input_dims, num_experts, bias=False)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))
        do_sort = indices.size >= 64
        idx = indices
        inv_order = None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        x = self.w1(x, idx, sorted_indices=do_sort)
        x = clamped_squared_relu(x, self.clamp_limit)
        x = self.w2(x, idx, sorted_indices=do_sort)
        if do_sort:
            x = _scatter_unsort(x, inv_order, indices.shape)
        return x.squeeze(-2)


@partial(mx.compile, shapeless=True)
def _router_probs_sel(
    logits: mx.array, router_biases: mx.array, bias_on_logits: bool
):
    lf = logits.astype(mx.float32)
    probs = mx.sigmoid(lf)
    sel = (lf if bias_on_logits else probs) + router_biases
    return probs, sel


@partial(mx.compile, shapeless=True)
def _router_norm_scale(
    scores: mx.array, routed_scale: float, norm_weights: bool, ref: mx.array
):
    if norm_weights:
        scores = scores / (mx.sum(scores, axis=-1, keepdims=True) + 1e-20)
    return (scores * routed_scale).astype(ref.dtype)


class LatentMoE(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_experts = args.moe_num_experts
        self.top_k = args.moe_num_experts_per_tok
        self.routed_scale = args.moe_routed_scale
        self.norm_weights = args.moe_renorm_strategy == "NORMALIZED_SIGMOID"
        self.bias_on_logits = args.moe_router_bias_space == "logit"

        self.gate = nn.Linear(args.hidden_size, self.num_experts, bias=False)
        self.router_biases = mx.zeros((self.num_experts,), dtype=mx.float32)

        self.routed_expert_down_proj = nn.Linear(
            args.hidden_size, args.moe_expert_latent_dim, bias=False
        )
        self.routed_expert_up_proj = nn.Linear(
            args.moe_expert_latent_dim, args.hidden_size, bias=False
        )
        self.routed_expert_norm = nn.RMSNorm(
            args.moe_expert_latent_dim, eps=args.rms_norm_eps
        )
        self.switch_mlp = SwitchSquaredReluMLP(
            args.moe_expert_latent_dim,
            args.moe_expert_hidden_dim,
            self.num_experts,
            clamp_limit=args.squared_relu_tanh_clamp_scale,
        )
        self.shared_experts = SharedFFN(args)

    def __call__(self, x_shared: mx.array, x_shortcut: mx.array) -> mx.array:
        shared_out = self.shared_experts(x_shared)

        logits = self.gate(x_shortcut)
        probs, sel = _router_probs_sel(logits, self.router_biases, self.bias_on_logits)
        inds = mx.argpartition(-sel, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
        scores = _router_norm_scale(
            mx.take_along_axis(probs, inds, axis=-1),
            self.routed_scale,
            self.norm_weights,
            x_shortcut,
        )

        latent = self.routed_expert_down_proj(x_shortcut)
        routed_lat = self.switch_mlp(latent, inds)
        routed_lat = (routed_lat * scores[..., None]).sum(axis=-2)
        routed_lat = self.routed_expert_norm(routed_lat)
        return shared_out + self.routed_expert_up_proj(routed_lat)


class NemoChonkDecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, block_spec: str):
        super().__init__()
        self.block_spec = block_spec
        self.is_linear = "M" in block_spec
        self.has_dense = "-" in block_spec
        self.has_moe = "E" in block_spec

        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.attn_conn = WideResidualConnection(args.num_residuals)
        if self.is_linear:
            self.linear_attn = GDPAttention(args)
        else:
            self.self_attn = DSAAttention(args)

        if self.has_dense or self.has_moe:
            self.post_attention_layernorm = nn.RMSNorm(
                args.hidden_size, eps=args.rms_norm_eps
            )
            self.ffn_conn = WideResidualConnection(args.num_residuals)
        if self.has_dense:
            self.mlp = DenseFFN(args)
        if self.has_moe:
            self.shortcut_read_weight = (
                mx.ones((args.num_residuals,), dtype=mx.float32) / args.num_residuals
            )
            self.shortcut_pre_norm = nn.RMSNorm(
                args.hidden_size, eps=args.rms_norm_eps
            )
            self.mlp = LatentMoE(args)

    def __call__(
        self,
        streams: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
        record_snapshots: bool = False,
    ) -> mx.array:
        cur = self.attn_conn.read(streams, self.input_layernorm)
        shortcut = None
        if self.has_moe:
            shortcut = _wide_read_norm(
                streams,
                self.shortcut_read_weight,
                self.shortcut_pre_norm.weight,
                self.shortcut_pre_norm.eps,
            )

        if self.is_linear:
            attn_out = self.linear_attn(
                cur, mask=mask, cache=cache, record_snapshots=record_snapshots
            )
        else:
            attn_out = self.self_attn(cur, mask=mask, cache=cache)
        streams = self.attn_conn.write(streams, attn_out)

        if self.has_moe:
            ffn_in = self.ffn_conn.read(streams, self.post_attention_layernorm)
            streams = self.ffn_conn.write(streams, self.mlp(ffn_in, shortcut))
        elif self.has_dense:
            ffn_in = self.ffn_conn.read(streams, self.post_attention_layernorm)
            streams = self.ffn_conn.write(streams, self.mlp(ffn_in))

        return streams


class NemoChonkModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.vocab_size = args.vocab_size
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [NemoChonkDecoderLayer(args, spec) for spec in args.blocks]
        self.head_read_weight = (
            mx.ones((args.num_residuals,), dtype=mx.float32) / args.num_residuals
        )
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

        self.fa_idx = next(
            (i for i, layer in enumerate(self.layers) if not layer.is_linear), None
        )
        self.ssm_idx = next(
            (i for i, layer in enumerate(self.layers) if layer.is_linear), None
        )

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
        record_snapshots: bool = False,
    ) -> mx.array:
        h = self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)

        fa_cache = (
            cache[self.fa_idx][0]
            if self.fa_idx is not None and cache[self.fa_idx] is not None
            else None
        )
        fa_mask = create_attention_mask(h, fa_cache, return_array=True)
        ssm_mask = (
            create_ssm_mask(h, cache[self.ssm_idx])
            if self.ssm_idx is not None
            else None
        )

        streams = mx.broadcast_to(
            h[:, :, None, :],
            (h.shape[0], h.shape[1], self.args.num_residuals, self.args.hidden_size),
        )
        for layer, c in zip(self.layers, cache):
            mask = ssm_mask if layer.is_linear else fa_mask
            streams = layer(
                streams, mask=mask, cache=c, record_snapshots=record_snapshots
            )

        hw = self.head_read_weight.astype(streams.dtype)[None, None, :, None]
        return self.norm(mx.sum(streams * hw, axis=2))


def _reorder_gdp_updates(w: mx.array, n_heads: int, n_householder: int) -> mx.array:
    in_dim = w.shape[1]
    return (
        w.reshape(n_heads, n_householder, -1, in_dim)
        .transpose(1, 0, 2, 3)
        .reshape(w.shape)
    )


def _sigmoid_f32(x: mx.array) -> mx.array:
    return mx.sigmoid(x.astype(mx.float32))


class Model(nn.Module):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = NemoChonkModel(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
    ) -> mx.array:
        out = self.model(inputs, cache=cache)
        return self.lm_head(out)

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        filtered = {
            k: v
            for k, v in weights.items()
            if not k.startswith(
                (
                    "vision_encoder.",
                    "patch_merger.",
                    "pre_mm_projector_norm.",
                    "vision_language_adapter.",
                    "mtp.",
                    "mtp_",
                )
            )
            and not k.endswith(".qscale_weight")
        }
        if "model.embed_tokens.weight" in filtered:
            return filtered

        args = self.args
        n_heads_gdp = args.gdp_n_qk_heads
        n_hh = args.gdp_num_householder
        num_experts = args.moe_num_experts
        max_forget = args.max_forget

        raw_to_block = []
        pos = 0
        for blk in args.blocks:
            if len(blk) == 1:
                raw_to_block.append((pos, None))
                pos += 1
            elif blk[1] == "-":
                raw_to_block.append((pos, pos + 1))
                pos += 2
            else:
                raw_to_block.append((pos, pos))
                pos += 2

        out: Dict[str, mx.array] = {}
        if "tok_embeddings.weight" in filtered:
            out["model.embed_tokens.weight"] = filtered["tok_embeddings.weight"]
        if "wide_residual_readout.read_logit" in filtered:
            out["model.head_read_weight"] = _sigmoid_f32(
                filtered["wide_residual_readout.read_logit"]
            )
        if "norm.weight" in filtered:
            out["model.norm.weight"] = filtered["norm.weight"]
        if "output.weight" in filtered:
            out["lm_head.weight"] = filtered["output.weight"]

        def _map_wide_conn(src_pref: str, dst_pref: str):
            if f"{src_pref}.reader.read_logit" in filtered:
                out[f"{dst_pref}.read_weight"] = _sigmoid_f32(
                    filtered[f"{src_pref}.reader.read_logit"]
                )
            if f"{src_pref}.writer.write_logit" in filtered:
                out[f"{dst_pref}.write_weight"] = 2.0 * _sigmoid_f32(
                    filtered[f"{src_pref}.writer.write_logit"]
                )
            if f"{src_pref}.writer.discount.retention_logit" in filtered:
                ret = filtered[f"{src_pref}.writer.discount.retention_logit"]
                out[f"{dst_pref}.retain_weight"] = 1.0 - max_forget * _sigmoid_f32(-ret)

        for bid, (blk, (attn_raw, ffn_raw)) in enumerate(
            zip(args.blocks, raw_to_block)
        ):
            ap = f"layers.{attn_raw}"
            bp = f"model.layers.{bid}"

            if f"{ap}.attention_norm.weight" in filtered:
                out[f"{bp}.input_layernorm.weight"] = filtered[
                    f"{ap}.attention_norm.weight"
                ]
            _map_wide_conn(f"{ap}.attention_connection", f"{bp}.attn_conn")

            if "M" in blk:
                sp = f"{ap}.attention"
                dp = f"{bp}.linear_attn"
                if f"{sp}.wq.weight" in filtered:
                    out[f"{dp}.q_proj.weight"] = filtered[f"{sp}.wq.weight"]
                    out[f"{dp}.k_proj.weight"] = _reorder_gdp_updates(
                        filtered[f"{sp}.wk.weight"], n_heads_gdp, n_hh
                    )
                    out[f"{dp}.v_proj.weight"] = _reorder_gdp_updates(
                        filtered[f"{sp}.wv.weight"], n_heads_gdp, n_hh
                    )
                    out[f"{dp}.beta_proj.weight"] = _reorder_gdp_updates(
                        filtered[f"{sp}.w_beta.weight"], n_heads_gdp, n_hh
                    )
                    out[f"{dp}.decay_proj.weight"] = filtered[f"{sp}.w_decay.weight"]
                    out[f"{dp}.o_gate.weight"] = filtered[f"{sp}.wo_gate.weight"]
                    out[f"{dp}.o_proj.weight"] = filtered[f"{sp}.wo.weight"]
                    qc = filtered[f"{sp}.q_conv1d.weight"]
                    kc = _reorder_gdp_updates(
                        filtered[f"{sp}.k_conv1d.weight"], n_heads_gdp, n_hh
                    )
                    vc = _reorder_gdp_updates(
                        filtered[f"{sp}.v_conv1d.weight"], n_heads_gdp, n_hh
                    )
                    out[f"{dp}.conv1d.weight"] = mx.concatenate([qc, kc, vc], axis=0)[
                        ..., None
                    ]
                    out[f"{dp}.A_log"] = filtered[f"{sp}.decay.A_log"].astype(
                        mx.float32
                    )
                    out[f"{dp}.dt_bias"] = filtered[f"{sp}.decay.dt_bias"].astype(
                        mx.float32
                    )
                    out[f"{dp}.o_norm"] = filtered[f"{sp}.o_norm.weight"]
            else:
                sp = f"{ap}.attention"
                dp = f"{bp}.self_attn"
                for src_n, dst_n in (
                    ("wq", "q_proj"),
                    ("wk", "k_proj"),
                    ("wv", "v_proj"),
                    ("wo", "o_proj"),
                ):
                    if f"{sp}.{src_n}.weight" in filtered:
                        out[f"{dp}.{dst_n}.weight"] = filtered[f"{sp}.{src_n}.weight"]
                for sub in (
                    "q_input_norm.weight",
                    "q_input_norm.bias",
                    "k_norm.weight",
                    "k_norm.bias",
                    "wq_b.weight",
                    "wk.weight",
                    "weights_proj.weight",
                ):
                    if f"{sp}.indexer.{sub}" in filtered:
                        out[f"{dp}.indexer.{sub}"] = filtered[f"{sp}.indexer.{sub}"]

            if ffn_raw is None:
                continue
            fp = f"layers.{ffn_raw}"
            if f"{fp}.ffn_norm.weight" in filtered:
                out[f"{bp}.post_attention_layernorm.weight"] = filtered[
                    f"{fp}.ffn_norm.weight"
                ]
            _map_wide_conn(f"{fp}.ffn_connection", f"{bp}.ffn_conn")

            if "-" in blk:
                for p in ("w1", "w2"):
                    if f"{fp}.ffn.ffn.{p}.weight" in filtered:
                        out[f"{bp}.mlp.{p}.weight"] = filtered[
                            f"{fp}.ffn.ffn.{p}.weight"
                        ]
            elif "E" in blk:
                if f"{fp}.shortcut_moe_reader.read_logit" in filtered:
                    out[f"{bp}.shortcut_read_weight"] = _sigmoid_f32(
                        filtered[f"{fp}.shortcut_moe_reader.read_logit"]
                    )
                if f"{fp}.shortcut_moe_pre_norm.weight" in filtered:
                    out[f"{bp}.shortcut_pre_norm.weight"] = filtered[
                        f"{fp}.shortcut_moe_pre_norm.weight"
                    ]
                if f"{fp}.gate.weight" in filtered:
                    out[f"{bp}.mlp.gate.weight"] = filtered[f"{fp}.gate.weight"]
                if f"{fp}.router_biases" in filtered:
                    out[f"{bp}.mlp.router_biases"] = filtered[
                        f"{fp}.router_biases"
                    ].astype(mx.float32)
                for name in (
                    "routed_expert_down_proj.weight",
                    "routed_expert_up_proj.weight",
                    "routed_expert_norm.weight",
                ):
                    if f"{fp}.{name}" in filtered:
                        out[f"{bp}.mlp.{name}"] = filtered[f"{fp}.{name}"]
                for p in ("w1", "w2"):
                    if f"{fp}.shared_experts.{p}.weight" in filtered:
                        out[f"{bp}.mlp.shared_experts.{p}.weight"] = filtered[
                            f"{fp}.shared_experts.{p}.weight"
                        ]
                    if f"{fp}.experts.0.{p}.weight" in filtered:
                        w0 = filtered[f"{fp}.experts.0.{p}.weight"]
                        if (
                            w0.dtype == mx.uint8
                            and f"{fp}.experts.0.{p}.weight_scale" in filtered
                        ):
                            ws = [
                                filtered[f"{fp}.experts.{e}.{p}.weight"].view(mx.uint32)
                                for e in range(num_experts)
                            ]
                            ss = [
                                filtered[f"{fp}.experts.{e}.{p}.weight_scale"]
                                for e in range(num_experts)
                            ]
                            out[f"{bp}.mlp.switch_mlp.{p}.weight"] = mx.stack(
                                ws, axis=0
                            )
                            out[f"{bp}.mlp.switch_mlp.{p}.scales"] = mx.stack(
                                ss, axis=0
                            )
                        else:
                            ws = [
                                filtered[f"{fp}.experts.{e}.{p}.weight"]
                                for e in range(num_experts)
                            ]
                            out[f"{bp}.mlp.switch_mlp.{p}.weight"] = mx.stack(
                                ws, axis=0
                            )

        return out

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [
            ArraysCache(size=2) if layer.is_linear else CacheList(KVCache(), KVCache())
            for layer in self.layers
        ]
