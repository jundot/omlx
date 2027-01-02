# SPDX-License-Identifier: Apache-2.0
"""Ling 3.3 Flash prefill forward of one layer, for one sequence.

The layers share GLM-5.3's linear attention, indexer, experts and their
kernels. Every op keeps the dtype MLX type promotion gives it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx

from ..glm5_next import kernels
from ..glm5_next import model as glm5_next
from ..glm5_next.model import KdaState, Mlp, Projection, RMSNorm


@dataclass(frozen=True)
class Config:
    hidden: int
    norm_eps: float
    kda_heads: int
    kda_dim: int
    kda_kernel: int
    kda_lower_bound: float
    heads: int
    q_dim: int
    kv_rank: int
    rotary_dim: int
    rotary_base: float
    index_heads: int
    index_dim: int
    index_topk: int
    index_kpool: int
    index_tail: bool
    top_k: int
    norm_topk_prob: bool
    routed_scale: float
    groups: int
    top_groups: int
    swiglu_limit: float | None

    @classmethod
    def from_dict(cls, text: dict[str, Any]) -> Config:
        return cls(
            hidden=text["hidden_size"],
            norm_eps=text["rms_norm_eps"],
            kda_heads=text["num_attention_heads"],
            kda_dim=text["head_dim"],
            kda_kernel=text["short_conv_kernel_size"],
            kda_lower_bound=text["kda_lower_bound"],
            heads=text["num_attention_heads"],
            q_dim=text["qk_nope_head_dim"],
            kv_rank=text["kv_lora_rank"],
            rotary_dim=text["qk_rope_head_dim"],
            rotary_base=text["rope_theta"],
            index_heads=text["index_n_heads"],
            index_dim=text["index_head_dim"],
            index_topk=text["index_topk"],
            index_kpool=text["index_compress_ratio"],
            index_tail=True,
            top_k=text["num_experts_per_tok"],
            norm_topk_prob=text["norm_topk_prob"],
            routed_scale=text["routed_scaling_factor"],
            groups=text["n_group"],
            top_groups=text["topk_group"],
            swiglu_limit=None,
        )


class Moe(glm5_next.Moe):
    joins_affine_banks = True

    def __init__(self, weights: dict[str, mx.array], quant, config: Config):
        gate = {
            "mlp.gate.weight": weights["mlp.gate.gate_proj.weight"],
            "mlp.gate.e_score_correction_bias": weights["mlp.gate.expert_bias"],
        }
        super().__init__({**weights, **gate}, "mlp", quant, config)
        self.groups, self.top_groups = config.groups, config.top_groups

    def eligible(self, ranks: mx.array) -> mx.array:
        spare = self.groups - self.top_groups
        groups = mx.unflatten(ranks, -1, (self.groups, -1))
        best = mx.topk(groups, 2, axis=-1).sum(axis=-1, keepdims=True)
        worst = mx.argpartition(best, kth=spare - 1, axis=-2)[..., :spare, :]
        groups = mx.put_along_axis(groups, worst, mx.array(-mx.inf), axis=-2)
        return groups.flatten(-2, -1)


class Kda(glm5_next.Kda):
    def __init__(self, weights: dict[str, mx.array], quant, config: Config):
        self.heads, self.dim = config.kda_heads, config.kda_dim
        self.kernel, self.norm_eps = config.kda_kernel, config.norm_eps
        self.lower_bound = config.kda_lower_bound
        self.gate_dim = self.heads * self.dim
        names = [f"attention.{name}_proj" for name in "qkvfgb"]
        self.in_proj = Projection.load(weights, names, quant)
        self.o_proj = Projection.load(weights, "attention.o_proj", quant)
        taps = [weights[f"attention.{name}_conv1d.weight"] for name in "qkv"]
        self.conv = mx.concatenate(taps).reshape(-1, self.kernel, 1)
        self.a_log = weights["attention.A_log"].astype(mx.float32)
        self.dt_bias = weights["attention.dt_bias"].astype(mx.float32)
        self.o_norm = weights["attention.o_norm.weight"]

    def parameters(self) -> list[mx.array]:
        linears = [*self.in_proj.parameters(), *self.o_proj.parameters()]
        return [*linears, self.conv, self.a_log, self.dt_bias, self.o_norm]

    def __call__(self, x: mx.array, state: KdaState) -> mx.array:
        batch, length, _ = x.shape
        heads, dim, size = self.heads, self.dim, self.gate_dim
        proj = self.in_proj(x)
        decay, gate, beta = mx.split(proj[..., 3 * size :], [size, 2 * size], axis=-1)
        if state.rec is None:
            state.conv = mx.zeros((batch, self.kernel, 3 * size), dtype=proj.dtype)
            state.rec = mx.zeros((batch, heads, dim, dim), dtype=mx.float32)
        past = state.conv[:, 1:]
        fused = kernels.kda_prework(self, proj, past)
        q, k, v, _ = self.prework(proj, past) if fused is None else fused
        rows = mx.concatenate([state.conv, proj[:, -self.kernel :, : 3 * size]], axis=1)
        state.conv = mx.contiguous(rows[:, -self.kernel :])
        out, state.rec = mx.fast.gated_delta_update(
            q,
            k,
            v,
            self.gate_decay(decay.reshape(batch, length, heads, dim)),
            mx.sigmoid(beta.astype(mx.float32)),
            initial_state=state.rec,
        )
        gate = gate.reshape(batch, length, heads, dim)
        fused = kernels.kda_norm_gate(self, out, gate)
        if fused is None:
            fused = self.norm_gate(out, gate)
        return self.o_proj(fused.reshape(batch, length, -1))

    def state_arrays(self, layer: int, state: KdaState) -> dict[str, mx.array]:
        taps = mx.split(state.conv.swapaxes(1, 2), 3, axis=1)
        slots = [state.rec.swapaxes(-1, -2), *taps]
        return {f"{layer}.{slot}": mx.contiguous(a) for slot, a in enumerate(slots)}

    def load_state(self, state: KdaState, slots: dict[str, mx.array]) -> None:
        taps = mx.concatenate([slots[slot] for slot in "123"], axis=1)
        state.conv = mx.contiguous(taps.swapaxes(1, 2))
        state.rec = mx.contiguous(slots["0"].swapaxes(-1, -2))


@dataclass
class SparseState:
    kv: mx.array | None = None
    pool: mx.array | None = None
    tail: mx.array | None = None
    appended: tuple[mx.array, mx.array] | None = None


class SparseAttention(glm5_next.SparseAttention):
    score_dtype = mx.float32
    weight_scale = 1.0

    def __init__(self, weights: dict[str, mx.array], quant, config: Config):
        self.config, self.rotary_dim = config, config.rotary_dim

        def load(name: str) -> Projection:
            return Projection.load(weights, f"attention.{name}", quant)

        self.q_a, self.q_b = load("q_a_proj"), load("q_b_proj")
        self.kv_a, self.g_proj = load("kv_a_proj_with_mqa"), load("g_proj")
        self.o_proj = load("dense")
        self.q_norm = RMSNorm(weights, "attention.q_a_layernorm", config.norm_eps)
        self.kv_norm = RMSNorm(weights, "attention.kv_a_layernorm", config.norm_eps)
        self.w_kc, self.w_vc = weights["attention.w_kc"], weights["attention.w_vc"]
        self.wq_b = load("indexer.wq_b")
        self.wk = load("indexer.wk")
        self.wk_gate = load("indexer.wk_gate")
        self.weights_proj = load("indexer.weights_proj")
        index = "attention.indexer"
        self.k_norm = (
            weights[f"{index}.k_norm.weight"],
            weights[f"{index}.k_norm.bias"],
        )
        self.ape = weights[f"{index}.wk_gate_ape"].astype(mx.float32)
        self.scale = (config.q_dim + self.rotary_dim) ** -0.5

    def parameters(self) -> list[mx.array]:
        linears = (self.q_a, self.q_b, self.kv_a, self.g_proj, self.o_proj)
        linears += (self.wq_b, self.wk, self.wk_gate, self.weights_proj)
        return [
            *[a for linear in linears for a in linear.parameters()],
            *self.q_norm.parameters(),
            *self.kv_norm.parameters(),
            self.w_kc,
            self.w_vc,
            *self.k_norm,
            self.ape,
        ]

    def new_state(self) -> SparseState:
        return SparseState()

    def _rope(self, x: mx.array, position: int) -> mx.array:
        return mx.fast.rope(
            x,
            self.rotary_dim,
            traditional=True,
            base=self.config.rotary_base,
            scale=1.0,
            offset=position,
        )

    def _angles(self, position: int, rows: int) -> tuple[mx.array, mx.array]:
        half = mx.arange(0, self.rotary_dim, 2, dtype=mx.float32) / self.rotary_dim
        angles = mx.arange(position, position + rows)[:, None] * (
            self.config.rotary_base**-half
        )
        return mx.cos(angles), mx.sin(angles)

    def _rotate(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        a, b = x[..., : self.rotary_dim : 2], x[..., 1 : self.rotary_dim : 2]
        turned = mx.stack([a * cos - b * sin, a * sin + b * cos], axis=-1)
        turned = turned.flatten(-2, -1).astype(x.dtype)
        return mx.concatenate([turned, x[..., self.rotary_dim :]], axis=-1)

    def index_queries(self, qr: mx.array, position: int) -> mx.array:
        cos, sin = self._angles(position, qr.shape[0])
        queries = super().index_queries(qr, position)
        return self._rotate(queries, cos[:, None], sin[:, None])

    def _features(self, x: mx.array, position: int) -> mx.array:
        cos, sin = self._angles(position, x.shape[1])
        angles = mx.concatenate([cos, sin], axis=-1).astype(x.dtype)[None]
        return mx.concatenate([angles, self.wk(x), self.wk_gate(x)], axis=-1)

    def _pool_blocks(self, state: SparseState, features: mx.array) -> None:
        if state.tail is not None:
            features = mx.concatenate([state.tail, features], axis=1)
        ratio, half = self.config.index_kpool, self.rotary_dim // 2
        batch, rows, width = features.shape
        usable = rows // ratio * ratio
        state.tail = mx.contiguous(features[:, usable:])
        blocks = features[:, :usable].reshape(batch, -1, ratio, width)
        cos, sin, raw, gate = mx.split(
            blocks, [half, 2 * half, 2 * half + self.config.index_dim], axis=-1
        )
        shares = mx.softmax(gate.astype(mx.float32) + self.ape, axis=2)
        pooled = (raw.astype(mx.float32) * shares).sum(axis=2).astype(raw.dtype)
        keys = glm5_next.layer_norm(pooled, *self.k_norm)
        keys = self._rotate(keys, cos[:, :, 0], sin[:, :, 0])
        pools = [keys] if state.pool is None else [state.pool, keys]
        state.pool = mx.concatenate(pools, axis=1)

    def _tokens(self, x, qr, state: SparseState, past: int) -> mx.array:
        config, rows = self.config, x.shape[1]
        if state.pool.shape[1] * config.index_kpool > config.index_topk:
            return self._select(x, qr, state, 0, past)
        seen = mx.arange(config.index_topk + config.index_kpool - 1)
        ends = mx.arange(past, past + rows)[:, None]
        return mx.where(seen <= ends, seen, -1).astype(mx.int32)

    def __call__(self, x: mx.array, state: SparseState) -> mx.array:
        config = self.config
        batch, length, _ = x.shape
        past = 0 if state.kv is None else state.kv.shape[2]
        qr = self.q_norm(self.q_a(x))
        q = self.q_b(qr).reshape(batch, length, config.heads, -1).swapaxes(1, 2)
        content, rotary = mx.split(q, [config.q_dim], axis=-1)
        q = mx.concatenate([content @ self.w_kc, self._rope(rotary, past)], axis=-1)
        latent, rotary = mx.split(self.kv_a(x)[:, None], [config.kv_rank], axis=-1)
        key = [self.kv_norm(latent), self._rope(rotary, past)]
        key, features = mx.concatenate(key, axis=-1), self._features(x, past)
        state.appended = key, features[:, None]
        keys = [key] if state.kv is None else [state.kv, key]
        state.kv = mx.concatenate(keys, axis=2)
        self._pool_blocks(state, features)
        tokens = self._tokens(x, qr, state, past)
        out = kernels.sparse_attention(q, state.kv, tokens, self.scale)
        if out is None:
            out = self.attend_reference(q, state.kv, tokens)
        gate = mx.sigmoid(self.g_proj(x).astype(mx.float32)).astype(out.dtype)
        out = (out @ self.w_vc) * gate.swapaxes(1, 2)[..., None]
        return self.o_proj(out.swapaxes(1, 2).reshape(batch, length, -1))

    def state_arrays(self, layer: int, state: SparseState) -> dict[str, mx.array]:
        key, features = state.appended
        return {f"{layer}.k": key, f"{layer}.v": features}

    def load_state(self, state: SparseState, slots: dict[str, mx.array]) -> None:
        state.kv, state.tail = slots["k"], slots["v"][:, 0]


class Layer:
    def __init__(self, weights: dict[str, mx.array], quant, config: Config):
        self.linear = "attention.A_log" in weights
        self.attn = (Kda if self.linear else SparseAttention)(weights, quant, config)
        if "mlp.gate.gate_proj.weight" in weights:
            self.mlp = Moe(weights, quant, config)
        else:
            self.mlp = Mlp(weights, "mlp", quant, None)
        self.attn_norm = RMSNorm(weights, "input_layernorm", config.norm_eps)
        self.ffn_norm = RMSNorm(weights, "post_attention_layernorm", config.norm_eps)

    def parameters(self) -> list[mx.array]:
        return [
            *self.attn.parameters(),
            *self.mlp.parameters(),
            *self.attn_norm.parameters(),
            *self.ffn_norm.parameters(),
        ]

    def __call__(self, h: mx.array, state: Any) -> mx.array:
        h = h + self.attn(self.attn_norm(h), state)
        return h + self.mlp(self.ffn_norm(h))
