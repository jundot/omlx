# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5 / NemoChonk prefill blocks, batch one and text only.

Each block follows the oMLX implementation in ``omlx/patches/mistral_large5``
op by op and in the same dtypes. The routed experts stay in their checkpoint
packing (native MXFP4 on the released model) and run through ``gather_qmm``;
the GDP recurrence runs through MLX's fused gated delta update, with each
token's Householder steps expanded into consecutive steps and the query set
only on the last one.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ... import checkpoint, tensors
from ...tensors import Linear
from . import layer_specs

_L2_EPS = 1e-6
_SPARSE_MQA_MICRO_CHUNK = 16
_SPARSE_MQA_BATCHED_ROWS = 64
_SPARSE_MQA_BATCH_ROWS = 128
# The host caps head-summed scores at 256 MiB; dots also hold one row per
# indexer head and a float32 head-sum copy (2 + 4 bytes per dot element).
_INDEXER_DOT_BYTES = 256 << 20


class Config:
    """The text settings the prefill forward reads, with the model defaults."""

    def __init__(self, text: dict[str, Any]):
        self.raw = text
        self.hidden = int(text.get("hidden_size", 3072))
        self.specs = layer_specs(text)
        self.eps = float(text.get("rms_norm_eps", 1e-5))
        self.heads = int(text.get("num_attention_heads", 16))
        self.kv_heads = int(text.get("num_key_value_heads", 1))
        self.head_dim = int(text.get("head_dim", 256))
        self.v_head_dim = int(text.get("v_head_dim") or self.head_dim)
        self.streams = int(text.get("num_residual_streams", 3))
        self.max_forget = float(text.get("wide_residual_max_forget", 0.1))
        self.clamp_scale = float(text.get("activation_tanh_clamp_scale", 16.0))
        self.key_heads = int(text.get("linear_num_key_heads", 24))
        self.value_heads = int(text.get("linear_num_value_heads", 24))
        self.key_head_dim = int(text.get("linear_key_head_dim", 128))
        self.value_head_dim = int(text.get("linear_value_head_dim", 64))
        self.conv_kernel = int(text.get("linear_conv_kernel_dim", 4))
        self.householder = int(text.get("linear_num_householder", 3))
        self.decay_lower_bound = text.get("linear_decay_lower_bound")
        self.n_routed_experts = int(text.get("n_routed_experts", 512))
        self.top_k = int(text.get("num_experts_per_tok", 10))
        self.moe_intermediate = int(text.get("moe_intermediate_size", 4096))
        self.moe_latent = int(text.get("moe_latent_size", 768))
        self.n_shared_experts = int(text.get("n_shared_experts", 1))
        self.routed_scale = float(text.get("routed_scaling_factor", 1.0))
        self.use_load_balancing_bias = bool(text.get("use_load_balancing_bias", True))
        self.router_bias_space = str(text.get("router_bias_space", "score"))
        self.scoring_func = str(text.get("scoring_func", "sigmoid"))
        self.norm_topk_prob = bool(text.get("norm_topk_prob", True))
        self.index_topk = text.get("index_topk")
        self.index_n_heads = int(text.get("index_n_heads", 4))
        self.index_head_dim = int(text.get("index_head_dim", 128))
        self.indexer_norm_eps = float(text.get("indexer_norm_eps", 1e-6))


class Weights:
    """Checkpoint tensors under one name prefix, with their quantization."""

    def __init__(self, arrays: dict[str, mx.array], config: dict[str, Any], root: str):
        self.arrays, self.config, self.root = arrays, config, root

    def at(self, path: str) -> Weights:
        return Weights(self.arrays, self.config, f"{self.root}{path}.")

    def __contains__(self, name: str) -> bool:
        return self.root + name in self.arrays

    def __getitem__(self, name: str) -> mx.array:
        return self.arrays[self.root + name]

    def quantization(self, name: str) -> dict[str, Any] | None:
        return checkpoint.quantization(self.config, self.root + name)

    def linear(self, name: str) -> Linear:
        path = self.root + name
        quant = checkpoint.quantization(self.config, path)
        packed = (
            tensors.packed_weights
            and f"{path}.scales" in self.arrays
            and checkpoint.packable(quant)
        )
        return Linear(self.arrays, path, quant, dense=not packed)


def _rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    return mx.fast.rms_norm(x, weight, eps)


def _layer_norm(x: mx.array, weight: mx.array, bias: mx.array, eps: float) -> mx.array:
    return mx.fast.layer_norm(x, weight, bias, eps)


class _Compiled:
    """A shapeless compiled op chain, falling back to the plain ops if the
    backend cannot compile it."""

    def __init__(self, fn):
        self.raw = fn
        self._fn = None
        self._failed = False

    def __call__(self, *args):
        if self._fn is None and not self._failed:
            try:
                self._fn = mx.compile(self.raw, shapeless=True)
            except Exception:
                self._failed = True
        if self._fn is not None:
            try:
                return self._fn(*args)
            except Exception:
                self._failed = True
                self._fn = None
        return self.raw(*args)


@cache
def _clamped_relu2_fn(clamp_scale: float):
    def fn(x: mx.array) -> mx.array:
        clamped = (clamp_scale * mx.tanh(x.astype(mx.float32) / clamp_scale)).astype(
            x.dtype
        )
        relu = mx.maximum(clamped, 0)
        return relu * relu

    return _Compiled(fn)


def _clamped_relu2(x: mx.array, clamp_scale: float) -> mx.array:
    return _clamped_relu2_fn(clamp_scale)(x)


@cache
def _wide_read_fn():
    def fn(streams: mx.array, logit: mx.array) -> mx.array:
        factors = mx.sigmoid(logit.astype(mx.float32)).astype(streams.dtype)
        return mx.sum(
            streams.astype(mx.float32)
            * factors.astype(mx.float32)[None, None, :, None],
            axis=-2,
        ).astype(streams.dtype)

    return _Compiled(fn)


def _wide_read(
    streams: mx.array, logit: mx.array, weight: mx.array, eps: float
) -> mx.array:
    mix = _wide_read_fn()(streams, logit)
    return _rms_norm(mix, weight, eps)


def _wide_read2(
    streams: mx.array,
    logit1: mx.array,
    weight1: mx.array,
    logit2: mx.array,
    weight2: mx.array,
    eps: float,
) -> tuple[mx.array, mx.array]:
    return (
        _wide_read(streams, logit1, weight1, eps),
        _wide_read(streams, logit2, weight2, eps),
    )


@cache
def _wide_write_fn(max_forget: float):
    def fn(
        streams: mx.array,
        update: mx.array,
        write_logit: mx.array,
        retention_logit: mx.array,
    ) -> mx.array:
        write_w = 2.0 * mx.sigmoid(write_logit.astype(mx.float32))
        retention = 1.0 - max_forget * mx.sigmoid(-retention_logit.astype(mx.float32))
        out = (
            streams.astype(mx.float32) * retention[None, None, :, None]
            + update.astype(mx.float32)[:, :, None, :] * write_w[None, None, :, None]
        )
        return out.astype(streams.dtype)

    return _Compiled(fn)


def _wide_write(
    streams: mx.array,
    update: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    max_forget: float,
) -> mx.array:
    return _wide_write_fn(max_forget)(streams, update, write_logit, retention_logit)


def _causal_conv(x: mx.array, taps: mx.array) -> mx.array:
    """Depthwise causal conv of [B, rows + K - 1, C] with float32 taps [C, K]."""
    rows = x.shape[1] - taps.shape[1] + 1
    acc = x[:, :rows].astype(mx.float32) * taps[:, 0]
    for i in range(1, taps.shape[1]):
        acc = acc + x[:, i : i + rows].astype(mx.float32) * taps[:, i]
    return acc.astype(x.dtype)


@cache
def _gdp_gates_fn(lower_bound: float | None):
    def fn(
        decay: mx.array,
        beta_logits: mx.array,
        a_log: mx.array,
        dt_bias: mx.array,
    ) -> tuple[mx.array, mx.array]:
        log_decay = -mx.exp(a_log.astype(mx.float32)) * nn.softplus(
            decay.astype(mx.float32) + dt_bias.astype(mx.float32)
        )
        if lower_bound is not None:
            log_decay = mx.maximum(log_decay, lower_bound)
        return mx.exp(log_decay), mx.sigmoid(beta_logits.astype(mx.float32))

    return _Compiled(fn)


def _gdp_gates(
    decay: mx.array,
    beta_logits: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
    lower_bound: float | None,
) -> tuple[mx.array, mx.array]:
    return _gdp_gates_fn(lower_bound)(decay, beta_logits, a_log, dt_bias)


def _gdp_recurrence(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | None = None,
    mask: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Gated DeltaProduct recurrence via expanded gated delta steps."""
    batch, seq, heads, steps, key_dim = k.shape
    value_dim = v.shape[-1]
    io_dtype = q.dtype
    scale = key_dim**-0.5
    qf = q.astype(mx.float32)
    kf = k.astype(mx.float32)
    vf = v.astype(mx.float32)
    gf = g.astype(mx.float32)
    bf = beta.astype(mx.float32)
    qf = qf * mx.rsqrt(mx.sum(qf * qf, axis=-1, keepdims=True) + _L2_EPS) * scale
    kf = kf * mx.rsqrt(mx.sum(kf * kf, axis=-1, keepdims=True) + _L2_EPS)
    if mask is not None:
        mask = mask.astype(mx.bool_)
        d = mx.where(mask[:, :, None], gf, mx.ones_like(gf))
        bf = mx.where(mask[:, :, None, None], bf, mx.zeros_like(bf))
    else:
        d = gf
    kk = kf.transpose(0, 1, 3, 2, 4).reshape(batch, seq * steps, heads, key_dim)
    vv = vf.transpose(0, 1, 3, 2, 4).reshape(batch, seq * steps, heads, value_dim)
    first = mx.arange(steps)
    gamma = mx.where(
        first[None, None, :, None] == 0,
        d[:, :, None, :],
        mx.ones((batch, seq, steps, heads), dtype=mx.float32),
    ).reshape(batch, seq * steps, heads)
    beta_flat = bf.transpose(0, 1, 3, 2).reshape(batch, seq * steps, heads)
    queries = mx.stack([mx.zeros_like(qf)] * (steps - 1) + [qf], axis=2).reshape(
        batch, seq * steps, heads, key_dim
    )
    initial = (
        mx.zeros((batch, heads, value_dim, key_dim), dtype=mx.float32)
        if state is None
        else state.astype(mx.float32)
    )
    # MLX's fused GatedDeltaUpdate kernel covers Dk = Dv = 128 only; the zero
    # value rows added as padding stay zero and do not affect the other rows.
    pad = 128 - value_dim if key_dim == 128 and 0 < value_dim < 128 else 0
    if pad:
        vv = mx.concatenate(
            [vv, mx.zeros((batch, seq * steps, heads, pad), dtype=vv.dtype)],
            axis=-1,
        )
        initial = mx.concatenate(
            [initial, mx.zeros((batch, heads, pad, key_dim), dtype=mx.float32)],
            axis=-2,
        )
    y, final = mx.fast.gated_delta_update(queries, kk, vv, gamma, beta_flat, initial)
    if pad:
        y = y[..., :value_dim]
        final = final[..., :value_dim, :]
    y = y.reshape(batch, seq, steps, heads, value_dim)[:, :, steps - 1]
    if mask is not None:
        y = mx.where(mask[:, :, None, None], y, mx.zeros_like(y))
    return y.astype(io_dtype), final


class LinearCache:
    """Conv window and recurrent state of one GDP layer."""

    def __init__(self) -> None:
        self.conv: mx.array | None = None
        self.rec: mx.array | None = None
        self.offset = 0

    def arrays(self) -> list[mx.array]:
        return [a for a in (self.conv, self.rec) if a is not None]

    def appended_state(self) -> dict[str, mx.array]:
        out = {}
        if self.conv is not None:
            out["conv"] = self.conv
        if self.rec is not None:
            out["rec"] = self.rec
        return out


class GDPAttention:
    """Gated DeltaProduct linear-attention mixer."""

    def __init__(self, w: Weights, cfg: Config):
        self.cfg = cfg
        self.num_k_heads = cfg.key_heads
        self.num_v_heads = cfg.value_heads
        self.head_k_dim = cfg.key_head_dim
        self.head_v_dim = cfg.value_head_dim
        self.conv_kernel = cfg.conv_kernel
        self.num_householder = cfg.householder
        self.decay_lower_bound = cfg.decay_lower_bound
        self.q_dim = self.num_k_heads * self.head_k_dim
        self.k_dim = self.num_k_heads * self.num_householder * self.head_k_dim
        self.v_dim = self.num_v_heads * self.num_householder * self.head_v_dim
        self.conv_dim = self.q_dim + self.k_dim + self.v_dim
        self.output_dim = self.num_v_heads * self.head_v_dim
        self.wqkv_gate = w.linear("wqkv_gate")
        self.w_decay_beta = w.linear("w_decay_beta")
        self.o_proj = w.linear("o_proj")
        self.taps = w["conv1d.weight"][..., 0].astype(mx.float32)
        self.a_log = w["A_log"].astype(mx.float32)
        self.dt_bias = w["dt_bias"].astype(mx.float32)
        self.o_norm = w["o_norm.weight"]

    def parameters(self) -> list[mx.array]:
        return [
            self.taps,
            self.a_log,
            self.dt_bias,
            self.o_norm,
            *self.wqkv_gate.parameters(),
            *self.w_decay_beta.parameters(),
            *self.o_proj.parameters(),
        ]

    def __call__(
        self, x: mx.array, cache: LinearCache, mask: mx.array | None = None
    ) -> mx.array:
        batch, seq, _ = x.shape
        qkv_gate = self.wqkv_gate(x)
        mixed_qkv = qkv_gate[..., : self.conv_dim]
        gate = qkv_gate[..., self.conv_dim :]
        decay_beta = self.w_decay_beta(x)
        decay = decay_beta[..., : self.num_v_heads]
        beta_logits = decay_beta[..., self.num_v_heads :].reshape(
            batch, seq, self.num_v_heads, self.num_householder
        )
        if cache.conv is not None:
            conv_state = cache.conv
        else:
            conv_state = mx.zeros(
                (batch, self.conv_kernel - 1, self.conv_dim), dtype=x.dtype
            )
        if mask is not None:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        keep = self.conv_kernel - 1
        state = conv_input[:, -keep:, :]
        cache.conv = mx.contiguous(state) if seq > 8 else state
        mixed_qkv = nn.silu(_causal_conv(conv_input, self.taps))
        q, k, v = mx.split(mixed_qkv, [self.q_dim, self.q_dim + self.k_dim], axis=-1)
        q = q.reshape(batch, seq, self.num_k_heads, self.head_k_dim)
        k = k.reshape(
            batch,
            seq,
            self.num_k_heads,
            self.num_householder,
            self.head_k_dim,
        )
        v = v.reshape(
            batch,
            seq,
            self.num_v_heads,
            self.num_householder,
            self.head_v_dim,
        )
        g, beta = _gdp_gates(
            decay, beta_logits, self.a_log, self.dt_bias, self.decay_lower_bound
        )
        out, state = _gdp_recurrence(q, k, v, g, beta, state=cache.rec, mask=mask)
        cache.rec = state
        cache.offset += seq
        out = out.reshape(batch, seq, self.output_dim)
        out = _rms_norm_gated(out, gate, self.o_norm, self.head_v_dim, self.cfg.eps)
        return self.o_proj(out)


def _rms_norm_gated(
    x: mx.array,
    gate: mx.array,
    weight: mx.array,
    group_size: int,
    eps: float,
) -> mx.array:
    xf = x.astype(mx.float32) * (
        gate.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))
    )
    shape = xf.shape
    xg = xf.reshape(*shape[:-1], -1, group_size)
    var = mx.mean(xg * xg, axis=-1, keepdims=True)
    normed = (xg * mx.rsqrt(var + eps)).reshape(shape)
    return (normed * weight.astype(mx.float32)).astype(x.dtype)


class FullCache:
    """KV rows and optional indexer-key rows of one full-attention layer."""

    def __init__(self, has_indexer: bool = False) -> None:
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.index_keys: mx.array | None = None
        self.offset = 0
        self.has_indexer = has_indexer
        self._appended_k: mx.array | None = None
        self._appended_v: mx.array | None = None
        self._appended_ik: mx.array | None = None

    def update_kv(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        self._appended_k, self._appended_v = keys, values
        if self.keys is None:
            self.keys, self.values = keys, values
        else:
            self.keys = mx.concatenate([self.keys, keys], axis=2)
            self.values = mx.concatenate([self.values, values], axis=2)
        self.offset = self.keys.shape[2]
        return self.keys, self.values

    def update_index(self, keys: mx.array) -> mx.array:
        self._appended_ik = keys
        if self.index_keys is None:
            self.index_keys = keys
        else:
            self.index_keys = mx.concatenate([self.index_keys, keys], axis=2)
        return self.index_keys

    def arrays(self) -> list[mx.array]:
        return [a for a in (self.keys, self.values, self.index_keys) if a is not None]

    def appended_state(self) -> dict[str, mx.array]:
        out = {}
        if self._appended_k is not None:
            out["k"] = self._appended_k
            out["v"] = self._appended_v
        if self._appended_ik is not None:
            out["ik"] = self._appended_ik
        return out

    def load_prefix(
        self, keys: mx.array | None, values: mx.array | None, index: mx.array | None
    ) -> None:
        if keys is not None:
            self.keys, self.values = keys, values
            self.offset = keys.shape[2]
        if index is not None:
            self.index_keys = index


@cache
def _indexer_heads_fn():
    def fn(dots: mx.array, weights: mx.array) -> mx.array:
        return mx.sum(
            mx.maximum(dots.astype(mx.float32), 0.0) * weights[..., None], axis=1
        )

    return _Compiled(fn)


def _indexer_heads(dots: mx.array, weights: mx.array) -> mx.array:
    return _indexer_heads_fn()(dots, weights)


class Indexer:
    """NoPE DSA lightning indexer."""

    def __init__(self, w: Weights, cfg: Config):
        self.cfg = cfg
        self.n_heads = cfg.index_n_heads
        self.head_dim = cfg.index_head_dim
        self.topk = int(cfg.index_topk)
        self.weights_scale = (self.head_dim**-0.5) * (self.n_heads**-0.5)
        self.q_input_norm = w["q_input_norm.weight"]
        self.q_input_norm_bias = w["q_input_norm.bias"]
        self.k_norm = w["k_norm.weight"]
        self.k_norm_bias = w["k_norm.bias"]
        self.wq_b = w.linear("wq_b")
        self.wk = w.linear("wk")
        self.weights_proj = w.linear("weights_proj")

    def parameters(self) -> list[mx.array]:
        return [
            self.q_input_norm,
            self.q_input_norm_bias,
            self.k_norm,
            self.k_norm_bias,
            *self.wq_b.parameters(),
            *self.wk.parameters(),
            *self.weights_proj.parameters(),
        ]

    def _score_chunk(
        self,
        q_chunk: mx.array,
        k: mx.array,
        weights: mx.array,
        q_offset: int,
        mask: Any | None,
    ) -> mx.array:
        batch, length, heads, dim = q_chunk.shape
        kv_len = k.shape[2]
        q_h = q_chunk.transpose(0, 2, 1, 3)
        dots = mx.matmul(q_h, k.swapaxes(-1, -2))
        scores = _indexer_heads(dots, weights.transpose(0, 2, 1))
        q_pos = mx.arange(q_offset, q_offset + length, dtype=mx.int32)[None, :, None]
        k_pos = mx.arange(kv_len, dtype=mx.int32)[None, None, :]
        causal = k_pos <= q_pos
        neg_inf = mx.array(-float("inf"), dtype=mx.float32)
        scores = mx.where(causal, scores, neg_inf)
        if isinstance(mask, mx.array) and mask.ndim == 4:
            mask_chunk = mask[:, :, q_offset : q_offset + length, :]
            if mask_chunk.dtype == mx.bool_:
                scores = mx.where(mask_chunk.squeeze(1), scores, neg_inf)
            else:
                scores = scores + mask_chunk.squeeze(1).astype(mx.float32)
        return scores

    def __call__(self, x: mx.array, cache: FullCache | None) -> mx.array | None:
        batch, q_len, _ = x.shape
        q = self.wq_b(
            _layer_norm(
                x,
                self.q_input_norm,
                self.q_input_norm_bias,
                self.cfg.indexer_norm_eps,
            )
        ).reshape(batch, q_len, self.n_heads, self.head_dim)
        k = _layer_norm(
            self.wk(x),
            self.k_norm,
            self.k_norm_bias,
            self.cfg.indexer_norm_eps,
        ).reshape(batch, 1, q_len, self.head_dim)
        weights = self.weights_proj(x).astype(mx.float32) * self.weights_scale
        if cache is not None:
            k = cache.update_index(k)
        kv_len = k.shape[2]
        if self.topk >= kv_len:
            return None
        offset = kv_len - q_len
        elements = _INDEXER_DOT_BYTES // 6
        rows = max(64, elements // max(kv_len * self.n_heads, 1) // 64 * 64)
        picks = []
        for lo in range(0, q_len, rows):
            hi = min(q_len, lo + rows)
            scores = self._score_chunk(
                q[:, lo:hi], k, weights[:, lo:hi], offset + lo, None
            )
            picks.append(
                mx.argpartition(-scores, kth=self.topk - 1, axis=-1)[
                    ..., : self.topk
                ].astype(mx.int32)
            )
            if hi < q_len:
                mx.eval(picks[-1])
        return picks[0] if len(picks) == 1 else mx.concatenate(picks, axis=1)


class SparseMQAAttention:
    """NoPE Multi-Query Attention with optional DSA top-k sparse selection."""

    def __init__(
        self,
        w: Weights,
        cfg: Config,
        *,
        has_indexer: bool,
        topk: int | None = None,
        index_heads: int | None = None,
        index_dim: int | None = None,
    ):
        self.cfg = cfg
        self.hidden = cfg.hidden
        self.heads = cfg.heads
        self.kv_heads = cfg.kv_heads
        self.head_dim = cfg.head_dim
        self.v_head_dim = cfg.v_head_dim
        self.q_size = self.heads * self.head_dim
        self.k_size = self.kv_heads * self.head_dim
        self.v_size = self.kv_heads * self.v_head_dim
        self.scale = self.head_dim**-0.5
        self.qkv_proj = w.linear("qkv_proj")
        self.o_proj = w.linear("o_proj")
        use_topk = topk if topk is not None else cfg.index_topk
        self.has_indexer = bool(has_indexer and use_topk is not None)
        if self.has_indexer:
            self.indexer: Indexer | None = Indexer(w.at("indexer"), cfg)
        else:
            self.indexer = None

    def parameters(self) -> list[mx.array]:
        out = [*self.qkv_proj.parameters(), *self.o_proj.parameters()]
        if self.indexer is not None:
            out += self.indexer.parameters()
        return out

    def _sparse_mqa(
        self,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        topk_idx: mx.array,
        mask: Any | None,
    ) -> mx.array:
        batch, _, q_len, _ = queries.shape
        kv_len = keys.shape[2]
        offset = kv_len - q_len
        q_pos = mx.arange(offset, kv_len, dtype=mx.int32)[None, :, None]
        valid = topk_idx <= q_pos
        if isinstance(mask, mx.array) and mask.ndim == 4:
            valid = valid & mx.take_along_axis(mask[:, 0], topk_idx, axis=-1)
        if q_len == 1:
            idx_1 = topk_idx[:, 0, :]
            k_flat = keys.squeeze(1)
            v_flat = values.squeeze(1)
            k_sel = mx.take_along_axis(k_flat, idx_1[:, :, None], axis=1)[:, None, :, :]
            v_sel = mx.take_along_axis(v_flat, idx_1[:, :, None], axis=1)[:, None, :, :]
            sel_mask = valid[:, None, :, :]
            return mx.fast.scaled_dot_product_attention(
                queries, k_sel, v_sel, scale=self.scale, mask=sel_mask
            )
        outs: list[mx.array] = []
        k_flat = keys.squeeze(1)
        v_flat = values.squeeze(1)
        topk = topk_idx.shape[-1]
        step = (
            _SPARSE_MQA_BATCH_ROWS
            if q_len >= _SPARSE_MQA_BATCHED_ROWS
            else _SPARSE_MQA_MICRO_CHUNK
        )
        for start in range(0, q_len, step):
            end = min(start + step, q_len)
            chunk_len = end - start
            q_c = queries[:, :, start:end, :].transpose(0, 2, 1, 3)
            idx_c = topk_idx[:, start:end, :]
            val_c = valid[:, start:end, :]
            if batch == 1:
                k_sel = k_flat[0][idx_c]
                v_sel = v_flat[0][idx_c]
            else:
                k_sel = mx.stack([k_flat[b][idx_c[b]] for b in range(batch)], axis=0)
                v_sel = mx.stack([v_flat[b][idx_c[b]] for b in range(batch)], axis=0)
            if q_len >= _SPARSE_MQA_BATCHED_ROWS:
                scores = (
                    mx.matmul(q_c, k_sel.swapaxes(-1, -2)).astype(mx.float32)
                    * self.scale
                )
                scores = mx.where(val_c[:, :, None, :], scores, -mx.inf)
                probs = mx.softmax(scores, axis=-1).astype(v_sel.dtype)
                outs.append(mx.matmul(probs, v_sel).transpose(0, 2, 1, 3))
                continue
            eff_b = batch * chunk_len
            out_c = mx.fast.scaled_dot_product_attention(
                q_c.reshape(eff_b, self.heads, 1, self.head_dim),
                k_sel.reshape(eff_b, 1, topk, self.head_dim),
                v_sel.reshape(eff_b, 1, topk, self.v_head_dim),
                scale=self.scale,
                mask=val_c.reshape(eff_b, 1, 1, topk),
            )
            outs.append(
                out_c.reshape(batch, chunk_len, self.heads, self.v_head_dim).transpose(
                    0, 2, 1, 3
                )
            )
        return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)

    def __call__(
        self,
        x: mx.array,
        mask: Any | None = None,
        cache: FullCache | None = None,
        shared_topk_idx: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        batch, q_len, _ = x.shape
        qkv = self.qkv_proj(x)
        queries, keys, values = mx.split(
            qkv, [self.q_size, self.q_size + self.k_size], axis=-1
        )
        queries = queries.reshape(batch, q_len, self.heads, self.head_dim).transpose(
            0, 2, 1, 3
        )
        keys = keys.reshape(batch, q_len, self.kv_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )
        values = values.reshape(batch, q_len, self.kv_heads, self.v_head_dim).transpose(
            0, 2, 1, 3
        )
        if cache is not None:
            keys, values = cache.update_kv(keys, values)
        topk_idx = shared_topk_idx
        if self.indexer is not None:
            topk_idx = self.indexer(x, cache)
        if topk_idx is not None:
            output = self._sparse_mqa(queries, keys, values, topk_idx, mask)
        else:
            output = mx.fast.scaled_dot_product_attention(
                queries, keys, values, scale=self.scale, mask=mask
            )
        output = output.transpose(0, 2, 1, 3).reshape(
            batch, q_len, self.heads * self.v_head_dim
        )
        return self.o_proj(output), topk_idx


class ExpertBank:
    """One projection of every routed expert, [experts, out, in/packed]."""

    def __init__(self, w: Weights, name: str):
        prefix = w.root + name
        self.weight = w.arrays[f"{prefix}.weight"]
        self.scales = w.arrays.get(f"{prefix}.scales")
        self.biases = w.arrays.get(f"{prefix}.biases")
        self.quant = (
            checkpoint.quantization(w.config, prefix)
            if self.scales is not None
            else None
        )

    def parameters(self) -> list[mx.array]:
        return [a for a in (self.weight, self.scales, self.biases) if a is not None]

    def __call__(self, x: mx.array, experts: mx.array) -> mx.array:
        """Rows ``x`` [routes, 1, in] through their expert, sorted by expert."""
        if self.scales is None:
            return mx.gather_mm(
                x,
                mx.contiguous(self.weight.swapaxes(-1, -2)),
                rhs_indices=experts,
                sorted_indices=True,
            )
        return mx.gather_qmm(
            x,
            self.weight,
            self.scales,
            self.biases,
            rhs_indices=experts.astype(mx.uint32),
            transpose=True,
            group_size=self.quant["group_size"],
            bits=self.quant["bits"],
            mode=self.quant.get("mode", "affine"),
            sorted_indices=True,
        )


class ClampedReLU2FFN:
    def __init__(self, w: Weights, cfg: Config):
        self.w1 = w.linear("w1")
        self.w2 = w.linear("w2")
        self.clamp_scale = cfg.clamp_scale

    def parameters(self) -> list[mx.array]:
        return [*self.w1.parameters(), *self.w2.parameters()]

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(_clamped_relu2(self.w1(x), self.clamp_scale))


class MoE:
    """Latent shortcut MoE with routed MXFP4 experts and a dense shared expert."""

    def __init__(self, w: Weights, cfg: Config):
        self.cfg = cfg
        self.gate = w.linear("gate")
        self.router_biases = (
            w["router_biases"].astype(mx.float32) if "router_biases" in w else None
        )
        self.down_proj = w.linear("routed_expert_down_proj")
        self.up_proj = w.linear("routed_expert_up_proj")
        self.routed_norm = w["routed_expert_norm.weight"]
        switch = w.at("switch_mlp")
        self.w1 = ExpertBank(switch, "w1")
        self.w2 = ExpertBank(switch, "w2")
        self.shared = ClampedReLU2FFN(w.at("shared_experts"), cfg)
        self.clamp_scale = cfg.clamp_scale

    def parameters(self) -> list[mx.array]:
        return [
            *self.gate.parameters(),
            *([] if self.router_biases is None else [self.router_biases]),
            *self.down_proj.parameters(),
            *self.up_proj.parameters(),
            self.routed_norm,
            *self.w1.parameters(),
            *self.w2.parameters(),
            *self.shared.parameters(),
        ]

    def _route(self, router_input: mx.array) -> tuple[mx.array, mx.array]:
        cfg = self.cfg
        logits = self.gate(router_input).astype(mx.float32)
        if cfg.scoring_func == "sigmoid":
            scores = mx.sigmoid(logits)
        else:
            scores = mx.softmax(logits, axis=-1)
        keys = logits if cfg.router_bias_space == "logit" else scores
        if self.router_biases is not None:
            keys = keys + self.router_biases
        inds = mx.argpartition(-keys, kth=cfg.top_k - 1, axis=-1)[..., : cfg.top_k]
        weights = mx.take_along_axis(scores, inds, axis=-1)
        if cfg.norm_topk_prob:
            weights = weights / mx.maximum(
                mx.sum(weights, axis=-1, keepdims=True), 1e-20
            )
        return inds, weights * cfg.routed_scale

    def _experts(self, x: mx.array, inds: mx.array, weights: mx.array) -> mx.array:
        batch, length, latent = x.shape
        top_k = inds.shape[-1]
        flat = inds.reshape(-1)
        order = mx.argsort(flat)
        ids = flat[order]
        rows = x.reshape(batch * length, 1, latent)[order // top_k]
        hidden = self.w1(rows, ids)
        hidden = _clamped_relu2(hidden, self.clamp_scale)
        out = self.w2(hidden, ids).reshape(-1, latent)
        if order.size >= 4096:
            inverse = mx.put_along_axis(
                mx.zeros_like(order),
                order,
                mx.arange(order.size, dtype=order.dtype),
                axis=0,
            )
        else:
            inverse = mx.argsort(order)
        out = out[inverse].reshape(batch, length, top_k, latent)
        scores = weights.astype(out.dtype)
        return mx.sum(out * scores[..., None], axis=-2)

    def __call__(self, ffn_input: mx.array, shortcut_input: mx.array) -> mx.array:
        inds, weights = self._route(shortcut_input)
        routed_in = self.down_proj(shortcut_input)
        routed_out = self._experts(routed_in, inds, weights)
        routed_out = self.up_proj(_rms_norm(routed_out, self.routed_norm, self.cfg.eps))
        shared_out = self.shared(ffn_input)
        return routed_out + shared_out


class Layer:
    """One Mistral Large 5 decoder block: GDP or sparse MQA plus optional FFN."""

    def __init__(
        self,
        weights: dict[str, mx.array],
        raw_config: dict[str, Any],
        cfg: Config,
        index: int,
        spec: tuple[str, str, bool, bool],
        prefix_root: str = "",
    ):
        self.index = index
        self.cfg = cfg
        mixer, ffn, _use_sparse, has_indexer = spec
        self.is_linear = mixer == "linear_attention"
        self.has_indexer = has_indexer
        self.ffn = ffn
        prefix = f"{prefix_root}layers.{index}."
        w = Weights(weights, raw_config, prefix)
        self.input_norm = w["input_layernorm.weight"]
        self.attn_read = w["attention_wide_residual.read_logit"]
        self.attn_write = w["attention_wide_residual.write_logit"]
        self.attn_retention = w["attention_wide_residual.retention_logit"]
        if self.is_linear:
            self.mixer: Any = GDPAttention(w.at("self_attn"), cfg)
        else:
            self.mixer = SparseMQAAttention(
                w.at("self_attn"), cfg, has_indexer=has_indexer
            )
        self.post_norm = None
        self.ffn_read = self.ffn_write = self.ffn_retention = None
        self.mlp_shortcut_logit = self.mlp_shortcut_norm = None
        self.mlp: Any = None
        if ffn != "none":
            self.post_norm = w["post_attention_layernorm.weight"]
            self.ffn_read = w["ffn_wide_residual.read_logit"]
            self.ffn_write = w["ffn_wide_residual.write_logit"]
            self.ffn_retention = w["ffn_wide_residual.retention_logit"]
            if ffn == "moe":
                self.mlp_shortcut_logit = w["mlp.shortcut_wide_residual.read_logit"]
                self.mlp_shortcut_norm = w["mlp.shortcut_norm.weight"]
                self.mlp = MoE(w.at("mlp"), cfg)
            else:
                self.mlp = ClampedReLU2FFN(w.at("mlp"), cfg)
        self.dtype = self.input_norm.dtype

    def parameters(self) -> list[mx.array]:
        out = [
            self.input_norm,
            self.attn_read,
            self.attn_write,
            self.attn_retention,
            *self.mixer.parameters(),
        ]
        if self.mlp is not None:
            out += [
                self.post_norm,
                self.ffn_read,
                self.ffn_write,
                self.ffn_retention,
                *self.mlp.parameters(),
            ]
            if self.mlp_shortcut_logit is not None:
                out += [self.mlp_shortcut_logit, self.mlp_shortcut_norm]
        return out

    def new_cache(self) -> LinearCache | FullCache:
        if self.is_linear:
            return LinearCache()
        return FullCache(has_indexer=self.has_indexer and self.mixer.has_indexer)

    def __call__(
        self,
        streams: mx.array,
        cache: LinearCache | FullCache,
        shared_topk: mx.array | None,
        mask: Any | None,
    ) -> tuple[mx.array, mx.array | None]:
        if isinstance(self.mlp, MoE):
            mixer_in, shortcut_in = _wide_read2(
                streams,
                self.attn_read,
                self.input_norm,
                self.mlp_shortcut_logit,
                self.mlp_shortcut_norm,
                self.cfg.eps,
            )
        else:
            mixer_in = _wide_read(
                streams, self.attn_read, self.input_norm, self.cfg.eps
            )
            shortcut_in = None
        if self.is_linear:
            mixer_out = self.mixer(mixer_in, cache, mask=None)
            next_topk = shared_topk
        else:
            mixer_out, next_topk = self.mixer(
                mixer_in, mask=mask, cache=cache, shared_topk_idx=shared_topk
            )
        streams = _wide_write(
            streams,
            mixer_out,
            self.attn_write,
            self.attn_retention,
            self.cfg.max_forget,
        )
        if self.mlp is not None:
            ffn_in = _wide_read(streams, self.ffn_read, self.post_norm, self.cfg.eps)
            if isinstance(self.mlp, MoE):
                ffn_out = self.mlp(ffn_in, shortcut_in)
            else:
                ffn_out = self.mlp(ffn_in)
            streams = _wide_write(
                streams,
                ffn_out,
                self.ffn_write,
                self.ffn_retention,
                self.cfg.max_forget,
            )
        return streams, next_topk
