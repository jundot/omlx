# SPDX-License-Identifier: MIT
# ruff: noqa
# Copyright © 2026 Apple Inc.

import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn

from omlx.custom_kernels.oqh import fast as oqh_fast
from omlx.model_settings import MAX_LIGHTNING_MTP_DRAFT_TOKENS
from omlx.patches import m5_gather_qmm, row_exact_gemv, row_exact_qmv
from omlx.patches.bailing_hybrid.csa import csa_prefill, supports_csa_prefill
from omlx.patches.bailing_hybrid.kda_decode import bailing_kda_decode_step
from omlx.patches.bailing_hybrid.reduce import weighted_sum
from omlx.patches.mlx_lm_mtp import (
    deepseek_v4_dspark,
    get_mtp_depth,
    is_mtp_active,
    is_mtp_depth_fixed,
    prompt_priming,
)
from omlx.patches.moe_routes import sort_routes

from .activations import swiglu
from .base import (
    BaseModelArgs,
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from .cache import ArraysCache, KVCache
from .gated_delta import gated_delta_kernel, gated_delta_ops, normalize_qk
from .mla import MultiLinear
from .rope_utils import initialize_rope
from .switch_layers import SwitchGLU

logger = logging.getLogger(__name__)


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    num_experts: int
    num_experts_per_tok: int
    num_shared_experts: int
    n_group: int
    topk_group: int
    first_k_dense_replace: int
    layer_group_size: Union[int, list[int]]
    group_norm_size: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    routed_scaling_factor: float
    head_dim: int
    kv_lora_rank: int
    qk_rope_head_dim: int
    qk_nope_head_dim: int
    v_head_dim: int
    q_lora_rank: Optional[int] = None
    rope_interleave: bool = True
    partial_rotary_factor: float = 0.5
    rope_scaling: Optional[Dict[str, Union[float, str]]] = None
    use_qkv_bias: bool = False
    use_bias: bool = False
    use_qk_norm: bool = True
    score_function: str = "sigmoid"
    norm_topk_prob: bool = True
    moe_router_enable_expert_bias: bool = True
    tie_word_embeddings: bool = False
    num_nextn_predict_layers: int = 0
    gated_attention_proj_granularity_type: Optional[str] = None
    no_kda_lora: bool = True
    kda_safe_gate: bool = False
    kda_lower_bound: Optional[float] = None
    short_conv_kernel_size: int = 4
    quantization_config: Optional[Dict[str, Any]] = None
    # Ling is trained with a clamped SwiGLU on its late layers; the limits
    # are per-layer and differ for routed vs shared experts. 0 means "no
    # clamp on this layer".
    expert_swiglu_limit_list: Optional[list] = None
    share_expert_swiglu_limit_list: Optional[list] = None
    index_compress_ratio: int = 1
    index_topk: int = 0
    index_n_heads: int = 0
    index_head_dim: int = 0
    index_weighted_pooling: bool = True
    index_k_norm_type: str = "LayerNorm"
    index_k_norm_eps: float = 1e-6
    indexer_rope_interleave: bool = True
    router_dtype: Optional[str] = None

    @property
    def fp32_router(self):
        return self.index_compress_ratio > 1 and self.router_dtype == "fp32"

    def __post_init__(self):
        schedule = self.layer_group_size
        if isinstance(schedule, list):
            if len(schedule) != self.num_hidden_layers or not set(schedule) <= {0, 1}:
                raise ValueError(
                    "Expected one layer_group_size entry (0 or 1) per layer"
                )
        if self.index_compress_ratio > 1 and (
            not self.index_weighted_pooling
            or self.index_k_norm_type != "LayerNorm"
            or not self.indexer_rope_interleave
            or self.index_topk < self.index_compress_ratio
            or self.index_head_dim < self.qk_rope_head_dim
            or self.index_n_heads < 1
        ):
            raise ValueError("Unsupported Ling compressed attention indexer config")


def recurrent_gla(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    scale: float,
    h: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    L = q.shape[2]
    in_dtype = q.dtype
    # Keep the recurrent state in float32; precision loss here compounds over
    # long prompts through repeated multiplication by exp(g) < 1.
    exp_g = mx.exp(g)[:, None, None].astype(mx.float32)
    q = (q * scale).astype(mx.float32)
    k = k.astype(mx.float32)
    v = v.astype(mx.float32)
    if h is not None:
        h = h.astype(mx.float32)
    outputs = []
    for t in range(L):
        q_t = q[:, :, t : t + 1]
        k_t = k[:, :, t : t + 1]
        v_t = v[:, :, t : t + 1]
        h_up = k_t.transpose(0, 1, 3, 2) @ v_t
        h = h_up if h is None else h * exp_g + h_up
        outputs.append(q_t @ h)
    return mx.concatenate(outputs, axis=2).astype(in_dtype), h


class GroupRMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-5, groups: int = 1):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.groups = groups
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        x = mx.unflatten(x, axis=-1, shape=(self.groups, -1))
        x = mx.fast.rms_norm(x, weight=None, eps=self.eps)
        return self.weight * mx.flatten(x, -2)


# Marks this build as implementing Ling's SwiGLU clamp in-source, so
# omlx.patches.bailing_hybrid.swiglu_clamp leaves it alone.
_omlx_swiglu_clamp_native = True


def layer_swiglu_limit(limit_list, layer_idx: int) -> Optional[float]:
    """Per-layer SwiGLU clamp, or None when absent or zero."""
    if not limit_list or layer_idx >= len(limit_list):
        return None
    limit = limit_list[layer_idx]
    if limit in (None, 0):
        return None
    return float(limit)


def clamped_swiglu(gate: mx.array, x: mx.array, limit: float) -> mx.array:
    """SwiGLU with Ling's trained clamp.

    ``silu(gate).clamp(max=limit) * x.clamp(-limit, limit)``, matching
    vLLM's ``SwigluStepAndMul`` (see BailingMoeV3MLP in inclusionAI's vLLM
    port). Without it the late layers run unclamped and activations there
    can run away.
    """
    return mx.minimum(nn.silu(gate), limit) * mx.clip(x, -limit, limit)


class ClampedSwiGLU(nn.Module):
    """SwitchGLU-signature activation: ``__call__(x_up, x_gate)``."""

    def __init__(self, limit: float):
        super().__init__()
        self.limit = float(limit)

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        return clamped_swiglu(gate, x, self.limit)


def _verify_linear(linear, x):
    if isinstance(linear, nn.QuantizedLinear):
        return row_exact_qmv.quantized_linear(linear, x)
    if type(linear) is nn.Linear and "bias" not in linear:
        y = row_exact_gemv.linear(linear.weight, x)
        if y is not None:
            return y
    return mx.concatenate(
        [linear(row) for row in mx.split(x, x.shape[1], axis=1)], axis=1
    )


class MLP(nn.Module):
    def __init__(
        self,
        args: ModelArgs,
        intermediate_size: Optional[int] = None,
        swiglu_limit: Optional[float] = None,
    ):
        super().__init__()
        dim = intermediate_size if intermediate_size is not None else args.intermediate_size
        self.gate_proj = nn.Linear(args.hidden_size, dim, bias=args.use_bias)
        self.up_proj = nn.Linear(args.hidden_size, dim, bias=args.use_bias)
        self.down_proj = nn.Linear(dim, args.hidden_size, bias=args.use_bias)
        self.swiglu_limit = swiglu_limit

    def __call__(self, x: mx.array, *, verify=False) -> mx.array:
        gate = _verify_linear(self.gate_proj, x) if verify else self.gate_proj(x)
        up = _verify_linear(self.up_proj, x) if verify else self.up_proj(x)
        if self.swiglu_limit:
            act = clamped_swiglu(gate, up, self.swiglu_limit)
        else:
            act = swiglu(gate, up)
        return _verify_linear(self.down_proj, act) if verify else self.down_proj(act)


# Verify-sized forwards skip expanding per-head K/V over the whole cache.
_ABSORBED_MAX_L = MAX_LIGHTNING_MTP_DRAFT_TOKENS + 1
_DECODE_EVAL_EVERY = 8


Rotary = Union[mx.array, Tuple[mx.array, mx.array]]


def rotate_interleaved(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    x1, x2 = x[..., 0::2], x[..., 1::2]
    rotated = mx.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
    return rotated.reshape(x.shape).astype(x.dtype)


class CSAIndexer(nn.Module):
    """Ling 3.3's learned index over complete groups of tokens."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.ratio = args.index_compress_ratio
        self.budget = args.index_topk // self.ratio
        self.heads = args.index_n_heads
        self.dim = args.index_head_dim
        self.rotary_dim = args.qk_rope_head_dim
        self.wq_b = nn.Linear(
            args.q_lora_rank or args.hidden_size, self.heads * self.dim, bias=False
        )
        self.wk = nn.Linear(args.hidden_size, self.dim, bias=False)
        self.weights_proj = nn.Linear(args.hidden_size, self.heads, bias=False)
        self.k_norm = nn.LayerNorm(self.dim, eps=args.index_k_norm_eps)
        self.wk_gate = nn.Linear(args.hidden_size, self.dim, bias=False)
        self.wk_gate_ape = mx.zeros((self.ratio, self.dim))
        self._freqs = args.rope_theta ** (
            -mx.arange(0, self.rotary_dim, 2, dtype=mx.float32) / self.rotary_dim
        )

    def _rotate(self, x, cos, sin):
        rot, rest = mx.split(x, [self.rotary_dim], axis=-1)
        return mx.concatenate([rotate_interleaved(rot, cos, sin), rest], axis=-1)

    def _pool(self, features, start):
        batch, _, length, width = features.shape
        r, d = self.ratio, self.rotary_dim
        count = length // r
        # A left-padded batch can start a different block phase in every row.
        positions = start + mx.arange(count * r)
        blocks = mx.take_along_axis(
            features[:, 0], mx.minimum(positions, length - 1)[..., None], axis=1
        ).reshape(batch, count, r, width)
        raw, gate = mx.split(blocks[..., d:], 2, axis=-1)
        logits = gate.astype(mx.float32) + self.wk_gate_ape.astype(mx.float32)
        pooled = (raw.astype(mx.float32) * mx.softmax(logits, axis=2)).sum(axis=2)
        keys = self.k_norm(pooled.astype(raw.dtype))
        cos, sin = mx.split(blocks[:, :, 0, :d], 2, axis=-1)
        return self._rotate(keys, cos, sin)

    def _select(self, queries, weights, keys, start, end, mask, holes):
        r = self.ratio
        scores = queries.astype(mx.float32) @ keys[:, None].astype(mx.float32).swapaxes(
            -1, -2
        )
        scores = (mx.maximum(scores, 0) * weights[..., None]).sum(axis=1)
        complete = mx.maximum(end - start, 0) // r
        eligible = mx.arange(keys.shape[1]) < complete[..., None]
        if holes:
            positions = start[..., None] + mx.arange(keys.shape[1] * r)
            visible = mx.take_along_axis(
                mask, mx.minimum(positions, mask.shape[-1] - 1), axis=-1
            ).reshape(*eligible.shape, r)
            partial = eligible & visible.any(-1) & ~visible.all(-1)
            eligible = eligible & visible.all(-1)
        scores = mx.where(eligible, scores, -mx.inf)
        top = mx.argpartition(-scores, self.budget - 1, axis=-1)[..., : self.budget]
        valid = mx.take_along_axis(eligible, top, axis=-1)
        if holes:
            # Only fully visible blocks spend the budget. Retain visible parts
            # of split blocks, even when a mask has gaps before the last block.
            n = min(holes, keys.shape[1])
            extra = mx.argpartition(~partial, n - 1, axis=-1)[..., :n]
            top = mx.concatenate([top, extra], axis=-1)
            valid = mx.concatenate(
                [valid, mx.take_along_axis(partial, extra, axis=-1)], axis=-1
            )
        top = top.astype(mx.int32)
        offsets = (top[..., None] * r + mx.arange(r)).flatten(2)
        valid = mx.repeat(valid, r, axis=-1)
        # The visible part of the next block is outside the top-k budget.
        tail = complete[..., None] * r + mx.arange(r - 1)
        tokens = start[..., None] + mx.concatenate([offsets, tail], axis=-1)
        valid = mx.concatenate([valid, tail < (end - start)[..., None]], axis=-1)
        return mx.where(valid, tokens, 0), valid

    def __call__(self, x, q_lora, query, key, cache, mask, rotary, scale, verify=False):
        batch, length, _ = x.shape
        if isinstance(rotary, tuple):
            cos, sin = rotary
        else:
            positions = mx.array(rotary).reshape(-1, 1) + mx.arange(length)
            angles = positions[:, None, :, None] * self._freqs
            cos, sin = mx.cos(angles), mx.sin(angles)
        shape = (batch, 1, length, self.rotary_dim // 2)
        features = mx.concatenate(
            [
                mx.broadcast_to(cos, shape),
                mx.broadcast_to(sin, shape),
                (_verify_linear(self.wk, x) if verify else self.wk(x))[:, None],
                (_verify_linear(self.wk_gate, x) if verify else self.wk_gate(x))[
                    :, None
                ],
            ],
            axis=-1,
        ).astype(key.dtype)
        if cache is not None:
            key, features = cache.update_and_fetch(key, features)
        total = key.shape[2]
        values = key[..., : -self.rotary_dim]
        if total < (self.budget + 1) * self.ratio:
            output = mx.fast.scaled_dot_product_attention(
                query, key, values, scale=scale, mask=mask
            )
            if mask is not None:
                output = mx.where(mx.any(mask, axis=-1, keepdims=True), output, 0)
            return output

        starts = mx.zeros((batch, length), dtype=mx.int32)
        ends = total - length + mx.arange(1, length + 1)
        boundaries = [0]
        holes = 0
        if verify and mask is not None:
            # The singleton verifier sees only causal masking and any left pad.
            mask = mask.reshape(-1, length, total)
            starts = mx.broadcast_to(mx.argmax(mask[:, :1], axis=-1), (batch, length))
        elif mask is not None:
            mask = mask.reshape(-1, length, total)
            starts = mx.argmax(mask, axis=-1).astype(mx.int32)
            counts = mask.sum(axis=-1)
            gaps = mx.where(counts > 0, ends - starts - counts, 0).max()
            changes = (starts[:, 1:] != starts[:, :-1]).any(axis=0)
            mx.eval(changes, gaps)
            boundaries.extend(i + 1 for i, v in enumerate(changes.tolist()) if v)
            holes = int(gaps.item())
        boundaries.append(length)
        q = _verify_linear(self.wq_b, q_lora) if verify else self.wq_b(q_lora)
        q = q.reshape(batch, length, self.heads, self.dim)
        q = self._rotate(q.transpose(0, 2, 1, 3), cos, sin)
        weights = (
            _verify_linear(self.weights_proj, x) if verify else self.weights_proj(x)
        )
        weights = weights.astype(mx.float32).transpose(0, 2, 1)
        outputs = []
        fused = (
            not verify
            and not holes
            and supports_csa_prefill(
                query, key, self.rotary_dim, (self.budget + 1) * self.ratio - 1
            )
        )
        token_ids, masks = [], []
        # Bound the gathered latent keys, not just the indexer score matrix.
        chunk = max(1, 64 // batch)
        for first, limit in zip(boundaries, boundaries[1:]):
            start = starts[:, first : first + 1]
            keys = self._pool(features, start)
            for i in range(first, limit, chunk):
                j = min(i + chunk, limit)
                visible = None if mask is None else mask[:, i:j]
                if verify:
                    # Preserve the one-row ranking and tie order. A group
                    # completed by a future proposal must not enter argpartition.
                    pairs = [
                        self._select(
                            q[:, :, t : t + 1],
                            weights[:, :, t : t + 1],
                            keys[:, : (total - length + t + 1) // self.ratio],
                            start,
                            ends[t : t + 1],
                            None,
                            0,
                        )
                        for t in range(i, j)
                    ]
                    ids, keep = (mx.concatenate(v, axis=1) for v in zip(*pairs))
                else:
                    ids, keep = self._select(
                        q[:, :, i:j],
                        weights[:, :, i:j],
                        keys,
                        start,
                        ends[i:j],
                        visible,
                        holes,
                    )
                if visible is not None:
                    keep = keep & mx.take_along_axis(visible, ids, axis=-1)
                if fused:
                    token_ids.append(ids)
                    masks.append(keep)
                    continue
                selected = mx.take_along_axis(key, ids[..., None], axis=2)
                rows = query[:, :, i:j].transpose(0, 2, 1, 3).astype(mx.float32)
                logits = rows @ selected.astype(mx.float32).swapaxes(-1, -2) * scale
                keep = keep[:, :, None, :]
                logits = mx.where(keep, logits, mx.finfo(mx.float32).min)
                probs = mx.where(keep, mx.softmax(logits, axis=-1), 0).astype(
                    query.dtype
                )
                values = selected[..., : -self.rotary_dim]
                if verify:
                    # A batched MLX value product can round differently from decode.
                    outputs.extend(
                        p @ v
                        for p, v in zip(
                            mx.split(probs, j - i, axis=1),
                            mx.split(values, j - i, axis=1),
                        )
                    )
                else:
                    outputs.append(probs @ values)
        if fused:
            return csa_prefill(
                query,
                key,
                mx.concatenate(token_ids, axis=1),
                mx.concatenate(masks, axis=1),
                scale,
            ).transpose(0, 2, 1, 3)
        return mx.concatenate(outputs, axis=1).transpose(0, 2, 1, 3)


class MultiLatentAttention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_heads = args.num_attention_heads
        self.q_lora_rank = args.q_lora_rank
        self.qk_rope_head_dim = args.qk_rope_head_dim
        self.kv_lora_rank = args.kv_lora_rank
        self.v_head_dim = args.v_head_dim
        self.qk_nope_head_dim = args.qk_nope_head_dim
        self.qk_head_dim = args.qk_nope_head_dim + args.qk_rope_head_dim
        self.gated_attention_proj_granularity_type = (
            args.gated_attention_proj_granularity_type
        )

        self.scale = self.qk_head_dim**-0.5

        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(
                args.hidden_size, self.num_heads * self.qk_head_dim, bias=False
            )
        else:
            self.q_a_proj = nn.Linear(
                args.hidden_size, self.q_lora_rank, bias=args.use_qkv_bias
            )
            self.q_a_layernorm = nn.RMSNorm(self.q_lora_rank, eps=args.rms_norm_eps)
            self.q_b_proj = nn.Linear(
                self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False
            )

        self.kv_a_proj_with_mqa = nn.Linear(
            args.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=args.use_qkv_bias,
        )
        self.kv_a_layernorm = nn.RMSNorm(self.kv_lora_rank, eps=args.rms_norm_eps)

        self.indexer = None
        if args.index_compress_ratio > 1:
            self.indexer = CSAIndexer(args)
            self.w_kc = mx.zeros(
                (self.num_heads, self.qk_nope_head_dim, self.kv_lora_rank)
            )
            self.w_vc = mx.zeros((self.num_heads, self.kv_lora_rank, self.v_head_dim))
        else:
            self.embed_q = MultiLinear(
                self.qk_nope_head_dim, self.kv_lora_rank, self.num_heads
            )
            self.unembed_out = MultiLinear(
                self.kv_lora_rank, self.v_head_dim, self.num_heads
            )

        self.dense = nn.Linear(
            self.num_heads * self.v_head_dim,
            args.hidden_size,
            bias=args.use_qkv_bias,
        )
        if args.gated_attention_proj_granularity_type == "head_wise":
            self.g_proj = nn.Linear(args.hidden_size, self.num_heads, bias=False)
        elif args.gated_attention_proj_granularity_type == "element_wise":
            self.g_proj = nn.Linear(
                args.hidden_size,
                self.num_heads * self.v_head_dim,
                bias=False,
            )
        else:
            self.g_proj = None

        if args.rope_scaling is not None:
            mscale_all_dim = args.rope_scaling.get("mscale_all_dim", 0)
            scaling_factor = args.rope_scaling.get("factor", 1)
            if mscale_all_dim and scaling_factor > 1:
                s = 0.1 * mscale_all_dim * math.log(scaling_factor) + 1.0
                self.scale = self.scale * s * s

        self.rope = initialize_rope(
            dims=self.qk_rope_head_dim,
            base=args.rope_theta,
            traditional=args.rope_interleave,
            max_position_embeddings=args.max_position_embeddings,
            scaling_config=args.rope_scaling,
        )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        rotary: Optional[Rotary] = None,
        verify: bool = False,
    ) -> mx.array:
        B, L, _ = x.shape

        if verify:
            q_lora = self.q_a_layernorm(_verify_linear(self.q_a_proj, x))
            q = _verify_linear(self.q_b_proj, q_lora)
        elif self.q_lora_rank is None:
            q_lora = x
            q = self.q_proj(x)
        else:
            q_lora = self.q_a_layernorm(self.q_a_proj(x))
            q = self.q_b_proj(q_lora)

        q = q.reshape(B, L, self.num_heads, self.qk_head_dim).transpose(0, 2, 1, 3)
        q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)

        compressed_kv = (
            _verify_linear(self.kv_a_proj_with_mqa, x)
            if verify
            else self.kv_a_proj_with_mqa(x)
        )
        compressed_kv, k_pe = mx.split(compressed_kv, [self.kv_lora_rank], axis=-1)
        k_pe = k_pe.reshape(B, L, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
        kv_latent = self.kv_a_layernorm(compressed_kv)

        if isinstance(rotary, tuple):
            q_pe = rotate_interleaved(q_pe, *rotary)
            k_pe = rotate_interleaved(k_pe, *rotary)
        else:
            offset = rotary
            if offset is None:
                offset = cache.offset if cache is not None else 0
            q_pe = self.rope(q_pe, offset)
            k_pe = self.rope(k_pe, offset)

        kv_latent = mx.expand_dims(kv_latent, axis=1)

        if self.indexer is not None:
            latent_q = (
                mx.concatenate(
                    [r @ self.w_kc for r in mx.split(q_nope, L, axis=2)], axis=2
                )
                if verify
                else q_nope @ self.w_kc
            )
            query = mx.concatenate([latent_q, q_pe], axis=-1)
            key = mx.concatenate([kv_latent, k_pe], axis=-1)
            context = self.indexer(
                x,
                q_lora,
                query,
                key,
                cache,
                mask,
                rotary if isinstance(rotary, tuple) else offset,
                self.scale,
                verify=verify,
            )
            output = (
                mx.concatenate(
                    [r @ self.w_vc for r in mx.split(context, L, axis=2)], axis=2
                )
                if verify
                else context @ self.w_vc
            )
        else:
            if cache is not None:
                kv_latent, k_pe = cache.update_and_fetch(kv_latent, k_pe)

            pe_scores = (q_pe * self.scale) @ k_pe.swapaxes(-1, -2)
            if mask is not None:
                pe_scores = mx.where(
                    mask,
                    pe_scores,
                    mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype),
                )

            absorbed = L <= _ABSORBED_MAX_L
            if absorbed:
                q_nope = self.embed_q(q_nope)
                k = v = kv_latent
            else:
                k = self.embed_q(kv_latent, transpose=False)
                v = self.unembed_out(kv_latent)

            output = scaled_dot_product_attention(
                q_nope, k, v, cache=cache, scale=self.scale, mask=pe_scores
            )
            if absorbed:
                output = self.unembed_out(output)

        if self.g_proj is not None:
            gate = _verify_linear(self.g_proj, x) if verify else self.g_proj(x)
            gate = mx.sigmoid(gate.astype(mx.float32)).astype(output.dtype)
            if self.gated_attention_proj_granularity_type == "head_wise":
                output = output * gate.transpose(0, 2, 1)[..., None]
            else:
                output = output * gate.reshape(
                    B, L, self.num_heads, self.v_head_dim
                ).transpose(0, 2, 1, 3)

        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return _verify_linear(self.dense, output) if verify else self.dense(output)


class DepthwiseConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        scale = math.sqrt(1.0 / channels)
        self.weight = mx.random.uniform(
            low=-scale,
            high=scale,
            shape=(channels, 1, kernel_size),
        )

    def __call__(
        self,
        x: mx.array,
        cache: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        lengths: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array]:
        batch, length, channels = x.shape
        kernel_size = self.weight.shape[-1]
        if cache is None:
            cache = mx.zeros((batch, channels, kernel_size), dtype=x.dtype)

        if mask is not None:
            x = mx.where(mask[..., None], x, 0)

        history = cache[:, :, -kernel_size + 1 :].transpose(0, 2, 1)
        conv_input = mx.concatenate([history, x], axis=1)
        weight = self.weight.moveaxis(2, 1).astype(x.dtype)
        output = nn.silu(mx.conv_general(conv_input, weight, groups=channels))

        cache_input = mx.concatenate([cache, x.transpose(0, 2, 1)], axis=2)
        if lengths is not None:
            ends = mx.clip(lengths, 0, length)
            positions = (ends[:, None] + mx.arange(kernel_size))[..., None]
            next_cache = mx.take_along_axis(
                cache_input.transpose(0, 2, 1), positions, axis=1
            ).transpose(0, 2, 1)
        else:
            next_cache = mx.contiguous(cache_input[:, :, -kernel_size:])
        return output, mx.contiguous(next_cache)


class GatedRMSNorm(nn.Module):
    def __init__(self, head_dim: int, eps: float):
        super().__init__()
        self.weight = mx.ones((head_dim,))
        self.eps = eps

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        x = mx.fast.rms_norm(x, weight=self.weight, eps=self.eps)
        return x * mx.sigmoid(gate.astype(mx.float32)).astype(x.dtype)


def recurrent_kda(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
    h: Optional[mx.array] = None,
    safe_gate: bool = True,
    lower_bound: Optional[float] = -5.0,
    mask: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """Run Ling's KDA recurrence through mlx-lm's fused gated-delta kernel."""
    batch, length, heads, head_dim = q.shape
    if h is None:
        state = mx.zeros((batch, heads, head_dim, head_dim), dtype=mx.float32)
    else:
        # Ling stores the reference state as [key_dim, value_dim], while
        # mlx-lm's fused kernel uses [value_dim, key_dim].
        state = h.swapaxes(-1, -2).astype(mx.float32)

    q, k = normalize_qk(q, k, inv_scale=head_dim**-0.5, eps=1e-6)

    gate_input = g.astype(mx.float32) + dt_bias.reshape(
        1, 1, heads, head_dim
    ).astype(mx.float32)
    a_log = a_log.reshape(1, 1, heads, 1).astype(mx.float32)
    if safe_gate and lower_bound is not None:
        log_decay = lower_bound * mx.sigmoid(mx.exp(a_log) * gate_input)
    else:
        log_decay = -mx.exp(a_log) * nn.softplus(gate_input)
    decay = mx.exp(log_decay)
    beta = mx.sigmoid(beta)

    if (
        head_dim % 32 == 0
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    ):
        output, state = gated_delta_kernel(q, k, v, decay, beta, state, mask)
    else:
        output, state = gated_delta_ops(q, k, v, decay, beta, state, mask)

    return output, state.swapaxes(-1, -2)


class LinearAttention(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_attention_heads = args.num_attention_heads
        self.head_dim = args.head_dim
        self.safe_gate = args.kda_safe_gate
        self.lower_bound = args.kda_lower_bound
        self.fp32_beta = args.index_compress_ratio > 1

        projection_size = self.num_attention_heads * self.head_dim
        self.q_proj = nn.Linear(args.hidden_size, projection_size, bias=False)
        self.k_proj = nn.Linear(args.hidden_size, projection_size, bias=False)
        self.v_proj = nn.Linear(args.hidden_size, projection_size, bias=False)
        self.q_conv1d = DepthwiseConv1d(
            projection_size, args.short_conv_kernel_size
        )
        self.k_conv1d = DepthwiseConv1d(
            projection_size, args.short_conv_kernel_size
        )
        self.v_conv1d = DepthwiseConv1d(
            projection_size, args.short_conv_kernel_size
        )
        self.A_log = mx.zeros((self.num_attention_heads,), dtype=mx.float32)
        self.dt_bias = mx.zeros((projection_size,), dtype=mx.float32)
        self.f_proj = nn.Linear(args.hidden_size, projection_size, bias=False)
        self.b_proj = nn.Linear(args.hidden_size, self.num_attention_heads, bias=False)
        self.g_proj = nn.Linear(args.hidden_size, projection_size, bias=False)
        self.o_norm = GatedRMSNorm(self.head_dim, args.rms_norm_eps)
        self.o_proj = nn.Linear(projection_size, args.hidden_size, bias=False)
        object.__setattr__(self, "_fused_in_bank", None)

    def _fused_in_proj(self, x: mx.array):
        if self.training:
            return None
        mods = (
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.f_proj,
            self.g_proj,
            self.b_proj,
        )
        bank = self._fused_in_bank
        if bank is not None:
            key, fw, fs, fb, pts, bits, gs = bank
            if all(
                m is km
                and m["weight"] is kw
                and m["scales"] is ks
                and m["biases"] is kb
                for m, (km, kw, ks, kb) in zip(mods, key)
            ):
                out = mx.quantized_matmul(
                    x, fw, fs, fb, transpose=True, group_size=gs, bits=bits
                )
                return out, pts
            object.__setattr__(self, "_fused_in_bank", None)
        if not all(
            type(m) is nn.QuantizedLinear and m.mode == "affine" and "bias" not in m
            for m in mods
        ):
            return None
        specs = {
            (m.bits, m.group_size, m.weight.dtype, m.scales.dtype, m.biases.dtype)
            for m in mods
        }
        if len(specs) != 1:
            return None
        pts = []
        acc = 0
        for m in mods[:-1]:
            acc += m.weight.shape[0]
            pts.append(acc)
        fw = mx.concatenate([m.weight for m in mods], axis=0)
        fs = mx.concatenate([m.scales for m in mods], axis=0)
        fb = mx.concatenate([m.biases for m in mods], axis=0)
        mx.eval(fw, fs, fb)
        for field, arr in (("weight", fw), ("scales", fs), ("biases", fb)):
            for m, view in zip(mods, mx.split(arr, pts, axis=0)):
                m[field] = view
        mx.clear_cache()
        bits, gs = int(mods[0].bits), int(mods[0].group_size)
        key = tuple((m, m["weight"], m["scales"], m["biases"]) for m in mods)
        object.__setattr__(self, "_fused_in_bank", (key, fw, fs, fb, pts, bits, gs))
        out = mx.quantized_matmul(
            x, fw, fs, fb, transpose=True, group_size=gs, bits=bits
        )
        return out, pts

    def _fused_kda_step(
        self,
        proj: mx.array,
        state: Tuple[Optional[mx.array], ...],
        *,
        compute_y: bool,
    ):
        if not self.safe_gate or self.lower_bound is None:
            return None
        return bailing_kda_decode_step(
            proj,
            self.q_conv1d.weight,
            self.k_conv1d.weight,
            self.v_conv1d.weight,
            self.A_log,
            self.dt_bias,
            self.o_norm.weight,
            state,
            heads=self.num_attention_heads,
            head_dim=self.head_dim,
            norm_eps=self.o_norm.eps,
            lower_bound=self.lower_bound,
            compute_y=compute_y,
            fp32_beta=self.fp32_beta,
        )

    def _replay_fused(
        self,
        proj: mx.array,
        pts: list,
        state: Tuple[Optional[mx.array], ...],
    ) -> Tuple[mx.array, ...]:
        fused = self._fused_kda_step(proj, state, compute_y=False)
        if fused is not None:
            return fused[1]
        x_q, x_k, x_v, f, _, beta = mx.split(proj, pts, axis=-1)
        return self._process_chunk(x_q, x_k, x_v, f, beta, state, None, None)[1]

    def _process_chunk(
        self,
        x_q: mx.array,
        x_k: mx.array,
        x_v: mx.array,
        f: mx.array,
        beta: mx.array,
        state: Tuple[Optional[mx.array], ...],
        mask: Optional[mx.array],
        lengths: Optional[mx.array],
    ) -> Tuple[mx.array, Tuple[mx.array, ...]]:
        """Returns the new state in cache slot order."""
        B, L, _ = x_q.shape
        recurrent_state, conv_q, conv_k, conv_v = state
        q, conv_q = self.q_conv1d(x_q, conv_q, mask, lengths)
        k, conv_k = self.k_conv1d(x_k, conv_k, mask, lengths)
        v, conv_v = self.v_conv1d(x_v, conv_v, mask, lengths)
        q = q.reshape(B, L, self.num_attention_heads, self.head_dim)
        k = k.reshape(B, L, self.num_attention_heads, self.head_dim)
        v = v.reshape(B, L, self.num_attention_heads, self.head_dim)
        f = f.reshape(B, L, self.num_attention_heads, self.head_dim)

        output, recurrent_state = recurrent_kda(
            q,
            k,
            v,
            f,
            beta.astype(mx.float32) if self.fp32_beta else beta,
            self.A_log,
            self.dt_bias,
            recurrent_state,
            safe_gate=self.safe_gate,
            lower_bound=self.lower_bound,
            mask=mask,
        )
        return output, (recurrent_state, conv_q, conv_k, conv_v)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        offset: int = 0,
        n_confirmed: int = 0,
        verify: bool = False,
    ) -> mx.array:
        B, L, _ = x.shape

        # Keep each recurrent tensor in its own ArraysCache slot. The source
        # branch stores one tuple in one slot, but pinned mlx-lm batches by
        # indexing/merging slots individually; a tuple there breaks every
        # BatchGenerator prompt-to-decode transition. Prefixes created by the
        # source branch may still restore as a one-slot cache, so migrate that
        # legacy layout in place before external prefill reuses it.
        state = None
        if cache is not None:
            slots = list(cache.cache)
            if len(slots) == 1:
                legacy_state = slots[0]
                if legacy_state is None:
                    slots = [None] * 4
                elif isinstance(legacy_state, (list, tuple)) and len(legacy_state) == 4:
                    slots = list(legacy_state)
                else:
                    raise ValueError(
                        "Invalid bailing_hybrid recurrent cache: expected a "
                        "four-tensor legacy state"
                    )
                cache.cache = slots
            if len(slots) != 4:
                raise ValueError(
                    "Invalid bailing_hybrid recurrent cache: expected 4 slots, "
                    f"got {len(slots)}"
                )
            state = tuple(slots)
        if state is None:
            state = (None,) * 4

        lengths = cache.lengths if cache is not None else None
        if lengths is not None:
            # ``ArraysCache.merge`` initializes ``left_padding`` even for an
            # empty cache, and its generic ``make_mask`` checks that field
            # before ``lengths``. During right-padded prompt batches the
            # resulting all-true mask would advance the recurrent state over
            # padding. The current chunk lengths are authoritative here.
            mask = mx.arange(L)[None, :] < lengths[:, None]
        fused_in = self._fused_in_proj(x) if L <= _ABSORBED_MAX_L else None
        fused_kda = None
        if fused_in is not None and mask is None and lengths is None:
            fused_kda = self._fused_kda_step(fused_in[0], state, compute_y=True)

        if fused_kda is not None:
            output, next_state = fused_kda
            stash = ("fused", fused_in[0], fused_in[1])
        else:
            if fused_in is not None:
                proj, pts = fused_in
                x_q, x_k, x_v, f, g, beta = mx.split(proj, pts, axis=-1)
                inputs = (x_q, x_k, x_v, f, beta)
                stash = ("fused", proj, pts)
            elif verify:
                inputs = tuple(
                    _verify_linear(m, x)
                    for m in (
                        self.q_proj,
                        self.k_proj,
                        self.v_proj,
                        self.f_proj,
                        self.b_proj,
                    )
                )
                g = _verify_linear(self.g_proj, x)
                # The state-only kernel does not change the verified output path.
                stash = (
                    (*inputs, g)
                    if self.fp32_beta and x.dtype == mx.bfloat16
                    else inputs
                )
            else:
                inputs = (
                    self.q_proj(x),
                    self.k_proj(x),
                    self.v_proj(x),
                    self.f_proj(x),
                    self.b_proj(x),
                )
                g = None
                stash = inputs
            output, next_state = self._process_chunk(*inputs, state, mask, lengths)
            gate = (self.g_proj(x) if g is None else g).reshape(
                B, L, self.num_attention_heads, self.head_dim
            )
            output = self.o_norm(output, gate).reshape(B, L, -1)

        if cache is not None:
            if 0 < n_confirmed < L:
                # Kept for mtp_partial_rollback to replay the accepted prefix.
                cache.rollback_state = state
                cache._mtp_draft_stash = stash
            for slot, value in enumerate(next_state):
                cache[slot] = value
            cache.advance(L)

        return _verify_linear(self.o_proj, output) if verify else self.o_proj(output)


def group_expert_select(
    gates: mx.array,
    e_score_correction_bias: Optional[mx.array],
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    score_function: str,
) -> Tuple[mx.array, mx.array]:
    in_type = gates.dtype
    if score_function == "sigmoid":
        scores = mx.sigmoid(gates.astype(mx.float32))
    else:
        scores = mx.softmax(gates.astype(mx.float32), axis=-1)
    orig_scores = scores
    if e_score_correction_bias is not None:
        scores = scores + e_score_correction_bias
    if n_group > topk_group:
        scores = mx.unflatten(scores, axis=-1, shape=(n_group, -1))
        group_scores = mx.topk(scores, 2, axis=-1).sum(axis=-1, keepdims=True)
        k = n_group - topk_group
        group_idx = mx.argpartition(group_scores, kth=k - 1, axis=-2)[..., :k, :]
        scores = mx.put_along_axis(
            scores, mx.stop_gradient(group_idx), mx.array(-mx.inf), axis=-2
        )
        scores = mx.flatten(scores, -2, -1)

    inds = mx.argpartition(-scores, kth=top_k - 1, axis=-1)[..., :top_k]
    scores = mx.take_along_axis(orig_scores, inds, axis=-1)
    if top_k > 1 and norm_topk_prob:
        scores = scores / (scores.sum(axis=-1, keepdims=True) + 1e-20)
    scores = scores * routed_scaling_factor
    return inds, scores.astype(in_type)


class Gate(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.n_group = args.n_group
        self.topk_group = args.topk_group
        self.norm_topk_prob = args.norm_topk_prob
        self.routed_scaling_factor = args.routed_scaling_factor
        self.score_function = args.score_function
        self.fp32_router = args.fp32_router

        self.gate_proj = nn.Linear(args.hidden_size, args.num_experts, bias=False)
        self.expert_bias = (
            mx.zeros((args.num_experts,))
            if args.moe_router_enable_expert_bias
            else None
        )

    def __call__(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        return group_expert_select(
            self.gate_proj(x.astype(mx.float32) if self.fp32_router else x),
            self.expert_bias,
            self.top_k,
            self.n_group,
            self.topk_group,
            self.routed_scaling_factor,
            self.norm_topk_prob,
            self.score_function,
        )


def _prefill_experts(glu, x, ids, weights):
    rotated = glu.oqh_rotated_input(x)
    tokens, row_map, idx, inverse = sort_routes(mx.expand_dims(rotated, (-2, -3)), ids)
    routed = None
    if "rscale" in glu.gate_proj and "rscale" in glu.up_proj:
        gu = [
            m5_gather_qmm.sorted_gather_qmm_rows(
                tokens,
                row_map,
                proj.weight,
                proj.rscale,
                None,
                idx,
                group_size=64,
                bits=proj.bits,
                mode="oqh",
            )
            for proj in (glu.gate_proj, glu.up_proj)
        ]
        if all(y is not None for y in gu):
            down = glu.down_proj
            act = oqh_fast.act_pair_had(*gu, down.signs, down.block, glu._oqh_limit)
            routed = down.matmul_rotated(act, idx, sorted_indices=True)
    if routed is None:
        routed = glu.oqh_experts(tokens[row_map], idx, sorted_indices=True)
    return weighted_sum(routed, inverse, weights)


class SparseMoeBlock(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int = 0):
        super().__init__()
        self.num_experts_per_tok = args.num_experts_per_tok
        self.switch_mlp = SwitchGLU(
            args.hidden_size,
            args.moe_intermediate_size,
            args.num_experts,
            bias=args.use_bias,
        )
        expert_limit = layer_swiglu_limit(args.expert_swiglu_limit_list, layer_idx)
        if expert_limit:
            self.switch_mlp.activation = ClampedSwiGLU(expert_limit)
        self.gate = Gate(args)
        shared_limit = layer_swiglu_limit(
            args.share_expert_swiglu_limit_list, layer_idx
        )
        self.shared_experts = (
            MLP(
                args,
                intermediate_size=args.moe_intermediate_size * args.num_shared_experts,
                swiglu_limit=shared_limit,
            )
            if args.num_shared_experts > 0
            else None
        )

    def __call__(self, x: mx.array, *, verify=False) -> mx.array:
        if verify:
            routes = [self.gate(row) for row in mx.split(x, x.shape[1], axis=1)]
            topk_idx, topk_weight = (
                mx.concatenate(group, axis=1) for group in zip(*routes)
            )
        else:
            topk_idx, topk_weight = self.gate(x)
        if (
            x.shape[-2] >= 512
            and x.shape[-1] % 4 == 0
            and not self.training
            and self.gate.fp32_router
            and self.num_experts_per_tok == 8
            and x.dtype == mx.bfloat16
            and topk_weight.dtype == mx.float32
            and hasattr(self.switch_mlp, "oqh_experts")
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        ):
            out = _prefill_experts(self.switch_mlp, x, topk_idx, topk_weight)
        else:
            out = self.switch_mlp(x, topk_idx)
            out = (out * topk_weight[..., None]).sum(axis=-2).astype(out.dtype)
        if self.shared_experts is not None:
            out = out + (
                self.shared_experts(x, verify=True)
                if verify
                else self.shared_experts(x)
            )
        return out


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        n_layers = args.num_hidden_layers
        group = args.layer_group_size
        if isinstance(group, list):
            self.is_global = group[layer_idx] == 0
        else:
            self.is_global = (layer_idx + 1) % group == 0 or layer_idx >= (
                n_layers // group
            ) * group

        if self.is_global:
            self.attention = MultiLatentAttention(args)
        else:
            self.attention = LinearAttention(args, layer_idx=layer_idx)

        if args.num_experts is not None and layer_idx >= args.first_k_dense_replace:
            self.mlp = SparseMoeBlock(args, layer_idx=layer_idx)
        else:
            self.mlp = MLP(args)

        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        offset: int = 0,
        n_confirmed: int = 0,
        rotary: Optional[Rotary] = None,
        verify: bool = False,
    ) -> mx.array:
        if verify and self.is_global:
            index = self.attention.indexer
            z = self.input_layernorm(x)
            if cache.size() + 1 >= (index.budget + 1) * index.ratio:
                r = self.attention(z, mask, cache, rotary, verify=True)
            else:
                # A block straddling the dense/sparse boundary must switch on
                # the same row as single-token decode, including M-RoPE offsets.
                rows = []
                for t, row in enumerate(mx.split(z, x.shape[1], axis=1)):
                    pos = None if rotary is None else rotary + t
                    row_mask = create_attention_mask(row, cache, return_array=True)
                    rows.append(self.attention(row, row_mask, cache, pos))
                r = mx.concatenate(rows, axis=1)
        elif self.is_global:
            r = self.attention(self.input_layernorm(x), mask, cache, rotary)
        else:
            r = self.attention(
                self.input_layernorm(x),
                mask,
                cache,
                offset=offset,
                n_confirmed=n_confirmed,
                verify=verify,
            )
        h = x + r
        z = self.post_attention_layernorm(h)
        r = self.mlp(z, verify=True) if verify else self.mlp(z)
        return h + r


class MTPLayer(DecoderLayer):
    """Ling's nextn layer; names match ``model.layers.<num_hidden_layers>.*``."""

    def __init__(self, args: ModelArgs):
        # The index past the last layer group builds MLA + sparse MoE.
        super().__init__(args, layer_idx=args.num_hidden_layers)
        dims = args.hidden_size
        self.enorm = nn.RMSNorm(dims, eps=args.rms_norm_eps)
        self.hnorm = nn.RMSNorm(dims, eps=args.rms_norm_eps)
        self.eh_proj = nn.Linear(2 * dims, dims, bias=False)
        self.final_layernorm = nn.RMSNorm(dims, eps=args.rms_norm_eps)

    def __call__(
        self,
        h: mx.array,
        embeds: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        rotary: Optional[Rotary] = None,
    ) -> mx.array:
        x = self.eh_proj(mx.concatenate([self.enorm(embeds), self.hnorm(h)], axis=-1))
        return self.final_layernorm(super().__call__(x, mask, cache, rotary=rotary))


class LanguageModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.word_embeddings = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            DecoderLayer(args, layer_idx=i) for i in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

        # Find a representative attention layer index for offset/mask sizing.
        self._attn_idx = next(
            (i for i, l in enumerate(self.layers) if l.is_global), 0
        )
        self._gla_idx = next(
            (i for i, l in enumerate(self.layers) if not l.is_global), 0
        )

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
        n_confirmed: int = 0,
        inputs_embeds: Optional[mx.array] = None,
        rotary: Optional[Rotary] = None,
        dspark_features: Optional[list[mx.array]] = None,
    ) -> mx.array:
        h = self.word_embeddings(inputs) if inputs_embeds is None else inputs_embeds

        has_cache = cache is not None
        if cache is None:
            cache = [None] * len(self.layers)

        attn_mask = create_attention_mask(h, cache[self._attn_idx], return_array=True)
        gla_mask = create_ssm_mask(h, cache[self._gla_idx])
        offset = (
            cache[self._attn_idx].offset if cache[self._attn_idx] is not None else 0
        )
        if hasattr(offset, "dtype"):
            offset = offset + 0

        eval_every = (
            _DECODE_EVAL_EVERY if has_cache and h.shape[1] <= _ABSORBED_MAX_L else 0
        )
        n_layers = len(self.layers)
        verify = dspark_features is not None and 0 < n_confirmed < h.shape[1]
        for idx, (layer, c) in enumerate(zip(self.layers, cache)):
            mask = attn_mask if layer.is_global else gla_mask
            h = layer(
                h,
                mask,
                c,
                offset=offset,
                n_confirmed=n_confirmed,
                rotary=rotary,
                verify=verify,
            )
            if dspark_features is not None and idx in (55, 63, 71):
                dspark_features.append(h)
            if eval_every and (idx + 1) % eval_every == 0 and idx + 1 < n_layers:
                mx.async_eval(h)

        return self.norm(h)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = LanguageModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

        n_mtp = int(args.num_nextn_predict_layers or 0)
        self._omlx_mtp_decode_enabled = bool(n_mtp and is_mtp_active())
        if self._omlx_mtp_decode_enabled:
            # Ling ships one nextn layer; deeper drafts chain on it.
            self.mtp = [MTPLayer(args)]
            self._omlx_mtp_chain = True
            self._omlx_mtp_depth = get_mtp_depth()
            self._omlx_mtp_depth_fixed = is_mtp_depth_fixed()
            self._omlx_mtp_head_hidden_normed = True

    def _logits(self, hidden: mx.array, *, verify=False) -> mx.array:
        if self.args.tie_word_embeddings:
            return self.model.word_embeddings.as_linear(hidden)
        if verify:
            return _verify_linear(self.lm_head, hidden)
        return self.lm_head(hidden)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
        return_hidden: bool = False,
        n_confirmed: int = 0,
        inputs_embeds: Optional[mx.array] = None,
        rotary: Optional[Rotary] = None,
        rope_deltas: Optional[mx.array] = None,
    ) -> mx.array:
        dspark = getattr(self, "_omlx_dspark_decode_enabled", False)
        capture = dspark and (
            return_hidden or prompt_priming.capture_eligible(self, cache)
        )
        taps = [] if capture else None
        out = self.model(
            inputs,
            cache,
            n_confirmed=n_confirmed,
            inputs_embeds=inputs_embeds,
            rotary=rotary,
            dspark_features=taps,
        )
        if dspark:
            if return_hidden:
                return self._logits(out, verify=bool(n_confirmed)), mx.concatenate(
                    taps, axis=-1
                )
            if capture:
                deepseek_v4_dspark.capture_prompt(
                    self, inputs, mx.concatenate(taps, axis=-1), cache
                )
            return self._logits(out)
        if return_hidden:
            return self._logits(out), out
        if not n_confirmed and hasattr(self, "mtp"):
            try:
                prompt_priming.maybe_capture(self, inputs, out, cache, rope_deltas)
            except Exception:
                logger.debug("MTP prompt-priming capture failed", exc_info=True)
        return self._logits(out)

    def make_mtp_cache(self):
        return [KVCache() for _ in self.mtp] if hasattr(self, "mtp") else []

    def mtp_forward(
        self,
        h: mx.array,
        input_ids: mx.array,
        cache: Optional[Any] = None,
        return_hidden: bool = False,
        logits_keep: int = 0,
        rotary: Optional[Rotary] = None,
    ):
        """``h`` is the normed trunk hidden, or the head's own output when chaining."""
        layer_cache = cache[0] if cache else None
        mask = create_attention_mask(h, layer_cache, return_array=True)
        out = self.mtp[0](
            h, self.model.word_embeddings(input_ids), mask, layer_cache, rotary
        )
        source = out
        if logits_keep and source.shape[1] > logits_keep:
            source = source[:, -logits_keep:]
        logits = self._logits(source)
        if return_hidden:
            return logits, out
        return logits

    def mtp_partial_rollback(self, cache, accepted: int, num_drafts: int) -> bool:
        """MLA layers trim; KDA layers replay the kept prefix from the stash."""
        layers = self.model.layers
        if len(cache) != len(layers):
            return False
        n_trim = num_drafts - accepted
        if n_trim <= 0:
            return True
        for layer, c in zip(layers, cache):
            if layer.is_global:
                if not (hasattr(c, "is_trimmable") and c.is_trimmable()):
                    return False
            elif (
                getattr(c, "rollback_state", None) is None
                or getattr(c, "_mtp_draft_stash", None) is None
            ):
                return False
        # Build every replay first so an error cannot leave layers out of step.
        keep = accepted + 1
        replayed = {}
        for i, (layer, c) in enumerate(zip(layers, cache)):
            if not layer.is_global:
                stash = c._mtp_draft_stash
                if len(stash) == 3 and stash[0] == "fused":
                    replayed[i] = layer.attention._replay_fused(
                        stash[1][:, :keep], stash[2], c.rollback_state
                    )
                else:
                    inputs = [x[:, :keep] for x in stash]
                    if len(inputs) == 6:
                        gate = inputs.pop()
                        packed = mx.concatenate([*inputs[:4], gate, inputs[4]], axis=-1)
                        result = layer.attention._fused_kda_step(
                            packed, c.rollback_state, compute_y=False
                        )
                        if result is not None:
                            replayed[i] = result[1]
                            continue
                    replayed[i] = layer.attention._process_chunk(
                        *inputs, c.rollback_state, None, None
                    )[1]
        for i, c in enumerate(cache):
            if i not in replayed:
                c.trim(n_trim)
                continue
            for slot, value in enumerate(replayed[i]):
                c[slot] = value
            c.rollback_state = None
            c._mtp_draft_stash = None
        return True

    def sanitize(self, weights):
        n_layers = self.args.num_hidden_layers
        nextn_prefix = f"model.layers.{n_layers}."
        if hasattr(self, "mtp") and not any(
            k.startswith((nextn_prefix, "mtp.")) for k in weights
        ):
            # Some exports declare the nextn layer but ship no weights for it.
            del self.mtp
            self._omlx_mtp_decode_enabled = False
        if not hasattr(self, "mtp"):
            weights = {k: v for k, v in weights.items() if not k.startswith("mtp.")}
            return self._sanitize_layers(weights, n_layers)
        if not any(k.startswith(nextn_prefix) for k in weights):
            return self._sanitize_layers(weights, n_layers)  # oQ output: mtp.0.*
        weights = self._sanitize_layers(weights, n_layers + 1)
        return {
            ("mtp.0." + k[len(nextn_prefix) :] if k.startswith(nextn_prefix) else k): v
            for k, v in weights.items()
        }

    def _sanitize_layers(self, weights, n_layers):
        # Drop MTP and any extra non-base layers (Ling 2.6 has 1 MTP layer
        # appended after num_hidden_layers; deletes weights for those).
        weights = {
            k: v
            for k, v in weights.items()
            if not (
                k.startswith("model.layers.")
                and k.split(".")[2].isdigit()
                and int(k.split(".")[2]) >= n_layers
            )
        }

        if self.args.tie_word_embeddings:
            weights.pop("lm_head.weight", None)

        for l in range(n_layers):
            prefix = f"model.layers.{l}"

            # MoE expert stacking + gate remap
            if l >= self.args.first_k_dense_replace:
                for m in ["gate_proj", "down_proj", "up_proj"]:
                    for k in ["weight", "scales", "biases", "weight_scale_inv"]:
                        if f"{prefix}.mlp.experts.0.{m}.{k}" in weights:
                            stacked = [
                                weights.pop(f"{prefix}.mlp.experts.{e}.{m}.{k}")
                                for e in range(self.args.num_experts)
                            ]
                            weights[f"{prefix}.mlp.switch_mlp.{m}.{k}"] = mx.stack(
                                stacked
                            )

                for suffix in (
                    "weight",
                    "bias",
                    "scales",
                    "biases",
                    "weight_scale_inv",
                ):
                    source = f"{prefix}.mlp.gate.{suffix}"
                    if source in weights:
                        weights[f"{prefix}.mlp.gate.gate_proj.{suffix}"] = weights.pop(
                            source
                        )

            # MLA kv_b_proj split for global attention layers.
            kv_b_key = f"{prefix}.attention.kv_b_proj.weight"
            if kv_b_key in weights:
                v = weights.pop(kv_b_key)
                # The split halves carry no scale sidecar (Ling 3.1 FP8).
                scale_key = f"{kv_b_key}_scale_inv"
                if scale_key in weights and v.dtype == mx.uint8:
                    v = self._dequantize_fp8_block(
                        kv_b_key, v, weights.pop(scale_key)
                    )
                head_dim = self.args.qk_nope_head_dim + self.args.v_head_dim
                num_heads = self.args.num_attention_heads
                v = v.reshape(num_heads, head_dim, -1)
                wk = mx.contiguous(
                    v[:, : self.args.qk_nope_head_dim, :].swapaxes(-1, -2)
                )
                wv = mx.contiguous(v[:, self.args.qk_nope_head_dim :, :])
                weights[f"{prefix}.attention.embed_q.weight"] = wk
                weights[f"{prefix}.attention.unembed_out.weight"] = wv

        return self._convert_fp8_block_weights(weights)

    def _dequantize_fp8_block(self, weight_key, weight, scale):
        quantization_config = self.args.quantization_config or {}
        block_size = quantization_config.get("weight_block_size", (128, 128))
        if not isinstance(block_size, (list, tuple)) or len(block_size) != 2:
            block_size = (128, 128)
        block_rows, block_cols = (int(block_size[0]), int(block_size[1]))

        if scale.dtype == mx.uint8:
            scale = mx.power(
                mx.array(2.0, dtype=mx.float32),
                scale.astype(mx.float32) - 127.0,
            )
        else:
            scale = scale.astype(mx.float32)
        weight = mx.from_fp8(weight, dtype=mx.float32)
        out_dim, in_dim = weight.shape[-2:]
        target_out = scale.shape[-2] * block_rows
        target_in = scale.shape[-1] * block_cols
        if target_out < out_dim or target_in < in_dim:
            raise ValueError(
                f"Invalid FP8 block scale for {weight_key}: weight "
                f"{weight.shape}, scale {scale.shape}, block {block_size}"
            )

        pad_out = target_out - out_dim
        pad_in = target_in - in_dim
        if pad_out or pad_in:
            padding = [(0, 0)] * (weight.ndim - 2)
            padding.extend(((0, pad_out), (0, pad_in)))
            weight = mx.pad(weight, padding)

        lead = weight.shape[:-2]
        weight = weight.reshape(
            *lead,
            scale.shape[-2],
            block_rows,
            scale.shape[-1],
            block_cols,
        )
        weight = weight * scale[..., :, None, :, None]
        weight = weight.reshape(*lead, target_out, target_in)
        return weight[..., :out_dim, :in_dim].astype(mx.bfloat16)

    def _convert_fp8_block_weights(self, weights):
        """Convert Ling's published FP8 and MXFP4 tensor layouts for MLX.

        Published FP8 checkpoints use a float32 ``weight_scale_inv`` grid,
        normally with 128x128 blocks. Metal cannot multiply that layout
        directly. Converting one stacked tensor at a time keeps peak memory
        bounded while preserving the checkpoint's compact runtime footprint.

        The mixed FP4 checkpoint stores routed experts as two packed E2M1
        values per int8 byte with one E8M0 scale per 32 logical values. That is
        MLX's native MXFP4 layout, so only reinterpret the packed bytes and
        rename the scale sidecar instead of dequantizing the experts.
        """
        quantization_config = self.args.quantization_config or {}
        scale_keys = [key for key in weights if key.endswith(".weight_scale_inv")]
        for scale_key in scale_keys:
            weight_key = scale_key[: -len("_scale_inv")]
            if weight_key not in weights:
                continue

            source_weight = weights[weight_key]
            is_routed_mxfp4 = (
                quantization_config.get("routed_experts_quant_method") == "mxfp4"
                and ".mlp.switch_mlp." in weight_key
                and source_weight.dtype == mx.int8
            )
            if is_routed_mxfp4:
                scale = weights.pop(scale_key)
                packed = weights.pop(weight_key).view(mx.uint32)
                base = weight_key[: -len("weight")]
                weights[weight_key] = packed
                weights[f"{base}scales"] = scale
                mx.eval(packed, scale)
                continue

            if source_weight.dtype != mx.uint8:
                continue

            weight = self._dequantize_fp8_block(
                weight_key, weights.pop(weight_key), weights.pop(scale_key)
            )
            quantized, scales, biases = mx.quantize(weight, group_size=64, bits=8)
            weights[weight_key] = quantized
            base = weight_key[: -len("weight")]
            weights[f"{base}scales"] = scales
            weights[f"{base}biases"] = biases
            mx.eval(quantized, scales, biases)
            mx.clear_cache()

        return weights

    @property
    def quant_predicate(self):
        def predicate(path, _):
            if path.endswith("mlp.gate.gate_proj"):
                if self.args.fp32_router:
                    return False
                return {"group_size": 64, "bits": 8}
            return True

        return predicate

    @property
    def cast_predicate(self):
        def predicate(k):
            return "expert_bias" not in k

        return predicate

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        caches = []
        for l in self.layers:
            if l.is_global:
                caches.append(KVCache())
            else:
                caches.append(ArraysCache(size=4))
        return caches
