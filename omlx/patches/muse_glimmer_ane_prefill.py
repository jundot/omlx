# SPDX-License-Identifier: Apache-2.0
"""Opt-in ANE/GPU hybrid prefill for Meta Muse Glimmer 1.5 (e.g. 30B dense).

Implements a Causal 2-Chunk Half-Layer Stagger pipeline plus single-chunk ANE
prefill over Muse Glimmer's dense Transformer layers (sliding + full attention
with gated attention output and large SwiGLU MLPs), supporting 4-, 5-, 6-, and
8-bit affine checkpoints (``group_size`` 32/64/128, including mixed-bit):

- **Attention offload on ANE (``gdn`` / ``gdn_fraction``):**
  - ``gdn=True, gdn_fraction >= 0.75`` (default): offloads stacked
    ``[q_proj, gate_proj]`` (e.g. ``6656 -> 8192``) while keeping tiny
    ``k_proj`` and ``v_proj`` (``256`` dims each) on GPU so KV caches remain
    100% GPU-exact and logit KL stays on par with GPU self-variance.
  - ``gdn=True, 0.0 < gdn_fraction < 0.75``: offloads ``gate_proj`` only.
  - ``gdn=False`` or ``gdn_fraction == 0.0``: keeps all attention on GPU.
- **Dense SwiGLU MLP offload on ANE (``fraction``):**
  - Offloads ``fraction`` (default ``0.65``) of ``gate_proj`` + ``up_proj``
    hidden channels to ANE (fused via ``ane_dual_consume(..., fuse_swiglu=True)``)
    while the GPU computes the remaining ``1 - fraction`` suffix + ``down_proj``
    (using oMLX's native ``affine_qmm_t`` tile when available).
- **Causal 2-Chunk Half-Layer Stagger (``L in [T + T//4, 2*T]``):**
  - Supports both Dual-ANE (``ane_instance=1, 2``) and Single-ANE
    (``ane_instance=0``), with automatic Single-ANE fallback.
  - Strictly preserves chunk-0-before-chunk-1 causality on every sliding
    ``RotatingKVCache`` and full ``KVCache`` update.
  - Token-local right-padding for near-full tails (e.g. ``4095`` / ``8191``)
    slices back to exact real tokens before GPU attention/KV/down_proj.
- **Single-chunk reuse (``L in [0.95*T, T]`` or ``causal_pipeline=False``):**
  - Reuses the exact same compiled ANE banks with zero extra ANE memory.
- Works on both pre-NAX (M1–M4) and NAX (M5+) GPUs, across single-ANE and
  dual-ANE Macs; GPU matmuls route through NAX-capable ``affine_q{bits}_qmm_t``
  or stock MLX ``mx.quantized_matmul`` on M5+.
- Decode (``L=1``), ``row_exact_mode`` verify, and multimodal ``inputs_embeds``
  bypass ANE completely.
"""

from __future__ import annotations

import gc
import logging
import time
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ..custom_kernels.nax import is_nax_available
from ..custom_kernels.quant_matmul import ane as ane_fast
from ..custom_kernels.quant_matmul import fast as qmm_fast
from .qwen35_ane_prefill import (
    _ANE_BANK_RETRY_SETTLE_SECONDS,
    _ane_bank_memory_headroom_ok,
)

logger = logging.getLogger(__name__)

_MIN_SEQUENCE_LENGTH = 1024
_SEQUENCE_ALIGNMENT = 64
_DEFAULT_NEAR_FULL_TAIL_SLACK = 64
_MAX_PROCS_PER_BANK = 256
_MAX_BANK_BYTES = 1536 << 20
_MIN_BANK_BYTES = 256 << 20
_QMM_VARIANT = 8


def _resolve_tail_padding_min_tokens(
    sequence_length: int, tail_padding_min_tokens: int | None
) -> int:
    """Resolve tokenwise tail-padding threshold for ``sequence_length``."""
    if tail_padding_min_tokens is None:
        return max(
            int(sequence_length * 0.95),
            sequence_length - _DEFAULT_NEAR_FULL_TAIL_SLACK,
        )
    threshold = int(tail_padding_min_tokens)
    if not 0 <= threshold < sequence_length:
        raise ValueError(
            "Muse Glimmer ANE tail_padding_min_tokens must be in "
            f"[0, {sequence_length}), got {threshold}"
        )
    return threshold


def _unwrap_language_model(model: Any) -> Any:
    for attr in ("language_model", "_language_model"):
        inner = getattr(model, attr, None)
        if inner is not None:
            return inner
    return model


def _iter_glimmer_layers(model: Any) -> list[Any]:
    lang = _unwrap_language_model(model)
    inner = getattr(lang, "model", None)
    layers = getattr(inner, "layers", None)
    return list(layers) if layers is not None else []


def _is_eligible_affine_linear(linear: Any) -> bool:
    return (
        isinstance(linear, nn.QuantizedLinear)
        and getattr(linear, "mode", "affine") == "affine"
        and int(getattr(linear, "bits", 0)) in (4, 5, 6, 8)
        and int(getattr(linear, "group_size", 0)) in (32, 64, 128)
        and "bias" not in linear
        and getattr(linear, "scales", None) is not None
        and linear.scales.dtype in (mx.bfloat16, mx.float16)
        and linear.weight.ndim == 2
        and linear.weight.shape[0] >= 64
    )


def _dequantize_full_f32(linear: nn.QuantizedLinear) -> mx.array:
    w = mx.dequantize(
        linear.weight,
        linear.scales,
        linear.biases,
        group_size=linear.group_size,
        bits=linear.bits,
        mode=linear.mode,
    ).astype(mx.float32)
    w = mx.contiguous(w)
    mx.eval(w)
    return w


def _dequantize_rows_f32(
    linear: nn.QuantizedLinear, start: int, stop: int
) -> mx.array:
    w = mx.dequantize(
        linear.weight[start:stop],
        linear.scales[start:stop],
        linear.biases[start:stop],
        group_size=linear.group_size,
        bits=linear.bits,
        mode=linear.mode,
    ).astype(mx.float32)
    w = mx.contiguous(w)
    mx.eval(w)
    return w


def _slice_qlinear_rows(
    linear: nn.QuantizedLinear, start: int, stop: int
) -> tuple[mx.array, mx.array, mx.array]:
    w = mx.contiguous(linear.weight[start:stop])
    s = mx.contiguous(linear.scales[start:stop])
    b = mx.contiguous(linear.biases[start:stop])
    mx.eval(w, s, b)
    return w, s, b


def _stack_gate_up(gate_f32: mx.array, up_f32: mx.array) -> mx.array:
    out = mx.contiguous(mx.concatenate([gate_f32, up_f32], axis=0))
    mx.eval(out)
    return out


def _pad_seq_to(x: mx.array, target_len: int) -> mx.array:
    r = int(x.shape[1])
    if r == target_len:
        return mx.contiguous(x)
    return mx.contiguous(mx.pad(x, [(0, 0), (0, target_len - r), (0, 0)]))


def _native_qmm_fn(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    bits: int,
    group_size: int,
) -> Any | None:
    if not qmm_fast.is_native_available():
        return None
    if bits not in (4, 5, 6, 8):
        return None
    if group_size not in (64, 128) or not qmm_fast.qmm_supports_group_size(group_size):
        return None
    if is_nax_available() and (
        group_size == 128 or not qmm_fast.nax_qmm_kernels_built()
    ):
        # Stock MLX uses NAX on M5+. The custom tile ships a NAX kernel only
        # when built with the NAX metallib; let gs=128 and non-NAX builds stay
        # on stock mx.quantized_matmul instead of demoting to classic SIMD.
        return None
    if bits == 8 and int(x.shape[-2]) < 16384:
        return None
    if x.dtype not in (mx.bfloat16, mx.float16):
        return None
    if scales.dtype != x.dtype or biases.dtype != scales.dtype:
        return None
    k_dim = int(x.shape[-1])
    n_dim = int(weight.shape[0])
    if k_dim < 64 or k_dim % 64 != 0 or k_dim % group_size != 0:
        return None
    if n_dim < 64 or n_dim % 64 != 0:
        return None
    name = f"affine_q{bits}_qmm_t"
    if not qmm_fast.has_symbol(name):
        return None
    return getattr(qmm_fast, name, None)


def _qmm_linear(linear: Any, x: mx.array) -> mx.array:
    """Fast GPU affine matmul using native ``affine_q{bits}_qmm_t`` when eligible."""
    if (
        isinstance(linear, nn.QuantizedLinear)
        and getattr(linear, "mode", "affine") == "affine"
        and "bias" not in linear
        and int(x.shape[1]) >= 256
    ):
        bits = int(linear.bits)
        group_size = int(linear.group_size)
        fn = _native_qmm_fn(
            x, linear.weight, linear.scales, linear.biases, bits, group_size
        )
        if fn is not None:
            return fn(
                x,
                linear.weight,
                linear.scales,
                linear.biases,
                variant=_QMM_VARIANT,
                group_size=group_size,
            )
    return linear(x)


def _qmm_slice(
    x: mx.array,
    w: mx.array,
    s: mx.array,
    b: mx.array,
    bits: int,
    group_size: int,
) -> mx.array:
    if int(x.shape[1]) >= 256:
        fn = _native_qmm_fn(x, w, s, b, bits, group_size)
        if fn is not None:
            return fn(
                x,
                w,
                s,
                b,
                variant=_QMM_VARIANT,
                group_size=group_size,
            )
    return mx.quantized_matmul(
        x, w, s, b, transpose=True, group_size=group_size, bits=bits
    )


@dataclass(frozen=True)
class _GlimmerAttnEntry:
    """Compiled ANE bank pair for one Glimmer layer's attention projection."""

    model0: Any
    model1: Any
    mode: str  # "q_gate" or "gate_only"
    q_dim: int


@dataclass(frozen=True)
class _GlimmerMLPEntry:
    """Compiled ANE bank pair + optional GPU suffix for one Glimmer layer's MLP."""

    model0: Any
    model1: Any
    ane_hidden: int
    total_hidden: int
    gpu_gate: tuple[mx.array, mx.array, mx.array, int, int] | None
    gpu_up: tuple[mx.array, mx.array, mx.array, int, int] | None


@dataclass
class _GlimmerCausalPipelineConfig:
    """Runtime ANE prefill state attached to a Muse Glimmer model.

    Named ``_omlx_ane_causal_pipeline_config`` so
    ``Scheduler._detect_qwen35_ane_causal_prefill_floor`` and the ANE tuner
    detect it automatically.
    """

    sequence_length: int
    attn_map: dict[int, _GlimmerAttnEntry]
    mlp_map: dict[int, _GlimmerMLPEntry]
    tail_padding_min_tokens: int = 0
    causal_pipeline: bool = True
    active: bool = True
    attn_q_gate: bool = False
    pairs: int = 0
    single_chunks: int = 0

    def iter_models(self) -> list[Any]:
        models: list[Any] = []
        for entry in self.attn_map.values():
            models.extend([entry.model0, entry.model1])
        for entry in self.mlp_map.values():
            models.extend([entry.model0, entry.model1])
        return models


def _chunk_attention_mask(
    layer: Any,
    h_chunk: mx.array,
    lcache: Any,
    sliding_window: int | None,
) -> Any:
    from mlx_vlm.models.base import create_attention_mask
    from mlx_vlm.models.cache import RotatingKVCache

    if layer.is_sliding:
        if isinstance(lcache, RotatingKVCache):
            return None
        return create_attention_mask(h_chunk, lcache, window_size=sliding_window)
    return create_attention_mask(h_chunk, lcache)


def _run_attn_tail(
    layer: Any,
    x_norm: mx.array,
    proj: mx.array | None,
    lcache: Any,
    entry: _GlimmerAttnEntry | None,
    sliding_window: int | None,
    sdpa_fn: Any,
) -> mx.array:
    attn = layer.self_attn
    mask = _chunk_attention_mask(layer, x_norm, lcache, sliding_window)
    if entry is None or proj is None:
        return attn(x_norm, mask=mask, cache=lcache)

    batch, length, _ = x_norm.shape
    if entry.mode == "q_gate":
        q, gate = mx.split(proj, [entry.q_dim], axis=-1)
    else:
        q = _qmm_linear(attn.q_proj, x_norm)
        gate = proj

    k = _qmm_linear(attn.k_proj, x_norm)
    v = _qmm_linear(attn.v_proj, x_norm)

    queries = attn.qk_norm(q.reshape(batch, length, attn.n_heads, attn.head_dim))
    queries = (queries.astype(mx.float32) * attn.qk_scale_factor).astype(
        queries.dtype
    )
    queries = queries.transpose(0, 2, 1, 3)
    keys = attn.qk_norm(k.reshape(batch, length, attn.n_kv_heads, attn.head_dim))
    keys = keys.transpose(0, 2, 1, 3)
    values = v.reshape(batch, length, attn.n_kv_heads, attn.head_dim)
    values = values.transpose(0, 2, 1, 3)

    if attn.use_rope:
        offset = lcache.offset if lcache is not None else 0
        queries = attn.rope(queries, offset=offset)
        keys = attn.rope(keys, offset=offset)

    if lcache is not None:
        keys, values = lcache.update_and_fetch(keys, values)

    out = sdpa_fn(
        queries,
        keys,
        values,
        cache=lcache,
        scale=attn.scale,
        mask=mask,
        sliding_window=attn.sliding_window,
    )
    out = out.transpose(0, 2, 1, 3).reshape(batch, length, -1)
    out = out * mx.sigmoid(gate)
    return _qmm_linear(attn.o_proj, out)


def _compute_mlp_gpu_suffix(
    mi: mx.array,
    mlp_entry: _GlimmerMLPEntry,
    seq_len: int,
) -> mx.array | None:
    if mlp_entry.gpu_gate is None or mlp_entry.gpu_up is None:
        return None
    gw, gs, gb, gbits, ggs = mlp_entry.gpu_gate
    uw, us, ub, ubits, ugs = mlp_entry.gpu_up
    g_s = _qmm_slice(mi, gw, gs, gb, gbits, ggs)
    u_s = _qmm_slice(mi, uw, us, ub, ubits, ugs)
    suf = mx.contiguous(mx.concatenate([g_s, u_s], axis=-1))
    if int(suf.shape[1]) < seq_len:
        suf = _pad_seq_to(suf, seq_len)
    return suf


def run_glimmer_causal_pair(
    model_inner: Any,
    hidden_states: mx.array,
    layer_caches: list[Any],
    config: _GlimmerCausalPipelineConfig,
) -> mx.array:
    """Execute one ``(T + r)`` block (``T//4 <= r <= T``) via Causal 2-Chunk Stagger."""
    from mlx_vlm.models.muse_glimmer import language as glimmer_lang

    prep_mlp = glimmer_lang._prepare_mlp_input
    finish_mlp = glimmer_lang._finish_mlp
    sdpa_fn = glimmer_lang._attention_sdpa
    sliding_window = getattr(model_inner, "sliding_window", None)

    seq_len = config.sequence_length
    total_len = int(hidden_states.shape[1])
    rem_len = total_len - seq_len
    h0 = mx.contiguous(hidden_states[:, :seq_len])
    h1 = mx.contiguous(hidden_states[:, seq_len:])
    layers = model_inner.layers
    n_layers = len(layers)

    # Prime Layer 0 Chunk 0 attention input on ANE
    xn0 = mx.contiguous(layers[0].input_layernorm(h0))
    ae0 = config.attn_map.get(0)
    tok_a0 = None
    if ae0 is not None:
        tok_a0 = ane_fast.ane_dual_launch(
            xn0, ae0.model0, ae0.model1, slot=0, profile_category=1
        )
        mx.async_eval(tok_a0)

    for i in range(n_layers):
        layer = layers[i]
        lcache = layer_caches[i]
        ae = config.attn_map.get(i)
        me = config.mlp_map.get(i)
        sa0 = (2 * i) & 3
        sa1 = (2 * i + 1) & 3

        # 1. Consume T0 attn -> immediately launch T1 attn on ANE
        if ae is not None and tok_a0 is not None:
            proj0 = ane_fast.ane_dual_consume(
                tok_a0,
                ae.model0,
                ae.model1,
                slot=sa0,
                fuse_swiglu=False,
                profile_category=1,
                output_dtype=xn0.dtype,
            )
        else:
            proj0 = None

        xn1 = mx.contiguous(layer.input_layernorm(h1))
        tok_a1 = None
        if ae is not None:
            xn1_ane = _pad_seq_to(xn1, seq_len)
            tok_a1 = ane_fast.ane_dual_launch(
                xn1_ane, ae.model0, ae.model1, slot=sa1, profile_category=1
            )
            mx.async_eval(tok_a1)

        # 2. GPU runs T0 attention tail + prep_mlp while ANE runs T1 attn
        ao0 = _run_attn_tail(
            layer, xn0, proj0, lcache, ae, sliding_window, sdpa_fn
        )
        h0, mi0 = prep_mlp(
            h0,
            ao0,
            layer.post_attention_layernorm.weight,
            layer.pre_feedforward_layernorm.weight,
            layer.post_attention_layernorm.eps,
            layer.pre_feedforward_layernorm.eps,
        )
        mi0 = mx.contiguous(mi0)

        # 3. Consume T1 attn -> immediately launch T0 MLP gate+up on ANE
        if ae is not None and tok_a1 is not None:
            proj1 = ane_fast.ane_dual_consume(
                tok_a1,
                ae.model0,
                ae.model1,
                slot=sa1,
                fuse_swiglu=False,
                profile_category=1,
                output_dtype=xn1.dtype,
            )
            if rem_len < seq_len:
                proj1 = proj1[:, :rem_len, :]
        else:
            proj1 = None

        tok_m0 = None
        if me is not None:
            tok_m0 = ane_fast.ane_dual_launch(
                mi0, me.model0, me.model1, slot=sa0, profile_category=0
            )
            mx.async_eval(tok_m0)

        # 4. GPU runs T1 attention tail (strictly AFTER T0 cache update) + prep_mlp
        #    + T0 MLP GPU suffix concurrently with ANE(T0 MLP)
        ao1 = _run_attn_tail(
            layer, xn1, proj1, lcache, ae, sliding_window, sdpa_fn
        )
        h1, mi1 = prep_mlp(
            h1,
            ao1,
            layer.post_attention_layernorm.weight,
            layer.pre_feedforward_layernorm.weight,
            layer.post_attention_layernorm.eps,
            layer.pre_feedforward_layernorm.eps,
        )
        mi1 = mx.contiguous(mi1)

        if me is not None:
            suf0 = _compute_mlp_gpu_suffix(mi0, me, seq_len)
            if suf0 is not None:
                mx.async_eval(suf0)
            # 5. Consume T0 MLP gate+up -> immediately launch T1 MLP gate+up on ANE
            act0 = ane_fast.ane_dual_consume(
                tok_m0,
                me.model0,
                me.model1,
                slot=sa0,
                fuse_swiglu=True,
                profile_category=0,
                gpu_suffix=suf0,
                output_dtype=mi0.dtype,
            )
            mi1_ane = _pad_seq_to(mi1, seq_len)
            tok_m1 = ane_fast.ane_dual_launch(
                mi1_ane, me.model0, me.model1, slot=sa1, profile_category=0
            )
            mx.async_eval(tok_m1)

            # 6. GPU runs T0 down_proj + finish_mlp + T1 MLP GPU suffix concurrently with ANE(T1 MLP)
            h0 = finish_mlp(
                h0,
                _qmm_linear(layer.mlp.down_proj, act0),
                layer.post_feedforward_layernorm.weight,
                layer.post_feedforward_layernorm.eps,
            )
            suf1 = _compute_mlp_gpu_suffix(mi1, me, seq_len)
            if suf1 is not None:
                mx.async_eval(suf1)

            # 7. Consume T1 MLP gate+up -> immediately launch next-layer T0 attn on ANE
            act1 = ane_fast.ane_dual_consume(
                tok_m1,
                me.model0,
                me.model1,
                slot=sa1,
                fuse_swiglu=True,
                profile_category=0,
                gpu_suffix=suf1,
                output_dtype=mi1.dtype,
            )
            if rem_len < seq_len:
                act1 = act1[:, :rem_len, :]
            if i + 1 < n_layers:
                xn0 = mx.contiguous(layers[i + 1].input_layernorm(h0))
                next_ae = config.attn_map.get(i + 1)
                if next_ae is not None:
                    tok_a0 = ane_fast.ane_dual_launch(
                        xn0,
                        next_ae.model0,
                        next_ae.model1,
                        slot=(2 * (i + 1)) & 3,
                        profile_category=1,
                    )
                    mx.async_eval(tok_a0)
                else:
                    tok_a0 = None

            # 8. GPU runs T1 down_proj + finish_mlp concurrently with ANE(next T0 attn)
            h1 = finish_mlp(
                h1,
                _qmm_linear(layer.mlp.down_proj, act1),
                layer.post_feedforward_layernorm.weight,
                layer.post_feedforward_layernorm.eps,
            )
        else:
            h0 = finish_mlp(
                h0,
                layer.mlp(mi0),
                layer.post_feedforward_layernorm.weight,
                layer.post_feedforward_layernorm.eps,
            )
            if i + 1 < n_layers:
                xn0 = mx.contiguous(layers[i + 1].input_layernorm(h0))
                next_ae = config.attn_map.get(i + 1)
                if next_ae is not None:
                    tok_a0 = ane_fast.ane_dual_launch(
                        xn0,
                        next_ae.model0,
                        next_ae.model1,
                        slot=(2 * (i + 1)) & 3,
                        profile_category=1,
                    )
                    mx.async_eval(tok_a0)
                else:
                    tok_a0 = None
            h1 = finish_mlp(
                h1,
                layer.mlp(mi1),
                layer.post_feedforward_layernorm.weight,
                layer.post_feedforward_layernorm.eps,
            )
        mx.async_eval(h0, h1)

    config.pairs += 1
    return model_inner.norm(mx.concatenate([h0, h1], axis=1))


def run_glimmer_single_chunk(
    model_inner: Any,
    hidden_states: mx.array,
    layer_caches: list[Any],
    config: _GlimmerCausalPipelineConfig,
) -> mx.array:
    """Execute one single chunk (``0.95*T <= L <= T``) reusing the compiled banks."""
    from mlx_vlm.models.muse_glimmer import language as glimmer_lang

    prep_mlp = glimmer_lang._prepare_mlp_input
    finish_mlp = glimmer_lang._finish_mlp
    sdpa_fn = glimmer_lang._attention_sdpa
    sliding_window = getattr(model_inner, "sliding_window", None)

    seq_len = config.sequence_length
    real_len = int(hidden_states.shape[1])
    h = mx.contiguous(hidden_states)

    for i, (layer, lcache) in enumerate(
        zip(model_inner.layers, layer_caches, strict=False)
    ):
        ae = config.attn_map.get(i)
        me = config.mlp_map.get(i)
        slot = i & 3

        xn = mx.contiguous(layer.input_layernorm(h))
        if ae is not None:
            xn_ane = _pad_seq_to(xn, seq_len)
            tok_a = ane_fast.ane_dual_launch(
                xn_ane, ae.model0, ae.model1, slot=slot, profile_category=1
            )
            mx.async_eval(tok_a)
            proj = ane_fast.ane_dual_consume(
                tok_a,
                ae.model0,
                ae.model1,
                slot=slot,
                fuse_swiglu=False,
                profile_category=1,
                output_dtype=xn.dtype,
            )
            if real_len < seq_len:
                proj = proj[:, :real_len, :]
        else:
            proj = None

        ao = _run_attn_tail(
            layer, xn, proj, lcache, ae, sliding_window, sdpa_fn
        )
        h, mi = prep_mlp(
            h,
            ao,
            layer.post_attention_layernorm.weight,
            layer.pre_feedforward_layernorm.weight,
            layer.post_attention_layernorm.eps,
            layer.pre_feedforward_layernorm.eps,
        )
        mi = mx.contiguous(mi)

        if me is not None:
            mi_ane = _pad_seq_to(mi, seq_len)
            tok_m = ane_fast.ane_dual_launch(
                mi_ane, me.model0, me.model1, slot=slot, profile_category=0
            )
            mx.async_eval(tok_m)
            suf = _compute_mlp_gpu_suffix(mi, me, seq_len)
            if suf is not None:
                mx.async_eval(suf)
            act = ane_fast.ane_dual_consume(
                tok_m,
                me.model0,
                me.model1,
                slot=slot,
                fuse_swiglu=True,
                profile_category=0,
                gpu_suffix=suf,
                output_dtype=mi.dtype,
            )
            if real_len < seq_len:
                act = act[:, :real_len, :]
            mlp_out = _qmm_linear(layer.mlp.down_proj, act)
        else:
            mlp_out = layer.mlp(mi)

        h = finish_mlp(
            h,
            mlp_out,
            layer.post_feedforward_layernorm.weight,
            layer.post_feedforward_layernorm.eps,
        )
        mx.async_eval(h)

    config.single_chunks += 1
    return model_inner.norm(h)


def _run_glimmer_gpu_chunk(
    model_inner: Any,
    hidden_states: mx.array,
    layer_caches: list[Any],
) -> mx.array:
    """Run one residual short tail through ``model_inner.layers`` on GPU."""
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.models.cache import RotatingKVCache

    h = mx.contiguous(hidden_states)
    full_mask = create_attention_mask(h, layer_caches[model_inner.full_attention_idx])
    sliding_mask = None
    if model_inner.sliding_attention_idx is not None:
        sliding_cache = layer_caches[model_inner.sliding_attention_idx]
        if not isinstance(sliding_cache, RotatingKVCache):
            sliding_mask = create_attention_mask(
                h, sliding_cache, window_size=model_inner.sliding_window
            )
    for layer, layer_cache in zip(model_inner.layers, layer_caches, strict=False):
        mask = sliding_mask if layer.is_sliding else full_mask
        h = layer(h, mask=mask, cache=layer_cache)
    return model_inner.norm(h)


def run_glimmer_ane_tiled(
    model_inner: Any,
    hidden_states: mx.array,
    layer_caches: list[Any],
    config: _GlimmerCausalPipelineConfig,
) -> mx.array:
    """Tile arbitrary Muse Glimmer prefill widths across causal pairs and ANE tiles."""
    total_len = int(hidden_states.shape[1])
    seq_len = int(config.sequence_length)
    pair_len = 2 * seq_len
    single_pad_min = int(config.tail_padding_min_tokens)
    causal_tail_min = min(single_pad_min, seq_len // 4) if single_pad_min > 0 else 0

    parts: list[mx.array] = []
    offset = 0
    while offset < total_len:
        rem = total_len - offset
        if config.causal_pipeline and rem >= pair_len:
            end = offset + pair_len
            parts.append(
                run_glimmer_causal_pair(
                    model_inner, hidden_states[:, offset:end], layer_caches, config
                )
            )
        elif (
            config.causal_pipeline
            and causal_tail_min > 0
            and rem >= seq_len + causal_tail_min
        ):
            end = total_len
            parts.append(
                run_glimmer_causal_pair(
                    model_inner, hidden_states[:, offset:end], layer_caches, config
                )
            )
        elif rem >= seq_len:
            end = offset + seq_len
            parts.append(
                run_glimmer_single_chunk(
                    model_inner, hidden_states[:, offset:end], layer_caches, config
                )
            )
        elif single_pad_min > 0 and rem >= single_pad_min:
            end = total_len
            parts.append(
                run_glimmer_single_chunk(
                    model_inner, hidden_states[:, offset:end], layer_caches, config
                )
            )
        else:
            end = total_len
            parts.append(
                _run_glimmer_gpu_chunk(
                    model_inner, hidden_states[:, offset:end], layer_caches
                )
            )
        offset = end

    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)


def _compile_bank_spans(
    builder: Any,
    item_bytes: list[int],
    *,
    ane_instance: int,
) -> tuple[list[Any], int]:
    """Compile builder items in spans capped below the ANE ~4 GiB window."""
    n = len(item_bytes)
    if n == 0:
        return [], 0
    cap = _MAX_BANK_BYTES
    while True:
        spans: list[tuple[int, int]] = []
        start = 0
        while start < n:
            acc = 0
            stop = start
            while stop < n and (stop - start) < _MAX_PROCS_PER_BANK:
                b = item_bytes[stop]
                if stop > start and acc + b > cap:
                    break
                acc += b
                stop += 1
            spans.append((start, stop))
            start = stop

        if not _ane_bank_memory_headroom_ok():
            raise MemoryError(
                "Insufficient memory headroom to compile Muse Glimmer ANE procedure bank"
            )
        compiled: list[Any] = []
        try:
            for s, e in spans:
                compiled.extend(builder.compile(ane_instance, s, e))
            return compiled, len(spans)
        except Exception:
            compiled.clear()
            gc.collect()
            if cap <= _MIN_BANK_BYTES or all((e - s) <= 1 for s, e in spans):
                raise
            cap = max(_MIN_BANK_BYTES, cap // 2)
            time.sleep(_ANE_BANK_RETRY_SETTLE_SECONDS)


def _record_status(
    model: Any,
    *,
    mlp_count: int = 0,
    gdn_count: int = 0,
    dual_count: int = 0,
    resident_programs: int = 0,
    sequence_length: int = 0,
    tail_padding_min_tokens: int = 0,
    nax_excluded: bool = False,
    causal_pipeline: _GlimmerCausalPipelineConfig | None = None,
) -> None:
    targets = [model]
    lang = _unwrap_language_model(model)
    if lang is not model:
        targets.append(lang)
    inner = getattr(lang, "model", None)
    if inner is not None and inner not in targets:
        targets.append(inner)
    for target in targets:
        object.__setattr__(target, "_omlx_ane_backend", "glimmer")
        object.__setattr__(target, "_omlx_ane_mlp_prefill_count", mlp_count)
        object.__setattr__(target, "_omlx_ane_gdn_prefill_count", gdn_count)
        object.__setattr__(target, "_omlx_ane_dual_prefill_count", dual_count)
        object.__setattr__(
            target, "_omlx_ane_resident_program_count", resident_programs
        )
        object.__setattr__(target, "_omlx_ane_prefill_sequence_length", sequence_length)
        object.__setattr__(
            target, "_omlx_ane_tail_padding_min_tokens", tail_padding_min_tokens
        )
        object.__setattr__(target, "_omlx_ane_prefill_shed", False)
        object.__setattr__(target, "_omlx_ane_nax_excluded", nax_excluded)
        object.__setattr__(target, "_omlx_ane_causal_pipeline_config", causal_pipeline)


def _iter_attached_ane_models(model: Any) -> list[Any]:
    cfg = getattr(model, "_omlx_ane_causal_pipeline_config", None)
    if isinstance(cfg, _GlimmerCausalPipelineConfig):
        return [m for m in cfg.iter_models() if m is not None]
    return []


def muse_glimmer_ane_prefill_transient_bytes(model: Any) -> int:
    """Estimate resident ANE program weight bytes attached to ``model``."""
    total = 0
    seen: set[int] = set()
    for ane_model in _iter_attached_ane_models(model):
        if id(ane_model) in seen:
            continue
        seen.add(id(ane_model))
        wb = getattr(ane_model, "weight_bytes", None)
        if wb is None:
            wb = int(getattr(ane_model, "input_dim", 0)) * int(
                getattr(ane_model, "output_dim", 0)
            )
        total += int(wb)
    return total


def muse_glimmer_ane_prefill_status(model: Any) -> dict[str, Any]:
    """Return JSON-serialisable ANE prefill status for a Muse Glimmer model."""
    attempted = getattr(model, "_omlx_ane_backend", None) == "glimmer"
    mlp = int(getattr(model, "_omlx_ane_mlp_prefill_count", 0) or 0)
    gdn = int(getattr(model, "_omlx_ane_gdn_prefill_count", 0) or 0)
    cfg = getattr(model, "_omlx_ane_causal_pipeline_config", None)
    is_cfg = isinstance(cfg, _GlimmerCausalPipelineConfig)
    return {
        "backend": "glimmer",
        "attempted": attempted,
        "configured": bool(mlp or gdn),
        "shed": bool(getattr(model, "_omlx_ane_prefill_shed", False)),
        "nax_excluded": bool(getattr(model, "_omlx_ane_nax_excluded", False)),
        "mlp_layers": mlp,
        "attn_layers": gdn,
        "dual_ane_layers": int(getattr(model, "_omlx_ane_dual_prefill_count", 0) or 0),
        "resident_programs": int(
            getattr(model, "_omlx_ane_resident_program_count", 0) or 0
        ),
        "sequence_length": int(
            getattr(model, "_omlx_ane_prefill_sequence_length", 0) or 0
        ),
        "tail_padding_min_tokens": int(
            getattr(model, "_omlx_ane_tail_padding_min_tokens", 0) or 0
        ),
        "causal_pipeline": bool(is_cfg and cfg.active and cfg.causal_pipeline),
        "causal_pairs": int(cfg.pairs if is_cfg else 0),
        "single_chunks": int(cfg.single_chunks if is_cfg else 0),
    }


def disable_muse_glimmer_ane_prefill(model: Any) -> None:
    """Remove all attached Muse Glimmer ANE prefill runtime states."""
    _record_status(model)
    gc.collect()


def _compile_attn_banks(
    layers: list[Any],
    *,
    sequence_length: int,
    gdn_fraction: float,
    gdn_max_layers: int,
    dual_ane: bool,
) -> tuple[dict[int, _GlimmerAttnEntry], int, bool]:
    if gdn_fraction <= 0.0 or gdn_max_layers <= 0:
        return {}, 0, dual_ane

    mode = "q_gate" if gdn_fraction >= 0.75 else "gate_only"
    b0 = ane_fast.ane_linear_bank_builder(sequence_length)
    b1 = ane_fast.ane_linear_bank_builder(sequence_length)
    bytes0: list[int] = []
    bytes1: list[int] = []
    meta: list[tuple[int, str, int]] = []

    for layer_idx, layer in enumerate(layers):
        if len(meta) >= gdn_max_layers:
            break
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        gate_proj = getattr(attn, "gate_proj", None)
        q_proj = getattr(attn, "q_proj", None)
        if mode == "q_gate":
            if not (
                _is_eligible_affine_linear(q_proj)
                and _is_eligible_affine_linear(gate_proj)
            ):
                continue
            wq = _dequantize_full_f32(q_proj)
            wg = _dequantize_full_f32(gate_proj)
            q_dim = int(wq.shape[0])
            w_all = mx.contiguous(mx.concatenate([wq, wg], axis=0))
            del wq, wg
        else:
            if not _is_eligible_affine_linear(gate_proj):
                continue
            w_all = _dequantize_full_f32(gate_proj)
            q_dim = 0

        if int(w_all.shape[0]) % 2 != 0:
            del w_all
            continue
        half = int(w_all.shape[0]) // 2
        w0 = mx.contiguous(w_all[:half])
        w1 = mx.contiguous(w_all[half:])
        mx.eval(w0, w1)
        b0.add(w0)
        b1.add(w1)
        bytes0.append(int(w0.size))
        bytes1.append(int(w1.size))
        meta.append((layer_idx, mode, q_dim))
        del w_all, w0, w1

    if not meta:
        return {}, 0, dual_ane

    effective_dual = bool(dual_ane)
    if effective_dual:
        try:
            m0_list, n0 = _compile_bank_spans(b0, bytes0, ane_instance=1)
            m1_list, n1 = _compile_bank_spans(b1, bytes1, ane_instance=2)
        except Exception as exc:
            logger.info(
                "Muse Glimmer dual-ANE pinning unavailable (%s); using single ANE", exc
            )
            effective_dual = False

    if not effective_dual:
        m0_list, n0 = _compile_bank_spans(b0, bytes0, ane_instance=0)
        m1_list, n1 = _compile_bank_spans(b1, bytes1, ane_instance=0)

    attn_map: dict[int, _GlimmerAttnEntry] = {}
    for (layer_idx, m, q_dim), m0, m1 in zip(meta, m0_list, m1_list, strict=True):
        ane_fast.ane_pair_shared_inputs(m0, m1)
        attn_map[layer_idx] = _GlimmerAttnEntry(
            model0=m0, model1=m1, mode=m, q_dim=q_dim
        )
    return attn_map, n0 + n1, effective_dual


def _compile_mlp_banks(
    layers: list[Any],
    *,
    sequence_length: int,
    fraction: float,
    max_layers: int,
    dual_ane: bool,
) -> tuple[dict[int, _GlimmerMLPEntry], int, bool]:
    if fraction <= 0.0 or max_layers <= 0:
        return {}, 0, dual_ane

    b0 = ane_fast.ane_linear_bank_builder(sequence_length)
    b1 = ane_fast.ane_linear_bank_builder(sequence_length)
    bytes0: list[int] = []
    bytes1: list[int] = []
    meta: list[
        tuple[
            int,
            int,
            int,
            tuple[mx.array, mx.array, mx.array, int, int] | None,
            tuple[mx.array, mx.array, mx.array, int, int] | None,
        ]
    ] = []

    for layer_idx, layer in enumerate(layers):
        if len(meta) >= max_layers:
            break
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        gate_proj = getattr(mlp, "gate_proj", None)
        up_proj = getattr(mlp, "up_proj", None)
        down_proj = getattr(mlp, "down_proj", None)
        if not (
            _is_eligible_affine_linear(gate_proj)
            and _is_eligible_affine_linear(up_proj)
            and _is_eligible_affine_linear(down_proj)
        ):
            continue
        total_h = int(gate_proj.weight.shape[0])
        if int(up_proj.weight.shape[0]) != total_h:
            continue

        if fraction >= 0.999:
            half_h = (total_h // 2 // 32) * 32
            ane_h = 2 * half_h
        else:
            half_h = (int(total_h * fraction) // 2 // 32) * 32
            ane_h = 2 * half_h
        if half_h <= 0 or ane_h <= 0:
            continue

        g0 = _dequantize_rows_f32(gate_proj, 0, half_h)
        u0 = _dequantize_rows_f32(up_proj, 0, half_h)
        g1 = _dequantize_rows_f32(gate_proj, half_h, ane_h)
        u1 = _dequantize_rows_f32(up_proj, half_h, ane_h)
        w0 = _stack_gate_up(g0, u0)
        w1 = _stack_gate_up(g1, u1)
        b0.add(w0)
        b1.add(w1)
        bytes0.append(int(w0.size))
        bytes1.append(int(w1.size))
        del g0, u0, g1, u1, w0, w1

        if ane_h < total_h:
            gw, gs, gb = _slice_qlinear_rows(gate_proj, ane_h, total_h)
            uw, us, ub = _slice_qlinear_rows(up_proj, ane_h, total_h)
            gpu_g = (gw, gs, gb, int(gate_proj.bits), int(gate_proj.group_size))
            gpu_u = (uw, us, ub, int(up_proj.bits), int(up_proj.group_size))
        else:
            gpu_g = None
            gpu_u = None
        meta.append((layer_idx, ane_h, total_h, gpu_g, gpu_u))

    if not meta:
        return {}, 0, dual_ane

    effective_dual = bool(dual_ane)
    if effective_dual:
        try:
            m0_list, n0 = _compile_bank_spans(b0, bytes0, ane_instance=1)
            m1_list, n1 = _compile_bank_spans(b1, bytes1, ane_instance=2)
        except Exception as exc:
            logger.info(
                "Muse Glimmer MLP dual-ANE pinning unavailable (%s); using single ANE",
                exc,
            )
            effective_dual = False

    if not effective_dual:
        m0_list, n0 = _compile_bank_spans(b0, bytes0, ane_instance=0)
        m1_list, n1 = _compile_bank_spans(b1, bytes1, ane_instance=0)

    mlp_map: dict[int, _GlimmerMLPEntry] = {}
    for (layer_idx, ane_h, total_h, gpu_g, gpu_u), m0, m1 in zip(
        meta, m0_list, m1_list, strict=True
    ):
        ane_fast.ane_pair_shared_inputs(m0, m1)
        mlp_map[layer_idx] = _GlimmerMLPEntry(
            model0=m0,
            model1=m1,
            ane_hidden=ane_h,
            total_hidden=total_h,
            gpu_gate=gpu_g,
            gpu_up=gpu_u,
        )
    return mlp_map, n0 + n1, effective_dual


def enable_muse_glimmer_ane_prefill(
    model: Any,
    *,
    sequence_length: int = 2048,
    tail_padding_min_tokens: int | None = None,
    fraction: float = 0.65,
    max_layers: int = 64,
    gdn: bool = True,
    gdn_fraction: float = 1.0,
    gdn_max_layers: int = 64,
    dual_ane: bool = True,
    causal_pipeline: bool = True,
) -> int:
    """Compile and attach Muse Glimmer ANE prefill banks.

    Supports both Dual-ANE and Single-ANE Macs across 4-, 5-, 6-, and 8-bit
    affine checkpoints (including mixed-bit). Returns total accelerated
    modules (attention + MLP layers), or ``0`` if ineligible.
    """
    disable_muse_glimmer_ane_prefill(model)

    if (
        not ane_fast.ane_available()
        or not ane_fast.ane_bank_compiler_available()
        or not ane_fast.ane_fw_events_available()
        or not ane_fast.has_symbol("ane_dual_launch")
    ):
        logger.info(
            "Muse Glimmer ANE prefill skipped: ANE bank compiler or firmware events unavailable"
        )
        _record_status(model, sequence_length=sequence_length)
        return 0

    if sequence_length < _MIN_SEQUENCE_LENGTH or sequence_length % _SEQUENCE_ALIGNMENT:
        raise ValueError(
            f"Muse Glimmer ANE sequence_length must be >= {_MIN_SEQUENCE_LENGTH} "
            f"and a multiple of {_SEQUENCE_ALIGNMENT}, got {sequence_length}"
        )
    eff_tail_pad = _resolve_tail_padding_min_tokens(
        sequence_length, tail_padding_min_tokens
    )

    layers = _iter_glimmer_layers(model)
    if not layers:
        _record_status(model, sequence_length=sequence_length)
        return 0

    t0 = time.perf_counter()
    eff_gdn_frac = float(gdn_fraction) if gdn else 0.0
    attn_map, attn_banks, effective_dual = _compile_attn_banks(
        layers,
        sequence_length=sequence_length,
        gdn_fraction=eff_gdn_frac,
        gdn_max_layers=int(gdn_max_layers),
        dual_ane=bool(dual_ane),
    )
    mlp_map, mlp_banks, effective_dual = _compile_mlp_banks(
        layers,
        sequence_length=sequence_length,
        fraction=float(fraction),
        max_layers=int(max_layers),
        dual_ane=effective_dual,
    )
    if not attn_map and not mlp_map:
        _record_status(model, sequence_length=sequence_length)
        return 0

    cfg = _GlimmerCausalPipelineConfig(
        sequence_length=sequence_length,
        attn_map=attn_map,
        mlp_map=mlp_map,
        tail_padding_min_tokens=eff_tail_pad,
        causal_pipeline=bool(causal_pipeline),
        active=True,
        attn_q_gate=bool(attn_map and eff_gdn_frac >= 0.75),
    )
    attn_count = len(attn_map)
    mlp_count = len(mlp_map)
    resident = attn_banks + mlp_banks
    _record_status(
        model,
        mlp_count=mlp_count,
        gdn_count=attn_count,
        dual_count=(attn_count + mlp_count) if effective_dual else 0,
        resident_programs=resident,
        sequence_length=sequence_length,
        tail_padding_min_tokens=eff_tail_pad,
        causal_pipeline=cfg,
    )
    logger.info(
        "Muse Glimmer ANE prefill enabled in %.2fs: T=%d tail_pad_min=%d dual_ane=%s "
        "causal_pipeline=%s attn=%d(q_gate=%s) mlp=%d(frac=%.2f) banks=%d (%.2f GiB)",
        time.perf_counter() - t0,
        sequence_length,
        eff_tail_pad,
        effective_dual,
        bool(causal_pipeline),
        attn_count,
        cfg.attn_q_gate,
        mlp_count,
        float(fraction),
        resident,
        muse_glimmer_ane_prefill_transient_bytes(model) / (1024**3),
    )
    return attn_count + mlp_count


def compile_glimmer_calibration_block(
    layers: list[Any],
    *,
    sequence_length: int,
    fraction: float,
    gdn_fraction: float,
    dual_ane: bool,
) -> tuple[_GlimmerCausalPipelineConfig | None, bool]:
    """Compile a small subset of layers (e.g. 4L: 3 sliding + 1 full) for fast tuning."""
    attn_map, _, effective_dual = _compile_attn_banks(
        layers,
        sequence_length=sequence_length,
        gdn_fraction=float(gdn_fraction),
        gdn_max_layers=len(layers),
        dual_ane=bool(dual_ane),
    )
    mlp_map, _, effective_dual = _compile_mlp_banks(
        layers,
        sequence_length=sequence_length,
        fraction=float(fraction),
        max_layers=len(layers),
        dual_ane=effective_dual,
    )
    if not attn_map and not mlp_map:
        return None, effective_dual
    return (
        _GlimmerCausalPipelineConfig(
            sequence_length=sequence_length,
            attn_map=attn_map,
            mlp_map=mlp_map,
            causal_pipeline=True,
            active=True,
            attn_q_gate=bool(attn_map and float(gdn_fraction) >= 0.75),
        ),
        effective_dual,
    )
