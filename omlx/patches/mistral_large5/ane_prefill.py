# SPDX-License-Identifier: Apache-2.0
"""Opt-in ANE/GPU hybrid prefill for Mistral Large 5 (NemoChonk).

Implements Option 2 (Shortcut-MoE cross-block overlap) plus hybrid GPU/ANE
offload for shared experts and dense FFNs:

- On GDP + Shortcut-MoE layers (e.g., 28 layers in NemoChonk-Nano), ``mixer_in``
  and ``shortcut_in`` are both available before attention runs. When firmware
  shared events are present, ``GDP.wqkv_gate`` is launched asynchronously on
  single or dual ANE while the GPU executes the data-independent routed MoE
  (``switch_mlp``). The GPU then finishes the GDP tail and runs hybrid GPU/ANE
  ``shared_experts`` before combining ``routed_out + shared_out``.
- On GDP + Dense-FFN layers (4 layers), ``GDP.wqkv_gate`` and
  ``ClampedReLU2FeedForward`` (``w1``/``w2``) split output channels across GPU
  and single/dual ANE.
- Explicitly disabled on NAX GPUs (M5+) where GPU-only paths win.
- Decode, speculative verify, and ``row_exact`` mode bypass ANE completely.
"""

from __future__ import annotations

import gc
import logging
import math
import time
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ...custom_kernels.nax import is_nax_available
from ...custom_kernels.quant_matmul import ane as ane_fast
from ..qwen35_ane_prefill import (
    _ANE_BANK_RETRY_SETTLE_SECONDS,
    _ane_bank_memory_headroom_ok,
)
from .moe import ClampedReLU2FeedForward, MistralLatentMoE, clamped_relu2

logger = logging.getLogger(__name__)

_MIN_SEQUENCE_LENGTH = 1024
_SEQUENCE_ALIGNMENT = 64
_MAX_PROCS_PER_BANK = 256
# Keep each per-die INT8 bank well under the ~4 GiB ANE device address window.
_MAX_BANK_INT8_BYTES = 1536 << 20
_MIN_BANK_INT8_BYTES = 256 << 20


def _unwrap_language_model(model: Any) -> Any:
    for attr in ("language_model", "_language_model"):
        inner = getattr(model, attr, None)
        if inner is not None:
            return inner
    return model


def _is_eligible_affine_linear(linear: Any) -> bool:
    return (
        isinstance(linear, nn.QuantizedLinear)
        and getattr(linear, "mode", "affine") == "affine"
        and int(getattr(linear, "bits", 0)) in (4, 8)
        and int(getattr(linear, "group_size", 0)) in (32, 64, 128)
        and "bias" not in linear
        and getattr(linear, "scales", None) is not None
        and linear.scales.dtype in (mx.bfloat16, mx.float16)
        and linear.weight.ndim == 2
        and linear.weight.shape[0] >= 128
    )


def _dequantize_rows_f32(
    linear: nn.QuantizedLinear, row_start: int, row_end: int
) -> mx.array:
    w = mx.dequantize(
        linear.weight[row_start:row_end],
        linear.scales[row_start:row_end],
        linear.biases[row_start:row_end],
        group_size=linear.group_size,
        bits=linear.bits,
        mode=linear.mode,
    ).astype(mx.float32)
    w = mx.contiguous(w)
    mx.eval(w)
    return w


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


def _slice_gpu_suffix(
    linear: nn.QuantizedLinear, row_start: int
) -> tuple[mx.array, mx.array, mx.array]:
    gw = mx.contiguous(linear.weight[row_start:])
    gs = mx.contiguous(linear.scales[row_start:])
    gb = mx.contiguous(linear.biases[row_start:])
    mx.eval(gw, gs, gb)
    return gw, gs, gb


def partition_output_rows(
    out_dim: int, fraction: float, *, dual_split: bool
) -> int:
    """Compute aligned ANE output row count for ``fraction`` in ``[0, 1]``."""
    if fraction <= 0.0:
        return 0
    if fraction >= 0.999:
        return out_dim
    align = 128 if dual_split else 64
    rows = (int(out_dim * fraction) // align) * align
    if rows <= 0:
        return 0
    if out_dim - rows < 64:
        return out_dim
    return rows


@dataclass(frozen=True)
class _AneLinearSliceState:
    """Synchronous ANE or hybrid GPU+ANE linear projection for prefill tiles."""

    sequence_length: int
    model0: Any
    model1: Any | None
    gpu_weight: mx.array | None
    gpu_scales: mx.array | None
    gpu_biases: mx.array | None
    bits: int
    group_size: int
    profile_category: int

    def forward(self, x: mx.array) -> mx.array:
        x_in = mx.contiguous(x)
        if self.gpu_weight is None:
            assert self.model1 is not None
            return ane_fast.ane_dual_only_t(
                x_in,
                self.model0,
                self.model1,
                fuse_swiglu=False,
                profile_category=self.profile_category,
            )
        if self.model1 is not None:
            return ane_fast.ane_dual_affine_qmm_t(
                x_in,
                self.gpu_weight,
                self.gpu_scales,
                self.gpu_biases,
                self.model0,
                self.model1,
                bits=self.bits,
                variant=8,
                group_size=self.group_size,
                profile_category=self.profile_category,
            )
        return ane_fast.ane_affine_qmm_t(
            x_in,
            self.gpu_weight,
            self.gpu_scales,
            self.gpu_biases,
            self.model0,
            bits=self.bits,
            variant=8,
            group_size=self.group_size,
            profile_category=self.profile_category,
        )


@dataclass(frozen=True)
class _AneClampedReLU2State:
    """Hybrid GPU/ANE prefill state for a ``ClampedReLU2FeedForward`` block."""

    sequence_length: int
    w1_state: _AneLinearSliceState
    w2_state: _AneLinearSliceState

    def forward(self, x: mx.array, clamp_scale: float) -> mx.array:
        h = self.w1_state.forward(x)
        h = clamped_relu2(h, clamp_scale)
        # Exact power-of-2 exponent scaling keeps squared activations well
        # inside ANE FP16 headroom with zero mantissa rounding error.
        exp_scale = float(2 ** max(0, round(math.log2(max(float(clamp_scale), 1.0)))))
        if exp_scale > 1.0:
            inv_scale = 1.0 / exp_scale
            return self.w2_state.forward(h * inv_scale) * exp_scale
        return self.w2_state.forward(h)


@dataclass(frozen=True)
class _AneFusedClampedReLU2State:
    """FP16 fused ANE ``ClampedReLU2FeedForward`` (hidden split H/2 across dies)."""

    sequence_length: int
    model0: Any
    model1: Any
    output_dim: int

    def forward(self, x: mx.array, clamp_scale: float) -> mx.array:
        x_in = mx.contiguous(x)
        y = ane_fast.ane_dual_only_t(
            x_in,
            self.model0,
            self.model1,
            fuse_swiglu=False,
            profile_category=0,
        )
        d = self.output_dim
        return y[..., :d] + y[..., d:]


@dataclass
class _Mistral5CausalPipelineConfig:
    """Causal 2-chunk Half-Layer Stagger pipeline state for Mistral Large 5."""

    sequence_length: int
    attn_map: dict[int, tuple[Any, Any]]
    fused_shared_map: dict[int, _AneFusedClampedReLU2State]
    active: bool = True
    attn_q_gate: bool = False
    pairs: int = 0

    def iter_models(self) -> list[Any]:
        models: list[Any] = []
        for m0, m1 in self.attn_map.values():
            models.extend([m0, m1])
        for st in self.fused_shared_map.values():
            models.extend([st.model0, st.model1])
        return models


@dataclass(frozen=True)
class _AneShortcutMoEState:
    """Option 2 cross-block overlap: async ANE attn proj || GPU routed MoE.

    Supports both GDP+MoE (``wqkv_gate``) and SparseMQA+MoE (``qkv_proj``).
    """

    sequence_length: int
    model0: Any
    model1: Any | None
    gpu_weight: mx.array | None
    gpu_scales: mx.array | None
    gpu_biases: mx.array | None
    bits: int
    group_size: int
    use_async_overlap: bool
    slot: int = 0
    is_linear_attention: bool = True

    def forward_layer(
        self,
        layer: Any,
        streams: mx.array,
        mixer_in: mx.array,
        shortcut_in: mx.array,
        *,
        mask: Any | None = None,
        cache: Any | None = None,
        shared_topk_idx: mx.array | None = None,
        gdn_sink: list[Any] | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        attn = layer.self_attn
        moe = layer.mlp
        m_in = mx.contiguous(mixer_in)

        if self.use_async_overlap and self.model1 is not None:
            tok = ane_fast.ane_dual_launch(
                m_in,
                self.model0,
                self.model1,
                slot=self.slot,
                profile_category=1,
            )
            # Flush the input pack + ANE ready signal before queueing GPU MoE so
            # the GPU and ANE genuinely execute in parallel.
            mx.async_eval(tok)

            routed_out = moe._forward_routed(shortcut_in)
            decay_beta = attn.w_decay_beta(m_in) if self.is_linear_attention else None
            if self.gpu_weight is not None:
                gpu_suffix = mx.quantized_matmul(
                    m_in,
                    self.gpu_weight,
                    self.gpu_scales,
                    self.gpu_biases,
                    transpose=True,
                    group_size=self.group_size,
                    bits=self.bits,
                    mode="affine",
                )
                if decay_beta is not None:
                    mx.async_eval(routed_out, decay_beta, gpu_suffix)
                else:
                    mx.async_eval(routed_out, gpu_suffix)
            else:
                gpu_suffix = None
                if decay_beta is not None:
                    mx.async_eval(routed_out, decay_beta)
                else:
                    mx.async_eval(routed_out)

            proj = ane_fast.ane_dual_consume(
                tok,
                self.model0,
                self.model1,
                slot=self.slot,
                fuse_swiglu=False,
                profile_category=1,
                gpu_suffix=gpu_suffix,
                output_dtype=m_in.dtype,
            )
            # Commit the ANE wait+merge buffer promptly so its slot signal is
            # strictly ordered ahead of subsequent layers' ANE submissions.
            mx.async_eval(proj)
            if self.is_linear_attention:
                attn_out = attn._forward_from_projections(
                    proj, decay_beta, mask=None, cache=cache, gdn_sink=gdn_sink
                )
                next_topk = shared_topk_idx
            else:
                attn_out, next_topk = attn._forward_from_qkv(
                    proj,
                    m_in,
                    mask=mask,
                    cache=cache,
                    shared_topk_idx=shared_topk_idx,
                )
            streams = layer.attention_wide_residual.write(streams, attn_out)
            ffn_in = layer.ffn_wide_residual.read_normed(
                streams, layer.post_attention_layernorm
            )
            shared_out = moe.shared_experts(ffn_in)
            streams = layer.ffn_wide_residual.write(streams, routed_out + shared_out)
            return streams, next_topk

        # Fallback when firmware shared events are unavailable: synchronous ANE
        # projection followed by standard attention tail and MoE.
        sync_state = _AneLinearSliceState(
            sequence_length=self.sequence_length,
            model0=self.model0,
            model1=self.model1,
            gpu_weight=self.gpu_weight,
            gpu_scales=self.gpu_scales,
            gpu_biases=self.gpu_biases,
            bits=self.bits,
            group_size=self.group_size,
            profile_category=1,
        )
        proj = sync_state.forward(m_in)
        if self.is_linear_attention:
            decay_beta = attn.w_decay_beta(m_in)
            attn_out = attn._forward_from_projections(
                proj, decay_beta, mask=None, cache=cache, gdn_sink=gdn_sink
            )
            next_topk = shared_topk_idx
        else:
            attn_out, next_topk = attn._forward_from_qkv(
                proj,
                m_in,
                mask=mask,
                cache=cache,
                shared_topk_idx=shared_topk_idx,
            )
        streams = layer.attention_wide_residual.write(streams, attn_out)
        ffn_in = layer.ffn_wide_residual.read_normed(
            streams, layer.post_attention_layernorm
        )
        ffn_out = moe(ffn_in, shortcut_in)
        streams = layer.ffn_wide_residual.write(streams, ffn_out)
        return streams, next_topk


def run_mistral5_causal_pair(
    model_inner: Any,
    streams: mx.array,
    hidden_embeds: mx.array,
    layer_caches: list[Any],
    config: _Mistral5CausalPipelineConfig,
) -> mx.array:
    """Execute one ``2 * sequence_length`` prefill block via Half-Layer Stagger.

    Overlaps Dual-ANE attention input projections (``GDP.wqkv_gate`` and
    ``SparseMQA.qkv_proj``) plus FP16-fused ``shared_experts`` across the two
    half-chunks behind GPU routed MoE (``switch_mlp``), while preserving strict
    chunk-0-before-chunk-1 causality on every GDP and SparseMQA cache update.
    """
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.models.cache import CacheList

    from .kernels import wide_read2_rms_norm

    seq_len = config.sequence_length
    streams0 = mx.contiguous(streams[:, :seq_len])
    streams1 = mx.contiguous(streams[:, seq_len:])
    h_dummy0 = hidden_embeds[:, :seq_len]
    h_dummy1 = hidden_embeds[:, seq_len:]
    shared_topk0: mx.array | None = None
    shared_topk1: mx.array | None = None
    pending_sh1: (
        tuple[Any, mx.array, mx.array, mx.array, _AneFusedClampedReLU2State, int] | None
    ) = None
    moe_step = 0

    def _flush_pending_sh1() -> None:
        nonlocal pending_sh1, streams1
        if pending_sh1 is None:
            return
        prev_layer, prev_st1, prev_r1, tok_sh1, ffn_st, sf1 = pending_sh1
        y_sh1 = ane_fast.ane_dual_consume(
            tok_sh1,
            ffn_st.model0,
            ffn_st.model1,
            slot=sf1,
            fuse_swiglu=False,
            profile_category=0,
            output_dtype=prev_r1.dtype,
        )
        d = ffn_st.output_dim
        streams1 = prev_layer.ffn_wide_residual.write(
            prev_st1, prev_r1 + y_sh1[..., :d] + y_sh1[..., d:]
        )
        pending_sh1 = None

    for i, (layer, lcache) in enumerate(
        zip(model_inner.layers, layer_caches, strict=False)
    ):
        mlp = layer.mlp
        is_moe_accel = (
            isinstance(mlp, MistralLatentMoE)
            and i in config.attn_map
            and i in config.fused_shared_map
            and not getattr(getattr(mlp, "switch_mlp", None), "offloaded", False)
        )
        if is_moe_accel:
            am0, am1 = config.attn_map[i]
            ffn_st = config.fused_shared_map[i]
            d = ffn_st.output_dim
            sa0 = (2 * moe_step) & 3
            sa1 = (2 * moe_step + 1) & 3
            sf0 = (2 * moe_step) & 3
            sf1 = (2 * moe_step + 1) & 3
            moe_step += 1

            # 1. T0 ready -> launch attn_proj(T0) || GPU routed MoE(T0)
            m0, sc0 = wide_read2_rms_norm(
                streams0,
                layer.attention_wide_residual.read_logit,
                layer.input_layernorm.weight,
                mlp.shortcut_wide_residual.read_logit,
                mlp.shortcut_norm.weight,
                layer.input_layernorm.eps,
            )
            m0 = mx.contiguous(m0)
            tok_a0 = ane_fast.ane_dual_launch(
                m0, am0, am1, slot=sa0, profile_category=1
            )
            mx.async_eval(tok_a0)

            r0 = mlp._forward_routed(sc0)
            if layer.is_linear_attention:
                db0 = layer.self_attn.w_decay_beta(m0)
                mx.async_eval(r0, db0)
            else:
                db0 = None
                mx.async_eval(r0)

            # 2. Finish prior layer's T1 shared_experts -> launch attn_proj(T1)
            _flush_pending_sh1()
            m1, sc1 = wide_read2_rms_norm(
                streams1,
                layer.attention_wide_residual.read_logit,
                layer.input_layernorm.weight,
                mlp.shortcut_wide_residual.read_logit,
                mlp.shortcut_norm.weight,
                layer.input_layernorm.eps,
            )
            m1 = mx.contiguous(m1)
            tok_a1 = ane_fast.ane_dual_launch(
                m1, am0, am1, slot=sa1, profile_category=1
            )
            mx.async_eval(tok_a1)

            # 3. Consume attn_proj(T0) -> attention/GDP tail(T0) -> launch shared(T0)
            proj0 = ane_fast.ane_dual_consume(
                tok_a0,
                am0,
                am1,
                slot=sa0,
                fuse_swiglu=False,
                profile_category=1,
                output_dtype=m0.dtype,
            )
            if layer.is_linear_attention:
                ao0 = layer.self_attn._forward_from_projections(
                    proj0, db0, mask=None, cache=lcache
                )
            else:
                kv0 = lcache[0] if isinstance(lcache, CacheList) else lcache
                fa_mask0 = create_attention_mask(h_dummy0, kv0)
                ao0, shared_topk0 = layer.self_attn._forward_from_qkv(
                    proj0, m0, mask=fa_mask0, cache=lcache, shared_topk_idx=shared_topk0
                )
            st0 = layer.attention_wide_residual.write(streams0, ao0)
            ffn0 = mx.contiguous(
                layer.ffn_wide_residual.read_normed(st0, layer.post_attention_layernorm)
            )
            tok_sh0 = ane_fast.ane_dual_launch(
                ffn0, ffn_st.model0, ffn_st.model1, slot=sf0, profile_category=0
            )
            mx.async_eval(tok_sh0)

            # 4. GPU routed MoE(T1) || Dual-ANE attn_proj(T1) + shared_experts(T0)
            r1 = mlp._forward_routed(sc1)
            if layer.is_linear_attention:
                db1 = layer.self_attn.w_decay_beta(m1)
                mx.async_eval(r1, db1)
            else:
                db1 = None
                mx.async_eval(r1)

            # 5. Consume shared_experts(T0) -> streams0 ready for layer i+1
            y_sh0 = ane_fast.ane_dual_consume(
                tok_sh0,
                ffn_st.model0,
                ffn_st.model1,
                slot=sf0,
                fuse_swiglu=False,
                profile_category=0,
                output_dtype=r0.dtype,
            )
            streams0 = layer.ffn_wide_residual.write(
                st0, r0 + y_sh0[..., :d] + y_sh0[..., d:]
            )

            # 6. Consume attn_proj(T1) -> attention/GDP tail(T1) -> launch shared(T1)
            proj1 = ane_fast.ane_dual_consume(
                tok_a1,
                am0,
                am1,
                slot=sa1,
                fuse_swiglu=False,
                profile_category=1,
                output_dtype=m1.dtype,
            )
            if layer.is_linear_attention:
                ao1 = layer.self_attn._forward_from_projections(
                    proj1, db1, mask=None, cache=lcache
                )
            else:
                kv1 = lcache[0] if isinstance(lcache, CacheList) else lcache
                fa_mask1 = create_attention_mask(h_dummy1, kv1)
                ao1, shared_topk1 = layer.self_attn._forward_from_qkv(
                    proj1, m1, mask=fa_mask1, cache=lcache, shared_topk_idx=shared_topk1
                )
            st1 = layer.attention_wide_residual.write(streams1, ao1)
            ffn1 = mx.contiguous(
                layer.ffn_wide_residual.read_normed(st1, layer.post_attention_layernorm)
            )
            tok_sh1 = ane_fast.ane_dual_launch(
                ffn1, ffn_st.model0, ffn_st.model1, slot=sf1, profile_category=0
            )
            mx.async_eval(tok_sh1)
            pending_sh1 = (layer, st1, r1, tok_sh1, ffn_st, sf1)
        else:
            # Non-MoE (GDP+Dense-FFN or GDP+No-FFN) or unaccelerated layer:
            # run T0 while pending_sh1 completes on ANE, then flush and run T1.
            mask0 = (
                None
                if layer.is_linear_attention
                else create_attention_mask(
                    h_dummy0, lcache[0] if isinstance(lcache, CacheList) else lcache
                )
            )
            streams0, shared_topk0 = layer(
                streams0, mask=mask0, cache=lcache, shared_topk_idx=shared_topk0
            )
            mx.async_eval(streams0)
            _flush_pending_sh1()
            mask1 = (
                None
                if layer.is_linear_attention
                else create_attention_mask(
                    h_dummy1, lcache[0] if isinstance(lcache, CacheList) else lcache
                )
            )
            streams1, shared_topk1 = layer(
                streams1, mask=mask1, cache=lcache, shared_topk_idx=shared_topk1
            )
            mx.async_eval(streams1)

    _flush_pending_sh1()
    config.pairs += 1
    return mx.concatenate([streams0, streams1], axis=1)


def _compile_bank_spans(
    builder: Any,
    item_bytes: list[int],
    ane_instance: int,
    max_bank_bytes: int = _MAX_BANK_INT8_BYTES,
) -> tuple[list[Any], int]:
    """Compile a bank builder in bounded spans, halving on retry if needed.

    Returns ``(compiled_models, bank_span_count)``.
    """
    n = len(item_bytes)
    if n == 0:
        return [], 0
    cap = max_bank_bytes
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
                "Insufficient memory headroom to compile Mistral5 ANE procedure bank"
            )
        compiled: list[Any] = []
        try:
            for s, e in spans:
                compiled.extend(builder.compile(ane_instance, s, e))
            return compiled, len(spans)
        except Exception:
            compiled.clear()
            gc.collect()
            if cap <= _MIN_BANK_INT8_BYTES or all((e - s) <= 1 for s, e in spans):
                raise
            cap = max(_MIN_BANK_INT8_BYTES, cap // 2)
            time.sleep(_ANE_BANK_RETRY_SETTLE_SECONDS)


def _iter_mistral5_layers(model: Any) -> list[Any]:
    lang = _unwrap_language_model(model)
    inner = getattr(lang, "model", None)
    layers = getattr(inner, "layers", None)
    return list(layers) if layers is not None else []


def find_representative_layers(model: Any) -> tuple[Any | None, Any | None]:
    """Return ``(first_gdp_moe_layer, first_gdp_dense_ffn_layer)``."""
    moe_layer = None
    dense_layer = None
    for layer in _iter_mistral5_layers(model):
        if not getattr(layer, "is_linear_attention", False):
            continue
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, MistralLatentMoE) and moe_layer is None:
            if not getattr(getattr(mlp, "switch_mlp", None), "offloaded", False):
                moe_layer = layer
        elif isinstance(mlp, ClampedReLU2FeedForward) and dense_layer is None:
            dense_layer = layer
        if moe_layer is not None and dense_layer is not None:
            break
    return moe_layer, dense_layer


def _record_status(
    model: Any,
    *,
    mlp_count: int = 0,
    gdn_count: int = 0,
    dual_count: int = 0,
    shortcut_count: int = 0,
    shared_count: int = 0,
    dense_count: int = 0,
    resident_programs: int = 0,
    sequence_length: int = 0,
    nax_excluded: bool = False,
    causal_pipeline: _Mistral5CausalPipelineConfig | None = None,
) -> None:
    targets = [model]
    lang = _unwrap_language_model(model)
    if lang is not model:
        targets.append(lang)
    inner = getattr(lang, "model", None)
    if inner is not None and inner not in targets:
        targets.append(inner)
    for target in targets:
        object.__setattr__(target, "_omlx_ane_backend", "mistral5")
        object.__setattr__(target, "_omlx_ane_mlp_prefill_count", mlp_count)
        object.__setattr__(target, "_omlx_ane_gdn_prefill_count", gdn_count)
        object.__setattr__(target, "_omlx_ane_dual_prefill_count", dual_count)
        object.__setattr__(target, "_omlx_ane_shortcut_prefill_count", shortcut_count)
        object.__setattr__(target, "_omlx_ane_shared_prefill_count", shared_count)
        object.__setattr__(target, "_omlx_ane_dense_ffn_prefill_count", dense_count)
        object.__setattr__(
            target, "_omlx_ane_resident_program_count", resident_programs
        )
        object.__setattr__(target, "_omlx_ane_prefill_sequence_length", sequence_length)
        object.__setattr__(target, "_omlx_ane_prefill_shed", False)
        object.__setattr__(target, "_omlx_ane_nax_excluded", nax_excluded)
        object.__setattr__(target, "_omlx_ane_causal_pipeline_config", causal_pipeline)


def _count_unique_programs(models: list[Any]) -> int:
    seen: set[int] = set()
    for m in models:
        if m is None:
            continue
        prog = getattr(m, "program_id", None)
        seen.add(int(prog) if prog is not None else id(m))
    return len(seen)


def _iter_attached_ane_models(model: Any) -> list[Any]:
    models: list[Any] = []
    causal_cfg = getattr(model, "_omlx_ane_causal_pipeline_config", None)
    if causal_cfg is not None:
        models.extend(causal_cfg.iter_models())
    for layer in _iter_mistral5_layers(model):
        sc = layer.__dict__.get("_omlx_ane_shortcut_state")
        if sc is not None:
            models.extend([sc.model0, sc.model1])
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            wq = attn.__dict__.get("_omlx_ane_wqkv_state")
            if wq is not None:
                models.extend([wq.model0, wq.model1])
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, MistralLatentMoE):
            ffn = mlp.shared_experts.__dict__.get("_omlx_ane_ffn_state")
        elif isinstance(mlp, ClampedReLU2FeedForward):
            ffn = mlp.__dict__.get("_omlx_ane_ffn_state")
        else:
            ffn = None
        if isinstance(ffn, _AneFusedClampedReLU2State):
            models.extend([ffn.model0, ffn.model1])
        elif ffn is not None:
            models.extend(
                [
                    ffn.w1_state.model0,
                    ffn.w1_state.model1,
                    ffn.w2_state.model0,
                    ffn.w2_state.model1,
                ]
            )
    return [m for m in models if m is not None]


def mistral5_ane_prefill_transient_bytes(model: Any) -> int:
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


def mistral5_ane_prefill_status(model: Any) -> dict[str, Any]:
    """Return JSON-serialisable ANE prefill status for a Mistral Large 5 model."""
    attempted = getattr(model, "_omlx_ane_backend", None) == "mistral5"
    mlp = int(getattr(model, "_omlx_ane_mlp_prefill_count", 0) or 0)
    gdn = int(getattr(model, "_omlx_ane_gdn_prefill_count", 0) or 0)
    causal_cfg = getattr(model, "_omlx_ane_causal_pipeline_config", None)
    return {
        "backend": "mistral5",
        "attempted": attempted,
        "configured": bool(mlp or gdn),
        "shed": bool(getattr(model, "_omlx_ane_prefill_shed", False)),
        "nax_excluded": bool(getattr(model, "_omlx_ane_nax_excluded", False)),
        "mlp_layers": mlp,
        "gdn_layers": gdn,
        "shortcut_overlap_layers": int(
            getattr(model, "_omlx_ane_shortcut_prefill_count", 0) or 0
        ),
        "shared_expert_layers": int(
            getattr(model, "_omlx_ane_shared_prefill_count", 0) or 0
        ),
        "dense_ffn_layers": int(
            getattr(model, "_omlx_ane_dense_ffn_prefill_count", 0) or 0
        ),
        "dual_ane_layers": int(getattr(model, "_omlx_ane_dual_prefill_count", 0) or 0),
        "resident_programs": int(
            getattr(model, "_omlx_ane_resident_program_count", 0) or 0
        ),
        "sequence_length": int(
            getattr(model, "_omlx_ane_prefill_sequence_length", 0) or 0
        ),
        "causal_pipeline": bool(causal_cfg is not None and causal_cfg.active),
        "causal_pairs": int(getattr(causal_cfg, "pairs", 0) or 0),
    }


def disable_mistral5_ane_prefill(model: Any) -> None:
    """Remove all attached Mistral Large 5 ANE prefill runtime states."""
    for layer in _iter_mistral5_layers(model):
        layer.__dict__.pop("_omlx_ane_shortcut_state", None)
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            attn.__dict__.pop("_omlx_ane_wqkv_state", None)
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, MistralLatentMoE):
            mlp.shared_experts.__dict__.pop("_omlx_ane_ffn_state", None)
        elif isinstance(mlp, ClampedReLU2FeedForward):
            mlp.__dict__.pop("_omlx_ane_ffn_state", None)
    _record_status(model)
    gc.collect()


def _build_bank_plan_for_layers(
    layers: list[Any],
    *,
    sequence_length: int,
    gdn: bool,
    gdn_fraction: float,
    gdn_max_layers: int,
    shared_fraction: float,
    mlp_fraction: float,
    max_layers: int,
    dual_ane: bool,
    fw_events: bool,
    skip_last_dense_ffn: bool = True,
    causal_pipeline: bool = False,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Plan separate async-overlap and synchronous bank descriptors.

    Returns ``(async_b0, async_b1, sync_b0, sync_b1)``.
    Keeping async ``shortcut_wqkv`` (``ane_dual_launch``/``ane_dual_consume``)
    in its own ``SharedAneProgram`` bank pair completely isolates its
    ``AneAsyncState`` slots (0..3) and IOSurfaces from synchronous
    ``ane_dual_affine_qmm_t`` / ``ane_affine_qmm_t`` operations.
    """
    async_b0: list[dict[str, Any]] = []
    async_b1: list[dict[str, Any]] = []
    sync_b0: list[dict[str, Any]] = []
    sync_b1: list[dict[str, Any]] = []

    gdn_added = 0
    mlp_added = 0
    shortcut_slot = 0
    last_idx = len(layers) - 1
    can_async = bool(fw_events and ane_fast.has_symbol("ane_dual_launch"))

    for layer_idx, layer in enumerate(layers):
        is_linear = bool(getattr(layer, "is_linear_attention", False))
        attn = layer.self_attn
        mlp = layer.mlp
        is_moe = isinstance(mlp, MistralLatentMoE)
        is_dense = isinstance(mlp, ClampedReLU2FeedForward)
        offloaded = bool(
            is_moe and getattr(getattr(mlp, "switch_mlp", None), "offloaded", False)
        )

        # 1. Attention input projection:
        #    - GDP+MoE / GDP+Dense / GDP+No-FFN: ``wqkv_gate``
        #    - SparseMQA+MoE: ``qkv_proj`` (async overlap behind GPU switch_mlp)
        attn_lin = (
            getattr(attn, "wqkv_gate", None)
            if is_linear
            else (getattr(attn, "qkv_proj", None) if (is_moe and can_async) else None)
        )
        if (
            attn_lin is not None
            and gdn
            and gdn_fraction > 0.0
            and gdn_added < gdn_max_layers
            and _is_eligible_affine_linear(attn_lin)
            and not offloaded
        ):
            out_dim = int(attn_lin.weight.shape[0])
            use_async = is_moe and can_async
            # Causal 2-chunk pipeline expects full Dual-ANE attn_proj on MoE
            # layers (no GPU suffix). For dense-FFN / no-FFN layers (not
            # overlapped with switch_mlp), cap at 0.55 so GPU & ANE share cleanly.
            if causal_pipeline and is_moe:
                eff_frac = 1.0
            elif is_moe:
                eff_frac = gdn_fraction
            else:
                eff_frac = min(gdn_fraction, 0.55)
            need_pair = dual_ane or use_async or eff_frac >= 0.999
            ane_rows = partition_output_rows(out_dim, eff_frac, dual_split=need_pair)
            if ane_rows > 0:
                b0 = async_b0 if use_async else sync_b0
                b1 = async_b1 if use_async else sync_b1
                if need_pair:
                    half = ane_rows // 2
                    idx0 = len(b0)
                    idx1 = len(b1)
                    b0.append(
                        {
                            "kind": "shortcut_wqkv" if is_moe else "dense_wqkv",
                            "layer": layer,
                            "layer_idx": layer_idx,
                            "is_linear_attention": is_linear,
                            "linear": attn_lin,
                            "start": 0,
                            "end": half,
                            "ane_rows": ane_rows,
                            "pair_idx1": idx1,
                            "use_async": use_async,
                            "slot": (shortcut_slot & 3) if use_async else 0,
                        }
                    )
                    b1.append(
                        {
                            "kind": "pair_half",
                            "linear": attn_lin,
                            "start": half,
                            "end": ane_rows,
                            "owner_idx0": idx0,
                        }
                    )
                else:
                    b0.append(
                        {
                            "kind": "shortcut_wqkv" if is_moe else "dense_wqkv",
                            "layer": layer,
                            "layer_idx": layer_idx,
                            "is_linear_attention": is_linear,
                            "linear": attn_lin,
                            "start": 0,
                            "end": ane_rows,
                            "ane_rows": ane_rows,
                            "pair_idx1": None,
                            "use_async": False,
                            "slot": 0,
                        }
                    )
                if use_async:
                    shortcut_slot += 1
                gdn_added += 1

        # 2. Shared experts (when not using causal pipeline's FP16 fused banks)
        #    or Dense FFN. Skip the final layer's Dense FFN: its w2 output feeds
        #    the final norm directly and reaches ~10^4 magnitude in BF16,
        #    overflowing ANE FP16.
        if is_moe and causal_pipeline:
            continue
        if (
            is_dense
            and skip_last_dense_ffn
            and len(layers) > 1
            and layer_idx == last_idx
        ):
            continue
        ffn_mod = mlp.shared_experts if is_moe else (mlp if is_dense else None)
        ffn_frac = shared_fraction if is_moe else (mlp_fraction if is_dense else 0.0)
        if (
            ffn_mod is not None
            and ffn_frac > 0.0
            and mlp_added < max_layers
            and _is_eligible_affine_linear(ffn_mod.w1)
            and _is_eligible_affine_linear(ffn_mod.w2)
        ):
            need_pair = dual_ane or ffn_frac >= 0.999
            r1 = partition_output_rows(
                int(ffn_mod.w1.weight.shape[0]), ffn_frac, dual_split=need_pair
            )
            r2 = partition_output_rows(
                int(ffn_mod.w2.weight.shape[0]), ffn_frac, dual_split=need_pair
            )
            if r1 > 0 and r2 > 0:
                ffn_kind = "shared_ffn" if is_moe else "dense_ffn"
                for proj_name, lin, ane_rows in (
                    ("w1", ffn_mod.w1, r1),
                    ("w2", ffn_mod.w2, r2),
                ):
                    if need_pair:
                        half = ane_rows // 2
                        idx0 = len(sync_b0)
                        idx1 = len(sync_b1)
                        sync_b0.append(
                            {
                                "kind": ffn_kind,
                                "proj": proj_name,
                                "module": ffn_mod,
                                "linear": lin,
                                "start": 0,
                                "end": half,
                                "ane_rows": ane_rows,
                                "pair_idx1": idx1,
                            }
                        )
                        sync_b1.append(
                            {
                                "kind": "pair_half",
                                "linear": lin,
                                "start": half,
                                "end": ane_rows,
                                "owner_idx0": idx0,
                            }
                        )
                    else:
                        sync_b0.append(
                            {
                                "kind": ffn_kind,
                                "proj": proj_name,
                                "module": ffn_mod,
                                "linear": lin,
                                "start": 0,
                                "end": ane_rows,
                                "ane_rows": ane_rows,
                                "pair_idx1": None,
                            }
                        )
                mlp_added += 1

    return async_b0, async_b1, sync_b0, sync_b1


def _compile_planned_banks(
    bank0_specs: list[dict[str, Any]],
    bank1_specs: list[dict[str, Any]],
    *,
    sequence_length: int,
    dual_ane: bool,
) -> tuple[list[Any], list[Any], bool, int]:
    """Incrementally stage FP32 weights into INT8 ANE banks and compile.

    Returns ``(models0, models1, effective_dual_ane, resident_program_count)``.
    If ``dual_ane`` is requested on a single-ANE Mac where pinning instance 2
    fails, automatically falls back to single-ANE (``ane_instance=0``).
    """
    if not bank0_specs:
        return [], [], bool(dual_ane), 0

    b0 = ane_fast.ane_linear_bank_builder(sequence_length)
    bytes0: list[int] = []
    for spec in bank0_specs:
        w = _dequantize_rows_f32(spec["linear"], spec["start"], spec["end"])
        b0.add(w)
        bytes0.append(int(w.shape[0]) * int(w.shape[1]))
        del w

    b1 = ane_fast.ane_linear_bank_builder(sequence_length) if bank1_specs else None
    bytes1: list[int] = []
    for spec in bank1_specs:
        w = _dequantize_rows_f32(spec["linear"], spec["start"], spec["end"])
        b1.add(w)
        bytes1.append(int(w.shape[0]) * int(w.shape[1]))
        del w

    effective_dual = bool(dual_ane and b1 is not None)
    if effective_dual:
        try:
            models0, n0 = _compile_bank_spans(b0, bytes0, ane_instance=1)
            models1, n1 = _compile_bank_spans(b1, bytes1, ane_instance=2)
            return models0, models1, True, n0 + n1
        except Exception as exc:
            logger.info(
                "Mistral5 dual-ANE pinning unavailable (%s); using single ANE",
                exc,
            )
            effective_dual = False

    models0, n0 = _compile_bank_spans(b0, bytes0, ane_instance=0)
    if b1 is not None:
        models1, n1 = _compile_bank_spans(b1, bytes1, ane_instance=0)
    else:
        models1, n1 = [], 0
    return models0, models1, effective_dual, n0 + n1


def _compile_fused_shared_banks(
    layers: list[Any],
    *,
    sequence_length: int,
    max_layers: int,
    dual_ane: bool,
) -> tuple[dict[int, _AneFusedClampedReLU2State], int, bool]:
    """Compile FP16-fused Dual-ANE ClampedReLU2 banks for MoE shared experts.

    Splits each ``shared_experts`` hidden dimension ``H`` in half across ANE
    instances 1 and 2 so ``y = y0 + y1`` runs completely in FP16 with zero
    per-row INT8 re-quantization loss.
    """
    if not dual_ane or not ane_fast.has_symbol("AneClampedReLU2BankBuilder"):
        return {}, 0, False

    eligible: list[tuple[int, ClampedReLU2FeedForward]] = []
    for layer_idx, layer in enumerate(layers):
        if len(eligible) >= max_layers:
            break
        mlp = layer.mlp
        if not isinstance(mlp, MistralLatentMoE):
            continue
        if getattr(getattr(mlp, "switch_mlp", None), "offloaded", False):
            continue
        ffn = mlp.shared_experts
        if not (
            _is_eligible_affine_linear(ffn.w1)
            and _is_eligible_affine_linear(ffn.w2)
            and int(ffn.w1.weight.shape[0]) % 2 == 0
        ):
            continue
        eligible.append((layer_idx, ffn))

    if not eligible:
        return {}, 0, False

    fb0 = ane_fast.ane_clamped_relu2_bank_builder(sequence_length)
    fb1 = ane_fast.ane_clamped_relu2_bank_builder(sequence_length)
    bytes0: list[int] = []
    bytes1: list[int] = []
    out_dims: list[int] = []

    for _layer_idx, ffn in eligible:
        w1_full = _dequantize_full_f32(ffn.w1)
        w2_full = _dequantize_full_f32(ffn.w2)
        h_half = int(w1_full.shape[0]) // 2
        out_dim = int(w2_full.shape[0])
        clamp_scale = float(getattr(ffn, "clamp_scale", 16.0))

        w1_0 = mx.contiguous(w1_full[:h_half])
        w2_0 = mx.contiguous(w2_full[:, :h_half])
        w1_1 = mx.contiguous(w1_full[h_half:])
        w2_1 = mx.contiguous(w2_full[:, h_half:])
        mx.eval(w1_0, w2_0, w1_1, w2_1)

        fb0.add(w1_0, w2_0, clamp_scale)
        fb1.add(w1_1, w2_1, clamp_scale)
        bytes0.append((int(w1_0.size) + int(w2_0.size)) * 2)
        bytes1.append((int(w1_1.size) + int(w2_1.size)) * 2)
        out_dims.append(out_dim)
        del w1_full, w2_full, w1_0, w2_0, w1_1, w2_1

    try:
        m0_list, n0 = _compile_bank_spans(fb0, bytes0, ane_instance=1)
        m1_list, n1 = _compile_bank_spans(fb1, bytes1, ane_instance=2)
    except Exception as exc:
        logger.warning(
            "Mistral5 FP16 fused shared_experts bank compile failed (%s); "
            "falling back to single-chunk Option 2",
            exc,
        )
        return {}, 0, False

    fused_map: dict[int, _AneFusedClampedReLU2State] = {}
    for (layer_idx, _ffn), m0, m1, out_dim in zip(
        eligible, m0_list, m1_list, out_dims, strict=True
    ):
        ane_fast.ane_pair_shared_inputs(m0, m1)
        fused_map[layer_idx] = _AneFusedClampedReLU2State(
            sequence_length=sequence_length,
            model0=m0,
            model1=m1,
            output_dim=out_dim,
        )
    return fused_map, n0 + n1, True


def _attach_compiled_states(
    bank0_specs: list[dict[str, Any]],
    models0: list[Any],
    models1: list[Any],
    *,
    sequence_length: int,
) -> tuple[dict[str, int], dict[int, tuple[Any, Any]]]:
    """Attach compiled ANE states onto layers/FFNs and return counts + attn_map."""
    ffn_parts: dict[int, dict[str, Any]] = {}
    attn_map: dict[int, tuple[Any, Any]] = {}
    counts = {
        "shortcut": 0,
        "dense_wqkv": 0,
        "shared": 0,
        "dense_ffn": 0,
        "paired": 0,
    }

    for idx0, spec in enumerate(bank0_specs):
        lin = spec["linear"]
        out_dim = int(lin.weight.shape[0])
        ane_rows = int(spec["ane_rows"])
        m0 = models0[idx0]
        p1 = spec["pair_idx1"]
        m1 = models1[p1] if p1 is not None else None
        if m1 is not None:
            ane_fast.ane_pair_shared_inputs(m0, m1)
            counts["paired"] += 1

        if ane_rows < out_dim:
            gw, gs, gb = _slice_gpu_suffix(lin, ane_rows)
        else:
            gw = gs = gb = None

        kind = spec["kind"]
        if kind == "shortcut_wqkv":
            use_async = bool(spec["use_async"] and m1 is not None)
            state = _AneShortcutMoEState(
                sequence_length=sequence_length,
                model0=m0,
                model1=m1,
                gpu_weight=gw,
                gpu_scales=gs,
                gpu_biases=gb,
                bits=int(lin.bits),
                group_size=int(lin.group_size),
                use_async_overlap=use_async,
                slot=int(spec.get("slot", 0)),
                is_linear_attention=bool(spec.get("is_linear_attention", True)),
            )
            object.__setattr__(spec["layer"], "_omlx_ane_shortcut_state", state)
            if use_async and gw is None and m1 is not None and "layer_idx" in spec:
                attn_map[int(spec["layer_idx"])] = (m0, m1)
            counts["shortcut"] += 1
        elif kind == "dense_wqkv":
            state = _AneLinearSliceState(
                sequence_length=sequence_length,
                model0=m0,
                model1=m1,
                gpu_weight=gw,
                gpu_scales=gs,
                gpu_biases=gb,
                bits=int(lin.bits),
                group_size=int(lin.group_size),
                profile_category=1,
            )
            object.__setattr__(spec["layer"].self_attn, "_omlx_ane_wqkv_state", state)
            counts["dense_wqkv"] += 1
        elif kind in ("shared_ffn", "dense_ffn"):
            mod = spec["module"]
            entry = ffn_parts.setdefault(id(mod), {"module": mod, "kind": kind})
            entry[spec["proj"]] = _AneLinearSliceState(
                sequence_length=sequence_length,
                model0=m0,
                model1=m1,
                gpu_weight=gw,
                gpu_scales=gs,
                gpu_biases=gb,
                bits=int(lin.bits),
                group_size=int(lin.group_size),
                profile_category=0,
            )

    for entry in ffn_parts.values():
        if "w1" in entry and "w2" in entry:
            ffn_state = _AneClampedReLU2State(
                sequence_length=sequence_length,
                w1_state=entry["w1"],
                w2_state=entry["w2"],
            )
            object.__setattr__(entry["module"], "_omlx_ane_ffn_state", ffn_state)
            if entry["kind"] == "shared_ffn":
                counts["shared"] += 1
            else:
                counts["dense_ffn"] += 1

    return counts, attn_map


def _compile_and_attach_plan(
    async_b0: list[dict[str, Any]],
    async_b1: list[dict[str, Any]],
    sync_b0: list[dict[str, Any]],
    sync_b1: list[dict[str, Any]],
    *,
    sequence_length: int,
    dual_ane: bool,
) -> tuple[dict[str, int], int, bool, dict[int, tuple[Any, Any]]]:
    """Compile separate async and sync bank pairs and attach all states."""
    resident_programs = 0
    effective_dual = bool(dual_ane)
    attn_map: dict[int, tuple[Any, Any]] = {}
    counts = {
        "shortcut": 0,
        "dense_wqkv": 0,
        "shared": 0,
        "dense_ffn": 0,
        "paired": 0,
    }
    for b0_specs, b1_specs in ((async_b0, async_b1), (sync_b0, sync_b1)):
        if not b0_specs:
            continue
        m0, m1, eff, n_progs = _compile_planned_banks(
            b0_specs,
            b1_specs,
            sequence_length=sequence_length,
            dual_ane=effective_dual,
        )
        effective_dual = effective_dual and eff
        resident_programs += n_progs
        part, part_attn = _attach_compiled_states(
            b0_specs, m0, m1, sequence_length=sequence_length
        )
        attn_map.update(part_attn)
        for k, v in part.items():
            counts[k] += v
    return counts, resident_programs, effective_dual, attn_map


def enable_mistral5_ane_prefill(
    model: Any,
    *,
    sequence_length: int = 2048,
    fraction: float = 0.55,
    shared_fraction: float = 0.0,
    max_layers: int = 64,
    gdn: bool = True,
    gdn_fraction: float = 1.0,
    gdn_max_layers: int = 48,
    dual_ane: bool = True,
    causal_pipeline: bool = False,
) -> int:
    """Compile and attach Mistral Large 5 Option 2 / Causal Pipeline ANE banks.

    Returns total accelerated modules (MLP + GDP/SparseMQA layers), or ``0`` if
    ineligible (e.g., NAX GPU, ANE unavailable, or no eligible affine layers).
    """
    disable_mistral5_ane_prefill(model)

    if is_nax_available():
        logger.info("Mistral Large 5 ANE prefill skipped: disabled on NAX GPUs")
        _record_status(model, sequence_length=sequence_length, nax_excluded=True)
        return 0

    if not ane_fast.ane_available() or not ane_fast.ane_bank_compiler_available():
        logger.info(
            "Mistral Large 5 ANE prefill skipped: ANE bank compiler unavailable"
        )
        _record_status(model, sequence_length=sequence_length)
        return 0

    if sequence_length < _MIN_SEQUENCE_LENGTH or sequence_length % _SEQUENCE_ALIGNMENT:
        raise ValueError(
            f"Mistral5 ANE sequence_length must be >= {_MIN_SEQUENCE_LENGTH} "
            f"and a multiple of {_SEQUENCE_ALIGNMENT}, got {sequence_length}"
        )

    layers = _iter_mistral5_layers(model)
    if not layers:
        _record_status(model, sequence_length=sequence_length)
        return 0

    fw_events = ane_fast.ane_fw_events_available()
    use_dual = bool(dual_ane and ane_fast.has_symbol("ane_dual_affine_qmm_t"))
    want_causal = bool(
        causal_pipeline
        and use_dual
        and gdn
        and fw_events
        and ane_fast.has_symbol("ane_dual_launch")
        and ane_fast.has_symbol("AneClampedReLU2BankBuilder")
    )

    async_b0, async_b1, sync_b0, sync_b1 = _build_bank_plan_for_layers(
        layers,
        sequence_length=sequence_length,
        gdn=gdn,
        gdn_fraction=float(gdn_fraction),
        gdn_max_layers=int(gdn_max_layers),
        shared_fraction=float(shared_fraction),
        mlp_fraction=float(fraction),
        max_layers=int(max_layers),
        dual_ane=use_dual,
        fw_events=fw_events,
        causal_pipeline=want_causal,
    )
    if not async_b0 and not sync_b0:
        _record_status(model, sequence_length=sequence_length)
        return 0

    t0 = time.perf_counter()
    counts, resident, effective_dual, attn_map = _compile_and_attach_plan(
        async_b0,
        async_b1,
        sync_b0,
        sync_b1,
        sequence_length=sequence_length,
        dual_ane=use_dual,
    )

    causal_cfg: _Mistral5CausalPipelineConfig | None = None
    if want_causal and effective_dual and attn_map:
        fused_map, fused_banks, fused_ok = _compile_fused_shared_banks(
            layers,
            sequence_length=sequence_length,
            max_layers=int(max_layers),
            dual_ane=effective_dual,
        )
        if fused_ok and fused_map:
            causal_cfg = _Mistral5CausalPipelineConfig(
                sequence_length=sequence_length,
                attn_map=attn_map,
                fused_shared_map=fused_map,
            )
            resident += fused_banks
            counts["shared"] = len(fused_map)
            counts["paired"] += len(fused_map)

    gdn_count = counts["shortcut"] + counts["dense_wqkv"]
    mlp_count = counts["shared"] + counts["dense_ffn"]
    _record_status(
        model,
        mlp_count=mlp_count,
        gdn_count=gdn_count,
        dual_count=counts["paired"] if effective_dual else 0,
        shortcut_count=counts["shortcut"],
        shared_count=counts["shared"],
        dense_count=counts["dense_ffn"],
        resident_programs=resident,
        sequence_length=sequence_length,
        causal_pipeline=causal_cfg,
    )
    logger.info(
        "Mistral5 ANE prefill enabled in %.2fs: T=%d dual_ane=%s causal_pipeline=%s "
        "shortcut_attn=%d dense_wqkv=%d shared_ffn=%d dense_ffn=%d "
        "banks=%d (gdn_frac=%.2f shared_frac=%.2f dense_frac=%.2f, %.2f GiB)",
        time.perf_counter() - t0,
        sequence_length,
        effective_dual,
        causal_cfg is not None,
        counts["shortcut"],
        counts["dense_wqkv"],
        counts["shared"],
        counts["dense_ffn"],
        resident,
        gdn_fraction,
        shared_fraction,
        fraction,
        mistral5_ane_prefill_transient_bytes(model) / (1024**3),
    )
    return mlp_count + gdn_count


def enable_layers_for_calibration(
    layers: list[Any],
    *,
    sequence_length: int,
    gdn: bool,
    gdn_fraction: float,
    shared_fraction: float,
    mlp_fraction: float,
    dual_ane: bool,
) -> tuple[bool, int]:
    """Attach ANE prefill to a small subset of layers for tuner calibration.

    Returns ``(effective_dual_ane, attached_count)``.
    """
    for layer in layers:
        layer.__dict__.pop("_omlx_ane_shortcut_state", None)
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            attn.__dict__.pop("_omlx_ane_wqkv_state", None)
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, MistralLatentMoE):
            mlp.shared_experts.__dict__.pop("_omlx_ane_ffn_state", None)
        elif isinstance(mlp, ClampedReLU2FeedForward):
            mlp.__dict__.pop("_omlx_ane_ffn_state", None)

    fw_events = ane_fast.ane_fw_events_available()
    use_dual = bool(dual_ane and ane_fast.has_symbol("ane_dual_affine_qmm_t"))
    async_b0, async_b1, sync_b0, sync_b1 = _build_bank_plan_for_layers(
        layers,
        sequence_length=sequence_length,
        gdn=gdn,
        gdn_fraction=float(gdn_fraction),
        gdn_max_layers=len(layers),
        shared_fraction=float(shared_fraction),
        mlp_fraction=float(mlp_fraction),
        max_layers=len(layers),
        dual_ane=use_dual,
        fw_events=fw_events,
        skip_last_dense_ffn=False,
    )
    if not async_b0 and not sync_b0:
        return use_dual, 0
    counts, _resident, effective_dual, _attn_map = _compile_and_attach_plan(
        async_b0,
        async_b1,
        sync_b0,
        sync_b1,
        sequence_length=sequence_length,
        dual_ane=use_dual,
    )
    total = (
        counts["shortcut"]
        + counts["dense_wqkv"]
        + counts["shared"]
        + counts["dense_ffn"]
    )
    return effective_dual, total
