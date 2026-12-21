# SPDX-License-Identifier: Apache-2.0
"""Opt-in ANE/GPU hybrid prefill for Qwen4-Exp / Qwen4-MoE (e.g., Qwen4-35B-A3B).

Implements a Causal 2-Chunk Half-Layer Stagger pipeline plus single-chunk ANE
prefill over all 40 layers (30 GDN + 10 QSA), supporting 4-, 5-, 6-, and 8-bit
affine checkpoints (including mixed-bit ``oQ4e`` / ``oQ6e`` / ``oQ8e``):

- **Attention input projections on ANE:**
  - GDN layers: stacked ``[in_proj_qkv, in_proj_z]`` (e.g. ``2048 -> 12288``).
  - QSA layers: stacked ``[q_proj, k_proj, v_proj, indexer.index_qk_proj]``
    (e.g. ``2048 -> 9856``).
  - Each sub-projection is dequantized using its own ``(bits, group_size)`` into
    FP32 before staging into INT8 ANE banks, so mixed-bit checkpoints work
    natively without restrictions.
- **Unbroken-GPU-stream Causal 2-Chunk Stagger (``L == 2 * T``):**
  - Supports both Dual-ANE (``ane_instance=1, 2``) and Single-ANE
    (``ane_instance=0``).
  - Immediately after consuming chunk 0's attention projection, launches chunk
    1's attention projection on ANE while the GPU executes chunk 0's attention
    tail + HyperConnection + routed MoE (``switch_mlp``) — and symmetrically
    launches chunk 0's next-layer attention projection while the GPU executes
    chunk 1's attention tail + MoE.
  - Strictly preserves chunk-0-before-chunk-1 causality on every GDN recurrence,
    QSA KV/indexer cache, and PLE conv/embedding cache update.
  - Optional FP16-fused ``shared_expert`` SwiGLU (via ``AneFusedBankBuilder``)
    overlapped with routed ``switch_mlp`` when ``shared_fraction >= 0.5``.
- **Single-chunk prefill (``L == T``):**
  - Reuses the exact same async Attn-In bank (``ane_dual_launch`` /
    ``ane_dual_consume`` over rotating slots ``0..3``) with zero extra ANE RAM.
- Explicitly disabled on NAX GPUs (M5+) where GPU-only / NAX paths win.
- Decode, speculative verify, multimodal MRoPE / ``inputs_embeds``, and
  ``row_exact_mode`` bypass ANE completely.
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
from .qwen35_ane_prefill import (
    _ANE_BANK_RETRY_SETTLE_SECONDS,
    _ane_bank_memory_headroom_ok,
)

logger = logging.getLogger(__name__)

_MIN_SEQUENCE_LENGTH = 1024
_SEQUENCE_ALIGNMENT = 64
_DEFAULT_NEAR_FULL_TAIL_SLACK = 64
_MAX_PROCS_PER_BANK = 256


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
            "Qwen4 ANE tail_padding_min_tokens must be in "
            f"[0, {sequence_length}), got {threshold}"
        )
    return threshold
# Keep each per-die bank well inside the ~4 GiB ANE address window.
_MAX_BANK_BYTES = 1536 << 20
_MIN_BANK_BYTES = 256 << 20


def _unwrap_language_model(model: Any) -> Any:
    for attr in ("language_model", "_language_model"):
        inner = getattr(model, attr, None)
        if inner is not None:
            return inner
    return model


def _iter_qwen4_layers(model: Any) -> list[Any]:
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


@dataclass(frozen=True)
class _Qwen4AttnProjEntry:
    """Compiled ANE bank pair for one Qwen4 layer's stacked attention input."""

    model0: Any
    model1: Any
    is_linear: bool
    split_points: tuple[int, ...]
    includes_indexer: bool


@dataclass(frozen=True)
class _Qwen4FusedSharedEntry:
    """Compiled FP16-fused SwiGLU ANE bank pair for one Qwen4 ``shared_expert``."""

    model0: Any
    model1: Any
    output_dim: int


@dataclass
class _Qwen4CausalPipelineConfig:
    """Runtime ANE prefill state attached to a Qwen4 model.

    Named ``_omlx_ane_causal_pipeline_config`` on the model so
    ``Scheduler._detect_qwen35_ane_causal_prefill_floor`` and the ANE tuner
    detect it automatically.
    """

    sequence_length: int
    attn_map: dict[int, _Qwen4AttnProjEntry]
    shared_map: dict[int, _Qwen4FusedSharedEntry]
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
        for sh in self.shared_map.values():
            models.extend([sh.model0, sh.model1])
        return models


class _PrecomputedQSAWrapper:
    """Temporarily serves ANE-computed Q/K/V (and optional index_qk) to QSA."""

    def __init__(
        self,
        attn: Any,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        idx_qk: mx.array | None = None,
    ) -> None:
        self.attn = attn
        self.q = q
        self.k = k
        self.v = v
        self.idx_qk = idx_qk

    def __enter__(self) -> None:
        a = self.attn
        q, k, v = self.q, self.k, self.v
        a.__dict__["q_proj"] = lambda _x, _r=q: _r
        a.__dict__["k_proj"] = lambda _x, _r=k: _r
        a.__dict__["v_proj"] = lambda _x, _r=v: _r
        if self.idx_qk is not None and getattr(a, "indexer", None) is not None:
            idx_qk = self.idx_qk
            a.indexer.__dict__["index_qk_proj"] = lambda _x, _r=idx_qk: _r

    def __exit__(self, *exc: Any) -> None:
        a = self.attn
        for name in ("q_proj", "k_proj", "v_proj"):
            a.__dict__.pop(name, None)
        if self.idx_qk is not None and getattr(a, "indexer", None) is not None:
            a.indexer.__dict__.pop("index_qk_proj", None)


class _PrecomputedGDNWrapper:
    """Fallback wrapper serving ANE-computed (qkv, z) to stock GDN forward."""

    def __init__(self, attn: Any, qkv: mx.array, z: mx.array) -> None:
        self.attn = attn
        self.qkv = qkv
        self.z = z

    def __enter__(self) -> None:
        a = self.attn
        qkv, z = self.qkv, self.z
        a.__dict__["in_proj_qkv"] = lambda _x, _r=qkv: _r
        a.__dict__["in_proj_z"] = lambda _x, _r=z: _r

    def __exit__(self, *exc: Any) -> None:
        a = self.attn
        a.__dict__.pop("in_proj_qkv", None)
        a.__dict__.pop("in_proj_z", None)


def _run_gdn_tail_from_proj(
    module: Any,
    inputs: mx.array,
    mixed_qkv: mx.array,
    z: mx.array,
    cache: Any,
) -> mx.array:
    """Run Qwen4 GDN tail using fused Metal prework when eligible, else stock."""
    from .qwen35_gdn_prework import _qwen4_prefill_eligible, _qwen4_prefill_kernels

    if cache is not None and _qwen4_prefill_eligible(module, inputs, None, cache):
        from mlx_vlm.models.qwen3_5 import language as q35

        length = inputs.shape[1]
        b, a = module._project_gates(inputs)
        conv_state = cache[0]
        if conv_state is None:
            conv_state = mx.zeros((1, 3, module.conv_dim), dtype=inputs.dtype)
        prework, norm_gate = _qwen4_prefill_kernels()
        hk, hv = module.num_k_heads, module.num_v_heads
        dk, dv = module.head_k_dim, module.head_v_dim
        q, k, v, next_conv = prework(
            inputs=[
                mixed_qkv,
                conv_state,
                module.conv1d.weight,
                mx.array(dk**-0.5, dtype=inputs.dtype),
                mx.array(1.0, dtype=inputs.dtype),
                mx.array(length, dtype=mx.int32),
            ],
            template=[
                ("T", inputs.dtype),
                ("HK", hk),
                ("HV", hv),
                ("DK", dk),
                ("DV", dv),
                ("NKEEP", 3),
                ("C", module.conv_dim),
                ("L2", 1),
            ],
            grid=(32, length, 2 * hk + hv),
            threadgroup=(32, 1, 1),
            output_shapes=[
                (1, length, hk, dk),
                (1, length, hk, dk),
                (1, length, hv, dv),
                (1, 3, module.conv_dim),
            ],
            output_dtypes=[inputs.dtype] * 4,
        )
        cache[0] = next_conv
        out, next_state = q35.gated_delta_update(
            q, k, v, a, b, module.A_log, module.dt_bias, state=cache[1], use_kernel=True
        )
        cache[1] = next_state
        if hasattr(cache, "advance"):
            cache.advance(length)
            q35._qwen3_5_advance_lengths_info(cache, length)
        flat = norm_gate(
            inputs=[
                out,
                z,
                module.norm.weight,
                mx.array(module.norm.eps, dtype=mx.float32),
            ],
            template=[("T", out.dtype), ("HV", hv), ("DV", dv)],
            grid=(32, length, hv),
            threadgroup=(32, 1, 1),
            output_shapes=[(1, length, hv * dv)],
            output_dtypes=[out.dtype],
        )[0]
        return module.out_proj(flat)

    with _PrecomputedGDNWrapper(module, mixed_qkv, z):
        return module(inputs, mask=None, cache=cache)


def _run_routed_only_moe(mlp: Any, x: mx.array) -> mx.array:
    """Execute Qwen3_5MoeSparseMoeBlock routed experts only (no shared_expert)."""
    gates = mlp.gate(x)
    gates = mx.softmax(gates, axis=-1, precise=True)
    k = int(mlp.top_k)
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if getattr(mlp, "norm_topk_prob", True):
        scores = scores / mx.sum(scores, axis=-1, keepdims=True)
    y = mlp.switch_mlp(x, inds)
    return (y * scores[..., None]).sum(axis=-2)


def _run_attn_tail(
    layer_idx: int,
    layer: Any,
    mixed: mx.array,
    proj: mx.array | None,
    lcache: Any,
    entry: _Qwen4AttnProjEntry | None,
    position_ids: mx.array | None = None,
) -> mx.array:
    if entry is None or proj is None:
        if layer.is_linear:
            return layer["linear_attn"](mixed, mask=None, cache=lcache)
        return layer["self_attn"](
            mixed,
            mask="causal",
            cache=lcache,
            position_ids=position_ids,
            target_verify=False,
        )
    if entry.is_linear:
        qkv, z = mx.split(proj, list(entry.split_points), axis=-1)
        return _run_gdn_tail_from_proj(layer["linear_attn"], mixed, qkv, z, lcache)
    parts = mx.split(proj, list(entry.split_points), axis=-1)
    if entry.includes_indexer:
        q, k, v, idx_qk = parts
    else:
        q, k, v = parts
        idx_qk = None
    with _PrecomputedQSAWrapper(layer["self_attn"], q, k, v, idx_qk):
        return layer["self_attn"](
            mixed,
            mask="causal",
            cache=lcache,
            position_ids=position_ids,
            target_verify=False,
        )


def _pad_seq_to(x: mx.array, target_len: int) -> mx.array:
    """Right-pad ``(1, r, D)`` with zeros to ``(1, target_len, D)`` for ANE."""
    r = int(x.shape[1])
    if r == target_len:
        return mx.contiguous(x)
    return mx.contiguous(mx.pad(x, [(0, 0), (0, target_len - r), (0, 0)]))


def _run_mlp_with_optional_shared(
    layer: Any,
    mm: mx.array,
    sh_entry: _Qwen4FusedSharedEntry | None,
    slot: int,
    sequence_length: int,
) -> mx.array:
    mlp = layer["mlp"]
    if sh_entry is None:
        return mlp(mm)
    r = int(mm.shape[1])
    mm_c = mx.contiguous(mm)
    mm_ane = _pad_seq_to(mm_c, sequence_length)
    tok_s = ane_fast.ane_dual_launch(
        mm_ane, sh_entry.model0, sh_entry.model1, slot=slot, profile_category=0
    )
    mx.async_eval(tok_s)
    routed = _run_routed_only_moe(mlp, mm_c)
    gate = mx.sigmoid(mlp.shared_expert_gate(mm_c))
    mx.async_eval(routed, gate)
    ys = ane_fast.ane_dual_consume(
        tok_s,
        sh_entry.model0,
        sh_entry.model1,
        slot=slot,
        fuse_swiglu=False,
        profile_category=0,
        output_dtype=routed.dtype,
    )
    if r < sequence_length:
        ys = ys[:, :r, :]
    d = sh_entry.output_dim
    return routed + gate * (ys[..., :d] + ys[..., d:])


def _prep_attn_input(
    layer: Any,
    h_st: mx.array,
    inp_ids: mx.array,
    lcache: Any,
    write: Any,
    hc_write_fn: Any,
) -> tuple[mx.array, mx.array, mx.array]:
    if "ple" in layer:
        if write is not None:
            h_st = hc_write_fn(h_st, *write)
            write = None
        layer["ple"].ple_embedding.schedule_host_inputs(inp_ids, lcache)
        h_st = h_st + layer["ple"](h_st, inp_ids, lcache, None, target_verify=False)
    mixed, hi, iw = layer["attn_hyper_connection"](
        h_st, target_verify=False, write=write
    )
    return mx.contiguous(mixed), hi, iw


def run_qwen4_causal_pair(
    model_inner: Any,
    hidden_states: mx.array,
    inputs: mx.array,
    layer_caches: list[Any],
    config: _Qwen4CausalPipelineConfig,
    position_ids: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Execute one ``2 * sequence_length`` block via Causal 2-Chunk Stagger.

    Returns ``(mixed, final_hidden_states)`` matching ``Qwen4ExpModel.__call__``
    so Lightning MTP ``prompt_priming`` and ``hidden_sink`` work seamlessly.
    """
    from mlx_vlm.models.qwen4_exp import language as q4_lang

    seq_len = config.sequence_length
    total_len = int(hidden_states.shape[1])
    rem_len = total_len - seq_len
    inp0 = inputs[:, :seq_len]
    inp1 = inputs[:, seq_len:]
    pos0 = position_ids[..., :seq_len] if position_ids is not None else None
    pos1 = position_ids[..., seq_len:] if position_ids is not None else None
    h0 = mx.contiguous(hidden_states[:, :seq_len])
    h1 = mx.contiguous(hidden_states[:, seq_len:])
    hc_write_fn = q4_lang._hc_write

    layers = model_inner.layers
    n_layers = len(layers)
    w0: Any = None
    w1: Any = None

    # Prime Layer 0 Chunk 0
    m0, hi0, iw0 = _prep_attn_input(
        layers[0], h0, inp0, layer_caches[0], w0, hc_write_fn
    )
    e0 = config.attn_map.get(0)
    tok_a0 = None
    if e0 is not None:
        tok_a0 = ane_fast.ane_dual_launch(
            m0, e0.model0, e0.model1, slot=0, profile_category=1
        )
        mx.async_eval(tok_a0)

    for i in range(n_layers):
        layer = layers[i]
        lcache = layer_caches[i]
        entry = config.attn_map.get(i)
        sh_entry = config.shared_map.get(i)
        sa0 = (2 * i) & 3
        sa1 = (2 * i + 1) & 3

        # 1. Consume T0 attn_in -> immediately launch T1 attn_in on ANE
        if entry is not None and tok_a0 is not None:
            proj0 = ane_fast.ane_dual_consume(
                tok_a0,
                entry.model0,
                entry.model1,
                slot=sa0,
                fuse_swiglu=False,
                profile_category=1,
                output_dtype=m0.dtype,
            )
        else:
            proj0 = None

        m1, hi1, iw1 = _prep_attn_input(layer, h1, inp1, lcache, w1, hc_write_fn)
        tok_a1 = None
        if entry is not None:
            m1_ane = _pad_seq_to(m1, seq_len)
            tok_a1 = ane_fast.ane_dual_launch(
                m1_ane, entry.model0, entry.model1, slot=sa1, profile_category=1
            )
            mx.async_eval(tok_a1)

        # 2. GPU executes T0 attn tail + mlp_hc + MoE concurrently with ANE(T1)
        br0 = _run_attn_tail(i, layer, m0, proj0, lcache, entry, position_ids=pos0)
        mm0, hi0, iw0 = layer["mlp_hyper_connection"](
            hi0, target_verify=False, write=(br0, iw0)
        )
        mlp0 = _run_mlp_with_optional_shared(
            layer, mm0, sh_entry, slot=sa0, sequence_length=seq_len
        )
        h0, w0 = hi0, (mlp0, iw0)
        mx.async_eval(h0, mlp0, iw0)

        # 3. Consume T1 attn_in -> immediately launch T0 next-layer attn_in on ANE
        if entry is not None and tok_a1 is not None:
            proj1 = ane_fast.ane_dual_consume(
                tok_a1,
                entry.model0,
                entry.model1,
                slot=sa1,
                fuse_swiglu=False,
                profile_category=1,
                output_dtype=m1.dtype,
            )
            if rem_len < seq_len:
                proj1 = proj1[:, :rem_len, :]
        else:
            proj1 = None

        if i + 1 < n_layers:
            m0, hi0, iw0 = _prep_attn_input(
                layers[i + 1], h0, inp0, layer_caches[i + 1], w0, hc_write_fn
            )
            next_entry = config.attn_map.get(i + 1)
            if next_entry is not None:
                tok_a0 = ane_fast.ane_dual_launch(
                    m0,
                    next_entry.model0,
                    next_entry.model1,
                    slot=(2 * (i + 1)) & 3,
                    profile_category=1,
                )
                mx.async_eval(tok_a0)
            else:
                tok_a0 = None

        # 4. GPU executes T1 attn tail (strictly AFTER T0 cache update) + MoE
        #    concurrently with ANE(T0, L_{i+1})
        br1 = _run_attn_tail(i, layer, m1, proj1, lcache, entry, position_ids=pos1)
        mm1, hi1, iw1 = layer["mlp_hyper_connection"](
            hi1, target_verify=False, write=(br1, iw1)
        )
        mlp1 = _run_mlp_with_optional_shared(
            layer, mm1, sh_entry, slot=sa1, sequence_length=seq_len
        )
        h1, w1 = hi1, (mlp1, iw1)
        mx.async_eval(h1, mlp1, iw1)

    mixed0, final_h0 = model_inner.hyper_connection_mixer(
        h0, target_verify=False, write=w0
    )
    mixed1, final_h1 = model_inner.hyper_connection_mixer(
        h1, target_verify=False, write=w1
    )
    config.pairs += 1
    return (
        mx.concatenate([mixed0, mixed1], axis=1),
        mx.concatenate([final_h0, final_h1], axis=1),
    )


def run_qwen4_single_chunk(
    model_inner: Any,
    hidden_states: mx.array,
    inputs: mx.array,
    layer_caches: list[Any],
    config: _Qwen4CausalPipelineConfig,
    position_ids: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Execute one ``sequence_length`` chunk using the same async ANE banks."""
    from mlx_vlm.models.qwen4_exp import language as q4_lang

    seq_len = config.sequence_length
    real_len = int(hidden_states.shape[1])
    hc_write_fn = q4_lang._hc_write
    h = mx.contiguous(hidden_states)
    write: Any = None

    for i, (layer, lcache) in enumerate(
        zip(model_inner.layers, layer_caches, strict=False)
    ):
        entry = config.attn_map.get(i)
        sh_entry = config.shared_map.get(i)
        slot = i & 3
        mixed, hi, iw = _prep_attn_input(layer, h, inputs, lcache, write, hc_write_fn)
        if entry is not None:
            mixed_ane = _pad_seq_to(mixed, seq_len)
            tok = ane_fast.ane_dual_launch(
                mixed_ane, entry.model0, entry.model1, slot=slot, profile_category=1
            )
            mx.async_eval(tok)
            proj = ane_fast.ane_dual_consume(
                tok,
                entry.model0,
                entry.model1,
                slot=slot,
                fuse_swiglu=False,
                profile_category=1,
                output_dtype=mixed.dtype,
            )
            if real_len < seq_len:
                proj = proj[:, :real_len, :]
            mx.async_eval(proj)
        else:
            proj = None

        br = _run_attn_tail(
            i, layer, mixed, proj, lcache, entry, position_ids=position_ids
        )
        mm, hi, iw = layer["mlp_hyper_connection"](
            hi, target_verify=False, write=(br, iw)
        )
        mlp_out = _run_mlp_with_optional_shared(
            layer, mm, sh_entry, slot=slot, sequence_length=seq_len
        )
        h, write = hi, (mlp_out, iw)

    mixed_out, final_h = model_inner.hyper_connection_mixer(
        h, target_verify=False, write=write
    )
    config.single_chunks += 1
    return mixed_out, final_h


def _run_qwen4_gpu_chunk(
    model_inner: Any,
    hidden_states: mx.array,
    inputs: mx.array,
    layer_caches: list[Any],
    position_ids: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Run one residual short tail through ``model_inner.layers`` on GPU."""
    from mlx_vlm.models.qwen4_exp import language as q4_lang

    create_fa_mask = q4_lang._create_qwen3_5_attention_mask
    if inputs is not None:
        for index in getattr(model_inner, "_ple_layer_ids", ()):
            model_inner.layers[index]["ple"].ple_embedding.schedule_host_inputs(
                inputs, layer_caches[index]
            )
    fa_masks: dict[type, Any] = {}
    h = mx.contiguous(hidden_states)
    write: Any = None
    for layer, layer_cache in zip(model_inner.layers, layer_caches, strict=False):
        if layer.is_linear:
            layer_mask = None
        else:
            if type(layer_cache) not in fa_masks:
                fa_masks[type(layer_cache)] = create_fa_mask(h, layer_cache)
            layer_mask = fa_masks[type(layer_cache)]
        out = layer(
            h,
            inputs,
            mask=layer_mask,
            cache=layer_cache,
            position_ids=position_ids,
            target_verify=False,
            write=write,
            defer_write=True,
        )
        h, write = out[0], out[1:]
    return model_inner.hyper_connection_mixer(h, target_verify=False, write=write)


def run_qwen4_ane_tiled(
    model_inner: Any,
    hidden_states: mx.array,
    inputs: mx.array,
    layer_caches: list[Any],
    config: _Qwen4CausalPipelineConfig,
    position_ids: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Tile arbitrary Qwen4 prefill widths across causal pairs and single ANE tiles."""
    total_len = int(hidden_states.shape[1])
    seq_len = int(config.sequence_length)
    pair_len = 2 * seq_len
    single_pad_min = int(config.tail_padding_min_tokens)
    causal_tail_min = min(single_pad_min, seq_len // 4) if single_pad_min > 0 else 0

    mixed_parts: list[mx.array] = []
    hidden_parts: list[mx.array] = []
    offset = 0
    while offset < total_len:
        rem = total_len - offset
        if config.causal_pipeline and rem >= pair_len:
            end = offset + pair_len
            pos_slice = (
                position_ids[..., offset:end] if position_ids is not None else None
            )
            m_part, h_part = run_qwen4_causal_pair(
                model_inner,
                hidden_states[:, offset:end],
                inputs[:, offset:end],
                layer_caches,
                config,
                position_ids=pos_slice,
            )
        elif (
            config.causal_pipeline
            and causal_tail_min > 0
            and rem >= seq_len + causal_tail_min
        ):
            end = total_len
            pos_slice = (
                position_ids[..., offset:end] if position_ids is not None else None
            )
            m_part, h_part = run_qwen4_causal_pair(
                model_inner,
                hidden_states[:, offset:end],
                inputs[:, offset:end],
                layer_caches,
                config,
                position_ids=pos_slice,
            )
        elif rem >= seq_len:
            end = offset + seq_len
            pos_slice = (
                position_ids[..., offset:end] if position_ids is not None else None
            )
            m_part, h_part = run_qwen4_single_chunk(
                model_inner,
                hidden_states[:, offset:end],
                inputs[:, offset:end],
                layer_caches,
                config,
                position_ids=pos_slice,
            )
        elif single_pad_min > 0 and rem >= single_pad_min:
            end = total_len
            pos_slice = (
                position_ids[..., offset:end] if position_ids is not None else None
            )
            m_part, h_part = run_qwen4_single_chunk(
                model_inner,
                hidden_states[:, offset:end],
                inputs[:, offset:end],
                layer_caches,
                config,
                position_ids=pos_slice,
            )
        else:
            end = total_len
            pos_slice = (
                position_ids[..., offset:end] if position_ids is not None else None
            )
            m_part, h_part = _run_qwen4_gpu_chunk(
                model_inner,
                hidden_states[:, offset:end],
                inputs[:, offset:end],
                layer_caches,
                position_ids=pos_slice,
            )
        mixed_parts.append(m_part)
        hidden_parts.append(h_part)
        offset = end

    if len(mixed_parts) == 1:
        return mixed_parts[0], hidden_parts[0]
    return mx.concatenate(mixed_parts, axis=1), mx.concatenate(hidden_parts, axis=1)


def _compile_bank_spans(
    builder: Any,
    item_bytes: list[int],
    ane_instance: int,
    max_bank_bytes: int = _MAX_BANK_BYTES,
) -> tuple[list[Any], int]:
    """Compile a bank builder in bounded spans, halving on retry if needed."""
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
                "Insufficient memory headroom to compile Qwen4 ANE procedure bank"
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
    qsa_count: int = 0,
    shared_count: int = 0,
    dual_count: int = 0,
    resident_programs: int = 0,
    sequence_length: int = 0,
    tail_padding_min_tokens: int = 0,
    nax_excluded: bool = False,
    causal_pipeline: _Qwen4CausalPipelineConfig | None = None,
) -> None:
    targets = [model]
    lang = _unwrap_language_model(model)
    if lang is not model:
        targets.append(lang)
    inner = getattr(lang, "model", None)
    if inner is not None and inner not in targets:
        targets.append(inner)
    for target in targets:
        object.__setattr__(target, "_omlx_ane_backend", "qwen4")
        object.__setattr__(target, "_omlx_ane_mlp_prefill_count", mlp_count)
        object.__setattr__(target, "_omlx_ane_gdn_prefill_count", gdn_count)
        object.__setattr__(target, "_omlx_ane_qsa_prefill_count", qsa_count)
        object.__setattr__(target, "_omlx_ane_shared_prefill_count", shared_count)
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
    if isinstance(cfg, _Qwen4CausalPipelineConfig):
        return [m for m in cfg.iter_models() if m is not None]
    return []


def qwen4_ane_prefill_transient_bytes(model: Any) -> int:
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


def qwen4_ane_prefill_status(model: Any) -> dict[str, Any]:
    """Return JSON-serialisable ANE prefill status for a Qwen4 model."""
    attempted = getattr(model, "_omlx_ane_backend", None) == "qwen4"
    mlp = int(getattr(model, "_omlx_ane_mlp_prefill_count", 0) or 0)
    gdn = int(getattr(model, "_omlx_ane_gdn_prefill_count", 0) or 0)
    cfg = getattr(model, "_omlx_ane_causal_pipeline_config", None)
    is_q4_cfg = isinstance(cfg, _Qwen4CausalPipelineConfig)
    return {
        "backend": "qwen4",
        "attempted": attempted,
        "configured": bool(mlp or gdn),
        "shed": bool(getattr(model, "_omlx_ane_prefill_shed", False)),
        "nax_excluded": bool(getattr(model, "_omlx_ane_nax_excluded", False)),
        "mlp_layers": mlp,
        "gdn_layers": gdn,
        "qsa_layers": int(getattr(model, "_omlx_ane_qsa_prefill_count", 0) or 0),
        "shared_expert_layers": int(
            getattr(model, "_omlx_ane_shared_prefill_count", 0) or 0
        ),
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
        "causal_pipeline": bool(is_q4_cfg and cfg.active and cfg.causal_pipeline),
        "causal_pairs": int(cfg.pairs if is_q4_cfg else 0),
        "single_chunks": int(cfg.single_chunks if is_q4_cfg else 0),
    }


def disable_qwen4_ane_prefill(model: Any) -> None:
    """Remove all attached Qwen4 ANE prefill runtime states."""
    _record_status(model)
    gc.collect()


def _compile_attn_banks(
    layers: list[Any],
    *,
    sequence_length: int,
    gdn_max_layers: int,
    dual_ane: bool,
) -> tuple[dict[int, _Qwen4AttnProjEntry], int, bool, int, int]:
    """Compile stacked attention input projections (GDN + QSA) into ANE banks."""
    b0 = ane_fast.ane_linear_bank_builder(sequence_length)
    b1 = ane_fast.ane_linear_bank_builder(sequence_length)
    bytes0: list[int] = []
    bytes1: list[int] = []
    meta: list[tuple[int, bool, tuple[int, ...], bool]] = []
    gdn_count = 0
    qsa_count = 0

    for layer_idx, layer in enumerate(layers):
        if len(meta) >= gdn_max_layers:
            break
        is_linear = bool(getattr(layer, "is_linear", False))
        if is_linear:
            la = getattr(layer, "linear_attn", None)
            if la is None or not (
                _is_eligible_affine_linear(getattr(la, "in_proj_qkv", None))
                and _is_eligible_affine_linear(getattr(la, "in_proj_z", None))
            ):
                continue
            wq = _dequantize_full_f32(la.in_proj_qkv)
            wz = _dequantize_full_f32(la.in_proj_z)
            w = mx.concatenate([wq, wz], axis=0)
            split_pts = (int(wq.shape[0]),)
            includes_idx = False
            del wq, wz
        else:
            sa = getattr(layer, "self_attn", None)
            if sa is None or not (
                _is_eligible_affine_linear(getattr(sa, "q_proj", None))
                and _is_eligible_affine_linear(getattr(sa, "k_proj", None))
                and _is_eligible_affine_linear(getattr(sa, "v_proj", None))
            ):
                continue
            parts = [
                _dequantize_full_f32(sa.q_proj),
                _dequantize_full_f32(sa.k_proj),
                _dequantize_full_f32(sa.v_proj),
            ]
            indexer = getattr(sa, "indexer", None)
            idx_lin = getattr(indexer, "index_qk_proj", None) if indexer else None
            includes_idx = _is_eligible_affine_linear(idx_lin)
            if includes_idx:
                parts.append(_dequantize_full_f32(idx_lin))
            w = mx.concatenate(parts, axis=0)
            acc = 0
            sp: list[int] = []
            for p in parts[:-1]:
                acc += int(p.shape[0])
                sp.append(acc)
            split_pts = tuple(sp)
            del parts

        out_dim = int(w.shape[0])
        if out_dim % 2 != 0:
            del w
            continue
        half = out_dim // 2
        w0 = mx.contiguous(w[:half])
        w1 = mx.contiguous(w[half:])
        mx.eval(w0, w1)
        b0.add(w0)
        b1.add(w1)
        bytes0.append(int(w0.shape[0]) * int(w0.shape[1]))
        bytes1.append(int(w1.shape[0]) * int(w1.shape[1]))
        meta.append((layer_idx, is_linear, split_pts, includes_idx))
        if is_linear:
            gdn_count += 1
        else:
            qsa_count += 1
        del w, w0, w1

    if not meta:
        return {}, 0, bool(dual_ane), 0, 0

    effective_dual = bool(dual_ane)
    if effective_dual:
        try:
            m0_list, n0 = _compile_bank_spans(b0, bytes0, ane_instance=1)
            m1_list, n1 = _compile_bank_spans(b1, bytes1, ane_instance=2)
        except Exception as exc:
            logger.info(
                "Qwen4 dual-ANE pinning unavailable (%s); using single ANE", exc
            )
            effective_dual = False

    if not effective_dual:
        m0_list, n0 = _compile_bank_spans(b0, bytes0, ane_instance=0)
        m1_list, n1 = _compile_bank_spans(b1, bytes1, ane_instance=0)

    attn_map: dict[int, _Qwen4AttnProjEntry] = {}
    for (layer_idx, is_linear, split_pts, includes_idx), m0, m1 in zip(
        meta, m0_list, m1_list, strict=True
    ):
        ane_fast.ane_pair_shared_inputs(m0, m1)
        attn_map[layer_idx] = _Qwen4AttnProjEntry(
            model0=m0,
            model1=m1,
            is_linear=is_linear,
            split_points=split_pts,
            includes_indexer=includes_idx,
        )
    return attn_map, n0 + n1, effective_dual, gdn_count, qsa_count


def _compile_fused_shared_banks(
    layers: list[Any],
    *,
    sequence_length: int,
    max_layers: int,
    dual_ane: bool,
) -> tuple[dict[int, _Qwen4FusedSharedEntry], int]:
    """Compile FP16-fused SwiGLU ANE banks for Qwen4 MoE ``shared_expert``."""
    if not ane_fast.has_symbol("AneFusedBankBuilder"):
        return {}, 0

    fb0 = ane_fast.ane_fused_bank_builder(sequence_length)
    fb1 = ane_fast.ane_fused_bank_builder(sequence_length)
    bytes0: list[int] = []
    bytes1: list[int] = []
    meta: list[tuple[int, int]] = []

    for layer_idx, layer in enumerate(layers):
        if len(meta) >= max_layers:
            break
        mlp = getattr(layer, "mlp", None)
        sh = getattr(mlp, "shared_expert", None)
        if sh is None or getattr(mlp, "shared_expert_gate", None) is None:
            continue
        if not (
            _is_eligible_affine_linear(getattr(sh, "gate_proj", None))
            and _is_eligible_affine_linear(getattr(sh, "up_proj", None))
            and _is_eligible_affine_linear(getattr(sh, "down_proj", None))
            and int(sh.gate_proj.weight.shape[0]) % 2 == 0
        ):
            continue
        wg = _dequantize_full_f32(sh.gate_proj)
        wu = _dequantize_full_f32(sh.up_proj)
        wd = _dequantize_full_f32(sh.down_proj)
        hh = int(wg.shape[0]) // 2
        out_dim = int(wd.shape[0])
        g0, u0, d0 = (
            mx.contiguous(wg[:hh]),
            mx.contiguous(wu[:hh]),
            mx.contiguous(wd[:, :hh]),
        )
        g1, u1, d1 = (
            mx.contiguous(wg[hh:]),
            mx.contiguous(wu[hh:]),
            mx.contiguous(wd[:, hh:]),
        )
        mx.eval(g0, u0, d0, g1, u1, d1)
        fb0.add(g0, u0, d0)
        fb1.add(g1, u1, d1)
        bytes0.append((int(g0.size) + int(u0.size) + int(d0.size)) * 2)
        bytes1.append((int(g1.size) + int(u1.size) + int(d1.size)) * 2)
        meta.append((layer_idx, out_dim))
        del wg, wu, wd, g0, u0, d0, g1, u1, d1

    if not meta:
        return {}, 0

    inst0, inst1 = (1, 2) if dual_ane else (0, 0)
    try:
        m0_list, n0 = _compile_bank_spans(fb0, bytes0, ane_instance=inst0)
        m1_list, n1 = _compile_bank_spans(fb1, bytes1, ane_instance=inst1)
    except Exception as exc:
        logger.warning(
            "Qwen4 FP16 fused shared_expert bank compile failed (%s); "
            "keeping shared_expert on GPU",
            exc,
        )
        return {}, 0

    shared_map: dict[int, _Qwen4FusedSharedEntry] = {}
    for (layer_idx, out_dim), m0, m1 in zip(meta, m0_list, m1_list, strict=True):
        ane_fast.ane_pair_shared_inputs(m0, m1)
        shared_map[layer_idx] = _Qwen4FusedSharedEntry(
            model0=m0, model1=m1, output_dim=out_dim
        )
    return shared_map, n0 + n1


def enable_qwen4_ane_prefill(
    model: Any,
    *,
    sequence_length: int = 4096,
    tail_padding_min_tokens: int | None = None,
    shared_fraction: float = 0.0,
    max_layers: int = 64,
    gdn: bool = True,
    gdn_fraction: float = 1.0,
    gdn_max_layers: int = 64,
    dual_ane: bool = True,
    causal_pipeline: bool = True,
) -> int:
    """Compile and attach Qwen4 ANE prefill banks.

    Supports both Dual-ANE and Single-ANE Macs across 4-, 5-, 6-, and 8-bit
    affine checkpoints (including mixed-bit). Returns total accelerated
    modules (attention + shared_expert layers), or ``0`` if ineligible.
    """
    disable_qwen4_ane_prefill(model)

    if is_nax_available():
        logger.info("Qwen4 ANE prefill skipped: disabled on NAX GPUs")
        _record_status(model, sequence_length=sequence_length, nax_excluded=True)
        return 0

    if (
        not ane_fast.ane_available()
        or not ane_fast.ane_bank_compiler_available()
        or not ane_fast.ane_fw_events_available()
        or not ane_fast.has_symbol("ane_dual_launch")
    ):
        logger.info(
            "Qwen4 ANE prefill skipped: ANE bank compiler or firmware events unavailable"
        )
        _record_status(model, sequence_length=sequence_length)
        return 0

    if sequence_length < _MIN_SEQUENCE_LENGTH or sequence_length % _SEQUENCE_ALIGNMENT:
        raise ValueError(
            f"Qwen4 ANE sequence_length must be >= {_MIN_SEQUENCE_LENGTH} "
            f"and a multiple of {_SEQUENCE_ALIGNMENT}, got {sequence_length}"
        )
    eff_tail_pad = _resolve_tail_padding_min_tokens(
        sequence_length, tail_padding_min_tokens
    )

    layers = _iter_qwen4_layers(model)
    if not layers or not gdn or float(gdn_fraction) <= 0.0:
        _record_status(model, sequence_length=sequence_length)
        return 0

    t0 = time.perf_counter()
    attn_map, resident, effective_dual, gdn_count, qsa_count = _compile_attn_banks(
        layers,
        sequence_length=sequence_length,
        gdn_max_layers=int(gdn_max_layers),
        dual_ane=bool(dual_ane),
    )
    if not attn_map:
        _record_status(model, sequence_length=sequence_length)
        return 0

    shared_map: dict[int, _Qwen4FusedSharedEntry] = {}
    if float(shared_fraction) >= 0.5 and max_layers > 0:
        shared_map, sh_banks = _compile_fused_shared_banks(
            layers,
            sequence_length=sequence_length,
            max_layers=int(max_layers),
            dual_ane=effective_dual,
        )
        resident += sh_banks

    cfg = _Qwen4CausalPipelineConfig(
        sequence_length=sequence_length,
        attn_map=attn_map,
        shared_map=shared_map,
        tail_padding_min_tokens=eff_tail_pad,
        causal_pipeline=bool(causal_pipeline),
        active=True,
    )
    attn_total = gdn_count + qsa_count
    shared_total = len(shared_map)
    _record_status(
        model,
        mlp_count=shared_total,
        gdn_count=attn_total,
        qsa_count=qsa_count,
        shared_count=shared_total,
        dual_count=(attn_total + shared_total) if effective_dual else 0,
        resident_programs=resident,
        sequence_length=sequence_length,
        tail_padding_min_tokens=eff_tail_pad,
        causal_pipeline=cfg,
    )
    logger.info(
        "Qwen4 ANE prefill enabled in %.2fs: T=%d tail_pad_min=%d dual_ane=%s "
        "causal_pipeline=%s gdn=%d qsa=%d shared_ffn=%d banks=%d (%.2f GiB)",
        time.perf_counter() - t0,
        sequence_length,
        eff_tail_pad,
        effective_dual,
        bool(causal_pipeline),
        gdn_count,
        qsa_count,
        shared_total,
        resident,
        qwen4_ane_prefill_transient_bytes(model) / (1024**3),
    )
    return attn_total + shared_total
