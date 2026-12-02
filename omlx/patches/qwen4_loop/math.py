# SPDX-License-Identifier: Apache-2.0
"""Adapter math for Looped Qwen3.8 (qwen4_exp), in MLX.

A faithful, dtype-generic translation of splash PR #921's Metal kernels, not a
port of their thread layout. Each function mirrors one kernel in
``runtime/metal/kernels/shared/looped_qwen.metal``; the authoritative epsilon
choices come from the struct fills in ``runtime/ops/LoopedQwen.cpp`` and the
field order in ``runtime/metal/abi/LoopedQwen.h``:

  WorkspaceEntry prep: ``norm_eps``, ``match_eps`` are separate fields
    (the bf16 fill is ``norm_eps=1e-5, match_eps=1e-6``).
  HC fp32 prep: one shared ``eps``; ``s_hat = ns * sqrt(mean(anchor^2)+eps)``.
  LoopCD: a fixed ``1e-6``.

Every reduction is over the last axis in float32, as the kernels accumulate.
"""

from __future__ import annotations

import mlx.core as mx

# bf16 WorkspaceEntry prep uses these two separate epsilons (LoopedQwen.cpp:
# LoopedWorkspacePrepParams prep{rows, hidden, 1e-5F, 1e-6F}).
NORM_EPS_BF16 = 1e-5
MATCH_EPS_BF16 = 1e-6
# The HC fp32 prep shares one eps across norm and the anchor-rms match
# (LoopedHcNormParams{rows, hc_count, hidden, 1e-6F}).
HC_EPS = 1e-6
# LoopCD's ratio-preserving scale is a fixed 1e-6 on both final and cd means.
LOOPCD_EPS = 1e-6


def _mean_sq(x: mx.array) -> mx.array:
    """mean(x^2) over the last axis, in float32."""
    xf = x.astype(mx.float32)
    return mx.mean(xf * xf, axis=-1, keepdims=True)


def _rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    """``x * rsqrt(mean(x^2)+eps) * weight`` in float32 (no bf16 store)."""
    xf = x.astype(mx.float32)
    return xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps) * weight


def _low_rank(x: mx.array, a: mx.array, b: mx.array) -> mx.array:
    """``(x @ a^T) @ b^T``: a is ``[rank, in]``, b is ``[out, rank]``.

    Matches the two chained ``addGgufFloat`` calls that turn a concatenation or
    a normalized stream into a low-rank ``delta`` before a combine kernel.
    """
    low = x.astype(mx.float32) @ a.astype(mx.float32).T
    return low @ b.astype(mx.float32).T


def workspace_entry_prep(
    anchor: mx.array,
    s_prev: mx.array,
    norm_s: mx.array,
    norm_a: mx.array,
    *,
    norm_eps: float = NORM_EPS_BF16,
    match_eps: float = MATCH_EPS_BF16,
) -> tuple[mx.array, mx.array]:
    """``looped_rms_norm_concat_bf16``: return ``(s_hat, concat)``.

    ``s_hat`` re-normalizes ``s_prev`` to ``anchor``'s magnitude; ``concat`` is
    ``[norm(s_prev), norm(anchor)]``, the entry-LoRA's input. The bf16 store is
    modeled by casting back to ``anchor``'s dtype.
    """
    ns = _rms_norm(s_prev, norm_s, norm_eps)
    na = _rms_norm(anchor, norm_a, norm_eps)
    ref_rms = mx.sqrt(mx.mean(anchor.astype(mx.float32) ** 2, axis=-1, keepdims=True) + match_eps)
    mean_ns2 = mx.mean(ns * ns, axis=-1, keepdims=True)
    match_scale = ref_rms * mx.rsqrt(mean_ns2 + match_eps)
    s_hat = ns * match_scale
    store = anchor.dtype
    concat = mx.concatenate([ns.astype(store), na.astype(store)], axis=-1)
    return s_hat.astype(store), concat


def workspace_entry(
    anchor: mx.array,
    s_prev: mx.array,
    norm_s: mx.array,
    norm_a: mx.array,
    entry_a: mx.array,
    entry_b: mx.array,
    gs_eff: mx.array,
    gm_eff: mx.array,
    *,
    norm_eps: float = NORM_EPS_BF16,
    match_eps: float = MATCH_EPS_BF16,
) -> mx.array:
    """Entry + the combine kernel: ``out = anchor + gs_eff*(s_hat-anchor) + gm_eff*delta``."""
    s_hat, concat = workspace_entry_prep(
        anchor, s_prev, norm_s, norm_a, norm_eps=norm_eps, match_eps=match_eps
    )
    delta = _low_rank(concat, entry_a, entry_b)
    out = (
        anchor.astype(mx.float32)
        + gs_eff * (s_hat.astype(mx.float32) - anchor.astype(mx.float32))
        + gm_eff * delta
    )
    return out.astype(anchor.dtype)


def cross_pass_mixer(
    x: mx.array,
    m_prev: mx.array,
    norm_w: mx.array,
    mix_a: mx.array,
    mix_b: mx.array,
    one_plus_dk: mx.array,
    g_eff: mx.array,
    *,
    eps: float = HC_EPS,
) -> mx.array:
    """``looped_cross_pass_combine_bf16`` + its prep.

    ``delta = (rms_norm(m_prev, norm_w) @ mix_a^T) @ mix_b^T``;
    ``out = x * one_plus_dk + g_eff * delta``.
    """
    normed = _rms_norm(m_prev, norm_w, eps)
    delta = _low_rank(normed, mix_a, mix_b)
    out = x.astype(mx.float32) * one_plus_dk + g_eff * delta
    return out.astype(x.dtype)


def loop_cd_hidden(
    m_final: mx.array,
    m_ref: mx.array,
    omega: float,
    *,
    rms_match: bool = True,
    eps: float = LOOPCD_EPS,
) -> mx.array:
    """``looped_cd_hidden_bf16``: contrastive exit, ratio-preserving when asked.

    ``h = m_final + omega*(m_final - m_ref)``, then rescaled so its rms matches
    ``m_final``'s when ``rms_match``. The HC fp32 variant is the same formula on
    the ``hc_count*hidden`` stream with the reduction over that width.
    """
    final = m_final.astype(mx.float32)
    ref = m_ref.astype(mx.float32)
    h = final + omega * (final - ref)
    if rms_match:
        mean_f2 = mx.mean(final * final, axis=-1, keepdims=True)
        mean_h2 = mx.mean(h * h, axis=-1, keepdims=True)
        h = h * mx.sqrt(mean_f2 + eps) * mx.rsqrt(mean_h2 + eps)
    return h.astype(m_final.dtype)


def lora_slice_add(
    dst: mx.array, x: mx.array, a: mx.array, b: mx.array, offset: int = 0
) -> mx.array:
    """``looped_lora_b_add_bf16``: add ``(x @ a^T) @ b^T`` into a column slice.

    ``dst[..., offset : offset+out] += delta`` in float32, stored back in
    ``dst``'s dtype. ``a`` is ``[rank, in]``, ``b`` is ``[out, rank]``. ``b`` is
    expected pre-scaled by ``alpha/rank`` (and, on core passes, by the
    pass/remaining gate ``1 + pass_delta + rem_delta``) as ``bEff`` in the ABI.
    """
    out_dims = b.shape[0]
    delta = _low_rank(x, a, b)
    head = dst[..., :offset].astype(mx.float32)
    mid = dst[..., offset : offset + out_dims].astype(mx.float32) + delta
    tail = dst[..., offset + out_dims :].astype(mx.float32)
    return mx.concatenate([head, mid, tail], axis=-1).astype(dst.dtype)


def swiglu(gate: mx.array, up: mx.array) -> mx.array:
    """``looped_swiglu_bf16``: ``silu(gate) * up``, ``silu(g) = g / (1+exp(-g))``."""
    g = gate.astype(mx.float32)
    u = up.astype(mx.float32)
    return (g * mx.sigmoid(g) * u).astype(gate.dtype)


def extract_shared_gate(routing_weights: mx.array, shared_slot: int) -> tuple[mx.array, mx.array]:
    """``looped_moe_extract_shared_gate_f32``: pull and zero the shared slot.

    Returns ``(routing_weights with the slot zeroed, per-row shared gate)`` so the
    stock MoE accumulates routed experts alone and the shared expert is added
    separately with ``scaled_add``.
    """
    routing_weights = routing_weights.astype(mx.float32)
    shared_gate = routing_weights[..., shared_slot : shared_slot + 1]
    zero = mx.zeros_like(shared_gate)
    updated = mx.concatenate(
        [routing_weights[..., :shared_slot], zero, routing_weights[..., shared_slot + 1 :]],
        axis=-1,
    )
    return updated, shared_gate[..., 0]


def scaled_add(dst: mx.array, src: mx.array, scale_row: mx.array) -> mx.array:
    """``looped_scaled_add_bf16``: ``dst += scale_row[:, None] * src``.

    ``scale_row`` is ``[rows]`` (or broadcastable over all but the last axis).
    """
    scale = scale_row.astype(mx.float32)
    while scale.ndim < dst.ndim:
        scale = mx.expand_dims(scale, axis=-1)
    return (dst.astype(mx.float32) + scale * src.astype(mx.float32)).astype(dst.dtype)
