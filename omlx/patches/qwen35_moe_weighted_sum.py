# SPDX-License-Identifier: Apache-2.0
"""Route Qwen3.5/3.6 MoE prefill weighted-sum to a native kernel.

Stock ``SwitchGLU`` sorts routed tokens for large batches, computes expert
outputs, scatters back to ``[B, T, topk, D]``, and then applies router scores.
For Qwen MoE prefill we can consume the sorted expert output directly with the
existing native weighted-sum kernel, avoiding the scatter and expanded
intermediate. Decode and target-verify paths keep the original implementation.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from typing import Any

import mlx.core as mx

from .m5_gather_qmm import (
    fused_gate_up_activation,
    nax_batched_switch_eligible,
    nax_sorted_switch_linear,
)
from .m5_gather_qmm_a8 import try_routed_a8
from .moe_routes import sort_routes
from .qwen35_moe_router import softmax_topk_rows

logger = logging.getLogger(__name__)

_PATCHED = False
# Shorter prefill chunks keep the stock body.
_MIN_TOKENS = 1024
# Multi-request verify/batched NAX crossover measured on M5 Ultra:
# NAX beats routed_verify_window from 1.0 pair/expert (32 rows at E=256).
_NAX_MIN_ROWS_PER_EXPERT = 1
_NAX_BATCHED_DISABLED = False


def _native_weighted_sum():
    try:
        from omlx.custom_kernels.quant_matmul import fast
    except Exception:
        return None
    if not fast.has_symbol("moe_weighted_sum"):
        return None
    return fast.moe_weighted_sum


def _target_verify_arg(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    if bool(kwargs.get("target_verify", False)):
        return True
    return bool(args and isinstance(args[0], bool) and args[0])


def _should_route(self: Any, x: mx.array, target_verify: bool, min_tokens: int) -> bool:
    # Shape gates first: this runs on every MoE block call of every decode
    # step, so the common (decode) case must exit on the row-count check
    # before touching Metal state (issue #2132).
    if x.ndim != 3 or x.shape[0] * x.shape[1] < min_tokens:
        return False
    if target_verify:
        return False
    if x.dtype not in (mx.float16, mx.bfloat16):
        return False
    if not mx.metal.is_available():
        return False
    if getattr(self, "sharding_group", None) is not None:
        return False
    if getattr(self, "top_k", None) not in (6, 8, 10):
        return False
    if x.shape[0] * x.shape[1] * int(getattr(self, "top_k", 0)) < 64:
        return False
    switch_mlp = getattr(self, "switch_mlp", None)
    if switch_mlp is None or not hasattr(switch_mlp, "down_proj"):
        return False
    # Either the stock split projections or the omlx gate+up fused layout
    # (qwen35_moe_gate_up patch, issue #2238).
    return hasattr(switch_mlp, "gate_up_proj") or (
        hasattr(switch_mlp, "up_proj") and hasattr(switch_mlp, "gate_proj")
    )


def _native_switch_weighted_sum(
    switch_mlp: Any,
    x: mx.array,
    inds: mx.array,
    scores: mx.array,
    weighted_sum: Callable[..., mx.array],
) -> mx.array:
    # oQh experts read the rotated token rows, with gate | up fused.
    oqh_experts = getattr(switch_mlp, "oqh_experts", None)
    if oqh_experts is not None:
        x = switch_mlp.oqh_rotated_input(x)
    # mlx-lm's _gather_sort; the replicated rows stay lazy and are never
    # computed when the gate/up kernel reads the token rows in place.
    x_tok, row_map, idx, inv_order = sort_routes(mx.expand_dims(x, (-2, -3)), inds)
    if oqh_experts is not None:
        return weighted_sum(
            mx.contiguous(oqh_experts(x_tok[row_map], idx, sorted_indices=True)),
            mx.contiguous(inv_order.astype(mx.uint32)),
            mx.contiguous(scores.astype(mx.float32)),
        )
    if not switch_mlp.training:
        # Routed A8 (opt-in per model, see m5_gather_qmm_a8): the Gate+Up on
        # INT8 operands and the A16 Down; None keeps the A16 path below.
        routed = try_routed_a8(
            switch_mlp, (x_tok, row_map), idx, seq_len=int(x.shape[-2])
        )
        if routed is not None:
            return weighted_sum(
                mx.contiguous(routed),
                mx.contiguous(inv_order.astype(mx.uint32)),
                mx.contiguous(scores.astype(mx.float32)),
            )
    x_sorted = x_tok[row_map]
    if switch_mlp.training:
        idx = mx.stop_gradient(idx)

    gate_up = getattr(switch_mlp, "gate_up_proj", None)
    x_act = None
    if gate_up is not None:
        if not switch_mlp.training:
            # M5: the activation in the [gate; up] matmul's epilogue, rows
            # read through the row map (bit-identical; None keeps the split
            # + activation below).
            x_act = fused_gate_up_activation(
                gate_up,
                x_sorted,
                idx,
                switch_mlp.activation,
                token_rows=(x_tok, row_map),
            )
        if x_act is None:
            x_gate_up = gate_up(x_sorted, idx, sorted_indices=True)
            x_gate, x_up = mx.split(x_gate_up, 2, axis=-1)
    else:
        x_up = switch_mlp.up_proj(x_sorted, idx, sorted_indices=True)
        x_gate = switch_mlp.gate_proj(x_sorted, idx, sorted_indices=True)
    if x_act is None:
        x_act = switch_mlp.activation(x_up, x_gate)
    x_sorted = switch_mlp.down_proj(
        x_act,
        idx,
        sorted_indices=True,
    )
    return weighted_sum(
        mx.contiguous(x_sorted),
        mx.contiguous(inv_order.astype(mx.uint32)),
        mx.contiguous(scores.astype(mx.float32)),
    )


def _call_shared_expert(self: Any, x: mx.array, target_verify: bool) -> mx.array:
    shared_expert = self.shared_expert
    try:
        return shared_expert(x, target_verify)
    except TypeError:
        return shared_expert(x)


def _fast_moe(self: Any, x: mx.array, target_verify: bool) -> mx.array:
    weighted_sum = _native_weighted_sum()
    if weighted_sum is None:
        raise RuntimeError("moe_weighted_sum native kernel is unavailable")

    gates = self.gate(x)
    gates = mx.softmax(gates, axis=-1, precise=True)

    k = self.top_k
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if getattr(self, "norm_topk_prob", True):
        scores = scores / scores.sum(axis=-1, keepdims=True)

    y = _native_switch_weighted_sum(self.switch_mlp, x, inds, scores, weighted_sum)

    if hasattr(self, "shared_expert") and hasattr(self, "shared_expert_gate"):
        shared_y = _call_shared_expert(self, x, target_verify)
        shared_y = mx.sigmoid(self.shared_expert_gate(x)) * shared_y
        y = y + shared_y
    return y


def routed_nax_moe(
    block: Any, x: mx.array, *, target_verify: bool = False
) -> mx.array | None:
    """Run a multi-row Qwen MoE block on M5 NAX with fused weighted-sum.

    Uses ``sort_routes`` + ``fused_gate_up_activation(..., row_map=...)`` +
    ``nax_sorted_switch_linear`` + native ``moe_weighted_sum`` from 1.0 pair
    per expert upward, where NAX beats per-row verify windows on M5 Ultra.
    Returns None when unsupported or below the crossover so callers keep
    their window or stock path.
    """
    global _NAX_BATCHED_DISABLED
    if _NAX_BATCHED_DISABLED or x.ndim != 3 or x.dtype not in (mx.float16, mx.bfloat16):
        return None
    if getattr(block, "sharding_group", None) is not None:
        return None
    top_k = getattr(block, "top_k", None)
    if top_k not in (6, 8, 10):
        return None
    switch_mlp = getattr(block, "switch_mlp", None)
    if switch_mlp is None or getattr(switch_mlp, "oqh_experts", None) is not None:
        return None
    rows = x.shape[0] * x.shape[1]
    pairs = rows * int(top_k)
    if not nax_batched_switch_eligible(
        switch_mlp,
        x.dtype,
        pairs,
        min_rows_per_expert=_NAX_MIN_ROWS_PER_EXPERT,
    ):
        return None
    weighted_sum = _native_weighted_sum()
    if weighted_sum is None:
        return None

    try:
        logits = block.gate(x)
        norm_topk = getattr(block, "norm_topk_prob", True)
        routing = (
            softmax_topk_rows(logits, int(top_k), max_rows=rows) if norm_topk else None
        )
        if routing is not None:
            inds, scores = routing
        else:
            gates = mx.softmax(logits, axis=-1, precise=True)
            inds = mx.argpartition(gates, kth=-int(top_k), axis=-1)[..., -int(top_k) :]
            scores = mx.take_along_axis(gates, inds, axis=-1)
            if norm_topk:
                scores = scores / scores.sum(axis=-1, keepdims=True)

        x_tok, row_map, idx, inv_order = sort_routes(mx.expand_dims(x, (-2, -3)), inds)
        idx32 = idx.astype(mx.uint32)
        rmap32 = row_map.astype(mx.uint32)
        x_sorted_lazy = x_tok[rmap32]
        x_act = fused_gate_up_activation(
            switch_mlp.gate_up_proj,
            x_sorted_lazy,
            idx32,
            switch_mlp.activation,
            token_rows=(x_tok, rmap32),
            min_rows_per_expert=_NAX_MIN_ROWS_PER_EXPERT,
        )
        if x_act is None:
            return None
        down_out = nax_sorted_switch_linear(
            switch_mlp.down_proj,
            x_act,
            idx32,
            min_rows_per_expert=_NAX_MIN_ROWS_PER_EXPERT,
        )
        if down_out is None:
            return None
        y = weighted_sum(
            mx.contiguous(down_out),
            mx.contiguous(inv_order.astype(mx.uint32)),
            mx.contiguous(scores.astype(mx.float32)),
        )
        if hasattr(block, "shared_expert") and hasattr(block, "shared_expert_gate"):
            shared_y = _call_shared_expert(block, x, target_verify)
            shared_y = mx.sigmoid(block.shared_expert_gate(x)) * shared_y
            y = y + shared_y
        return y
    except Exception:
        _NAX_BATCHED_DISABLED = True
        logger.warning("Qwen MoE batched NAX fast path failed; fallback", exc_info=True)
        return None


def _make_patched_call(orig_call: Callable[..., mx.array], min_tokens: int):
    def patched(self, x: mx.array, *args, **kwargs):
        # Decode fast path: one shape check before any argument parsing.
        if x.ndim != 3 or x.shape[0] * x.shape[1] < min_tokens:
            return orig_call(self, x, *args, **kwargs)
        target_verify = _target_verify_arg(args, kwargs)
        if not _should_route(self, x, target_verify, min_tokens):
            return orig_call(self, x, *args, **kwargs)
        try:
            return _fast_moe(self, x, target_verify)
        except Exception:
            logger.warning("Qwen MoE weighted-sum fast path failed", exc_info=True)
            return orig_call(self, x, *args, **kwargs)

    return patched


def _patch_class(module_name: str, class_name: str, min_tokens: int) -> bool:
    try:
        module = importlib.import_module(module_name)
    except Exception:
        return False
    cls = getattr(module, class_name, None)
    if cls is None:
        return False
    if getattr(cls, "_omlx_qwen_moe_weighted_sum_patched", False):
        return True

    orig = cls.__call__
    cls.__call__ = _make_patched_call(orig, min_tokens)
    cls._omlx_qwen_moe_weighted_sum_patched = True
    cls._omlx_qwen_moe_weighted_sum_original_call = orig
    return True


def apply_qwen35_moe_weighted_sum_patch() -> bool:
    global _PATCHED
    if _PATCHED:
        return True
    if _native_weighted_sum() is None:
        logger.debug("Qwen MoE weighted-sum native kernel unavailable; patch skipped")
        return False

    min_tokens = _MIN_TOKENS
    patched = False
    patched |= _patch_class(
        "mlx_vlm.models.qwen3_5_moe.language",
        "Qwen3_5MoeSparseMoeBlock",
        min_tokens,
    )
    patched |= _patch_class(
        "mlx_lm.models.qwen3_moe", "Qwen3MoeSparseMoeBlock", min_tokens
    )
    patched |= _patch_class(
        "mlx_lm.models.qwen3_5", "SparseMoeBlock", min_tokens
    )

    _PATCHED = patched
    if patched:
        logger.info(
            "Qwen3.5/3.6 MoE weighted-sum patch applied (min_tokens=%d)",
            min_tokens,
        )
    return patched


__all__ = ["apply_qwen35_moe_weighted_sum_patch", "routed_nax_moe"]
