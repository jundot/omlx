# SPDX-License-Identifier: Apache-2.0
"""INT8-activation (A8) prefill for GLM-5.3-Flash on GPUs with tensor units.

Default mode (``row_scales_after=None``) scales every routed MoE and dense
activation per GS64 group so outlier channels in early layers and after SwiGLU
do not squash neighboring channels. Passing ``row_scales_after=6`` keeps GS64
scales on global layers 0..5 (where embedding-row outliers are largest) and
switches deeper layers to faster per-row scales.

Sparse-attention indexer projections (``wq_b``, ``wk``, ``weights_proj``) stay
on the A16 path so top-512 key selection is unaffected.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx

from omlx.custom_kernels.quant_matmul import fast as quant_fast

from ..deepseek_v41.a8 import (
    _PLAN,
    MIN_TOKENS_FLOOR,
    _affine_gs64,
    dense_a8,
    tag_dense_a8,
)
from ..m5_gather_qmm_a8 import sorted_gather_qmm_a8

_ROUTED = "_omlx_glm5_a8_config"
_INDEXER = ("wq_b", "wk", "weights_proj")
DEFAULT_FAST_ROW_SCALES_AFTER = 6


def dense(projection, x):
    """``x @ W.T`` through the A8 GEMM, ensuring ``x`` is contiguous.

    GLM-5.3 KDA passes non-contiguous last-axis slices (``proj[..., a:b]``)
    to ``f_b_proj`` and ``g_b_proj``; the native Stage-A kernel requires
    contiguous row-major input.
    """
    if getattr(projection, _PLAN, None) is None:
        return None
    return dense_a8(projection, mx.contiguous(x))


def _backbone(model):
    lm = getattr(model, "language_model", model)
    return getattr(lm, "model", lm)


def _affine(projection, dtype=None) -> bool:
    return _affine_gs64(projection, (2, 3, 4), 3) and (
        dtype is None or projection.scales.dtype == dtype
    )


def tag(
    model,
    min_tokens: int,
    *,
    row_scales_after: int | None = None,
) -> int:
    """Tag decoder layers of ``model`` for GLM-5.3-Flash A8 prefill.

    Returns the number of dense projections and routed expert banks tagged.
    Nothing is tagged without native A8 kernels.
    """
    if not quant_fast.oq_a8_available():
        return 0
    min_tokens = max(int(min_tokens), MIN_TOKENS_FLOOR)
    backbone = _backbone(model)
    layers = getattr(backbone, "layers", ())
    has_nones = any(layer is None for layer in layers)
    start_idx = 0 if has_nones else int(getattr(backbone, "start_idx", 0) or 0)
    tagged = 0
    for local_idx, layer in enumerate(layers):
        if layer is None:
            continue
        global_idx = start_idx + local_idx
        use_group_scales = row_scales_after is None or global_idx < int(
            row_scales_after
        )
        tagged += tag_dense_a8(
            SimpleNamespace(layers=[layer]),
            min_tokens,
            skip=_INDEXER,
            group_scales=use_group_scales,
        )
        switch = getattr(getattr(layer, "mlp", None), "switch_mlp", None)
        if switch is not None and _affine(switch.gate_proj):
            object.__setattr__(switch, _ROUTED, (min_tokens, use_group_scales))
            tagged += 1
    return tagged


def routed(switch, x, indices, scores=None):
    """Routed MoE outputs for a tagged GLM-5.3-Flash expert bank, or None."""
    cfg = getattr(switch, _ROUTED, None)
    if cfg is None or x.dtype not in (mx.float16, mx.bfloat16):
        return None
    min_tokens, use_group_scales = cfg
    dim = x.shape[-1]
    tokens = x.size // dim
    if tokens < min_tokens:
        return None
    gate, up, down = switch.gate_proj, switch.up_proj, switch.down_proj
    if not (_affine(gate, x.dtype) and _affine(up, x.dtype) and gate.bits == up.bits):
        return None

    act = getattr(switch, "activation", None)
    limit = getattr(act, "limit", None)
    swiglu_limit = float(limit) if limit is not None else None

    flat = indices.reshape(-1)
    order = mx.argsort(flat)
    sorted_ids = flat[order].astype(mx.uint32)
    row_map = (order // indices.shape[-1]).astype(mx.uint32)
    hidden = sorted_gather_qmm_a8(
        x.reshape(tokens, 1, dim),
        gate.weight,
        gate.scales,
        gate.biases,
        sorted_ids,
        row_map,
        group_size=64,
        bits=gate.bits,
        up=(up.weight, up.scales, up.biases),
        swiglu=True,
        swiglu_limit=swiglu_limit,
        group_scales=use_group_scales,
    )
    if hidden is None:
        return None

    y = None
    if _affine(down, x.dtype):
        y = sorted_gather_qmm_a8(
            hidden,
            down.weight,
            down.scales,
            down.biases,
            sorted_ids,
            mx.arange(sorted_ids.size, dtype=mx.uint32),
            group_size=64,
            bits=down.bits,
            group_scales=use_group_scales,
        )
    if y is None:
        y = down(hidden, sorted_ids, sorted_indices=True)
    y = y[mx.argsort(order)].reshape(*indices.shape, -1)
    if scores is not None:
        y = (y * scores[..., None]).sum(axis=-2).astype(x.dtype)
    return y
