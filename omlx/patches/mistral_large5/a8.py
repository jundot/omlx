# SPDX-License-Identifier: Apache-2.0
"""INT8-activation (A8) prefill for Mistral Large 5 (NemoChonk) on NAX GPUs.

Dense projections reuse the DeepSeek V4.1 A8 plans: affine GS64 Q4/Q5/Q6/Q8
projections run through the oQ A8 GEMM with per-GS64 activation scaling, so
squared-ReLU outputs do not let outliers set a whole row's scale. The router
gate, GDP decay/beta projection, and sparse-attention indexer projections stay
on the A16 path: they carry little of the prefill FLOPs and drive routing and
top-k selection.

Routed experts (``SwitchClampedReLU2MLP``) run their up projection (``w1``)
through the sorted A8 gather for source-precision MXFP4 (oQ4e) and affine GS64
Q2/Q3/Q4/Q6/Q8 (oQ3/oQ3.5) weights. The down projection (``w2``) stays on A16:
quantizing ``top_k * T`` rows of width 4096 for Stage A costs more than the
INT8 gather saves on M5 Max. Compacted Flash experts (``CompactSwitch``) and
offloaded experts keep their existing paths.
"""

from __future__ import annotations

import mlx.core as mx
from mlx_lm.models.switch_layers import QuantizedSwitchLinear

_DENSE_PLAN = "_omlx_a8_plan"
_ROUTED = "_omlx_ml5_a8_min_tokens"
_SKIP_DENSE = (
    ".gate",
    ".indexer.wq_b",
    ".indexer.wk",
    ".indexer.weights_proj",
    ".w_decay_beta",
)


def _backbone(model):
    lm = getattr(model, "language_model", model)
    return getattr(lm, "model", lm)


def dense(projection, x):
    """``x @ W.T`` through the A8 GEMM when tagged, or None for A16."""
    if getattr(projection, _DENSE_PLAN, None) is None:
        return None
    from ..deepseek_v41.a8 import dense_a8

    return dense_a8(projection, x)


def _routed_proj_kind(projection) -> str | None:
    if type(projection) is not QuantizedSwitchLinear or "bias" in projection:
        return None
    from ..deepseek_v41.a8 import _affine_gs64, _mx
    from ..m5_gather_qmm_a8 import _BITS as _AFFINE_ROUTED_BITS
    from ..m5_gather_qmm_a8 import mx_shape_supported

    if _mx(projection, "mxfp4", 3):
        n = int(projection.weight.shape[1])
        k = int(projection.scales.shape[-1]) * 32
        return "mxfp4" if mx_shape_supported(n, k) else None
    if _affine_gs64(projection, _AFFINE_ROUTED_BITS, 3):
        n = int(projection.weight.shape[1])
        k = int(projection.scales.shape[-1]) * 64
        if n % 64 == 0 and k % 64 == 0:
            return "affine"
    return None


def tag(model, min_tokens: int) -> int:
    """Tag decoder projections and routed expert banks of ``model`` for A8.

    Returns how many modules were tagged. MTP draft layers, ``lm_head``,
    vision modules, compacted experts (``CompactSwitch``), and offloaded
    experts are left untagged. Nothing is tagged without the A8 kernels.
    """
    from omlx.custom_kernels.quant_matmul import fast as quant_fast

    if not quant_fast.oq_a8_available():
        return 0
    from ..deepseek_v41.a8 import MIN_TOKENS_FLOOR, tag_dense_a8

    min_tokens = max(int(min_tokens), MIN_TOKENS_FLOOR)
    backbone = _backbone(model)
    tagged = tag_dense_a8(backbone, min_tokens, skip=_SKIP_DENSE, group_scales=True)

    from .moe import SwitchClampedReLU2MLP

    for layer in backbone.layers:
        switch = getattr(getattr(layer, "mlp", None), "switch_mlp", None)
        if type(switch) is not SwitchClampedReLU2MLP or getattr(
            switch, "offloaded", False
        ):
            continue
        kind = _routed_proj_kind(switch.w1)
        if kind is not None:
            object.__setattr__(switch, _ROUTED, (min_tokens, kind))
            tagged += 1
    return tagged


def routed_w1(switch, x_tok, row_map, indices):
    """Sorted routed up-projection ``w1`` through A8 gather, or None."""
    cfg = getattr(switch, _ROUTED, None)
    if cfg is None or x_tok.dtype not in (mx.float16, mx.bfloat16):
        return None
    min_tokens, kind = cfg
    if int(x_tok.shape[0]) < min_tokens:
        return None
    w1 = switch.w1
    from ..m5_gather_qmm_a8 import (
        _FMT_MXFP4,
        sorted_gather_qmm_a8,
        sorted_gather_qmm_a8_mx,
    )

    idx = indices.astype(mx.uint32)
    rmap = row_map.astype(mx.uint32)
    if kind == "mxfp4":
        return sorted_gather_qmm_a8_mx(
            x_tok,
            w1.weight,
            w1.scales,
            idx,
            rmap,
            fmt=_FMT_MXFP4,
            swiglu=False,
        )
    if w1.scales.dtype != x_tok.dtype:
        return None
    return sorted_gather_qmm_a8(
        x_tok,
        w1.weight,
        w1.scales,
        w1.biases,
        idx,
        rmap,
        group_size=64,
        bits=w1.bits,
        swiglu=False,
    )
