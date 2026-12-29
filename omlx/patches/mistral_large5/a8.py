# SPDX-License-Identifier: Apache-2.0
"""INT8-activation (A8) prefill for Mistral Large 5 (NemoChonk) on NAX GPUs."""

from functools import partial

from mlx_lm.models.switch_layers import QuantizedSwitchLinear

from ...custom_kernels.quant_matmul import fast as quant_fast
from ..deepseek_v41.a8 import (
    _PLAN,
    MIN_TOKENS_FLOOR,
    _affine_gs64,
    _mx,
    dense_a8,
    tag_dense_a8,
)
from ..m5_gather_qmm_a8 import (
    _BITS,
    _FMT_MXFP4,
    sorted_gather_qmm_a8,
    sorted_gather_qmm_a8_mx,
)
from .kernels import A8_CALL

_ROUTING_PROJECTIONS = (
    ".gate",
    ".indexer.wq_b",
    ".indexer.wk",
    ".indexer.weights_proj",
    ".w_decay_beta",
)


def tag(model, min_tokens: int) -> int:
    """Attach A8 calls to the decoder projections and routed ``w1`` of ``model``.

    Returns how many were tagged; nothing is tagged without the A8 kernels.
    """
    if not quant_fast.oq_a8_available():
        return 0
    min_tokens = max(int(min_tokens), MIN_TOKENS_FLOOR)
    backbone = model.language_model.model
    tagged = tag_dense_a8(
        backbone, min_tokens, skip=_ROUTING_PROJECTIONS, group_scales=True
    )
    for layer in backbone.layers:
        for _, module in layer.named_modules():
            if hasattr(module, _PLAN):
                object.__setattr__(module, A8_CALL, dense_a8)
        w1 = getattr(getattr(layer.mlp, "switch_mlp", None), "w1", None)
        if type(w1) is QuantizedSwitchLinear and (
            _mx(w1, "mxfp4", 3) or _affine_gs64(w1, _BITS, 3)
        ):
            object.__setattr__(w1, A8_CALL, partial(_routed_w1, min_tokens))
            tagged += 1
    return tagged


def _routed_w1(min_tokens, w, x_tok, row_map, indices):
    if x_tok.shape[0] < min_tokens:
        return None
    if w.mode == "mxfp4":
        return sorted_gather_qmm_a8_mx(
            x_tok, w.weight, w.scales, indices, row_map, fmt=_FMT_MXFP4
        )
    return sorted_gather_qmm_a8(
        x_tok,
        w.weight,
        w.scales,
        w.biases,
        indices,
        row_map,
        group_size=w.group_size,
        bits=w.bits,
    )
