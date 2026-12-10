# SPDX-License-Identifier: Apache-2.0
"""Ling 3.2 Flash (``bailing_moe_v3_vl``) on the oMLX VLM engine.

The text model is the vendored Ling 3.x ``bailing_hybrid`` module. The vision
tower is mlx-vlm's Qwen3-VL encoder without DeepStack, followed by a
LayerNorm-only merger and Ling's two-layer ``linear_proj``.
"""

import sys

MODEL_TYPE = "bailing_moe_v3_vl"
_QUALNAME = f"mlx_lm.models.{MODEL_TYPE}"


def apply_ling_vl_patch() -> None:
    """Make ``mlx_lm.models.bailing_moe_v3_vl`` resolve to oMLX's model."""
    # Importing the model registers the vendored Ling 3.x text model with mlx-lm.
    from . import model

    sys.modules[_QUALNAME] = model


def with_nextn_default(config: dict) -> dict:
    """Declare the nextn layer the released Ling 3.2 config leaves out.

    The checkpoint ships one nextn layer as ``model.layers.<num_hidden_layers>``
    while ``text_config`` has no ``num_nextn_predict_layers``. The model drops
    the layer again when a checkpoint has no weights for it.
    """
    text = config.get("text_config")
    if (
        config.get("model_type") != MODEL_TYPE
        or not isinstance(text, dict)
        or "num_nextn_predict_layers" in text
    ):
        return config
    return {**config, "text_config": {**text, "num_nextn_predict_layers": 1}}
