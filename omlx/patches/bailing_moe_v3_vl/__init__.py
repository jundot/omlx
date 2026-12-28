# SPDX-License-Identifier: Apache-2.0
"""Ling Flash (``bailing_moe_v3_vl``) on the oMLX VLM engine.

The text model is the vendored Ling 3.x ``bailing_hybrid`` module. The vision
tower is mlx-vlm's Qwen3-VL encoder without DeepStack, followed by a
LayerNorm-only merger and Ling's two-layer ``linear_proj``.
"""

import json
import sys
from pathlib import Path

MODEL_TYPE = "bailing_moe_v3_vl"
_QUALNAME = f"mlx_lm.models.{MODEL_TYPE}"


def apply_ling_vl_patch() -> None:
    """Make ``mlx_lm.models.bailing_moe_v3_vl`` resolve to oMLX's model."""
    from . import model

    sys.modules[_QUALNAME] = model


def is_ling_dspark_target(config: dict) -> bool:
    """Identify Ling 3.3 Flash targets, not Ling 3.2 nextn checkpoints."""
    text = config.get("text_config")
    return (
        config.get("model_type") == MODEL_TYPE
        and isinstance(text, dict)
        and text.get("num_hidden_layers") == 72
        and text.get("index_compress_ratio") == 4
        and text.get("num_nextn_predict_layers") == 0
    )


def has_ling_dspark_head_wise_gate(bundle: object) -> bool:
    """Check the release's head-wise MLA gate before the draft overrides are merged."""
    if not isinstance(bundle, dict):
        return False
    text = bundle.get("text_config")
    draft = bundle.get("dspark_config")
    key = "gated_attention_proj_granularity_type"
    return (
        isinstance(text, dict)
        and text.get(key) == "head_wise"
        and isinstance(draft, dict)
        and draft.get(key, "head_wise") == "head_wise"
    )


def ling_dspark_weights(model_path: str | Path, config: dict) -> Path | None:
    """Locate the bundled BF16 draft without importing MLX or loading tensors."""
    if not is_ling_dspark_target(config):
        return None
    folder = Path(model_path) / "dspark"
    weights = folder / "draft_model.safetensors"
    if not weights.is_file():
        return None
    try:
        bundle = json.loads((folder / "config.json").read_text())
        index = json.loads((folder / "draft_model.safetensors.index.json").read_text())
    except (OSError, ValueError):
        return None
    if not has_ling_dspark_head_wise_gate(bundle) or not isinstance(index, dict):
        return None
    draft = bundle["dspark_config"]
    mapping = index.get("weight_map")
    if (
        bundle.get("dspark_bundle_format") == "namespaced_safetensors"
        and bundle.get("dspark_bundle_version") == 1
        and draft.get("architectures") == ["LingV3ForCausalLMDSparkMLA"]
        and draft.get("num_target_layers") == 72
        and draft.get("target_layer_ids") == [55, 63, 71]
        and draft.get("block_size") == 5
        and draft.get("sample_from_anchor", True) is True
        and "quantization_config" in draft
        and draft["quantization_config"] is None
        and isinstance(mapping, dict)
        and mapping.get("dspark.target_proj.weight") == weights.name
    ):
        return weights
    return None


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
