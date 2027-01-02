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

LING_DSPARK_BLOCK = 5
LING_DSPARK_TAPS = (55, 63, 71)
_DSPARK_ARCHITECTURE = "LingV3ForCausalLMDSparkMLA"


def apply_ling_vl_patch() -> None:
    """Make ``mlx_lm.models.bailing_moe_v3_vl`` resolve to oMLX's model."""
    from . import model

    sys.modules[_QUALNAME] = model


def is_ling_dspark_target(config: dict) -> bool:
    """Identify Ling 3.3 Flash targets, not Ling 3.2 nextn checkpoints."""
    if not isinstance(config, dict):
        return False
    text = config.get("text_config")
    return (
        config.get("model_type") == MODEL_TYPE
        and isinstance(text, dict)
        and text.get("num_hidden_layers") == 72
        and text.get("index_compress_ratio") == 4
        and text.get("num_nextn_predict_layers") == 0
    )


def ling_dspark_weights(model_path: str | Path, config: dict) -> Path | None:
    """The bundled draft weights in ``<model>/dspark``, or None."""
    folder = Path(model_path) / "dspark"
    weights = folder / "draft_model.safetensors"
    if not is_ling_dspark_target(config) or not weights.is_file():
        return None
    try:
        draft = json.loads((folder / "config.json").read_text())["dspark_config"]
    except (OSError, ValueError, KeyError):
        return None
    if _DSPARK_ARCHITECTURE not in draft.get("architectures", ()):
        return None
    if tuple(draft.get("target_layer_ids", ())) != LING_DSPARK_TAPS:
        return None
    return weights if draft.get("block_size") == LING_DSPARK_BLOCK else None


def ling_dspark_resident_bytes(weights: Path) -> int:
    """Memory of the loaded draft, whose MLPs run at 8 bits."""
    with weights.open("rb") as file:
        header = json.loads(file.read(int.from_bytes(file.read(8), "little")))
    total = 0
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        start, end = entry["data_offsets"]
        packed = ".mlp." in name and ".mlp.gate." not in name
        total += (end - start) * 17 // 32 if packed else end - start
    return total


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
