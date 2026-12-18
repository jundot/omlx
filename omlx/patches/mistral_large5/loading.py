# SPDX-License-Identifier: Apache-2.0
"""Low-peak-memory checkpoint loader for Mistral Large 5 (NemoChonk)."""

import json
import logging
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ..deepseek_v41.loading import _load_shard
from ..mlx_lm_mtp import get_mtp_depth, is_mtp_active, is_mtp_depth_fixed
from .config import ModelConfig
from .model import Model
from .processing import load_processor

logger = logging.getLogger(__name__)


def _quantize_model_for_weights(
    model: nn.Module, weights: dict[str, mx.array], config: ModelConfig
) -> None:
    quantization = config.quantization
    if quantization is None:
        return
    default_spec = {
        k: quantization[k] for k in ("group_size", "bits", "mode") if k in quantization
    }

    def predicate(path: str, _module: nn.Module) -> bool | dict[str, Any]:
        if f"{path}.scales" not in weights:
            return False
        return quantization.get(path, default_spec)

    nn.quantize(model, class_predicate=predicate)


_VISION_WEIGHT_PREFIXES = ("vision_tower.", "multi_modal_projector.")


def load(
    path: str | Path,
    *,
    trust_remote_code: bool = False,
    lazy: bool = False,
    load_mtp: bool = False,
    load_vision: bool = True,
    **kwargs: Any,
) -> tuple[Model, Any]:
    """Load a converted Mistral Large 5 MLX checkpoint and its processor.

    Set ``load_vision=False`` to skip loading the Pixtral vision tower and
    multimodal projector (saves ~3.3 GB on 95B checkpoints for text-only use).
    Checkpoints that omit vision weights also fall back to text-only cleanly.
    """
    del kwargs
    model_path = Path(path)
    config_path = model_path / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json in {model_path}")
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    config = ModelConfig.from_dict(raw_config)

    shards = sorted(model_path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors shards found in {model_path}")

    mtp_requested = bool(load_mtp or is_mtp_active())
    vision_requested = bool(load_vision and config.vision_config is not None)
    weights: dict[str, mx.array] = {}
    has_mtp_weights = False
    has_vision_weights = False
    for shard in shards:
        values = mx.load(str(shard)) if lazy else _load_shard(shard)
        for key, value in values.items():
            if key.startswith("language_model.mtp."):
                if mtp_requested:
                    has_mtp_weights = True
                    weights[key] = value
                continue
            if key.startswith(_VISION_WEIGHT_PREFIXES):
                if vision_requested:
                    has_vision_weights = True
                    weights[key] = value
                continue
            weights[key] = value

    if not (vision_requested and has_vision_weights):
        config.vision_config = None

    model = Model(config)

    if mtp_requested and has_mtp_weights:
        model.language_model.attach_mtp()

    weights = model.sanitize(weights)
    _quantize_model_for_weights(model, weights, config)
    model.load_weights(list(weights.items()), strict=True)
    if not lazy:
        mx.eval(model.parameters())
    model.eval()
    model.language_model.configure_mtp(
        mtp_requested and has_mtp_weights,
        get_mtp_depth(),
        depth_fixed=is_mtp_depth_fixed(),
    )

    processor = load_processor(model_path, trust_remote_code=trust_remote_code)
    return model, processor
