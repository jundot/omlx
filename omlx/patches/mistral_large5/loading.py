# SPDX-License-Identifier: Apache-2.0
"""Low-peak-memory checkpoint loader for Mistral Large 5 (NemoChonk)."""

import json
import logging
import tempfile
import weakref
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ..deepseek_v41.loading import _load_shard
from ..mlx_lm_mtp import get_mtp_depth, is_mtp_active, is_mtp_depth_fixed
from .config import ModelConfig, release_config
from .model import Model
from .oq import load_release_weights, write_sidecars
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
    """Load a native or converted Mistral Large 5 checkpoint and its processor."""
    del kwargs
    model_path = Path(path)
    config_path = model_path / "config.json"
    native = not config_path.exists()
    raw_config = (
        release_config(model_path) if native else json.loads(config_path.read_text())
    )
    if raw_config is None:
        raise FileNotFoundError(f"Missing config.json in {model_path}")
    config = ModelConfig.from_dict(raw_config)
    if not load_vision:
        config.vision_config = None

    model = Model(config)

    mtp_requested = bool(load_mtp or is_mtp_active())
    if native:
        has_mtp_weights = load_release_weights(
            model,
            model_path,
            raw_config,
            load_mtp=mtp_requested,
            load_vision=load_vision,
        )
        folder = tempfile.TemporaryDirectory()
        write_sidecars(model_path, folder.name, raw_config)
        processor = load_processor(Path(folder.name))
        # Streaming decoder selection reads tokenizer.json after model load.
        weakref.finalize(processor.tokenizer, folder.cleanup)
    else:
        has_mtp_weights = _load_converted_weights(
            model, model_path, config, lazy, mtp_requested, load_vision
        )
        processor = load_processor(model_path, trust_remote_code=trust_remote_code)
    if not lazy:
        mx.eval(model.parameters())
    model.eval()
    model.language_model.configure_mtp(
        mtp_requested and has_mtp_weights,
        get_mtp_depth(),
        depth_fixed=is_mtp_depth_fixed(),
    )

    return model, processor


def _load_converted_weights(
    model, model_path, config, lazy, mtp_requested, load_vision
):
    shards = sorted(model_path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors shards found in {model_path}")

    skipped = () if load_vision else _VISION_WEIGHT_PREFIXES
    if not mtp_requested:
        skipped += ("language_model.mtp.",)
    weights: dict[str, mx.array] = {}
    has_mtp_weights = False
    for shard in shards:
        values = mx.load(str(shard)) if lazy else _load_shard(shard, skipped)
        for key, value in values.items():
            if key.startswith("language_model.mtp."):
                if mtp_requested:
                    has_mtp_weights = True
                    weights[key] = value
                continue
            if not load_vision and key.startswith(_VISION_WEIGHT_PREFIXES):
                continue
            weights[key] = value

    if mtp_requested and has_mtp_weights:
        model.language_model.attach_mtp()

    weights = model.sanitize(weights)
    _quantize_model_for_weights(model, weights, config)
    model.load_weights(list(weights.items()), strict=True)
    return has_mtp_weights
