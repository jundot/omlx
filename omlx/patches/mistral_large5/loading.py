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

_MXFP4_GROUP = 32


def _infer_quant_specs(weights: dict[str, mx.array]) -> dict[str, dict[str, Any]]:
    """Infer per-module MLX quantization specs from loaded .scales tensors."""
    specs: dict[str, dict[str, Any]] = {}
    for key, scales in weights.items():
        if not key.endswith(".scales"):
            continue
        stem = key.removesuffix(".scales")
        weight = weights.get(stem + ".weight")
        if weight is None:
            continue
        if f"{stem}.biases" in weights:
            bits = (weight.shape[-1] * 32) // (scales.shape[-1] * 64)
            specs[stem] = {"group_size": 64, "bits": bits, "mode": "affine"}
        else:
            bits = weight.shape[-1] // scales.shape[-1]
            specs[stem] = {
                "group_size": _MXFP4_GROUP,
                "bits": bits,
                "mode": f"mxfp{bits}",
            }
    return specs


def _quantize_model_for_weights(
    model: nn.Module, weights: dict[str, mx.array], config: ModelConfig
) -> None:
    specs = _infer_quant_specs(weights)
    if not specs:
        return
    default_q = config.quantization or {"group_size": _MXFP4_GROUP, "bits": 4, "mode": "mxfp4"}
    default_spec = {
        k: default_q[k] for k in ("group_size", "bits", "mode") if k in default_q
    }

    def predicate(path: str, _module: nn.Module) -> Any:
        if path in specs:
            return specs[path]
        return False

    nn.quantize(model, class_predicate=predicate, **default_spec)


def load(
    path: str | Path,
    *,
    trust_remote_code: bool = False,
    lazy: bool = False,
    load_mtp: bool = False,
    **kwargs: Any,
) -> tuple[Model, Any]:
    """Load a converted Mistral Large 5 MLX checkpoint and its processor."""
    del kwargs
    model_path = Path(path)
    config_path = model_path / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json in {model_path}")
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    config = ModelConfig.from_dict(raw_config)

    model = Model(config)

    shards = sorted(model_path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors shards found in {model_path}")

    mtp_requested = bool(load_mtp or is_mtp_active())
    weights: dict[str, mx.array] = {}
    has_mtp_weights = False
    for shard in shards:
        values = mx.load(str(shard)) if lazy else _load_shard(shard)
        for key, value in values.items():
            if key.startswith("language_model.mtp."):
                if mtp_requested:
                    has_mtp_weights = True
                    weights[key] = value
                continue
            weights[key] = value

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
