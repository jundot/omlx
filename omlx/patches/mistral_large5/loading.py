# SPDX-License-Identifier: Apache-2.0
"""Low-peak-memory checkpoint loader for Mistral Large 5 (NemoChonk)."""

import json
import logging
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ...custom_kernels.nax import is_nax_available
from ..deepseek_v41.loading import _load_shard
from ..mlx_lm_mtp import get_mtp_depth, is_mtp_active, is_mtp_depth_fixed
from .compact import (
    RESTORE_MIN_TOKENS,
    CompactSwitch,
    pack_available,
    prepare_compaction,
)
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


def _compact_candidates(config: ModelConfig) -> dict[str, int]:
    text = config.text_config
    quant = config.quantization
    if (
        not quant
        or text.moe_latent_size != 1536
        or text.moe_intermediate_size != 7168
        or text.activation_tanh_clamp_scale != 16.0
        or text.num_experts_per_tok != 10
        or text.n_routed_experts != 512
    ):
        return {}
    spec = {"mode": "mxfp4", "group_size": 32, "bits": 4}
    default = {key: quant.get(key) for key in spec}
    candidates = {}
    for i, ffn in enumerate(text.ffn_layer_types):
        if ffn != "moe":
            continue
        prefix = f"language_model.model.layers.{i}.mlp.switch_mlp."
        if all(quant.get(prefix + name, default) == spec for name in ("w1", "w2")):
            candidates[prefix] = i
    return candidates


_VISION_WEIGHT_PREFIXES = ("vision_tower.", "multi_modal_projector.")
_MTP_PREFIX = "language_model.mtp."


def load(
    path: str | Path,
    *,
    trust_remote_code: bool = False,
    lazy: bool = False,
    load_mtp: bool = False,
    load_vision: bool = True,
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
    if not load_vision:
        config.vision_config = None

    model = Model(config)
    load_weights(
        model,
        model_path,
        lazy=lazy,
        mtp_requested=bool(load_mtp or is_mtp_active()),
        load_vision=load_vision,
    )
    processor = load_processor(model_path, trust_remote_code=trust_remote_code)
    return model, processor


def load_weights(
    model: Model,
    model_path: Path,
    *,
    lazy: bool = False,
    mtp_requested: bool = False,
    load_vision: bool = False,
    excluded_layers: tuple[int, ...] = (),
    skip_lm_head: bool = False,
) -> None:
    """Load the selected text layers and optional heads from a converted checkpoint."""
    config = model.config
    shards = sorted(model_path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors shards found in {model_path}")

    skipped = () if load_vision else _VISION_WEIGHT_PREFIXES
    if skip_lm_head:
        # The Nano input stage receives committed IDs from the output rank.
        model.language_model.lm_head = None
        skipped += ("language_model.lm_head.",)
    if not mtp_requested:
        skipped += (_MTP_PREFIX,)
    skipped += tuple(f"language_model.model.layers.{i}." for i in excluded_layers)
    weights: dict[str, mx.array] = {}
    has_mtp_weights = False
    pending = (
        _compact_candidates(config)
        if not lazy and mx.default_device() == mx.gpu
        else {}
    )
    checked_plans = frozenset()
    if pending:
        try:
            if is_nax_available():
                checked_plans = prepare_compaction()
        except (RuntimeError, ValueError, ImportError, OSError) as exc:
            logger.warning(
                "Compact MXFP4 check failed; using original weights: %s", exc
            )
        if not checked_plans:
            pending = {}
    packed = {}
    for shard in shards:
        values = mx.load(str(shard)) if lazy else _load_shard(shard, skipped)
        if (pending or packed) and weights.keys() & values.keys():
            raise ValueError("Duplicate tensor names across checkpoint shards")
        for key in values:
            if key.startswith(skipped):
                continue
            if key.startswith(_MTP_PREFIX):
                has_mtp_weights = True
            weights[key] = values[key]
        del values
        if pending:
            packed.update(pack_available(weights, pending))

    if mtp_requested and has_mtp_weights:
        model.language_model.attach_mtp()

    weights = model.sanitize(weights)
    _quantize_model_for_weights(model, weights, config)
    for index, tensors in packed.items():
        switch = model.language_model.model.layers[index].mlp.switch_mlp
        switch.w1.weight, switch.w1.scales, switch.w2.weight = tensors[:3]
    model.load_weights(list(weights.items()), strict=True)
    for index, tensors in packed.items():
        mlp = model.language_model.model.layers[index].mlp
        mlp.switch_mlp = CompactSwitch(mlp.switch_mlp, *tensors[4:], checked_plans)
    if packed:
        language = model.language_model
        workspace = 512 * 7168 * (2 * 192 * 4 + 48)
        language._omlx_prefill_scratch_bytes = (
            getattr(language, "_omlx_prefill_scratch_bytes", 0) + workspace
        )
        language._omlx_prefill_scratch_min_tokens = RESTORE_MIN_TOKENS
        logger.info("Compacted exact-zero MXFP4 experts in %d layers", len(packed))
    if not lazy:
        mx.eval(model.parameters())
    model.eval()
    model.language_model.configure_mtp(
        mtp_requested and has_mtp_weights,
        get_mtp_depth(),
        depth_fixed=is_mtp_depth_fixed(),
    )
