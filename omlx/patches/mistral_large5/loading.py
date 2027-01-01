# SPDX-License-Identifier: Apache-2.0
"""Low-peak-memory checkpoint loader for Mistral Large 5 (NemoChonk)."""

import json
import logging
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.switch_layers import QuantizedSwitchLinear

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
from .kernels import repack_mxfp4_w2_for_sparse
from .model import Model
from .moe import MistralLatentMoE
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


def _should_enable_sparse_mxfp4_w2() -> bool:
    env = os.environ.get("OMLX_ML5_SPARSE_W2", "").strip().lower()
    if env in ("0", "false", "no", "off"):
        return False
    return mx.default_device() == mx.gpu


def prepare_sparse_mxfp4_w2(model: Model) -> int:
    """Repack MXFP4 w2 in-place (zero extra RAM) for bit-exact ReLU2 zero-skipping."""
    if not _should_enable_sparse_mxfp4_w2():
        return 0
    lm = getattr(model, "language_model", None)
    if lm is None:
        return 0

    candidates = []
    for layer in getattr(getattr(lm, "model", None), "layers", ()):
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, MistralLatentMoE):
            candidates.append(mlp.switch_mlp)
    mtp = getattr(lm, "mtp", None)
    if mtp is not None:
        for layer in getattr(mtp, "layers", ()):
            mlp = getattr(layer, "mlp", None)
            if isinstance(mlp, MistralLatentMoE):
                candidates.append(mlp.switch_mlp)

    prepared = 0
    for switch in candidates:
        if getattr(switch, "offloaded", False):
            continue
        w2 = getattr(switch, "w2", None)
        if not (
            type(w2) is QuantizedSwitchLinear
            and w2.mode == "mxfp4"
            and w2.bits == 4
            and w2.group_size == 32
            and tuple(w2.weight.shape[1:]) == (768, 512)
            and tuple(w2.scales.shape[1:]) == (768, 128)
            and "bias" not in w2
        ):
            continue
        old_w, old_s = w2.weight, w2.scales
        w2_t, scales_t = repack_mxfp4_w2_for_sparse(old_w, old_s)
        mx.eval(w2_t, scales_t)
        w2.weight = w2_t
        w2.scales = scales_t
        del old_w, old_s, w2_t, scales_t
        object.__setattr__(switch, "_omlx_sparse_w2_inplace", True)
        prepared += 1
        mx.clear_cache()
    if prepared:
        logger.info(
            "Repacked MXFP4 w2 in-place for bit-exact ReLU2 zero-skipping in %d layers",
            prepared,
        )
    return prepared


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

    shards = sorted(model_path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors shards found in {model_path}")

    mtp_requested = bool(load_mtp or is_mtp_active())
    skipped = () if load_vision else _VISION_WEIGHT_PREFIXES
    if not mtp_requested:
        skipped += ("language_model.mtp.",)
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
            if key.startswith("language_model.mtp."):
                if mtp_requested:
                    has_mtp_weights = True
                    weights[key] = values[key]
                continue
            if not load_vision and key.startswith(_VISION_WEIGHT_PREFIXES):
                continue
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
    # Drop the temporary weights dict before repacking MXFP4 w2 in-place;
    # keeping it alive holds ~25 GB of original w2 tensors alongside the
    # repacked copies and blows past Apple's default 77.8 GB Metal cap on
    # 96 GB Macs.
    del weights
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
    del packed
    if not lazy:
        mx.eval(model.parameters())
        mx.clear_cache()
        prepare_sparse_mxfp4_w2(model)
    model.eval()
    model.language_model.configure_mtp(
        mtp_requested and has_mtp_weights,
        get_mtp_depth(),
        depth_fixed=is_mtp_depth_fixed(),
    )

    processor = load_processor(model_path, trust_remote_code=trust_remote_code)
    return model, processor
