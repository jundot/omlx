# SPDX-License-Identifier: Apache-2.0
"""oQ: oMLX Universal Dynamic Quantization.

Mixed-precision quantization combining GGUF K-quant layer position strategy,
unsloth Dynamic 2.0 selective non-quantization, and BnB MSE-optimal clipping.

Supported levels: oQ2, oQ2.5, oQ2.7, oQ3, oQ3.5, oQ4, oQ5, oQ6, oQ8
(base bits differ, same predicate). Fractional levels keep the lower level's
base bits and add targeted routed-expert protection plus a higher bpw budget.
"""

import contextlib
import copy
import functools
import hashlib
import importlib
import inspect
import json
import logging
import math
import os
import re
import shutil
import struct as _struct
import sys
import tempfile
import contextvars
import threading
import time as _time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional, Union

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.utils import _get_classes

    from omlx.formats import FormatRefusedError, LoadHookError
    from omlx.oqh import format as oqh_format
    from omlx.oqh import targets as oqh_targets
    from omlx.oqh.writer import OqhWriter
    from omlx.patches import minimax_m3_dspark as minimax_dspark
    from omlx.patches.ernie5_5 import oq as ernie5_5_oq
    from omlx.patches.ernie5_5.loading import repack as ernie5_5_repack
    from omlx.patches.format_load import check_loaded
    from omlx.patches.inkling2 import apply_inkling2_patch
    from omlx.patches.inkling2 import oq_layout as inkling2_layout
    from omlx.patches.mlx_vlm_minimax_m3_compat import virtual_nvfp4 as minimax_nvfp4
    from omlx.utils.model_loading import _nextn_weight_prefixes_from_config

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

try:
    import mlx_lm.utils
    from mlx_lm.tokenizer_utils import load as load_mlx_lm_tokenizer

    from omlx.patches.muse_spark import model as muse_spark_serving
    from omlx.patches.muse_spark import oq_layout as muse_spark_layout
except ImportError:
    muse_spark_layout = muse_spark_serving = None

from omlx.model_discovery import (
    D3_DECISION_CONFIG,
    DECISION_SIDECAR_FILES,
    DECISION_SIDECAR_WEIGHTS,
    MLX_LM_TEXT_ONLY_MODEL_TYPES,
    SOURCE_RECORDS,
    UNVERIFIED_SUFFIX,
    VERIFICATION,
    VLM_NATIVE_TEXT_MODEL_TYPES,
    _has_vision_subconfig,
    decision_kind,
    detect_model_type,
)
from omlx.model_settings import QWEN4_EXP_MODEL_TYPES, is_qwen4_exp_model_type

logger = logging.getLogger(__name__)

OQ_LEVELS = {2, 2.5, 2.7, 3, 3.5, 4, 5, 6, 8}
# The version of the checks a run in a quant format passes before its output
# is verified (its config's record): 1, the staged checkpoint was loaded and a
# forward ran before publication; 0 (older outputs), the run completed and
# nothing was checked.
VERIFY_VERSION = 1

OQ_DTYPES: tuple[str, ...] = ("bfloat16", "float16")

_OQ_DEFAULT_GROUP_SIZE = 64

_GLM_INDEXER_Q8 = {"bits": 8, "group_size": 64, "mode": "affine"}
_GLM_INDEXER_PROJECTIONS = ("wq_b", "wk", "weights_proj")
_MINIMAX_INDEXER_PROJECTIONS = ("index_q_proj", "index_k_proj")
_NEMOTRON_H_MODEL_TYPES = ("nemotron_h", "nemotron_h_puzzle")
_HY_V4_MODEL_TYPES = ("hy_v4_vl", "hy_v4_flash")
_HY_V4_INDEXER_PROJECTIONS = (
    ".self_attn.indexer.wq_b",
    ".self_attn.indexer.wk",
    ".self_attn.indexer.weights_proj",
    ".self_attn.compressed_indexer.query_projection",
    ".self_attn.compressed_indexer.head_weight_projection",
    ".self_attn.compressed_indexer.token_key_projection",
)
# Hy4-flash pools its compressed-indexer keys with these weights in fp32.
_HY_V4_FP32_PROJECTIONS = (
    ".self_attn.compressed_indexer.key_value_projection",
    ".self_attn.compressed_indexer.key_gate_projection",
)
_HY_V4_ENGRAM_TABLE = ".engram_layer.multi_head_embedding.embedding"

_QWEN4_EXP_NGRAM_GROUP_SIZE = 32
_QWEN4_EXP_NGRAM_SHARD_RE = re.compile(
    r"\.ple\.ple_embedding\.ngram_embedding\." r"(?:shard_\d+|shards\.\d+)$"
)


def _is_qwen4_exp_config(config: dict) -> bool:
    """Return whether *config* selects the Qwen4-Exp/Flash-Next family."""
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        text_config = {}
    return any(
        is_qwen4_exp_model_type(model_type)
        for model_type in (config.get("model_type"), text_config.get("model_type"))
    )


def _is_muse_spark(config: dict) -> bool:
    return str(config.get("model_type", "")).lower() == "muse_spark"


def _is_muse_spark_modelopt_nvfp4(config: dict) -> bool:
    """Return whether *config* is a Muse Spark ModelOpt NVFP4 export."""
    return _is_muse_spark(config) and muse_spark_layout.is_modelopt_nvfp4(config)


def _muse_spark_passthrough_capture_skip(
    config: dict, oq_level: float, group_size: int
) -> frozenset:
    """Expert modules whose NVFP4 source tensors this level passes through.

    Their imatrix is never used, so calibration does not capture them and
    their expert coverage does not drive extra calibration rounds.
    """
    if not _is_muse_spark_modelopt_nvfp4(config):
        return frozenset()
    floor_config = {**config, "_oq_boost_map": {}}
    names = set()
    for i in muse_spark_layout.modelopt_nvfp4_expert_layers(config):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            name = f"language_model.model.layers.{i}.mlp.switch_mlp.{proj}"
            bits, _, _ = _get_predicate_bits(
                f"{name}.weight", floor_config, oq_level, group_size
            )
            if bits is not None and bits >= 4:
                # Calibration names the experts as mlx-lm's model does,
                # per layer (streamed) or from the model root (resident).
                names.add(name)
                names.add(f"language_model.model.layers.{i}.mlp.experts.{proj}")
                names.add(f"model.language_model.layers.{i}.mlp.experts.{proj}")
    return frozenset(names)


def _inkling2_passthrough_capture_skip(
    all_weights, config: dict, oq_level: float, group_size: int
) -> frozenset:
    """Expert modules whose packed source tensors this level passes through.

    Same role as the Muse Spark helper above: their imatrix is never used.
    Calibration names them as the runtime model does, ``ExpertProj`` paths.
    """
    floor_config = {**config, "_oq_boost_map": {}}
    names = set()
    layers = int(inkling2_layout.text_config(config)["num_hidden_layers"])
    for layer in range(layers):
        for proj in ("w13", "w2"):
            name = f"model.layers.{layer}.mlp.experts.{proj}"
            source_key = f"{inkling2_layout.SOURCE_PREFIX}{name[len('model.') :]}"
            info = all_weights.source_quant_info(f"{source_key}.weight")
            if info is None:
                continue
            bits, _, _ = _get_predicate_bits(
                f"{name}.weight", floor_config, oq_level, group_size
            )
            if bits is not None and bits >= info["bits"]:
                names.add(name)
    return frozenset(names)


def _muse_spark_folded_scales(
    all_weights, config: dict, oq_level: float, group_size: int
) -> frozenset:
    """Tensor scales of the NVFP4 experts this level does not pass through.

    Those experts are written dequantized or requantized, so their weights take
    the per-expert tensor scale and no ``global_scale`` is written. The output
    then holds plain affine experts that mlx-lm loads as well. Experts passed
    through as NVFP4 keep their ``global_scale``. Inkling 2 follows the same
    rule for its NVFP4 layers.
    """
    if not (
        _is_muse_spark_modelopt_nvfp4(config) or inkling2_layout.is_inkling2(config)
    ):
        return frozenset()
    names = set()
    for name in all_weights.keys():
        if not name.endswith(".global_scale"):
            continue
        weight = name[: -len("global_scale")] + "weight"
        info = all_weights.source_quant_info(weight)
        if info is None:
            continue
        bits, _, _ = _get_predicate_bits(weight, config, oq_level, group_size)
        if bits is None or bits < info["bits"]:
            names.add(name)
    return frozenset(names)


_MUSE_SPARK_QKVG_RE = re.compile(r"\.self_attn\.(?:q|k|v|gate)_proj$")


def _shared_bits_group(path: str, config: dict) -> str | None:
    """The fused module whose quantization ``path`` must share, if any.

    Muse Spark output uses the layout of mlx-lm's Muse Spark model, which
    stores q, k, v and the attention output gate of a layer as one
    ``qkvg_proj``.
    """
    if str(config.get("model_type", "")).lower() != "muse_spark":
        return None
    match = _MUSE_SPARK_QKVG_RE.search(path)
    return path[: match.start()] + ".self_attn.qkvg_proj" if match else None


def _unify_shared_bits(
    named_shapes: dict[str, tuple],
    config: dict,
    boost_map: dict[str, dict],
    fixed_overrides: dict[str, dict],
    base: dict,
) -> int:
    """Give every module of a fused group the widest format in the group.

    Returns the added bits. This runs after the budget allocation and may end
    slightly above the hard cap: a fused module needs one format to load.
    """
    from collections import defaultdict

    added_bits = 0
    groups = defaultdict(list)
    for path, shape in named_shapes.items():
        group = _shared_bits_group(path, config)
        if group is not None and path not in fixed_overrides:
            groups[group].append((path, shape))
    for members in groups.values():
        specs = [{**base, **boost_map.get(path, {})} for path, _ in members]
        widest = max(specs, key=lambda spec: (spec["bits"], -spec["group_size"]))
        for (path, shape), spec in zip(members, specs):
            if spec == widest:
                continue
            old_cost = _tensor_quantized_bytes(
                shape, spec["bits"], spec["group_size"], spec["mode"]
            )
            new_cost = _tensor_quantized_bytes(
                shape, widest["bits"], widest["group_size"], widest["mode"]
            )
            boost_map[path] = dict(widest)
            added_bits += 8 * (new_cost - old_cost)
    return added_bits


def _fold_nvfp4_tensor_scale(weight: mx.array, global_scale: mx.array) -> mx.array:
    """Scale each expert of a dequantized NVFP4 weight to its real magnitude."""
    scale = global_scale.astype(mx.float32) * (
        1.0 / muse_spark_layout.NVFP4_GLOBAL_SCALE
    )
    return (weight.astype(mx.float32) * scale[:, None, None]).astype(weight.dtype)


def _configure_qwen4_exp_quantization_runtime(
    model_path: str | Path,
    config: dict,
    *,
    preserve_mtp: bool,
) -> bool:
    """Register Qwen4 and bind its mmap PLE/MTP state for quantization."""
    if not _is_qwen4_exp_config(config):
        return False
    from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime

    configure_qwen4_exp_runtime(
        model_path,
        mode="mmap",
        mtp_enabled=bool(preserve_mtp),
    )
    return True


_MAX_MODEL_RAM_FRACTION = 0.75

# Auto-built proxy for sensitivity measurement when the source model
# exceeds available RAM. Uniform 4-bit affine quant — same shape as a
# user-supplied --sensitivity-model, but built on demand.
_PROXY_QUANT_BITS = 4
_PROXY_QUANT_GROUP_SIZE = 64

_LEVEL_BITS: dict[float, int] = {
    2: 2,
    2.5: 2,
    2.7: 2,
    3: 3,
    3.5: 3,
    4: 4,
    5: 5,
    6: 6,
    8: 8,
}

_LEVEL_PROTECTION: dict[float, str] = {
    2: "full",
    2.5: "full",
    2.7: "full",
    3: "full",
    3.5: "full",
    4: "full",
    5: "full",
    6: "full",
    8: "full",
}

# Fractional levels that reserve a blanket Super Weights floor.
# 3.5 -> routed expert down_proj 4-bit.
_LEVEL_EXPERT_DOWN_BOOST: dict[float, int] = {3.5: 1}

_OQ_BPW_TARGETS: dict[float, tuple[float, float]] = {
    2: (2.8, 3.0),
    2.5: (3.1, 3.3),
    2.7: (3.25, 3.35),
    3: (3.6, 3.8),
    3.5: (3.8, 4.0),
    4: (4.7, 4.8),
    5: (5.5, 5.7),
    6: (6.5, 6.7),
}

_ROUTED_LAYER_BOOST_LEVELS = {2.5, 2.7}
_VALID_QUANT_BITS = (2, 3, 4, 5, 6, 8)

_NATIVE_FLOAT8_QUANT_METHODS = frozenset(("fp8", "mxfp8"))


def _bpw_targets_for_level(oq_level: float) -> tuple[float, float] | None:
    """Return (target_bpw, hard_cap_bpw) for the given oQ level, or None."""
    return _OQ_BPW_TARGETS.get(oq_level)


def _is_deepseek_v4_config(config: dict) -> bool:
    model_type = str(config.get("model_type", "")).lower()
    if model_type.startswith("deepseek_v4"):
        return True

    architectures = config.get("architectures") or []
    return any(
        str(arch).lower().replace("_", "") == "deepseekv4forcausallm"
        for arch in architectures
    )


def _validate_oq_dtype_for_model(config: dict, dtype: str) -> None:
    if dtype == "float16" and _is_deepseek_v4_config(config):
        raise ValueError(
            "oQ dtype=float16 is unsupported for deepseek_v4. "
            "DeepSeek V4 fp16 oQ can collapse to repeated BOS tokens during "
            "generation; use dtype='bfloat16' instead."
        )


_V41_OQ_LEVELS = (2, 2.5, 2.7, 3, 4)


def _validate_v41_oq_settings(oq_level, dtype="bfloat16", group_size=64):
    if oq_level not in _V41_OQ_LEVELS:
        raise ValueError(
            f"DeepSeek V4.1 does not support oQ{oq_level:g}/oQ{oq_level:g}e. "
            "Choose oQ2, oQ2.5, oQ2.7, oQ3 or oQ4, with or without e. oQ4 "
            "preserves the original FP4/FP8 projection precision, and every "
            "level quantizes Engram tables to 4 bits."
        )
    if dtype != "bfloat16" or group_size != 64:
        raise ValueError(
            "DeepSeek V4.1 requires dtype='bfloat16' and group_size=64 "
            "for oQ export."
        )


def _canonical_output_dtype(dtype: str) -> str:
    """Name the dtype oQ will actually store, mirroring ``target_dtype``.

    Both write paths store fp16 for anything not exactly ``"bfloat16"``, so
    deriving the label from the same test keeps the config from disagreeing
    with the tensors. Assumes ``dtype`` already passed the ``OQ_DTYPES``
    check, which is what keeps the fallback from mislabelling a third value.
    """
    return "bfloat16" if dtype == "bfloat16" else "float16"


def _apply_output_dtype(config: dict, dtype: str) -> None:
    """Record the dtype oQ wrote, replacing the source's inherited claim.

    A source config describes the checkpoint oQ read, not the one it writes,
    and nothing in the load path corrects it, so a float16 build of a bfloat16
    source reads back as bfloat16. Follows ``_clone_config`` in
    ``scripts/clone_mlx_model_fp16.py``, but only rewrites keys the source
    declared rather than adding any. ``vision_config`` is left alone: under a
    float16 target, vision and audio weights are stored as float32.
    """
    resolved = _canonical_output_dtype(dtype)
    for section in (config, config.get("text_config")):
        if not isinstance(section, dict):
            continue
        for key in ("dtype", "torch_dtype"):
            if key in section:
                section[key] = resolved


def _is_vlm_load(config: dict) -> bool:
    """VLM routing predicate for oQ's model-load helpers.

    Mirrors the VLM decision in :func:`_build_model_sanitizer`, but for the
    sensitivity / imatrix / proxy load paths: route a checkpoint through
    mlx-vlm only when it carries a vision sub-config *and* its model_type is
    not one mlx-lm serves text-only (e.g. ``mimo_v2``). Without the text-only
    exclusion these paths send a text-only-supported multimodal base -- which
    still ships a ``vision_config`` -- to mlx-vlm, where ``get_model_and_args``
    cannot resolve the model_type and falls through to the
    ``mlx_vlm.speculative.drafters.<type>`` lookup and fails.
    """
    model_type = str(config.get("model_type", "")).lower().replace("-", "_")
    if inkling2_layout.is_inkling2(config):
        # mlx-lm's Inkling 2 module holds the vision tower too.
        return False
    return model_type in VLM_NATIVE_TEXT_MODEL_TYPES or (
        _has_vision_subconfig(config) and model_type not in MLX_LM_TEXT_ONLY_MODEL_TYPES
    )


def _calibration_model_settings(
    config: dict,
    *,
    has_mtp_heads: bool,
    has_mtp_weights: bool,
):
    """Build the temporary serving settings used by calibration loads."""
    mtp_enabled = bool(has_mtp_heads and has_mtp_weights)
    if not mtp_enabled and not _is_qwen4_exp_config(config):
        return None
    from types import SimpleNamespace

    return SimpleNamespace(
        mtp_enabled=mtp_enabled,
        mtp_adaptive_max_depth=1,
        # Calibration executes Qwen4 PLE, but only as sparse row gathers.
        # Force the existing SSD mmap path even when a compact proxy falls
        # below serving's automatic offload threshold.
        qwen4_ple_ssd_offload=_is_qwen4_exp_config(config),
    )


def _uses_quantized_source_sensitivity(config: dict) -> bool:
    """Return whether source sensitivity must perturb quantized modules."""
    quantization_config = config.get("quantization_config") or {}
    if not isinstance(quantization_config, dict):
        return False
    quant_method = str(quantization_config.get("quant_method", "")).lower()
    if quant_method == "mxfp8":
        return True
    return quant_method == "fp8" and (
        _is_deepseek_v4_config(config)
        or config.get("model_type") in ("bailing_hybrid", "ernie5_5_moe")
        or (
            config.get("model_type") in {"mimo_v2", "mimo_v2_flash"}
            and quantization_config.get("store_dtype") == "mxfp4"
        )
    )


def _is_minimax_m3_config(config: dict) -> bool:
    """Return whether a config resolves to the MiniMax M3 model family."""
    text_config = config.get("text_config")
    text_model_type = (
        text_config.get("model_type") if isinstance(text_config, dict) else None
    )
    if config.get("model_type") in ("minimax_m3", "minimax_m3_vl"):
        return True
    if text_model_type in ("minimax_m3", "minimax_m3_vl"):
        return True
    architectures = list(config.get("architectures") or [])
    if isinstance(text_config, dict):
        architectures.extend(text_config.get("architectures") or [])
    return any(str(arch).startswith("MiniMaxM3") for arch in architectures)


def _uses_minimax_mxfp8_scale_inv_source(config: dict) -> bool:
    """Return whether MiniMax's U8 scale-inverse layout is native MXFP8."""
    if not _is_minimax_m3_config(config):
        return False
    quantization_configs = [config.get("quantization_config")]
    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        quantization_configs.append(text_config.get("quantization_config"))
    return any(
        isinstance(quant_config, dict)
        and str(quant_config.get("quant_method", "")).lower() == "mxfp8"
        for quant_config in quantization_configs
    )


def _configure_minimax_shared_expert_layout(config: dict, oq_level: float) -> bool:
    """Force an unpacked MiniMax shared expert for mixed-bit oQ outputs.

    The packed MiniMax layout stores the always-on shared expert as the final
    row of the routed SwitchLinear bank, which makes a per-module Q8 floor
    impossible. Preserve the default packed layout when the whole bank is Q8.
    """
    if not _is_minimax_m3_config(config):
        return False
    # NVFP4 routed experts can never share a bank with the MXFP8 shared expert.
    if int(
        _LEVEL_BITS.get(oq_level, oq_level)
    ) >= 8 and not minimax_nvfp4.has_nvfp4_routed_experts(config):
        return False
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        return False
    if int(text_config.get("n_shared_experts") or 0) <= 0:
        return False

    text_config = dict(text_config)
    text_config["pack_shared_expert"] = False
    config["text_config"] = text_config
    return True


def _normalize_sensitivity_map_override(
    config: dict,
    sensitivity_map_override: dict[int | str, float] | None,
) -> dict[int, float] | None:
    """Validate an explicit positive layer-priority map.

    Missing layers intentionally receive score zero. Keeping only selected,
    positive layers also prevents the percentile threshold in the predicate
    from treating a zero-filled map as if every layer were sensitive.
    """
    if sensitivity_map_override is None:
        return None
    if not isinstance(sensitivity_map_override, dict) or not sensitivity_map_override:
        raise ValueError("sensitivity_map_override must be a non-empty dict")

    text_config = config.get("text_config")
    num_layers = int(
        config.get("num_hidden_layers")
        or (
            text_config.get("num_hidden_layers", 0)
            if isinstance(text_config, dict)
            else 0
        )
        or 0
    )
    if num_layers <= 0:
        raise ValueError(
            "sensitivity_map_override requires num_hidden_layers in config"
        )

    normalized = {}
    for raw_idx, raw_score in sensitivity_map_override.items():
        if isinstance(raw_idx, bool):
            raise ValueError("sensitivity layer indices must be integers")
        try:
            layer_idx = int(raw_idx)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid sensitivity layer index: {raw_idx!r}") from exc
        if isinstance(raw_idx, float) and not raw_idx.is_integer():
            raise ValueError(f"invalid sensitivity layer index: {raw_idx!r}")
        if layer_idx < 0 or layer_idx >= num_layers:
            raise ValueError(
                f"sensitivity layer index {layer_idx} is outside [0, {num_layers})"
            )
        try:
            score = float(raw_score)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"invalid sensitivity score for layer {layer_idx}: {raw_score!r}"
            ) from exc
        if not np.isfinite(score) or score <= 0:
            raise ValueError(
                f"sensitivity score for layer {layer_idx} must be finite and > 0"
            )
        normalized[layer_idx] = score
    return dict(sorted(normalized.items()))


@dataclass
class QuantPlan:
    """Byte-budgeted mixed-precision plan for a single quantization run."""

    boost_map: dict[str, dict]
    effective_bpw: float
    target_bpw: float
    hard_cap_bpw: float


@dataclass
class OQImatrixEntry:
    """Activation-energy statistics for one quantized weight tensor."""

    in_sum2: np.ndarray
    counts: np.ndarray


@dataclass
class OQImatrixData:
    """Loaded oQe imatrix cache and the metadata used to validate it."""

    entries: dict[str, OQImatrixEntry]
    metadata: dict[str, Any]
    path: str
    reused: bool = False


def _glm_indexer_q8_override(path: str, config: dict) -> dict | None:
    """Return the mandatory Q8 spec for GLM DSA indexer projections.

    The GLM sparse-attention indexer decides which tokens survive top-k
    selection. Its three projections are tiny relative to the full MoE model,
    so spending mixed-precision budget below Q8 buys negligible size savings
    while making the saved checkpoint incompatible with the fused Q8 loader.
    Keep backbone and preserved-MTP indexers on the same explicit format.
    """
    text_config = config.get("text_config")
    text_model_type = (
        text_config.get("model_type") if isinstance(text_config, dict) else None
    )
    if config.get("model_type") not in ("glm_moe_dsa", "glm5_next") and (
        text_model_type != "glm5_next_text"
    ):
        return None
    path = _normalize_quant_path(path)
    if ".self_attn.indexer." not in path:
        return None
    if not path.endswith(tuple(f".{name}" for name in _GLM_INDEXER_PROJECTIONS)):
        return None
    return dict(_GLM_INDEXER_Q8)


def _minimax_indexer_q8_override(path: str, config: dict) -> dict | None:
    """Return the mandatory Q8 spec for MiniMax M3 sparse-attention indexers.

    The indexer picks which key blocks every query attends to, so quantization
    error changes the selection itself rather than adding noise. Its two
    projections are about 236M parameters on M3.1, so Q8 adds roughly 0.1 GB.
    From an MXFP8 source the Q8 floor passes the source bytes through.
    """
    if not _is_minimax_m3_config(config):
        return None
    path = _normalize_quant_path(path)
    if not path.endswith(
        tuple(f".self_attn.{name}" for name in _MINIMAX_INDEXER_PROJECTIONS)
    ):
        return None
    return dict(_GLM_INDEXER_Q8)


def _is_hy_v4_config(config: dict) -> bool:
    return str(config.get("model_type", "")) in _HY_V4_MODEL_TYPES


def _hy_v4_indexer_q8_override(path: str, config: dict) -> dict | None:
    """Q8 for the projections Hy4's indexers select key slots with.

    As for GLM and MiniMax, quantization error here changes the selection
    itself, and the projections are a small part of the model.
    """
    if not _is_hy_v4_config(config):
        return None
    if not _normalize_quant_path(path).endswith(_HY_V4_INDEXER_PROJECTIONS):
        return None
    return dict(_GLM_INDEXER_Q8)


def _indexer_q8_override(path: str, config: dict) -> dict | None:
    return (
        _glm_indexer_q8_override(path, config)
        or _minimax_indexer_q8_override(path, config)
        or _hy_v4_indexer_q8_override(path, config)
    )


_ERNIE5_5_FLOAT_WEIGHTS = (
    "embed_tokens",
    "lm_head",
    "compressor.wkv",
    "compressor.wgate",
    "indexer.wk",
    "indexer.weights_proj",
    "embed_q",
    "unembed_out",
    "mapping_proj",
)
_ERNIE5_5_SOURCE_SPEC = {"bits": 8, "group_size": 32, "mode": "mxfp8"}


def _ernie5_5_fixed_spec(path: str, config: dict) -> dict | bool | None:
    if config.get("model_type") != "ernie5_5_moe":
        return None
    if _is_routed_expert(path) and not _is_mtp_tensor(path):
        return None
    if path.endswith(_ERNIE5_5_FLOAT_WEIGHTS) or _is_moe_router(path):
        return False
    return dict(_ERNIE5_5_SOURCE_SPEC)


def _is_hy_v4_engram_table(path: str, config: dict) -> bool:
    """Hy4-flash's hashed n-gram tables (about 31.7 GB each in BF16).

    Rows are gathered by id, 96 wide, so they take the offload-table policy:
    group 32 and no share of the resident bit budget.
    """
    return _is_hy_v4_config(config) and _HY_V4_ENGRAM_TABLE in path


def _is_qwen4_exp_ngram_embedding_tensor(path: str, config: dict) -> bool:
    """Return whether *path* is one Qwen4-Exp PLE embedding shard.

    The source checkpoint spells shards as ``shard_N`` while the model
    sanitizer maps them to the runtime module path ``shards.N``. Match both
    forms so proxy construction and final streaming quantization use the same
    policy.
    """
    if not _is_qwen4_exp_config(config):
        return False
    return _QWEN4_EXP_NGRAM_SHARD_RE.search(_normalize_quant_path(path)) is not None


def _is_token_embedding_tensor(path: str) -> bool:
    """Return whether a weight is indexed by token id rather than activations."""
    return path.lower().endswith(
        (
            ".embed_tokens.weight",
            ".tok_embeddings.weight",
            ".word_embeddings.weight",
            ".wte.weight",
            "backbone.embeddings.weight",
            f"{inkling2_layout.EMBED_PATH}.weight",
        )
    )


def _is_lfm3_speech_module(path: str, config: dict) -> bool:
    """Speech modules that mlx-vlm's LFM3 quant predicate keeps in floating point."""
    return config.get("model_type") == "lfm3_omni" and path.startswith(
        ("audio_tower", "audio_projector", "depth_decoder", "codebook_embedding")
    )


def universal_quant_predicate(
    path: str, module, config: dict, oq_level: int = 4
) -> bool | dict:
    """Per-tensor quantization decision based on GGUF/unsloth/llama.cpp rules.

    Protection levels vary by oQ level:
        oQ2: minimal protection (router fp16, lm_head 4-bit only) → ~2.5 bpw
        oQ2.5/oQ2.7: base 2-bit + routed layer boosts selected by layer
            sensitivity; routed w2/down_proj first, then w1/w3 as paired
            layer-wide boosts while staying under the bpw cap
        oQ3.5: base 3-bit with routed expert down_proj protected above base per
            _LEVEL_EXPERT_DOWN_BOOST (Super Weights protection)
        oQ3: base 3-bit + full protection → ~3.5 bpw
        oQ4-oQ6: base N-bit + full protection
        oQ7: base 8-bit + full protection
        oQ8: near-uniform 8-bit (router fp16 only) → ~8.0 bpw

    Args:
        path: Dot-separated module path (e.g. "model.layers.0.self_attn.v_proj").
        module: The nn.Module being quantized.
        config: Model config.json dict.
        oq_level: oQ quantization level (2-8).

    Returns:
        False to skip quantization (keep fp16),
        True to use default bits,
        dict with {"bits": N, "group_size": M} for per-layer override.
    """
    path = _normalize_quant_path(path)
    path_l = path.lower()

    non_quantizable = config.get("_oq_non_quantizable", set())
    if path in non_quantizable:
        return False

    fixed = _ernie5_5_fixed_spec(path, config)
    if fixed is not None:
        return fixed

    indexer_override = _indexer_q8_override(path, config)
    if indexer_override is not None:
        return indexer_override
    if _is_hy_v4_config(config) and path.endswith(_HY_V4_FP32_PROJECTIONS):
        return False

    tc = config.get("text_config", {})
    num_layers = config.get("num_hidden_layers") or tc.get("num_hidden_layers", 32)
    num_experts = (
        config.get("num_local_experts")
        or tc.get("num_local_experts")
        or config.get("num_experts")
        or tc.get("num_experts", 0)
        or inkling2_layout.n_routed_experts(config)
        or 0
    )
    hidden_size = config.get("hidden_size") or tc.get("hidden_size", 0)
    is_moe = num_experts > 0

    base_bits = int(_LEVEL_BITS.get(oq_level, oq_level))
    protection = _LEVEL_PROTECTION.get(oq_level, "full")
    full_protection = protection == "full"

    def gs():
        if _is_moe_router(path):
            return 64
        if num_experts >= 150:
            return 128
        return 64

    def bits(n):
        effective = int(max(n, base_bits))
        return {
            "bits": effective,
            "group_size": _gs_for_mode(effective, gs()),
            "mode": _mode_for_bits(effective),
        }

    if _is_moe_router(path):
        return False  # fp16 — tiny weights, some models (MoEGate) lack to_quantized()

    if ".dash_router." in path:
        return False  # Unlimited-OCR-2 block router; mlx-vlm keeps it dense too.

    if path.endswith("lm_head") and str(config.get("model_type", "")) == "muse_spark":
        # mlx-lm's Muse Spark casts the lm_head input to the weight dtype, so
        # a quantized lm_head gives wrong logits there.
        return False

    if "shared_expert_gate" in path and "gate_proj" not in path:
        return {"bits": 8, "group_size": 64, "mode": "affine"}

    if _is_qwen4_exp_config(config) and "hyper_connection" in path:
        return {"bits": 8, "group_size": 64, "mode": "affine"}

    # Shared experts run for every token and must keep their precision floor
    # even when the byte-budgeted plan is active. Keeping this before the
    # budget-plan fast path also lets native MXFP8 shared weights be recognized
    # as fixed source-precision passthrough tensors.
    if "shared_expert" in path and not path.endswith("shared_expert_gate"):
        return bits(8)

    if _is_vision_tensor(path):
        return False

    if _is_audio_tensor(path) or _is_lfm3_speech_module(path, config):
        return False

    if any(
        p in path_l
        for p in ("ssm_alpha", "ssm_beta", "a_log", "time_decay", "time_faaaa")
    ):
        return False

    if path.endswith(".D"):
        return False

    # Gated DeltaNet / Mamba-like SSM sensitive params (Qwen3_5 hybrid arch).
    # dt_bias drives the discretization step, keep fp16/fp32 like A_log.
    # conv1d is a small depth-wise causal conv, very sensitive to low bits.
    # linear_attn.out_proj mirrors self_attn.o_proj sensitivity.
    if path_l.endswith("dt_bias"):
        return False
    if "conv1d" in path_l and "linear_attn" in path_l:
        return bits(8)
    if "linear_attn.out_proj" in path_l:
        # 5-bit is a floor: the budget plan may already have paid for more.
        planned = (config.get("_oq_boost_map") or {}).get(path)
        if planned is not None and int(planned["bits"]) > 5:
            return dict(planned)
        return bits(5)

    # Inkling short-conv weights (k/v/attn/mlp_sconv.conv.weight; the
    # .weight suffix is stripped by _normalize_quant_path) are tiny
    # depthwise causal convs on nn.Conv1d modules, which have no
    # to_quantized() — a quantized emission here would make mlx-vlm's
    # load-time class_predicate try to quantize a Conv1d and fail. Keep
    # them at source precision like the conv1d rule above.
    if path_l.endswith("sconv.conv"):
        return False

    boost_map = config.get("_oq_boost_map") or {}
    if path in boost_map:
        return dict(boost_map[path])

    if config.get("_oq_use_budget_plan"):
        if any(p in path for p in ("ssm_output", "ssm_out")):
            return bits(8)
        if "lora.2" in path:
            return bits(8)
        return True

    if not full_protection:
        if any(p in path for p in ("lm_head", "output.weight", "classifier")):
            return bits(6)

        if any(p in path for p in ("ssm_output", "ssm_out")):
            return bits(8)

        if any(p in path for p in ("embed_tokens", "wte", "word_embeddings")):
            return bits(base_bits + 2)

        if num_experts >= 512 and hidden_size >= 4096:
            if "gate_proj" in path and "shared_expert" not in path:
                return bits(4)

        layer_idx = _extract_layer_index(path)
        if layer_idx >= 0:
            sensitive = layer_idx < num_layers // 8 or layer_idx >= 7 * num_layers // 8
            is_expert = "switch_mlp" in path or "experts" in path
            if sensitive and not is_expert:
                return bits(base_bits + 1)

        return True

    if any(p in path for p in ("ssm_output", "ssm_out")):
        return bits(8)

    if "lora.2" in path:
        return bits(8)

    if any(p in path for p in ("lm_head", "output.weight", "classifier")):
        return bits(6)

    if "cross_attn" in path and "o_proj" in path:
        return bits(6)

    if any(
        p in path for p in ("kv_a_proj_with_mqa", "kv_b_proj", "q_a_proj", "q_b_proj")
    ):
        return bits(6)

    if "o_proj" in path and "shared_expert" not in path:
        if not is_moe:
            return bits(5)

    if num_experts >= 512 and hidden_size >= 4096:
        if "gate_proj" in path and "shared_expert" not in path:
            return bits(4)
        if "down_proj" in path and "shared_expert" not in path:
            return bits(3)

    layer_idx = _extract_layer_index(path)

    sensitivity_map = config.get("_oq_sensitivity_map")
    if sensitivity_map and layer_idx >= 0:
        scores = list(sensitivity_map.values())
        scores.sort(reverse=True)
        threshold = scores[max(0, len(scores) // 4 - 1)] if scores else 0
        sensitive = sensitivity_map.get(str(layer_idx), 0) >= threshold
    else:
        sensitive = layer_idx >= 0 and (
            layer_idx < num_layers // 8 or layer_idx >= 7 * num_layers // 8
        )

    # Inkling stacks Q/K/V/R at load when their formats are compatible.
    # Attention is under 1% of this fine-grained MoE model, and existing
    # Inkling oQe checkpoints already keep every trunk Q/K/V/R projection at
    # Q8. Preserve that floor for the fused trunk and MTP layouts: the small
    # size cost protects both target logits and draft acceptance.
    if config.get("model_type") in ("inkling", "inkling_mm_model") and (
        "qkvr_proj" in path
    ):
        return bits(8)

    # Inkling 2 fuses q, k, v, the relative-bias rows, the output gate and the
    # attention sink logits into each projection, and the sink rows drive every
    # softmax. The projections are under 1% of the weights, so keep them at Q8.
    if inkling2_layout.is_attention_projection(config, path):
        return bits(8)

    if any(p in path for p in ("v_proj", "v_a_proj", "v_b_proj")):
        if sensitive:
            return bits(6)
        return True

    if any(p in path for p in ("down_proj", "w2", "mlp.fc2", "wo")):
        is_routed_expert = (
            is_moe
            and "shared_expert" not in path
            and ("switch_mlp" in path or "experts" in path)
        )
        if is_routed_expert:
            down_boost = _LEVEL_EXPERT_DOWN_BOOST.get(oq_level)
            if down_boost:
                # Mandatory fractional levels protect routed expert down_proj
                # above the base bits (Super Weights protection).
                return bits(base_bits + down_boost)
            return True
        if sensitive:
            return bits(6)
        return bits(5)

    if any(p in path for p in ("q_proj", "k_proj")):
        if sensitive:
            return bits(5)

    if any(p in path for p in ("qkv_proj", "in_proj_qkv", "attn_qkv")):
        if sensitive:
            return bits(5)

    if any(p in path for p in ("in_proj_z", "in_proj_a", "in_proj_b", "delta_net")):
        return bits(5)

    if any(p in path for p in ("mixer.in_proj", "mixer.out_proj", "x_proj", "dt_proj")):
        return bits(5)

    return True


def _is_vision_tensor(name: str) -> bool:
    """Check if a tensor belongs to the vision encoder/projector."""
    if name.startswith("mlp1."):
        return True
    return any(
        p in name
        for p in (
            "visual.",
            "vision_",
            # DeepSeek-OCR / Unlimited-OCR SAM encoder. Kept full precision like
            # the rest of the vision tower: its neck/net_2/net_3 are nn.Conv2d,
            # which mlx cannot quantize at all, so quantizing them yields
            # unloadable .scales/.biases the model has no slot for.
            "sam_model",
            "patch_embed",
            "pos_embed",
            "image_newline",
            "multi_modal_projector",
            # MiniMax M3: maps merged image patches into the text space after
            # multi_modal_projector.
            "patch_merge_mlp",
            "visual.merger",
            "image_norm",
            "temporal_embed",
        )
    )


def _is_audio_tensor(name: str) -> bool:
    """Check if a tensor belongs to the audio encoder.

    Mirrors `_is_vision_tensor`: matches `audio_tower.*` only, not
    `embed_audio.*` (the projection from audio output to text hidden size,
    which is quantized like `embed_vision.embedding_projection`).
    """
    return "audio_tower" in name


def _is_moe_router(path: str) -> bool:
    """Detect MoE router/gate layers (distinct from gate_proj)."""
    if path.endswith(
        ("mlp.gate", ".router", ".router.layer", ".v_router", ".router.proj")
    ):
        return True
    if path.endswith(".gate") and "gate_proj" not in path:
        return True
    if ".gate." in path and "gate_proj" not in path:
        return True
    return False


def _extract_layer_index(path: str) -> int:
    """Extract transformer layer index from module path. Returns -1 if absent."""
    m = re.search(r"layers\.(\d+)\.", path)
    return int(m.group(1)) if m else -1


def _default_bits(config: dict) -> int:
    """Read default quantization bits from config."""
    q = config.get("quantization", {})
    return q.get("bits", 4)


def _normalize_quant_path(path: str) -> str:
    """Normalize tensor/module names to the module path used in configs."""
    if path.endswith(".weight"):
        return path[:-7]
    if path.endswith(".scales"):
        return path[:-7]
    if path.endswith(".biases"):
        return path[:-7]
    return path


def _base_bits_for_level(oq_level: int) -> int:
    return int(_LEVEL_BITS.get(oq_level, oq_level))


def _bytes_per_group(mode: str) -> int:
    if mode in ("mxfp4", "nvfp4"):
        return 1
    if mode == "mxfp8":
        return 2
    return 4


def _tensor_quantized_bytes(shape: tuple, bits: int, group_size: int, mode: str) -> int:
    """Estimate serialized bytes for a quantized tensor."""
    n_elements = 1
    for dim in shape:
        n_elements *= dim
    if len(shape) < 2:
        return n_elements * 2
    if shape[-1] % group_size != 0:
        return n_elements * 2
    rows = n_elements // max(shape[-1], 1)
    n_groups = shape[-1] // group_size
    weight_bytes = (n_elements * bits + 7) // 8
    overhead_bytes = rows * n_groups * _bytes_per_group(mode)
    return weight_bytes + overhead_bytes


def _estimate_effective_bpw(
    named_shapes: dict[str, tuple],
    base_bits: int,
    base_group_size: int,
    base_mode: str,
    overrides: dict[str, dict] | None = None,
) -> float:
    """Estimate effective bpw for quantizable weights only."""
    overrides = overrides or {}
    total_bits = 0
    total_params = 0

    for path, shape in named_shapes.items():
        n_elements = 1
        for dim in shape:
            n_elements *= dim
        total_params += n_elements

        override = overrides.get(path)
        if override is None:
            bits = base_bits
            gs = base_group_size
            mode = base_mode
        else:
            bits = int(override.get("bits", base_bits))
            gs = int(override.get("group_size", base_group_size))
            mode = override.get("mode", _mode_for_bits(bits))

        total_bits += 8 * _tensor_quantized_bytes(shape, bits, gs, mode)

    return total_bits / max(total_params, 1)


# Qwen4-Exp N-gram and DeepSeek V4.1 Engram rows are gathered by id and can
# stay on SSD, so these tables never drop below 4 bits and stay outside the
# bit budget of the resident weights.
_OFFLOAD_TABLE_MIN_BITS = 4


def _offload_table_bits(oq_level) -> int:
    return max(_base_bits_for_level(oq_level), _OFFLOAD_TABLE_MIN_BITS)


def _budgeted_shapes(named_shapes: dict[str, tuple], config: dict) -> dict[str, tuple]:
    """Return the shapes that compete for the level's bit budget.

    The Qwen4-Exp N-gram table is about 51B parameters. Pricing it would make
    a 4-bit table consume most of a sub-4-bit budget, so it is quantized by its
    own table policy instead. Vision and audio tensors are never quantized, so
    pricing them would only shrink the budget left for the decoder.
    """
    return {
        path: shape
        for path, shape in named_shapes.items()
        if not _is_qwen4_exp_ngram_embedding_tensor(path, config)
        and not _is_hy_v4_engram_table(path, config)
        and not _is_vision_tensor(path)
        and not _is_audio_tensor(path)
        and not _is_lfm3_speech_module(path, config)
        and _ernie5_5_fixed_spec(path, config) is None
    }


def _collect_named_weight_shapes_from_model(model) -> dict[str, tuple]:
    """Collect quantizable weight shapes from the in-memory model."""
    named_shapes = {}
    for path, module in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module):
        if not hasattr(module, "weight") or not hasattr(module, "to_quantized"):
            continue
        if getattr(module.weight, "ndim", 0) < 2:
            continue
        named_shapes[_normalize_quant_path(path)] = tuple(module.weight.shape)
    return named_shapes


def _collect_named_weight_shapes_from_weights(
    weights: dict[str, Any],
) -> dict[str, tuple]:
    """Collect quantizable weight shapes from sanitized weight tensors."""
    named_shapes = {}
    for name, tensor in weights.items():
        norm_name = _normalize_quant_path(name)
        if name != f"{norm_name}.weight":
            continue
        if getattr(tensor, "ndim", 0) < 2:
            continue
        named_shapes[norm_name] = tuple(tensor.shape)
    return named_shapes


def _is_routed_expert(path: str) -> bool:
    """Check if a tensor belongs to routed MoE experts (93-98% of params)."""
    if "switch_mlp" in path:
        return True
    if "experts" in path and "shared_expert" not in path:
        return True
    if "block_sparse_moe" in path and "shared_expert" not in path:
        return True
    return False


def _routed_expert_projection(path: str) -> str | None:
    """Return the routed expert projection family for a module/tensor path."""
    if not _is_routed_expert(path):
        return None
    if any(p in path for p in ("down_proj", ".w2", "mlp.fc2", ".fc2")):
        return "down"
    if any(p in path for p in ("gate_proj", ".w1", "mlp.fc1", ".fc1")):
        return "gate"
    if any(p in path for p in ("up_proj", ".w3")):
        return "up"
    return None


# Output head and token embeddings, sized by _mandatory_head_bits before any
# other boost.
_MANDATORY_BOOST_PATTERNS = ("lm_head", "embeddings", "embed_tokens", "wte")


def _mandatory_boost_patterns(config: dict) -> tuple[str, ...]:
    """Head and embedding names; Inkling 2's table is the bare ``model.embed``."""
    if inkling2_layout.is_inkling2(config):
        return (*_MANDATORY_BOOST_PATTERNS, inkling2_layout.EMBED_PATH)
    return _MANDATORY_BOOST_PATTERNS


# Dense models below 3-bit lift every decoder tensor to this floor first;
# wider groups keep it inside the low-level budgets. Widths that 128 does not
# divide use the default group, which would otherwise leave them unquantized.
_DENSE_FLOOR_BITS = 3
_DENSE_FLOOR_GROUP_SIZE = 128
# MoE always-on tensors climb these widths one step per round.
_ALWAYS_ON_LADDER = (3, 4, 5, 6, 8)

# Token embeddings above this share of the budgeted parameters cost enough at
# 8-bit to starve the layers that every token runs through.
_LARGE_EMBEDDING_SHARE = 0.03

_GLOBAL_ATTENTION_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn\.[qkvo]_proj$")


def _global_attention_layers(config: dict) -> set[int]:
    """Full-attention layers of a hybrid model (sliding or linear attention elsewhere)."""
    text_config = config.get("text_config") or {}
    layer_types = config.get("layer_types") or text_config.get("layer_types") or []
    if len(set(layer_types)) < 2:
        return set()
    return {i for i, kind in enumerate(layer_types) if kind == "full_attention"}


def _is_always_on_tensor(path: str, config: dict) -> bool:
    """Decoder weights every token runs through: all but routed experts and heads."""
    if _is_routed_expert(path) or _is_vision_tensor(path) or _is_audio_tensor(path):
        return False
    return not any(p in path for p in _mandatory_boost_patterns(config))


def _always_on_candidates(
    named_shapes: dict[str, tuple],
    config: dict,
    oq_level: float,
    fixed_overrides: dict[str, dict],
    layer_scores: dict,
) -> list[tuple[str, tuple]]:
    """Quantized always-on tensors as (path, shape), most sensitive layer first."""
    pred_config = {**config, "_oq_boost_map": {}}
    found = []
    for path, shape in named_shapes.items():
        if path in fixed_overrides or not _is_always_on_tensor(path, config):
            continue
        if universal_quant_predicate(path, None, pred_config, oq_level) is False:
            continue
        score = float(layer_scores.get(str(_extract_layer_index(path)), 0.0))
        found.append((score, path, shape))
    return [(path, shape) for _, path, shape in sorted(found, key=lambda x: -x[0])]


def _mandatory_head_bits(
    pattern: str,
    numel: int,
    total_params: int,
    base_bits: int,
    tied: bool,
    is_moe: bool,
) -> int:
    """Bits for the output head and token embeddings at a given base width.

    The output head is a full matmul on every token, so it stays a few bits
    above the base. Embeddings are row lookups: small tables stay at 8-bit,
    large ones get one bit above the base. A tied embedding is both, and at
    vocabulary size three extra bits starve the layers every token runs
    through, so it gets one. MoE budgets can leave the experts out, so the
    share test only applies to dense models.
    """
    if pattern == "lm_head":
        bits = base_bits + 3
    elif tied or (
        not is_moe and numel / max(total_params, 1) >= _LARGE_EMBEDDING_SHARE
    ):
        bits = base_bits + 1
    else:
        bits = 8
    return max(b for b in _VALID_QUANT_BITS if b <= min(bits, 8))


def _sensitivity_tier(layer_score: float, max_score: float) -> int:
    """Map sensitivity score to boost tier: +4 (top), +2 (high), +1 (moderate).

    Greedy allocator will fallback to lower tiers if budget can't fit the
    requested bits (e.g., 8-bit → try 6-bit → try 5-bit).
    """
    if max_score <= 0:
        return 1
    ratio = layer_score / max_score
    if ratio >= 0.5:
        return 4
    if ratio >= 0.2:
        return 2
    return 1


def _apply_routed_layer_boosts(
    named_shapes: dict[str, tuple],
    config: dict,
    oq_level: float,
    boost_map: dict[str, dict],
    fixed_overrides: dict[str, dict],
    base_bits: int,
    base_group_size: int,
    base_mode: str,
    total_bits_f: float,
    total_params: int,
    current_bpw: float,
    target_bpw: float,
    hard_cap_bpw: float,
) -> tuple[float, float]:
    """Boost routed expert modules by layer while staying MLX-loader portable.

    MLX's QuantizedSwitchLinear stores one bit-width per fused expert projection,
    not per expert. For oQ2.5/oQ2.7 we therefore rank layers by sensitivity
    and boost whole routed projection modules: down/w2 first, then gate+up as
    a pair.
    """
    if oq_level not in _ROUTED_LAYER_BOOST_LEVELS or base_bits >= 3:
        return total_bits_f, current_bpw

    from collections import defaultdict

    layer_scores = config.get("_oq_sensitivity_map") or {}
    grouped: dict[tuple[int, str], list[tuple[str, tuple]]] = defaultdict(list)
    for path, shape in named_shapes.items():
        if path in fixed_overrides:
            continue
        projection = _routed_expert_projection(path)
        if projection is None:
            continue
        layer_idx = _extract_layer_index(path)
        if layer_idx < 0:
            continue
        phase = "down" if projection == "down" else "gate_up"
        grouped[(layer_idx, phase)].append((path, shape))

    def group_score(layer_idx: int) -> float:
        return float(layer_scores.get(str(layer_idx), 0.0))

    def try_boost_group(items: list[tuple[str, tuple]]) -> bool:
        nonlocal total_bits_f, current_bpw
        delta = 0
        updates = []
        cand_bits = 3
        cand_gs = _gs_for_mode(cand_bits, _OQ_DEFAULT_GROUP_SIZE)
        cand_mode = _mode_for_bits(cand_bits)
        for path, shape in items:
            cur = boost_map.get(path)
            cur_bits = int(cur["bits"]) if cur else base_bits
            if cur_bits >= cand_bits:
                continue
            cur_gs = (
                int(cur.get("group_size", base_group_size)) if cur else base_group_size
            )
            cur_mode = cur.get("mode", base_mode) if cur else base_mode
            old_cost = _tensor_quantized_bytes(shape, cur_bits, cur_gs, cur_mode)
            new_cost = _tensor_quantized_bytes(shape, cand_bits, cand_gs, cand_mode)
            item_delta = 8 * (new_cost - old_cost)
            if item_delta <= 0:
                continue
            delta += item_delta
            updates.append(path)
        if not updates:
            return False
        next_bpw = (total_bits_f + delta) / total_params
        if next_bpw > hard_cap_bpw:
            return False
        for path in updates:
            boost_map[path] = {
                "bits": cand_bits,
                "group_size": cand_gs,
                "mode": cand_mode,
            }
        total_bits_f += delta
        current_bpw = next_bpw
        return True

    for phase in ("down", "gate_up"):
        candidates = [
            (layer_idx, items)
            for (layer_idx, group_phase), items in grouped.items()
            if group_phase == phase
        ]
        candidates.sort(key=lambda item: (-group_score(item[0]), item[0]))
        for _layer_idx, items in candidates:
            if current_bpw >= target_bpw:
                break
            try_boost_group(items)

    return total_bits_f, current_bpw


def _build_quant_plan(
    named_shapes: dict[str, tuple],
    config: dict,
    oq_level: int,
    target_bpw: float = 4.6,
    hard_cap_bpw: float = 4.7,
    fixed_overrides: dict[str, dict] | None = None,
    supported_bits: tuple[int, ...] = _VALID_QUANT_BITS,
) -> QuantPlan:
    """Allocate byte-budgeted boosts using sensitivity-driven allocation.

    Strategy:
    1. Mandatory pre-allocation: output head and token embeddings, sized by
       _mandatory_head_bits.
    2. Hybrid dense models at 3-bit and above: full-attention q/k/v/o get one
       bit above the base.
    3. Dense models below 3-bit: every decoder tensor is lifted to 3-bit with
       group 128 first, most sensitive layers first.
    4. MoE models: after the protection floor, the tensors every token runs
       through climb one width per round, most sensitive first.
    5. Data-driven: remaining non-expert tensors compete by layer sensitivity.
    6. Budget still left returns the output head and embeddings to 8-bit.
    7. Routed experts stay at base bits except explicit fractional floors and
       the oQ2.5/oQ2.7 fallback routed-layer boost.

    An MTP head is planned after the backbone (_plan_mtp_head), so an -mtp
    build keeps the backbone plan of the plain build.

    fixed_overrides marks tensors whose output format is fixed up front
    (pre-quantized source tensors passed through as mxfp4/mxfp8). They are
    priced into the baseline bpw at their true cost and excluded from every
    boost decision.
    """
    head_shapes = {p: s for p, s in named_shapes.items() if _is_mtp_tensor(p)}
    if head_shapes:
        backbone_shapes = {
            p: s for p, s in named_shapes.items() if p not in head_shapes
        }
        plan = _build_quant_plan(
            backbone_shapes,
            config,
            oq_level,
            target_bpw=target_bpw,
            hard_cap_bpw=hard_cap_bpw,
            fixed_overrides=fixed_overrides,
            supported_bits=supported_bits,
        )
        return _plan_mtp_head(
            plan,
            backbone_shapes,
            head_shapes,
            config,
            oq_level,
            fixed_overrides or {},
            supported_bits,
        )

    base_bits = _base_bits_for_level(oq_level)
    if base_bits not in supported_bits:
        raise ValueError("Base quantization width is not supported by this model")
    base_mode = _mode_for_bits(base_bits)
    base_group_size = _gs_for_mode(base_bits, _OQ_DEFAULT_GROUP_SIZE)
    boost_map: dict[str, dict] = {}
    fixed_overrides = fixed_overrides or {}

    # GLM DSA and MiniMax indexers are a format invariant, not an optional
    # sensitivity boost. Seed them before pricing the plan and never let the
    # bpw cap drop them. On GLM-5.2 all 22 indexers together are only about
    # 209 MiB at Q8.
    for path in named_shapes:
        if path in fixed_overrides:
            continue
        override = _indexer_q8_override(path, config)
        if override is not None:
            boost_map[path] = override

    layer_scores = config.get("_oq_sensitivity_map") or {}
    max_layer_score = max(layer_scores.values(), default=0.0)

    total_params = 0
    expert_params = 0
    for path, shape in named_shapes.items():
        n = 1
        for dim in shape:
            n *= dim
        total_params += n
        if _is_routed_expert(path):
            expert_params += n

    current_bpw = _estimate_effective_bpw(
        named_shapes,
        base_bits,
        base_group_size,
        base_mode,
        overrides={**fixed_overrides, **boost_map},
    )
    total_bits_f = current_bpw * total_params

    # Experts passed through in source precision never reach the budget.
    is_moe = expert_params > 0 or _config_expects_moe_expert_counts(config)
    # Without an output head tensor the embedding doubles as the head.
    tied_embeddings = not any(
        "lm_head" in path or path == "output" for path in named_shapes
    )
    module = None
    for path, shape in named_shapes.items():
        if path in fixed_overrides:
            continue
        pred = universal_quant_predicate(
            path, module, {**config, "_oq_boost_map": {}}, oq_level
        )
        if pred is False:
            continue
        for pattern in _mandatory_boost_patterns(config):
            if pattern in path:
                numel = 1
                for dim in shape:
                    numel *= dim
                cand_bits = _mandatory_head_bits(
                    pattern, numel, total_params, base_bits, tied_embeddings, is_moe
                )
                if cand_bits <= base_bits:
                    break
                cand_gs = _gs_for_mode(cand_bits, _OQ_DEFAULT_GROUP_SIZE)
                cand_mode = _mode_for_bits(cand_bits)
                base_cost = _tensor_quantized_bytes(
                    shape, base_bits, base_group_size, base_mode
                )
                cand_cost = _tensor_quantized_bytes(
                    shape, cand_bits, cand_gs, cand_mode
                )
                delta = 8 * (cand_cost - base_cost)
                next_bpw = (total_bits_f + delta) / total_params
                if delta > 0 and next_bpw <= hard_cap_bpw:
                    boost_map[path] = {
                        "bits": cand_bits,
                        "group_size": cand_gs,
                        "mode": cand_mode,
                    }
                    total_bits_f += delta
                    current_bpw = next_bpw
                break

    # Hybrid dense models: the few full-attention layers carry the long-range
    # context that the sliding or linear layers cannot. One bit above the base
    # keeps q/k/v at one width for the fused projection kernels.
    if not is_moe and base_bits >= 3:
        global_layers = _global_attention_layers(config)
        for path, shape in named_shapes.items():
            if path in boost_map or path in fixed_overrides:
                continue
            match = _GLOBAL_ATTENTION_RE.search(path)
            if match is None or int(match.group(1)) not in global_layers:
                continue
            if _is_mtp_tensor(path) or _is_vision_tensor(path):
                continue
            if (
                universal_quant_predicate(
                    path, module, {**config, "_oq_boost_map": {}}, oq_level
                )
                is False
            ):
                continue
            cand_bits = base_bits + 1
            if cand_bits not in supported_bits:
                continue
            delta = 8 * (
                _tensor_quantized_bytes(
                    shape, cand_bits, _OQ_DEFAULT_GROUP_SIZE, "affine"
                )
                - _tensor_quantized_bytes(shape, base_bits, base_group_size, base_mode)
            )
            next_bpw = (total_bits_f + delta) / total_params
            if delta <= 0 or next_bpw > hard_cap_bpw:
                continue
            boost_map[path] = {
                "bits": cand_bits,
                "group_size": _OQ_DEFAULT_GROUP_SIZE,
                "mode": "affine",
            }
            total_bits_f += delta
            current_bpw = next_bpw

    # Fractional levels with a blanket Super Weights floor: mandatory expert
    # down_proj boost above base bits.
    _down_boost = _LEVEL_EXPERT_DOWN_BOOST.get(oq_level)
    if _down_boost:
        for path, shape in named_shapes.items():
            if path in boost_map or path in fixed_overrides:
                continue
            if not _is_routed_expert(path):
                continue
            if not any(p in path for p in ("down_proj", "w2")):
                continue
            cand_bits = base_bits + _down_boost
            if cand_bits not in _VALID_QUANT_BITS:
                continue
            cand_gs = _gs_for_mode(cand_bits, _OQ_DEFAULT_GROUP_SIZE)
            cand_mode = _mode_for_bits(cand_bits)
            base_cost = _tensor_quantized_bytes(
                shape, base_bits, base_group_size, base_mode
            )
            cand_cost = _tensor_quantized_bytes(shape, cand_bits, cand_gs, cand_mode)
            delta = 8 * (cand_cost - base_cost)
            if delta > 0:
                boost_map[path] = {
                    "bits": cand_bits,
                    "group_size": cand_gs,
                    "mode": cand_mode,
                }
                total_bits_f += delta
                current_bpw = total_bits_f / total_params

    # Dense models: affine 2-bit loses too much on tensors every token runs
    # through, so lift them to 3-bit with wider groups before any boost.
    # Most sensitive layers go first in case the cap stops the pass early.
    if not is_moe and base_bits < 3:
        for path, shape in _always_on_candidates(
            named_shapes, config, oq_level, fixed_overrides, layer_scores
        ):
            if path in boost_map:
                continue
            floor_gs = _DENSE_FLOOR_GROUP_SIZE
            if shape[-1] % floor_gs:
                floor_gs = _OQ_DEFAULT_GROUP_SIZE
            old_cost = _tensor_quantized_bytes(
                shape, base_bits, base_group_size, base_mode
            )
            new_cost = _tensor_quantized_bytes(
                shape, _DENSE_FLOOR_BITS, floor_gs, "affine"
            )
            delta = 8 * (new_cost - old_cost)
            next_bpw = (total_bits_f + delta) / total_params
            if delta <= 0 or next_bpw > hard_cap_bpw:
                continue
            boost_map[path] = {
                "bits": _DENSE_FLOOR_BITS,
                "group_size": floor_gs,
                "mode": "affine",
            }
            total_bits_f += delta
            current_bpw = next_bpw

    # Protection floor: apply full protection rules as minimum bits for
    # non-expert tensors. This ensures attention, shared experts, etc. get
    # adequate precision even at aggressive base bits (e.g. oQ2 base=2).
    # Each floor boost is checked against hard_cap to avoid overshooting.
    floor_config = {**config, "_oq_use_budget_plan": False, "_oq_boost_map": {}}
    for path, shape in named_shapes.items():
        if path in boost_map or path in fixed_overrides:
            continue
        if _is_routed_expert(path):
            continue
        floor_pred = universal_quant_predicate(path, module, floor_config, oq_level)
        if not isinstance(floor_pred, dict):
            continue
        floor_bits = int(floor_pred["bits"])
        if floor_bits <= base_bits:
            continue
        floor_gs = int(
            floor_pred.get(
                "group_size", _gs_for_mode(floor_bits, _OQ_DEFAULT_GROUP_SIZE)
            )
        )
        floor_mode = floor_pred.get("mode", _mode_for_bits(floor_bits))
        old_cost = _tensor_quantized_bytes(shape, base_bits, base_group_size, base_mode)
        new_cost = _tensor_quantized_bytes(shape, floor_bits, floor_gs, floor_mode)
        delta = 8 * (new_cost - old_cost)
        if delta <= 0:
            continue
        next_bpw = (total_bits_f + delta) / total_params
        if next_bpw > hard_cap_bpw:
            continue
        boost_map[path] = {
            "bits": floor_bits,
            "group_size": floor_gs,
            "mode": floor_mode,
        }
        total_bits_f += delta
        current_bpw = next_bpw

    # MoE models: attention, shared experts and dense MLPs run on every token
    # while each routed expert sees a small share of them. After the
    # protection floor, raise them one step per round, most sensitive first:
    # spreading the budget beats a few 8-bit tensors next to low-bit ones.
    if expert_params > 0:
        always_on = _always_on_candidates(
            named_shapes, config, oq_level, fixed_overrides, layer_scores
        )
        raised = True
        while raised:
            raised = False
            for path, shape in always_on:
                cur = boost_map.get(path) or {
                    "bits": base_bits,
                    "group_size": base_group_size,
                    "mode": base_mode,
                }
                steps = [
                    b
                    for b in _ALWAYS_ON_LADDER
                    if b > cur["bits"] and b in supported_bits
                ]
                if not steps:
                    continue
                bits = steps[0]
                delta = 8 * (
                    _tensor_quantized_bytes(
                        shape, bits, _OQ_DEFAULT_GROUP_SIZE, "affine"
                    )
                    - _tensor_quantized_bytes(
                        shape, cur["bits"], cur["group_size"], cur["mode"]
                    )
                )
                next_bpw = (total_bits_f + delta) / total_params
                if delta <= 0 or next_bpw > hard_cap_bpw:
                    continue
                boost_map[path] = {
                    "bits": bits,
                    "group_size": _OQ_DEFAULT_GROUP_SIZE,
                    "mode": "affine",
                }
                total_bits_f += delta
                current_bpw = next_bpw
                raised = True

    # Sensitivity-based greedy boost: boost tensors from their current bits
    # (which may already be elevated by the protection floor) using remaining
    # budget up to hard_cap_bpw.
    candidates = []
    for path, shape in named_shapes.items():
        if _is_routed_expert(path) or path in fixed_overrides:
            continue
        pred = universal_quant_predicate(
            path, module, {**config, "_oq_boost_map": {}}, oq_level
        )
        if pred is False:
            continue
        layer_idx = _extract_layer_index(path)
        if layer_idx < 0:
            continue
        layer_score = float(layer_scores.get(str(layer_idx), 0.0))
        # Current bits (floor or base)
        cur_bits = boost_map[path]["bits"] if path in boost_map else base_bits
        cur_gs = (
            int(boost_map[path].get("group_size", _OQ_DEFAULT_GROUP_SIZE))
            if path in boost_map
            else _gs_for_mode(cur_bits, _OQ_DEFAULT_GROUP_SIZE)
        )
        cur_mode = _mode_for_bits(cur_bits)
        cur_cost = _tensor_quantized_bytes(shape, cur_bits, cur_gs, cur_mode)
        # Max target based on sensitivity
        ratio = layer_score / max_layer_score if max_layer_score > 0 else 0
        if ratio >= 0.5:
            max_target = 8
        elif ratio >= 0.2:
            max_target = min(cur_bits + 2, 8)
        else:
            max_target = min(cur_bits + 1, 8)
        if max_target <= cur_bits:
            continue
        candidates.append((layer_score, path, shape, cur_bits, cur_cost, max_target))

    for _score, path, shape, cur_bits, cur_cost, max_target in sorted(
        candidates, key=lambda x: x[0], reverse=True
    ):
        for cand_bits in range(max_target, cur_bits, -1):
            if cand_bits not in supported_bits or cand_bits <= cur_bits:
                continue
            cand_gs = _gs_for_mode(cand_bits, _OQ_DEFAULT_GROUP_SIZE)
            cand_mode = _mode_for_bits(cand_bits)
            cand_cost = _tensor_quantized_bytes(shape, cand_bits, cand_gs, cand_mode)
            delta = 8 * (cand_cost - cur_cost)
            if delta <= 0:
                continue
            next_bpw = (total_bits_f + delta) / total_params
            if next_bpw > hard_cap_bpw:
                continue
            boost_map[path] = {
                "bits": cand_bits,
                "group_size": cand_gs,
                "mode": cand_mode,
            }
            total_bits_f += delta
            current_bpw = next_bpw
            break

    # Fallback: if still under target, boost non-expert tensors toward 8-bit
    # regardless of sensitivity tier. On large MoE models, non-expert weights
    # are <6% of params so every bit counts to reach the target bpw.
    if current_bpw < target_bpw:
        fallback_candidates = []
        for path, shape in named_shapes.items():
            if _is_routed_expert(path) or path in fixed_overrides:
                continue
            if any(p in path for p in _mandatory_boost_patterns(config)):
                continue
            cur = boost_map.get(path)
            if cur is None:
                continue
            cur_bits = cur["bits"]
            if cur_bits >= 8:
                continue
            cur_gs = int(cur.get("group_size", _OQ_DEFAULT_GROUP_SIZE))
            cur_mode = _mode_for_bits(cur_bits)
            cur_cost = _tensor_quantized_bytes(shape, cur_bits, cur_gs, cur_mode)
            layer_idx = _extract_layer_index(path)
            layer_score = float(layer_scores.get(str(layer_idx), 0.0))
            fallback_candidates.append((layer_score, path, shape, cur_bits, cur_cost))

        for _score, path, shape, cur_bits, cur_cost in sorted(
            fallback_candidates, key=lambda x: x[0], reverse=True
        ):
            for cand_bits in (8, 6, 5, 4, 3):
                if cand_bits not in supported_bits:
                    continue
                if cand_bits <= cur_bits:
                    continue
                cand_gs = _gs_for_mode(cand_bits, _OQ_DEFAULT_GROUP_SIZE)
                cand_mode = _mode_for_bits(cand_bits)
                cand_cost = _tensor_quantized_bytes(
                    shape, cand_bits, cand_gs, cand_mode
                )
                delta = 8 * (cand_cost - cur_cost)
                if delta <= 0:
                    continue
                next_bpw = (total_bits_f + delta) / total_params
                if next_bpw > hard_cap_bpw:
                    continue
                boost_map[path] = {
                    "bits": cand_bits,
                    "group_size": cand_gs,
                    "mode": cand_mode,
                }
                total_bits_f += delta
                current_bpw = next_bpw
                break
            if current_bpw >= target_bpw:
                break

    # The head and embeddings were sized down so the layers could claim the
    # budget first. Budget the layers left unused takes them back to 8-bit
    # before it reaches routed experts.
    for path in sorted(boost_map, key=lambda p: "lm_head" not in p):
        cur = boost_map[path]
        if cur["bits"] >= 8 or not any(
            p in path for p in _mandatory_boost_patterns(config)
        ):
            continue
        shape = named_shapes[path]
        full_gs = _gs_for_mode(8, _OQ_DEFAULT_GROUP_SIZE)
        delta = 8 * (
            _tensor_quantized_bytes(shape, 8, full_gs, _mode_for_bits(8))
            - _tensor_quantized_bytes(
                shape, cur["bits"], cur["group_size"], cur["mode"]
            )
        )
        next_bpw = (total_bits_f + delta) / total_params
        if next_bpw > hard_cap_bpw:
            continue
        boost_map[path] = {"bits": 8, "group_size": full_gs, "mode": _mode_for_bits(8)}
        total_bits_f += delta
        current_bpw = next_bpw

    if current_bpw < target_bpw:
        total_bits_f, current_bpw = _apply_routed_layer_boosts(
            named_shapes,
            config,
            oq_level,
            boost_map,
            fixed_overrides,
            base_bits,
            base_group_size,
            base_mode,
            total_bits_f,
            total_params,
            current_bpw,
            target_bpw,
            hard_cap_bpw,
        )

    added_bits = _unify_shared_bits(
        named_shapes,
        config,
        boost_map,
        fixed_overrides,
        {"bits": base_bits, "group_size": base_group_size, "mode": base_mode},
    )
    if added_bits:
        total_bits_f += added_bits
        current_bpw = total_bits_f / total_params

    if boost_map:
        from collections import Counter

        bits_dist = Counter(v["bits"] for v in boost_map.values())
        route_dist = Counter()
        layer_bits = {}
        for k, v in boost_map.items():
            projection = _routed_expert_projection(k)
            if projection is not None:
                route_dist[f"{projection}:{v['bits']}bit"] += 1
            elif _is_routed_expert(k):
                route_dist[f"routed_other:{v['bits']}bit"] += 1
            else:
                route_dist[f"non_expert:{v['bits']}bit"] += 1
            idx = _extract_layer_index(k)
            label = f"L{idx}" if idx >= 0 else k.split(".")[-1]
            if label not in layer_bits:
                layer_bits[label] = v["bits"]
            else:
                layer_bits[label] = max(layer_bits[label], v["bits"])
        bits_summary = ", ".join(
            f"{b}bit×{c}" for b, c in sorted(bits_dist.items(), reverse=True)
        )
        top_layers = sorted(layer_bits.items(), key=lambda x: -x[1])[:8]
        top_str = ", ".join(f"{l}={b}b" for l, b in top_layers)
        route_summary = ", ".join(
            f"{name}×{count}" for name, count in sorted(route_dist.items())
        )
        logger.info(
            f"  plan detail: {bits_summary} | routes: {route_summary} | top: {top_str}"
        )

    return QuantPlan(
        boost_map=boost_map,
        effective_bpw=current_bpw,
        target_bpw=target_bpw,
        hard_cap_bpw=hard_cap_bpw,
    )


def _plan_mtp_head(
    plan: QuantPlan,
    backbone_shapes: dict[str, tuple],
    head_shapes: dict[str, tuple],
    config: dict,
    oq_level,
    fixed_overrides: dict[str, dict],
    supported_bits: tuple[int, ...],
) -> QuantPlan:
    """Add the MTP head to a backbone plan without moving the backbone.

    The head keeps at least max(_MTP_MIN_BITS, base) bits. Room left under the
    hard cap, counted over backbone and head together, then lifts its
    non-expert tensors one width per round. Routed experts stay at the floor,
    as in the backbone.
    """
    base_bits = _base_bits_for_level(oq_level)
    base = {
        "bits": base_bits,
        "group_size": _gs_for_mode(base_bits, _OQ_DEFAULT_GROUP_SIZE),
        "mode": _mode_for_bits(base_bits),
    }
    floor_bits = _mtp_bits_override(base_bits)
    boost_map = dict(plan.boost_map)
    lift = []
    for path, shape in head_shapes.items():
        if path in fixed_overrides or len(shape) < 2:
            continue
        indexer = _indexer_q8_override(path, config)
        if indexer is not None:
            # A format invariant, seeded like the backbone indexers.
            boost_map[path] = indexer
            continue
        pred = universal_quant_predicate(
            path, None, {**config, "_oq_boost_map": {}}, oq_level
        )
        if pred is False:
            continue
        if floor_bits > base_bits:
            boost_map[path] = {
                "bits": floor_bits,
                "group_size": _OQ_DEFAULT_GROUP_SIZE,
                "mode": _mode_for_bits(floor_bits),
            }
        if not _is_routed_expert(path):
            lift.append((path, shape))

    named_shapes = {**backbone_shapes, **head_shapes}
    total_params = sum(math.prod(shape) for shape in named_shapes.values())
    total_bits = total_params * _estimate_effective_bpw(
        named_shapes,
        base["bits"],
        base["group_size"],
        base["mode"],
        overrides={**fixed_overrides, **boost_map},
    )
    ladder = [b for b in _ALWAYS_ON_LADDER if b in supported_bits]
    raised = True
    while raised:
        raised = False
        for path, shape in lift:
            cur = boost_map.get(path, base)
            steps = [b for b in ladder if b > cur["bits"]]
            if not steps:
                continue
            new = {
                "bits": steps[0],
                "group_size": _OQ_DEFAULT_GROUP_SIZE,
                "mode": _mode_for_bits(steps[0]),
            }
            delta = 8 * (
                _tensor_quantized_bytes(
                    shape, new["bits"], new["group_size"], new["mode"]
                )
                - _tensor_quantized_bytes(
                    shape, cur["bits"], cur["group_size"], cur["mode"]
                )
            )
            if delta <= 0 or (total_bits + delta) / total_params > plan.hard_cap_bpw:
                continue
            boost_map[path] = new
            total_bits += delta
            raised = True
    total_bits += _unify_shared_bits(
        head_shapes, config, boost_map, fixed_overrides, base
    )
    head_bits = sorted({boost_map.get(p, base)["bits"] for p, _ in lift})
    logger.info(f"  MTP head planned after the backbone: bits {head_bits}")
    return QuantPlan(
        boost_map=boost_map,
        effective_bpw=total_bits / total_params,
        target_bpw=plan.target_bpw,
        hard_cap_bpw=plan.hard_cap_bpw,
    )


def resolve_output_name(
    model_name: str,
    oq_level: int,
    dtype: str = "bfloat16",
    preserve_mtp: bool = False,
    enhanced: bool = False,
    preserve_ngram_table: bool = False,
    hadamard: bool = False,
) -> str:
    """Generate output model name: strip existing quant suffixes, append oQ tag.

    Appends `-fp16` suffix when dtype is float16. bfloat16 is the default and
    produces no dtype suffix (backwards compatible). When preserve_mtp is True,
    appends `-mtp` so the resulting name reflects that mtp.* tensors and
    config fields were preserved through quantization. `-ngram` marks N-gram
    lookup tables kept at source precision.

    Examples:
        "Qwen3.5-122B-A10B" + 4 + bfloat16 -> "Qwen3.5-122B-A10B-oQ4"
        "Qwen3.5-122B-A10B" + 4 + enhanced -> "Qwen3.5-122B-A10B-oQ4e"
        "Qwen3.5-122B-A10B" + 2.5 + hadamard -> "Qwen3.5-122B-A10B-oQ2.5h"
        "Qwen3.5-122B-A10B" + 4 + float16  -> "Qwen3.5-122B-A10B-oQ4-fp16"
        "Qwen3.5-122B-A10B-oQ6-fp16" + 2 + bfloat16 -> "Qwen3.5-122B-A10B-oQ2"
        "Qwen3.5-27B" + 4 + bfloat16 + preserve_mtp -> "Qwen3.5-27B-oQ4-mtp"
        "DeepSeek-V4.1-Flash" + 4 + enhanced + preserve_ngram_table
            + preserve_mtp -> "DeepSeek-V4.1-Flash-oQ4e-ngram-mtp"
    """
    pattern = re.compile(
        r"-(oQ[\d.]+[eh]?|[0-9]+[_-]?bit|fp\d+|bf\d+|ngram|mtp)$",
        flags=re.IGNORECASE,
    )
    base = model_name
    while True:
        new = pattern.sub("", base)
        if new == base:
            break
        base = new
    level_str = f"{oq_level:g}"
    suffix = f"-oQ{level_str}{'h' if hadamard else ('e' if enhanced else '')}"
    if dtype == "float16":
        suffix += "-fp16"
    if preserve_ngram_table:
        suffix += "-ngram"
    if preserve_mtp:
        suffix += "-mtp"
    return f"{base}{suffix}"


# ── Gemma 4 assistant MTP combine ───────────────────────────────────────

GEMMA4_ASSISTANT_MTP_PREFIX = "language_model.mtp."
GEMMA4_ASSISTANT_MTP_SHARD = "model-mtp.safetensors"
# Assistant model_type released for each Gemma 4 base model_type.
GEMMA4_ASSISTANT_TYPES = {
    "gemma4": "gemma4_assistant",
    "gemma4_unified": "gemma4_unified_assistant",
}
MTPLX_SIDECAR_SHARD = "mtp.safetensors"
MTPLX_RUNTIME_FILE = "mtplx_runtime.json"

# MTPLX forge calibrates the contract per model; oMLX's Lightning MTP
# runtime implements exactly one execution convention, so anything else is
# rejected fail-closed at import time. Missing fields mean the MTPLX
# documented defaults (mtplx.mtp_patch.MTPContract), which is how
# pre-calibration exports (mtplx 0.1.0-preview) ship.
_MTPLX_CONTRACT_DEFAULTS = {
    "base_hidden_variant": "post_norm",
    "hidden_variant": "post_norm",
    "concat_order": "embedding_hidden",
    "mtp_position_mode": "cache",
}

_MTPLX_CONTRACT_ALLOWLIST = {
    "arch_id": ("qwen3-next-mtp",),
    "base_hidden_variant": ("post_norm",),
    "hidden_variant": ("post_norm",),
    "concat_order": ("embedding_hidden",),
    "mtp_position_mode": ("local", "cache"),
}
_MTPLX_DELTA_NORM_ENCODINGS = {"delta", "delta_plus_one", "mlx_delta"}


def validate_gemma4_assistant_pair(base_config: dict, assistant_config: dict) -> None:
    """Validate that a Gemma 4 assistant checkpoint can be merged into a base.

    Raises ValueError with an operator-readable message on any mismatch so
    the combine option fails at task submission, not after a full
    quantization run.
    """
    base_type = base_config.get("model_type")
    expected = GEMMA4_ASSISTANT_TYPES.get(base_type)
    if expected is None:
        raise ValueError(
            "Assistant MTP combine requires a gemma4 base model "
            f"(gemma4 or gemma4_unified), got model_type={base_type!r}"
        )
    if assistant_config.get("model_type") != expected:
        raise ValueError(
            f"Assistant model for a {base_type} base must have model_type "
            f"{expected!r}, got {assistant_config.get('model_type')!r}"
        )
    asst_layers = int(
        (assistant_config.get("text_config") or {}).get("num_hidden_layers", 0) or 0
    )
    if asst_layers <= 0:
        raise ValueError(
            "Assistant model config declares no text_config.num_hidden_layers"
        )
    base_hidden = (base_config.get("text_config") or {}).get("hidden_size")
    backbone_hidden = assistant_config.get("backbone_hidden_size")
    if base_hidden and backbone_hidden and base_hidden != backbone_hidden:
        raise ValueError(
            "Assistant model does not match the base model: "
            f"backbone_hidden_size={backbone_hidden} but the base "
            f"hidden_size={base_hidden}. Use the assistant checkpoint "
            "released for this exact model size."
        )


def combine_gemma4_assistant_mtp(
    output_path: Union[str, Path],
    assistant_path: Union[str, Path],
) -> None:
    """Merge a Gemma 4 assistant checkpoint into a quantized output directory.

    Writes the assistant weights as one extra shard under
    ``language_model.mtp.*`` (kept at their shipped dtype, bf16), merges the
    safetensors index, and embeds the assistant config at
    ``text_config.mtp_assistant_config`` plus ``mtp_num_hidden_layers`` so
    the gemma4 Lightning MTP runtime patch detects and attaches the head at
    load time. The base weights and quantization config are untouched.
    """
    output = Path(output_path)
    assistant = Path(assistant_path)

    with open(output / "config.json") as f:
        config = json.load(f)
    with open(assistant / "config.json") as f:
        assistant_config = json.load(f)
    validate_gemma4_assistant_pair(config, assistant_config)

    # Assistant checkpoints ship as a single file today, but read through
    # the index when present so sharded re-exports keep working.
    index_path = assistant / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
    else:
        shards = sorted(p.name for p in assistant.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"No safetensors found in assistant model: {assistant}")

    weights: dict = {}
    for shard in shards:
        weights.update(mx.load(str(assistant / shard)))
    mtp_weights = {GEMMA4_ASSISTANT_MTP_PREFIX + k: v for k, v in weights.items()}

    mtp_size = _write_mtp_shard_and_merge_index(output, mtp_weights)

    text_config = config.setdefault("text_config", {})
    text_config["mtp_num_hidden_layers"] = int(
        (assistant_config.get("text_config") or {}).get("num_hidden_layers", 0) or 0
    )
    text_config["mtp_assistant_config"] = assistant_config
    _atomic_write_json(output / "config.json", config)

    logger.info(
        "Merged gemma4 assistant MTP head into %s " "(%d tensors, %.2f GB, source=%s)",
        output.name,
        len(mtp_weights),
        mtp_size / 1e9,
        assistant.name,
    )


# ── Native MTP head donor combine (Qwen3.5/3.6) ─────────────────────────


def _atomic_write_json(path: Path, payload: dict) -> None:
    """Atomically replace a JSON file (tmp write + rename)."""
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, prefix=f"{path.name}.tmp.", delete=False
        ) as tmp:
            # Record the name first so a failed dump still cleans up.
            temp_name = tmp.name
            json.dump(payload, tmp, indent=2)
            tmp.flush()
            # Make the data durable before the rename.
            os.fsync(tmp.fileno())
        Path(temp_name).replace(path)
        temp_name = None
    finally:
        if temp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(temp_name)


def _write_mtp_shard_and_merge_index(
    output: Path,
    mtp_weights: dict,
    *,
    write_shard: bool = True,
) -> int:
    """Write mtp weights as one extra shard and merge the safetensors index.

    Shared by the gemma4 assistant combine and native MTP imports (the shard
    was renamed into place already when ``write_shard`` is False). The index
    merge is a no-op when the output has no ``model.safetensors.index.json``.
    Returns the tensor byte size.
    """
    if write_shard:
        mx.save_safetensors(
            str(output / GEMMA4_ASSISTANT_MTP_SHARD),
            mtp_weights,
            metadata={"format": "mlx"},
        )
    mtp_size = sum(v.nbytes for v in mtp_weights.values())

    out_index_path = output / "model.safetensors.index.json"
    if out_index_path.exists():
        with open(out_index_path) as f:
            index = json.load(f)
        weight_map = index.setdefault("weight_map", {})
        for key in mtp_weights:
            weight_map[key] = GEMMA4_ASSISTANT_MTP_SHARD
        metadata = index.get("metadata") or {}
        metadata["total_size"] = int(metadata.get("total_size", 0) or 0) + mtp_size
        index["metadata"] = metadata
        _atomic_write_json(out_index_path, index)
    return mtp_size


def _synthesize_mtp_quant_entries(
    donor_quant: dict,
    mtp_key_shards: dict,
    *,
    recipient_prefix: str,
) -> dict:
    """Build per-layer quant entries for modules with explicit ``.scales``."""
    if not isinstance(donor_quant, dict):
        return {}
    donor_global = {
        k: donor_quant[k] for k in ("group_size", "bits", "mode") if k in donor_quant
    }
    quant_entries: dict = {}
    for key in mtp_key_shards:
        if not key.endswith(".scales"):
            continue
        base = key[: -len(".scales")]
        bare_module = _strip_mtp_key_prefix(base)
        if bare_module is None:
            continue
        candidates = (
            base,
            bare_module,
            "language_model." + bare_module,
            "model." + bare_module,
            "model.language_model." + bare_module,
        )
        spec = None
        for candidate in candidates:
            value = donor_quant.get(candidate)
            if isinstance(value, dict):
                spec = value
                break
        if spec is None:
            if not donor_global:
                raise ValueError(
                    "Donor MTP head is quantized but its config declares no "
                    "global quantization parameters"
                )
            spec = donor_global
        quant_entries[recipient_prefix + bare_module] = dict(spec)
    return quant_entries


def _resolve_mtplx_sidecar(model_path: Path, config: dict) -> Optional[Path]:
    """Resolve the MTPLX side-car weights file, or None.

    Follows MTPLX's own resolution order: the config-declared
    ``mlx_lm_extra_tensors.mtp_file`` first, then the conventional
    locations (``mtplx.artifacts.expected_mtp_file``).
    """
    candidates: list[str] = []
    extra = config.get("mlx_lm_extra_tensors")
    if isinstance(extra, dict) and extra.get("mtp_file"):
        candidates.append(str(extra["mtp_file"]))
    candidates += [
        MTPLX_SIDECAR_SHARD,
        "mtp/weights.safetensors",
        GEMMA4_ASSISTANT_MTP_SHARD,
    ]
    for rel in candidates:
        path = model_path / rel
        if path.is_file():
            return path
    return None


def _validate_mtplx_runtime_contract(model_path: Path, config: dict) -> None:
    """Fail-closed check that the export's contract matches oMLX's runtime.

    The contract comes from ``mtplx_runtime.json`` (Forge always writes it),
    with ``config.json -> mtplx_mtp_contract`` as the base layer and the
    MTPLX documented defaults filling anything omitted.
    """
    runtime_path = model_path / MTPLX_RUNTIME_FILE
    if runtime_path.exists():
        with open(runtime_path) as f:
            runtime = json.load(f)
    elif _is_optiq_mtp_sidecar(config) and _mtp_family_token(config):
        # OptiQ ships the stock Qwen MTP head, which uses the MTPLX defaults,
        # without a runtime contract file.
        runtime = {"arch_id": "qwen3-next-mtp"}
    else:
        raise ValueError(f"Missing required runtime contract: {runtime_path}")

    checks: dict = dict(_MTPLX_CONTRACT_DEFAULTS)
    for layer in (config.get("mtplx_mtp_contract"), runtime.get("mtp_contract")):
        if isinstance(layer, dict):
            checks.update({k: layer[k] for k in _MTPLX_CONTRACT_DEFAULTS if k in layer})
    checks["arch_id"] = runtime.get("arch_id")

    for field, allowed in _MTPLX_CONTRACT_ALLOWLIST.items():
        if checks.get(field) not in allowed:
            raise ValueError(
                f"Unsupported MTPLX contract {field}={checks.get(field)!r}; "
                f"oMLX's MTP runtime supports {' / '.join(allowed)}"
            )


def _is_optiq_mtp_sidecar(config: dict) -> bool:
    return str(config.get("mtp_policy") or "").startswith("optiq")


def _mtplx_head_norms_are_zero_centered(config: dict) -> bool:
    """Whether the side-car head stores raw (zero-centered) RMSNorm gammas.

    MTPLX declares this with a ``delta`` norm encoding (same keys as
    ``mtplx.mtp_patch._mtp_norms_are_delta_encoded``). OptiQ copies the
    Hugging Face head unchanged and does not declare it.
    """
    declared = [config.get("mtplx_mtp_norm_encoding"), config.get("mtp_norm_encoding")]
    mtp_quant = config.get("mtplx_mtp_quantization")
    if isinstance(mtp_quant, dict):
        declared += [
            mtp_quant.get("norm_encoding"),
            mtp_quant.get("norm_weight_encoding"),
        ]
    declared = [str(value).strip().lower() for value in declared if value is not None]
    if declared:
        return any(value in _MTPLX_DELTA_NORM_ENCODINGS for value in declared)
    return _is_optiq_mtp_sidecar(config)


def import_mtplx_sidecar(model_path: Union[str, Path]) -> dict:
    """Import an MTPLX side-car head into the model's checkpoint index.

    Fail-closed on unsupported runtime contracts. Normalizes the side-car
    onto a ``model-mtp.safetensors`` shard (zero-copy rename when the tensor
    keys already match the checkpoint's naming, remapped copy otherwise) so
    the stock mlx-lm/mlx-vlm weight globs and the index-based MTP detection
    see the head with no load-time special casing. mlx_lm only ever opens
    ``model*.safetensors``, which is why pointing the index at the original
    side-car name is not enough. Idempotent: re-running is a no-op.
    """
    output = Path(model_path)
    with open(output / "config.json") as f:
        config = json.load(f)

    sidecar = _resolve_mtplx_sidecar(output, config)
    if sidecar is None:
        raise ValueError(f"No MTPLX side-car weights found in {output}")
    _validate_mtplx_runtime_contract(output, config)

    audit = config.get("mtplx_mtp_payload_audit")
    if isinstance(audit, dict) and not bool(audit.get("passed", True)):
        raise ValueError("mtplx_mtp_payload_audit.passed is false")

    output_keys = _shard_key_map(output)
    recipient_prefix = (
        "language_model."
        if any(k.startswith("language_model.") for k in output_keys)
        else ""
    )

    shift_norms = _mtplx_head_norms_are_zero_centered(config)
    sidecar_weights = mx.load(str(sidecar))
    mtp_weights = {}
    for key, value in sidecar_weights.items():
        bare = _strip_mtp_key_prefix(key)
        if bare is None:
            continue
        if shift_norms and value.ndim == 1 and bare.endswith(_QWEN_MTP_NORM_SUFFIXES):
            value = value + 1.0
        mtp_weights[recipient_prefix + bare] = value
    if not mtp_weights:
        raise ValueError(f"No mtp.* tensors found in side-car: {sidecar}")

    # Idempotency: the index (not the header fallback of _shard_key_map,
    # which would see the not-yet-imported side-car itself) is what the MTP
    # weight detection reads, so it is the import-completed marker.
    index_path = output / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path) as f:
            indexed = json.load(f).get("weight_map") or {}
        if all(key in indexed for key in mtp_weights):
            logger.info("MTPLX side-car already imported into %s", output.name)
            return {"merge_mode": "noop", "mtp_tensors": len(mtp_weights)}

    shard_path = output / GEMMA4_ASSISTANT_MTP_SHARD
    if set(mtp_weights) == set(sidecar_weights) and not shift_norms:
        merge_mode = "rename"
        if sidecar != shard_path:
            sidecar.replace(shard_path)
        mtp_size = _write_mtp_shard_and_merge_index(
            output, mtp_weights, write_shard=False
        )
    else:
        # VLM-shaped checkpoints need the language_model. prefix on disk,
        # and zero-centered heads need the +1 shift. Materialize before
        # touching files: the loaded arrays lazily reference the side-car.
        merge_mode = "remap"
        mx.eval(*mtp_weights.values())
        mtp_size = _write_mtp_shard_and_merge_index(output, mtp_weights)
        if sidecar.parent == output and sidecar != shard_path:
            # Keep the consumed side-car out of mlx-vlm's *.safetensors
            # glob; sub-directory side-cars are invisible to it already.
            sidecar.replace(sidecar.with_name(sidecar.name + ".orig"))

    donor_quant = (
        config.get("mtplx_mtp_quantization") or config.get("quantization") or {}
    )
    quant_entries = _synthesize_mtp_quant_entries(
        donor_quant,
        {k: GEMMA4_ASSISTANT_MTP_SHARD for k in sidecar_weights},
        recipient_prefix=recipient_prefix,
    )
    if quant_entries:
        for section in ("quantization", "quantization_config"):
            section_cfg = config.get(section)
            if isinstance(section_cfg, dict):
                section_cfg.update(quant_entries)

    scope = _mtp_text_scope(config)
    scope["mtp_num_hidden_layers"] = max(_mtp_declared_layers(config), 1)
    _atomic_write_json(output / "config.json", config)

    logger.info(
        "Imported MTPLX side-car into %s (%s, %d tensors, %.2f GB)",
        output.name,
        merge_mode,
        len(mtp_weights),
        mtp_size / 1e9,
    )
    return {"merge_mode": merge_mode, "mtp_tensors": len(mtp_weights)}


def _file_sha256(path: Path) -> str:
    """Chunked sha256 of a file (tokenizer.json can be tens of MB)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mtp_family_token(config: dict) -> Optional[str]:
    """Qwen family token ("qwen3_5" / "qwen3_6") for a config, else None."""
    model_type = config.get("model_type") or (config.get("text_config") or {}).get(
        "model_type"
    )
    if not isinstance(model_type, str):
        return None
    for token in ("qwen3_6", "qwen3_5"):
        if model_type.startswith(token):
            return token
    return None


def _mtp_text_scope(config: dict) -> dict:
    """The dict holding the text-model geometry (text_config for VLM wrappers)."""
    text_config = config.get("text_config")
    if isinstance(text_config, dict) and "num_hidden_layers" in text_config:
        return text_config
    return config


_MTP_GEOMETRY_FIELDS = (
    "vocab_size",
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "intermediate_size",
    "num_experts",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
    "rms_norm_eps",
    "rope_theta",
)


def _mtp_geometry(config: dict) -> dict:
    """Geometry fields the MTP head build depends on (absent fields kept as
    None so a dense donor cannot pair with a MoE recipient and vice versa)."""
    scope = _mtp_text_scope(config)
    geometry = {field: scope.get(field) for field in _MTP_GEOMETRY_FIELDS}
    if geometry["rope_theta"] is None:
        # VLM-wrapper configs nest it at text_config.rope_parameters.rope_theta.
        rope_params = scope.get("rope_parameters")
        if isinstance(rope_params, dict):
            geometry["rope_theta"] = rope_params.get("rope_theta")
    return geometry


def _mtp_declared_layers(config: dict) -> int:
    """Declared mtp_num_hidden_layers (top level or text_config)."""
    top = int(config.get("mtp_num_hidden_layers", 0) or 0)
    text = int((config.get("text_config") or {}).get("mtp_num_hidden_layers", 0) or 0)
    return max(top, text)


def _shard_key_map(model_dir: Path) -> dict:
    """Map tensor key -> shard filename without loading tensor data.

    Index-first; falls back to reading only the safetensors JSON headers.
    """
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path) as f:
            return dict(json.load(f).get("weight_map") or {})
    key_map: dict = {}
    for shard in sorted(model_dir.glob("*.safetensors")):
        with open(shard, "rb") as f:
            header_len = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(header_len))
        for key in header:
            if key != "__metadata__":
                key_map[key] = shard.name
    return key_map


# Qwen3-Next RMSNorm gammas inside the MTP head. Raw-HF stores them
# zero-centered; the MLX runtime expects the +1 form.
_QWEN_MTP_NORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    ".pre_fc_norm_hidden.weight",
    ".pre_fc_norm_embedding.weight",
    "mtp.norm.weight",
)


def _checkpoint_has_unsanitized_conv1d(model_dir: Path, key_map: dict) -> bool:
    """True when a backbone conv1d tensor still has the raw-HF layout.

    Reads only the safetensors header of one shard. Mirrors the raw-HF
    discriminator the Qwen3.5 sanitizers use, so a donor head gets the
    same norm treatment it would get when loaded directly.
    """
    conv_key = next(
        (k for k in key_map if "conv1d.weight" in k and "mtp." not in k), None
    )
    if conv_key is None:
        return False
    with open(model_dir / key_map[conv_key], "rb") as f:
        header_len = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(header_len))
    shape = header.get(conv_key, {}).get("shape") or ()
    return bool(shape) and shape[-1] != 1


def _strip_mtp_key_prefix(key: str) -> Optional[str]:
    """Normalize an mtp tensor key to its bare ``mtp.<rest>`` form."""
    from omlx.utils.model_loading import _MTP_WEIGHT_PREFIXES

    for prefix in _MTP_WEIGHT_PREFIXES:
        if key.startswith(prefix):
            return "mtp." + key[len(prefix) :]
    return None


def validate_mtp_donor_pair(
    recipient_path: Union[str, Path],
    donor_path: Union[str, Path],
) -> None:
    """Validate that a native MTP head can be grafted donor -> recipient.

    The qwen MTP head has no embedding of its own: it reuses the
    recipient's embed_tokens/lm_head and its decoder layer is built from
    the recipient's config, so the tokenizer bytes and every geometry
    field must match exactly (realistic pairing: a fine-tune without a
    head + its base model). Raises ValueError with an operator-readable
    message so the combine fails at task submission, not after a full
    quantization run.
    """
    from omlx.utils.model_loading import _checkpoint_has_mtp_weights

    recipient = Path(recipient_path)
    donor = Path(donor_path)
    with open(recipient / "config.json") as f:
        recipient_config = json.load(f)
    with open(donor / "config.json") as f:
        donor_config = json.load(f)

    recipient_family = _mtp_family_token(recipient_config)
    if recipient_family is None:
        raise ValueError(
            "MTP head combine supports Qwen3.5/Qwen3.6 recipients, got "
            f"model_type={recipient_config.get('model_type')!r}"
        )
    donor_family = _mtp_family_token(donor_config)
    if donor_family != recipient_family:
        raise ValueError(
            "Donor model family "
            f"({donor_family or donor_config.get('model_type')!r}) does not "
            f"match the recipient ({recipient_family})"
        )
    if _mtp_declared_layers(donor_config) <= 0 or not _checkpoint_has_mtp_weights(
        donor
    ):
        raise ValueError(
            "Donor model has no MTP head (mtp_num_hidden_layers missing or "
            "mtp.* weights stripped)"
        )
    donor_geometry = _mtp_geometry(donor_config)
    recipient_geometry = _mtp_geometry(recipient_config)
    for field in _MTP_GEOMETRY_FIELDS:
        if donor_geometry[field] != recipient_geometry[field]:
            raise ValueError(
                f"Donor/recipient geometry mismatch: {field} "
                f"{donor_geometry[field]} != {recipient_geometry[field]}"
            )
    for tok_path in (recipient / "tokenizer.json", donor / "tokenizer.json"):
        if not tok_path.exists():
            raise ValueError(
                "Cannot verify tokenizer identity: tokenizer.json missing "
                f"in {tok_path.parent}"
            )
    if _file_sha256(recipient / "tokenizer.json") != _file_sha256(
        donor / "tokenizer.json"
    ):
        raise ValueError(
            "Donor and recipient tokenizers differ; the MTP head reuses the "
            "recipient's embedding and lm_head, so tokenizers must be "
            "byte-identical"
        )


def combine_mtp_donor(
    output_path: Union[str, Path],
    donor_path: Union[str, Path],
) -> None:
    """Graft a native Qwen3.5/3.6 MTP head from a donor checkpoint.

    Donor mtp.* tensors are written as one extra shard at their shipped
    dtype: bf16 heads stay bf16 and pre-quantized heads pass through
    packed, with explicit per-layer entries synthesized into the output's
    quantization config (the donor's global bits may differ from the
    recipient's). Head RMSNorm gammas follow the same rule as model
    loading: a raw-HF donor (unsanitized conv1d layout) gets +1 on every
    zero-centered gamma, an MLX-format donor is copied as stored.
    """
    output = Path(output_path)
    donor = Path(donor_path)

    validate_mtp_donor_pair(output, donor)

    with open(output / "config.json") as f:
        config = json.load(f)
    with open(donor / "config.json") as f:
        donor_config = json.load(f)

    donor_key_map = _shard_key_map(donor)
    mtp_key_shards = {
        key: shard
        for key, shard in donor_key_map.items()
        if _strip_mtp_key_prefix(key) is not None
    }
    if not mtp_key_shards:
        raise ValueError(f"No mtp.* tensors found in donor model: {donor}")

    output_keys = _shard_key_map(output)
    recipient_prefix = (
        "language_model."
        if any(k.startswith("language_model.") for k in output_keys)
        else ""
    )

    # Load only the donor shards that contain mtp keys, one shard at a
    # time, dropping non-mtp tensors immediately (peak memory = 1 shard).
    donor_is_raw_hf = _checkpoint_has_unsanitized_conv1d(donor, donor_key_map)
    mtp_weights: dict = {}
    for shard in sorted(set(mtp_key_shards.values())):
        shard_weights = mx.load(str(donor / shard))
        for key, value in shard_weights.items():
            bare = _strip_mtp_key_prefix(key)
            if bare is None:
                continue
            if (
                donor_is_raw_hf
                and value.ndim == 1
                and bare.endswith(_QWEN_MTP_NORM_SUFFIXES)
            ):
                value = value + 1.0
            mtp_weights[recipient_prefix + bare] = value
        del shard_weights

    mtp_size = _write_mtp_shard_and_merge_index(output, mtp_weights)

    # Pre-quantized donor: every module shipping a .scales sibling needs an
    # explicit per-layer entry under the recipient's key naming, otherwise
    # mlx-lm's class_predicate applies the recipient's *global* bits to the
    # donor-packed arrays and the strict load fails on shape mismatch.
    donor_quant = donor_config.get("quantization") or {}
    quant_entries = _synthesize_mtp_quant_entries(
        donor_quant,
        mtp_key_shards,
        recipient_prefix=recipient_prefix,
    )

    if quant_entries:
        for section in ("quantization", "quantization_config"):
            section_cfg = config.get(section)
            if isinstance(section_cfg, dict):
                section_cfg.update(quant_entries)

    # The combine runs after _normalize_mtp_in_config zeroed the gate;
    # re-declare it where the recipient keeps its num_hidden_layers.
    scope = _mtp_text_scope(config)
    scope["mtp_num_hidden_layers"] = _mtp_declared_layers(donor_config)
    _atomic_write_json(output / "config.json", config)

    logger.info(
        "Grafted donor MTP head into %s (%d tensors, %.2f GB, source=%s)",
        output.name,
        len(mtp_weights),
        mtp_size / 1e9,
        donor.name,
    )


def combine_mtp_into_output(
    output_path: Union[str, Path],
    donor_path: Union[str, Path],
) -> None:
    """Merge an MTP head into a quantized output, routed on donor type."""
    donor = Path(donor_path)
    with open(donor / "config.json") as f:
        donor_config = json.load(f)
    if donor_config.get("model_type") in GEMMA4_ASSISTANT_TYPES.values():
        combine_gemma4_assistant_mtp(output_path, donor_path)
    else:
        combine_mtp_donor(output_path, donor_path)


# ── Auto-discovery streaming sanitizer ──────────────────────────────────


class _TrackedTensor:
    """Fake tensor proxy that records shape, dtype, lineage, and transforms
    applied during a sanitize() dry run. Holds no GPU data."""

    __slots__ = (
        "shape",
        "ndim",
        "dtype",
        "sources",
        "transform",
        "axis",
        "recipe",
        "expr",
    )

    def __init__(
        self,
        shape,
        dtype,
        sources=None,
        transform="passthrough",
        axis=None,
        recipe=None,
        expr=None,
    ):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.sources = sources or []
        self.transform = transform
        self.axis = axis
        self.recipe = list(recipe or [])
        if expr is None and transform == "passthrough" and len(self.sources) == 1:
            expr = ("source", self.sources[0])
        self.expr = expr

    def _clone(self, shape=None, dtype=None, transform=None):
        if self.transform == "nested_unreplayable":
            return self._unreplayable(shape=shape, dtype=dtype)
        new_transform = transform if transform is not None else self.transform
        return _TrackedTensor(
            shape if shape is not None else self.shape,
            dtype if dtype is not None else self.dtype,
            list(self.sources),
            new_transform,
            recipe=list(self.recipe),
            expr=self.expr if new_transform == self.transform else None,
        )

    def _unreplayable(self, shape=None, dtype=None, extra_sources=()):
        """A tensor whose lineage the replay engine cannot reproduce.

        Sticky by construction: it carries no recipe and no expr, and
        :meth:`_clone` / :meth:`_with_recipe` funnel back here, so a later
        replayable op cannot launder the plan into looking sound. Discovery
        then rejects it and the caller falls back to eager sanitize.
        """
        sources = list(self.sources)
        sources.extend(s for s in extra_sources if s not in sources)
        return _TrackedTensor(
            shape if shape is not None else self.shape,
            dtype if dtype is not None else self.dtype,
            sources,
            "nested_unreplayable",
        )

    def _binary(self, other, transform):
        """Record an elementwise op against ``other``.

        When ``other`` is another tracked tensor the result depends on two
        live sources, which the replay engine cannot express: it applies a
        list of single-source unary ops. Recording only this side would
        silently drop the operand -- a scale multiply would vanish and the
        plan would ship unscaled weights -- so poison instead.
        """
        if isinstance(other, _TrackedTensor):
            return self._unreplayable(extra_sources=other.sources)
        if transform == "mul":
            # A scalar factor replays as a recipe op (e.g. an NVFP4 tensor
            # scale turned into its amax). Anything else stays unreplayable.
            if isinstance(other, (int, float)) and self.as_expr() is not None:
                return self._with_recipe(self.shape, "mul", ("mul", float(other)))
            return self._unreplayable()
        return self._clone(transform=transform)

    def __add__(self, other):
        return self._binary(other, "add")

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        return self._binary(other, "sub")

    def __mul__(self, other):
        return self._binary(other, "mul")

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        return self._binary(other, "div")

    @staticmethod
    def _slice_length(dim, sl):
        start, stop, step = sl.indices(dim)
        return len(range(start, stop, step))

    @staticmethod
    def _detect_half_split(dim, sl):
        start, stop, step = sl.indices(dim)
        if step != 1 or dim <= 0 or dim % 2 != 0:
            return None
        length = len(range(start, stop, step))
        if length != dim // 2:
            return None
        if start == 0:
            return 0
        if start == dim // 2:
            return 1
        return None

    @staticmethod
    def _expand_index(idx, rank):
        if not isinstance(idx, tuple):
            return idx
        if Ellipsis not in idx:
            return idx
        explicit = sum(1 for p in idx if p is not Ellipsis and p is not None)
        pad = max(0, rank - explicit)
        expanded: list = []
        seen = False
        for part in idx:
            if part is Ellipsis:
                if seen:
                    raise ValueError("only one Ellipsis allowed in index")
                seen = True
                expanded.extend([slice(None)] * pad)
            else:
                expanded.append(part)
        return tuple(expanded)

    def _with_recipe(self, shape, transform, op, axis=None):
        if self.transform == "nested_unreplayable":
            return self._unreplayable(shape=shape)
        expr = self.as_expr()
        if expr is not None:
            expr = self._wrap_expr_op(expr, op)
        return _TrackedTensor(
            shape,
            self.dtype,
            list(self.sources),
            transform,
            axis=axis,
            recipe=list(self.recipe) + [op],
            expr=expr,
        )

    @staticmethod
    def _wrap_expr_op(expr, op):
        kind = op[0]
        if kind == "reshape":
            return ("reshape", op[1], expr)
        if kind == "slice":
            return ("slice", op[1], expr)
        if kind == "transpose":
            return ("transpose", op[1], expr)
        if kind == "moveaxis":
            return ("moveaxis", op[1], op[2], expr)
        if kind == "astype":
            return ("astype", op[1], expr)
        if kind == "expand_dims":
            return ("expand_dims", op[1], expr)
        if kind == "mul":
            return ("mul", op[1], expr)
        return None

    def as_expr(self):
        if self.expr is not None:
            return self.expr
        if self.recipe and len(self.sources) == 1:
            expr = ("source", self.sources[0])
            for op in self.recipe:
                expr = self._wrap_expr_op(expr, op)
                if expr is None:
                    return None
            return expr
        if self.transform == "passthrough" and len(self.sources) == 1:
            return ("source", self.sources[0])
        if self.transform == "stack":
            axis = self.axis if self.axis is not None else 0
            return ("stack", axis, [("source", src) for src in self.sources])
        if self.transform == "concatenate":
            axis = self.axis if self.axis is not None else 0
            return ("concatenate", axis, [("source", src) for src in self.sources])
        return None

    @staticmethod
    def _normalize_expand_axes(axis, ndim):
        axes = (axis,) if isinstance(axis, int) else tuple(axis)
        out_ndim = ndim + len(axes)
        normalized = []
        for ax in axes:
            ax = ax + out_ndim if ax < 0 else ax
            if ax < 0 or ax >= out_ndim:
                raise ValueError(f"axis {ax} is out of bounds for expand_dims")
            normalized.append(ax)
        if len(set(normalized)) != len(normalized):
            raise ValueError("repeated axis in expand_dims")
        return tuple(sorted(normalized))

    def expand_dims(self, axis):
        axes = self._normalize_expand_axes(axis, self.ndim)
        axis_set = set(axes)
        src_i = 0
        new_shape = []
        for i in range(self.ndim + len(axes)):
            if i in axis_set:
                new_shape.append(1)
            else:
                new_shape.append(self.shape[src_i])
                src_i += 1
        stored_axis = axes[0] if len(axes) == 1 else axes
        return self._with_recipe(
            tuple(new_shape),
            "expand_dims",
            ("expand_dims", axes),
            axis=stored_axis,
        )

    def __getitem__(self, idx):
        new_shape = list(self.shape)
        idx = self._expand_index(idx, len(new_shape))
        if isinstance(idx, tuple):
            result_shape = []
            axis = 0
            split_info = None
            for part in idx:
                if part is None:
                    result_shape.append(1)
                elif isinstance(part, slice):
                    if axis < len(new_shape):
                        dim = new_shape[axis]
                        length = self._slice_length(dim, part)
                        result_shape.append(length)
                        half = self._detect_half_split(dim, part)
                        if half is not None:
                            split_info = (axis, half, 2)
                        axis += 1
                    else:
                        result_shape.append(1)
                else:
                    if axis < len(new_shape):
                        axis += 1
            while axis < len(new_shape):
                result_shape.append(new_shape[axis])
                axis += 1
            if split_info is not None and self.as_expr() is None:
                return self._unreplayable(shape=result_shape)
            if split_info is not None:
                ax, idx_n, total = split_info
                return _TrackedTensor(
                    result_shape,
                    self.dtype,
                    list(self.sources),
                    f"split_{idx_n}_{total}",
                    axis=ax,
                    recipe=list(self.recipe) + [("slice", idx)],
                )
            return self._with_recipe(result_shape, "slice", ("slice", idx))
        if isinstance(idx, slice):
            dim = new_shape[0] if new_shape else 0
            length = self._slice_length(dim, idx) if dim > 0 else 0
            half = self._detect_half_split(dim, idx) if dim > 0 else None
            if half is not None and self.as_expr() is None:
                return self._unreplayable(shape=[length] + new_shape[1:])
            if half is not None:
                return _TrackedTensor(
                    [length] + new_shape[1:],
                    self.dtype,
                    list(self.sources),
                    f"split_{half}_2",
                    axis=0,
                    recipe=list(self.recipe) + [("slice", idx)],
                )
            result = list(new_shape)
            if result:
                result[0] = length
            return self._with_recipe(result, "slice", ("slice", idx))
        # int or other
        if new_shape:
            return self._with_recipe(new_shape[1:], "slice", ("slice", idx))
        return self._with_recipe(self.shape, "slice", ("slice", idx))

    def reshape(self, *new_shape):
        if len(new_shape) == 1 and isinstance(new_shape[0], (tuple, list)):
            new_shape = tuple(new_shape[0])
        # Resolve any -1 using total element count
        total = 1
        for d in self.shape:
            total *= d
        resolved = []
        unknown_idx = -1
        known_prod = 1
        for i, d in enumerate(new_shape):
            if d == -1:
                unknown_idx = i
                resolved.append(-1)
            else:
                resolved.append(d)
                known_prod *= d
        if unknown_idx >= 0 and known_prod > 0:
            resolved[unknown_idx] = total // known_prod
        shape = tuple(resolved)
        if self.transform == "nested_unreplayable":
            return self._unreplayable(shape=shape)
        return _TrackedTensor(
            shape,
            self.dtype,
            list(self.sources),
            "reshape",
            recipe=list(self.recipe) + [("reshape", shape)],
        )

    def squeeze(self, axis=None):
        # Recorded as the equivalent reshape, which replay already supports.
        if axis is None:
            axes = {i for i, d in enumerate(self.shape) if d == 1}
        else:
            axes = (axis,) if isinstance(axis, int) else axis
            axes = {a % self.ndim for a in axes}
            if any(self.shape[a] != 1 for a in axes):
                raise ValueError("cannot squeeze an axis whose size is not 1")
        shape = tuple(d for i, d in enumerate(self.shape) if i not in axes)
        return self.reshape(shape)

    def astype(self, dtype):
        if self.transform == "nested_unreplayable":
            return self._unreplayable(dtype=dtype)
        return _TrackedTensor(
            self.shape,
            dtype,
            list(self.sources),
            "astype",
            recipe=list(self.recipe) + [("astype", dtype)],
        )

    def moveaxis(self, src_ax, dst_ax):
        src_ax = src_ax % self.ndim if src_ax < 0 else src_ax
        dst_ax = dst_ax % self.ndim if dst_ax < 0 else dst_ax
        dims = list(range(self.ndim))
        dims.insert(dst_ax, dims.pop(src_ax))
        new_shape = tuple(self.shape[d] for d in dims)
        if self.transform == "nested_unreplayable":
            return self._unreplayable(shape=new_shape)
        op = ("moveaxis", src_ax, dst_ax)
        if len(self.sources) > 1:
            expr = self.as_expr()
            expr = self._wrap_expr_op(expr, op) if expr is not None else None
            if expr is None:
                return self._unreplayable(shape=new_shape)
            return _TrackedTensor(
                new_shape,
                self.dtype,
                list(self.sources),
                "expr",
                expr=expr,
            )
        return _TrackedTensor(
            new_shape,
            self.dtype,
            list(self.sources),
            f"moveaxis_{src_ax}_{dst_ax}",
            recipe=list(self.recipe) + [op],
        )

    def transpose(self, *axes):
        if not axes:
            axes_list = list(reversed(range(self.ndim)))
        elif len(axes) == 1 and isinstance(axes[0], (list, tuple)):
            axes_list = list(axes[0])
        else:
            axes_list = list(axes)
        axes_list = [a % self.ndim if a < 0 else a for a in axes_list]
        new_shape = tuple(self.shape[a] for a in axes_list)
        if self.transform == "nested_unreplayable" or self.as_expr() is None:
            return self._unreplayable(shape=new_shape)
        return _TrackedTensor(
            new_shape,
            self.dtype,
            list(self.sources),
            "transpose_" + "_".join(str(a) for a in axes_list),
            recipe=list(self.recipe) + [("transpose", tuple(axes_list))],
        )

    def swapaxes(self, axis1, axis2):
        axes_list = list(range(self.ndim))
        axis1 = axis1 % self.ndim if axis1 < 0 else axis1
        axis2 = axis2 % self.ndim if axis2 < 0 else axis2
        axes_list[axis1], axes_list[axis2] = axes_list[axis2], axes_list[axis1]
        return self.transpose(axes_list)

    @property
    def T(self):
        return self.transpose()

    @property
    def size(self):
        r = 1
        for d in self.shape:
            r *= d
        return r


_FP8_WEIGHT_DTYPES = frozenset(("F8_E4M3", "F8_E5M2", "I8"))


def _block_dequant_fp8(weight_raw, scale_raw, w_dtype, s_dtype):
    """Block-scaled dequant of a single FP8/I8 weight+scale pair to BF16."""
    if weight_raw.ndim == 3 and scale_raw.ndim == 3:
        # Fused expert stacks (Hy4-flash experts.gate_up_proj) carry one scale
        # grid per expert; dequantize one expert at a time.
        return mx.stack(
            [
                _block_dequant_fp8(weight_raw[e], scale_raw[e], w_dtype, s_dtype)
                for e in range(weight_raw.shape[0])
            ]
        )
    # MXFP8 checkpoints (e.g. MiniMax-M3) save the e8m0 shared exponents
    # with safetensors dtype U8: fp8 weight, one scale byte per 32 columns.
    # Those bytes are exponents, not linear scales. Float-typed scales
    # (DeepSeek block-128 weight_scale_inv) stay linear.
    e8m0 = s_dtype == "F8_E8M0" or (
        s_dtype in ("U8", "UINT8")
        and w_dtype in ("F8_E4M3", "F8_E5M2")
        and scale_raw.ndim == 2
        and weight_raw.shape[-1] == scale_raw.shape[-1] * 32
    )
    if e8m0:
        scale = mx.power(mx.array(2.0), scale_raw.astype(mx.float32) - 127.0)
    else:
        scale = scale_raw

    if w_dtype in ("F8_E4M3", "F8_E5M2"):
        weight = mx.from_fp8(weight_raw, dtype=mx.bfloat16)
    else:
        weight = weight_raw.astype(mx.bfloat16)

    m, n = weight.shape
    sm, sn = scale.shape
    if sm == 0 or sn == 0:
        raise ValueError(f"degenerate scale shape {scale.shape}")

    def _infer_block(dim: int, blocks: int) -> int | None:
        if dim % blocks == 0:
            return dim // blocks
        for block in (128, 64, 32, 256, 16, 8):
            if (dim + block - 1) // block == blocks:
                return block
        return None

    bs_row = _infer_block(m, sm)
    bs_col = _infer_block(n, sn)
    if bs_row is None or bs_col is None:
        raise ValueError(
            f"weight shape ({m},{n}) not divisible by scale shape ({sm},{sn})"
        )

    if bs_row > 1:
        target_m = sm * bs_row
        target_n = sn * bs_col
        pad_bottom = max(0, target_m - m)
        pad_side = max(0, target_n - n)
        if pad_bottom or pad_side:
            weight = mx.pad(weight, ((0, pad_bottom), (0, pad_side)))
        weight = weight.reshape(sm, bs_row, sn, bs_col)
        weight = (weight * scale[:, None, :, None]).reshape(
            m + pad_bottom, n + pad_side
        )
        if pad_bottom or pad_side:
            weight = weight[:m, :n]
    else:
        weight = weight.reshape(m, sn, bs_col)
        weight = (weight * scale[:, :, None]).reshape(m, n)

    weight = weight.astype(mx.bfloat16)
    mx.eval(weight)
    return weight


# Discovery swaps mlx.core functions process-wide. Serialize it so an
# overlapping run cannot save another run's stand-ins as the originals.
_SANITIZE_DISCOVERY_LOCK = threading.RLock()


def _discover_sanitize_plan(sanitize_fn, lazy_index):
    """Run sanitize on _TrackedTensors to discover the key mapping and
    transforms without materializing any real data.

    Returns a dict: output_key -> {sources, transform, shape, axis}
    or None if discovery fails.
    """
    with _SANITIZE_DISCOVERY_LOCK:
        return _discover_sanitize_plan_locked(sanitize_fn, lazy_index)


def _discover_sanitize_plan_locked(sanitize_fn, lazy_index):
    import mlx.core as mx

    # Build tracked dict mirroring the lazy index (logical view hides scale
    # keys and reports FP8 weights as BF16 so sanitize won't call from_fp8)
    tracked = {}
    initial_meta = {}
    if hasattr(lazy_index, "logical_metadata"):
        logical = lazy_index.logical_metadata()
        for k, (shape, dtype) in logical.items():
            tracked[k] = _TrackedTensor(shape, dtype, sources=[k])
            initial_meta[k] = (tuple(shape), dtype)
    else:
        for k in lazy_index._index:
            meta = lazy_index._index[k]
            shape, dtype = meta[4], meta[5]
            tracked[k] = _TrackedTensor(shape, dtype, sources=[k])
            initial_meta[k] = (tuple(shape), dtype)

    # Monkey-patch mx ops to work on tracked tensors
    _orig = {
        "stack": mx.stack,
        "concatenate": mx.concatenate,
        "split": mx.split,
        "eval": mx.eval,
        "clear_cache": mx.clear_cache,
        "synchronize": mx.synchronize,
        "moveaxis": mx.moveaxis,
        "transpose": mx.transpose,
        "swapaxes": getattr(mx, "swapaxes", None),
        "expand_dims": mx.expand_dims,
        "contiguous": getattr(mx, "contiguous", None),
        "from_fp8": getattr(mx, "from_fp8", None),
        "pad": getattr(mx, "pad", None),
        "issubdtype": mx.issubdtype,
    }

    def _is_plain_source(tensor):
        return (
            isinstance(tensor, _TrackedTensor)
            and tensor.transform == "passthrough"
            and not tensor.recipe
            and len(tensor.sources) == 1
        )

    def _fake_stack(tensors, axis=0):
        if tensors and isinstance(tensors[0], _TrackedTensor):
            n = len(tensors)
            base = list(tensors[0].shape)
            axis = axis + len(base) + 1 if axis < 0 else axis
            new_shape = base[:axis] + [n] + base[axis:]
            all_src = []
            for t in tensors:
                all_src.extend(t.sources)
            if not all(_is_plain_source(t) for t in tensors):
                exprs = [t.as_expr() for t in tensors]
                if any(expr is None for expr in exprs):
                    return _TrackedTensor(
                        new_shape,
                        tensors[0].dtype,
                        all_src,
                        "nested_unreplayable",
                    )
                return _TrackedTensor(
                    new_shape,
                    tensors[0].dtype,
                    all_src,
                    "expr",
                    axis=axis,
                    expr=("stack", axis, exprs),
                )
            return _TrackedTensor(
                new_shape, tensors[0].dtype, all_src, "stack", axis=axis
            )
        return _orig["stack"](tensors, axis=axis)

    def _fake_concatenate(tensors, axis=0):
        if tensors and isinstance(tensors[0], _TrackedTensor):
            all_src = []
            for t in tensors:
                all_src.extend(t.sources)
            base = list(tensors[0].shape)
            axis = axis + len(base) if axis < 0 else axis
            base[axis] = sum(t.shape[axis] for t in tensors)
            if not all(_is_plain_source(t) for t in tensors):
                exprs = [t.as_expr() for t in tensors]
                if any(expr is None for expr in exprs):
                    return _TrackedTensor(
                        base,
                        tensors[0].dtype,
                        all_src,
                        "nested_unreplayable",
                    )
                return _TrackedTensor(
                    base,
                    tensors[0].dtype,
                    all_src,
                    "expr",
                    axis=axis,
                    expr=("concatenate", axis, exprs),
                )
            return _TrackedTensor(
                base, tensors[0].dtype, all_src, "concatenate", axis=axis
            )
        return _orig["concatenate"](tensors, axis=axis)

    def _fake_split(tensor, indices_or_sections, axis=0):
        if isinstance(tensor, _TrackedTensor):
            if isinstance(indices_or_sections, int):
                n = indices_or_sections
                sz = tensor.shape[axis] // n
                parts = []
                for i in range(n):
                    sh = list(tensor.shape)
                    sh[axis] = sz
                    if tensor.transform == "nested_unreplayable":
                        parts.append(tensor._unreplayable(shape=sh))
                        continue
                    parts.append(
                        _TrackedTensor(
                            sh,
                            tensor.dtype,
                            list(tensor.sources),
                            f"split_{i}_{n}",
                            axis=axis,
                        )
                    )
                return parts
            axis %= tensor.ndim
            bounds = [0, *indices_or_sections, tensor.shape[axis]]
            return [
                tensor[(slice(None),) * axis + (slice(start, stop),)]
                for start, stop in zip(bounds, bounds[1:])
            ]
        return _orig["split"](tensor, indices_or_sections, axis=axis)

    def _fake_moveaxis(tensor, src_ax, dst_ax):
        if isinstance(tensor, _TrackedTensor):
            return tensor.moveaxis(src_ax, dst_ax)
        return _orig["moveaxis"](tensor, src_ax, dst_ax)

    def _fake_transpose(tensor, axes=None):
        if isinstance(tensor, _TrackedTensor):
            if axes is None:
                axes = list(reversed(range(tensor.ndim)))
            return tensor.transpose(tuple(axes))
        return _orig["transpose"](tensor, axes=axes)

    def _fake_swapaxes(tensor, axis1, axis2):
        if isinstance(tensor, _TrackedTensor):
            return tensor.swapaxes(axis1, axis2)
        return _orig["swapaxes"](tensor, axis1, axis2)

    def _fake_expand_dims(tensor, axis, **kwargs):
        if isinstance(tensor, _TrackedTensor):
            return tensor.expand_dims(axis)
        return _orig["expand_dims"](tensor, axis=axis, **kwargs)

    def _fake_contiguous(tensor, *args, **kwargs):
        if isinstance(tensor, _TrackedTensor):
            return tensor
        return _orig["contiguous"](tensor, *args, **kwargs)

    def _noop(*a, **kw):
        pass

    def _fake_issubdtype(dtype, category):
        if isinstance(dtype, str):
            dtype = {
                "BF16": mx.bfloat16,
                "F16": mx.float16,
                "F32": mx.float32,
                "F64": mx.float32,
                "F8_E4M3": mx.float16,
                "F8_E5M2": mx.float16,
                "F8_E8M0": mx.uint8,
                "I8": mx.int8,
                "I16": mx.int16,
                "I32": mx.int32,
                "I64": mx.int64,
                "U8": mx.uint8,
                "U16": mx.uint16,
                "U32": mx.uint32,
                "U64": mx.uint64,
                "BOOL": mx.bool_,
            }.get(dtype.upper(), dtype)
        return _orig["issubdtype"](dtype, category)

    mx.stack = _fake_stack
    mx.concatenate = _fake_concatenate
    mx.split = _fake_split
    mx.eval = _noop
    mx.clear_cache = _noop
    mx.synchronize = _noop
    mx.moveaxis = _fake_moveaxis
    mx.transpose = _fake_transpose
    mx.expand_dims = _fake_expand_dims
    mx.issubdtype = _fake_issubdtype
    if _orig["swapaxes"] is not None:
        mx.swapaxes = _fake_swapaxes
    if _orig["contiguous"] is not None:
        mx.contiguous = _fake_contiguous

    def _fake_from_fp8(x, dtype=None, **kw):
        if isinstance(x, _TrackedTensor):
            # No replay op decodes fp8, and constructing a fresh tracked
            # tensor here would reset the accumulated recipe, so anything
            # recorded before this point would silently vanish.
            return x._unreplayable(dtype=dtype or x.dtype)
        return _orig["from_fp8"](x, dtype=dtype, **kw) if _orig["from_fp8"] else x

    def _fake_pad(x, pad_width, **kw):
        if isinstance(x, _TrackedTensor):
            new_shape = []
            for i, d in enumerate(x.shape):
                if i < len(pad_width):
                    lo, hi = (
                        pad_width[i]
                        if isinstance(pad_width[i], (tuple, list))
                        else (pad_width[i], pad_width[i])
                    )
                    new_shape.append(d + lo + hi)
                else:
                    new_shape.append(d)
            # Same reasoning as _fake_from_fp8: no replay op pads, and a
            # fresh tensor here would drop the recipe recorded so far.
            return x._unreplayable(shape=new_shape)
        return _orig["pad"](x, pad_width, **kw) if _orig["pad"] else x

    if _orig["from_fp8"] is not None:
        mx.from_fp8 = _fake_from_fp8
    if _orig["pad"] is not None:
        mx.pad = _fake_pad

    try:
        result = sanitize_fn(tracked)
    finally:
        for name, fn in _orig.items():
            if fn is not None:
                setattr(mx, name, fn)

    # Extract plan
    _REPLAYABLE_PREFIXES = (
        "passthrough",
        "literal",
        "stack",
        "concatenate",
        "add",
        "transpose_",
        "moveaxis_",
        "split_",
        "slice",
        "reshape",
        "astype",
        "expand_dims",
        "mul",
        "expr",
    )
    plan = {}
    for k, v in result.items():
        if isinstance(v, _TrackedTensor):
            t = v.transform
            if not any(t == p or t.startswith(p) for p in _REPLAYABLE_PREFIXES):
                raise ValueError(
                    f"non-replayable transform {t!r} for {k!r} — "
                    "falling back to eager sanitize"
                )
            plan[k] = {
                "sources": v.sources,
                "transform": t,
                "shape": v.shape,
                "axis": v.axis,
                "recipe": list(v.recipe),
            }
            if t not in ("stack", "concatenate", "expr") and len(v.sources) != 1:
                raise ValueError(
                    f"single-source transform {t!r} has {len(v.sources)} sources "
                    f"for {k!r} — falling back to eager sanitize"
                )
            if v.transform == "expr":
                if v.expr is None:
                    raise ValueError(
                        f"missing replay expression for {k!r} — "
                        "falling back to eager sanitize"
                    )
                plan[k]["expr"] = v.expr
            if v.recipe:
                if len(v.sources) != 1:
                    raise ValueError(
                        f"recipe with non-trivial sources for {k!r} — "
                        "falling back to eager sanitize"
                    )
            elif t in ("reshape", "astype"):
                # Only the LAST transform is tracked, so replay is sound
                # only when nothing else touched the tensor: an astype must
                # keep the source shape and a reshape must keep the source
                # dtype. Chains (e.g. reshape-then-astype) fall back to
                # eager sanitize, matching the pre-replay behavior.
                src_meta = (
                    initial_meta.get(v.sources[0]) if len(v.sources) == 1 else None
                )
                if src_meta is None:
                    raise ValueError(
                        f"{t} with non-trivial sources for {k!r} — "
                        "falling back to eager sanitize"
                    )
                if t == "astype" and tuple(v.shape) != src_meta[0]:
                    raise ValueError(
                        f"astype after a shape-changing op for {k!r} — "
                        "falling back to eager sanitize"
                    )
                if t == "reshape" and v.dtype != src_meta[1]:
                    raise ValueError(
                        f"reshape after a dtype-changing op for {k!r} — "
                        "falling back to eager sanitize"
                    )
            if t == "astype":
                # _TrackedTensor.astype records the target mx dtype.
                plan[k]["dtype"] = v.dtype
        else:
            plan[k] = {
                "sources": [],
                "transform": "literal",
                "shape": getattr(v, "shape", ()),
                "axis": None,
                "value": v,
            }

    return plan


class _DiscoveredPlan:
    """Dict-like wrapper that materializes tensors one at a time using
    a plan discovered by _discover_sanitize_plan. Supports chunked
    stacking for huge MoE expert tensors."""

    _STACK_CHUNK = 16  # experts per chunk during materialization

    def __init__(self, plan, lazy_index):
        self._plan = plan  # output_key -> {sources, transform, ...}
        self._lazy = lazy_index
        self._cache = {}  # output_key -> mx.array (for multi-consumer sources)

    def keys(self):
        return self._plan.keys()

    def __len__(self):
        return len(self._plan)

    def __contains__(self, k):
        return k in self._plan

    def __iter__(self):
        return iter(self._plan)

    def items(self):
        # Yield (key, shape_proxy) for the quantize loop shape inspection
        class _SP:
            __slots__ = ("shape", "ndim")

            def __init__(self, sh):
                self.shape = tuple(sh)
                self.ndim = len(self.shape)

        return ((k, _SP(info["shape"])) for k, info in self._plan.items())

    def nbytes(self):
        return self._lazy.nbytes()

    def plan_shape(self, key):
        """Logical output shape for a planned key without materializing."""
        return tuple(self._plan[key]["shape"])

    def source_quant_info(self, key):
        """Common pre-quantized source metadata for an output key, or None.

        Only meaningful for transforms that preserve the packed layout
        (passthrough, stack, single-source reshape, an even split off the
        packed axis) where every source is the same passthrough-capable
        format.
        """
        info = self._plan.get(key)
        if info is None or not hasattr(self._lazy, "source_quant_info"):
            return None
        transform = info["transform"]
        sources = info["sources"]
        recipe = info.get("recipe") or []
        if not sources:
            return None
        if recipe and not (
            transform == "reshape" and len(recipe) == 1 and recipe[0][0] == "reshape"
        ):
            return None
        if (
            transform not in ("passthrough", "stack")
            and not (transform == "reshape" and len(sources) == 1)
            and not self._packed_split(info)
        ):
            return None
        first = self._lazy.source_quant_info(sources[0])
        if first is None:
            return None
        for src in sources[1:]:
            if self._lazy.source_quant_info(src) != first:
                return None
        return first

    @staticmethod
    def _packed_split(info):
        """(part, parts, axis) of an even split that keeps the packed axis."""
        parts = info["transform"].split("_")
        if len(parts) != 3 or parts[0] != "split" or len(info["sources"]) != 1:
            return None
        axis = info.get("axis") or 0
        ndim = len(info["shape"])
        if axis < 0:
            axis += ndim
        # Rows split cleanly; the last axis holds the packed values.
        if axis >= ndim - 1:
            return None
        return int(parts[1]), int(parts[2]), axis

    def pop_packed(self, key):
        """Materialize a pre-quantized output tensor in mlx packed form.

        Returns (weight, scales). Only valid when source_quant_info(key)
        returned a dict; consumes the plan entry like pop().
        """
        info = self._plan.pop(key)
        transform = info["transform"]
        sources = info["sources"]

        if transform == "passthrough":
            return self._lazy._load_packed(sources[0])

        if transform == "reshape":
            w, s = self._lazy._load_packed(sources[0])
            lead = tuple(info["shape"][:-1])
            return mx.reshape(w, lead + (-1,)), mx.reshape(s, lead + (-1,))

        split = self._packed_split(info)
        if split is not None:
            part, parts, axis = split
            w, s = self._lazy._load_packed(sources[0])
            w = mx.split(w, parts, axis=axis)[part]
            s = mx.split(s, parts, axis=axis)[part]
            # Copy the part so the whole fused source can be freed.
            w, s = mx.contiguous(w), mx.contiguous(s)
            mx.eval(w, s)
            return w, s

        if transform == "stack":
            axis = info.get("axis", 0)
            chunk = self._STACK_CHUNK
            w_parts, s_parts = [], []
            for base in range(0, len(sources), chunk):
                w_piece, s_piece = [], []
                for src in sources[base : base + chunk]:
                    w, s = self._lazy._load_packed(src)
                    w_piece.append(w)
                    s_piece.append(s)
                w_stk = mx.stack(w_piece, axis=axis)
                s_stk = mx.stack(s_piece, axis=axis)
                mx.eval(w_stk, s_stk)
                del w_piece, s_piece
                mx.clear_cache()
                w_parts.append(w_stk)
                s_parts.append(s_stk)
            if len(w_parts) == 1:
                return w_parts[0], s_parts[0]
            w_res = mx.concatenate(w_parts, axis=axis)
            s_res = mx.concatenate(s_parts, axis=axis)
            mx.eval(w_res, s_res)
            del w_parts, s_parts
            mx.clear_cache()
            return w_res, s_res

        raise ValueError(f"cannot materialize packed {key!r}: transform={transform}")

    def _materialize_source(self, src_key):
        """Load a single source tensor from the lazy index."""
        virtual = getattr(self._lazy, "_virtual", None)
        if virtual and src_key in virtual:
            return self._lazy.materialize_virtual(src_key)
        if hasattr(self._lazy, "_fp8_pairs") and src_key in self._lazy._fp8_pairs:
            return self._lazy._dequant_one(src_key)
        meta = self._lazy._index.get(src_key)
        if meta is None:
            raise KeyError(f"source tensor {src_key!r} not in lazy index")
        sf_path, data_offset, start, end, shape, dtype = meta
        lt = _LazyTensor(sf_path, data_offset, start, end, shape, dtype)
        arr = lt.load()
        mx.eval(arr)
        return arr

    @staticmethod
    def _apply_recipe(arr, recipe):
        for op in recipe:
            kind = op[0]
            if kind == "reshape":
                arr = mx.reshape(arr, op[1])
            elif kind == "slice":
                arr = arr[op[1]]
            elif kind == "transpose":
                arr = mx.transpose(arr, axes=op[1])
            elif kind == "moveaxis":
                arr = mx.moveaxis(arr, op[1], op[2])
            elif kind == "astype":
                arr = arr.astype(op[1])
            elif kind == "expand_dims":
                arr = mx.expand_dims(arr, axis=op[1])
            elif kind == "mul":
                arr = arr * op[1]
            else:
                raise ValueError(f"unsupported replay recipe op: {kind}")
            mx.eval(arr)
        return arr

    def _materialize_expr(self, expr):
        kind = expr[0]

        if kind == "source":
            return self._materialize_source(expr[1])

        if kind == "stack":
            axis = expr[1]
            children = expr[2]
            chunk = self._STACK_CHUNK
            partials = []
            for base in range(0, len(children), chunk):
                piece = [
                    self._materialize_expr(c) for c in children[base : base + chunk]
                ]
                stk = mx.stack(piece, axis=axis)
                mx.eval(stk)
                del piece
                mx.clear_cache()
                partials.append(stk)
            if len(partials) == 1:
                return partials[0]
            result = mx.concatenate(partials, axis=axis)
            mx.eval(result)
            del partials
            mx.clear_cache()
            return result

        child_kinds = {"reshape", "slice", "transpose", "expand_dims", "astype", "mul"}
        if kind in child_kinds:
            arr = self._materialize_expr(expr[2])
            if kind == "reshape":
                result = mx.reshape(arr, expr[1])
            elif kind == "slice":
                result = arr[expr[1]]
            elif kind == "transpose":
                result = mx.transpose(arr, axes=expr[1])
            elif kind == "expand_dims":
                result = mx.expand_dims(arr, axis=expr[1])
            elif kind == "mul":
                result = arr * expr[1]
            else:
                result = arr.astype(expr[1])
            mx.eval(result)
            return result

        if kind == "moveaxis":
            arr = self._materialize_expr(expr[3])
            result = mx.moveaxis(arr, expr[1], expr[2])
            mx.eval(result)
            return result

        if kind == "concatenate":
            axis = expr[1]
            parts = [self._materialize_expr(c) for c in expr[2]]
            result = mx.concatenate(parts, axis=axis)
            mx.eval(result)
            del parts
            mx.clear_cache()
            return result

        raise ValueError(f"unsupported replay expression op: {kind}")

    def pop(self, key, *default):
        if key not in self._plan:
            if default:
                return default[0]
            raise KeyError(key)
        return self._materialize(key, self._plan.pop(key))

    def __getitem__(self, key):
        """The tensor at ``key``, materialized as pop does, and kept in the
        plan (iter_format_offers reads tensors that a run reads again)."""
        return self._materialize(key, self._plan[key])

    def _materialize(self, key, info):
        transform = info["transform"]
        sources = info["sources"]
        recipe = info.get("recipe") or []

        if transform == "literal":
            return info["value"]

        if transform == "expr":
            return self._materialize_expr(info["expr"])

        if recipe and len(sources) == 1:
            arr = self._materialize_source(sources[0])
            return self._apply_recipe(arr, recipe)

        if transform == "passthrough" and len(sources) == 1:
            arr = self._materialize_source(sources[0])
            return arr

        if transform == "stack":
            # Chunked stacking to bound peak memory
            axis = info.get("axis", 0)
            chunk = self._STACK_CHUNK
            partials = []
            for base in range(0, len(sources), chunk):
                piece = []
                for src in sources[base : base + chunk]:
                    piece.append(self._materialize_source(src))
                stk = mx.stack(piece, axis=axis)
                mx.eval(stk)
                del piece
                mx.clear_cache()
                partials.append(stk)
            if len(partials) == 1:
                return partials[0]
            result = mx.concatenate(partials, axis=axis)
            mx.eval(result)
            del partials
            mx.clear_cache()
            return result

        if transform == "concatenate":
            axis = info.get("axis", 0)
            parts = [self._materialize_source(src) for src in sources]
            result = mx.concatenate(parts, axis=axis)
            mx.eval(result)
            del parts
            mx.clear_cache()
            return result

        if transform == "add":
            arr = self._materialize_source(sources[0])
            return arr + 1.0  # norm weight += 1.0 pattern

        if transform == "reshape":
            arr = self._materialize_source(sources[0])
            return mx.reshape(arr, info["shape"])

        if transform == "astype":
            arr = self._materialize_source(sources[0])
            return arr.astype(info["dtype"])

        if transform.startswith("transpose_"):
            axes = [int(a) for a in transform.split("_")[1:]]
            arr = self._materialize_source(sources[0])
            return mx.transpose(arr, axes=axes)

        if transform.startswith("moveaxis_"):
            parts = transform.split("_")
            src_ax, dst_ax = int(parts[1]), int(parts[2])
            arr = self._materialize_source(sources[0])
            return mx.moveaxis(arr, src_ax, dst_ax)

        if "split_" in transform:
            # split_N_M means take part N of M
            parts = transform.split("_")
            arr = self._materialize_source(sources[0])
            axis = info.get("axis", 0)
            if len(parts) == 3:  # split_idx_total
                idx, total = int(parts[1]), int(parts[2])
                chunks = mx.split(arr, total, axis=axis)
                # Copy the part: a view keeps the whole fused source alive.
                result = mx.contiguous(chunks[idx])
                mx.eval(result)
                del arr, chunks
                mx.clear_cache()
                return result
            # split_idx (index-based split) — less common
            return arr

        if transform == "slice":
            raise ValueError(
                f"cannot replay arbitrary slice for {key!r} — "
                "discovery should fall back to eager sanitize"
            )

        # Fallback: passthrough (identity) — load first source unchanged
        if transform == "passthrough" and sources:
            return self._materialize_source(sources[0])

        raise ValueError(
            f"cannot materialize {key!r}: transform={transform}, no sources"
        )


def _is_qat_unquantized_config(qc) -> bool:
    """Return True if qc is a QAT training config with full-precision weights.

    Gemma 4 QAT configs carry quant_type (e.g. "q4_0") recording the training
    regime but store weights in bfloat16 — no quant_method means no actual
    weight quantization has been applied.
    """
    return (
        isinstance(qc, dict)
        and qc.get("quant_type") == "q4_0"
        and "quant_method" not in qc
    )


def validate_quantizable(config: dict) -> bool:
    """Check if a model config indicates it can be quantized.

    Models with 'quantization' key (mlx-lm quantized) are excluded.
    Models with 'quantization_config' are excluded UNLESS they are native FP8
    or MXFP8 (e.g. MiniMax, DeepSeek) source models whose floating-point
    weights can be reconstructed from their block scales, or QAT-trained models
    (e.g. Google Gemma 4 QAT variants) whose
    quantization_config records training-time settings but whose weights are
    stored in full precision (bfloat16/float16).
    """
    if config.get("model_type") == "deepseek_v41" and "omlx_deepseek_v41" in config:
        return False
    if "quantization" in config:
        return False
    if "quantization_config" in config:
        qc = config["quantization_config"]
        if isinstance(qc, dict):
            quant_method = str(qc.get("quant_method", "")).lower()
            # Native FP8/MXFP8 sources retain floating-point weight semantics.
            # _LazyTensorIndex reconstructs them from weight+scale pairs before
            # applying the requested oQ/oQe format.
            if quant_method in _NATIVE_FLOAT8_QUANT_METHODS:
                return True
            # compressed-tensors float-quantized (e.g. Laguna FP8) is the same
            # situation with a different container: fp8 weights + block scales
            # that the lazy index dequantizes on the fly.
            if quant_method == "compressed-tensors":
                group = qc.get("config_groups", {}).get("group_0", {})
                fmt = qc.get("format") or group.get("format")
                if fmt == "float-quantized":
                    return True
            # QAT models record training-time quant_type but weights are fp16/bf16
            if _is_qat_unquantized_config(qc):
                return True
            # Muse Spark NVFP4 experts pass through; the rest is BF16.
            if _is_muse_spark_modelopt_nvfp4(config):
                return True
            # Inkling 2 releases declare their native experts as ModelOpt NVFP4.
            if inkling2_layout.is_inkling2(config) and quant_method == "modelopt":
                return True
        return False
    return True


def _sensitivity_lm_config_override(
    config: dict, model_path: str | Path | None = None
) -> dict | None:
    """Include MiMo sidecars and bypass unsupported QAT metadata during calibration."""
    if model_path is not None and config.get("model_type") in {
        "mimo_v2",
        "mimo_v2_flash",
    }:
        sidecar = Path(model_path) / "mtp" / "model_mtp.safetensors"
        if sidecar.is_file():
            return {"omlx_mtp_sidecar": str(sidecar)}
    for qc in (
        config.get("quantization_config"),
        config.get("text_config", {}).get("quantization_config"),
    ):
        if _is_qat_unquantized_config(qc):
            return {"quantization_config": None}
    return None


def make_predicate(config: dict, oq_level: int = 4) -> Callable:
    """Create a quant_predicate closure for mlx-lm's quantize_model."""

    def predicate(path: str, module) -> bool | dict:
        return universal_quant_predicate(path, module, config, oq_level)

    return predicate


def _estimate_mtp_donor_bytes(source: Path, config: dict, donor: Path) -> int:
    donor_config = json.loads((donor / "config.json").read_text())
    assistant = donor_config.get("model_type") in GEMMA4_ASSISTANT_TYPES.values()
    if assistant:
        validate_gemma4_assistant_pair(config, donor_config)
    else:
        validate_mtp_donor_pair(source, donor)
    mapping = _shard_key_map(donor)
    if not assistant:
        mapping = {
            key: shard for key, shard in mapping.items() if _strip_mtp_key_prefix(key)
        }
    if not mapping:
        raise ValueError(f"No MTP tensors found in donor model: {donor}")
    index = _LazyTensorIndex({donor / shard for shard in mapping.values()})._index
    return sum(index[key][3] - index[key][2] for key in mapping)


def estimate_bpw_and_size(
    model_path: str,
    oq_level: int,
    group_size: int = 64,
    preserve_mtp: bool = False,
    preserve_ngram_table: bool = False,
    *,
    text_only: bool = False,
    dtype: str = "bfloat16",
    mtp_assistant_model_path: str = "",
) -> dict:
    """Calculate precise effective bpw and output size by scanning actual tensors.

    Applies the universal predicate to each tensor to determine its bit width,
    then computes weighted average bpw and estimated output size.

    Args:
        model_path: Path to source model directory.
        preserve_mtp: When True, mtp.* tensors are kept (counted toward
            output size) instead of being skipped. Mirrors the matching
            argument in ``quantize_oq_streaming``.
        preserve_ngram_table: Price DeepSeek V4.1 Engram tables at their
            source bytes, as ``quantize_oq_streaming`` stores them.
        oq_level: Target oQ level (base bits).
        group_size: Quantization group size.
        text_only: Omit vision and audio tensors from the output.
        dtype: Output dtype used by the streaming exporter.
        mtp_assistant_model_path: Add the donor head's stored bytes to the
            output size. Effective bpw describes the weights priced by oQ.

    Returns:
        Dict with effective_bpw, output_size_bytes, output_size_formatted.
    """
    source = Path(model_path)
    config_path = source / "config.json"
    with open(config_path) as f:
        config = json.load(f)

    if dtype not in OQ_DTYPES:
        raise ValueError(f"Invalid dtype {dtype!r}. Must be one of {OQ_DTYPES}")
    _validate_oq_dtype_for_model(config, dtype)
    ernie5_5_oq.check_level(config, oq_level)
    if text_only and decision_kind(source, config) == "d3":
        raise ValueError("Decision 3.0 requires its vision encoder")

    weight_files = _source_weight_files(source)
    if not weight_files:
        return {
            "effective_bpw": float(oq_level),
            "output_size_bytes": 0,
            "output_size_formatted": "?",
        }

    if preserve_mtp:
        from omlx.utils.model_loading import _checkpoint_has_mtp_weights

        if not _checkpoint_has_mtp_weights(source):
            preserve_mtp = False

    donor_bytes = 0
    if mtp_assistant_model_path:
        if preserve_mtp:
            raise ValueError(
                "Preserving MTP and combining an MTP head are mutually exclusive"
            )
        donor_bytes = _estimate_mtp_donor_bytes(
            source, config, Path(mtp_assistant_model_path)
        )

    if config.get("model_type") == "deepseek_v41":
        from .patches.deepseek_v41.oq import source_budget

        _validate_v41_oq_settings(oq_level, dtype, group_size)
        if text_only:
            raise ValueError("V4.1 oQ export currently preserves the vision encoder")
        if "omlx_deepseek_v41" in config:
            raise ValueError("V4.1 quantization requires the original checkpoint")
        mapping = json.loads((source / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        budget = source_budget(
            source,
            config,
            mapping,
            preserve_mtp=preserve_mtp,
            engram_bits=None if preserve_ngram_table else _offload_table_bits(oq_level),
        )
        remaining = budget["remaining_weights"]
        # Allocations below oQ4 are not known until calibration. Quote their
        # budget ceiling rather than assuming original FP4 expert bytes pass.
        remaining_bytes = remaining["tensor_bytes"]
        if oq_level < 4:
            remaining_bytes = math.ceil(
                remaining["logical_parameters"] * _OQ_BPW_TARGETS[oq_level][1] / 8
            )
        total = remaining_bytes + budget["engram"]["tensor_bytes"]
        parameters = (
            remaining["logical_parameters"] + budget["engram"]["logical_parameters"]
        )
        # Retain the existing conservative workspace multiplier, but do not
        # count the SSD-offloaded Engram table as resident model weights.
        streaming_peak = int(remaining["tensor_bytes"] * 1.5) + 5 * 1024**3
        return {
            "effective_bpw": total * 8 / max(parameters, 1),
            "output_size_bytes": total,
            "output_size_formatted": _format_size(total),
            "estimate_basis": (
                "calibration_budget_ceiling" if oq_level < 4 else "source_precision"
            ),
            "engram_size_bytes": budget["engram"]["tensor_bytes"],
            "remaining_size_bytes": remaining_bytes,
            "memory_streaming_bytes": streaming_peak,
            "memory_streaming_formatted": _format_size(streaming_peak),
        }

    # Header-only scan: shapes/dtypes come from the safetensors headers, so
    # checkpoints with dtypes mx.load rejects (F8_E8M0 block scales) still
    # estimate. The logical view hides .scale companions and reports
    # pre-quantized weights at their unpacked logical shape.
    idx = _LazyTensorIndex(
        weight_files,
        allow_mxfp8_scale_inv_passthrough=(
            _uses_minimax_mxfp8_scale_inv_source(config)
        ),
        config=config,
    )
    logical = idx.logical_metadata()

    # Price on post-sanitize names when a streaming sanitize plan is
    # discoverable — the quantization loop itself decides on those names.
    # Some checkpoints store quantizable tensors under source names the
    # predicate cannot see (inkling's ``experts.w13_weight`` has no
    # ``.weight`` suffix and fuses gate+up), which priced ~97% of the
    # model as fp16 passthrough (15.8 bpw for a 4-bit run). Falls back to
    # the raw header names when discovery is unavailable.
    plan_view = None
    cast_predicate = None
    try:
        _sanitize_fn = _build_model_sanitizer(
            config,
            text_only=text_only,
            model_path=source,
            preserve_mtp=preserve_mtp,
        )
        if _sanitize_fn is not None:
            cast_predicate = getattr(_sanitize_fn, "_omlx_cast_predicate", None)
            _plan = _discover_sanitize_plan(_sanitize_fn, idx)
            if _plan:
                plan_view = _DiscoveredPlan(_plan, idx)
    except Exception as e:
        logger.debug("bpw estimate: sanitize-plan discovery unavailable: %s", e)

    if plan_view is not None:
        planned_logical = {}
        for out_name, info in plan_view._plan.items():
            if info.get("transform") == "literal":
                continue
            shape = tuple(info.get("shape") or ())
            tensor_dtype = info.get("dtype")
            sources = info.get("sources") or []
            if tensor_dtype is None and len(sources) == 1:
                src_meta = logical.get(sources[0])
                if src_meta is not None:
                    tensor_dtype = src_meta[1]
            planned_logical[out_name] = (shape, tensor_dtype)
        if planned_logical:
            logical = planned_logical

    def _source_quant_info(name):
        if plan_view is not None:
            return plan_view.source_quant_info(name)
        return idx.source_quant_info(name)

    nextn_prefixes = _nextn_weight_prefixes_from_config(config)
    logical = {
        name: meta
        for name, meta in logical.items()
        if not _should_skip_tensor(name, preserve_mtp, text_only=text_only)
        and (preserve_mtp or not name.startswith(nextn_prefixes))
    }

    named_shapes = {}
    for name, (shape, _dtype) in logical.items():
        norm = _normalize_quant_path(name)
        if name == f"{norm}.weight" and len(shape) >= 2:
            named_shapes[norm] = tuple(shape)

    # Match quantize_oq_streaming: the budget-plan flag must be set BEFORE
    # any predicate evaluation so the fixed-override floors here agree with
    # the per-tensor pricing loop below (the flag changes which predicate
    # branch answers).
    config["_oq_use_budget_plan"] = oq_level in _OQ_BPW_TARGETS

    # Pre-quantized tensors that pass through in source precision (mirrors
    # the decision in quantize_oq_streaming, evaluated pre-boost).
    fixed_overrides = {}
    _pre_boost_config = {**config, "_oq_boost_map": {}}
    for _path in named_shapes:
        _info = _source_quant_info(f"{_path}.weight")
        if _info is None:
            continue
        _floor_bits, _, _ = _get_predicate_bits(
            f"{_path}.weight", _pre_boost_config, oq_level, group_size
        )
        if _floor_bits is not None and _floor_bits >= _info["bits"]:
            fixed_overrides[_path] = {
                "bits": _info["bits"],
                "group_size": _info["group_size"],
                "mode": _info["mode"],
            }

    # Build budget plan for accurate estimate (position-based sensitivity)
    _level_targets = _bpw_targets_for_level(oq_level)
    if _level_targets is not None:
        tc = config.get("text_config", {})
        num_layers = config.get("num_hidden_layers") or tc.get("num_hidden_layers", 32)
        pos_sens = {}
        for i in range(num_layers):
            if i < num_layers // 8 or i >= 7 * num_layers // 8:
                pos_sens[str(i)] = 0.05
            elif i < num_layers // 4 or i >= 3 * num_layers // 4:
                pos_sens[str(i)] = 0.02
            else:
                pos_sens[str(i)] = 0.01
        config["_oq_sensitivity_map"] = pos_sens

        plan = _build_quant_plan(
            _budgeted_shapes(named_shapes, config),
            config,
            oq_level,
            target_bpw=_level_targets[0],
            hard_cap_bpw=_level_targets[1],
            fixed_overrides=fixed_overrides,
        )
        config["_oq_boost_map"] = plan.boost_map
    else:
        config["_oq_boost_map"] = {}

    total_params = 0
    total_weighted_bits = 0
    total_output_bytes = 0

    for name, (shape, _dtype) in logical.items():
        n_elements = 1
        for d in shape:
            n_elements *= d

        total_params += n_elements
        bits, gs, mode = (None, None, None)
        if _should_quantize_tensor(name, shape):
            bits, gs, mode = _get_predicate_bits(name, config, oq_level, group_size)

        src_info = _source_quant_info(name) if bits is not None else None
        if src_info is not None and bits >= src_info["bits"]:
            # Passthrough: packed weight at source bits plus one e8m0
            # uint8 scale byte per group.
            rows = n_elements // max(shape[-1], 1)
            n_groups = shape[-1] // src_info["group_size"]
            tensor_bytes = (n_elements * src_info["bits"] + 7) // 8
            tensor_bytes += rows * n_groups
        elif bits is not None and shape[-1] % gs == 0:
            n_groups = shape[-1] // gs
            rows = n_elements // max(shape[-1], 1)
            weight_bytes = (n_elements * bits + 7) // 8
            if mode == "mxfp4":
                bytes_per_group = 1
            elif mode == "mxfp8":
                bytes_per_group = 2
            else:
                bytes_per_group = 4
            overhead_bytes = rows * n_groups * bytes_per_group
            tensor_bytes = weight_bytes + overhead_bytes
        else:
            cast = cast_predicate is None or cast_predicate(name)
            fp32 = (
                _oq_media_output_is_fp32(name, dtype == "float16")
                if cast
                else _dtype is not None and _dtype in ("F32", mx.float32)
            )
            tensor_bytes = n_elements * (4 if fp32 else 2)
        total_output_bytes += tensor_bytes
        total_weighted_bits += tensor_bytes * 8

    for k in ("_oq_use_budget_plan", "_oq_boost_map", "_oq_sensitivity_map"):
        config.pop(k, None)

    effective_bpw = total_weighted_bits / max(total_params, 1)

    # Fractional-level correction: the expert down_proj boost is not
    # visible in pre-sanitize scans of fused layouts (gate_up_proj-style
    # tensors don't have a .weight suffix). After sanitize, down_proj is
    # ~31% of routed expert params, so each boost bit adds roughly this
    # much effective bpw. When the scan DID see the down tensors the boost
    # is already priced by the plan, so the correction would double-count.
    _down_boost = _LEVEL_EXPERT_DOWN_BOOST.get(oq_level)
    if _down_boost:
        _down_visible = any(
            _is_routed_expert(p) and any(s in p for s in ("down_proj", "w2"))
            for p in named_shapes
        )
        if not _down_visible:
            effective_bpw += 0.3 * _down_boost
            total_output_bytes = int(effective_bpw * total_params / 8)

    total_output_bytes += donor_bytes
    source_total = sum(sf.stat().st_size for sf in _source_weight_files(source))
    streaming_peak = int(source_total * 1.5) + 5 * 1024**3

    return {
        "effective_bpw": round(effective_bpw, 2),
        "output_size_bytes": total_output_bytes,
        "output_size_formatted": _format_size(total_output_bytes),
        "memory_streaming_bytes": streaming_peak,
        "memory_streaming_formatted": _format_size(streaming_peak),
    }


def estimate_memory(source_size_bytes: int) -> dict:
    """Estimate peak memory for quantization.

    This is a rough estimate used before precise calculation is available.
    The /api/oq/estimate endpoint provides precise values per tensor.

    Streaming: source (mmap) + 5GB output buffer + sanitize overhead
    """
    peak = source_size_bytes + 6 * 1024**3
    return {"peak_bytes": peak, "peak_formatted": _format_size(peak)}


def _format_size(size_bytes: int) -> str:
    """Format byte count as human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024**2:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024**3:
        return f"{size_bytes / 1024**2:.1f} MB"
    else:
        return f"{size_bytes / 1024**3:.1f} GB"


def _emit_progress(
    callback,
    phase: str,
    pct: float,
    detail: str = "",
    meta: dict[str, Any] | None = None,
) -> None:
    """Emit progress while preserving the older two-argument callback API."""
    if callback is None:
        return
    try:
        callback(phase, pct, detail, meta or {})
    except TypeError:
        callback(phase, pct)


def _system_available_memory_bytes() -> int:
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        return 0


def _metal_available_memory_bytes() -> int:
    try:
        info = mx.device_info()
        max_working_set = int(info.get("max_recommended_working_set_size", 0) or 0)
    except Exception:
        max_working_set = 0
    if max_working_set <= 0:
        return 0
    try:
        active = int(mx.get_active_memory()) + int(mx.get_cache_memory())
    except Exception:
        active = 0
    return max(0, max_working_set - active)


def _is_inkling2_dir(path: str | Path) -> bool:
    try:
        config = json.loads((Path(path) / "config.json").read_text())
    except (OSError, ValueError):
        return False
    return inkling2_layout.is_inkling2(config)


def _source_weight_files(model_path: str | Path) -> list[Path]:
    source = Path(model_path)
    index_path = source / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path) as f:
            shards = {source / name for name in json.load(f)["weight_map"].values()}
    else:
        shards = set(source.glob("*.safetensors"))
    files = sorted(f for f in shards if f.name not in DECISION_SIDECAR_WEIGHTS)
    if inkling2_layout.has_bundled_draft(source) and _is_inkling2_dir(source):
        files = [f for f in files if not inkling2_layout.is_draft_file(f)]
    sidecar = source / "mtp" / "model_mtp.safetensors"
    if sidecar.is_file():
        config = json.loads((source / "config.json").read_text())
        if config.get("model_type") in {"mimo_v2", "mimo_v2_flash"}:
            files.append(sidecar)
    return files


def _checkpoint_storage_bytes(weight_files) -> int:
    """Return the complete on-disk size of checkpoint weight shards.

    Calibration loads native quantization metadata such as FP8 block scales
    alongside the visible model weights.  Using the logical tensor index size
    undercounts those hidden scale tensors, so memory admission must use the
    complete safetensors storage footprint instead.
    """
    total = 0
    for path in weight_files:
        try:
            total += int(Path(path).stat().st_size)
        except OSError:
            continue
    return total


def _calibration_resident_checkpoint_bytes(
    model_path: str | Path,
    config: dict,
) -> int:
    """Estimate checkpoint bytes touched by calibration model forwards.

    Ordinary architectures retain the historical complete-file accounting.
    Qwen4-Exp calibration reads PLE rows through SSD mmap and its manual text
    layer walk invokes neither the vision tower nor the ordinary ``lm_head``.
    Safetensors headers and every other tensor remain charged to the model.
    """
    weight_files = _source_weight_files(model_path)
    checkpoint_bytes = _checkpoint_storage_bytes(weight_files)
    if not _is_qwen4_exp_config(config):
        return checkpoint_bytes

    deferred_bytes = 0
    for path in weight_files:
        try:
            with path.open("rb") as file:
                raw_size = file.read(8)
                if len(raw_size) != 8:
                    continue
                header_size = _struct.unpack("<Q", raw_size)[0]
                header = json.loads(file.read(header_size))
        except (OSError, ValueError, _struct.error):
            # Failure to classify a file stays conservative: charge it all.
            continue
        for tensor_name, metadata in header.items():
            if tensor_name == "__metadata__":
                continue
            if not (
                _is_qwen4_exp_ngram_embedding_tensor(tensor_name, config)
                or _is_vision_tensor(tensor_name)
                or tensor_name.endswith("lm_head.weight")
            ):
                continue
            try:
                start, end = metadata["data_offsets"]
                deferred_bytes += max(0, int(end) - int(start))
            except (KeyError, TypeError, ValueError):
                continue
    return max(0, checkpoint_bytes - deferred_bytes)


def _calibration_memory_budget(
    checkpoint_bytes: int = 0,
    *,
    fallback_system_bytes: int = 0,
    model_fraction: float = _MAX_MODEL_RAM_FRACTION,
) -> dict[str, int | bool]:
    """Return the live memory budget for full-model calibration forwards.

    Apple Silicon uses unified memory, but Metal exposes a recommended working
    set that can be smaller than physical RAM. The safe capacity is therefore
    the smaller positive value of live system memory and remaining Metal
    working-set memory. A proportional 25% reserve scales down to 16/32 GiB
    machines without imposing a fixed reserve that would reject every model.
    """
    system_available = _system_available_memory_bytes()
    metal_available = _metal_available_memory_bytes()
    candidates = [value for value in (system_available, metal_available) if value > 0]
    capacity = min(candidates) if candidates else max(0, int(fallback_system_bytes))
    model_limit = int(capacity * model_fraction)
    checkpoint_bytes = max(0, int(checkpoint_bytes))
    return {
        "system_available_bytes": int(system_available),
        "metal_available_bytes": int(metal_available),
        "capacity_bytes": int(capacity),
        "model_limit_bytes": int(model_limit),
        "reserve_bytes": max(0, int(capacity) - int(model_limit)),
        "checkpoint_bytes": checkpoint_bytes,
        "requires_proxy": checkpoint_bytes > model_limit,
    }


def _nested_config_int(config: dict, keys: tuple[str, ...], default: int = 0) -> int:
    text_config = config.get("text_config", {})
    for source in (config, text_config if isinstance(text_config, dict) else {}):
        for key in keys:
            value = source.get(key)
            if value is None:
                continue
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    return int(default)


def _oqe_calibration_batch_plan(
    config: dict,
    *,
    requested_samples: int,
    seq_length: int,
    model_bytes: int = 0,
) -> dict[str, Any]:
    """Choose an oQe calibration micro-batch from live memory and model shape."""
    hidden_size = _nested_config_int(
        config,
        ("hidden_size", "model_dim", "n_embd", "d_model"),
        default=4096,
    )
    num_experts = _nested_config_int(
        config,
        ("num_local_experts", "num_experts", "n_routed_experts"),
        default=0,
    )
    top_k = _nested_config_int(
        config,
        ("top_k_experts", "num_experts_per_tok", "moe_top_k", "top_k"),
        default=1,
    )
    route_factor = max(1, top_k if num_experts > 0 else 1)
    sample_bytes = max(1, int(seq_length) * max(1, hidden_size) * 4 * route_factor)

    # Gemma 4 E2B/E4B keeps two additional activation families alive during
    # its layer walk: the projected per-layer inputs and the K/V tensors that
    # the tail layers reuse.  The generic hidden-state estimate misses both
    # and can choose a micro-batch that exhausts unified memory once oQe uses
    # the real Gemma 4 forward contract.  Account for the persistent bf16/fp16
    # state here without changing batch sizing for dense 26B/31B variants.
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        text_config = {}
    model_type = str(
        text_config.get("model_type") or config.get("model_type") or ""
    ).lower()
    num_hidden_layers = _nested_config_int(
        config, ("num_hidden_layers", "n_layers", "num_layers"), default=0
    )
    num_kv_shared_layers = _nested_config_int(
        config, ("num_kv_shared_layers",), default=0
    )
    per_layer_input_size = _nested_config_int(
        config, ("hidden_size_per_layer_input",), default=0
    )
    gemma4_state_bytes = 0
    if model_type.startswith("gemma4") and (
        num_kv_shared_layers > 0 or per_layer_input_size > 0
    ):
        persistent_width = max(0, num_hidden_layers) * max(0, per_layer_input_size)
        non_shared_layers = max(0, num_hidden_layers - num_kv_shared_layers)
        num_kv_heads = _nested_config_int(config, ("num_key_value_heads",), default=1)
        head_dim = _nested_config_int(config, ("head_dim",), default=0)
        global_head_dim = _nested_config_int(
            config, ("global_head_dim",), default=head_dim
        )
        layer_types = text_config.get("layer_types")
        if not isinstance(layer_types, list):
            layer_types = config.get("layer_types")
        if isinstance(layer_types, list) and len(layer_types) >= non_shared_layers:
            kv_head_dims = sum(
                global_head_dim if layer_type == "full_attention" else head_dim
                for layer_type in layer_types[:non_shared_layers]
            )
        else:
            kv_head_dims = non_shared_layers * max(head_dim, global_head_dim)
        # Two tensors (K and V), each with num_kv_heads heads. Gemma 4 keeps
        # these and per-layer inputs in its model dtype during calibration.
        persistent_width += 2 * max(1, num_kv_heads) * max(0, kv_head_dims)
        gemma4_state_bytes = max(1, int(seq_length)) * max(0, persistent_width) * 2
        sample_bytes += gemma4_state_bytes

    system_available = _system_available_memory_bytes()
    metal_available = _metal_available_memory_bytes()
    live_available = (
        min(b for b in (system_available, metal_available) if b > 0)
        if system_available > 0 or metal_available > 0
        else 0
    )
    model_bytes = max(0, int(model_bytes))
    remaining_available = max(0, live_available - model_bytes)

    if live_available > 0:
        # Cap activation materialization even on very large-memory machines:
        # MoE capture creates large temporary NumPy arrays per module.
        # The model is loaded lazily, so live availability still includes its
        # future resident weights here.  Subtract the checkpoint footprint
        # before choosing a micro-batch and allow the result to fall to one.
        capture_budget = min(768 * 1024**2, remaining_available // 100)
    else:
        capture_budget = 256 * 1024**2

    micro_batch_size = max(
        1, min(int(requested_samples), capture_budget // sample_bytes)
    )
    hard_cap = 16 if num_experts > 0 else 32
    micro_batch_size = max(1, min(micro_batch_size, hard_cap))
    return {
        "micro_batch_size": int(micro_batch_size),
        "estimated_sample_bytes": int(sample_bytes),
        "capture_budget_bytes": int(capture_budget),
        "system_available_bytes": int(system_available),
        "metal_available_bytes": int(metal_available),
        "live_available_bytes": int(live_available),
        "model_bytes": int(model_bytes),
        "remaining_available_bytes": int(remaining_available),
        "fits_one_sample": bool(
            live_available <= 0 or remaining_available >= sample_bytes
        ),
        "hidden_size": int(hidden_size),
        "num_experts": int(num_experts),
        "top_k": int(top_k),
        "gemma4_state_bytes": int(gemma4_state_bytes),
        "num_hidden_layers": int(num_hidden_layers),
        "num_kv_shared_layers": int(num_kv_shared_layers),
        "per_layer_input_size": int(per_layer_input_size),
    }


_MAX_SHARD_BYTES = 5_000_000_000

_SKIP_QUANT_PATTERNS = (
    "layernorm",
    "rmsnorm",
    "norm.weight",
    "norm.bias",
    "ln_",
    "layer_norm",
)


def _should_skip_tensor(
    name: str, preserve_mtp: bool = False, *, text_only: bool = False
) -> bool:
    return (not preserve_mtp and _is_mtp_tensor(name)) or (
        text_only and (_is_vision_tensor(name) or _is_audio_tensor(name))
    )


def _is_mtp_tensor(name: str) -> bool:
    """Return True iff the tensor key belongs to an MTP head.

    Hy4's DFly2 drafter is ``model.dfly_layers.*`` in the checkpoint and
    ``language_model.dfly.*`` after sanitize.
    """
    return (
        name.startswith("mtp.")
        or ".mtp." in name
        or ".dfly." in name
        or ".dfly_layers." in name
    )


def _source_has_nextn_tensors(keys, config: dict) -> bool:
    """True iff the checkpoint stores its MTP head as extra decoder layers.

    DeepSeek-V3-style checkpoints (GLM-5.2 among them) keep the MTP layers
    as ``model.layers.<num_hidden_layers + i>.*`` rather than ``mtp.*``;
    the model patch's sanitize remaps them, so for preservation purposes
    they count as MTP tensors even though ``_is_mtp_tensor`` (which sees
    post-sanitize names) doesn't match them.
    """
    from omlx.utils.model_loading import _nextn_weight_prefixes_from_config

    prefixes = _nextn_weight_prefixes_from_config(config)
    return any(k.startswith(prefixes) for k in keys)


def _normalize_mtp_in_config(config: dict) -> None:
    """Zero out MTP layer counts in the output config (in place).

    Used when preserve_mtp is False so the resulting quantized model
    presents itself as MTP-free. Without this, the source config's
    mtp_num_hidden_layers / num_nextn_predict_layers values would survive
    while the actual mtp.* tensors are stripped, producing the
    "Missing N parameters" load error we hit on Qwen3.5-27B.
    """
    for key in (
        "mtp_num_hidden_layers",
        "num_nextn_predict_layers",
        "dfly_num_hidden_layers",
    ):
        if key in config and config[key]:
            config[key] = 0
    text_cfg = config.get("text_config")
    if isinstance(text_cfg, dict):
        for key in ("mtp_num_hidden_layers", "num_nextn_predict_layers"):
            if key in text_cfg and text_cfg[key]:
                text_cfg[key] = 0
    # Inkling nests the declaration under a top-level mtp_config block.
    if isinstance(config.get("mtp_config"), dict):
        config.pop("mtp_config", None)
    # DeepSeek-V4-Flash-0731 uses these fields as the embedded-DSpark
    # discriminator. Leaving them behind after mtp.* tensors are stripped
    # would make the shared Lightning MTP toggle select a missing drafter.
    for key in (
        "dspark_block_size",
        "dspark_noise_token_id",
        "dspark_target_layer_ids",
        "dspark_markov_rank",
        "n_mtp_layers",
    ):
        config.pop(key, None)


def _normalize_text_only_in_config(config: dict) -> None:
    """Drop multimodal metadata from a text-only output config (in place).

    Same rationale as :func:`_normalize_mtp_in_config`: a text-only
    conversion strips the vision / audio / speech tensors, so the output
    config must not keep advertising modalities whose weights are gone.

    Covers several spellings because families differ. Most VLMs nest a
    ``vision_config``, while MiMo V2.5 instead carries a top-level
    ``vision_model_type`` and ``processor_config``, which earlier revisions
    of this list did not remove.
    """
    for key in (
        "vision_config",
        "vision_model_type",
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
        "audio_config",
        "audio_token_id",
        "boa_token_id",
        "eoa_token_id",
        "eoa_token_index",
        "processor_config",
        "optiq_vision",
    ):
        config.pop(key, None)


def _should_quantize_tensor(name: str, shape: tuple) -> bool:
    """Check if a tensor should be quantized based on name and shape."""
    if not name.endswith(".weight"):
        # Only module weights are quantizable. 2D plain parameters (e.g.
        # DeepSeek V4 hyper-connection fn/base tables, compressor.ape)
        # must pass through untouched — emitting weight/scales pairs for
        # them would corrupt the checkpoint.
        return False
    if len(shape) < 2:
        return False
    name_lower = name.lower()
    if any(p in name_lower for p in _SKIP_QUANT_PATTERNS):
        return False
    if name.endswith(".bias"):
        return False
    return True


def _oq_media_output_is_fp32(name: str, fp16: bool) -> bool:
    return fp16 and (_is_vision_tensor(name) or _is_audio_tensor(name))


def _cast_passthrough_tensor(tensor_name: str, w_mx, target_dtype):
    """Cast an unquantized output tensor to its storage dtype."""
    if not mx.issubdtype(w_mx.dtype, mx.floating):
        return w_mx

    if _oq_media_output_is_fp32(tensor_name, target_dtype == mx.float16):
        if w_mx.dtype != mx.float32:
            return w_mx.astype(mx.float32)
        return w_mx

    if w_mx.dtype != target_dtype:
        return w_mx.astype(target_dtype)
    return w_mx


def _sanitize_uses_zero_arg_super(model_cls) -> bool:
    """Return whether any ``sanitize`` in the model's MRO calls ``super()``.

    Zero-argument ``super()`` compiles to a ``__class__`` closure cell, so the
    cell is a reliable marker without running the method.
    """
    for klass in getattr(model_cls, "__mro__", ()):
        method = klass.__dict__.get("sanitize")
        method = getattr(method, "__func__", method)
        code = getattr(method, "__code__", None)
        if code is not None and "__class__" in code.co_freevars:
            return True
    return False


def _build_model_sanitizer(
    config: dict,
    text_only: bool = False,
    *,
    model_path: str | Path | None = None,
    preserve_mtp: bool = False,
):
    """Build a sanitize function from the model class.

    For VLM models, uses mlx-vlm's model class (preserves vision weights).
    For LLM models, uses mlx-lm's model class.
    Text-only conversion normally uses mlx-lm for MTP sanitization.
    GLM-5.3 requires mlx-vlm even when vision weights are excluded.

    Returns:
        A function that takes a dict of weights and returns sanitized weights,
        or None if the model class can't be loaded.
    """
    from omlx.utils.model_loading import normalize_qwen35_text_config

    normalize_qwen35_text_config(config)
    if _is_muse_spark(config):
        return muse_spark_layout.sanitizer(config, text_only=text_only)
    if inkling2_layout.is_inkling2(config):
        return inkling2_layout.sanitizer(config, text_only=text_only)
    if config.get("model_type") == "flint":
        from mlx_vlm.models.flint import Model, ModelConfig

        return Model(ModelConfig.from_dict(config)).sanitize
    if config.get("model_type") == "ernie5_5_moe":
        return ernie5_5_oq.sanitizer(config)
    architectures = config.get("architectures", [])
    # Detect VLMs by the canonical vision-subconfig predicate (used everywhere
    # else in oq.py), not just the ForConditionalGeneration arch name. OCR VLMs
    # like baidu/Unlimited-OCR (UnlimitedOCRForCausalLM) and DeepSeek-OCR
    # (DeepseekOCR2ForCausalLM) carry a vision_config but a ForCausalLM arch, so
    # the arch-only heuristic dropped them to the mlx-lm sanitize path (which
    # can't resolve their model_type) and shipped unsanitized vision weights.
    model_type = str(config.get("model_type", "")).lower().replace("-", "_")
    mlx_lm_text_only = model_type in MLX_LM_TEXT_ONLY_MODEL_TYPES
    is_vlm = (
        any("ForConditionalGeneration" in a for a in architectures)
        or _has_vision_subconfig(config)
        or model_type in VLM_NATIVE_TEXT_MODEL_TYPES
    ) and not (
        mlx_lm_text_only
        or (text_only and model_type not in ("glm5_next", *_HY_V4_MODEL_TYPES))
    )

    # Serving normally registers oMLX's vendored Qwen4 implementation before
    # mlx-vlm class lookup. Quantization does not pass through that loader.
    # Without this setup the lookup fails, sanitize is skipped, and the raw
    # packed MoE tensors (which lack a ``.weight`` suffix) remain BF16.
    if _is_qwen4_exp_config(config):
        try:
            if model_path is not None:
                _configure_qwen4_exp_quantization_runtime(
                    model_path,
                    config,
                    preserve_mtp=preserve_mtp,
                )
            else:
                from omlx.patches.mlx_vlm_qwen4_exp_compat import (
                    apply_mlx_vlm_qwen4_exp_compat_patch,
                )

                apply_mlx_vlm_qwen4_exp_compat_patch()
        except Exception as patch_err:
            logger.warning("Qwen4-Exp quantization patch not applied: %s", patch_err)

    if is_vlm:
        try:
            try:
                model_type = config.get("model_type")
                text_config = config.get("text_config")
                text_model_type = (
                    text_config.get("model_type")
                    if isinstance(text_config, dict)
                    else None
                )
                if model_type in ("minimax_m3", "minimax_m3_vl") or (
                    text_model_type in ("minimax_m3", "minimax_m3_vl")
                ):
                    from omlx.patches.mlx_vlm_minimax_m3_compat import (
                        apply_mlx_vlm_minimax_m3_compat_patch,
                    )

                    apply_mlx_vlm_minimax_m3_compat_patch()
                if model_type in ("inkling", "inkling_mm_model"):
                    from omlx.patches.mlx_vlm_inkling_compat import (
                        apply_mlx_vlm_inkling_compat_patch,
                    )

                    apply_mlx_vlm_inkling_compat_patch()
                if model_type == "muse_glimmer":
                    from omlx.patches.mlx_vlm_muse_glimmer_compat import (
                        apply_mlx_vlm_muse_glimmer_compat_patch,
                    )

                    apply_mlx_vlm_muse_glimmer_compat_patch()
                if model_type in _HY_V4_MODEL_TYPES:
                    from omlx.patches.hy_v4 import apply_patch as apply_hy_v4_patch

                    apply_hy_v4_patch()
                if model_type == "glm5_next":
                    from omlx.patches.mlx_vlm_glm5_next_compat import (
                        apply_mlx_vlm_glm5_next_compat_patch,
                    )

                    apply_mlx_vlm_glm5_next_compat_patch()
                    if preserve_mtp:
                        from omlx.patches.mlx_vlm_mtp import glm5_next_vlm_runtime

                        glm5_next_vlm_runtime.apply()
            except Exception as patch_err:
                logger.warning(f"mlx-vlm compatibility patch not applied: {patch_err}")

            from mlx_vlm.utils import get_model_and_args, sanitize_weights

            # Apply mlx-vlm MTP sanitize patch so qwen3_5/qwen3_5_moe Model
            # classes keep ``mtp.*`` weights and shift the MTP-specific
            # RMSNorm tensors by +1 (matching mlx_lm_mtp/qwen35_model.py).
            # Without this, oQ output ships raw MTP norm weights, the
            # mlx-lm patched sanitize on load doesn't re-shift (it guards on
            # the unsanitized conv1d marker, which is False after oQ), and
            # the MTP head produces garbage logits — 0% accept rate.
            try:
                from omlx.patches.mlx_vlm_mtp import apply_mlx_vlm_mtp_patch

                apply_mlx_vlm_mtp_patch()
            except Exception as patch_err:
                logger.warning(f"mlx-vlm MTP patch not applied: {patch_err}")

            # Remap language_model.model.visual.* -> vision_tower.* for
            # Qwen3.6-35B-A3B's nested ViT layout. Wraps whichever
            # Model.sanitize is current; no-op when already installed or
            # when upstream mlx-vlm grows the rule itself.
            try:
                from omlx.patches.qwen3_6_nested_visual import (
                    apply_qwen3_6_nested_visual_patch,
                )

                apply_qwen3_6_nested_visual_patch()
            except Exception as patch_err:
                logger.warning(f"qwen3_6 nested-visual patch not applied: {patch_err}")

            model_module, _ = get_model_and_args(config)
            model_config_cls = model_module.ModelConfig
            model_config = model_config_cls.from_dict(config)

            vision_config = model_config.vision_config
            if isinstance(vision_config, dict):
                vision_config = model_module.VisionConfig.from_dict(vision_config)
            text_config = model_config.text_config
            if isinstance(text_config, dict):
                text_config = model_module.TextConfig.from_dict(text_config)

            model_config.vision_config = vision_config
            model_config.text_config = text_config
            # Gemma 4 E2B/E4B carry an audio tower; their sanitize reads
            # audio_config.subsampling_conv_channels, so leaving the dict in
            # place made sanitize raise and the build fall back to raw names.
            audio_config = getattr(model_config, "audio_config", None)
            if isinstance(audio_config, dict) and hasattr(model_module, "AudioConfig"):
                model_config.audio_config = model_module.AudioConfig.from_dict(
                    audio_config
                )

            # Some VLM Model.sanitize implementations (e.g. Gemma 4) drop
            # `audio_tower.*` / `embed_audio.*` weights when `self.audio_tower`
            # is None. Set a truthy sentinel iff the source config carries an
            # `audio_config` so the audio modality survives sanitize and stays
            # in the quantization pipeline.
            has_audio = config.get("audio_config") is not None
            _AUDIO_SENTINEL = object() if has_audio else None
            has_vision = config.get("vision_config") is not None
            sanitize_uses_super = _sanitize_uses_zero_arg_super(model_module.Model)

            def _vlm_sanitize(weights):
                class _Proxy:
                    # The audio-presence guard differs by arch: gemma4 checks
                    # ``self.audio_tower``; gemma4_unified checks
                    # ``self.embed_audio``. Expose BOTH (sentinel iff the source
                    # config carries audio) so sanitize keeps the audio modality
                    # for either. Missing ``embed_audio`` made gemma4_unified's
                    # sanitize raise AttributeError, silently dropping the whole
                    # sanitize pass → oQ shipped raw ``model.``-prefixed keys
                    # that omlx could not load.
                    audio_tower = _AUDIO_SENTINEL
                    embed_audio = _AUDIO_SENTINEL

                    # Runtime mmap models intentionally discard checkpoint PLE
                    # weights because DiskBackedShardedEmbedding reads them
                    # directly. The streaming quantizer still needs those
                    # tensors in the sanitize plan so it can write the compact
                    # affine PLE artifact.
                    _omlx_preserve_qwen4_ple_for_quantization = True

                    # Some sanitizes call sibling instance methods (inkling's
                    # ``self._map_llm_layer`` / ``self._map_experts``) or read
                    # class attributes (``self._ATTN``). Resolve anything the
                    # proxy itself lacks from the model class, binding
                    # functions so ``self`` stays the proxy.
                    def __getattr__(self, name):
                        attr = getattr(model_module.Model, name)
                        if callable(attr):
                            return attr.__get__(self, type(self))
                        return attr

                proxy_cls = _Proxy
                if sanitize_uses_super:
                    # super() needs self to be a model instance (LFM3-Omni).
                    # Skip __init__ so no weights are allocated.
                    proxy_cls = type(
                        "_ModelProxy",
                        (_Proxy, model_module.Model),
                        {"__init__": lambda self: None},
                    )
                proxy = proxy_cls()
                proxy.config = model_config
                if has_vision:
                    # EmbeddingGemma 2 drops vision weights when vision_tower is None.
                    proxy.vision_tower = proxy.embed_vision = object()
                if model_type == "diffusion_gemma":
                    # DiffusionGemma drops vision weights unless
                    # self.model.encoder.vision_tower is set.
                    encoder_proxy = type("_EncoderProxy", (), {})()
                    encoder_proxy.vision_tower = object() if has_vision else None
                    proxy.model = type("_ModelProxy", (), {})()
                    proxy.model.encoder = encoder_proxy
                # Nested-VLM sanitizes (e.g. MiniMax-M3 minimax_m3_vl) read
                # self.language_model.args.{num_hidden_layers,num_local_experts}
                # for MoE expert stacking; expose text_config so proxy-based
                # discovery works without instantiating the full model.
                _lm_proxy = type("_LMProxy", (), {})()
                _lm_proxy.args = text_config
                if model_type == "glm5_next":
                    attention_proxy = type("_AttentionProxy", (), {"embed_q": None})
                    layer_proxy = type(
                        "_LayerProxy",
                        (),
                        {"self_attn": attention_proxy()},
                    )
                    _lm_proxy.model = type(
                        "_ModelProxy",
                        (),
                        {
                            "layers": [
                                layer_proxy()
                                for _ in range(text_config.num_hidden_layers)
                            ]
                        },
                    )()
                    _lm_proxy.sanitize = (
                        lambda weights: model_module.LanguageModel.sanitize(
                            _lm_proxy, weights
                        )
                    )
                    _vision_proxy = type("_VisionProxy", (), {})()
                    _vision_proxy.sanitize = (
                        lambda weights: model_module.VisionModel.sanitize(weights)
                    )
                    proxy.vision_model = _vision_proxy
                proxy.language_model = _lm_proxy
                # Model.sanitize is an instance method (self, weights) for most
                # VLMs, but a @staticmethod (weights) for the DeepSeek-OCR family
                # (deepseekocr / unlimited_ocr). Dispatch on the arg count so the
                # proxy is only passed when sanitize actually takes a self.
                _san = model_module.Model.sanitize
                _san_argc = getattr(getattr(_san, "__code__", None), "co_argcount", 2)
                if _san_argc >= 2:
                    w = _san(proxy, weights)
                else:
                    w = _san(weights)

                # Not every model package re-exports its tower classes
                # (inkling's __init__ has no VisionModel); a missing class
                # simply has no per-tower sanitize to run.
                vision_cls = getattr(model_module, "VisionModel", None)
                if vision_cls is not None and model_type != "glm5_next":
                    w = sanitize_weights(vision_cls, w, vision_config)
                language_cls = getattr(model_module, "LanguageModel", None)
                if language_cls is not None and model_type != "glm5_next":
                    w = sanitize_weights(language_cls, w, text_config)
                return w

            if model_type == "glm5_next":
                from mlx_vlm.models.glm5_next.language import (
                    glm5_next_cast_predicate,
                )

                _vlm_sanitize._omlx_cast_predicate = glm5_next_cast_predicate
            if model_type in _HY_V4_MODEL_TYPES:
                _vlm_sanitize._omlx_cast_predicate = model_module.cast_predicate
            if model_type in ("minimax_m3", "minimax_m3_vl"):
                # Take the predicate from the language module the config
                # resolved to. Importing it by name could load upstream
                # mlx-vlm's module of the same name ahead of the vendored one.
                language_cls = getattr(model_module, "LanguageModel", None)
                language = sys.modules.get(getattr(language_cls, "__module__", ""))
                predicate = getattr(language, "cast_predicate", None)
                if predicate is not None:
                    _vlm_sanitize._omlx_cast_predicate = predicate

            logger.info(
                f"Using mlx-vlm full sanitize chain for "
                f"{model_module.Model.__name__} "
                f"(preserves vision{', audio' if has_audio else ''} weights)"
            )
            return _vlm_sanitize
        except Exception as e:
            logger.warning(f"mlx-vlm sanitizer not available for a VLM config: {e}")

    try:
        if config.get("model_type") == "glm_moe_dsa":
            try:
                from omlx.patches.glm_moe_dsa import apply_glm_moe_dsa_patch

                apply_glm_moe_dsa_patch()
            except Exception as patch_err:
                logger.warning(f"glm_moe_dsa patch not applied: {patch_err}")

        # DeepSeek-V4 isn't in stock mlx-lm — its model class is injected
        # into ``sys.modules`` by oMLX's base patch. Trigger that here so
        # ``_get_classes(config)`` for deepseek_v4* model types succeeds.
        # No-op for other model types.
        if str(config.get("model_type", "")).startswith("deepseek_v4"):
            try:
                from omlx.patches.deepseek_v4 import apply_deepseek_v4_patch

                apply_deepseek_v4_patch()
            except Exception as patch_err:
                logger.warning(f"deepseek_v4 base patch not applied: {patch_err}")

        # Laguna is likewise vendored into ``sys.modules`` by its pre-load
        # patch; register it so sanitizer/proxy builds resolve the class.
        if config.get("model_type") == "laguna":
            try:
                from omlx.patches.laguna import apply_laguna_patch

                apply_laguna_patch()
            except Exception as patch_err:
                logger.warning(f"laguna patch not applied: {patch_err}")

        # Hy3 is vendored into ``sys.modules`` like Laguna, but its published
        # Hy-MT2 checkpoints also use the legacy root-level ``rope_theta``
        # schema. Sanitizer/proxy discovery consumes this in-memory config
        # directly (without ``mlx_lm.utils.load_config``), so register the
        # model and normalize the schema before ``ModelArgs.from_dict``.
        if config.get("model_type") == "hy_v3":
            try:
                from omlx.patches.hy_v3 import apply_hy_v3_patch
                from omlx.utils.model_loading import normalize_hy_v3_rope_config

                normalize_hy_v3_rope_config(config)
                apply_hy_v3_patch()
            except Exception as patch_err:
                logger.warning(f"hy_v3 patch not applied: {patch_err}")

        if config.get("model_type") in {"mimo_v2", "mimo_v2_flash"}:
            try:
                from omlx.patches.mimo_v2 import apply_mimo_v2_patch

                apply_mimo_v2_patch()
            except Exception as patch_err:
                logger.warning(f"mimo_v2 patch not applied: {patch_err}")

        if config.get("model_type") == "bailing_hybrid":
            try:
                from omlx.patches.bailing_hybrid import apply_bailing_hybrid_patch

                apply_bailing_hybrid_patch()
            except Exception as patch_err:
                logger.warning(f"bailing_hybrid patch not applied: {patch_err}")

        # Apply mlx-lm MTP patch so the patched __init__/sanitize handle
        # mtp.* tensors correctly. Idempotent — apply() is a no-op once
        # patched.
        try:
            from omlx.patches.mlx_lm_mtp import (
                apply_mlx_lm_mtp_patch,
                is_mtp_active,
                set_mtp_active,
            )

            apply_mlx_lm_mtp_patch()
            _have_mtp_patch = True
        except Exception as patch_err:
            logger.warning(f"mlx-lm MTP patch not applied: {patch_err}")
            _have_mtp_patch = False

        model_class, model_args_class = _get_classes(config)
        args = model_args_class.from_dict(config)

        # Force MTP active during model instantiation so the patched
        # ``__init__`` attaches ``self.mtp``. With ``self.mtp`` attached,
        # the patched ``Model.sanitize`` keeps ``mtp.*`` weights and applies
        # the +1 RMSNorm shift to MTP norms (matching backbone). Without
        # this, mtp.* would be stripped and MTP norms would never receive
        # the shift, producing 0% accept rate after quantization.
        if _have_mtp_patch:
            prev_active = is_mtp_active()
            try:
                set_mtp_active(True)
                model = model_class(args)
            finally:
                set_mtp_active(prev_active)
        else:
            model = model_class(args)

        if hasattr(model, "sanitize"):
            logger.info(
                f"Using mlx-lm {model_class.__name__}.sanitize() "
                f"for weight transformation"
            )
            bound_sanitize = model.sanitize

            def _sanitize(weights):
                return bound_sanitize(weights)

            # Expose the model's cast predicate (key -> bool, False = keep
            # the source dtype) so the streaming loop can skip the target
            # dtype cast for tensors the model declares non-castable
            # (e.g. DeepSeek V4 attn_sink / hyper-connection tables).
            _sanitize._omlx_cast_predicate = getattr(model, "cast_predicate", None)
            return _sanitize
    except Exception as e:
        logger.warning(f"Could not build model sanitizer: {e}")

    return None


_SIDECAR_PATTERNS = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "tiktoken.model",
    "generation_config.json",
    "chat_template.json",
    "chat_template.jinja",
    "added_tokens.json",
    "merges.txt",
    "vocab.json",
)

# Processor configs describe image / audio preprocessing. A text-only
# conversion has no vision or audio weights, so copying these advertises an
# input the artifact cannot accept.
_MULTIMODAL_SIDECAR_PATTERNS = (
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
)


def _holds_chat_template(path: Path) -> bool:
    """Whether a processor config carries a chat template inline.

    Current Transformers writes chat templates to their own file, but older
    processor repos keep one under a ``chat_template`` key inside
    ``processor_config.json`` / ``preprocessor_config.json``, and Transformers
    still honours it on load. Such a file has to be kept even for a text-only
    output, because dropping it would silently take the model's chat template
    with it.

    An unreadable or non-JSON file counts as carrying one: preserving a file
    we cannot parse is the cheaper mistake.
    """
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return True
        return data.get("chat_template") is not None
    except (OSError, ValueError):
        return True


# Sidecars are copied with shutil.copy (contents and mode), not copy2 or
# copytree: files on SMB shares carry SF_ARCHIVED, which only root may set.
def _copy_sidecar_tree(src: Path, dst: Path) -> None:
    for path in src.rglob("*"):
        if path.is_file():
            target = dst / path.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, target)


def _sidecar_is_merged(source: Path, sidecar: Path) -> bool:
    """Whether the source's own shards already carry the sidecar file."""
    return sidecar.parent == source.resolve() or any(
        f.resolve() == sidecar for f in _source_weight_files(source)
    )


def _optiq_vision_sidecar(source: Path) -> Path | None:
    """The config-declared OptiQ vision sidecar inside ``source``, if any.

    Returns None when ``config.json`` declares no sidecar. A declaration that
    points outside the model directory or to a non-``.safetensors`` file
    raises ``ValueError``; a missing file raises ``FileNotFoundError``, as
    serving's resolver does.
    """
    try:
        config = json.loads((source / "config.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    declared = config.get("optiq_vision")
    if not isinstance(declared, dict):
        return None
    relative = declared.get("sidecar")
    if not isinstance(relative, str) or not relative:
        return None
    root = source.resolve()
    sidecar = (root / relative).resolve()
    try:
        sidecar.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            "OptiQ vision sidecar must stay inside the model directory: " f"{relative}"
        ) from exc
    if sidecar.suffix != ".safetensors":
        raise ValueError(f"OptiQ vision sidecar must be a safetensors file: {sidecar}")
    if not sidecar.is_file():
        raise FileNotFoundError(f"OptiQ vision sidecar not found: {sidecar}")
    return sidecar


def _normalize_optiq_vision_in_config(config: dict, source: Path) -> None:
    """Rebase a declared OptiQ sidecar into the output, or drop a root one."""
    declared = config.get("optiq_vision")
    if not isinstance(declared, dict):
        return
    sidecar = _optiq_vision_sidecar(source)
    if sidecar is None:
        return
    root = source.resolve()
    if _sidecar_is_merged(source, sidecar):
        config.pop("optiq_vision", None)
        return
    config["optiq_vision"] = {
        **declared,
        "sidecar": sidecar.relative_to(root).as_posix(),
    }


def _copy_model_sidecars(
    source: Path, output: Path, *, text_only: bool = False, model_type: str = ""
) -> None:
    """Copy tokenizer/processor sidecar files needed to load the output.

    ``text_only`` skips the multimodal processor configs, matching the
    modality metadata that :func:`_normalize_text_only_in_config` drops from
    the output config. A processor config that carries an inline chat
    template is kept regardless, since that template is not modality
    metadata and may be the only copy. A config-declared OptiQ vision
    sidecar is copied from its subdirectory unless ``text_only``; a root-level
    sidecar is not copied, and :func:`_normalize_optiq_vision_in_config` drops
    its declaration.
    """
    for pattern in _SIDECAR_PATTERNS:
        for src_file in source.glob(pattern):
            shutil.copy(src_file, output / src_file.name)

    for pattern in _MULTIMODAL_SIDECAR_PATTERNS:
        for src_file in source.glob(pattern):
            if text_only and not _holds_chat_template(src_file):
                continue
            shutil.copy(src_file, output / src_file.name)

    for py_file in source.glob("*.py"):
        shutil.copy(py_file, output / py_file.name)

    if not text_only:
        sidecar = _optiq_vision_sidecar(source)
        if sidecar is not None and not _sidecar_is_merged(source, sidecar):
            destination = output / sidecar.relative_to(source.resolve())
            if destination.exists():
                raise ValueError(
                    f"OptiQ vision sidecar would overwrite existing file: {destination}"
                )
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sidecar, destination)

    compat = source / "tokenizer-compat"
    if compat.is_dir():
        _copy_sidecar_tree(compat, output / compat.name)

    # LFM3 speech decoding loads its codec separately from the model weights.
    if not text_only and model_type == "lfm3_omni":
        for name in ("audio_tokenizer", "audio_detokenizer"):
            codec = source / name
            if codec.is_dir():
                _copy_sidecar_tree(codec, output / name)


def _copy_bundled_drafts(source: Path, output: Path) -> None:
    """Copy a bundled speculative draft checkpoint next to the output.

    MiniMax M3.1 ships its DSpark draft in ``dspark/``. The draft stays in its
    source precision: it is small and only affects draft acceptance.
    """
    draft = minimax_dspark.bundled_dspark_path(source)
    if draft is not None:
        _copy_sidecar_tree(draft, output / draft.name)


def _build_non_quantizable_set(config: dict) -> set:
    """Find module paths with 2D weights that lack to_quantized() support.

    Loads the model class (without real weights) and walks the module tree.
    Modules like ScaledLinear in Gemma 4 have a weight attribute but no
    to_quantized(), so they cannot be loaded as QuantizedLinear after
    quantization. Returns empty set if the model class cannot be loaded.
    """
    try:
        model_class, model_args_class = _get_classes(config)
        args = model_args_class.from_dict(config)
        model = model_class(args)

        result = set()
        for path, module in tree_flatten(
            model.leaf_modules(), is_leaf=nn.Module.is_module
        ):
            if hasattr(module, "weight") and not hasattr(module, "to_quantized"):
                if inkling2_layout.is_expert_carrier(module):
                    continue
                if getattr(module.weight, "ndim", 0) >= 2:
                    result.add(_normalize_quant_path(path))

        if result:
            logger.info(
                "Non-quantizable modules (no to_quantized): "
                + ", ".join(sorted(result))
            )
        return result
    except Exception as e:
        logger.debug(f"Could not build non-quantizable set: {e}")
        return set()


def _is_mtp_protected_tensor(name: str) -> bool:
    """Tensors inside the MTP head that must stay in full precision.

    Aggressive quantization of the MTP head's fusion projection or final
    hyper-head collapses draft acceptance to ~0% (oQ4 of an MTP-preserved
    Qwen3.5-27B accepted 0/157 cycles). PR 990 protects ``mtp.fc`` for
    Qwen3.5/3.6; PR 15's DeepSeek-V4 ``MTPBlock`` exposes the same
    semantics under different names (``e_proj`` + ``h_proj`` for the
    embedding/hidden fusion; ``hc_head.*`` for the final projection);
    GLM-5.2's ``GlmMTPBlock`` calls it ``eh_proj``. All of these stay in
    full precision; the MTP block's internal decoder block (attn/ffn)
    gets the same quantization as the backbone's other layers.
    """
    if not _is_mtp_tensor(name):
        return False
    # Qwen3.5/3.6 fusion projection
    if name.endswith("mtp.fc.weight") or ".mtp.fc.weight" in name:
        return True
    # DeepSeek-V4 / GLM-5.2 MTP block fusion projections. Embedded DSpark
    # combines target-layer taps through main_proj instead of e_proj/h_proj.
    if name.endswith(
        (".e_proj.weight", ".h_proj.weight", ".eh_proj.weight", ".main_proj.weight")
    ):
        return True
    # DeepSeek-V4 HyperHead final projection (sanitized form has the dot;
    # the raw-HF form arrives as ``hc_head_<param>`` and we cover both).
    if ".hc_head." in name:
        return True
    if (
        name.endswith(".hc_head_fn")
        or name.endswith(".hc_head_base")
        or name.endswith(".hc_head_scale")
    ):
        return True
    # DSpark's rank-R Markov transition is added directly to draft logits;
    # quantizing it can change every proposal distribution. The confidence
    # head is tiny and precision-sensitive, so neither is worth compressing.
    if ".markov_head." in name or ".confidence_head." in name:
        return True
    return False


def _get_predicate_bits(
    tensor_name: str, config: dict, oq_level: int, group_size: int
) -> tuple:
    """Get quantization bits, group_size, and mode for a tensor.

    Returns:
        (bits, group_size, mode) or (None, None, None) if not quantized.
    """
    # See _is_mtp_protected_tensor for why these tensors stay full precision.
    if _is_mtp_protected_tensor(tensor_name):
        return None, None, None

    base_bits = _base_bits_for_level(oq_level)

    # Qwen4-Exp's PLE rows are 160 elements wide, so the default group size
    # 64 leaves the 100 GB N-gram table unquantized. Keep the table uniform
    # and use the group-32 layout published by existing Qwen4-Exp
    # quantizations. Embeddings have no input-channel imatrix entry; the
    # streaming loop deliberately applies ordinary affine quantization.
    if (
        _is_qwen4_exp_ngram_embedding_tensor(tensor_name, config)
        or (
            config.get("model_type") == "deepseek_v41"
            and ".engram.embed" in tensor_name
        )
        or _is_hy_v4_engram_table(tensor_name, config)
    ):
        return _offload_table_bits(oq_level), _QWEN4_EXP_NGRAM_GROUP_SIZE, "affine"

    result = universal_quant_predicate(tensor_name, None, config, oq_level)
    if result is False:
        return None, None, None
    if isinstance(result, dict):
        bits = result.get("bits", base_bits)
        gs = result.get("group_size", group_size)
        mode = result.get("mode", _mode_for_bits(bits))
        if _is_mtp_tensor(tensor_name):
            raised = _mtp_bits_override(bits)
            if raised != bits:
                # Floor lift re-derives mode and group size; unchanged bits
                # keep the predicate's choice (e.g. mxfp8 head projections).
                bits, mode = raised, _mode_for_bits(raised)
                gs = _gs_for_mode(raised, group_size)
        return bits, gs, mode
    bits = base_bits
    if _is_mtp_tensor(tensor_name):
        bits = _mtp_bits_override(bits)
    return bits, _gs_for_mode(bits, group_size), _mode_for_bits(bits)


# Minimum bits for quantized MTP-head tensors. Sub-4-bit oQ levels drag the
# head down with the trunk (DeepSeek-V4 oQ2.5e stored its head's routed
# experts and attention at 2-bit gs64), but the head only shapes drafts —
# every emitted token is trunk-verified — so its footprint (~2 GB on
# DeepSeek-V4-Flash, ~15 MB on Qwen3.6) buys draft acceptance directly and
# costs almost nothing relative to the model.
_MTP_MIN_BITS = 4


def _mtp_bits_override(bits: int) -> int:
    if bits and bits < _MTP_MIN_BITS:
        return _MTP_MIN_BITS
    return bits


def _mode_for_bits(bits: int) -> str:
    """Select quantization mode. Always affine to minimize kernel combos."""
    return "affine"


def _gs_for_mode(bits: int, default_gs: int) -> int:
    """Get group_size. Always default to minimize kernel combos."""
    return default_gs


# --- chunked-quantize helpers (added for Qwen3.5-397B) ---------------------
import numpy as _np


def _metal_max_buffer_bytes() -> int:
    try:
        info = mx.device_info()
    except AttributeError:
        try:
            info = mx.metal.device_info()
        except Exception:
            return 1 << 30
    except Exception:
        return 1 << 30
    return int(info.get("max_buffer_length", 1 << 30))


_METAL_MAX_BUFFER = _metal_max_buffer_bytes()
_QUANTIZE_CHUNK_BYTES = max(1 << 20, _METAL_MAX_BUFFER // 4)
# The most weights a format's encode is given in one call: MLX indexes an
# array's elements with 32-bit integers.
_LAUNCH_WEIGHTS = 1 << 30
_LOAD_CHUNK_BYTES = max(1 << 20, _METAL_MAX_BUFFER // 2)


class _VirtualTensor(NamedTuple):
    """A logical tensor produced on demand from hidden on-disk sources."""

    shape: tuple
    dtype: str
    materialize: Callable
    hides: tuple
    # Optional packed source form: ``load_packed()`` returns (weight, scales)
    # in the mlx format that ``quant_info`` describes, so the quantizer can
    # pass the source through instead of re-quantizing the materialized value.
    quant_info: dict | None = None
    load_packed: Callable | None = None


class _LazyTensorIndex:
    _DTYPE_BYTES = {
        "BF16": 2,
        "F16": 2,
        "F32": 4,
        "F64": 8,
        "I8": 1,
        "U8": 1,
        "I16": 2,
        "U16": 2,
        "I32": 4,
        "U32": 4,
        "I64": 8,
        "U64": 8,
        "BOOL": 1,
        "F8_E4M3": 1,
        "F8_E5M2": 1,
        "F8_E8M0": 1,
    }

    def __init__(
        self,
        weight_files,
        *,
        allow_mxfp8_scale_inv_passthrough: bool = False,
        config: dict | None = None,
    ):
        self._allow_mxfp8_scale_inv_passthrough = allow_mxfp8_scale_inv_passthrough
        self._mimo_mxfp4 = bool(
            config
            and config.get("model_type") in {"mimo_v2", "mimo_v2_flash"}
            and (config.get("quantization_config") or {}).get("store_dtype") == "mxfp4"
        )
        self._modelopt_nvfp4_experts = bool(
            config and _is_muse_spark_modelopt_nvfp4(config)
        )
        self._ernie5_5 = bool(config and config.get("model_type") == "ernie5_5_moe")
        self._index = {}
        for sf_path in weight_files:
            with open(sf_path, "rb") as f:
                hlen = _struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(hlen))
                data_offset = 8 + hlen
                for k, meta in header.items():
                    if k == "__metadata__":
                        continue
                    self._index[k] = (
                        sf_path,
                        data_offset,
                        meta["data_offsets"][0],
                        meta["data_offsets"][1],
                        tuple(meta["shape"]),
                        meta["dtype"],
                    )
        self._fp8_pairs = {}
        self._fp8_scale_keys = set()
        self._src_quant = {}
        # Virtual tensors: logical keys computed on demand from one or more
        # on-disk tensors, for layouts the model's sanitize would otherwise
        # have to restructure (see patches/virtual_tensors.py). ``_hidden``
        # holds the source keys they consume; those leave the logical view.
        self._virtual: dict[str, _VirtualTensor] = {}
        self._hidden = set()
        # Eager replacements written back by a caller (e.g. an eager
        # sanitize). Always present so the view methods need no guards.
        self._overrides: dict = {}
        self._discover_fp8_pairs()
        self._register_virtual_tensors(config)

    def _register_virtual_tensors(self, config):
        """Let model-specific registrars declare virtual tensors.

        Deliberately not guarded: a registrar that recognises this checkpoint
        but cannot make sense of its geometry must abort the run rather than
        leave the original layout in place, which would quantize silently
        wrong weights.
        """
        if not config:
            return
        from .patches.virtual_tensors import register_virtual_tensors

        register_virtual_tensors(self, config)

    def register_virtual(
        self,
        key,
        shape,
        dtype,
        materializer,
        *,
        hides=(),
        quant_info=None,
        load_packed=None,
    ):
        """Declare ``key`` as produced on demand by ``materializer``.

        ``shape``/``dtype`` describe the logical tensor as sanitize and the
        quantization planner should see it (safetensors dtype spelling, e.g.
        ``"BF16"``). ``hides`` lists the on-disk keys it is derived from; they
        stay readable via :meth:`load_source` but disappear from the logical
        view so sanitize never sees the pre-restructure layout.

        ``quant_info`` and ``load_packed`` describe an optional packed form
        that can be passed through like a native mxfp4/mxfp8 source pair.
        """
        if (quant_info is None) != (load_packed is None):
            raise ValueError("quant_info and load_packed must be given together")
        self._virtual[key] = _VirtualTensor(
            tuple(shape), dtype, materializer, tuple(hides), quant_info, load_packed
        )
        self._hidden.update(hides)
        if quant_info is not None:
            self._src_quant[key] = dict(quant_info)

    def materialize_virtual(self, key):
        """Produce a virtual tensor's value."""
        return self._virtual[key].materialize()

    def _forget_virtual(self, key) -> None:
        """Drop a virtual tensor, and un-hide sources nothing else claims.

        Removal has to undo the hiding too, or a deleted virtual key would
        leave its sources permanently invisible: they would be readable via
        :meth:`load_source` but absent from every enumeration.
        """
        entry = self._virtual.pop(key, None)
        if entry is None:
            return
        if entry.quant_info is not None:
            self._src_quant.pop(key, None)
        still_hidden = set()
        for other in self._virtual.values():
            still_hidden.update(other.hides)
        for src in entry.hides:
            if src not in still_hidden:
                self._hidden.discard(src)

    def source_shape(self, key):
        """On-disk shape of ``key``, or None when absent.

        Reads the safetensors header only — visibility and pairing are
        ignored, so registrars can inspect keys they are about to hide.
        """
        meta = self._index.get(key)
        return None if meta is None else meta[4]

    def source_dtype(self, key):
        """Safetensors dtype spelling for ``key``, or None when absent.

        Model-specific virtual-tensor registrars use this alongside
        :meth:`source_shape` to distinguish packed storage from an already
        materialized floating-point checkpoint without reading tensor data.
        """
        meta = self._index.get(key)
        return None if meta is None else meta[5]

    def load_source(self, key):
        """Load an on-disk tensor verbatim, bypassing fp8 pairing."""
        return self._load_raw(key)

    def _discover_fp8_pairs(self):
        seen = set()
        for k in list(self._index):
            if k.endswith("_scale_inv"):
                wk = k[: -len("_scale_inv")]
                if (
                    wk in self._index
                    and wk not in seen
                    and self._index[wk][5] in _FP8_WEIGHT_DTYPES
                ):
                    self._fp8_pairs[wk] = k
                    seen.add(wk)
            elif k.endswith(".scale"):
                wk = k[: -len(".scale")] + ".weight"
                if (
                    wk in self._index
                    and wk not in seen
                    and self._index[wk][5] in _FP8_WEIGHT_DTYPES
                ):
                    self._fp8_pairs[wk] = k
                    seen.add(wk)
            elif k.endswith(".weight_scale"):
                # compressed-tensors float-quantized (e.g. Laguna FP8):
                # X.weight (F8_E4M3) + X.weight_scale (f32 block scales).
                wk = k[: -len("_scale")]
                if (
                    wk in self._index
                    and wk not in seen
                    and (
                        self._index[wk][5] in _FP8_WEIGHT_DTYPES
                        or (self._mimo_mxfp4 and self._index[wk][5] == "U8")
                    )
                ):
                    self._fp8_pairs[wk] = k
                    seen.add(wk)
            elif self._modelopt_nvfp4_experts and k.endswith("_weight_scale"):
                # Muse Spark fused experts: X (U8 E2M1 pairs) + X_weight_scale
                # (E4M3 block scales). X_weight_scale_2 stays a plain tensor.
                wk = k[: -len("_weight_scale")]
                if wk in self._index and wk not in seen and self._index[wk][5] == "U8":
                    self._fp8_pairs[wk] = k
                    seen.add(wk)
        self._fp8_scale_keys = set(self._fp8_pairs.values())
        for wk, sk in self._fp8_pairs.items():
            info = self._classify_pair(wk, sk)
            if info is not None:
                self._src_quant[wk] = info
        if self._fp8_pairs:
            logger.info(
                f"FP8 on-the-fly dequant: {len(self._fp8_pairs)} weight+scale pairs detected"
            )

    def _classify_pair(self, wk, sk):
        """Classify a weight+scale pair into an mlx-native quantized format.

        Returns a dict {kind, bits, group_size, mode} when the pair can be
        passed through to the output in mlx packed form (mxfp4/mxfp8), or
        None for layouts we only support via dequantization (E5M2, float
        scales, plain int8 block quant, _scale_inv pairs, ...).
        """
        w_shape, w_dtype = self._index[wk][4], self._index[wk][5]
        s_shape, s_dtype = self._index[sk][4], self._index[sk][5]
        if self._modelopt_nvfp4_experts and sk.endswith("_weight_scale"):
            cols = w_shape[-1] * 2
            if (
                w_dtype != "U8"
                or s_dtype != "F8_E4M3"
                or cols % 16
                or tuple(s_shape) != (*w_shape[:-1], cols // 16)
            ):
                raise ValueError(f"Invalid ModelOpt NVFP4 weight/scale pair: {wk}")
            # The E2M1 nibbles and E4M3 bytes are MLX's nvfp4 layout as-is.
            return {"kind": "nvfp4", "bits": 4, "group_size": 16, "mode": "nvfp4"}
        if len(w_shape) != 2 or len(s_shape) != 2:
            return None
        rows, cols = w_shape
        if self._mimo_mxfp4 and sk.endswith(".weight_scale") and w_dtype == "U8":
            if s_dtype != "U8" or cols % 16 or tuple(s_shape) != (rows, cols // 16):
                raise ValueError(f"Invalid MiMo MXFP4 weight/scale pair: {wk}")
            return {"kind": "mxfp4", "bits": 4, "group_size": 32, "mode": "mxfp4"}
        # MiniMax MXFP8 checkpoints store E8M0 exponent bytes under the
        # ``weight_scale_inv`` suffix even though the model sanitizer passes
        # them directly to MLX as ``.scales``. Enable this only from an
        # explicit MiniMax+MXFP8 config so ordinary vLLM scale-inverse FP8
        # checkpoints retain the conservative dequantize/requantize path.
        if (
            self._allow_mxfp8_scale_inv_passthrough
            and sk.endswith(".weight_scale_inv")
            and w_dtype == "F8_E4M3"
            and s_dtype == "U8"
            and cols % 32 == 0
            and cols % 4 == 0
            and tuple(s_shape) == (rows, cols // 32)
        ):
            return {
                "kind": "minimax_mxfp8",
                "bits": 8,
                "group_size": 32,
                "mode": "mxfp8",
            }
        if self._ernie5_5 and sk.endswith("_scale_inv"):
            if w_dtype == "F8_E4M3" and s_dtype == "F32":
                return {
                    "kind": "fp8_ue8m0",
                    "bits": 8,
                    "group_size": 32,
                    "mode": "mxfp8",
                }
        elif not sk.endswith(".scale"):
            return None
        # FP4-packed experts (DeepSeek V4): int8 bytes carry 2 fp4 values
        # each, e8m0 scale per 32 logical values -> 16 bytes per group.
        if (
            w_dtype == "I8"
            and s_dtype == "F8_E8M0"
            and cols % 16 == 0
            and tuple(s_shape) == (rows, cols // 16)
        ):
            return {"kind": "mxfp4", "bits": 4, "group_size": 32, "mode": "mxfp4"}
        # FP8 block quant (e4m3 weight, e8m0 block scale): representable as
        # mxfp8 g32 after expanding the block scale per 32-column group.
        if (
            w_dtype == "F8_E4M3"
            and s_dtype == "F8_E8M0"
            and s_shape[0] > 0
            and s_shape[1] > 0
            and rows % s_shape[0] == 0
            and cols % s_shape[1] == 0
            and (cols // s_shape[1]) % 32 == 0
            and cols % 4 == 0
        ):
            return {"kind": "fp8_block", "bits": 8, "group_size": 32, "mode": "mxfp8"}
        return None

    def _dequant_one(self, wk):
        sk = self._fp8_pairs[wk]
        w_meta = self._index[wk]
        s_meta = self._index[sk]
        w_lt = _LazyTensor(
            w_meta[0], w_meta[1], w_meta[2], w_meta[3], w_meta[4], w_meta[5]
        )
        s_lt = _LazyTensor(
            s_meta[0], s_meta[1], s_meta[2], s_meta[3], s_meta[4], s_meta[5]
        )
        weight_raw = w_lt.load()
        scale_raw = s_lt.load()
        mx.eval(weight_raw, scale_raw)
        info = self._src_quant.get(wk)
        if info is not None and info["kind"] == "mxfp4":
            # FP4-packed: reinterpret bytes as the mlx mxfp4 packed layout
            # and let mx.dequantize unpack (e8m0 uint8 scales, group 32).
            weight = mx.dequantize(
                weight_raw.view(mx.uint32),
                scale_raw,
                None,
                group_size=32,
                bits=4,
                mode="mxfp4",
            ).astype(mx.bfloat16)
        elif info is not None and info["kind"] == "nvfp4":
            # Block-scaled values only: the per-tensor scale is a separate
            # checkpoint tensor that the model applies at run time. E2M1 x
            # E4M3 products are exact in BF16.
            weight = mx.dequantize(
                weight_raw.view(mx.uint32),
                scale_raw,
                None,
                group_size=16,
                bits=4,
                mode="nvfp4",
            ).astype(mx.bfloat16)
        else:
            weight = _block_dequant_fp8(weight_raw, scale_raw, w_meta[5], s_meta[5])
        del weight_raw, scale_raw
        mx.clear_cache()
        return weight

    def _load_packed(self, wk):
        """Load a passthrough-capable pair in mlx packed quantized form.

        Returns (weight, scales): uint32-packed weight plus uint8 e8m0
        scales matching the pair's {bits, group_size, mode} from
        source_quant_info. fp8_block scales are expanded from per-block to
        per-32-column-group, mirroring the model sanitize's repeat expansion.
        """
        virtual = self._virtual.get(wk)
        if virtual is not None and virtual.load_packed is not None:
            return virtual.load_packed()
        sk = self._fp8_pairs[wk]
        info = self._src_quant[wk]
        weight_raw = self._load_raw(wk)
        scale_raw = self._load_raw(sk)
        packed = weight_raw.view(mx.uint32)
        if info["kind"] == "fp8_block":
            rows, cols = self._index[wk][4]
            sm, sn = self._index[sk][4]
            row_rep = rows // sm
            col_rep = (cols // 32) // sn
            if col_rep > 1:
                scale_raw = mx.repeat(scale_raw, col_rep, -1)
            if row_rep > 1:
                scale_raw = mx.repeat(scale_raw, row_rep, 0)
        elif info["kind"] == "fp8_ue8m0":
            packed, scale_raw, exact = ernie5_5_repack(weight_raw, scale_raw)
            if not exact.item():
                raise ValueError(f"FP8 block scales of {wk} are not powers of two")
        mx.eval(packed, scale_raw)
        return packed, scale_raw

    def source_quant_info(self, key):
        """Pre-quantized source metadata for a weight key, or None."""
        return self._src_quant.get(key)

    def _is_visible(self, k):
        return k not in self._fp8_scale_keys and k not in self._hidden

    def logical_metadata(self):
        """Metadata for plan discovery: FP8 weights report as BF16, scale keys hidden."""
        result = {}
        for k, meta in self._index.items():
            if not self._is_visible(k):
                continue
            shape, dtype = meta[4], meta[5]
            if k in self._fp8_pairs:
                dtype = "BF16"
                info = self._src_quant.get(k)
                if info is not None and info["kind"] in ("mxfp4", "nvfp4"):
                    # FP4-packed bytes: logical width is 2 values per byte.
                    shape = (*shape[:-1], shape[-1] * 2)
            result[k] = (shape, dtype)
        for k, entry in self._virtual.items():
            result[k] = (entry.shape, entry.dtype)
        return result

    def __iter__(self):
        """The logical key set: visible on-disk keys, then virtual, then
        overrides, each name yielded once.

        The single statement of that rule. ``keys``, ``__len__`` and
        ``items`` all derive from it so a new logical-key source cannot be
        added to some enumerations and forgotten in others.
        """
        seen = set()
        for k in self._index:
            if self._is_visible(k):
                seen.add(k)
                yield k
        for k in self._virtual:
            if k not in seen:
                seen.add(k)
                yield k
        for k in self._overrides:
            if k not in seen:
                yield k

    def keys(self):
        return list(self)

    def __len__(self):
        return sum(1 for _ in self)

    def __contains__(self, k):
        if k in self._index and self._is_visible(k):
            return True
        return k in self._virtual or k in self._overrides

    def nbytes(self):
        # Bytes we will actually read off disk. Hidden keys still count —
        # they back virtual tensors and are read on demand — while scale
        # keys stay excluded because they fold into their weight.
        return sum(
            e - s
            for k, (_, _, s, e, _, _) in self._index.items()
            if k not in self._fp8_scale_keys
        )

    def _load_raw(self, key):
        sf_path, data_offset, start, end, shape, dtype = self._index[key]
        lt = _LazyTensor(sf_path, data_offset, start, end, shape, dtype)
        return lt.load()

    def __getitem__(self, key):
        if key in self._overrides:
            return self._overrides[key]
        if key in self._virtual:
            return self.materialize_virtual(key)
        if key not in self._index:
            raise KeyError(key)
        if key in self._fp8_pairs:
            return self._dequant_one(key)
        return self._load_raw(key)

    def items(self):
        # Snapshot the key set: consumers (eager sanitize) mutate while
        # iterating, and materializing is what makes this worth streaming.
        for k in list(self):
            yield k, self[k]
            mx.clear_cache()

    def get(self, key, default=None):
        if key in self:
            return self[key]
        return default

    def __setitem__(self, key, value):
        self._overrides[key] = value
        self._index.pop(key, None)
        self._fp8_pairs.pop(key, None)
        self._src_quant.pop(key, None)
        self._forget_virtual(key)

    def __delitem__(self, key):
        if key in self._fp8_pairs:
            sk = self._fp8_pairs.pop(key)
            self._fp8_scale_keys.discard(sk)
            self._index.pop(sk, None)
        self._forget_virtual(key)
        self._index.pop(key, None)
        self._src_quant.pop(key, None)
        self._overrides.pop(key, None)

    def update(self, other):
        if hasattr(other, "items"):
            for k, v in other.items():
                self[k] = v
        else:
            for k, v in other:
                self[k] = v

    def pop(self, key, *default):
        if key in self._overrides:
            return self._overrides.pop(key)
        if key in self._virtual:
            result = self.materialize_virtual(key)
            self._forget_virtual(key)
            return result
        if key not in self._index:
            if default:
                return default[0]
            raise KeyError(key)
        if key in self._fp8_pairs:
            result = self._dequant_one(key)
            sk = self._fp8_pairs.pop(key)
            self._fp8_scale_keys.discard(sk)
            self._src_quant.pop(key, None)
            self._index.pop(key, None)
            self._index.pop(sk, None)
            return result
        sf_path, data_offset, start, end, shape, dtype = self._index.pop(key)
        lt = _LazyTensor(sf_path, data_offset, start, end, shape, dtype)
        arr = lt.load()
        mx.eval(arr)
        return arr


class _LazyTensor:
    def __init__(self, sf_path, data_offset, start, end, shape, dtype):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self._sf_path = sf_path
        self._data_offset = data_offset
        self._start = start
        self._end = end
        self._dtype = dtype
        self._bpe = _LazyTensorIndex._DTYPE_BYTES.get(dtype, 2)
        self._epr = 1
        for d in self.shape[1:]:
            self._epr *= d
        self._bpr = self._epr * self._bpe

    @property
    def size(self):
        s = 1
        for d in self.shape:
            s *= d
        return s

    @property
    def nbytes(self):
        return self._end - self._start

    _SF_TO_MLX = {
        "BF16": mx.bfloat16,
        "F16": mx.float16,
        "F32": mx.float32,
        "I8": mx.int8,
        "U8": mx.uint8,
        "I16": mx.int16,
        "U16": mx.uint16,
        "I32": mx.int32,
        "U32": mx.uint32,
        "I64": mx.int64,
        "U64": mx.uint64,
        "F8_E4M3": mx.uint8,
        "F8_E5M2": mx.uint8,
        "F8_E8M0": mx.uint8,
        "BOOL": mx.bool_,
    }

    _SF_TO_NP = {
        "BF16": _np.uint16,
        "F16": _np.float16,
        "F32": _np.float32,
        "F64": _np.float64,
        "I8": _np.int8,
        "U8": _np.uint8,
        "I16": _np.int16,
        "U16": _np.uint16,
        "I32": _np.int32,
        "U32": _np.uint32,
        "I64": _np.int64,
        "U64": _np.uint64,
        "F8_E4M3": _np.uint8,
        "F8_E5M2": _np.uint8,
        "F8_E8M0": _np.uint8,
        "BOOL": _np.bool_,
    }

    def _mlx_dtype(self):
        return self._SF_TO_MLX.get(self._dtype, mx.bfloat16)

    def _np_view_dtype(self):
        return self._SF_TO_NP.get(self._dtype, _np.uint16)

    def _load_rows(self, r0, r1):
        n = r1 - r0
        if n <= 0:
            return mx.zeros((0, *self.shape[1:]), dtype=self._mlx_dtype())
        b0 = self._start + r0 * self._bpr
        b1 = self._start + r1 * self._bpr
        with open(self._sf_path, "rb") as f:
            f.seek(self._data_offset + b0)
            raw = f.read(b1 - b0)
        arr = _np.frombuffer(raw, dtype=self._np_view_dtype())
        chunk_shape = (n, *self.shape[1:])
        # Two ceilings: device buffer bytes, and MLX's int32 element count.
        _MLX_MAX_ELEMS = 1 << 30
        max_rows_bytes = max(1, _LOAD_CHUNK_BYTES // max(self._bpr, 1))
        max_rows_elems = max(1, _MLX_MAX_ELEMS // max(self._epr, 1))
        max_rows = min(max_rows_bytes, max_rows_elems)
        dt = self._mlx_dtype()
        if n <= max_rows:
            t = mx.array(arr).view(dt).reshape(chunk_shape)
            mx.eval(t)
            return t
        parts = []
        epc = max_rows * self._epr
        for s in range(0, arr.size, epc):
            sub = arr[s : s + epc]
            sr = sub.size // self._epr
            t = mx.array(sub).view(dt).reshape((sr, *self.shape[1:]))
            mx.eval(t)
            parts.append(t)
            mx.clear_cache()
        result = mx.concatenate(parts, axis=0)
        mx.eval(result)
        return result

    def load(self):
        """Read the whole tensor. Unlike ``[:]``, also handles 0-dim scalars
        (e.g. Gemma 4's audio-tower clamp bounds)."""
        if self.ndim == 0:
            with open(self._sf_path, "rb") as f:
                f.seek(self._data_offset + self._start)
                raw = f.read(self._end - self._start)
            arr = _np.frombuffer(raw, dtype=self._np_view_dtype())
            t = mx.array(arr).view(self._mlx_dtype()).reshape(())
            mx.eval(t)
            return t
        return self._load_rows(0, self.shape[0])

    def __getitem__(self, idx):
        if len(self.shape) == 0:
            raise IndexError("0-dim _LazyTensor cannot be indexed; use load()")
        if isinstance(idx, tuple):
            return self._load_rows(0, self.shape[0])[idx]
        if isinstance(idx, slice):
            start = idx.start or 0
            stop = self.shape[0] if idx.stop is None else idx.stop
            return self._load_rows(start, stop)
        return self._load_rows(idx, idx + 1)


def _tensor_shape_nbytes(shape, bytes_per_element: int) -> int:
    n = 1
    for dim in shape:
        n *= int(dim)
    return n * bytes_per_element


def _logical_footprint_bytes(index) -> int:
    """Bytes in the dequantized logical view exposed by ``index``.

    The lazy index's logical view already reports every tensor at its
    post-dequantization shape and dtype: native fp8 weights as bf16, packed
    fp4 experts at two values per stored byte, virtual tensors at the shape
    they will be produced in, and folded-away scale companions not at all.
    This is the resident calibration footprint for sources whose model
    sanitizer materializes that view. Sources calibrated as quantized modules
    remain packed and are handled by :func:`_calibration_footprint_bytes`.
    """
    if not hasattr(index, "logical_metadata"):
        return 0
    total = 0
    for shape, dtype in index.logical_metadata().values():
        total += _tensor_shape_nbytes(
            shape, _LazyTensorIndex._DTYPE_BYTES.get(dtype, 2)
        )
    return total


def _calibration_footprint_bytes(index, storage_bytes: int, config: dict) -> int:
    """Estimate resident model bytes for the selected calibration load path.

    MiMo-style native FP8 sources are dequantized by model sanitize, so their
    logical BF16 view determines admission. MiniMax MXFP8 and DeepSeek V4 FP4
    sources take the quantized-source sensitivity path and remain packed in
    quantized modules; pricing those as BF16 would force an unnecessary proxy.
    Inkling 2 calibrates on its packed source model, which is what it stores.
    """
    storage_bytes = max(0, int(storage_bytes))
    if _uses_quantized_source_sensitivity(config) or inkling2_layout.is_inkling2(
        config
    ):
        return storage_bytes
    return max(storage_bytes, _logical_footprint_bytes(index))


def _progress_total_bytes(all_weights, source: Path) -> int:
    """Conservative denominator for streaming quantization progress.

    Packed or transformed checkpoints can expose a logical tensor view that
    is larger than the physical source shards. Using only source file sizes
    lets progress exceed 100% and makes ETA negative.
    """
    candidates = [
        sum(sf.stat().st_size for sf in _source_weight_files(source)),
    ]

    if hasattr(all_weights, "nbytes"):
        try:
            candidates.append(int(all_weights.nbytes()))
        except Exception:
            pass

    if hasattr(all_weights, "logical_metadata"):
        try:
            logical_total = 0
            for shape, dtype in all_weights.logical_metadata().values():
                logical_total += _tensor_shape_nbytes(
                    shape, _LazyTensorIndex._DTYPE_BYTES.get(dtype, 2)
                )
            candidates.append(logical_total)
        except Exception:
            pass

    plan = getattr(all_weights, "_plan", None)
    if isinstance(plan, dict):
        try:
            # _DiscoveredPlan entries no longer carry dtype. Two bytes per
            # element matches the BF16 logical view used for packed sources,
            # while source-file bytes remain a lower bound for wider tensors.
            candidates.append(
                sum(_tensor_shape_nbytes(info["shape"], 2) for info in plan.values())
            )
        except Exception:
            pass

    return max(1, *candidates)


def _imatrix_metadata_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".json")


def _source_imatrix_signature(
    source: Path,
    config: dict,
    *,
    num_samples: int,
    seq_length: int,
    calib_dataset: str,
) -> dict[str, Any]:
    """Build a cheap invalidation signature for an oQe imatrix cache."""
    stable_config = {k: v for k, v in config.items() if not str(k).startswith("_oq_")}
    cfg_bytes = json.dumps(stable_config, sort_keys=True, default=str).encode("utf-8")
    h = hashlib.sha256(cfg_bytes)
    for sf in _source_weight_files(source):
        st = sf.stat()
        h.update(str(sf.relative_to(source)).encode("utf-8"))
        h.update(str(st.st_size).encode("ascii"))
        h.update(str(int(st.st_mtime_ns)).encode("ascii"))
    calib_hash = ""
    if calib_dataset == _OQE_CALIB_DATASET:
        data_path = Path(__file__).parent / "oqe_calibration_data.json"
    elif calib_dataset in ("code_multilingual", "code", "multilingual"):
        data_path = Path(__file__).parent / "oq_calibration_data.json"
    else:
        data_path = None
    if data_path is not None and data_path.exists():
        ch = hashlib.sha256()
        with open(data_path, "rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                ch.update(block)
        calib_hash = ch.hexdigest()
    signature = {
        "format": _OQE_IMATRIX_FORMAT,
        "model_name": source.name,
        "source_hash": h.hexdigest(),
        "calib_dataset": calib_dataset,
        "calib_data_hash": calib_hash,
        "num_samples": int(num_samples),
        "seq_length": int(seq_length),
    }
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        text_config = {}
    model_type = str(
        text_config.get("model_type") or config.get("model_type") or ""
    ).lower()
    if model_type.startswith("gemma4") and (
        _nested_config_int(config, ("num_kv_shared_layers",), default=0) > 0
        or _nested_config_int(config, ("hidden_size_per_layer_input",), default=0) > 0
    ):
        # Invalidate caches produced by the old independent-block walk, which
        # captured only q_proj in the shared-KV tail of E2B/E4B.
        signature["layer_walk"] = "gemma4_shared_kv_v1"
    elif model_type.startswith(("lfm2", "lfm3")) or model_type == "gear":
        # Older walks passed attention masks to convolution layers, so their
        # captured activations cannot be reused.
        signature["layer_walk"] = "conv_mask_v1"
    elif _is_qwen4_exp_config(config):
        signature["layer_walk"] = "qwen4_mtp_batch_positions_v1"
    elif str(config.get("model_type", "")).lower() == "deepseek_v41":
        signature["layer_walk"] = "deepseek_v41_full_forward_v1"
    elif str(config.get("model_type", "")).lower() == "glm5_next":
        # GLM-5.3 needs its mHC-expanded layer walk plus the untied output-head
        # capture. Older caches completed without either and must not be reused.
        signature["layer_walk"] = "glm5_next_hc_moe_lm_head_v4"
    elif model_type in _NEMOTRON_H_MODEL_TYPES or (
        isinstance(config.get("llm_config"), dict)
        and str(config["llm_config"].get("model_type", "")).lower()
        in _NEMOTRON_H_MODEL_TYPES
    ):
        signature["layer_walk"] = "nemotron_h_ssm_mask_lm_head_v1"
    else:
        # The first layer input from the model's own forward, blocks bound by
        # parameter name, boolean and sliding-window masks, per-row position
        # ids, plus the family fixes (Gemma 4 walk, DeepSeek V4 prompt caches,
        # Kimi K3 residual blocks, Mistral attention scale). Older caches saw
        # other layer inputs.
        signature["layer_walk"] = "native_inputs_v1"
    return signature


def _save_oqe_imatrix(
    path: Path,
    entries: dict[str, OQImatrixEntry],
    metadata: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name, entry in sorted(entries.items()):
        arrays[f"{name}.in_sum2"] = np.asarray(entry.in_sum2, dtype=np.float32)
        arrays[f"{name}.counts"] = np.asarray(entry.counts, dtype=np.int64)
    # At its own name (numpy adds .npz to a name without it), and whole: a
    # reader sees the old cache or the new one. The metadata goes last, so
    # a cache is read with the metadata it was written with.
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f"{path.name}.tmp.", delete=False
        ) as tmp:
            temp_name = tmp.name
            np.savez_compressed(tmp, **arrays)
        Path(temp_name).replace(path)
        temp_name = None
    finally:
        if temp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(temp_name)
    _atomic_write_json(_imatrix_metadata_path(path), metadata)


def _load_oqe_imatrix(path: Path) -> OQImatrixData:
    metadata_path = _imatrix_metadata_path(path)
    metadata = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    entries: dict[str, OQImatrixEntry] = {}
    with np.load(path, allow_pickle=False) as data:
        names = {
            key[: -len(".in_sum2")] for key in data.files if key.endswith(".in_sum2")
        }
        for name in names:
            counts_key = f"{name}.counts"
            if counts_key not in data.files:
                continue
            entries[name] = OQImatrixEntry(
                in_sum2=np.asarray(data[f"{name}.in_sum2"], dtype=np.float32),
                counts=np.asarray(data[counts_key], dtype=np.int64),
            )
    return OQImatrixData(entries=entries, metadata=metadata, path=str(path))


def _oqe_cache_matches(cache: OQImatrixData, expected: dict[str, Any]) -> bool:
    return all(cache.metadata.get(k) == v for k, v in expected.items())


def _oqe_cache_covers_capture_skip(cache: OQImatrixData, config: dict) -> bool:
    """Whether the cache captured every module this level requantizes.

    A cache serves any level that skips at least the modules it skipped, so
    one collection without skips (e.g. Muse Spark NVFP4 at oQ3e) also serves
    levels that pass those experts through (oQ4e).
    """
    if "capture_skip_hash" in cache.metadata:
        # Older caches stored only a hash, so their skip set is unknown.
        return False
    skipped = set(cache.metadata.get("capture_skip", ()))
    return skipped <= set(config.get("_oq_imatrix_capture_skip", ()))


def _oqe_cache_load_kind(cache: OQImatrixData) -> str | None:
    """How the cached imatrix was collected, or None for pre-field caches.

    "streaming" marks a layer-streamed collection against the real source
    weights; "resident" marks the whole-model walk (possibly against a
    RAM-safe proxy). The source signature cannot tell these apart, so the
    field is what keeps a proxy-collected cache from silently satisfying a
    streaming request.
    """
    collection = cache.metadata.get("collection")
    if isinstance(collection, dict) and collection.get("load_kind"):
        return str(collection["load_kind"])
    kind = cache.metadata.get("load_kind")
    return str(kind) if kind else None


def _oqe_cache_has_required_expert_coverage(
    cache: OQImatrixData,
) -> bool:
    collection = cache.metadata.get("collection")
    require_expert_counts = bool(cache.metadata.get("requires_expert_counts", False))
    if isinstance(collection, dict):
        require_expert_counts = bool(
            collection.get("requires_expert_counts", require_expert_counts)
        )
    if not require_expert_counts:
        return True
    coverage = cache.metadata.get("expert_coverage")
    if not isinstance(coverage, dict):
        if isinstance(collection, dict):
            coverage = collection.get("coverage")
    return isinstance(coverage, dict) and bool(coverage.get("has_expert_counts", False))


def _normalised_imatrix_values(entry: OQImatrixEntry) -> np.ndarray:
    sums = np.asarray(entry.in_sum2, dtype=np.float32)
    counts = np.asarray(entry.counts, dtype=np.float32)
    if counts.ndim == 0:
        count = float(counts.item())
        return sums / count if count > 0 else np.ones_like(sums, dtype=np.float32)
    if counts.size == 1:
        count = float(counts.reshape(-1)[0])
        return sums / count if count > 0 else np.ones_like(sums, dtype=np.float32)
    flat = sums.reshape(counts.size, -1)
    denom = counts.reshape(-1, 1)
    values = np.divide(
        flat,
        np.maximum(denom, 1.0),
        out=np.ones_like(flat, dtype=np.float32),
        where=denom > 0,
    )
    return values.reshape(sums.shape)


def _imatrix_expert_coverage_stats(
    entries: dict[str, OQImatrixEntry],
) -> dict[str, Any]:
    """Summarise expert coverage across collected SwitchLinear entries."""
    expert_counts = []
    expert_modules = 0
    for entry in entries.values():
        counts = np.asarray(entry.counts, dtype=np.int64).reshape(-1)
        if counts.size <= 1:
            continue
        expert_modules += 1
        expert_counts.append(counts)

    if not expert_counts:
        return {
            "has_expert_counts": False,
            "expert_modules": 0,
            "total_experts": 0,
            "active_experts": 0,
            "zero_count_experts": 0,
            "active_ratio": 1.0,
            "min_count": 0,
            "p05_count": 0.0,
            "p10_count": 0.0,
            "median_count": 0.0,
            "max_count": 0,
            "min_required_count": _OQE_MIN_EXPERT_COUNT,
            "required_percentile": _OQE_MIN_EXPERT_COUNT_PERCENTILE,
        }

    counts = np.concatenate(expert_counts)
    total = int(counts.size)
    zero = int((counts <= 0).sum())
    return {
        "has_expert_counts": True,
        "expert_modules": int(expert_modules),
        "total_experts": total,
        "active_experts": total - zero,
        "zero_count_experts": zero,
        "active_ratio": float((total - zero) / max(total, 1)),
        "min_count": int(counts.min()) if total else 0,
        "p05_count": float(np.percentile(counts, 5)) if total else 0.0,
        "p10_count": float(np.percentile(counts, 10)) if total else 0.0,
        "median_count": float(np.percentile(counts, 50)) if total else 0.0,
        "max_count": int(counts.max()) if total else 0,
        "min_required_count": _OQE_MIN_EXPERT_COUNT,
        "required_percentile": _OQE_MIN_EXPERT_COUNT_PERCENTILE,
    }


def _config_expects_moe_expert_counts(config: dict) -> bool:
    """Return True when the model config describes routed MoE experts."""
    configs = [config]
    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        configs.append(text_config)
    ffn_config = config.get("ffn_config")
    if isinstance(ffn_config, dict):
        configs.append(ffn_config)

    for cfg in configs:
        for key in (
            "n_routed_experts",
            "num_experts",
            "num_local_experts",
            "moe_num_experts",
        ):
            try:
                if int(cfg.get(key) or 0) > 1:
                    return True
            except (TypeError, ValueError):
                continue
    return False


def _imatrix_requires_expert_counts(config: dict, switch_capture_modules: int) -> bool:
    return switch_capture_modules > 0 and _config_expects_moe_expert_counts(config)


def _imatrix_expert_coverage_sufficient(
    stats: dict[str, Any],
    *,
    require_expert_counts: bool = False,
) -> bool:
    if not stats.get("has_expert_counts", False):
        return not require_expert_counts
    required_key = f"p{_OQE_MIN_EXPERT_COUNT_PERCENTILE:02d}_count"
    return (
        int(stats.get("zero_count_experts", 0)) == 0
        and float(stats.get(required_key, 0.0)) >= _OQE_MIN_EXPERT_COUNT
    )


def _imatrix_entry(
    imatrix: OQImatrixData, base: str, config: dict | None
) -> OQImatrixEntry | None:
    """The entry that weighs the inputs of module ``base``'s matrix: its own,
    or the one it shares them with."""
    entry = imatrix.entries.get(base)
    if entry is None and config is not None:
        text_config = config.get("text_config")
        text_model_type = (
            text_config.get("model_type") if isinstance(text_config, dict) else None
        )
        if (
            config.get("model_type") == "glm5_next"
            or text_model_type == "glm5_next_text"
        ) and base.endswith(".self_attn.indexer.weights_proj"):
            # The GLM-5.3 indexer feeds the same hidden-state input to wk and
            # weights_proj. Short calibration sequences bypass sparse scoring
            # after wk, before weights_proj is called, so its wrapper cannot
            # collect a separate entry. Reuse the mathematically identical wk
            # input-channel statistics instead of weakening strict coverage.
            wk_base = base[: -len("weights_proj")] + "wk"
            entry = imatrix.entries.get(wk_base)
    return entry


def _lookup_imatrix_importance(
    imatrix: OQImatrixData | None,
    tensor_name: str,
    shape: tuple[int, ...],
    *,
    config: dict | None = None,
    strict: bool,
    report: dict[str, Any] | None,
):
    if imatrix is None or not tensor_name.endswith(".weight"):
        return None
    if config is not None and _is_qwen4_exp_ngram_embedding_tensor(tensor_name, config):
        # The collector measures Linear/SwitchLinear input channels, not
        # embedding rows. Do not turn the intentionally uniform PLE policy
        # into a missing-entry error under imatrix_strict.
        return None
    if _is_token_embedding_tensor(tensor_name):
        # Embedding columns are gathered by token id, not consumed as input
        # activation channels, so a Linear-style imatrix entry cannot exist.
        return None

    base = tensor_name[: -len(".weight")]
    entry = _imatrix_entry(imatrix, base, config)
    if entry is None:
        if report is not None:
            report["missing"].append(base)
        if strict:
            raise RuntimeError(f"oQe imatrix missing entry for {base}")
        return None

    values = _normalised_imatrix_values(entry)
    in_dim = int(shape[-1])
    if values.ndim == 1 and values.shape[0] == in_dim:
        if report is not None:
            report["applied"].append(base)
        return mx.array(values)

    if values.ndim == 2 and values.shape[-1] == in_dim:
        if len(shape) >= 3 and int(shape[0]) == int(values.shape[0]):
            if report is not None:
                report["applied"].append(base)
                zero_count = int((np.asarray(entry.counts) <= 0).sum())
                report["zero_count_experts"] += zero_count
            return mx.array(values)

    if report is not None:
        report["mismatched"].append(
            {
                "tensor": base,
                "weight_shape": list(shape),
                "imatrix_shape": list(values.shape),
            }
        )
    if strict:
        raise RuntimeError(
            f"oQe imatrix shape mismatch for {base}: "
            f"weight={shape}, imatrix={values.shape}"
        )
    return None


def _affine_minmax_params(grouped, bits: int):
    n_bins = mx.array((1 << bits) - 1, mx.float32)
    eps = mx.array(1e-7, mx.float32)
    zero = mx.array(0.0, mx.float32)
    w_max = mx.max(grouped, axis=-1, keepdims=True).astype(mx.float32)
    w_min = mx.min(grouped, axis=-1, keepdims=True).astype(mx.float32)
    mask = mx.abs(w_min) > mx.abs(w_max)
    scales = mx.maximum((w_max - w_min) / n_bins, eps)
    scales = mx.where(mask, scales, -scales)
    edge = mx.where(mask, w_min, w_max)
    q0 = mx.round(edge / scales)
    scales = mx.where(q0 != zero, edge / q0, scales)
    biases = mx.where(q0 == zero, zero, edge)
    return scales, biases


def _pack_affine_codes(w, scales, biases, group_size: int, bits: int):
    orig = tuple(w.shape)
    grouped = w.reshape(-1, orig[-1] // group_size, group_size)
    n_bins = mx.array((1 << bits) - 1, mx.float32)
    codes = mx.clip(mx.round((grouped - biases) / scales), 0, n_bins).astype(mx.uint32)

    el_per_int = 32 // bits
    if bits in (2, 4, 8):
        shifts = mx.power(
            mx.array(2, mx.uint32),
            mx.arange(0, 32, bits, dtype=mx.uint32),
        )
        packed = codes.reshape(codes.shape[0], -1, el_per_int)
        packed = mx.sum(packed * shifts, axis=2)
    else:
        bits_arange = mx.arange(bits, dtype=mx.uint32)
        bit_values = mx.bitwise_and(mx.right_shift(codes[..., None], bits_arange), 1)
        bit_values = bit_values.reshape(codes.shape[0], -1, 32)
        shifts = mx.arange(32, dtype=mx.uint32)
        packed = mx.sum(mx.left_shift(bit_values, shifts), axis=-1)

    packed_shape = (*orig[:-1], orig[-1] * bits // 32)
    return packed.reshape(packed_shape)


_LSQ_ROUNDS = 5
_LSQ_START_FACTORS = (0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.15)


def _weighted_lsq_refit(grouped, imp, scales, biases, bits, dtype):
    """Refit each group's scale and bias by weighted least squares.

    Rounding alternates with the closed-form fit of ``v ~ s * c + b`` for the
    current codes, from the given parameters and from symmetric clipping
    starts. Errors use the stored precision of scale and bias, and a group
    keeps its parameters unless the weighted error drops.
    """
    n_bins = mx.array((1 << bits) - 1, mx.float32)
    tiny = mx.array(1e-7, mx.float32)

    def stored(x):
        return x.astype(dtype).astype(mx.float32)

    def fit(s, b):
        codes = mx.clip(mx.round((grouped - b) / s), 0, n_bins)
        err = mx.sum(imp * (grouped - (codes * s + b)) ** 2, axis=-1, keepdims=True)
        return codes, err

    total = mx.sum(imp, axis=-1, keepdims=True)
    sum_v = mx.sum(imp * grouped, axis=-1, keepdims=True)
    best_s, best_b = stored(scales), stored(biases)
    _, best_err = fit(best_s, best_b)
    w_min = mx.min(grouped, axis=-1, keepdims=True)
    w_max = mx.max(grouped, axis=-1, keepdims=True)
    starts = [(best_s, best_b)]
    for factor in _LSQ_START_FACTORS:
        s = mx.maximum((w_max - w_min) * factor / n_bins, tiny)
        starts.append((s, (w_max + w_min) * 0.5 - n_bins * 0.5 * s))
    for s, b in starts:
        s, b = stored(s), stored(b)
        for _ in range(_LSQ_ROUNDS):
            codes, err = fit(s, b)
            take = err < best_err
            best_err = mx.where(take, err, best_err)
            best_s = mx.where(take, s, best_s)
            best_b = mx.where(take, b, best_b)
            sum_c = mx.sum(imp * codes, axis=-1, keepdims=True)
            sum_cc = mx.sum(imp * codes * codes, axis=-1, keepdims=True)
            sum_cv = mx.sum(imp * codes * grouped, axis=-1, keepdims=True)
            denom = sum_cc - sum_c * sum_c / total
            safe = mx.where(denom > 0, denom, mx.array(1.0, mx.float32))
            new_s = (sum_cv - sum_c * sum_v / total) / safe
            ok = (denom > 0) & (mx.abs(new_s) > tiny)
            new_b = (sum_v - new_s * sum_c) / total
            s = stored(mx.where(ok, new_s, s))
            b = stored(mx.where(ok, new_b, b))
        mx.eval(best_s, best_b, best_err)
    return best_s, best_b


# One simdgroup per quantization group; the same steps as _weighted_lsq_refit.
_LSQ_REFIT_SOURCE = """
    constexpr int VPL = GS / 32;
    constexpr float FACTORS[7] = {FACTOR_LIST};
    const uint lane = thread_index_in_simdgroup;
    const uint g = thread_position_in_grid.x / 32;
    if (g >= meta[0]) {
        return;
    }
    const float nb = float(NB);
    const float tiny = 1e-7f;
    float v[VPL];
    float w[VPL];
    float lo = INFINITY;
    float hi = -INFINITY;
    float part_w = 0.0f;
    float part_v = 0.0f;
    for (int k = 0; k < VPL; ++k) {
        const uint i = g * GS + k * 32 + lane;
        v[k] = x[i];
        w[k] = imp[i];
        lo = min(lo, v[k]);
        hi = max(hi, v[k]);
        part_w += w[k];
        part_v += w[k] * v[k];
    }
    const float w_min = simd_min(lo);
    const float w_max = simd_max(hi);
    const float total = simd_sum(part_w);
    const float sum_v = simd_sum(part_v);

    float best_s = float(T(s0[g]));
    float best_b = float(T(b0[g]));
    float part = 0.0f;
    for (int k = 0; k < VPL; ++k) {
        const float c = clamp(rint((v[k] - best_b) / best_s), 0.0f, nb);
        const float d = v[k] - (c * best_s + best_b);
        part += w[k] * d * d;
    }
    float best_err = simd_sum(part);
    const float start_s = best_s;
    const float start_b = best_b;

    for (int start = 0; start < 8; ++start) {
        float s = start_s;
        float b = start_b;
        if (start > 0) {
            s = max((w_max - w_min) * FACTORS[start - 1] / nb, tiny);
            b = (w_max + w_min) * 0.5f - nb * 0.5f * s;
        }
        s = float(T(s));
        b = float(T(b));
        for (int round = 0; round < ROUNDS; ++round) {
            float pe = 0.0f;
            float pc = 0.0f;
            float pcc = 0.0f;
            float pcv = 0.0f;
            for (int k = 0; k < VPL; ++k) {
                const float c = clamp(rint((v[k] - b) / s), 0.0f, nb);
                const float d = v[k] - (c * s + b);
                pe += w[k] * d * d;
                pc += w[k] * c;
                pcc += w[k] * c * c;
                pcv += w[k] * c * v[k];
            }
            const float err = simd_sum(pe);
            if (err < best_err) {
                best_err = err;
                best_s = s;
                best_b = b;
            }
            const float sum_c = simd_sum(pc);
            const float sum_cc = simd_sum(pcc);
            const float sum_cv = simd_sum(pcv);
            const float denom = sum_cc - sum_c * sum_c / total;
            const float new_s =
                (sum_cv - sum_c * sum_v / total) / (denom > 0.0f ? denom : 1.0f);
            if (denom > 0.0f && fabs(new_s) > tiny) {
                s = float(T(new_s));
                b = float(T((sum_v - new_s * sum_c) / total));
            }
        }
    }
    if (lane == 0) {
        s_out[g] = best_s;
        b_out[g] = best_b;
    }
""".replace("FACTOR_LIST", ", ".join(f"{f}f" for f in _LSQ_START_FACTORS))


@functools.cache
def _lsq_refit_kernel():
    return mx.fast.metal_kernel(
        name="oq_weighted_lsq_refit",
        input_names=["x", "imp", "s0", "b0", "meta"],
        output_names=["s_out", "b_out"],
        source=_LSQ_REFIT_SOURCE,
    )


def _weighted_lsq_refit_metal(grouped, imp, scales, biases, bits, dtype):
    """Metal version of :func:`_weighted_lsq_refit` for 32/64/128 groups."""
    n = grouped.shape[0] * grouped.shape[1]
    s, b = _lsq_refit_kernel()(
        inputs=[
            grouped.reshape(-1),
            imp.reshape(-1),
            scales.reshape(-1),
            biases.reshape(-1),
            mx.array([n], dtype=mx.uint32),
        ],
        template=[
            ("T", dtype),
            ("GS", grouped.shape[-1]),
            ("NB", (1 << bits) - 1),
            ("ROUNDS", _LSQ_ROUNDS),
        ],
        grid=(n * 32, 1, 1),
        threadgroup=(min(256, n * 32), 1, 1),
        output_shapes=[(n,), (n,)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return s.reshape(scales.shape), b.reshape(biases.shape)


def _weighted_affine_quantize(w, group_size: int, bits: int, importance):
    """Quantize with an imatrix-weighted clipping search and least-squares refit.

    The output layout intentionally matches ``mx.quantize(..., mode="affine")``.
    """
    orig = tuple(w.shape)
    grouped = w.reshape(-1, orig[-1] // group_size, group_size)
    grouped_f = grouped.astype(mx.float32)

    imp = importance
    if not isinstance(imp, mx.array):
        imp = mx.array(imp)
    if tuple(imp.shape) == (orig[-1],):
        imp = mx.broadcast_to(imp, orig)
    elif len(orig) >= 3 and tuple(imp.shape) == (orig[0], orig[-1]):
        imp = mx.broadcast_to(imp[:, None, :], orig)
    else:
        imp = mx.broadcast_to(imp, orig)
    imp = imp.reshape(grouped.shape).astype(mx.float32)
    imp = mx.maximum(imp, mx.array(1e-8, mx.float32))

    base_scales, base_biases = _affine_minmax_params(grouped_f, bits)
    best_scales = base_scales
    best_biases = base_biases
    best_codes = mx.clip(
        mx.round((grouped_f - base_biases) / base_scales),
        0,
        mx.array((1 << bits) - 1, mx.float32),
    )
    best_err = mx.sum(
        imp * (grouped_f - (best_codes * base_scales + base_biases)) ** 2,
        axis=-1,
        keepdims=True,
    )

    n_bins = mx.array((1 << bits) - 1, mx.float32)
    eps = mx.array(1e-7, mx.float32)
    w_min = mx.min(grouped_f, axis=-1, keepdims=True)
    w_max = mx.max(grouped_f, axis=-1, keepdims=True)
    for edge, opposite, sign in ((w_max, w_min, -1.0), (w_min, w_max, 1.0)):
        raw = mx.maximum(mx.abs(edge - opposite) / n_bins, eps) * sign
        q0 = mx.round(edge / raw)
        scale0 = mx.where(q0 != 0, edge / q0, raw)
        bias0 = mx.where(q0 == 0, mx.array(0.0, mx.float32), edge)
        for factor in (0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25):
            scales = scale0 * mx.array(factor, mx.float32)
            biases = bias0
            codes = mx.clip(mx.round((grouped_f - biases) / scales), 0, n_bins)
            recon = codes * scales + biases
            err = mx.sum(imp * (grouped_f - recon) ** 2, axis=-1, keepdims=True)
            take = err < best_err
            best_err = mx.where(take, err, best_err)
            best_scales = mx.where(take, scales, best_scales)
            best_biases = mx.where(take, biases, best_biases)

    refit = (
        _weighted_lsq_refit_metal
        if group_size in (32, 64, 128) and mx.default_device() == mx.gpu
        else _weighted_lsq_refit
    )
    best_scales, best_biases = refit(
        grouped_f, imp, best_scales, best_biases, bits, w.dtype
    )

    packed = _pack_affine_codes(
        grouped_f.reshape(orig), best_scales, best_biases, group_size, bits
    )
    scale_shape = (*orig[:-1], orig[-1] // group_size)
    scales = best_scales.reshape(scale_shape).astype(w.dtype)
    biases = best_biases.reshape(scale_shape).astype(w.dtype)
    mx.eval(packed, scales, biases)
    return packed, scales, biases


# H + 3 diag(H) keeps the code refinement from overfitting the calibration data.
_OQE_REFINE_SAMPLES = 176
_OQE_REFINE_EXTRA_SAMPLES = 16
_OQE_REFINE_SHRINK = 3.0
_OQE_REFINE_SWEEPS = 4
_OQE_REFINE_PASSES = 2
_OQE_REFINE_CHUNK_ELEMS = 1 << 26

# One thread per (row, group); r is the group's slice of (W_hat - W) @ H.
_CODE_REFINE_SOURCE = """
    uint t = thread_position_in_grid.x;
    if (t >= T) return;
    const device float* h = hbb + (t / ROWS) * GS * GS;
    const float s = scales[t];
    const float qmax = float(QMAX);
    float r[GS];
    float q[GS];
    for (int k = 0; k < GS; ++k) {
        r[k] = res[t * GS + k];
        q[k] = codes[t * GS + k];
    }
    if (s != 0.0f) {
        for (int p = 0; p < PASSES; ++p) {
            bool moved = false;
            for (int j = 0; j < GS; ++j) {
                float den = s * h[j * GS + j];
                float target = q[j] - r[j] / den;
                if (den == 0.0f || !isfinite(target)) continue;
                float qn = clamp(rint(target), 0.0f, qmax);
                float dq = qn - q[j];
                if (dq != 0.0f) {
                    for (int k = 0; k < GS; ++k) r[k] += s * dq * h[j * GS + k];
                    q[j] = qn;
                    moved = true;
                }
            }
            if (!moved) break;
        }
    }
    for (int k = 0; k < GS; ++k) {
        out_delta[t * GS + k] = s * (q[k] - codes[t * GS + k]);
        out_codes[t * GS + k] = q[k];
    }
"""

_CODE_REFINE_KERNEL = None


def _code_refine_kernel():
    global _CODE_REFINE_KERNEL
    if _CODE_REFINE_KERNEL is None:
        _CODE_REFINE_KERNEL = mx.fast.metal_kernel(
            name="oqe_code_refine",
            input_names=["codes", "scales", "res", "hbb"],
            output_names=["out_codes", "out_delta"],
            source=_CODE_REFINE_SOURCE,
        )
    return _CODE_REFINE_KERNEL


def _unpack_affine_codes(packed, bits: int, group_size: int, in_dim: int):
    flat = packed.reshape(-1, packed.shape[-1])
    ones = mx.ones((flat.shape[0], in_dim // group_size), mx.float32)
    codes = mx.dequantize(
        flat, ones, mx.zeros_like(ones), group_size=group_size, bits=bits
    )
    return codes.reshape(*packed.shape[:-1], in_dim)


def _refine_code_block(w, codes, scales, biases, h, bits, group_size):
    """Refine (experts, rows, in) codes against h (experts, in, in)."""
    n_exp, n_rows, n_in = w.shape
    kernel = _code_refine_kernel()
    s_full = mx.repeat(scales, group_size, axis=-1)
    b_full = mx.repeat(biases, group_size, axis=-1)
    err = s_full * codes + b_full - w
    r = err @ h
    before = mx.sum(err * r).item()
    last = before
    for _ in range(_OQE_REFINE_SWEEPS):
        blocks = []
        for g in range(n_in // group_size):
            c0, c1 = g * group_size, (g + 1) * group_size
            new_codes, delta = kernel(
                inputs=[
                    codes[..., c0:c1].reshape(n_exp * n_rows, group_size),
                    scales[..., g].reshape(n_exp * n_rows),
                    r[..., c0:c1].reshape(n_exp * n_rows, group_size),
                    h[:, c0:c1, c0:c1],
                ],
                template=[
                    ("T", n_exp * n_rows),
                    ("GS", group_size),
                    ("ROWS", n_rows),
                    ("QMAX", (1 << bits) - 1),
                    ("PASSES", _OQE_REFINE_PASSES),
                ],
                grid=(n_exp * n_rows, 1, 1),
                threadgroup=(min(256, n_exp * n_rows), 1, 1),
                output_shapes=[(n_exp * n_rows, group_size)] * 2,
                output_dtypes=[mx.float32, mx.float32],
            )
            r = r + delta.reshape(n_exp, n_rows, group_size) @ h[:, c0:c1, :]
            blocks.append(new_codes.reshape(n_exp, n_rows, group_size))
            if g % 8 == 7:
                mx.eval(r, blocks)
        codes = mx.concatenate(blocks, axis=-1)
        objective = mx.sum((s_full * codes + b_full - w) * r).item()
        done = last - objective <= 1e-4 * abs(before)
        last = objective
        if done:
            break
    return codes, before, last


def _shrunk_gram(gram):
    in_dim = int(gram.shape[-1])
    gram = gram.reshape(-1, in_dim, in_dim).astype(mx.float32)
    idx = mx.arange(in_dim)
    gram = gram.at[:, idx, idx].add(_OQE_REFINE_SHRINK * gram[:, idx, idx])
    mx.eval(gram)
    return gram


def _refine_affine_codes(weight, packed, scales, biases, hessian, bits, group_size):
    """Re-pick the codes of one affine tensor, keeping its scales and biases.

    weight: the original (rows, in) or (experts, rows, in) tensor.
    hessian: the matching (experts or 1, in, in) _shrunk_gram output.
    Returns (packed, before, after), or None if the objective is not finite or lower.
    """
    lead = weight.shape[:-1]
    in_dim = int(weight.shape[-1])
    w3 = weight.reshape(-1, *weight.shape[-2:]) if weight.ndim == 3 else weight[None]
    n_exp, n_rows = int(w3.shape[0]), int(w3.shape[1])
    codes = _unpack_affine_codes(packed, bits, group_size, in_dim)
    codes = codes.reshape(n_exp, n_rows, in_dim)
    s_all = scales.astype(mx.float32).reshape(n_exp, n_rows, -1)
    b_all = biases.astype(mx.float32).reshape(n_exp, n_rows, -1)
    rows = max(1, _OQE_REFINE_CHUNK_ELEMS // (n_exp * in_dim))
    out = []
    before = after = 0.0
    for r0 in range(0, n_rows, rows):
        r1 = min(n_rows, r0 + rows)
        q, b0, b1 = _refine_code_block(
            w3[:, r0:r1].astype(mx.float32),
            codes[:, r0:r1],
            s_all[:, r0:r1],
            b_all[:, r0:r1],
            hessian,
            bits,
            group_size,
        )
        mx.eval(q)
        out.append(q)
        before += b0
        after += b1
    if not (math.isfinite(after) and after <= before):
        return None
    codes = mx.concatenate(out, axis=1).reshape(-1, in_dim)
    one = mx.ones((1, 1, 1), mx.float32)
    new_packed = _pack_affine_codes(codes, one, mx.zeros_like(one), group_size, bits)
    new_packed = new_packed.reshape(*lead, -1)
    mx.eval(new_packed)
    return new_packed, before, after


def _importance_is_uniform(importance) -> bool:
    try:
        imp = importance if isinstance(importance, mx.array) else mx.array(importance)
        if imp.size == 0:
            return True
        lo = mx.min(imp.astype(mx.float32))
        hi = mx.max(imp.astype(mx.float32))
        mx.eval(lo, hi)
        return abs(float(hi.item()) - float(lo.item())) <= 1e-8
    except Exception:
        return False


def _row_chunks_with_bounds(t, max_elems):
    rows = t.shape[0]
    if rows == 0:
        return
    epr = max(1, t.size // rows)
    rpc = max(1, max_elems // epr)
    for r0 in range(0, rows, rpc):
        r1 = min(rows, r0 + rpc)
        if isinstance(t, _LazyTensor):
            chunk = t._load_rows(r0, r1)
        else:
            chunk = t[r0:r1]
            mx.eval(chunk)
        yield r0, r1, chunk


def _row_chunks(t, max_elems):
    for _, _, chunk in _row_chunks_with_bounds(t, max_elems):
        yield chunk


# The families oQ writes, and oMLX loads, in a quant format: those verified
# with quant formats end to end (a family enters with the run that verifies
# it). Every other is refused, under any spelling (lower case, "-" for "_"):
# the gate fails closed. Families served by mlx-lm's own code alone come back
# after the proof of concept (DEFERRED.md row 22).
# Match the whole config. A text backbone is admitted bare only where verified
# standalone (qwen3_5_moe_text); else only inside its wrapper.
_QUANT_FORMAT_VERIFIED = frozenset(
    {
        ("qwen4_exp", "qwen4_exp_text"),
    }
)

# What the audits found a family's own code to read wrongly of a format's
# layer: a layer's quantized tensors read by hand, taken for MLX's layer or
# for floats instead of called. oQ says it when it refuses the family; the
# family leaves the table when a commit whose tests show each such reader
# declining a format's layer verifies it. Keyed by model type (of the
# checkpoint or of its text_config), or by the decision family a decision
# model's loader serves it as (format_load.refuse_family).
_DEEPSEEK_V4_MISREAD = (
    "its DSpark draft reads the output head's weight by hand, as floats"
)
_QUANT_FORMAT_MISREAD = {
    # Clef pools rows of its output head (models/clef.py) that
    # DecisionBackbone.output_rows dequantizes for MLX's quantized layers
    # and reads as float weights from any other (models/decision.py).
    "clef": (
        "it reads rows of its output head by hand, as MLX's quantized "
        "layers or as floats"
    ),
    # Inkling2MarkovHead.fold dequantizes an nn.QuantizedLinear head
    # and reads any other head's weight as floats (patches/inkling2/dspark.py);
    # the head is an nn.Linear (patches/inkling2/model.py).
    "inkling2": (
        "its DSpark draft folds the output head into its own projection by "
        "hand, as MLX's quantized layer or as floats"
    ),
    # MergedSwitchGLU._half slices gate_up's weight into mx.gather_mm on a
    # prefill above 8 tokens when it is not MLX's QuantizedSwitchLinear
    # (patches/raon1_mini/raon1_mini_model.py); its sanitize merges gate
    # and up by their weight, scales and biases.
    "raon1_mini": (
        "its merged gate and up projection is sliced by hand on a prefill, as "
        "MLX's quantized layer or as floats"
    ),
    # dspark_head_gemv binds lm_head's weight to a float kernel when its dtype
    # is the activations' (patches/deepseek_v4/verify_qmv.py), with no test of
    # the layer's class.
    "deepseek_v4": _DEEPSEEK_V4_MISREAD,
    "deepseek_v4_mtp": _DEEPSEEK_V4_MISREAD,
    # The indexer's fused 8-bit projections (patches/glm_moe_dsa/
    # deepseek_v32.py) read their quantization entries by hand and refuse a
    # load where one of them is not MLX's affine.
    "glm_moe_dsa": (
        "its indexer fuses its projections' 8-bit affine layers by hand, and "
        "refuses a load where one of them is a format's"
    ),
}


# What a run keeps in its config for itself and does not write.
_OQ_RUN_KEYS = (
    "_oq_sensitivity_map",
    "_oq_boost_map",
    "_oq_use_budget_plan",
    "_oq_non_quantizable",
    "_oq_noncausal_attention",
    "_oq_imatrix_capture_skip",
)


def _no_lookups() -> dict:
    """An imatrix report of no lookup yet, as a run's starts."""
    return {"applied": [], "missing": [], "mismatched": [], "zero_count_experts": 0}


def _family(name: str) -> str:
    """A model type as the family tables spell it."""
    return name.strip().lower().replace("-", "_")


def _unverified_family(config: dict) -> tuple[str, str] | None:
    """(family, why) when the checkpoint whose config is ``config`` takes no
    quant format: one whose config names no model type, or whose type (or
    its text model's) is not a verified family, with what the audits found
    its own code to read wrongly when they did. The config alone decides,
    never a directory's name: a decision model, served by a loader of its
    own, is refused there (``refuse_family``)."""
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or not model_type.strip():
        return "untyped", "its config names no model type"
    text_config = config.get("text_config")
    families = tuple(
        _family(name)
        for name in (
            config.get("model_type"),
            text_config.get("model_type") if isinstance(text_config, dict) else None,
        )
        if isinstance(name, str) and name.strip()
    )
    if any(
        isinstance(section, dict) and section.get("model_file") is not None
        for section in (config, text_config)
    ):
        return families[0], "its model_file selects a custom model implementation"
    if families in _QUANT_FORMAT_VERIFIED and not (
        len(families) == 1 and isinstance(text_config, dict)
    ):
        return None
    from .formats import testing as format_testing

    verified = {family for family, _ in format_testing.verified_extra()}
    for family in families:
        if family in _QUANT_FORMAT_MISREAD and family not in verified:
            return family, _QUANT_FORMAT_MISREAD[family]
    for family in families:
        if family not in verified:
            return family, _NOT_VERIFIED
    return None


_NOT_VERIFIED = "it is no family verified with quant formats end to end"


def _left_affine(level: str, unloaded: list, unwalked: list) -> str:
    """What a run with a quant format says of the matrices it offered none:
    ``unloaded`` has the class of each one's module, which no format's layer
    is built for, ``unwalked`` the path of each one that no module of the
    model the checkpoint loads as holds at its shape (a family's loader
    renames, joins or splits it, so what it would load as is not known):
    those are named."""
    count = len(unloaded) + len(unwalked)
    matrices = "1 matrix stays" if count == 1 else f"{count} matrices stay"
    whose = "its" if count == 1 else "their"
    absent = "no module holds it" if len(unwalked) == 1 else "no module holds them"
    classes = set(unloaded) | ({absent} if unwalked else set())
    said = (
        f"oQ{level}: {matrices} oQ's affine: "
        f"a quant format's layer is not built for {whose} class "
        f"({', '.join(sorted(classes))})"
    )
    if unwalked:
        paths = sorted(unwalked)
        more = f" and {len(paths) - 20} more" if len(paths) > 20 else ""
        path_word, shape = ("path", "its") if len(paths) == 1 else ("paths", "their")
        said += (
            f"\n{path_word} that no module of the model it loads as "
            f"holds at {shape} shape: "
            f"{', '.join(paths[:20])}{more}"
        )
    return said


def _format_reader(registered, record):
    """The object a load reads a checkpoint of ``registered``'s mode with:
    what its private copy accepts for ``record`` (None: that copy), checked
    as the load checks it, before a weight is read."""

    from . import formats

    mode = registered.mode
    try:
        own = copy.deepcopy(registered)
    except Exception as error:
        raise ValueError(
            f"quant format {mode!r} cannot be copied for the load ({error}): "
            "the checkpoint would not load; report it to the plugin"
        ) from error
    formats._check_reader_isolation(registered, own, stage="deepcopy")
    kept = dict(getattr(registered, "__dict__", {}))
    try:
        read = own.accept(record)
    except ValueError as error:
        raise ValueError(
            f"quant format {mode!r} refuses the record it gives ({error}): the "
            "checkpoint would not load; report it to the plugin"
        ) from error
    now = getattr(registered, "__dict__", {})
    if any(kept.get(name, kept) is not now.get(name, kept) for name in kept | now):
        raise ValueError(
            f"quant format {mode!r}'s accept changes the registered format to "
            "read the record: the checkpoint would not load; report it to the plugin"
        )
    read = own if read is None else read
    formats._check_reader_isolation(registered, read, stage="accept")
    if not (
        isinstance(read, formats.QuantFormat)
        and (
            read.mode,
            read.tensors,
            read.shared_tensors,
            read.codes_name,
            read.contract,
        )
        == (
            mode,
            registered.tensors,
            registered.shared_tensors,
            registered.codes_name,
            registered.contract,
        )
    ):
        raise ValueError(
            f"quant format {mode!r}'s accept returns {read!r} for the record it "
            "gives: the checkpoint would not load; report it to the plugin"
        )
    return read


def _loads_as_laid_out(fmt, reader, tensor_name, geometry, layout):
    """Stop the run when ``fmt`` lays out the matrix ``tensor_name`` of
    the given geometry otherwise than its checkpoint loads it: the registered
    format lays out none, or ``reader`` (the object its accept returns for the
    record) another layout."""
    from . import formats

    registered = formats.get(fmt.mode)
    k, n, _, _ = geometry
    registered_layout = layout if fmt is registered else registered.layout(*geometry)
    loads = None if registered_layout is None else reader.layout(*geometry)
    if loads != layout:
        raise ValueError(
            f"quant format {fmt.mode!r} lays out {tensor_name} ({n}, {k}) as "
            f"{layout}, and its checkpoint loads it as {loads}: the checkpoint "
            "would not load; report it to the plugin"
        )


def _encodable(shape) -> bool:
    """Whether oQ asks a format of a tensor of ``shape``: a matrix, or a
    stack of matrices, not empty, each matrix within one launch
    (_LAUNCH_WEIGHTS)."""
    return (
        len(shape) in (2, 3)
        and math.prod(shape) > 0
        and shape[-2] * shape[-1] <= _LAUNCH_WEIGHTS
    )


def _encode_in_format(
    fmt, tensor_name, w, importance, bits, group_size, reader=None, *, config=None
):
    """``w``'s tensors in the quant format ``fmt``, by name, or None when the
    tensor stays oQ's affine: the format lays out or encodes no such matrix,
    ``w`` is empty, neither a matrix nor a stack of matrices that fit a
    launch (_LAUNCH_WEIGHTS; a matrix's input and tensors within
    ``_QUANTIZE_CHUNK_BYTES``), or a tensor of the stack would not fit a
    Metal buffer. A stack is encoded in runs of whole matrices, each run
    within _LAUNCH_WEIGHTS and its input and tensors within
    ``_QUANTIZE_CHUNK_BYTES`` in their own dtypes, and the runs' tensors are
    joined here, lazily: the writer evaluates the joins once it has let the
    source go. The tensors are checked
    against the format's layout, which is what a checkpoint loads by."""
    from . import formats

    if not _encodable(w.shape):
        # Not asked of the format.
        return None
    *stack, n, k = w.shape
    count = stack[0] if stack else 1
    geometry = (k, n, bits, group_size)
    layout = fmt.layout(*geometry)
    if reader is not None:
        _loads_as_laid_out(fmt, reader, tensor_name, geometry, layout)
    if layout is None:
        return None
    formats.check_layout(fmt, n, k, layout)
    shared = set(fmt.shared_tensors)
    # What one matrix holds while it is encoded: its input, and its tensors.
    sizes = {
        name: math.prod(shape) * (4 if dtype is None else dtype.size)
        for name, (shape, dtype) in layout.items()
    }
    matrix = w.nbytes // count + sum(sizes.values())
    max_buffer = max(
        size if name in shared else size * count for name, size in sizes.items()
    )
    if matrix > _QUANTIZE_CHUNK_BYTES or max_buffer > _METAL_MAX_BUFFER:
        return None
    if stack:
        run = min(_QUANTIZE_CHUNK_BYTES // matrix * n * k, _LAUNCH_WEIGHTS)
        runs = _row_chunks_with_bounds(w, run)
    else:
        runs = ((0, n, w),)
    own = stack and importance.ndim > 1  # each matrix has its importance
    parts = []
    for r0, r1, run in runs:
        context = formats.EncodeContext(
            path=tensor_name,
            is_switch=bool(stack),
            bits=bits,
            group_size=group_size,
            config={} if config is None else copy.deepcopy(config),
        )
        tensors = fmt.encode_layer(
            run, importance[r0:r1] if own else importance, context
        )
        if tensors is None:
            if parts:
                raise ValueError(
                    f"quant format {fmt.mode!r} encoded the first {r0} matrices "
                    f"of {tensor_name} and none of the next: a stack is one layer"
                )
            return None
        if not isinstance(tensors, dict) or not all(
            isinstance(tensor, mx.array) for tensor in tensors.values()
        ):
            raise TypeError(
                f"quant format {fmt.mode!r}: encode_layer gives the tensors of "
                f"{tensor_name} as a dict of arrays by name, or None"
            )
        lead = (r1 - r0,) if stack else ()
        want = {
            name: ((*lead, *shape) if name not in shared else tuple(shape), dtype)
            for name, (shape, dtype) in layout.items()
        }
        kept = {name: (tuple(t.shape), t.dtype) for name, t in tensors.items()}
        correct = set(kept) == set(want)
        for name, (shape, dtype) in want.items():
            if not correct or name not in kept:
                correct = False
                break
            got_shape, got_dtype = kept[name]
            if got_shape != shape or (
                got_dtype != dtype
                if dtype is not None
                else not mx.issubdtype(got_dtype, mx.floating)
            ):
                correct = False
                break
        if not correct:
            raise ValueError(
                f"quant format {fmt.mode!r} encoded {tensor_name} as {kept}, and "
                f"lays it out as {want}: the checkpoint would not load"
            )
        if parts:
            for name in layout:
                first_dtype = parts[0][name].dtype
                got_dtype = tensors[name].dtype
                if got_dtype != first_dtype:
                    raise ValueError(
                        f"quant format {fmt.mode!r} encoded {tensor_name}.{name} "
                        f"with inconsistent chunk dtypes ({first_dtype} vs "
                        f"{got_dtype}): the checkpoint would not load"
                    )
        mx.eval(*tensors.values())
        parts.append(tensors)
        mx.synchronize()
        mx.clear_cache()
    if len(parts) == 1:
        return parts[0]
    # Joined lazily, each name's runs held by its own join alone: the writer
    # evaluates the joins once it has let the source go. A shared tensor is
    # one layer's, whatever the stack's runs: every run gives the same one.
    joined = {}
    for name in layout:
        if name in shared:
            for part in parts[1:]:
                if not mx.array_equal(part[name], parts[0][name]).item():
                    raise ValueError(
                        f"quant format {fmt.mode!r} encoded the runs of "
                        f"{tensor_name} with different shared tensors {name!r}: "
                        "a stack keeps one"
                    )
            joined[name] = parts[0][name]
        else:
            joined[name] = mx.concatenate([part[name] for part in parts])
    return joined


def _probe_faces(layer, tensor_name, k, n):
    """Ask the persisted reader about each face on the layer that would load."""
    from .formats import Codes, Dot, Tile, _checked_face

    reader = layer.fmt
    for kind in (Dot, Tile, Codes):
        name = kind.__name__.lower()
        try:
            _checked_face(reader, layer, k, n, kind, name)
        except Exception as error:
            raise ValueError(
                f"quant format {reader.mode!r}: its {name}() fails for {tensor_name}: "
                f"{error}"
            ) from error


def _quantize_chunked(w, group_size, bits, mode, importance=None):
    _MLX_MAX_ELEMS = 1 << 30
    max_elems = max(group_size, min(_QUANTIZE_CHUNK_BYTES // 2, _MLX_MAX_ELEMS))
    if importance is not None and _importance_is_uniform(importance):
        importance = None
    if importance is not None and mode == "affine":
        if not isinstance(w, _LazyTensor) and w.size <= max_elems:
            return _weighted_affine_quantize(w, group_size, bits, importance)
        orig = tuple(w.shape)
        qws, scs, bis = [], [], []
        for r0, r1, chunk in _row_chunks_with_bounds(w, max_elems):
            mx.eval(chunk)
            imp = importance
            if isinstance(importance, mx.array) and importance.ndim > 1:
                if importance.shape[0] == orig[0]:
                    imp = importance[r0:r1]
            cqw, csc, cbi = _weighted_affine_quantize(
                chunk,
                group_size,
                bits,
                imp,
            )
            mx.eval(cqw, csc, cbi)
            qws.append(cqw)
            scs.append(csc)
            bis.append(cbi)
            mx.synchronize()
            mx.clear_cache()
        qw = mx.concatenate(qws, axis=0)
        scales = mx.concatenate(scs, axis=0)
        biases = mx.concatenate(bis, axis=0)
        mx.eval(qw, scales, biases)
        flat_rows = 1
        for d in orig[:-1]:
            flat_rows *= d
        if qw.shape[0] == flat_rows and len(orig) > 2:
            qw = qw.reshape(*orig[:-1], -1)
            scales = scales.reshape(*orig[:-1], -1)
            biases = biases.reshape(*orig[:-1], -1)
        return qw, scales, biases

    if not isinstance(w, _LazyTensor) and w.size <= max_elems:
        qw, scales, *rest = mx.quantize(w, group_size=group_size, bits=bits, mode=mode)
        return qw, scales, (rest[0] if rest else None)
    orig = tuple(w.shape)
    qws, scs, bis = [], [], []
    for chunk in _row_chunks(w, max_elems):
        flat = chunk.reshape(-1, chunk.shape[-1])
        mx.eval(flat)
        cqw, csc, *crest = mx.quantize(
            flat, group_size=group_size, bits=bits, mode=mode
        )
        mx.eval(cqw, csc)
        qws.append(cqw)
        scs.append(csc)
        if crest:
            bis.append(crest[0])
        mx.synchronize()
        mx.clear_cache()
    qw = mx.concatenate(qws, axis=0)
    scales = mx.concatenate(scs, axis=0)
    biases = mx.concatenate(bis, axis=0) if bis else None
    mx.eval(qw, scales)
    flat_rows = 1
    for d in orig[:-1]:
        flat_rows *= d
    if qw.shape[0] == flat_rows and len(orig) > 2:
        qw = qw.reshape(*orig[:-1], -1)
        scales = scales.reshape(*orig[:-1], -1)
        if biases is not None:
            biases = biases.reshape(*orig[:-1], -1)
    return qw, scales, biases


# --- end chunked-quantize helpers ---


def _block_fp8_source(config: dict) -> bool:
    """Whether the checkpoint stores block-FP8 weights that a whole-model load
    re-quantizes (mlx-vlm converts them to mxfp8)."""
    quantization = config.get("quantization_config") or {}
    return (
        isinstance(quantization, dict)
        and quantization.get("quant_method") == "fp8"
        and quantization.get("fmt", "e4m3") == "e4m3"
        and quantization.get("weight_block_size") == [128, 128]
    )


def _resolve_stream_calibration(
    stream_calibration: bool | None,
    *,
    model_exceeds_ram: bool,
    model_type: str | None,
    block_fp8: bool = False,
) -> bool:
    """Decide whether oQe calibration streams layers from the checkpoint.

    Explicit argument first, then the auto rule: stream when the source does
    not fit in RAM, where the resident collector would otherwise calibrate on
    a lossy quantized proxy of the model, or when its block-FP8 weights would
    be re-quantized by a resident load. The streamed walk decodes them exactly.

    Streaming only works for the layouts the sourcer understands
    (_STREAM_CALIBRATION_SUPPORTED_MODEL_TYPES). For every other model_type
    the auto rule stays on the proxy path, and an explicit
    stream_calibration=True fails fast here with a clear message rather than
    an AttributeError deep in the sourcer.
    """
    supported = _stream_calibration_supported(model_type)
    if stream_calibration is not None:
        if stream_calibration and not supported:
            raise ValueError(
                f"stream_calibration=True was requested for "
                f"model_type={model_type!r}, but the streaming imatrix sourcer "
                f"only supports {sorted(_STREAM_CALIBRATION_SUPPORTED_MODEL_TYPES)}. "
                "Leave stream_calibration unset to calibrate through the RAM-safe "
                "proxy, or extend the streamed sourcer for this layout."
            )
        return bool(stream_calibration)
    return (model_exceeds_ram or block_fp8) and supported


def calibrate_oq_streaming(
    model_path: str,
    imatrix_cache_path: str,
    oq_level: float,
    **settings: Any,
) -> OQImatrixData:
    """oQe's calibration of ``model_path`` into ``imatrix_cache_path``,
    without quantizing: what ``quantize_oq_streaming(model_path, output,
    oq_level, enhanced=True, imatrix_cache_path=imatrix_cache_path,
    **settings)`` collects (or reuses) before it reads a weight, by the same
    code. That call then reuses the cache. A quant format's plugin fits from
    it before it hands oQ its configured format (docs/quant-formats.md). A
    calibration's reference is made beside the cache; a format writer makes
    and pins its own ``<source>.verify.reference.{npz,json}`` pair instead.

    ``settings`` are quantize_oq_streaming's other arguments, those of the
    run that will reuse the cache (group_size, text_only, dtype,
    preserve_mtp, trust_remote_code, the imatrix_* settings,
    stream_calibration, sensitivity_map_override, progress_callback, ...).
    Returns the cache's entries and metadata."""
    if not imatrix_cache_path:
        raise ValueError("calibrate_oq_streaming writes a cache: name its file")
    settings["imatrix_cache_path"] = imatrix_cache_path
    with _writing_nothing(model_path, oq_level, settings) as run:
        _calibrate_oq_run(run)
        _source_reference(run)
        return run["imatrix_data"]


@contextlib.contextmanager
def _writing_nothing(model_path, oq_level, settings, **fixed):
    """A run of oQe that writes no checkpoint (a calibration alone, or its
    offers), opened as quantize_oq_streaming(model_path, output, oq_level,
    enhanced=True, **fixed, **settings) would be: ``settings`` the run's
    own, ``enhanced=True`` among them or not. Its output folder, and a
    calibration proxy a model above the calibration budget needs, are made
    beside the imatrix cache (a temporary folder without one) and removed;
    a refused run leaves none of the folders made for the cache."""
    if not settings.pop("enhanced", True):
        raise ValueError("a run without a checkpoint is oQe's: enhanced is True")
    cache = settings.get("imatrix_cache_path")
    parent = Path(cache).parent if cache else None
    made = []
    if parent is not None:
        made = [folder for folder in (parent, *parent.parents)]
        made = made[: next(i for i, folder in enumerate(made) if folder.exists())]
        parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=parent) as scratch:
            run = _open_oq_run(
                model_path,
                str(Path(scratch) / "output"),
                oq_level,
                enhanced=True,
                **fixed,
                **settings,
            )
            if run["normalized_model_type"] == "deepseek_v41":
                raise ValueError(
                    "oQ calibrates a deepseek_v41 checkpoint inside a writer of "
                    "its own, which takes no quant format"
                )
            yield run
    except BaseException:
        # The deepest first.
        for folder in made:
            with contextlib.suppress(OSError):
                folder.rmdir()
        raise


class FormatOffer(NamedTuple):
    """A matrix oQ offers a quant format: its tensor's name in the checkpoint,
    its shape, a function that reads the source's floats of it (as the
    writer reads them, one tensor at a time), the importance oQ hands
    ``encode`` with it, and the bits and group size the level gives it."""

    name: str
    shape: tuple
    load: Callable[[], Any]
    importance: Any
    bits: int
    group_size: int


def _logical_shapes(all_weights) -> dict:
    """Each tensor's shape as the writer reads it, without reading one."""
    if hasattr(all_weights, "plan_shape"):
        # A plan: no iteration of its own, its keys.
        planned = all_weights.keys()
        return {name: tuple(all_weights.plan_shape(name)) for name in planned}
    if hasattr(all_weights, "logical_metadata"):
        shapes = {
            name: tuple(shape)
            for name, (shape, _) in all_weights.logical_metadata().items()
        }
        # What a sanitize set eagerly (an unreplayable one's fallback): held,
        # and over a checkpoint's tensor of the same name.
        shapes.update(
            (name, tuple(tensor.shape))
            for name, tensor in all_weights._overrides.items()
        )
        return shapes
    return {name: tuple(tensor.shape) for name, tensor in all_weights.items()}


def iter_format_offers(model_path: str, oq_level: float, quant_format, **settings):
    """Each matrix that ``quantize_oq_streaming(model_path, output, oq_level,
    enhanced=True, quant_format=quant_format, **settings)`` offers its quant
    format, in the order it writes them, as a FormatOffer: decided by the
    writer's own code after the same calibration and plan, and nothing else
    (a matrix the format's layout or encode would then decline is offered
    all the same). Reads the calibration weights and retains the measured
    priorities used to assign bits. Naming ``imatrix_cache_path`` also keeps
    the imatrix for the writer. A plugin fits its format from these, then hands
    oQ the fitted object (docs/quant-formats.md)."""
    if quant_format is None:
        raise ValueError(
            "iter_format_offers offers a quant format's matrices: name one"
        )
    with _writing_nothing(
        model_path, oq_level, settings, quant_format=quant_format
    ) as run:
        _calibrate_oq_run(run)
        _plan_oq_run(run)
        all_weights = run["all_weights"]
        folded = _muse_spark_folded_scales(
            all_weights, run["config"], run["oq_level"], run["group_size"]
        )
        shapes = _logical_shapes(all_weights)
        for name in list(all_weights.keys()):
            if (
                name in folded
                or _kept_packed(run, all_weights, name) is not None
                or _dropped(run, name)
            ):
                continue
            quantized = _quantized_at(run, name, shapes[name])
            if quantized is None:
                continue
            offer = _format_offer(run, name, shapes[name], *quantized)
            if offer.offered:
                yield FormatOffer(
                    name,
                    shapes[name],
                    functools.partial(all_weights.__getitem__, name),
                    offer.importance,
                    quantized[0],
                    quantized[1],
                )


class _OQRun(dict):
    """A quantization's state between its phases, by name: what one phase
    binds and a later one reads. quantize_oq_streaming runs the phases in
    order; calibrate_oq_streaming the first two, iter_format_offers the
    first three and the writer's decisions."""


def _dropped(run: _OQRun, tensor_name: str) -> bool:
    """Whether the run writes no ``tensor_name``: a vision or audio tensor
    of a text-only run, an MTP tensor of a run that keeps none."""
    return (
        run["text_only"]
        and (_is_vision_tensor(tensor_name) or _is_audio_tensor(tensor_name))
    ) or (not run["preserve_mtp"] and _is_mtp_tensor(tensor_name))


def _quantized_at(run: _OQRun, tensor_name: str, shape) -> tuple | None:
    """The (bits, group size, mode) the run's level gives ``tensor_name`` of
    ``shape``, or None for a tensor oQ does not quantize (a norm, a bias, a
    table kept with preserve_ngram_table)."""
    if not _should_quantize_tensor(tensor_name, shape) or (
        run["preserve_ngram_table"]
        and _is_qwen4_exp_ngram_embedding_tensor(tensor_name, run["config"])
    ):
        return None
    return _get_predicate_bits(
        tensor_name, run["config"], run["oq_level"], run["group_size"]
    )


def _oqh_target(run: _OQRun, tensor_name: str) -> bool:
    """Whether the run's oQh pass writes ``tensor_name`` (#5317): the main
    pass writes nothing of it. Empty plan unless the run is oQh's."""
    return tensor_name.removesuffix(".weight") in run.get("oqh_plan", ())


def _kept_packed(run: _OQRun, all_weights, tensor_name: str) -> dict | None:
    """The packed form's info of a pre-quantized source tensor written as
    the source has it (at or below the level's bits: no dequant-requant), or
    None. An oQh target is never: the oQh pass writes it from the source."""
    if not hasattr(all_weights, "pop_packed") or _dropped(run, tensor_name):
        return None
    src_info = all_weights.source_quant_info(tensor_name)
    if src_info is None or _oqh_target(run, tensor_name):
        return None
    quantized = _quantized_at(run, tensor_name, all_weights.plan_shape(tensor_name))
    if quantized is None or quantized[0] is None or quantized[0] < src_info["bits"]:
        return None
    return src_info


class _Offer(NamedTuple):
    """What the run does with a matrix it quantizes, as its format sees it:
    whether oQ's affine takes it (its K whole groups), its importance (or
    None), the report its lookup counts in, its layer's path, and whether
    the format is offered it; else why not: no module of the model it loads
    as holds it (``unwalked``), or the class that holds it loads no format
    (``unloaded``)."""

    grouped: bool
    importance: Any
    looked_up: dict | None
    base: str
    offered: bool
    unwalked: bool
    unloaded: str | None


def _format_offer(run: _OQRun, tensor_name: str, shape, bits, gs, qmode) -> _Offer:
    """The writer's decision for a matrix it quantizes, and the format's
    offer: the source's own floats of a matrix oQe weighs, held at its path
    and shape by a module whose class loads the format."""
    quant_fmt = run["quant_fmt"]
    # oQ's affine keeps a matrix whose K is whole groups. A format is asked
    # of any matrix that oQe weighs: its groups may be its own.
    grouped = bits is not None and shape[-1] % gs == 0
    importance = looked_up = unloaded = None
    offered = unwalked = False
    base = tensor_name
    if base.endswith(".weight"):
        base = base[:-7]
    if grouped or quant_fmt is not None:
        # Outside oQ's groups a matrix is written in floats unless the format
        # takes it: its importance is looked up for the format alone, and
        # counted only if the format takes it.
        looked_up = run["imatrix_report"] if grouped else _no_lookups()
        if run["imatrix_data"] is not None and qmode == "affine":
            importance = _lookup_imatrix_importance(
                run["imatrix_data"],
                tensor_name,
                tuple(shape),
                config=run["config"],
                strict=run["imatrix_strict"] and grouped,
                report=looked_up,
            )
        if quant_fmt is not None and importance is not None:
            held = run["module_classes"].get(base)
            if held is None or held[2] != tuple(shape):
                unwalked = grouped
            elif held[1]:
                offered = _encodable(shape)
            elif grouped:
                unloaded = held[0]
    return _Offer(grouped, importance, looked_up, base, offered, unwalked, unloaded)


def _open_oq_run(
    model_path: str,
    output_path: str | Path,
    oq_level: int,
    group_size: int = 64,
    progress_callback: Callable[[str, float], None] | None = None,
    text_only: bool = False,
    target_bpw: float | None = None,
    hard_cap_bpw: float | None = None,
    sensitivity_model_path: str = "",
    dtype: str = "bfloat16",
    preserve_mtp: bool = False,
    auto_proxy_sensitivity: bool = True,
    trust_remote_code: bool = False,
    enhanced: bool = False,
    imatrix_cache_path: str = "",
    imatrix_reuse_cache: bool = True,
    imatrix_strict: bool = False,
    imatrix_num_samples: int = 128,
    imatrix_seq_length: int = 512,
    sensitivity_map_override: dict[int | str, float] | None = None,
    stream_calibration: bool | None = None,
    preserve_ngram_table: bool = False,
    hadamard: bool = False,
    quant_format: Any = None,
) -> _OQRun:
    """quantize_oq_streaming's checks and its source's config, before a
    weight is read: the arguments, the quant format and its record, the
    families refused, the oQh targets."""
    if oq_level not in OQ_LEVELS:
        raise ValueError(
            f"Invalid oQ level {oq_level}. Must be one of {sorted(OQ_LEVELS)}"
        )
    if dtype not in OQ_DTYPES:
        raise ValueError(f"Invalid dtype {dtype!r}. Must be one of {OQ_DTYPES}")
    target_dtype = mx.bfloat16 if dtype == "bfloat16" else mx.float16
    if hadamard:
        enhanced = True
    if hadamard and quant_format is not None:
        raise ValueError(
            "oQh's hadamard and a quant format are different writers: pass one"
        )
    quant_fmt = None
    if quant_format is not None:
        from . import formats

        given = isinstance(quant_format, formats.QuantFormat)
        mode = quant_format.mode if given else quant_format
        if not enhanced:
            raise ValueError(
                f"quant format {mode!r} encodes with oQe's importance: "
                "pass enhanced=True"
            )
        if formats._mlx_runs(mode):
            # Its checkpoint would record a format of a mode MLX's layers
            # take, which a load refuses: MLX's modes are written as MLX's.
            raise ValueError(
                f"quant format {mode!r} is one of MLX's own modes: oQ "
                "writes it without a quant format"
            )
        quant_fmt = formats.get(mode)
        if quant_fmt is None:
            raise ValueError(
                f"no quant format is registered for mode {mode!r}: "
                "install its plugin"
            )
        if given:
            # A plugin's object, configured (a fitted table): of the class
            # whose accept() reads the record back at load.
            if type(quant_format) is not type(quant_fmt):
                raise ValueError(
                    f"quant format {mode!r} is registered as "
                    f"{type(quant_fmt).__name__}, not {type(quant_format).__name__}: "
                    "pass an object of the registered class"
                )
            if (
                quant_format.tensors,
                quant_format.shared_tensors,
                quant_format.codes_name,
                quant_format.contract,
            ) != (
                quant_fmt.tensors,
                quant_fmt.shared_tensors,
                quant_fmt.codes_name,
                quant_fmt.contract,
            ):
                raise ValueError(
                    f"quant format {mode!r} is configured with tensors "
                    f"{quant_format.tensors}, shared "
                    f"{quant_format.shared_tensors} and codes "
                    f"{quant_format.codes_name!r} at contract "
                    f"{quant_format.contract}, registered with "
                    f"{quant_fmt.tensors}, shared {quant_fmt.shared_tensors} "
                    f"and codes {quant_fmt.codes_name!r} at "
                    f"{quant_fmt.contract}: "
                    "the checkpoint would not load; report it to the plugin"
                )
            registered, quant_fmt = quant_fmt, quant_format
        else:
            registered = quant_fmt
        quant_record = quant_fmt.record()
        try:
            # What config.json stores: strict JSON, in UTF-8.
            text = json.dumps(quant_record, allow_nan=False, ensure_ascii=False)
            kept = json.loads(text.encode("utf-8"))
        except (TypeError, ValueError):
            kept = None
        if not isinstance(quant_record, dict) or kept != quant_record:
            raise ValueError(
                f"quant format {mode!r} gives the record {quant_record!r}, "
                "not a dict that JSON keeps as it is: report it to the plugin"
            )
        # The checked copy: a record the format changes later is not stored.
        quant_record = kept
        # What lays the checkpoint's matrices out when it loads: the
        # registered format says whether it lays one out, the object its
        # accept() returns for this record lays it out.
        reader = _format_reader(registered, copy.deepcopy(quant_record))

    if imatrix_cache_path and Path(imatrix_cache_path).is_dir():
        raise ValueError(
            f"imatrix_cache_path {imatrix_cache_path} is a folder: name the "
            "cache's file"
        )
    source = Path(model_path)
    output = Path(output_path)
    if output.exists():
        raise ValueError(f"Output directory already exists: {output_path}")
    final_output = None
    if quant_fmt is not None:
        # Written beside its place, where no scan serves it, until verified.
        final_output, output = output, output.with_name(output.name + UNVERIFIED_SUFFIX)
        if output.exists():
            raise ValueError(f"Output directory already exists: {output}")

    _progress_last_log = {"time": 0.0, "pct": -100.0, "detail": ""}

    def cb(
        phase: str,
        pct: float,
        detail: str = "",
        meta: dict[str, Any] | None = None,
    ) -> None:
        _emit_progress(progress_callback, phase, pct, detail, meta)
        now = _time.monotonic()
        should_log = (
            pct >= 100.0
            or pct - float(_progress_last_log["pct"]) >= 2.0
            or now - float(_progress_last_log["time"]) >= 10.0
            or (detail and detail != _progress_last_log["detail"])
        )
        if should_log:
            message = detail or phase
            logger.info("oQ%s progress %.1f%%: %s", f"{oq_level:g}", pct, message)
            _progress_last_log.update({"time": now, "pct": pct, "detail": detail})

    config_path = source / "config.json"
    with open(config_path) as f:
        config = json.load(f)
    normalized_model_type = str(config.get("model_type", "")).lower().replace("-", "_")
    mimo_multimodal = (
        normalized_model_type in {"mimo_v2", "mimo_v2_flash"}
        and _has_vision_subconfig(config)
        and not text_only
    )
    own_writer = normalized_model_type in ("deepseek_v41", "muse_spark")
    if quant_fmt is not None and own_writer:
        raise ValueError(
            f"oQ writes a {config.get('model_type')} checkpoint through a writer "
            "of its own, which takes no quant format; write it without a quant "
            "format"
        )
    if hadamard and not oqh_targets.supports(config):
        raise ValueError(
            f"oQh does not support model_type {config.get('model_type')!r}"
        )
    oqh_cap = hadamard and oqh_targets.scheme_for(config).max_level
    if oqh_cap and oq_level >= oqh_cap:
        raise ValueError(
            f"oQh for model_type {config.get('model_type')!r} takes levels "
            f"below oQ{oqh_cap:g}"
        )
    if quant_fmt is not None:
        refused = _unverified_family(config)
        if refused is not None:
            fix = (
                "name its model type in its config"
                if refused[0] == "untyped"
                else "have the family verified"
            )
            raise FormatRefusedError(
                f"oQ writes no {refused[0]} checkpoint in it: {refused[1]}; write "
                f"it without a quant format, or {fix}",
                mode=quant_fmt.mode,
            )
        # Some checkpoints declare the native reader as their model type;
        # others declare its ordinary backbone and ship the decision head.
        native = normalized_model_type
        if native not in {
            "mimo_v2",
            "mimo_v2_flash",
            "clef",
            "d1",
            "d3",
            "openjev",
            "ernie5_5_moe",
        }:
            normalized = {**config, "model_type": normalized_model_type}
            native = decision_kind(source, normalized, use_name_hint=False)
            if native is None:
                route = detect_model_type(source)
                if route in {
                    "embedding",
                    "reranker",
                    "audio_stt",
                    "audio_tts",
                    "audio_sts",
                }:
                    native = route
        if native:
            raise FormatRefusedError(
                f"oQ writes no {native} checkpoint in a quant format: its native "
                "reader cannot load format layers; write it without a quant format",
                mode=quant_fmt.mode,
            )
    if inkling2_layout.is_inkling2(config):
        # The model class is needed before any calibration load registers it.
        apply_inkling2_patch()
    return _OQRun(locals())


def _calibrate_oq_run(run: _OQRun) -> None:
    """The source's weights indexed and oQe's calibration (the imatrix,
    collected or read from its cache)."""
    cb = run.get("cb")
    config = run.get("config")
    dtype = run.get("dtype")
    enhanced = run.get("enhanced")
    group_size = run.get("group_size")
    hadamard = run.get("hadamard")
    imatrix_cache_path = run.get("imatrix_cache_path")
    imatrix_num_samples = run.get("imatrix_num_samples")
    imatrix_reuse_cache = run.get("imatrix_reuse_cache")
    imatrix_seq_length = run.get("imatrix_seq_length")
    imatrix_strict = run.get("imatrix_strict")
    mimo_multimodal = run.get("mimo_multimodal")
    model_path = run.get("model_path")
    normalized_model_type = run.get("normalized_model_type")
    oq_level = run.get("oq_level")
    output = run.get("output")
    preserve_mtp = run.get("preserve_mtp")
    sensitivity_map_override = run.get("sensitivity_map_override")
    sensitivity_model_path = run.get("sensitivity_model_path")
    source = run.get("source")
    stream_calibration = run.get("stream_calibration")
    text_only = run.get("text_only")
    trust_remote_code = run.get("trust_remote_code")
    if (
        normalized_model_type in MLX_LM_TEXT_ONLY_MODEL_TYPES
        and _has_vision_subconfig(config)
        and not text_only
        and not mimo_multimodal
    ):
        logger.warning(
            "oQ only supports the %s text backbone; enabling text-only output",
            config.get("model_type"),
        )
        text_only = True
    _validate_oq_dtype_for_model(config, dtype)
    ernie5_5_oq.check_level(config, oq_level)
    if decision_kind(source, config) == "d3":
        if text_only:
            raise ValueError(
                "Decision 3.0 reads images with its vision tower; text-only "
                "output is not supported"
            )
        d3_config = json.loads((source / D3_DECISION_CONFIG).read_text())
        if d3_config.get("attention_mode") == "noncausal_full_attention":
            config["_oq_noncausal_attention"] = True
    static_sensitivity_map = _normalize_sensitivity_map_override(
        config, sensitivity_map_override
    )
    if _configure_minimax_shared_expert_layout(config, oq_level):
        logger.info(
            "oQ%s: MiniMax M3 shared expert will remain separate for mixed-bit "
            "quantization",
            f"{oq_level:g}",
        )
    config["_oq_use_budget_plan"] = oq_level in _OQ_BPW_TARGETS
    capture_skip = _muse_spark_passthrough_capture_skip(config, oq_level, group_size)
    if capture_skip:
        config["_oq_imatrix_capture_skip"] = capture_skip
    if not text_only:
        _optiq_vision_sidecar(source)

    output.mkdir(parents=True, exist_ok=True)

    cb("loading", 5.0, "Reading model config")

    weight_files = _source_weight_files(source)
    if not weight_files:
        raise ValueError(f"No .safetensors files found in {model_path}")

    cb("loading", 8.0, "Indexing source weights")

    all_weights = _LazyTensorIndex(
        weight_files,
        allow_mxfp8_scale_inv_passthrough=(
            _uses_minimax_mxfp8_scale_inv_source(config)
        ),
        config=config,
    )
    if inkling2_layout.is_inkling2(config):
        capture_skip = _inkling2_passthrough_capture_skip(
            all_weights, config, oq_level, group_size
        )
        if capture_skip:
            config["_oq_imatrix_capture_skip"] = capture_skip
    if (
        preserve_mtp
        and not any(_is_mtp_tensor(k) for k in all_weights.keys())
        and not _source_has_nextn_tensors(all_weights.keys(), config)
    ):
        logger.warning(
            "Preserve MTP requested for %s, but no mtp.* tensors were found "
            "in the checkpoint; disabling MTP preservation",
            source.name,
        )
        preserve_mtp = False

    logger.info(
        f"oQ{oq_level:g} streaming: {len(all_weights)} tensors in "
        f"{len(weight_files)} shards"
    )

    sensitivity_map_path = Path(model_path, "oq_sensitivity_map.json")
    from omlx.settings import get_system_memory as _get_system_memory

    # Size admission for the representation used by the calibration loader:
    # dequantized logical weights for ordinary native-FP8 sources, or packed
    # storage for sources measured through quantized modules.
    _calibration_bytes = _calibration_footprint_bytes(
        all_weights,
        _checkpoint_storage_bytes(weight_files),
        config,
    )
    _system_ram = _get_system_memory()
    _calibration_budget = _calibration_memory_budget(
        _calibration_bytes,
        fallback_system_bytes=_system_ram,
        # A proxy of Inkling 2 would be as large as its packed source, so only
        # the live capacity limits calibration.
        model_fraction=(
            1.0 if inkling2_layout.is_inkling2(config) else _MAX_MODEL_RAM_FRACTION
        ),
    )
    _model_requires_proxy = bool(_calibration_budget["requires_proxy"])
    if _model_requires_proxy and static_sensitivity_map is None:
        logger.info(
            f"oQ{oq_level:g}: calibration footprint ({_format_size(_calibration_bytes)}) "
            f"exceeds {int(_MAX_MODEL_RAM_FRACTION * 100)}% of calibration "
            "capacity "
            f"({_format_size(int(_calibration_budget['capacity_bytes']))}; "
            f"limit={_format_size(int(_calibration_budget['model_limit_bytes']))}, "
            "system available="
            f"{_format_size(int(_calibration_budget['system_available_bytes']))}, "
            "Metal available="
            f"{_format_size(int(_calibration_budget['metal_available_bytes']))}). "
            "Full-model calibration will use a proxy."
        )
    elif _model_requires_proxy:
        logger.info(
            "oQ%s: static sensitivity override supplied; skipping the "
            "full-model sensitivity proxy",
            f"{oq_level:g}",
        )

    # Memory-safe calibration proxy, shared between oQe imatrix collection and
    # auto-proxy sensitivity so an over-budget run builds it at most once.
    # Built lazily (an imatrix cache hit never pays for it) and deleted as
    # soon as the last calibration pass is done.
    _ram_safe_proxy_dir: Path | None = None

    def _ensure_ram_safe_proxy() -> Path:
        nonlocal _ram_safe_proxy_dir
        if _ram_safe_proxy_dir is None and inkling2_layout.is_inkling2(config):
            raise RuntimeError(
                "Inkling 2 calibrates on its packed source model, which needs "
                f"{_format_size(_calibration_bytes)} of live memory but only "
                f"{_format_size(int(_calibration_budget['capacity_bytes']))} is "
                "available, and no smaller proxy exists. Stop other model "
                "servers, or pass sensitivity_map_override and an existing "
                "imatrix cache."
            )
        if _ram_safe_proxy_dir is None:
            logger.warning(
                f"oQ{oq_level:g}: calibration footprint ({_format_size(_calibration_bytes)}) "
                "exceeds the "
                f"{_format_size(int(_calibration_budget['model_limit_bytes']))} "
                "full-model calibration limit. Building a uniform "
                f"{_PROXY_QUANT_BITS}-bit proxy on disk for the calibration "
                "passes."
            )
            candidate = _build_proxy_for_sensitivity(
                model_path,
                config=config,
                dtype=dtype,
                working_dir=str(output.parent),
                trust_remote_code=trust_remote_code,
                preserve_mtp=preserve_mtp,
                text_only=text_only,
            )
            proxy_bytes = _checkpoint_storage_bytes(candidate.glob("*.safetensors"))
            proxy_resident_bytes = _calibration_resident_checkpoint_bytes(
                candidate,
                config,
            )
            prebuild_capacity = int(_calibration_budget["capacity_bytes"])
            prebuild_limit = int(_calibration_budget["model_limit_bytes"])
            if prebuild_capacity > 0 and proxy_resident_bytes > prebuild_limit:
                shutil.rmtree(candidate, ignore_errors=True)
                raise RuntimeError(
                    "calibration proxy is still too large for the pre-build live "
                    f"memory budget (proxy={_format_size(proxy_bytes)}, "
                    f"resident={_format_size(proxy_resident_bytes)}, "
                    f"limit={_format_size(prebuild_limit)}, "
                    f"capacity={_format_size(prebuild_capacity)})"
                )
            _ram_safe_proxy_dir = candidate
            logger.info(
                f"oQ{oq_level:g}: calibration proxy size "
                f"{_format_size(proxy_bytes)} on disk, resident calibration "
                f"footprint {_format_size(proxy_resident_bytes)} within "
                f"{_format_size(prebuild_limit)} pre-build live memory limit"
            )
        return _ram_safe_proxy_dir

    def _cleanup_ram_safe_proxy() -> None:
        nonlocal _ram_safe_proxy_dir
        if _ram_safe_proxy_dir is not None and _ram_safe_proxy_dir.exists():
            shutil.rmtree(_ram_safe_proxy_dir, ignore_errors=True)
            logger.info(
                f"oQ{oq_level:g}: cleaned up calibration proxy at {_ram_safe_proxy_dir}"
            )
        _ram_safe_proxy_dir = None

    cb("loading", 12.0, "Preparing quantization inputs")

    imatrix_data: OQImatrixData | None = None
    imatrix_report: dict[str, Any] | None = None
    stream_imatrix = False
    streamed_sensitivity_map: dict | None = None
    if enhanced:
        requested_imatrix_cache = imatrix_cache_path
        if imatrix_num_samples < 1:
            raise ValueError("imatrix_num_samples must be >= 1")
        if imatrix_seq_length < 1:
            raise ValueError("imatrix_seq_length must be >= 1")
        if not imatrix_cache_path:
            imatrix_cache_path = str(
                output.parent
                / ".oqe_imatrix"
                / (
                    f"{source.name}-oQe-s{int(imatrix_num_samples)}"
                    f"-l{int(imatrix_seq_length)}.npz"
                )
            )
        cb("imatrix", 13.0, "Preparing oQe imatrix calibration")

        stream_imatrix = _resolve_stream_calibration(
            stream_calibration,
            model_exceeds_ram=_model_requires_proxy,
            model_type=str(config.get("model_type", "")),
            block_fp8=_block_fp8_source(config),
        )
        if stream_imatrix:
            logger.info(
                f"oQ{oq_level:g}: oQe imatrix will stream one layer at a "
                "time from the source checkpoint (no calibration proxy)"
            )
        elif hadamard and _model_requires_proxy:
            raise ValueError(
                "oQh needs the original weights during calibration; this source "
                "only fits in memory through a proxy"
            )
        # When the streamed sweep is going to visit every layer anyway and
        # this build still needs a measured sensitivity map, fuse the qdq
        # measurement into that sweep: one weight load serves both passes.
        fuse_sensitivity = (
            stream_imatrix
            and static_sensitivity_map is None
            and not sensitivity_map_path.exists()
            and not sensitivity_model_path
        )

        def _imatrix_load_path() -> str:
            cb(
                "imatrix",
                13.0,
                "Building RAM-safe proxy for imatrix calibration",
            )
            return str(_ensure_ram_safe_proxy())

        try:
            imatrix_data = _load_or_collect_imatrix(
                model_path,
                config,
                cache_path=imatrix_cache_path,
                reuse_cache=imatrix_reuse_cache,
                num_samples=int(imatrix_num_samples),
                seq_length=int(imatrix_seq_length),
                strict=imatrix_strict,
                trust_remote_code=trust_remote_code,
                progress_callback=cb,
                progress_start=13.0,
                progress_end=18.0,
                load_path_factory=(
                    _imatrix_load_path
                    if (_model_requires_proxy and not stream_imatrix)
                    else None
                ),
                stream_calibration=stream_imatrix,
                measure_sensitivity=fuse_sensitivity,
                sensitivity_oq_level=oq_level,
                sensitivity_num_samples=_SENS_NUM_SAMPLES,
                sensitivity_seq_length=_SENS_SEQ_LENGTH,
                require_mtp_entries=preserve_mtp,
            )
        except BaseException:
            _cleanup_ram_safe_proxy()
            raise
        if fuse_sensitivity and not imatrix_data.reused:
            # Fresh fused collection; a cache hit skips the sweep and the
            # sensitivity branches below fall back to a standalone streamed
            # measurement instead (a cached map may predate this oq_level).
            streamed_sensitivity_map = (
                imatrix_data.metadata.get("collection", {}).get("sensitivity_map")
                or None
            )
        cb("imatrix", 18.0, "oQe imatrix calibration ready")
        imatrix_report = {
            "enabled": True,
            "cache_path": imatrix_data.path,
            "cache_reused": imatrix_data.reused,
            "entry_count": len(imatrix_data.entries),
            "calib_dataset": imatrix_data.metadata.get(
                "calib_dataset", _OQE_CALIB_DATASET
            ),
            "collection": imatrix_data.metadata.get("collection", {}),
            "expert_coverage": imatrix_data.metadata.get("expert_coverage", {}),
            "applied": [],
            "missing": [],
            "mismatched": [],
            "zero_count_experts": 0,
        }
    run.update((k, v) for k, v in locals().items() if k != "run")


def _fitted_sensitivity(run: _OQRun, measure: Callable[[], dict]) -> dict:
    """Use one measured priority map for a fit and the corresponding write.

    Live capacity can select a different measurement route between the two.
    The first measurement for this source, level and calibration policy
    determines their widths. Their requested bit budgets still apply afresh.
    """
    import fcntl

    from .settings import resolve_default_base_path

    cache = run["requested_imatrix_cache"]
    parent = Path(cache).parent if cache else resolve_default_base_path() / "cache"
    directory = parent / ".oqe-sensitivity"
    metadata = run["imatrix_data"].metadata
    signature = {
        "version": 1,
        "source_path": str(run["source"].resolve()),
        "source": metadata["source_hash"],
        "corpus": metadata["calib_data_hash"],
        "level": float(run["oq_level"]),
        "dtype": run["dtype"],
        "preserve_mtp": run["preserve_mtp"],
        "stream": run["stream_calibration"],
        "auto_proxy": run["auto_proxy_sensitivity"],
        "trust_remote_code": run["trust_remote_code"],
        "samples": run["imatrix_num_samples"],
        "length": run["imatrix_seq_length"],
    }
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{key}.json"
    # Lock a stable inode. A failed measurement leaves the next caller free
    # to retry; a concurrent writer cannot replace the fit's winning map.
    with (directory / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            return json.loads(path.read_text())
        scores = measure()
        if scores:
            _atomic_write_json(path, scores)
        return scores


def _plan_oq_run(run: _OQRun) -> None:
    """The sensitivity of each layer, the plan of bits, and with a quant
    format the class of the module that holds each matrix in the model the
    checkpoint loads as."""
    _calibration_budget = run.get("_calibration_budget")
    _calibration_bytes = run.get("_calibration_bytes")
    _cleanup_ram_safe_proxy = run.get("_cleanup_ram_safe_proxy")
    _ensure_ram_safe_proxy = run.get("_ensure_ram_safe_proxy")
    _model_requires_proxy = run.get("_model_requires_proxy")
    all_weights = run.get("all_weights")
    auto_proxy_sensitivity = run.get("auto_proxy_sensitivity")
    cb = run.get("cb")
    config = run.get("config")
    dtype = run.get("dtype")
    enhanced = run.get("enhanced")
    group_size = run.get("group_size")
    hadamard = run.get("hadamard")
    hard_cap_bpw = run.get("hard_cap_bpw")
    model_path = run.get("model_path")
    oq_level = run.get("oq_level")
    preserve_mtp = run.get("preserve_mtp")
    quant_fmt = run.get("quant_fmt")
    sensitivity_map_path = run.get("sensitivity_map_path")
    sensitivity_model_path = run.get("sensitivity_model_path")
    source = run.get("source")
    static_sensitivity_map = run.get("static_sensitivity_map")
    stream_imatrix = run.get("stream_imatrix")
    streamed_sensitivity_map = run.get("streamed_sensitivity_map")
    target_bpw = run.get("target_bpw")
    text_only = run.get("text_only")
    trust_remote_code = run.get("trust_remote_code")

    def measure():
        # --- Sensitivity measurement (before sanitize-plan discovery) ---------
        # Must run before _build_model_sanitizer + _discover_sanitize_plan,
        # because the discovery pass feeds _TrackedTensor proxies through
        # Model.sanitize which corrupts mutable state in the MTP sanitize
        # patch (weights.pop on tracked objects). Running sensitivity first
        # ensures vlm_load_model sees a pristine patch chain.
        if sensitivity_model_path:
            logger.info(f"oQ{oq_level:g}: measuring sensitivity via proxy model")
            sensitivity_map = _measure_sensitivity_from_quantized_model(
                sensitivity_model_path,
                config,
                oq_level,
                num_samples=128,
                seq_length=256,
                trust_remote_code=trust_remote_code,
            )
        elif streamed_sensitivity_map:
            logger.info(
                f"oQ{oq_level:g}: sensitivity measured in the fused streaming "
                f"calibration sweep ({len(streamed_sensitivity_map)} layers)"
            )
            sensitivity_map = streamed_sensitivity_map
        elif stream_imatrix:
            # Streaming calibration is active but the fused sweep never ran
            # (imatrix cache hit). Measure with a standalone streamed pass:
            # still the real weights, still no proxy, no whole-model load.
            logger.info(
                f"oQ{oq_level:g}: measuring sensitivity by streaming layers "
                "from the source checkpoint (no calibration proxy)"
            )
            sensitivity_map = _measure_sensitivity_streaming(
                model_path,
                config,
                oq_level,
                num_samples=_SENS_NUM_SAMPLES,
                seq_length=_SENS_SEQ_LENGTH,
                trust_remote_code=trust_remote_code,
            )
        elif not _model_requires_proxy and _uses_quantized_source_sensitivity(config):
            # Native FP8/MXFP8 sources load as quantized modules. The raw QDQ
            # measurement only perturbs float Linears, so measure on the source
            # itself with the re-quantization perturbation instead.
            logger.info(
                f"oQ{oq_level:g}: pre-quantized FP8/MXFP8 source, measuring "
                "sensitivity on source"
            )
            sensitivity_map = _measure_sensitivity_from_quantized_model(
                model_path,
                config,
                oq_level,
                num_samples=128,
                seq_length=256,
                trust_remote_code=trust_remote_code,
            )
        elif _model_requires_proxy and auto_proxy_sensitivity:
            logger.warning(
                f"oQ{oq_level:g}: calibration footprint ({_format_size(_calibration_bytes)}) "
                "exceeds the "
                f"{_format_size(int(_calibration_budget['model_limit_bytes']))} "
                "full-model calibration limit. Auto-building a uniform "
                f"{_PROXY_QUANT_BITS}-bit proxy on disk so sensitivity "
                "measurement stays data-driven."
            )
            try:
                _proxy_dir = _ensure_ram_safe_proxy()
                logger.info(
                    f"oQ{oq_level:g}: proxy ready at {_proxy_dir}, "
                    "measuring sensitivity"
                )
                sensitivity_map = _measure_sensitivity_from_quantized_model(
                    str(_proxy_dir),
                    config,
                    oq_level,
                    num_samples=128,
                    seq_length=256,
                    trust_remote_code=trust_remote_code,
                )
            except (FormatRefusedError, LoadHookError):
                raise
            except Exception as e:
                raise RuntimeError(
                    f"oQ{oq_level:g}: auto-proxy sensitivity failed ({e}). "
                    "Pass sensitivity_model_path with a pre-quantized version "
                    "of this model, or run on a machine with enough RAM for "
                    "full-fp16 sensitivity measurement."
                ) from e
            finally:
                _cleanup_ram_safe_proxy()
        elif _model_requires_proxy:
            raise RuntimeError(
                f"oQ{oq_level:g}: model exceeds {int(_MAX_MODEL_RAM_FRACTION * 100)}% "
                "of live calibration memory and auto_proxy_sensitivity is disabled. "
                "Enable auto_proxy_sensitivity, pass sensitivity_model_path "
                "with a pre-quantized version of this model, or run on a "
                "machine with enough RAM."
            )
        else:
            logger.info(
                f"oQ{oq_level:g}: measuring layer sensitivity for streaming path"
            )
            sensitivity_map = _measure_sensitivity(
                model_path,
                config,
                oq_level,
                num_samples=128,
                seq_length=256,
                trust_remote_code=trust_remote_code,
            )
        return sensitivity_map

    try:
        if static_sensitivity_map is not None:
            sensitivity_map = static_sensitivity_map
            logger.info(
                "oQ%s: static sensitivity override applied to layers %s",
                f"{oq_level:g}",
                ",".join(str(idx) for idx in sensitivity_map),
            )
        elif sensitivity_map_path.exists():
            sensitivity_map = json.loads(
                sensitivity_map_path.read_text(encoding="utf-8")
            )
            logger.info(f"{sensitivity_map_path} found, skipping measuring.")
        elif quant_fmt is not None and not sensitivity_model_path:
            sensitivity_map = _fitted_sensitivity(run, measure)
        else:
            sensitivity_map = measure()
        # Single enforcement point. Inner measurement helpers may return {} on
        # load / calibration / layer-discovery failure; treat that as a hard
        # error here so the rest of quantize_oq_streaming never runs without a
        # data-driven sensitivity map.
        if not sensitivity_map:
            raise RuntimeError(
                f"oQ{oq_level:g}: sensitivity measurement produced no scores. "
                "Check the preceding log lines for the root cause (model load, "
                "calibration data, or layer discovery), and either fix it or "
                "pass an explicit sensitivity_model_path."
            )
    finally:
        _cleanup_ram_safe_proxy()
    del measure
    cb(
        "loading",
        19.0 if enhanced else 15.0,
        "Preparing quantization plan",
    )
    # --- Sanitize-plan discovery ------------------------------------------
    if is_qwen4_exp_model_type(_stream_source_model_type(config)):
        # The write path may reach here without any collection having run
        # (imatrix cache hit + sensitivity override), so the vendored
        # mlx_vlm.models.qwen4_exp package may not be exposed yet. Without
        # it the sanitizer build fails and the write would silently fall
        # back to raw checkpoint keys: no expert stacking, predicate rules
        # matching nothing, and a passthrough-sized output.
        _qwen4_exp_apply_compat_patch()
    sanitize_fn = _build_model_sanitizer(
        config,
        text_only=text_only,
        model_path=source,
        preserve_mtp=preserve_mtp,
    )
    source_model_type = _stream_source_model_type(config)
    if sanitize_fn is None and (
        is_qwen4_exp_model_type(source_model_type) or source_model_type == "glm5_next"
    ):
        raise RuntimeError(
            f"no model sanitizer for {source_model_type}: refusing to quantize on raw "
            "checkpoint keys (the recipe's tensor rules would not match)"
        )
    cast_predicate = getattr(sanitize_fn, "_omlx_cast_predicate", None)
    # When preserve_mtp is True, the patched sanitize functions
    # (mlx_lm_mtp/qwen35_model.py and mlx_vlm_mtp/qwen35_vlm_model.py)
    # keep mtp.* in the output and apply the +1 RMSNorm shift to MTP
    # norms. No stash/merge wrapper needed — the patch covers both paths.
    if sanitize_fn is not None:
        try:
            plan = _discover_sanitize_plan(sanitize_fn, all_weights)
            all_weights = _DiscoveredPlan(plan, all_weights)
            logger.info(
                f"oQ{oq_level:g}: discovered streaming sanitize plan, "
                f"{len(all_weights)} output tensors"
            )
        except Exception as e:
            if inkling2_layout.is_inkling2(config):
                raise RuntimeError(
                    f"oQ{oq_level:g}: Inkling 2 sanitize-plan discovery failed "
                    f"({e}); the eager fallback would materialize the whole "
                    "model in BF16"
                ) from e
            if _model_requires_proxy:
                raise RuntimeError(
                    f"oQ{oq_level:g}: streaming sanitize-plan discovery "
                    f"failed ({e}) and the eager fallback is unsafe with "
                    f"calibration footprint {_format_size(_calibration_bytes)} "
                    "exceeding "
                    "the "
                    f"{_format_size(int(_calibration_budget['model_limit_bytes']))} "
                    "full-model calibration limit. Run on a machine with "
                    "enough RAM, or extend _TrackedTensor to cover the "
                    "indexing pattern the sanitize uses."
                ) from e
            logger.warning(
                f"Streaming discovery failed ({e}), falling back to eager sanitize"
            )
            try:
                all_weights = sanitize_fn(all_weights)
                logger.info(
                    f"oQ{oq_level:g}: eager sanitize applied, {len(all_weights)} tensors"
                )
            except Exception as e2:
                logger.warning(f"Sanitize failed ({e2}), using original names")
    config["_oq_non_quantizable"] = _build_non_quantizable_set(config)
    config["_oq_sensitivity_map"] = {str(k): v for k, v in sensitivity_map.items()}
    logger.info(f"oQ{oq_level:g}: sensitivity applied ({len(sensitivity_map)} layers)")
    named_shapes = _collect_named_weight_shapes_from_weights(all_weights)
    if text_only:
        named_shapes = {
            k: v
            for k, v in named_shapes.items()
            if not _is_vision_tensor(k) and not _is_audio_tensor(k)
        }
    if not preserve_mtp:
        # Match the eager path (_should_skip_tensor): when MTP heads are
        # not being preserved, drop ``mtp.*`` tensors from the plan so the
        # quantizer doesn't reserve bits for them and the output shards
        # don't include them. Otherwise the output would carry the source
        # mtp.* weights while the config's mtp_num_hidden_layers gets
        # zeroed by _normalize_mtp_in_config — a config/weights mismatch
        # that breaks VLM load with "Received N parameters not in model".
        named_shapes = {k: v for k, v in named_shapes.items() if not _is_mtp_tensor(k)}
    # Pre-quantized source tensors whose pre-boost target bits already cover
    # the source precision are passed through in their packed form. Price
    # them at their true cost and keep them out of the boost competition.
    # Boosts only ever raise bits, so the passthrough decision is monotone.
    fixed_overrides = {}
    if hasattr(all_weights, "pop_packed"):
        _pre_boost_config = {**config, "_oq_boost_map": {}}
        for _path in named_shapes:
            _info = all_weights.source_quant_info(f"{_path}.weight")
            if _info is None:
                continue
            _floor_bits, _, _ = _get_predicate_bits(
                f"{_path}.weight", _pre_boost_config, oq_level, group_size
            )
            if _floor_bits is not None and _floor_bits >= _info["bits"]:
                fixed_overrides[_path] = {
                    "bits": _info["bits"],
                    "group_size": _info["group_size"],
                    "mode": _info["mode"],
                }
        if fixed_overrides:
            logger.info(
                f"oQ{oq_level:g}: {len(fixed_overrides)} pre-quantized tensors "
                "will pass through in source precision"
            )
    _level_targets = _bpw_targets_for_level(oq_level)
    if _level_targets is not None:
        _t = target_bpw if target_bpw is not None else _level_targets[0]
        _c = hard_cap_bpw if hard_cap_bpw is not None else _level_targets[1]
        plan = _build_quant_plan(
            _budgeted_shapes(named_shapes, config),
            config,
            oq_level,
            target_bpw=_t,
            hard_cap_bpw=_c,
            fixed_overrides=fixed_overrides,
        )
        config["_oq_boost_map"] = plan.boost_map
        logger.info(
            f"oQ{oq_level:g}: quant plan -> {plan.effective_bpw:.2f} bpw "
            f"with {len(plan.boost_map)} boosts"
        )
    else:
        config["_oq_boost_map"] = {}

    # oQh widths of the decoder linears, from the bytes the affine plan gives them.
    oqh_plan: dict[str, int] = {}
    oqh_group = None
    if hadamard:
        oqh_plan = _plan_oqh_bits(
            _budgeted_shapes(named_shapes, config),
            config,
            oq_level,
            group_size,
            all_weights.source_quant_info,
        )
        oqh_group = oqh_targets.scheme_for(config).group_size(oq_level)
        logger.info(
            f"oQ{oq_level:g}: oQh plan covers {len(oqh_plan)} tensors, "
            + (f"group scales of {oqh_group}" if oqh_group else "row scales")
        )

    cb("loading", 20.0, "Starting tensor quantization")
    base_bits = _base_bits_for_level(oq_level)
    base_mode = _mode_for_bits(base_bits)
    base_gs = _gs_for_mode(base_bits, group_size)
    quantization_config = {"group_size": base_gs, "bits": base_bits, "mode": base_mode}
    if quant_fmt is not None:
        # The module that holds each matrix in the model the checkpoint loads
        # as, built from the config the run writes, with each of this run's
        # changes to the source's: the imatrix cache keeps none, so it serves
        # every run.
        written = _written_layout(
            config,
            source,
            text_only=text_only,
            preserve_mtp=preserve_mtp,
            dtype=dtype,
            quantization=quantization_config,
        )
        module_classes = _module_classes(
            model_path,
            written,
            trust_remote_code=trust_remote_code,
        )
    run.update((k, v) for k, v in locals().items() if k != "run")


def _source_reference(run: _OQRun, *, verify_dir: Path | None = None) -> Path:
    """The file of the source's reference (oq_verify), kept beside the
    run's calibration cache: made once per source and prompt. A writer's
    verification pair is named apart from the collector's, which rewrites
    the default pair when a calibration runs beside it."""
    from .oq_verify import source_reference

    source = Path(run.get("model_path"))
    return source_reference(
        run.get("model_path"),
        run.get("config"),
        # A run with a format is oQe's, so it has its cache.
        Path(run.get("imatrix_cache_path")).parent,
        trust_remote_code=run.get("trust_remote_code"),
        verify_dir=verify_dir,
        name=f"{source.name}.verify" if verify_dir is not None else None,
    )


def quantize_oq_streaming(
    model_path: str,
    output_path: str | Path,
    oq_level: int,
    group_size: int = 64,
    progress_callback: Callable[[str, float], None] | None = None,
    text_only: bool = False,
    target_bpw: float | None = None,
    hard_cap_bpw: float | None = None,
    sensitivity_model_path: str = "",
    dtype: str = "bfloat16",
    preserve_mtp: bool = False,
    auto_proxy_sensitivity: bool = True,
    trust_remote_code: bool = False,
    enhanced: bool = False,
    imatrix_cache_path: str = "",
    imatrix_reuse_cache: bool = True,
    imatrix_strict: bool = False,
    imatrix_num_samples: int = 128,
    imatrix_seq_length: int = 512,
    sensitivity_map_override: dict[int | str, float] | None = None,
    stream_calibration: bool | None = None,
    preserve_ngram_table: bool = False,
    quant_format: Any = None,
    hadamard: bool = False,
) -> None:
    """Tensor-by-tensor quantization. Memory: ~3-4GB regardless of model size.

    Reads tensors one at a time from safetensors, quantizes with the universal
    predicate, and writes output shards. Never loads the full model.

    Args:
        model_path: Path to source model directory.
        output_path: Path for output (must not exist).
        oq_level: Quantization level from OQ_LEVELS.
        group_size: Default quantization group size.
        progress_callback: Optional fn(phase_name, progress_pct) for updates.
        text_only: Skip vision encoder weights for VLM models.
        dtype: Target fp dtype for non-quantized weights and quant scales/biases.
            Must be "bfloat16" (default) or "float16". float16 yields ~20%
            faster prefill on M1/M2 Apple Silicon (native fp16 support), but
            is unsupported for DeepSeek V4.
        preserve_mtp: Keep mtp.* tensors and config fields in the output so
            supported models retain Lightning MTP after quantization, including
            V4.1 DSpark draft stages used by server verification. Stashes mtp.*
            keys around the model.sanitize() call (which would otherwise
            strip them) and re-merges. When False (default), mtp.* tensors
            are stripped *and* the output config's mtp_num_hidden_layers /
            num_nextn_predict_layers are normalized to 0 to keep the
            quantized model self-consistent.
        auto_proxy_sensitivity: When True (default) and the source checkpoint
            exceeds 75% of live system/Metal calibration capacity,
            automatically build a temporary uniform 4-bit proxy on disk and
            run sensitivity measurement on it,
            preserving oQ's data-driven mixed-precision allocation. When
            False, the quantization aborts on RAM-exceeding models with a
            RuntimeError so callers always get a real sensitivity-driven
            output. Ignored if sensitivity_model_path is set explicitly.
        trust_remote_code: Forwarded to mlx-lm/mlx-vlm model loads when a
            checkpoint requires custom model code.
        enhanced: Enable oQe imatrix-weighted quantization. When False, the
            existing oQ streaming path is unchanged.
        imatrix_cache_path: oQe native imatrix cache path. Required when
            enhanced is True; the admin manager supplies an automatic path.
        imatrix_reuse_cache: Reuse a compatible imatrix cache if present.
        imatrix_strict: Fail on missing or mismatched imatrix entries instead
            of falling back to standard oQ quantization for those tensors.
        imatrix_num_samples: Calibration sample count for imatrix collection.
        imatrix_seq_length: Calibration sequence length for imatrix collection.
        sensitivity_map_override: Optional explicit positive layer-priority
            scores. When supplied, skips cached/measured sensitivity and the
            sensitivity proxy path. Missing layers receive score zero. This
            does not skip oQe imatrix calibration when enhanced is True.
        stream_calibration: Collect the oQe imatrix by streaming one decoder
            layer at a time from the source checkpoint instead of loading a
            whole model. Calibrates the real weights with a single layer
            resident, so it needs no RAM-safe proxy. Sensitivity measurement
            streams too: fused into the same sweep when the imatrix is
            freshly collected (one weight load serves both passes), or as a
            standalone streamed pass on an imatrix cache hit. An existing
            oq_sensitivity_map.json or an explicit sensitivity_model_path
            still wins over both. None (default) auto-enables streaming when
            the source exceeds the RAM budget. The streamed sourcer supports
            the MiniMax-M3 (minimax_m3_vl) and Qwen4-Exp (qwen4_exp) layouts,
            so the auto rule stays on the RAM-safe proxy for every other
            model_type, and an explicit stream_calibration=True on an
            unsupported layout raises a ValueError up front instead of
            failing deep in the sourcer. Only consulted when enhanced is True.
            Inkling 2 never builds a proxy: its packed source is calibrated
            resident and needs that much live memory, and the DSpark draft
            is copied with the config's mtp_config whatever preserve_mtp says.
        preserve_ngram_table: Write the qwen4_exp N-gram PLE table
            (``ple_embedding.ngram_embedding`` shard tensors) unquantized, in
            the checkpoint dtype, instead of at the selected oQ level. The
            table can then be quantized separately (its measured
            sensitivity is far below the core's), and a passthrough leaves
            no per-layer quantization entry so loaders treat the shards as
            plain weights. DeepSeek V4.1 keeps its Engram tables in the
            official FP8 storage instead of 4-bit affine. No effect on other
            model types.
        quant_format: The mode of a registered quant format, or an object
            of the class registered for its mode, configured by a plugin
            (docs/quant-formats.md). Each matrix that oQe has an importance
            for is offered to the format, at the bits and group size oQ
            gives it, and is written as the format's tensors under the
            format's mode. What the format leaves, and every other tensor,
            is written as without it. Requires enhanced. The oQe code
            refinement (#5292) runs on the format's layers too when the
            format overrides refine and can_refine admits their geometry;
            the build's oq_imatrix_report.json reports the refined, kept and
            skipped format layers in refine.format_layers. A format with the
            default refine keeps the format's encoding.
        hadamard: Build oQh: the decoder linears become rotated uniform codes
            with one scale per row (see omlx/oqh/format.py), quantized against
            their input Gram. The bytes the affine plan gives them buy the
            widths (see oqh.targets.reinvest), so the size stays the same.
            Implies the oQe calibration. It needs the original weights, so a
            source that only a proxy can calibrate is refused. oQh is a writer
            of its own: it refuses a quant_format.
    """

    run = _open_oq_run(**locals())
    reader = run.get("reader")

    def probe_encoded(tensor_name, shape, bits, group, encoded):
        # Only this write, after _open_oq_run's family and native admission,
        # may issue a token. Its reader is the one that accepted the record.
        from .formats.linear import _PENDING_WRITE, FormatLinear, FormatSwitchLinear

        layer_type = FormatSwitchLinear if len(shape) == 3 else FormatLinear
        n, k = shape[-2:]
        # MLX arrays support writable buffers as well as indexed assignment.
        # Give the reader its own bytes, after the source and join runs are gone.
        tensors = {name: mx.array(array) for name, array in encoded.items()}
        token = object()
        _PENDING_WRITE.construction = (
            token,
            layer_type,
            reader,
            bits,
            group,
            k,
            tensors,
        )
        try:
            layer = layer_type(reader, bits, group, k, tensors, _write_permit=token)
        finally:
            # Revoke even if an exception preceded constructor entry.
            _PENDING_WRITE.construction = None
        _probe_faces(layer, tensor_name, k, n)

    dtype = run.get("dtype")
    enhanced = run.get("enhanced")
    group_size = run.get("group_size")
    hard_cap_bpw = run.get("hard_cap_bpw")
    imatrix_cache_path = run.get("imatrix_cache_path")
    imatrix_num_samples = run.get("imatrix_num_samples")
    imatrix_reuse_cache = run.get("imatrix_reuse_cache")
    imatrix_seq_length = run.get("imatrix_seq_length")
    imatrix_strict = run.get("imatrix_strict")
    normalized_model_type = run.get("normalized_model_type")
    oq_level = run.get("oq_level")
    output = run.get("output")
    preserve_mtp = run.get("preserve_mtp")
    preserve_ngram_table = run.get("preserve_ngram_table")
    progress_callback = run.get("progress_callback")
    sensitivity_map_override = run.get("sensitivity_map_override")
    sensitivity_model_path = run.get("sensitivity_model_path")
    source = run.get("source")
    target_bpw = run.get("target_bpw")
    text_only = run.get("text_only")
    if normalized_model_type == "deepseek_v41":
        from .patches.deepseek_v41.oq import quantize as quantize_v41

        return quantize_v41(
            source,
            output,
            oq_level=oq_level,
            enhanced=enhanced,
            group_size=group_size,
            sensitivity_model_path=sensitivity_model_path,
            sensitivity_map_override=sensitivity_map_override,
            imatrix_cache_path=imatrix_cache_path,
            imatrix_reuse_cache=imatrix_reuse_cache,
            imatrix_strict=imatrix_strict,
            imatrix_num_samples=imatrix_num_samples,
            imatrix_seq_length=imatrix_seq_length,
            preserve_mtp=preserve_mtp,
            target_bpw=target_bpw,
            hard_cap_bpw=hard_cap_bpw,
            text_only=text_only,
            dtype=dtype,
            progress_callback=progress_callback,
            preserve_ngram_table=preserve_ngram_table,
            hadamard=run.get("hadamard"),
        )
    _calibrate_oq_run(run)
    if run.get("quant_fmt") is not None:
        # Pin the source's reference before another job can replace the cache.
        _source_reference(run, verify_dir=run["output"] / "verify")
    _plan_oq_run(run)
    # The writer's alone: its del below lets the source's index go.
    all_weights = run.pop("all_weights")
    _model_requires_proxy = run.get("_model_requires_proxy")
    base_bits = run.get("base_bits")
    cast_predicate = run.get("cast_predicate")
    cb = run.get("cb")
    config = run.get("config")
    dtype = run.get("dtype")
    formats = run.get("formats")
    group_size = run.get("group_size")
    hadamard = run.get("hadamard")
    imatrix_report = run.get("imatrix_report")
    mimo_multimodal = run.get("mimo_multimodal")
    oq_level = run.get("oq_level")
    oqh_group = run.get("oqh_group")
    oqh_plan = run.get("oqh_plan")
    output = run.get("output")
    output_path = run.get("output_path")
    final_output = run.get("final_output")
    preserve_mtp = run.get("preserve_mtp")
    preserve_ngram_table = run.get("preserve_ngram_table")
    quant_fmt = run.get("quant_fmt")
    quant_record = run.get("quant_record")
    quantization_config = run.get("quantization_config")
    source = run.get("source")
    stream_imatrix = run.get("stream_imatrix")
    target_dtype = run.get("target_dtype")
    text_only = run.get("text_only")
    trust_remote_code = run.get("trust_remote_code")
    tensor_names = list(all_weights.keys())
    out_shard_data = {}
    out_shard_idx = 0
    weight_map = {}
    per_layer_config = {}
    format_layers = 0
    format_bases = []  # the layers written in the quant format
    unloaded = []  # the classes of matrices no format's layer loads for
    unwalked = []  # matrices no module of the model it loads as holds
    start_time = _time.monotonic()
    last_quant_display_pct = -1
    last_quant_emit_time = 0.0

    total_bytes = _progress_total_bytes(all_weights, source)
    processed_bytes = 0

    folded_scales = _muse_spark_folded_scales(all_weights, config, oq_level, group_size)
    pending_scales = {}
    consumed_scales = set()
    upstream_writer = None
    if _is_muse_spark(config):
        # oMLX serves Muse Spark with mlx-lm's model, so write its layout.
        upstream_writer = muse_spark_layout.UpstreamWriter(
            config,
            centered_norms=not muse_spark_layout.is_upstream_layout(all_weights.keys()),
        )

    for tensor_name in tensor_names:
        if tensor_name in folded_scales:
            # Held for its weight below, which may also come first and take it.
            if tensor_name not in consumed_scales:
                scale = all_weights.pop(tensor_name)
                pending_scales[tensor_name] = (
                    scale[:] if isinstance(scale, _LazyTensor) else scale
                )
                processed_bytes += pending_scales[tensor_name].nbytes
            continue

        # Pre-quantized source tensor at or below the target precision:
        # emit the packed mxfp4/mxfp8 form unchanged (no dequant-requant).
        handled_packed = False
        encoded = None
        src_info = _kept_packed(run, all_weights, tensor_name)
        if src_info is not None:
            qw, scales = all_weights.pop_packed(tensor_name)
            tensor_bytes = qw.nbytes + scales.nbytes
            base = tensor_name[: -len(".weight")]
            out_shard_data[f"{base}.weight"] = qw
            out_shard_data[f"{base}.scales"] = scales
            per_layer_config[base] = {
                "bits": src_info["bits"],
                "group_size": src_info["group_size"],
                "mode": src_info["mode"],
            }
            del qw, scales
            handled_packed = True

        if not handled_packed:
            w_mx = all_weights.pop(tensor_name)
            if isinstance(w_mx, _LazyTensor):
                w_mx = w_mx[:]
            scale_name = f"{tensor_name[: -len('weight')]}global_scale"
            if tensor_name.endswith(".weight") and scale_name in folded_scales:
                scale = pending_scales.pop(scale_name, None)
                if scale is None:
                    scale = all_weights.pop(scale_name)
                    if isinstance(scale, _LazyTensor):
                        scale = scale[:]
                    consumed_scales.add(scale_name)
                    processed_bytes += scale.nbytes
                w_mx = _fold_nvfp4_tensor_scale(w_mx, scale)
            tensor_bytes = w_mx.nbytes
            shape = w_mx.shape

            if _dropped(run, tensor_name):
                # A text-only run's vision and audio tensors; MTP tensors when
                # the caller asked not to preserve them (_normalize_mtp_in_config
                # zeroes mtp_num_hidden_layers in the output config).
                del w_mx
                processed_bytes += tensor_bytes
                continue

            quantized = _quantized_at(run, tensor_name, shape)
            if quantized is not None:
                bits, gs, qmode = quantized
                if _oqh_target(run, tensor_name):
                    # Written by the oQh pass from the original weights.
                    del w_mx
                    processed_bytes += tensor_bytes
                    continue
                offer = _format_offer(run, tensor_name, shape, bits, gs, qmode)
                grouped, importance, looked_up, base = offer[:4]
                if offer.offered:
                    encoded = _encode_in_format(
                        quant_fmt,
                        tensor_name,
                        w_mx,
                        importance,
                        bits,
                        gs,
                        reader,
                        config=run.get("config"),
                    )
                elif offer.unwalked:
                    unwalked.append(base)
                elif offer.unloaded is not None:
                    unloaded.append(offer.unloaded)
                if encoded is not None:
                    if not grouped:
                        imatrix_report["applied"] += looked_up["applied"]
                        imatrix_report["zero_count_experts"] += looked_up[
                            "zero_count_experts"
                        ]
                    for name, tensor in encoded.items():
                        out_shard_data[f"{base}.{name}"] = tensor
                    per_layer_config[base] = {
                        "bits": bits,
                        "group_size": gs,
                        "mode": quant_fmt.mode,
                    }
                    format_layers += 1
                    format_bases.append(base)
                elif grouped:
                    # Cast to target dtype before quantize: scales/biases
                    # inherit the input dtype, which drives inference
                    # speed on Apple Silicon (M1/M2 prefer float16, M3/M4
                    # handle both).
                    if (
                        mx.issubdtype(w_mx.dtype, mx.floating)
                        and w_mx.dtype != target_dtype
                    ):
                        w_mx = w_mx.astype(target_dtype)
                    qw, scales, biases = _quantize_chunked(
                        w_mx,
                        gs,
                        bits,
                        qmode,
                        importance=importance,
                    )

                    out_shard_data[f"{base}.weight"] = qw
                    out_shard_data[f"{base}.scales"] = scales
                    if biases is not None:
                        out_shard_data[f"{base}.biases"] = biases

                    base_qmode = _mode_for_bits(base_bits)
                    base_gs_check = _gs_for_mode(base_bits, group_size)
                    if bits != base_bits or gs != base_gs_check or qmode != base_qmode:
                        layer_cfg = {"bits": bits, "group_size": gs}
                        layer_cfg["mode"] = qmode
                        per_layer_config[base] = layer_cfg
                else:
                    if cast_predicate is None or cast_predicate(tensor_name):
                        w_mx = _cast_passthrough_tensor(tensor_name, w_mx, target_dtype)
                    out_shard_data[tensor_name] = w_mx
            else:
                if cast_predicate is None or cast_predicate(tensor_name):
                    w_mx = _cast_passthrough_tensor(tensor_name, w_mx, target_dtype)
                out_shard_data[tensor_name] = w_mx

            del w_mx
            if encoded is not None:
                # A format's joined tensors, evaluated name by name once the
                # source stack is let go (the GPU done with it, its buffer
                # out of MLX's cache): a join does not overlap it, and each
                # name's runs go before the next name is joined. The shard
                # then holds the tensors alone.
                mx.synchronize()
                mx.clear_cache()
                for tensor in encoded.values():
                    mx.eval(tensor)
                    mx.synchronize()
                probe_encoded(tensor_name, shape, bits, gs, encoded)
                encoded = None

        current_bytes = sum(v.nbytes for v in out_shard_data.values())
        if current_bytes >= _MAX_SHARD_BYTES:
            if upstream_writer is not None:
                out_shard_data = upstream_writer(out_shard_data)
            shard_name = f"model-{out_shard_idx + 1:05d}-of-PLACEHOLDER.safetensors"
            shard_path = output / shard_name
            mx.save_safetensors(
                str(shard_path), out_shard_data, metadata={"format": "mlx"}
            )
            for k in out_shard_data:
                weight_map[k] = shard_name
            out_shard_idx += 1
            out_shard_data = {}
            mx.synchronize()
            mx.clear_cache()
            logger.info(f"oQ{oq_level:g}: wrote output shard {out_shard_idx}")

        processed_bytes += tensor_bytes
        elapsed = _time.monotonic() - start_time
        frac = min(max(processed_bytes / max(total_bytes, 1), 0.0), 1.0)
        pct = 20.0 + frac * 70.0
        display_pct = min(100, max(0, int(frac * 100)))
        if (
            display_pct != last_quant_display_pct
            or elapsed - last_quant_emit_time >= 2.0
            or frac >= 1.0
        ):
            last_quant_display_pct = display_pct
            last_quant_emit_time = elapsed
            if elapsed > 1.0 and frac > 0.01:
                eta_secs = max(0.0, elapsed / frac * (1.0 - frac))
                mins = int(eta_secs // 60)
                secs = int(eta_secs % 60)
                cb(
                    f"quantizing_eta|{display_pct}|100|{mins}:{secs:02d}",
                    pct,
                    (
                        f"Quantized {display_pct}% of tensor bytes; "
                        f"ETA {mins}:{secs:02d}"
                    ),
                    {
                        "processed_bytes": processed_bytes,
                        "total_bytes": total_bytes,
                        "eta_seconds": int(eta_secs),
                    },
                )
            else:
                cb(
                    f"quantizing_eta|{display_pct}|100|",
                    pct,
                    f"Quantized {display_pct}% of tensor bytes",
                    {"processed_bytes": processed_bytes, "total_bytes": total_bytes},
                )

    minimax_nvfp4_experts = _is_minimax_m3_config(
        config
    ) and minimax_nvfp4.has_nvfp4_routed_experts(config)
    if minimax_nvfp4_experts:
        scale_tensors = minimax_nvfp4.routed_expert_scale_tensors(
            getattr(all_weights, "_lazy", all_weights), config, per_layer_config
        )
        out_shard_data.update(scale_tensors)
        # mlx-lm applies a projection's global_scale only when its quantization
        # entry says so.
        for key in scale_tensors:
            base = key[: -len(".global_scale")]
            per_layer_config[base] = {**per_layer_config[base], "global_scale": True}

    del all_weights
    mx.synchronize()
    mx.clear_cache()

    if upstream_writer is not None:
        out_shard_data = upstream_writer(out_shard_data)
        upstream_writer.finish()
    if out_shard_data:
        total_shards = out_shard_idx + 1
        if total_shards == 1:
            shard_name = "model.safetensors"
        else:
            shard_name = f"model-{out_shard_idx + 1:05d}-of-PLACEHOLDER.safetensors"
        shard_path = output / shard_name
        mx.save_safetensors(str(shard_path), out_shard_data, metadata={"format": "mlx"})
        for k in out_shard_data:
            weight_map[k] = shard_name
        out_shard_idx += 1
        del out_shard_data

    oqh_report = None
    if hadamard:
        if out_shard_idx == 1 and (output / "model.safetensors").exists():
            # A lone main shard took the final name; the oQh shards follow it.
            single = "model-00001-of-PLACEHOLDER.safetensors"
            (output / "model.safetensors").rename(output / single)
            for k in weight_map:
                weight_map[k] = single
        oqh_report = _write_oqh_output(
            source,
            output,
            config,
            weight_map,
            {**quantization_config, **per_layer_config},
            oqh_plan,
            target_dtype,
            out_shard_idx,
            group_size=oqh_group,
            streamed=stream_imatrix,
            trust_remote_code=trust_remote_code,
            progress_callback=cb,
        )
        out_shard_idx = oqh_report.pop("shards")

    total_shards = out_shard_idx
    if total_shards > 1:
        for i in range(total_shards):
            old_name = f"model-{i + 1:05d}-of-PLACEHOLDER.safetensors"
            new_name = f"model-{i + 1:05d}-of-{total_shards:05d}.safetensors"
            old_path = output / old_name
            new_path = output / new_name
            if old_path.exists():
                old_path.rename(new_path)
                for k, v in weight_map.items():
                    if v == old_name:
                        weight_map[k] = new_name

    if enhanced and upstream_writer is None and not hadamard:
        # oQe's code refinement (#5292), as upstream runs it on every oQe build.
        # A format that overrides refine takes part, its layers refined
        # against its own tensors; one with the default keeps its encoding.
        refining = bool(format_bases) and _format_supports_refinement(quant_fmt)
        refine_report = _refine_oqe_output(
            source,
            output,
            config,
            weight_map,
            {**quantization_config, **per_layer_config},
            streamed=stream_imatrix,
            requires_proxy=_model_requires_proxy,
            trust_remote_code=trust_remote_code,
            progress_callback=cb,
            skip=frozenset() if refining else frozenset(format_bases),
            quant_fmt=quant_fmt if refining else None,
            reader=reader if refining else None,
        )
        if format_bases and refine_report.get("status") == "done":
            if refining:
                totals = refine_report.pop("format_totals", {})
                refined = int(totals.get("refined", 0))
                kept = int(totals.get("kept", 0))
                before = float(totals.get("before", 0.0))
                after = float(totals.get("after", 0.0))
                gain = 1.0 - after / before if before > 0 else 0.0
                refine_report["format_layers"] = {
                    "mode": quant_fmt.mode,
                    "refined": refined,
                    "kept": kept,
                    "skipped": len(format_bases) - refined - kept,
                    "hessian_error_reduction": round(gain, 4),
                }
                logger.info(
                    "oQe refine: %d format layers in quant format %s refined "
                    "(%d kept, Hessian error -%.1f%%), %d skipped",
                    refined,
                    quant_fmt.mode,
                    kept,
                    100.0 * gain,
                    len(format_bases) - refined - kept,
                )
            else:
                refine_report.pop("format_totals", None)
                logger.info(
                    "oQe refine: %d layers in quant format %s skipped (format "
                    "layers keep their encoding)",
                    len(format_bases),
                    quant_fmt.mode,
                )
                refine_report["format_layers"] = {
                    "mode": quant_fmt.mode,
                    "skipped": len(format_bases),
                    "reason": "the refinement re-picks affine codes; format "
                    "layers keep the format's encoding",
                }
        if imatrix_report is not None:
            imatrix_report["refine"] = refine_report

    cb("saving", 92.0, "Writing model metadata")

    # Without an index, mlx-vlm loads every *.safetensors file, which would
    # include a decision head copied next to the shards.
    has_decision_head = any(
        (source / name).is_file() for name in DECISION_SIDECAR_WEIGHTS
    )
    if total_shards > 1 or has_decision_head:
        total_size = sum(f.stat().st_size for f in output.glob("*.safetensors"))
        index = {
            "metadata": {"total_size": total_size},
            "weight_map": dict(sorted(weight_map.items())),
        }
        with open(output / "model.safetensors.index.json", "w") as f:
            json.dump(index, f, indent=2)

    output_config = dict(config)
    for temp_key in _OQ_RUN_KEYS:
        output_config.pop(temp_key, None)
    if text_only:
        _normalize_text_only_in_config(output_config)
    else:
        _normalize_optiq_vision_in_config(output_config, source)
    # The DSpark draft is copied unchanged, so the config keeps declaring it.
    bundled_draft = inkling2_layout.is_inkling2(config) and (
        inkling2_layout.has_bundled_draft(source)
    )
    if not preserve_mtp and not bundled_draft:
        # Default path: zero out MTP layer counts so the quantized model
        # doesn't claim to have an MTP head while its weights have been
        # stripped. This keeps the output self-consistent — mtp_enabled
        # toggle's compatibility check (_has_mtp_heads) reads these
        # fields and will correctly report "no MTP heads" instead of
        # crashing during model.load_weights() with the cryptic
        # "Missing N parameters" error.
        _normalize_mtp_in_config(output_config)
    # Ensure eos_token_id is present (mlx-lm adds it from tokenizer)
    if "eos_token_id" not in output_config:
        try:
            from transformers import AutoTokenizer

            _tok = AutoTokenizer.from_pretrained(
                str(source), trust_remote_code=trust_remote_code
            )
            if hasattr(_tok, "eos_token_id") and _tok.eos_token_id is not None:
                # Some models have multiple EOS tokens
                eos_ids = getattr(_tok, "additional_special_tokens_ids", [])
                if _tok.eos_token_id not in eos_ids:
                    eos_ids = [_tok.eos_token_id] + eos_ids
                # Check generation_config for eos_token_id list
                gen_config_path = source / "generation_config.json"
                if gen_config_path.exists():
                    with open(gen_config_path) as f:
                        gen_cfg = json.load(f)
                    if "eos_token_id" in gen_cfg:
                        output_config["eos_token_id"] = gen_cfg["eos_token_id"]
                        logger.info(
                            f"Added eos_token_id from generation_config: {gen_cfg['eos_token_id']}"
                        )
                elif eos_ids:
                    output_config["eos_token_id"] = (
                        eos_ids if len(eos_ids) > 1 else eos_ids[0]
                    )
        except Exception as e:
            logger.debug(f"Could not resolve eos_token_id: {e}")
    quant_info = dict(quantization_config)
    if upstream_writer is not None:
        per_layer_config = upstream_writer.quantization(per_layer_config)
    for key, val in per_layer_config.items():
        quant_info[key] = val
    output_config["quantization"] = quant_info
    output_config["quantization_config"] = quant_info
    # A source's own records (a checkpoint written in a format) read layers
    # this output does not have, and tell of another run's verification.
    for key in SOURCE_RECORDS:
        output_config.pop(key, None)
    if quant_fmt is not None:
        # Until the checks pass: what a crash leaves is refused at load.
        output_config[VERIFICATION] = {
            "verified": False,
            "mode": quant_fmt.mode,
            "verify_version": VERIFY_VERSION,
            "reason": "its quantization did not complete",
        }
    if format_layers:
        logger.info(
            "oQ%s: %d layers in quant format %s",
            f"{oq_level:g}",
            format_layers,
            quant_fmt.mode,
        )
        # What a loader needs installed to read them.
        output_config["omlx_quant_formats"] = {
            quant_fmt.mode: {
                "plugin": formats.origin(quant_fmt.mode),
                "contract": quant_fmt.contract,
                "record": quant_record,
            }
        }
    elif quant_fmt is not None:
        logger.warning(
            "oQ%s: quant format %s took no layer: the output is as without it",
            f"{oq_level:g}",
            quant_fmt.mode,
        )
    if unloaded or unwalked:
        logger.warning(_left_affine(f"{oq_level:g}", unloaded, unwalked))
    if oqh_report is not None:
        output_config[oqh_format.CONFIG_KEY] = {
            "version": oqh_format.FORMAT_VERSION,
            "tensors": oqh_report.pop("entries"),
        }
        if imatrix_report is not None:
            imatrix_report["oqh"] = oqh_report
    if minimax_nvfp4_experts:
        output_config["text_config"] = {
            **output_config["text_config"],
            "routed_expert_scales": True,
        }
    _apply_output_dtype(output_config, dtype)
    with open(output / "config.json", "w") as f:
        json.dump(output_config, f, indent=2, ensure_ascii=False)
    if imatrix_report is not None:
        for key in ("applied", "missing"):
            imatrix_report[key] = sorted(set(imatrix_report[key]))
        with open(output / "oq_imatrix_report.json", "w") as f:
            json.dump(imatrix_report, f, indent=2, ensure_ascii=False)

    _copy_model_sidecars(
        source, output, text_only=text_only, model_type=config.get("model_type", "")
    )
    for name in DECISION_SIDECAR_FILES:
        if (source / name).is_file():
            shutil.copy(source / name, output / name)
    if not text_only:
        _copy_bundled_drafts(source, output)
    if inkling2_layout.is_inkling2(config):
        inkling2_layout.copy_bundled_draft(source, output)

    if mimo_multimodal:
        from .patches.mimo_v2.omnimodal import export_sidecars

        export_sidecars(source, output, config)

    if final_output is not None:
        from .oq_verify import verify_written_format_checkpoint

        verify_written_format_checkpoint(
            output,
            mode=quant_fmt.mode,
            trust_remote_code=trust_remote_code,
        )
        written = json.loads((output / "config.json").read_text())
        written[VERIFICATION] = {
            "verified": True,
            "mode": quant_fmt.mode,
            "verify_version": VERIFY_VERSION,
        }
        _atomic_write_json(output / "config.json", written)
        output.rename(final_output)
    cb("saving", 100.0, "Quantized model saved")
    logger.info(
        f"oQ{oq_level:g} streaming: completed -> {output_path} ({total_shards} shards)"
    )


_SENS_NUM_SAMPLES = 128
_SENS_SEQ_LENGTH = 256
# Calibration subsampling uses a fixed key so repeated quants of the same
# source select the same samples (#2293). Keyed draws leave the global RNG
# stream untouched.
_CALIB_SAMPLE_SEED = 0
_OQE_CALIB_DATASET = "oqe_code_multilingual"
_OQE_REFINE_CALIB_DATASET = "oqe_refine"
_OQE_IMATRIX_FORMAT = "omlx-oqe-imatrix-cache"
_OQE_MAX_SAMPLE_MULTIPLIER = 8
_OQE_MAX_ADAPTIVE_SAMPLES = 1024
_OQE_MIN_EXPERT_COUNT = 16
_OQE_MIN_EXPERT_COUNT_PERCENTILE = 5
_OQE_SWITCH_LINEAR_CLASSES = {"SwitchLinear", "QuantizedSwitchLinear", "ExpertProj"}


def _is_oqe_switch_module(module) -> bool:
    return type(module).__name__ in _OQE_SWITCH_LINEAR_CLASSES or (
        type(module).__name__ == "QuantizedProjection"
        and getattr(module.weight, "ndim", 0) == 3
    )


_OQE_MULTI_LINEAR_CLASSES = {"MultiLinear", "QuantizedMultiLinear"}
_OQ_CODE_MULTILINGUAL_KEYS = (
    "code",
    "en",
    "ko",
    "zh",
    "ja",
    "tool_calling",
    "reasoning",
)
_OQE_CODE_MULTILINGUAL_KEYS = (
    "tool_calling",
    "chat",
    "mixed",
    "reasoning",
    "code",
    "en",
    "ko",
    "zh",
    "ja",
    "bartowski",
)


CALIB_DATASETS = {
    "default": "Built-in (General)",
    "wikitext": "WikiText-2",
    "c4": "C4 (Web Crawl)",
    "code": "Code (StarCoder)",
    "multilingual": "Multilingual (CulturaX)",
    "code_multilingual": "Code + Multilingual + Reasoning",
    _OQE_CALIB_DATASET: "oQe Balanced Code + Multilingual + Tool/Reasoning",
}


def _load_calibration_data(
    tokenizer,
    dataset: str = "code_multilingual",
    num_samples: int = _SENS_NUM_SAMPLES,
    seq_length: int = _SENS_SEQ_LENGTH,
):
    """Load calibration data for sensitivity measurement.

    Uses built-in calibration data by default (no download needed).
    Built-in data includes English, code, Korean, Chinese, Japanese.

    Args:
        tokenizer: Model tokenizer.
        dataset: "code_multilingual" (built-in default), "code", "multilingual",
                 "default" (mlx-lm generic), or HuggingFace dataset names.
        num_samples: Number of calibration samples.
        seq_length: Sequence length per sample.

    Returns:
        MLX array of shape (num_samples, seq_length) or None on failure.
    """
    if dataset == _OQE_REFINE_CALIB_DATASET:
        return _load_oqe_refine_calibration(tokenizer, num_samples, seq_length)
    if dataset == _OQE_CALIB_DATASET:
        # oQe (enhanced=True) requests this built-in corpus by name. If the data
        # file is not present in the installed package, the generic handler below
        # would swallow the error and silently calibrate the imatrix on a smaller,
        # different corpus, producing a subtly worse enhanced model with no signal
        # to the caller. Fail loudly instead: a missing built-in data file is a
        # broken installation the user cannot fix by retrying. See package-data in
        # pyproject.toml, which must ship oqe_calibration_data.json.
        oqe_path = Path(__file__).parent / "oqe_calibration_data.json"
        if not oqe_path.exists():
            raise FileNotFoundError(
                f"oQe calibration corpus not found at {oqe_path}. This file ships "
                "with omlx but is missing from the current installation, so "
                "enhanced quantization cannot calibrate correctly. Reinstall omlx "
                "from a distribution that includes oqe_calibration_data.json."
            )
    if dataset in ("code_multilingual", "code", "multilingual", _OQE_CALIB_DATASET):
        try:
            return _load_builtin_calibration(
                tokenizer, dataset, num_samples, seq_length
            )
        except Exception as e:
            logger.warning(
                f"Built-in calibration failed: {e}, falling back to mlx-lm default"
            )

    if dataset == "default":
        try:
            from mlx_lm.quant.utils import load_data

            return load_data(
                tokenizer, num_samples=num_samples, sequence_length=seq_length
            )
        except ImportError:
            logger.warning("mlx_lm.quant.utils.load_data not available")
            return None

    try:
        return _load_hf_calibration(tokenizer, dataset, num_samples, seq_length)
    except Exception as e:
        logger.warning(f"Failed to load {dataset}: {e}, falling back to built-in")

    try:
        return _load_builtin_calibration(
            tokenizer, "code_multilingual", num_samples, seq_length
        )
    except Exception:
        return None


def _encoded_ids(tokenizer, text: str) -> list[int]:
    ids = tokenizer.encode(text)
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if isinstance(ids, list):
        return ids
    return ids.tolist() if hasattr(ids, "tolist") else list(ids)


def _load_builtin_calibration(
    tokenizer, dataset: str, num_samples: int, seq_length: int
):
    """Load from built-in calibration JSON files shipped with the package."""
    import mlx.core as mx

    data_file = (
        "oqe_calibration_data.json"
        if dataset == _OQE_CALIB_DATASET
        else "oq_calibration_data.json"
    )
    data_path = Path(__file__).parent / data_file
    if not data_path.exists():
        raise FileNotFoundError(f"Built-in calibration data not found: {data_path}")

    with open(data_path, encoding="utf-8") as f:
        all_data = json.load(f)

    if dataset == _OQE_CALIB_DATASET:
        texts = []
        for key in _OQE_CODE_MULTILINGUAL_KEYS:
            texts.extend(all_data.get(key, []))
    elif dataset == "code_multilingual":
        texts = []
        for key in _OQ_CODE_MULTILINGUAL_KEYS:
            texts.extend(all_data.get(key, []))
    elif dataset == "code":
        texts = all_data.get("code", []) + all_data.get("en", [])
    elif dataset == "multilingual":
        texts = []
        for key in ("en", "ko", "zh", "ja"):
            texts.extend(all_data.get(key, []))
    else:
        texts = []
        for v in all_data.values():
            texts.extend(v)

    if not texts:
        raise ValueError("No calibration text available")

    total_kb = sum(len(t) for t in texts) // 1024
    logger.info(f"Built-in calibration: {len(texts)} texts, {total_kb} KB ({dataset})")

    all_ids = [i for text in texts for i in _encoded_ids(tokenizer, text)]
    tokens = mx.array(all_ids)

    usable = (tokens.size // seq_length) * seq_length
    if usable == 0:
        raise ValueError(f"Not enough tokens ({tokens.size} < {seq_length})")
    tokens = tokens[:usable].reshape(-1, seq_length)

    if num_samples > 0 and tokens.shape[0] > num_samples:
        indices = mx.random.permutation(
            tokens.shape[0], key=mx.random.key(_CALIB_SAMPLE_SEED)
        )[:num_samples]
        tokens = tokens[indices]

    logger.info(f"Calibration: {tokens.shape[0]} samples x {seq_length} tokens")
    return tokens


def _load_hf_calibration(tokenizer, dataset: str, num_samples: int, seq_length: int):
    """Load calibration data from HuggingFace datasets."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "datasets library required for non-default calibration. "
            "Install with: pip install datasets"
        )

    logger.info(f"Loading calibration dataset: {dataset}")

    if dataset == "wikitext":
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        texts = "\n".join(t for t in ds["text"] if t.strip())
    elif dataset == "c4":
        ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
        texts = "\n".join(
            item["text"] for i, item in enumerate(ds) if i < num_samples * 2
        )
    elif dataset == "code":
        ds = load_dataset(
            "bigcode/starcoderdata", "python", split="train", streaming=True
        )
        texts = "\n".join(
            item["content"] for i, item in enumerate(ds) if i < num_samples * 2
        )
    elif dataset == "multilingual":
        langs = ["en", "ko", "zh", "ja", "de", "fr", "es"]
        per_lang = max(1, num_samples // len(langs))
        all_texts = []
        for lang in langs:
            try:
                ds = load_dataset("uonlp/CulturaX", lang, split="train", streaming=True)
                lang_texts = [
                    item["text"] for i, item in enumerate(ds) if i < per_lang * 2
                ]
                all_texts.extend(lang_texts)
            except Exception:
                logger.warning(f"Failed to load CulturaX/{lang}, skipping")
        texts = "\n".join(all_texts)
    elif dataset == "code_multilingual":
        half = max(1, num_samples // 2)
        code_texts = []
        try:
            ds = load_dataset(
                "bigcode/starcoderdata", "python", split="train", streaming=True
            )
            code_texts = [item["content"] for i, item in enumerate(ds) if i < half * 2]
        except Exception:
            logger.warning("Failed to load code dataset")

        ml_texts = []
        for lang in ["en", "ko", "zh", "ja"]:
            try:
                ds = load_dataset("uonlp/CulturaX", lang, split="train", streaming=True)
                ml_texts.extend(
                    item["text"] for i, item in enumerate(ds) if i < half // 2
                )
            except Exception:
                pass
        texts = "\n".join(code_texts + ml_texts)
    else:
        raise ValueError(f"Unknown calibration dataset: {dataset}")

    if not texts:
        raise ValueError(f"No text loaded from {dataset}")

    tokens = tokenizer.encode(texts)
    if hasattr(tokens, "input_ids"):
        tokens = tokens.input_ids
    if isinstance(tokens, list):
        tokens = mx.array(tokens)
    elif not isinstance(tokens, mx.array):
        import numpy as np

        tokens = mx.array(np.array(tokens))

    if tokens.ndim > 1:
        tokens = tokens.reshape(-1)

    n_tokens = tokens.size
    usable = (n_tokens // seq_length) * seq_length
    if usable == 0:
        raise ValueError(f"Not enough tokens from {dataset} (got {n_tokens})")
    tokens = tokens[:usable].reshape(-1, seq_length)

    n_available = tokens.shape[0]
    if num_samples > 0 and n_available > num_samples:
        indices = mx.random.permutation(
            n_available, key=mx.random.key(_CALIB_SAMPLE_SEED)
        )[:num_samples]
        tokens = tokens[indices]

    logger.info(
        f"Calibration: {tokens.shape[0]} samples × {seq_length} tokens from {dataset}"
    )
    return tokens


def _find_model_layers(model):
    """Find embedding function and transformer layers in the model.

    Searches common model structures: standard, VLM, and direct.
    Returns (embed_fn, layers) or (None, None).
    """
    embed_fn = None
    layers = None

    if getattr(model, "model_type", None) == "muse_spark":
        # mlx-lm's Muse Spark normalizes its token embeddings.
        return model.model.language_model.embed, model.layers
    if inkling2_layout.is_inkling2_model(model):
        return inkling2_layout.embed_fn(model), inkling2_layout.walk_layers(model)
    if getattr(model, "model_type", None) == "spark2_5":
        # afm7 also uses ``embedding`` but keeps kv-reuse blocks outside model.layers.
        return model.model.embedding, model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
        embed_fn = model.model.embed_tokens
        layers = model.model.layers
    elif hasattr(model, "model") and hasattr(model.model, "word_embeddings"):
        embed_fn = model.model.word_embeddings
        layers = model.model.layers
    elif hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        lm = model.language_model.model
        if hasattr(lm, "embed_tokens"):
            embed_fn = lm.embed_tokens
            # Inkling applies an embed-side RMSNorm (use_embed_norm)
            # inside InklingModel.embed(); raw embed_tokens would feed
            # layer 0 un-normalized activations to calibration.
            if callable(getattr(lm, "embed", None)) and (
                getattr(lm, "embed_norm", None) is not None
            ):
                embed_fn = lm.embed
            layers = lm.layers
    elif hasattr(model, "language_model") and hasattr(
        model.language_model, "embed_tokens"
    ):
        # EmbeddingGemma 2 keeps its text encoder directly on language_model.
        embed_fn = model.language_model.embed_tokens
        layers = model.language_model.layers
    elif hasattr(model, "embed_tokens"):
        embed_fn = model.embed_tokens
        layers = model.layers
    elif hasattr(model, "backbone") and hasattr(model.backbone, "embeddings"):
        embed_fn = model.backbone.embeddings
        layers = model.layers
    elif (
        getattr(getattr(model, "language_model", None), "model_type", None)
        in _NEMOTRON_H_MODEL_TYPES
    ):
        embed_fn = model.language_model.backbone.embeddings
        layers = model.language_model.layers

    return embed_fn, layers


_GEMMA4_LAYER_STATE_KIND = "gemma4_shared_kv"
_QWEN4_EXP_LAYER_STATE_KIND = "qwen4_exp"
_GLM5_NEXT_LAYER_STATE_KIND = "glm5_next"
_EMBEDDING_GEMMA2_LAYER_STATE_KIND = "embedding_gemma2"
_FLINT_LAYER_STATE_KIND = "flint"
_DEEPSEEK_V4_LAYER_STATE_KIND = "deepseek_v4"
_KIMI_K3_LAYER_STATE_KIND = "kimi_k3"
_LLAMA4_SCALED_LAYER_STATE_KIND = "llama4_attn_scale"
_INKLING2_LAYER_STATE_KIND = "inkling2"


def _find_layer_model(model, layers):
    """Return the module that owns ``layers`` and the layer-level helpers."""
    # Check the deepest language module first. VLM wrappers may expose a
    # delegated ``layers`` property while keeping the Gemma 4 text config and
    # layer-walk helpers only on ``language_model.model``.
    candidates = []
    language_model = getattr(model, "language_model", None)
    if language_model is not None:
        language_core = getattr(language_model, "model", None)
        if language_core is not None:
            candidates.append(language_core)
        candidates.append(language_model)
    model_core = getattr(model, "model", None)
    if model_core is not None:
        candidates.append(model_core)
    candidates.append(model)

    seen = set()
    for candidate in candidates:
        if id(candidate) in seen:
            continue
        seen.add(id(candidate))
        if getattr(candidate, "layers", None) is layers:
            return candidate
    return None


def _object_config_int(config, key: str, default: int = 0) -> int:
    if isinstance(config, dict):
        value = config.get(key, default)
    else:
        value = getattr(config, key, default)
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return int(default)


def _prepare_gemma4_layer_inputs(model, layers, calib_data, inputs):
    """Build the stateful Gemma 4 layer-walk inputs.

    Gemma 4 E2B/E4B cannot be calibrated by invoking each decoder block as an
    independent transformer layer. They project a token-derived input for
    every layer and their tail layers consume K/V tensors produced by earlier
    blocks. Every Gemma 4 text model also scales its embeddings and gives
    sliding and full layers different masks. Mirror the native Gemma 4 model
    loop so imatrix collection and sensitivity measurement see the same
    activations as inference.
    """
    layer_model = _find_layer_model(model, layers)
    if layer_model is None:
        return None

    layer_config = getattr(layer_model, "config", None)
    if layer_config is None:
        return None
    if isinstance(layer_config, dict):
        model_type = str(layer_config.get("model_type", "")).lower()
    else:
        model_type = str(getattr(layer_config, "model_type", "")).lower()
    num_kv_shared_layers = _object_config_int(layer_config, "num_kv_shared_layers")
    per_layer_input_size = _object_config_int(
        layer_config, "hidden_size_per_layer_input"
    )
    if not model_type.startswith("gemma4"):
        return None

    num_layers = len(layers)
    if not 0 <= num_kv_shared_layers <= num_layers:
        raise RuntimeError(
            "Gemma 4 calibration has an invalid shared-KV layout: "
            f"layers={num_layers}, shared={num_kv_shared_layers}"
        )

    raw_inputs = inputs
    embed_scale = getattr(layer_model, "embed_scale", 1.0)
    inputs = raw_inputs * embed_scale

    if per_layer_input_size > 0:
        get_per_layer_inputs = getattr(layer_model, "get_per_layer_inputs", None)
        project_per_layer_inputs = getattr(
            layer_model, "project_per_layer_inputs", None
        )
        if callable(get_per_layer_inputs) and callable(project_per_layer_inputs):
            per_layer_inputs = get_per_layer_inputs(calib_data)
            per_layer_inputs = project_per_layer_inputs(inputs, per_layer_inputs)
        else:
            get_per_layer_inputs = getattr(layer_model, "_get_per_layer_inputs", None)
            project_per_layer_inputs = getattr(
                layer_model, "_project_per_layer_inputs", None
            )
            if not callable(get_per_layer_inputs) or not callable(
                project_per_layer_inputs
            ):
                raise RuntimeError(
                    "Gemma 4 calibration cannot build per-layer inputs for "
                    f"{type(layer_model).__name__}"
                )
            per_layer_inputs = get_per_layer_inputs(calib_data, raw_inputs)
            per_layer_inputs = project_per_layer_inputs(inputs, per_layer_inputs)

        if (
            getattr(per_layer_inputs, "ndim", 0) != 4
            or int(per_layer_inputs.shape[2]) != num_layers
        ):
            raise RuntimeError(
                "Gemma 4 calibration produced invalid per-layer inputs: "
                f"shape={getattr(per_layer_inputs, 'shape', None)}, "
                f"layers={num_layers}"
            )
        per_layer_inputs = [
            per_layer_inputs[:, :, layer_idx, :] for layer_idx in range(num_layers)
        ]
    else:
        per_layer_inputs = [None] * num_layers

    make_masks = getattr(layer_model, "_make_masks", None)
    if not callable(make_masks):
        raise RuntimeError(
            "Gemma 4 calibration cannot build the model attention-mask schedule"
        )
    layer_masks = list(make_masks(inputs, [None] * num_layers))
    if len(layer_masks) != num_layers:
        raise RuntimeError(
            "Gemma 4 calibration produced an invalid mask schedule: "
            f"masks={len(layer_masks)}, layers={num_layers}"
        )

    previous_kvs = list(getattr(layer_model, "previous_kvs", range(num_layers)))
    if len(previous_kvs) != num_layers or any(
        not 0 <= int(previous_idx) <= layer_idx
        for layer_idx, previous_idx in enumerate(previous_kvs)
    ):
        raise RuntimeError("Gemma 4 calibration produced an invalid shared-KV schedule")

    state = {
        "kind": _GEMMA4_LAYER_STATE_KIND,
        "per_layer_inputs": per_layer_inputs,
        "previous_kvs": previous_kvs,
        "intermediates": [(None, None)] * num_layers,
    }
    return inputs, layer_masks, state


def _prepare_qwen4_exp_layer_inputs(model, layers, calib_data, inputs):
    """Build Qwen4-Exp's hyper-connection layer-walk inputs.

    Qwen4 decoder blocks do not use the generic Transformer signature. The
    trunk tiles token embeddings across ``hc_count`` residual streams and each
    block receives the original token ids before mask/cache/position state.
    Replaying a block with the generic calibration call silently skips every
    layer, leaving an installed oQe collector with zero captured entries.
    """
    layer_model = _find_layer_model(model, layers)
    if layer_model is None:
        return None
    args = getattr(layer_model, "args", None)
    model_type = str(getattr(args, "model_type", "")).lower()
    if not is_qwen4_exp_model_type(model_type):
        return None

    hc_count = _object_config_int(args, "hc_count")
    hidden_size = _object_config_int(args, "hidden_size")
    if hc_count <= 0 or hidden_size <= 0:
        raise RuntimeError(
            "Qwen4-Exp calibration requires positive hc_count and hidden_size"
        )
    expected_width = hc_count * hidden_size
    if int(inputs.shape[-1]) == hidden_size:
        inputs = mx.tile(inputs, (1, 1, hc_count))
    elif int(inputs.shape[-1]) != expected_width:
        raise RuntimeError(
            "Qwen4-Exp calibration received an invalid hidden width: "
            f"{int(inputs.shape[-1])} (expected {hidden_size} or {expected_width})"
        )

    seq_len = int(calib_data.shape[1])
    full_attention_mask = nn.MultiHeadAttention.create_additive_causal_mask(seq_len)
    full_attention_mask = full_attention_mask.astype(inputs.dtype)
    layer_masks = [
        None if bool(getattr(layer, "is_linear", False)) else full_attention_mask
        for layer in layers
    ]
    position_ids = mx.broadcast_to(
        mx.arange(seq_len, dtype=mx.int32)[None],
        (int(calib_data.shape[0]), seq_len),
    )
    state = {
        "kind": _QWEN4_EXP_LAYER_STATE_KIND,
        "input_ids": calib_data,
        "position_ids": position_ids,
    }
    return inputs, layer_masks, state


def _prepare_embedding_gemma2_layer_inputs(model, layers, calib_data, inputs):
    """Build EmbeddingGemma 2's encoder layer-walk inputs.

    The text encoder is bidirectional: full layers see every token and sliding
    layers see tokens within ``sliding_window``. Each layer also takes its slice
    of the per-layer inputs projected from the scaled token embeddings.
    """
    layer_model = _find_layer_model(model, layers)
    config = getattr(layer_model, "config", None)
    if getattr(config, "model_type", None) != "embedding_gemma2_text":
        return None
    inputs = inputs * mx.array(config.hidden_size**0.5, dtype=inputs.dtype)
    ple = getattr(layer_model, "ple", None)
    per_layer_inputs = ple(inputs) if ple is not None else None
    batch, length = int(calib_data.shape[0]), int(calib_data.shape[1])
    positions = mx.arange(length)
    full = mx.ones((batch, 1, 1, length), dtype=mx.bool_)
    sliding = full & (
        mx.abs(positions[:, None] - positions[None, :]) <= config.sliding_window
    )
    layer_masks = [
        sliding if kind == "sliding_attention" else full for kind in config.layer_types
    ]
    state = {
        "kind": _EMBEDDING_GEMMA2_LAYER_STATE_KIND,
        "position_ids": positions[None],
        "per_layer_inputs": [
            None if per_layer_inputs is None else per_layer_inputs[:, :, i]
            for i in range(len(layers))
        ],
    }
    return inputs, layer_masks, state


def _forward_gemma4_layer_result(block, inputs, mask, state, layer_idx: int):
    if not 0 <= int(layer_idx) < len(state["previous_kvs"]):
        raise RuntimeError(f"Invalid Gemma 4 calibration layer index: {layer_idx}")
    previous_idx = int(state["previous_kvs"][layer_idx])
    shared_kv, offset = state["intermediates"][previous_idx]
    try:
        result = block(
            inputs,
            mask,
            None,
            per_layer_input=state["per_layer_inputs"][layer_idx],
            shared_kv=shared_kv,
            offset=offset,
        )
    except (TypeError, ValueError, RuntimeError, AttributeError) as e:
        raise RuntimeError(
            f"Gemma 4 calibration forward failed at layer {layer_idx}: {e}"
        ) from e
    if not isinstance(result, tuple) or len(result) < 3:
        raise RuntimeError(
            "Gemma 4 calibration expected a (hidden, shared_kv, offset) result "
            f"at layer {layer_idx}, got {type(result).__name__}"
        )
    return result[0], (result[1], result[2])


_HY_V4_LAYER_STATE_KIND = "hy_v4"


def _hy_v4_layer_inputs(args, media_token_ids, calib_data, inputs):
    """Hy4 layer inputs as its own forward builds them.

    Layers run on hc_mult identical streams, take the mask of their attention
    kind, the top-k of the previous sparse layer (shared indexer layers reuse
    it) and, on Hy4-flash, the prompt's Engram n-grams.
    """
    from omlx.patches.hy_v4.language import engram_inputs

    b, length, d = inputs.shape
    streams = mx.contiguous(
        mx.broadcast_to(inputs[:, :, None, :], (b, length, args.hc_mult, d))
    )
    by_kind = {
        "sparse": create_attention_mask(inputs, None, return_array=True),
        "sliding": create_attention_mask(
            inputs, None, window_size=args.sliding_window, return_array=True
        ),
    }
    masks = [by_kind[kind] for kind in args.attention_kinds]
    engram = None
    if args.engram_layer_ids:
        engram = engram_inputs(calib_data, args, media_token_ids)
    state = {
        "kind": _HY_V4_LAYER_STATE_KIND,
        "kinds": tuple(args.attention_kinds),
        "engram": engram,
        "prev_topk": None,
    }
    return streams, masks, state


def _prepare_hy_v4_layer_inputs(model, calib_data, inputs):
    language_model = model.language_model
    return _hy_v4_layer_inputs(
        language_model.config, language_model.media_token_ids, calib_data, inputs
    )


def _streamed_hy_v4_state(config: dict, calib_data, embedded):
    """Streamed counterpart of _prepare_hy_v4_layer_inputs."""
    from omlx.patches.hy_v4.config import ModelConfig

    model_config = ModelConfig.from_dict(config)
    media = (model_config.image_token_id, model_config.video_token_id)
    return _hy_v4_layer_inputs(model_config.text_config, media, calib_data, embedded)


def _hy_v4_slot_state(state: dict, lo: int, hi: int) -> dict:
    """The forward state of draw rows [lo, hi) of a streamed round."""
    engram = state["engram"]
    if engram is not None:
        engram = tuple(part[lo:hi] for part in engram)
    return {**state, "engram": engram}


def _commit_layer_forward_aux(state, layer_idx: int, aux, fallback=None) -> None:
    if not isinstance(state, dict):
        return
    if state.get("kind") == _HY_V4_LAYER_STATE_KIND:
        if state["kinds"][layer_idx] == "sparse":
            state["prev_topk"] = aux
        return
    if state.get("kind") == _GEMMA4_LAYER_STATE_KIND:
        if not isinstance(aux, tuple) or len(aux) != 2:
            raise RuntimeError(
                f"Gemma 4 calibration layer {layer_idx} returned invalid state"
            )
        # Keep K/V only for layers a shared-KV tail reads; dense models have none.
        if layer_idx in state["previous_kvs"][layer_idx + 1 :]:
            state["intermediates"][layer_idx] = aux
    elif state.get("kind") == "glm_moe_dsa":
        state["prev_topk_indices"] = aux if aux is not None else fallback
    elif state.get("kind") == _KIMI_K3_LAYER_STATE_KIND:
        state["blocks"] = aux
    elif state.get("kind") == _INKLING2_LAYER_STATE_KIND:
        state.update(aux)


def _walk_layer_index(position_ids, step: int) -> int:
    """The decoder layer that calibration walk step ``step`` runs."""
    if (
        isinstance(position_ids, dict)
        and position_ids.get("kind") == _INKLING2_LAYER_STATE_KIND
    ):
        # A looped Inkling 2 layer runs once per pass.
        return inkling2_layout.walk_layer_index(position_ids, step)
    return step


def _forward_layer_result(block, inputs, mask, position_ids, layer_idx=None):
    """Forward pass through a transformer layer, returning output and aux."""
    if (
        isinstance(position_ids, dict)
        and position_ids.get("kind") == _HY_V4_LAYER_STATE_KIND
    ):
        try:
            return block(
                inputs, mask, None, position_ids["prev_topk"], position_ids["engram"]
            )
        except (TypeError, ValueError, RuntimeError, AttributeError) as e:
            raise RuntimeError(
                f"Hy4 calibration forward failed at layer {layer_idx}: {e}"
            ) from e
    if (
        isinstance(position_ids, dict)
        and position_ids.get("kind") == _FLINT_LAYER_STATE_KIND
    ):
        mask = create_attention_mask(
            inputs, None, window_size=block.self_attn.window_size
        )
        return block(inputs, mask=mask, cache=None), None
    if (
        isinstance(position_ids, dict)
        and position_ids.get("kind") == _GEMMA4_LAYER_STATE_KIND
    ):
        if layer_idx is None:
            raise RuntimeError("Gemma 4 calibration requires a layer index")
        return _forward_gemma4_layer_result(
            block, inputs, mask, position_ids, int(layer_idx)
        )
    if (
        isinstance(position_ids, dict)
        and position_ids.get("kind") == _QWEN4_EXP_LAYER_STATE_KIND
    ):
        try:
            result = block(
                inputs,
                position_ids["input_ids"],
                mask=mask,
                cache=None,
                position_ids=position_ids["position_ids"],
            )
        except (TypeError, ValueError, RuntimeError, AttributeError) as e:
            suffix = f" at layer {layer_idx}" if layer_idx is not None else ""
            raise RuntimeError(
                f"Qwen4-Exp calibration forward failed{suffix}: {e}"
            ) from e
        if isinstance(result, tuple):
            return result[0], result[1] if len(result) > 1 else None
        return result, None
    if (
        isinstance(position_ids, dict)
        and position_ids.get("kind") == _EMBEDDING_GEMMA2_LAYER_STATE_KIND
    ):
        if layer_idx is None:
            raise RuntimeError("EmbeddingGemma 2 calibration requires a layer index")
        try:
            result = block(
                inputs,
                mask,
                position_ids["position_ids"],
                position_ids["per_layer_inputs"][int(layer_idx)],
            )
        except (TypeError, ValueError, RuntimeError, AttributeError) as e:
            raise RuntimeError(
                f"EmbeddingGemma 2 calibration forward failed at layer {layer_idx}: {e}"
            ) from e
        return result, None
    if (
        isinstance(position_ids, dict)
        and position_ids.get("kind") == _GLM5_NEXT_LAYER_STATE_KIND
    ):
        try:
            result = block(inputs, mask=mask, cache=None)
        except (TypeError, ValueError, RuntimeError, AttributeError) as e:
            suffix = f" at layer {layer_idx}" if layer_idx is not None else ""
            raise RuntimeError(
                f"GLM-5.3 calibration forward failed{suffix}: {e}"
            ) from e
        if isinstance(result, tuple):
            return result[0], result[1] if len(result) > 1 else None
        return result, None
    if (
        isinstance(position_ids, dict)
        and position_ids.get("kind") == _KIMI_K3_LAYER_STATE_KIND
    ):
        # A copy per call: block-start layers append to the summaries, and the
        # sensitivity walk runs each block twice on the same inputs.
        blocks = copy.copy(position_ids["blocks"])
        try:
            result = block(inputs, mask=mask, cache=None, blocks=blocks)
        except (TypeError, ValueError, RuntimeError, AttributeError) as e:
            raise RuntimeError(
                f"Kimi K3 calibration forward failed at layer {layer_idx}: {e}"
            ) from e
        return result[0], result[1]
    if (
        isinstance(position_ids, dict)
        and position_ids.get("kind") == _INKLING2_LAYER_STATE_KIND
    ):
        try:
            return inkling2_layout.walk_step(block, position_ids, layer_idx, inputs)
        except (TypeError, ValueError, RuntimeError, AttributeError) as e:
            raise RuntimeError(
                f"Inkling 2 calibration forward failed at layer {layer_idx}: {e}"
            ) from e
    if (
        isinstance(position_ids, dict)
        and position_ids.get("kind") == _LLAMA4_SCALED_LAYER_STATE_KIND
    ):
        try:
            result = block(inputs, position_ids["attn_scale"], mask, cache=None)
        except (TypeError, ValueError, RuntimeError, AttributeError) as e:
            raise RuntimeError(
                f"Mistral calibration forward failed at layer {layer_idx}: {e}"
            ) from e
        return (result[0] if isinstance(result, tuple) else result), None
    if (
        isinstance(position_ids, dict)
        and position_ids.get("kind") == _DEEPSEEK_V4_LAYER_STATE_KIND
    ):
        if layer_idx is None:
            raise RuntimeError("DeepSeek V4 calibration requires a layer index")
        # A fresh prompt cache per call: the sensitivity walk runs each block
        # twice on the same inputs.
        cache = position_ids["make_cache"]()[int(layer_idx)]
        try:
            result = block(inputs, mask, cache, position_ids["input_ids"])
        except (TypeError, ValueError, RuntimeError, AttributeError) as e:
            raise RuntimeError(
                f"DeepSeek V4 calibration forward failed at layer {layer_idx}: {e}"
            ) from e
        return (result[0] if isinstance(result, tuple) else result), None
    if isinstance(position_ids, dict) and position_ids.get("kind") == "glm_moe_dsa":
        try:
            result = block(
                inputs,
                mask,
                None,
                position_ids.get("prev_topk_indices"),
            )
            if isinstance(result, tuple):
                return result[0], result[1] if len(result) > 1 else None
            return result, None
        except (TypeError, ValueError, RuntimeError, AttributeError) as e:
            logger.debug(
                f"_forward_layer: GLM MoE DSA signature failed for "
                f"{type(block).__name__}: {e}"
            )
            return None, None
    if isinstance(position_ids, dict) and position_ids.get("kind") == "inkling":
        try:
            result = block(inputs)
            if isinstance(result, tuple):
                return result[0], result[1] if len(result) > 1 else None
            return result, None
        except (TypeError, ValueError, RuntimeError, AttributeError) as e:
            logger.debug(
                f"_forward_layer: inkling signature failed for "
                f"{type(block).__name__}: {e}"
            )
            return None, None

    if muse_spark_layout is not None and isinstance(
        block, muse_spark_layout.muse_spark.TransformerBlock
    ):
        # mlx-lm's Muse Spark block takes the mask and cache by keyword only.
        result = block(inputs, mask=mask, cache=None)
        return (result[0] if isinstance(result, tuple) else result), None

    try:
        result = _call_layer_by_name(block, inputs, mask, position_ids)
    except (TypeError, ValueError, RuntimeError, AttributeError) as e:
        logger.debug(f"_forward_layer: {type(block).__name__} failed: {e}")
        return None, None
    if isinstance(result, tuple):
        return result[0], result[1] if len(result) > 1 else None
    return result, None


# Parameter names decoder blocks give the attention mask.
_LAYER_MASK_PARAMS = ("mask", "attention_mask", "attn_mask")


def _call_layer_by_name(block, inputs, mask, position_ids):
    """Run a decoder block on an unpadded prompt without a cache, by name.

    Binding by position put the position ids into whatever the 4th parameter
    was (an offset, residual state or per-layer input), and retrying other
    signatures after an error ran some projections twice. Each block is
    called once; a required parameter without a calibration value fails.
    """
    params = list(inspect.signature(block).parameters.values())[1:]
    if any(p.kind is p.VAR_POSITIONAL for p in params):
        # (*args, **kwargs) wrappers forward to an (x, mask, cache) block.
        return block(inputs, mask)
    kwargs = {}
    for p in params:
        if p.name in _LAYER_MASK_PARAMS and kwargs.keys().isdisjoint(
            _LAYER_MASK_PARAMS
        ):
            kwargs[p.name] = mask
        elif p.name == "position_ids":
            kwargs[p.name] = position_ids
        elif p.default is p.empty and (p.name == "cache" or p.name.endswith("_mask")):
            # No cache, and an unpadded prompt needs no recurrent padding mask.
            kwargs[p.name] = None
    return block(inputs, **kwargs)


def _forward_layer(block, inputs, mask, position_ids):
    """Forward pass through a transformer layer with flexible signature."""
    return _forward_layer_result(block, inputs, mask, position_ids)[0]


def _is_recurrent_layer(layer) -> bool:
    """Linear-attention or SSM layer of a hybrid stack."""
    if hasattr(layer, "is_linear"):
        return bool(layer.is_linear)
    if hasattr(layer, "is_global"):
        return not bool(layer.is_global)
    if hasattr(layer, "is_attention_layer"):
        return not bool(layer.is_attention_layer)
    return getattr(layer, "block_type", None) == "M"


# Layer or attention attributes that mark a sliding-window layer.
_SLIDING_LAYER_FLAGS = (
    "is_sliding",
    "use_sliding",
    "use_sliding_window",
    "is_sliding_window",
    "is_local",
    "is_local_attention",
)


def _is_sliding_layer(layer, layer_type) -> bool:
    for owner in (layer, getattr(layer, "self_attn", None)):
        for flag in _SLIDING_LAYER_FLAGS:
            value = getattr(owner, flag, None)
            if value is not None:
                return bool(value)
    return layer_type == "sliding_attention"


def _layer_masks_for_model(model, layers, inputs):
    """Build the per-layer mask schedule used by the original model.

    Calibration prompts are unpadded and start from an empty cache, so
    recurrent layers take no mask, sliding layers the windowed causal mask
    and other attention layers the full one, each as a fresh cache builds
    it. Boolean, not additive: MLA attention selects scores with
    mx.where(mask, ...), which reads an additive mask inverted.
    """
    text_model = _find_layer_model(model, layers)
    args = getattr(text_model, "args", None) or getattr(text_model, "config", None)
    layer_types = (
        getattr(text_model, "layer_types", None)
        or getattr(args, "layer_types", None)
        or []
    )
    window = (
        getattr(text_model, "window_size", None)
        or getattr(text_model, "sliding_window", None)
        or getattr(args, "sliding_window", None)
    )
    causal = create_attention_mask(inputs, None, return_array=True)
    sliding = causal
    if window:
        sliding = create_attention_mask(
            inputs, None, window_size=window, return_array=True
        )
    masks = []
    for idx, layer in enumerate(layers):
        layer_type = layer_types[idx] if idx < len(layer_types) else None
        if _is_recurrent_layer(layer):
            masks.append(None)
        elif _is_sliding_layer(layer, layer_type):
            masks.append(sliding)
        else:
            masks.append(causal)
    return masks


class _FirstLayerReachedError(Exception):
    """Stops a model's own forward at its first decoder layer."""


class _FirstLayerProbe:
    """Stands in for the first decoder layer and raises with its input."""

    def __init__(self, layer):
        self._layer = layer

    def __getattr__(self, name):
        return getattr(self._layer, name)

    def __call__(self, hidden, *args, **kwargs):
        raise _FirstLayerReachedError(hidden)


def _native_first_layer_input(text_model, layers, calib_data, inputs):
    """The hidden state the model's own forward hands its first layer.

    Many families scale or normalize the token embeddings first (Gemma by
    sqrt(hidden_size), Granite and MiniCPM by a multiplier, Glimmer with
    embed_norm). Running the forward up to the first layer keeps that
    without a per-family list.
    """
    original = layers[0]
    layers[0] = _FirstLayerProbe(original)
    try:
        text_model(calib_data)
    except _FirstLayerReachedError as reached:
        return reached.args[0]
    except (TypeError, ValueError, RuntimeError, AttributeError, IndexError) as e:
        logger.warning(
            "oQe calibration: %s did not reach its first layer (%s); "
            "walking from the raw token embeddings",
            type(text_model).__name__,
            e,
        )
        return inputs
    finally:
        layers[0] = original
    logger.warning(
        "oQe calibration: %s finished without calling its first layer; "
        "walking from the raw token embeddings",
        type(text_model).__name__,
    )
    return inputs


def _qdq_weight_only(weight, bits: int, group_size: int, mode: str):
    qw, scales, *rest = mx.quantize(weight, group_size=group_size, bits=bits, mode=mode)
    return mx.dequantize(
        qw,
        scales,
        rest[0] if rest else None,
        group_size=group_size,
        bits=bits,
        mode=mode,
    )


def _temporary_quantize_block(
    block, config, oq_level, group_size: int, layer_idx: int | None = None
):
    """Quantize-dequantize a block using the active predicate configuration."""
    # Muse Spark NVFP4 experts this level passes through are written unchanged.
    passthrough = _muse_spark_passthrough_capture_skip(config, oq_level, group_size)
    saved = {}
    for path, module in tree_flatten(block.leaf_modules(), is_leaf=nn.Module.is_module):
        if not hasattr(module, "weight") or not hasattr(module, "to_quantized"):
            continue
        if getattr(module.weight, "ndim", 0) < 2:
            continue
        if inkling2_layout.is_expert_carrier(module):
            continue
        norm_path = _normalize_quant_path(path)
        if _is_muse_spark(config):
            # The fused qkvg_proj takes the one format oQ gives its parts.
            norm_path = muse_spark_layout.oq_names(norm_path)[0]
            layer_path = f"{muse_spark_layout.LAYER_PREFIX}{layer_idx}.{norm_path}"
            if layer_path in passthrough:
                continue
        bits, gs, mode = _get_predicate_bits(norm_path, config, oq_level, group_size)
        if bits is None or module.weight.shape[-1] % gs != 0:
            continue
        saved[path] = module.weight
        module.weight = _qdq_weight_only(module.weight, bits, gs, mode)
    return saved


def _restore_saved_weights(block, saved):
    """Restore temporarily quantized block weights."""
    modules_by_path = dict(
        tree_flatten(block.leaf_modules(), is_leaf=nn.Module.is_module)
    )
    for path, weight in saved.items():
        if path in modules_by_path:
            modules_by_path[path].weight = weight


def _noncausal_attention(config: dict) -> bool:
    return bool(config.get("_oq_noncausal_attention"))


def _prepare_layer_inputs(model, layers, calib_data, inputs, *, noncausal=False):
    """Model-specific (inputs, per-layer masks, 4th forward arg) for
    block-level sensitivity forwards.

    ``noncausal`` drops every mask, for models that read whole prompts with
    non-causal attention (Decision 3.0).

    DeepSeek V4 blocks run on a 4D hidden (B, S, hc_mult, hidden), take a
    window-limited array mask, need the real token ids as their 4th
    argument (hash expert routing indexes tid2eid with them), and a fresh
    prompt cache whose PoolingCache keeps the compressed windows causal.
    Everything else keeps the generic 3D inputs + causal masks + position ids.
    """
    # One position row per batch row: the fused MRoPE kernel reads
    # position_ids[b * S + t], so a shared (1, S) row runs past its end.
    position_ids = mx.broadcast_to(
        mx.arange(calib_data.shape[1])[None, :], calib_data.shape
    )
    if noncausal:
        return inputs, [None] * len(layers), position_ids
    model_type = str(
        getattr(model, "model_type", "")
        or getattr(getattr(model, "args", None), "model_type", "")
        or getattr(
            getattr(getattr(model, "model", None), "args", None),
            "model_type",
            "",
        )
    )
    if model_type == "flint":
        return inputs, [None] * len(layers), {"kind": _FLINT_LAYER_STATE_KIND}
    if inkling2_layout.is_inkling2_model(model):
        # Layers mix the completed attention-residual blocks of earlier layers,
        # build their own masks and take no cache.
        state = {
            "kind": _INKLING2_LAYER_STATE_KIND,
            **inkling2_layout.walk_state(model),
        }
        return inputs, [None] * len(layers), state
    gemma4_inputs = _prepare_gemma4_layer_inputs(model, layers, calib_data, inputs)
    if gemma4_inputs is not None:
        return gemma4_inputs
    qwen4_exp_inputs = _prepare_qwen4_exp_layer_inputs(
        model, layers, calib_data, inputs
    )
    if qwen4_exp_inputs is not None:
        return qwen4_exp_inputs
    embedding_gemma2_inputs = _prepare_embedding_gemma2_layer_inputs(
        model, layers, calib_data, inputs
    )
    if embedding_gemma2_inputs is not None:
        return embedding_gemma2_inputs
    if model_type in _HY_V4_MODEL_TYPES:
        return _prepare_hy_v4_layer_inputs(model, calib_data, inputs)
    if model_type == "glm5_next":
        language_model = getattr(model, "language_model", None)
        args = getattr(language_model, "args", None)
        hc_mult = _object_config_int(args, "hc_mult")
        if hc_mult <= 0:
            raise RuntimeError("GLM-5.3 calibration requires a positive hc_mult")
        hidden = mx.broadcast_to(
            inputs[:, :, None, :],
            (inputs.shape[0], inputs.shape[1], hc_mult, inputs.shape[2]),
        )
        hidden = mx.contiguous(hidden)
        attention_mask = create_attention_mask(inputs, None, return_array=True)
        masks = [
            None if bool(getattr(layer, "is_linear", False)) else attention_mask
            for layer in layers
        ]
        return hidden, masks, {"kind": _GLM5_NEXT_LAYER_STATE_KIND}
    if model_type.startswith("deepseek_v4"):
        args = model.args
        h = mx.broadcast_to(
            inputs[:, :, None, :],
            (inputs.shape[0], inputs.shape[1], args.hc_mult, inputs.shape[2]),
        )
        h = mx.contiguous(h)
        mask = create_attention_mask(
            h[:, :, 0, :],
            None,
            window_size=args.sliding_window,
            return_array=True,
        )
        state = {
            "kind": _DEEPSEEK_V4_LAYER_STATE_KIND,
            "input_ids": calib_data,
            "make_cache": model.make_cache,
        }
        return h, [mask] * len(layers), state
    if model_type == "glm_moe_dsa":
        mask = create_attention_mask(inputs, None, return_array=True)
        state = {"kind": "glm_moe_dsa", "prev_topk_indices": None}
        return inputs, [mask] * len(layers), state
    if model_type in ("inkling", "inkling_mm_model"):
        # Inkling decoder layers build their own banded causal/sliding
        # masks internally (banded_additive_mask) and take
        # (x, cache=None, conv_mask=None). Calibration walks cache-less
        # single sequences, so both stay None; without this branch the
        # generic signature probe only lands on ``(inputs,)`` after four
        # caught exceptions per layer.
        return inputs, [None] * len(layers), {"kind": "inkling"}
    text_model = _find_layer_model(model, layers)
    if text_model is not None:
        inputs = _native_first_layer_input(text_model, layers, calib_data, inputs)
    masks = _layer_masks_for_model(model, layers, inputs)
    if model_type == "kimi_k3":
        # Attention-residual layers mix in the block summaries of earlier
        # layers and extend them; the native loop threads them through.
        blocks = None
        if getattr(text_model, "use_attn_res", False):
            residual_blocks = sys.modules[type(text_model).__module__].ResidualBlocks
            blocks = residual_blocks(text_model.args.rms_norm_eps)
        return inputs, masks, {"kind": _KIMI_K3_LAYER_STATE_KIND, "blocks": blocks}
    text_args = getattr(text_model, "args", None) or getattr(text_model, "config", None)
    rope_parameters = getattr(text_args, "rope_parameters", None) or {}
    if "llama_4_scaling_beta" in rope_parameters:
        # Mistral 3/4 blocks scale queries by position (Llama 4 scaling).
        positions = mx.arange(calib_data.shape[1])
        attn_scale = 1 + rope_parameters["llama_4_scaling_beta"] * mx.log(
            1
            + mx.floor(positions / rope_parameters["original_max_position_embeddings"])
        )
        state = {
            "kind": _LLAMA4_SCALED_LAYER_STATE_KIND,
            "attn_scale": attn_scale[:, None].astype(inputs.dtype),
        }
        return inputs, masks, state
    return inputs, masks, position_ids


class _ImatrixCaptureWrapper(nn.Module):
    """Temporary module wrapper used only during oQe calibration."""

    def __init__(self, module, name: str, collector: "OQImatrixCollector"):
        super().__init__()
        object.__setattr__(self, "_module", module)
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_collector", collector)

    def __getattr__(self, key: str):
        try:
            return super().__getattr__(key)
        except AttributeError as exc:
            try:
                module = object.__getattribute__(self, "_module")
            except AttributeError:
                raise exc
            return getattr(module, key)

    # Parents may read parameters by key (``"global_scale" in proj``), so key
    # lookups reach the wrapped module.
    def __contains__(self, key) -> bool:
        return key in object.__getattribute__(self, "_module")

    def __getitem__(self, key):
        return object.__getattribute__(self, "_module")[key]

    def __call__(self, *args, **kwargs):
        if args:
            if _is_oqe_switch_module(self._module) and len(args) >= 2:
                self._collector.collect_switch(
                    self._name, self._module, args[0], args[1]
                )
            elif type(self._module).__name__ in _OQE_MULTI_LINEAR_CLASSES:
                transpose = kwargs.get("transpose", args[1] if len(args) >= 2 else True)
                self._collector.collect_multi(
                    self._name, self._module, args[0], transpose=transpose
                )
            else:
                self._collector.collect_dense(self._name, self._module, args[0])
        result = self._module(*args, **kwargs)
        if args and self._name.endswith(".self_attn.q_b_proj"):
            self._collector.collect_glm5_next_embed_q(self._name, result)
        return result


class OQImatrixCollector:
    """Collect input activation energy for oQe weighted quantization."""

    def __init__(self, skip: frozenset = frozenset()):
        self.entries: dict[str, OQImatrixEntry] = {}
        # Full module names left uncaptured (e.g. tensors passed through).
        self._skip = skip
        self._original_modules: dict[str, Any] = {}
        # Same modules keyed by entry name (with name_prefix) for hook lookups.
        self._prefixed_modules: dict[str, Any] = {}
        self._saved_attributes: list[tuple[Any, str, Any]] = []
        self.capture_module_classes: dict[str, int] = {}
        self.switch_capture_modules = 0

    @staticmethod
    def _is_capture_module(module) -> bool:
        cls = type(module).__name__
        if _is_oqe_switch_module(module):
            return hasattr(module, "weight") and getattr(module.weight, "ndim", 0) == 3
        if cls in _OQE_MULTI_LINEAR_CLASSES:
            return hasattr(module, "weight") and getattr(module.weight, "ndim", 0) == 3
        # QuantizedLinear capture lets imatrix collection run against
        # already-quantized checkpoints (e.g. deriving a recalibrated MTP
        # head from an oQ8 model when the bf16 source is gone).
        return (
            cls in ("Linear", "QuantizedLinear", "QuantizedProjection")
            and hasattr(module, "weight")
            and getattr(module.weight, "ndim", 0) == 2
        )

    @staticmethod
    def _module_in_dim(module) -> int:
        w = module.weight
        bits = getattr(module, "bits", None)
        if bits and w.dtype == mx.uint32:
            return int(w.shape[-1] * 32 // int(bits))
        return int(w.shape[-1])

    def install(self, model, name_prefix: str = "") -> int:
        """Wrap capture modules; entry names get ``name_prefix`` prepended.

        The streaming collector installs on bare decoder blocks whose
        module paths are relative (``self_attn.q_proj``); the prefix
        restores the full-model names the resident collector produces, so
        ``_lookup_imatrix_importance`` resolves entries identically for
        both collection paths. Restore keeps using the relative names,
        which is what ``update_modules`` needs on the wrapped object.
        """
        replacements = []
        for name, module in model.named_modules():
            if type(module).__name__ == "Glm5NextLinearAttention" and bool(
                getattr(module, "fuse_in", False)
            ):
                # The fused KDA input projection reads six Linear weights
                # directly, bypassing their calls and therefore the capture
                # wrappers. Calibration temporarily takes the equivalent
                # unfused path so every input-channel statistic is observed.
                self._saved_attributes.append((module, "fuse_in", module.fuse_in))
                module.fuse_in = False
            if not name or not self._is_capture_module(module):
                continue
            if f"{name_prefix}{name}" in self._skip:
                continue
            cls = type(module).__name__
            self.capture_module_classes[cls] = (
                self.capture_module_classes.get(cls, 0) + 1
            )
            if _is_oqe_switch_module(module):
                self.switch_capture_modules += 1
            self._original_modules[name] = module
            self._prefixed_modules[f"{name_prefix}{name}"] = module
            replacements.append(
                (name, _ImatrixCaptureWrapper(module, f"{name_prefix}{name}", self))
            )
        if replacements:
            model.update_modules(tree_unflatten(replacements), strict=False)
        return len(replacements)

    def restore(self, model) -> None:
        if self._original_modules:
            model.update_modules(
                tree_unflatten(list(self._original_modules.items())),
                strict=False,
            )
            self._original_modules.clear()
        self._prefixed_modules.clear()
        for module, attribute, value in self._saved_attributes:
            setattr(module, attribute, value)
        self._saved_attributes.clear()

    def _ensure_entry(self, name: str, sums_shape, counts_shape) -> OQImatrixEntry:
        entry = self.entries.get(name)
        if entry is None:
            entry = OQImatrixEntry(
                in_sum2=np.zeros(sums_shape, dtype=np.float32),
                counts=np.zeros(counts_shape, dtype=np.int64),
            )
            self.entries[name] = entry
        return entry

    def collect_dense(self, name: str, module, x) -> None:
        try:
            in_dim = self._module_in_dim(module)
            if getattr(x, "shape", ()) and int(x.shape[-1]) != in_dim:
                return
            mx.eval(x)
            x_np = np.asarray(x.astype(mx.float32)).reshape(-1, in_dim)
            if x_np.shape[0] == 0:
                return
            entry = self._ensure_entry(name, (in_dim,), (1,))
            entry.in_sum2 += np.square(x_np, dtype=np.float32).sum(axis=0)
            entry.counts[0] += x_np.shape[0]
        except Exception as e:
            logger.debug("oQe imatrix dense capture skipped for %s: %s", name, e)

    def collect_multi(self, name: str, module, x, *, transpose: bool = True) -> None:
        """Capture per-head input energy for MLA MultiLinear weights."""
        try:
            if not transpose:
                # The same MLA projection may be used in reverse. Quantization
                # groups the stored weight's last dimension, whose matching
                # activation is observed by the normal transpose=True call.
                return
            weight = module.weight
            n_heads = int(weight.shape[0])
            bits = getattr(module, "bits", None)
            in_dim = (
                int(weight.shape[-1] * 32 // int(bits))
                if bits and weight.dtype == mx.uint32
                else int(weight.shape[-1])
            )
            if not getattr(x, "shape", ()) or int(x.shape[-1]) != in_dim:
                return
            mx.eval(x)
            x_np = np.asarray(x.astype(mx.float32))
            if x_np.ndim >= 2 and x_np.shape[-2] in (1, n_heads):
                per_head = np.moveaxis(x_np, -2, 0).reshape(x_np.shape[-2], -1, in_dim)
                if per_head.shape[0] == 1 and n_heads > 1:
                    per_head = np.repeat(per_head, n_heads, axis=0)
            else:
                shared = x_np.reshape(-1, in_dim)
                per_head = np.repeat(shared[None], n_heads, axis=0)
            entry = self._ensure_entry(name, (n_heads, in_dim), (n_heads,))
            entry.in_sum2 += np.square(per_head, dtype=np.float32).sum(axis=1)
            entry.counts += per_head.shape[1]
        except Exception as e:
            logger.debug("oQe imatrix multi capture skipped for %s: %s", name, e)

    def collect_glm5_next_embed_q(self, q_b_name: str, q) -> None:
        """Capture the GLM-5.3 embed_q input from q_b_proj's exact output.

        Short calibration sequences take the algebraically equivalent reverse
        embed_q path, whose activation width does not match the stored weight's
        quantization axis. Long sparse-attention requests use the forward path
        on q_b_proj's reshaped output, so collect that tensor directly without
        forcing calibration past the production indexer's short-prefix bypass.
        """
        embed_name = q_b_name[: -len("q_b_proj")] + "embed_q"
        module = self._prefixed_modules.get(embed_name)
        if module is None or type(module).__name__ not in _OQE_MULTI_LINEAR_CLASSES:
            return
        try:
            weight = module.weight
            n_heads = int(weight.shape[0])
            in_dim = self._module_in_dim(module)
            if not getattr(q, "shape", ()) or int(q.shape[-1]) != n_heads * in_dim:
                return
            shaped_q = q.reshape(*q.shape[:-1], n_heads, in_dim)
            self.collect_multi(embed_name, module, shaped_q)
        except Exception as e:
            logger.debug(
                "oQe GLM-5.3 embed_q capture skipped for %s: %s", embed_name, e
            )

    @staticmethod
    def _accumulate_switch(
        entry: OQImatrixEntry,
        idx_flat: np.ndarray,
        x_np: np.ndarray,
        n_experts: int,
        token_ids: np.ndarray | None = None,
    ) -> None:
        entry.counts += np.bincount(idx_flat, minlength=n_experts)[:n_experts]
        x_sq = np.square(x_np, dtype=np.float32)
        if token_ids is None:
            source_rows = np.arange(idx_flat.shape[0], dtype=np.int64)
        else:
            source_rows = np.asarray(token_ids, dtype=np.int64).reshape(-1)
            if source_rows.shape[0] != idx_flat.shape[0]:
                return

        order = np.argsort(idx_flat, kind="stable")
        idx_sorted = idx_flat[order]
        boundaries = np.flatnonzero(np.diff(idx_sorted)) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [idx_sorted.shape[0]]))

        for start, end in zip(starts, ends):
            expert = int(idx_sorted[start])
            rows = source_rows[order[start:end]]
            entry.in_sum2[expert] += x_sq[rows].sum(axis=0)

    def collect_switch(self, name: str, module, x, indices) -> None:
        try:
            weight_shape = getattr(module.weight, "shape", ())
            n_experts = int(getattr(module, "num_experts", weight_shape[0]))
            if inkling2_layout.is_expert_carrier(module):
                # Packed carriers store the input width in 32-bit words.
                in_dim = self._module_in_dim(module)
            else:
                in_dim = int(getattr(module, "input_dims", weight_shape[-1]))
            if getattr(x, "shape", ()) and int(x.shape[-1]) != in_dim:
                return
            mx.eval(x, indices)
            x_np = np.asarray(x.astype(mx.float32)).reshape(-1, in_dim)
            idx_np = np.asarray(indices).astype(np.int64)
            if idx_np.size == 0 or x_np.shape[0] == 0:
                return
            if idx_np.ndim == 1:
                idx_flat = idx_np.reshape(-1)
                if x_np.shape[0] != idx_flat.shape[0]:
                    return
                x_source = x_np
                token_ids = None
            else:
                idx_2d = idx_np.reshape(-1, idx_np.shape[-1])
                if x_np.shape[0] == idx_2d.shape[0]:
                    idx_flat = idx_2d.reshape(-1)
                    token_ids = np.repeat(
                        np.arange(idx_2d.shape[0], dtype=np.int64),
                        idx_2d.shape[1],
                    )
                    x_source = x_np
                elif x_np.shape[0] == idx_2d.size:
                    idx_flat = idx_2d.reshape(-1)
                    x_source = x_np
                    token_ids = None
                else:
                    return
            valid = (idx_flat >= 0) & (idx_flat < n_experts)
            if not np.any(valid):
                return
            idx_flat = idx_flat[valid]
            if token_ids is None:
                x_source = x_source[valid]
            else:
                token_ids = token_ids[valid]
            entry = self._ensure_entry(name, (n_experts, in_dim), (n_experts,))
            self._accumulate_switch(entry, idx_flat, x_source, n_experts, token_ids)
        except Exception as e:
            logger.debug("oQe imatrix switch capture skipped for %s: %s", name, e)


def _collect_untied_lm_head_imatrix(core, hidden, collector, name) -> bool:
    """Capture normalized head inputs without materializing vocabulary logits."""
    norm = getattr(core, "norm", None)
    if norm is None:
        norm = getattr(core, "norm_f", None)
    if core is None or norm is None:
        return False
    module = collector._original_modules.get(name)
    if module is None:
        # Tied checkpoints project through embed_tokens and have no lm_head.
        return False

    if getattr(hidden, "ndim", 0) == 4:
        hidden = hidden.mean(axis=2)
    collector.collect_dense(name, module, norm(hidden))
    return name in collector.entries


def _collect_language_model_lm_head_imatrix(model, hidden, collector) -> bool:
    text_model = getattr(model, "language_model", model)
    if getattr(text_model, "model_type", None) in _NEMOTRON_H_MODEL_TYPES:
        name = "language_model.lm_head" if text_model is not model else "lm_head"
        return _collect_untied_lm_head_imatrix(
            getattr(text_model, "backbone", None), hidden, collector, name
        )
    model_type = str(getattr(model, "model_type", ""))
    if model_type not in ("glm5_next", "flint", *_HY_V4_MODEL_TYPES):
        return False
    language_model = getattr(model, "language_model", None)
    core = getattr(language_model, "model", None)
    if model_type in _HY_V4_MODEL_TYPES and core is not None:
        # Hy4 collapses its streams with a learned head before the norm.
        hidden = core.hc_head(hidden)
    return _collect_untied_lm_head_imatrix(
        core, hidden, collector, "language_model.lm_head"
    )


def _collect_inkling2_lm_head_imatrix(model, hidden, state, collector) -> bool:
    """Capture the head input: the last layer's mixture of all blocks, normed."""
    if not inkling2_layout.is_inkling2_model(model):
        return False
    module = collector._original_modules.get("lm_head")
    if module is None or not isinstance(state, dict):
        return False
    x = inkling2_layout.head_input(model, hidden, state["blocks"])
    collector.collect_dense("lm_head", module, x)
    return "lm_head" in collector.entries


def _run_glm5_next_mtp_blocks(blocks, hidden, embed, input_ids) -> None:
    """Run GLM-5.3 MTP blocks on the hc-collapsed trunk hidden, without lm_head."""
    h = hidden.mean(axis=2)[:, :-1, :]
    mask = create_attention_mask(h, None, return_array=True)
    for block in blocks:
        h = block(h, embed, input_ids, mask, None)
    mx.eval(h)


def _collect_k2_horizon_lm_head_imatrix(model, hidden, collector) -> bool:
    if str(getattr(model, "model_type", "")) != "k2_horizon":
        return False
    return _collect_untied_lm_head_imatrix(
        getattr(model, "model", None), hidden, collector, "lm_head"
    )


def _collect_mtp_head_imatrix(
    model,
    batch,
    hidden,
    dspark_hiddens=None,
) -> bool:
    """Collect head activations with shifted tokens and decode-time normalization.

    The trunk-layer walk does not invoke MTP heads, so they need a separate pass.
    """
    inner = getattr(model, "language_model", None) or model
    mtp = getattr(inner, "mtp", None)
    if mtp is None:
        get_mtp_module = getattr(inner, "get_mtp_module", None)
        if callable(get_mtp_module):
            mtp = get_mtp_module()
    if mtp is None:
        mtp = getattr(model, "mtp", None)
    if mtp is None:
        return False
    try:
        dspark_calibration = getattr(inner, "dspark_calibration_forward", None)
        if (
            getattr(inner, "_omlx_dspark_decode_enabled", False)
            and callable(dspark_calibration)
            and dspark_hiddens
        ):
            target_hidden = mx.concatenate(dspark_hiddens, axis=-1)
            out = dspark_calibration(target_hidden, batch)
            mx.eval(out)
            return True
        if type(mtp).__name__ == "Qwen4ExpMTPModule":
            core = getattr(inner, "model", None) or inner
            embed = getattr(core, "embed_tokens", None)
            if embed is None:
                return False
            make_cache = getattr(inner, "make_mtp_cache", None)
            mtp_cache = (
                make_cache()
                if callable(make_cache)
                else [None for _ in getattr(mtp, "layers", ())]
            )
            out = mtp(hidden[:, :-1, :], batch[:, 1:], embed, mtp_cache)
            if isinstance(out, tuple):
                mx.eval(*out)
            else:
                mx.eval(out)
            return True
        if str(getattr(model, "model_type", "")) == "glm5_next":
            _run_glm5_next_mtp_blocks(
                mtp, hidden, inner.model.embed_tokens, batch[:, 1:]
            )
            return True
        if isinstance(mtp, (list, tuple)):
            # DeepSeek-V4 style: MTPBlock stack consuming the raw (4D)
            # trunk hidden; Model.mtp_forward wires mask/cache/embedding.
            out = inner.mtp_forward(
                hidden[:, :-1],
                batch[:, 1:],
                inner.make_mtp_cache(),
            )
            mx.eval(out)
            return True
        core = getattr(inner, "model", None) or inner
        norm = getattr(core, "norm", None)
        embed = getattr(core, "embed_tokens", None)
        if norm is None or embed is None:
            return False
        # The head's attention reads cache.offset unconditionally on the
        # mlx-vlm classes — give it a fresh cache per micro-batch.
        make_cache = getattr(inner, "make_mtp_cache", None)
        if callable(make_cache):
            mtp_cache = make_cache()
        else:
            from mlx_lm.models.cache import KVCache

            mtp_cache = [KVCache() for _ in mtp.layers]
        h = hidden[:, :-1, :]
        if not getattr(inner, "_omlx_mtp_head_prenorm", False):
            h = norm(h)
        out = mtp(h, batch[:, 1:], embed, mtp_cache)
        mx.eval(out)
        return True
    except Exception as e:
        logger.warning("oQe imatrix MTP head pass skipped: %s", e)
        return False


def _load_muse_spark_calibration_model(model_path):
    """The text model of a Muse Spark checkpoint as oMLX serves it."""
    path = Path(model_path)
    kwargs = muse_spark_serving.load_kwargs(path, text_only=True)
    model, _ = mlx_lm.utils.load_model(path, lazy=True, strict=False, **kwargs)
    check_loaded(model)
    return model, load_mlx_lm_tokenizer(path)


def _oq_imatrix_entries(entries: dict, config: dict) -> dict:
    """Name calibration statistics after oQ's tensors."""
    if not _is_muse_spark(config):
        return entries
    return {
        oq_name: entry
        for name, entry in entries.items()
        for oq_name in muse_spark_layout.oq_names(name)
    }


def _collect_imatrix_from_model(
    model,
    tokenizer,
    config,
    *,
    calib_dataset: str,
    num_samples: int,
    seq_length: int,
    progress_callback=None,
    progress_start: float = 13.0,
    progress_end: float = 18.0,
    model_bytes: int = 0,
) -> tuple[dict[str, OQImatrixEntry], dict[str, Any]]:
    adaptive_max_samples = max(
        int(num_samples),
        min(
            int(num_samples) * _OQE_MAX_SAMPLE_MULTIPLIER,
            _OQE_MAX_ADAPTIVE_SAMPLES,
        ),
    )
    calib_data = _load_calibration_data(
        tokenizer,
        dataset=calib_dataset,
        num_samples=adaptive_max_samples,
        seq_length=seq_length,
    )
    if calib_data is None:
        return {}, {
            "dataset": calib_dataset,
            "processed_samples": 0,
            "failure_stage": "dataset",
            "failure_reason": "calibration dataset produced no usable samples",
        }

    embed_fn, layers = _find_model_layers(model)
    if embed_fn is None or layers is None:
        return {}, {
            "dataset": calib_dataset,
            "processed_samples": 0,
            "model_class": f"{type(model).__module__}.{type(model).__name__}",
            "failure_stage": "layer_discovery",
            "failure_reason": "no embedding function or decoder layers found",
        }

    layer_model = _find_layer_model(model, layers)
    layer_args = getattr(layer_model, "args", None)
    layer_config = getattr(layer_model, "config", None)
    layer_model_type = str(
        getattr(layer_args, "model_type", "")
        or getattr(layer_config, "model_type", "")
        or getattr(model, "model_type", "")
        or ""
    )
    layer_count = len(layers)

    collector = OQImatrixCollector(
        skip=config.get("_oq_imatrix_capture_skip", frozenset())
    )
    installed = collector.install(model)
    if installed == 0:
        return {}, {
            "dataset": calib_dataset,
            "installed_modules": 0,
            "processed_samples": 0,
            "model_class": f"{type(model).__module__}.{type(model).__name__}",
            "layer_model_class": (
                f"{type(layer_model).__module__}.{type(layer_model).__name__}"
                if layer_model is not None
                else None
            ),
            "layer_model_type": layer_model_type,
            "layer_count": layer_count,
            "failure_stage": "collector_install",
            "failure_reason": "no supported capture modules found",
        }

    available_samples = int(calib_data.shape[0])
    max_samples = min(available_samples, adaptive_max_samples)
    step_samples = max(1, int(num_samples))
    batch_plan = _oqe_calibration_batch_plan(
        config,
        requested_samples=step_samples,
        seq_length=seq_length,
        model_bytes=model_bytes,
    )
    if not batch_plan["fits_one_sample"]:
        collector.restore(model)
        raise RuntimeError(
            "oQe imatrix: insufficient calibration memory after model load "
            f"(available={_format_size(int(batch_plan['live_available_bytes']))}, "
            f"model={_format_size(int(batch_plan['model_bytes']))}, "
            f"one sample={_format_size(int(batch_plan['estimated_sample_bytes']))})"
        )
    micro_batch_size = int(batch_plan["micro_batch_size"])
    processed_samples = 0
    micro_batches = 0
    layer_state_kind = None
    successful_layer_forwards = 0
    skipped_layer_forwards = 0
    mtp_head_forwards = 0
    rounds: list[dict[str, Any]] = []
    require_expert_counts = _imatrix_requires_expert_counts(
        config, collector.switch_capture_modules
    )
    coverage = _imatrix_expert_coverage_stats(collector.entries)
    logger.info(
        "oQe imatrix: adaptive max=%d, step=%d, micro-batch=%d "
        "(available=%s, model=%s, remaining=%s, capture budget=%s)",
        max_samples,
        step_samples,
        micro_batch_size,
        _format_size(int(batch_plan["live_available_bytes"])),
        _format_size(int(batch_plan["model_bytes"])),
        _format_size(int(batch_plan["remaining_available_bytes"])),
        _format_size(int(batch_plan["capture_budget_bytes"])),
    )
    try:
        while processed_samples < max_samples:
            next_samples = min(processed_samples + step_samples, max_samples)
            while processed_samples < next_samples:
                micro_next = min(processed_samples + micro_batch_size, next_samples)
                batch = calib_data[processed_samples:micro_next]
                if int(batch.shape[0]) == 0:
                    break

                inputs = embed_fn(batch)
                inputs, layer_masks, position_ids = _prepare_layer_inputs(
                    model, layers, batch, inputs, noncausal=_noncausal_attention(config)
                )
                if isinstance(position_ids, dict):
                    layer_state_kind = position_ids.get("kind")
                elif layer_state_kind is None:
                    layer_state_kind = "generic"

                inner = getattr(model, "language_model", None) or model
                args = getattr(inner, "args", None)
                dspark_target_ids = set(
                    getattr(args, "dspark_target_layer_ids", ()) or ()
                )
                dspark_hiddens = []

                for layer_idx, block in enumerate(layers):
                    layer_mask = (
                        layer_masks[layer_idx] if layer_idx < len(layer_masks) else None
                    )
                    prev_aux = (
                        position_ids.get("prev_topk_indices")
                        if isinstance(position_ids, dict)
                        and position_ids.get("kind") == "glm_moe_dsa"
                        else None
                    )
                    out, aux = _forward_layer_result(
                        block,
                        inputs,
                        layer_mask,
                        position_ids,
                        layer_idx=layer_idx,
                    )
                    if out is None:
                        skipped_layer_forwards += 1
                        continue
                    successful_layer_forwards += 1
                    mx.eval(out)
                    inputs = out
                    # DSpark config uses one-based completed layer depths,
                    # matching the runtime target-tap path.
                    if layer_idx + 1 in dspark_target_ids:
                        tapped = out.mean(axis=2) if out.ndim == 4 else out
                        dspark_hiddens.append(tapped)
                    _commit_layer_forward_aux(
                        position_ids, layer_idx, aux, fallback=prev_aux
                    )
                    mx.synchronize()
                    mx.clear_cache()

                _collect_language_model_lm_head_imatrix(model, inputs, collector)
                _collect_k2_horizon_lm_head_imatrix(model, inputs, collector)
                _collect_inkling2_lm_head_imatrix(
                    model, inputs, position_ids, collector
                )

                # Match the head's decode-time hidden-state normalization.
                if _collect_mtp_head_imatrix(
                    model,
                    batch,
                    inputs,
                    dspark_hiddens=dspark_hiddens,
                ):
                    mtp_head_forwards += 1
                    mx.synchronize()
                    mx.clear_cache()

                processed_samples = micro_next
                micro_batches += 1
                coverage = _imatrix_expert_coverage_stats(collector.entries)
                coverage_sufficient = _imatrix_expert_coverage_sufficient(
                    coverage, require_expert_counts=require_expert_counts
                )
                collection_sufficient = (
                    processed_samples >= int(num_samples) and coverage_sufficient
                )
                frac = min(max(processed_samples / max(max_samples, 1), 0.0), 1.0)
                pct = progress_start + frac * (progress_end - progress_start)
                detail = (
                    f"oQe imatrix {processed_samples}/{max_samples} samples "
                    f"(micro-batch {int(batch.shape[0])}, "
                    f"zero experts {coverage.get('zero_count_experts', 0)})"
                )
                _emit_progress(
                    progress_callback,
                    "imatrix",
                    pct,
                    detail,
                    {
                        "processed_samples": processed_samples,
                        "max_samples": max_samples,
                        "requested_samples": int(num_samples),
                        "micro_batch_size": micro_batch_size,
                        "micro_batches": micro_batches,
                        "coverage_sufficient": coverage_sufficient,
                        "collection_sufficient": collection_sufficient,
                        "requires_expert_counts": require_expert_counts,
                        "coverage": coverage,
                    },
                )
                logger.info(
                    "oQe imatrix: %d/%d samples, zero experts=%d, "
                    "p05=%.1f, expert_coverage=%s, sufficient=%s",
                    processed_samples,
                    max_samples,
                    int(coverage.get("zero_count_experts", 0)),
                    float(coverage.get("p05_count", 0.0)),
                    coverage_sufficient,
                    collection_sufficient,
                )
                if collection_sufficient:
                    break
                mx.synchronize()
                mx.clear_cache()

            if int(processed_samples) == 0:
                break
            coverage = _imatrix_expert_coverage_stats(collector.entries)
            coverage_sufficient = _imatrix_expert_coverage_sufficient(
                coverage, require_expert_counts=require_expert_counts
            )
            collection_sufficient = (
                processed_samples >= int(num_samples) and coverage_sufficient
            )
            rounds.append(
                {
                    "processed_samples": processed_samples,
                    "coverage_sufficient": coverage_sufficient,
                    "collection_sufficient": collection_sufficient,
                    "coverage": coverage,
                }
            )
            if collection_sufficient:
                break
            mx.synchronize()
            mx.clear_cache()
    finally:
        collector.restore(model)

    coverage_sufficient = _imatrix_expert_coverage_sufficient(
        coverage, require_expert_counts=require_expert_counts
    )
    collection_sufficient = (
        processed_samples >= int(num_samples) and coverage_sufficient
    )
    if require_expert_counts and not coverage.get("has_expert_counts", False):
        logger.warning(
            "oQe imatrix: model config expects routed experts, but no expert "
            "activation counts were captured"
        )

    metadata = {
        "dataset": calib_dataset,
        "requested_samples": int(num_samples),
        "seq_length": int(seq_length),
        "adaptive": True,
        "adaptive_step_samples": step_samples,
        "adaptive_max_samples": max_samples,
        "available_samples": available_samples,
        "micro_batch_size": micro_batch_size,
        "micro_batches": micro_batches,
        "batch_plan": batch_plan,
        "processed_samples": processed_samples,
        "model_class": f"{type(model).__module__}.{type(model).__name__}",
        "layer_model_class": (
            f"{type(layer_model).__module__}.{type(layer_model).__name__}"
            if layer_model is not None
            else None
        ),
        "layer_model_type": layer_model_type,
        "layer_count": layer_count,
        "layer_state_kind": layer_state_kind,
        "successful_layer_forwards": successful_layer_forwards,
        "skipped_layer_forwards": skipped_layer_forwards,
        "mtp_head_forwards": mtp_head_forwards,
        "installed_modules": installed,
        "capture_module_classes": dict(
            sorted(collector.capture_module_classes.items())
        ),
        "switch_capture_modules": int(collector.switch_capture_modules),
        "requires_expert_counts": require_expert_counts,
        "coverage_sufficient": coverage_sufficient,
        "collection_sufficient": collection_sufficient,
        "coverage": coverage,
        "rounds": rounds,
    }
    if not collector.entries:
        metadata["failure_stage"] = "layer_forward"
        if successful_layer_forwards == 0:
            metadata["failure_reason"] = (
                "no decoder layer forward completed successfully"
            )
        else:
            metadata["failure_stage"] = "capture"
            metadata["failure_reason"] = (
                f"{installed} hooks were installed and "
                f"{successful_layer_forwards} layer forwards completed, "
                "but no hook captured a compatible activation"
            )
    return _oq_imatrix_entries(collector.entries, config), metadata


# --- Streamed per-layer weight sourcing (layer-streaming imatrix collector) ---
# Two layouts share this sourcer: minimax_m3_vl and qwen4_exp. Both keep
# their text layers under the same checkpoint prefix and their token table
# under the same embed key, so the constants below serve both; qwen4_exp
# additionally routes its layer-2 N-gram PLE table to an mmap-backed store
# and builds its own per-layer mask schedule (see the qwen4_exp helpers
# below). A third architecture with a different tensor tree needs a
# model-type dispatch for the prefix/embed constants, and its model_type
# joins _STREAM_CALIBRATION_SUPPORTED_MODEL_TYPES so the calibration
# decision starts routing it through the streamed path.

_STREAM_TEXT_LAYER_PREFIX = "language_model.model.layers."
_STREAM_EMBED_KEY = "language_model.model.embed_tokens.weight"

# Qwen3.5 / 3.6 and their text-only Hugging Face names.
_QWEN3_5_STREAM_MODEL_TYPES = frozenset(
    {"qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text"}
)

# Only these checkpoint model_types have a streamed sourcer. Every other layout
# keeps the RAM-safe proxy calibration path: the auto rule never streams them,
# and an explicit stream_calibration request for one fails fast (see
# _resolve_stream_calibration). Keep this in lockstep with the sourcer above.
_STREAM_CALIBRATION_SUPPORTED_MODEL_TYPES = frozenset(
    {"minimax_m3_vl", "glm5_next", "muse_spark", "flint"}
    | QWEN4_EXP_MODEL_TYPES
    | _QWEN3_5_STREAM_MODEL_TYPES
    | set(_HY_V4_MODEL_TYPES)
)


def _stream_calibration_supported(model_type: str | None) -> bool:
    """True when the streamed sourcer handles this checkpoint's layout."""
    return str(model_type or "").lower() in _STREAM_CALIBRATION_SUPPORTED_MODEL_TYPES


def _streamed_text_args(model_path, config, *, trust_remote_code: bool = False):
    """Resolve decoder classes without loading or dequantizing the checkpoint."""
    from omlx.utils.model_loading import maybe_apply_pre_load_patches

    settings = _calibration_model_settings(
        config, has_mtp_heads=False, has_mtp_weights=False
    )
    is_qwen3_5 = _is_qwen3_5_stream(config)
    maybe_apply_pre_load_patches(
        str(model_path),
        for_vlm=_is_vlm_load(config) if is_qwen3_5 else True,
        model_settings=settings,
    )
    if is_qwen3_5:
        return _qwen3_5_stream_text_args(config)
    if _stream_source_model_type(config) == "flint":
        from mlx_vlm.models.flint.config import ModelConfig
        from mlx_vlm.models.flint.language import DecoderLayer

        return ModelConfig.from_dict(config), DecoderLayer
    if _is_hy_v4_config(config):
        from omlx.patches.hy_v4.config import ModelConfig
        from omlx.patches.hy_v4.language import DecoderLayer

        return ModelConfig.from_dict(config).text_config, DecoderLayer
    if is_qwen4_exp_model_type(_stream_source_model_type(config)):
        from mlx_vlm.models.qwen4_exp.config import TextConfig
        from mlx_vlm.models.qwen4_exp.language import Qwen4ExpDecoderLayer

        layer_cls = Qwen4ExpDecoderLayer
    elif _stream_source_model_type(config) == "glm5_next":
        from mlx_vlm.models.glm5_next.config import TextConfig
        from mlx_vlm.models.glm5_next.language import Glm5NextDecoderLayer

        layer_cls = Glm5NextDecoderLayer
    elif _is_muse_spark(config):
        # mlx-lm's decoder block; calibration_items maps oQ's tensors to it.
        args = muse_spark_layout.calibration_args(config)
        return args, muse_spark_layout.calibration_block
    else:
        from mlx_vlm.models.minimax_m3_vl.config import TextConfig
        from mlx_vlm.models.minimax_m3_vl.language import MiniMaxDecoderLayer

        layer_cls = MiniMaxDecoderLayer
    return TextConfig.from_dict(config["text_config"]), layer_cls


def _streamed_source_plan(
    model_path, config: dict, *, preserve_mtp: bool = False
) -> "_DiscoveredPlan":
    """Private lazy index plus discovered sanitize plan for one pass.

    _DiscoveredPlan.pop is destructive, so every streaming pass builds its
    own instance instead of sharing the quantize loop's. The rebuild is
    header-only and costs seconds.
    """
    weight_files = _source_weight_files(model_path)
    if not weight_files:
        raise FileNotFoundError(f"no safetensors shards under {model_path}")
    lazy_index = _LazyTensorIndex(weight_files, config=config)
    sanitize_fn = _build_model_sanitizer(
        config, model_path=model_path, preserve_mtp=preserve_mtp
    )
    if sanitize_fn is None:
        raise RuntimeError(f"no sanitizer for model_type={config.get('model_type')!r}")
    plan = _discover_sanitize_plan(sanitize_fn, lazy_index)
    if plan is None:
        raise RuntimeError("sanitize plan discovery failed for streamed sourcing")
    return _DiscoveredPlan(plan, lazy_index)


def _streamed_layer_items(dp: "_DiscoveredPlan", layer_idx: int, skip_key=None) -> list:
    """Pop every tensor of one text layer, keyed relative to the bare block.

    ``skip_key`` (relative-key predicate) filters BEFORE the pop: a skipped
    tensor is never materialized and never read from disk. The qwen4_exp
    mmap path uses it for the ~100 GB of N-gram shard tensors its PLE block
    self-sources — popping them first and discarding after would read the
    whole table every round and spike process memory by the table's size.
    """
    prefix = f"{_STREAM_TEXT_LAYER_PREFIX}{layer_idx}."
    keys = sorted(k for k in dp if k.startswith(prefix))
    if not keys:
        raise KeyError(f"no checkpoint tensors for text layer {layer_idx}")
    if skip_key is not None:
        kept = [k for k in keys if not skip_key(k[len(prefix) :])]
        dropped = len(keys) - len(kept)
        if dropped:
            logger.info(
                "streamed layer %d: skipped %d tensors before sourcing "
                "(mmap-mode PLE reads them straight from the checkpoint)",
                layer_idx,
                dropped,
            )
        keys = kept
    return [(k[len(prefix) :], dp.pop(k)) for k in keys]


def _load_streamed_block_weights(block, items, layer_idx: int) -> str:
    """Fill a bare decoder block from popped checkpoint tensors.

    strict=True is the primary path. If mlx rejects the pairing (raw-array
    attributes like e_score_correction_bias could plausibly trip it), fall
    back to a lenient load guarded by an exact key-set and shape check so
    nothing goes missing silently. Returns "strict" or "lenient".
    """
    try:
        block.load_weights(items, strict=True)
        return "strict"
    except ValueError as exc:
        expected = dict(tree_flatten(block.parameters()))
        got = dict(items)
        missing = sorted(set(expected) - set(got))
        extra = sorted(set(got) - set(expected))
        if missing or extra:
            raise ValueError(
                f"streamed layer {layer_idx}: checkpoint keys do not cover "
                f"the block (missing={missing}, extra={extra})"
            ) from exc
        bad_shapes = sorted(
            k for k, v in got.items() if tuple(v.shape) != tuple(expected[k].shape)
        )
        if bad_shapes:
            raise
        logger.info(
            "streamed layer %d: strict load rejected a matching key set (%s); "
            "using lenient load with key-set and shape guards",
            layer_idx,
            exc,
        )
        block.load_weights(items, strict=False)
        return "lenient"


def _iter_streamed_layer_blocks(
    source, config: dict, *, trust_remote_code: bool = False
):
    """Yield (layer_idx, block, is_moe) with each text layer fully resident.

    Each layer gets its own bare decoder block (attention wiring is
    layer-index dependent, so one instance cannot be reused across the
    dense/MoE boundary), filled straight from the checkpoint through a
    private sanitize plan and evaluated before the yield. The caller owns
    the block; the generator drops its own reference before popping the
    next layer so at most one layer's weights are ever resident here.
    """
    is_qwen4_exp = is_qwen4_exp_model_type(_stream_source_model_type(config))
    args, layer_cls = _streamed_text_args(
        source, config, trust_remote_code=trust_remote_code
    )
    lang_module = (
        _qwen4_exp_stream_language_module(layer_cls, source) if is_qwen4_exp else None
    )
    dp = _streamed_source_plan(source, config)
    skip_key = (
        _qwen4_exp_mmap_skip_key
        if lang_module is not None and lang_module.get_ple_runtime_mode() == "mmap"
        else None
    )
    for layer_idx in range(args.num_hidden_layers):
        items = _streamed_layer_items(dp, layer_idx, skip_key=skip_key)
        if _is_muse_spark(config):
            items = muse_spark_layout.calibration_items(items, layer_idx, config)
        block = layer_cls(args, layer_idx)
        # Freshly constructed modules default to training mode; loaded models
        # run in eval mode. Layer implementations may branch on the flag
        # (Qwen3.5-family GDN picks its fused kernel with
        # use_kernel=not self.training), so a bare block left in training
        # mode computes the scan on a different code path than the resident
        # collector and serving do — measured as one-ulp bf16 divergence
        # that flips borderline MoE routing choices.
        block.eval()
        mode = _load_streamed_block_weights(block, items, layer_idx)
        del items
        mx.eval(block.parameters())
        is_moe = bool(
            getattr(
                block,
                "is_moe_layer",
                "SparseMoeBlock" in type(getattr(block, "mlp", None)).__name__,
            )
        )
        logger.debug(
            "streamed layer %d sourced (%s load, moe=%s)", layer_idx, mode, is_moe
        )
        yield layer_idx, block, is_moe
        del block  # delete-L before load-L+1: never two layers resident here
        mx.clear_cache()


def _streamed_embed_weight(source, config: dict):
    """Source the token embedding table (bf16 on disk)."""
    dp = _streamed_source_plan(source, config)
    weight = dp.pop(_STREAM_EMBED_KEY)
    mx.eval(weight)
    return weight


def _streamed_embed(embed_weight, calib_data, config: dict):
    """Embed calibration tokens the way the text model does."""
    embedded = embed_weight[calib_data]
    if _stream_source_model_type(config) == "muse_spark":
        # Muse Spark normalizes the token embeddings with a scaleless RMSNorm.
        eps = float((config.get("text_config") or {}).get("rms_norm_eps", 1e-5))
        embedded = mx.fast.rms_norm(embedded, None, eps)
    return embedded


def _stream_source_model_type(config: dict) -> str:
    return str(config.get("model_type", "")).lower()


def _is_qwen3_5_stream(config: dict) -> bool:
    return _stream_source_model_type(config) in _QWEN3_5_STREAM_MODEL_TYPES


def _qwen3_5_stream_text_args(config: dict):
    """Qwen3.5 decoder config and block of the library the resident path loads."""
    text_config = config.get("text_config") or config
    if not _is_vlm_load(config):
        from mlx_lm.models import qwen3_5

        return qwen3_5.TextModelArgs.from_dict(text_config), qwen3_5.DecoderLayer
    if "moe" in _stream_source_model_type(config):
        from mlx_vlm.models.qwen3_5_moe.config import TextConfig
        from mlx_vlm.models.qwen3_5_moe.language import (
            Qwen3_5MoeDecoderLayer as layer_cls,
        )
    else:
        from mlx_vlm.models.qwen3_5.config import TextConfig
        from mlx_vlm.models.qwen3_5.language import Qwen3_5DecoderLayer as layer_cls
    return TextConfig.from_dict(text_config), layer_cls


_QWEN4_EXP_PLE_SHARD_KEY_RE = re.compile(
    r"^ple\.ple_embedding\.ngram_embedding\.shards\.\d+\.weight$"
)


def _qwen4_exp_apply_compat_patch() -> None:
    """Expose mlx_vlm.models.qwen4_exp so the sanitize-plan build resolves."""
    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
    )

    apply_mlx_vlm_qwen4_exp_compat_patch()


def _qwen4_exp_stream_language_module(layer_cls, source):
    """Pin the PLE runtime to mmap on the module that DEFINES layer_cls.

    The vendored decoder layer reads the module-global PLE runtime mode at
    construction time; the default "resident" would materialize the full
    N-gram table (~100 GB) inside every _iter_streamed_layer_blocks pass,
    which is exactly the memory profile streaming exists to avoid. The
    catch: maybe_apply_pre_load_patches (run by _streamed_text_args) can
    re-install the vendored module, so a mode configured through the import
    path BEFORE that call can land on a different module instance than the
    one the layer class closes over. Resolving through
    sys.modules[layer_cls.__module__] pins configure and every later mode
    read to the exact globals the constructor consults.
    """
    import sys as _sys

    lang = _sys.modules[layer_cls.__module__]
    resolved = lang.configure_ple_runtime(source, mode="mmap")
    if resolved != "mmap":
        raise RuntimeError(
            "qwen4_exp streaming requires the mmap PLE runtime, but "
            f"configure_ple_runtime resolved {resolved!r} for {source}"
        )
    return lang


def _qwen4_exp_mmap_skip_key(relative_key: str) -> bool:
    """True for the N-gram shard tensors an mmap-mode PLE block self-sources.

    The sanitize plan keeps the ``ple.ple_embedding.ngram_embedding.shards.*``
    weights (the quantizer needs them), but an mmap-mode block exposes no
    matching parameters — DiskBackedShardedEmbedding reads them straight from
    the checkpoint and only registers its scale/offset metadata. Sourcing
    them would make the strict block load raise on ``extra``, and merely
    popping them materializes the whole ~100 GB table once per round, so the
    filter runs BEFORE the pop. Everything else (weight_scale, ngram_heads_*)
    matches real block parameters and stays.
    """
    return bool(_QWEN4_EXP_PLE_SHARD_KEY_RE.match(relative_key))


def _streamed_qwen4_exp_state(config: dict, calib_data, embedded):
    """Qwen4-Exp streaming boundary: hc-tiled inputs, mask schedule, state.

    Mirrors _prepare_qwen4_exp_layer_inputs, which cannot dispatch here: its
    _find_layer_model gate matches ``model.layers`` by object identity, and a
    one-block-at-a-time generator never materializes that list. The mask
    schedule comes from config.text_config.layer_types (None for
    linear_attention, causal for full_attention) and MUST be indexed per
    layer — reusing one mask for all layers would calibrate every QSA layer
    non-causally, silently.

    Returns (tiled_inputs, layer_masks, position_ids); the caller slices
    calib_data/position_ids per micro-batch to build the per-slot forward
    state, matching the resident collector's per-batch state construction.
    """
    text_config = config.get("text_config") or {}
    hc_count = int(text_config.get("hc_count") or 0)
    hidden_size = int(text_config.get("hidden_size") or 0)
    layer_types = list(text_config.get("layer_types") or [])
    if hc_count <= 0 or hidden_size <= 0 or not layer_types:
        raise RuntimeError(
            "qwen4_exp streaming requires text_config.hc_count, hidden_size "
            "and layer_types"
        )
    expected_width = hc_count * hidden_size
    if int(embedded.shape[-1]) == hidden_size:
        inputs = mx.tile(embedded, (1, 1, hc_count))
    elif int(embedded.shape[-1]) == expected_width:
        inputs = embedded
    else:
        raise RuntimeError(
            "qwen4_exp streaming received an invalid hidden width: "
            f"{int(embedded.shape[-1])} (expected {hidden_size} or {expected_width})"
        )
    seq_len = int(calib_data.shape[1])
    causal_mask = nn.MultiHeadAttention.create_additive_causal_mask(seq_len)
    causal_mask = causal_mask.astype(inputs.dtype)
    layer_masks = [
        None if layer_type == "linear_attention" else causal_mask
        for layer_type in layer_types
    ]
    position_ids = mx.broadcast_to(
        mx.arange(seq_len, dtype=mx.int32)[None],
        (int(calib_data.shape[0]), seq_len),
    )
    return inputs, layer_masks, position_ids


def _streamed_qwen4_exp_slot_state(calib_data, position_ids, lo: int, hi: int) -> dict:
    """Per-micro-batch forward state, sliced exactly like the resident walk."""
    return {
        "kind": _QWEN4_EXP_LAYER_STATE_KIND,
        "input_ids": calib_data[lo:hi],
        "position_ids": position_ids[lo:hi],
    }


# Default seed for the streaming collector's calibration draw. The permutation
# inside _load_calibration_data is otherwise unseeded, which would make two
# streaming runs incomparable.
_OQE_STREAM_CALIB_SEED = 0

# Hard per-layer ceiling on MLX active memory. One resident MoE layer plus
# the boundary activations sits near 30 GB; anything past this limit means
# the release idiom broke (a retained lazy graph keeps dead layers alive),
# and it is far better to abort at layer 2 than to jetsam at layer 40.
_OQE_STREAM_ACTIVE_LIMIT_BYTES = 50 * 1024**3


def _stream_round_micro_ranges(
    start: int, stop: int, micro_batch_size: int
) -> list[tuple[int, int]]:
    """Micro-batch boundaries for one round.

    Clipped at the round end exactly like the resident collector's inner
    loop clips at step boundaries, so the fp32 summation grouping matches.
    """
    ranges = []
    lo = start
    while lo < stop:
        hi = min(lo + micro_batch_size, stop)
        ranges.append((lo, hi))
        lo = hi
    return ranges


class _StreamingNoModel:
    """Model stand-in for _prepare_layer_inputs: streaming holds no model.

    Carries no model_type, make_cache, or args, which routes the mask and
    position-id construction through the same generic branch the resident
    collector takes for this model family.
    """


def _streamed_glm5_next_state(config: dict, embedded):
    """Streamed counterpart of the glm5_next branch of _prepare_layer_inputs."""
    text_config = config.get("text_config") or {}
    hc_mult = int(text_config.get("hc_mult") or config.get("hc_mult") or 0)
    if hc_mult <= 0:
        raise RuntimeError("glm5_next streaming requires a positive hc_mult")
    attention_mask = create_attention_mask(embedded, None, return_array=True)
    hidden = mx.broadcast_to(
        embedded[:, :, None, :],
        (embedded.shape[0], embedded.shape[1], hc_mult, embedded.shape[2]),
    )
    return mx.contiguous(hidden), attention_mask


def _streamed_sensitivity_state(
    tokenizer,
    embed_weight,
    config: dict,
    *,
    calib_dataset: str,
    num_samples: int,
    seq_length: int,
    calib_seed: int,
) -> dict[str, Any] | None:
    """Float boundary state for the streamed qdq sensitivity sweep.

    The sensitivity measurement keeps its own calibration boundary (own
    corpus, sample count, and sequence length), separate from the imatrix
    boundary, embedded through the caller's already-resident embedding
    table. For the generic layout, mask and position ids come from the same
    _prepare_layer_inputs branch _measure_sensitivity_from_model takes; for
    qwen4_exp the state carries the hc-tiled boundary, the per-layer mask
    schedule, and the input-ids forward state instead (the auto-dispatch
    cannot fire without a live model). Returns None when the calibration
    draw fails.
    """
    mx.random.seed(int(calib_seed))
    calib_data = _load_calibration_data(
        tokenizer,
        dataset=calib_dataset,
        num_samples=num_samples,
        seq_length=seq_length,
    )
    if calib_data is None:
        return None
    inputs = _streamed_embed(embed_weight, calib_data, config)
    if _stream_source_model_type(config) == "flint":
        mx.eval(inputs)
        return {
            "inputs": inputs,
            "mask": None,
            "position_ids": {"kind": _FLINT_LAYER_STATE_KIND},
            "scores": {},
        }
    if _is_hy_v4_config(config):
        inputs, layer_masks, position_ids = _streamed_hy_v4_state(
            config, calib_data, inputs
        )
        mx.eval(inputs)
        return {
            "inputs": inputs,
            "mask": None,
            "layer_masks": layer_masks,
            "position_ids": position_ids,
            "scores": {},
        }
    if _stream_source_model_type(config) == "glm5_next":
        inputs, attention_mask = _streamed_glm5_next_state(config, inputs)
        mx.eval(inputs)
        return {
            "inputs": inputs,
            "mask": attention_mask,
            "layer_masks": None,
            "block_driven_attention_mask": True,
            "position_ids": {"kind": _GLM5_NEXT_LAYER_STATE_KIND},
            "scores": {},
        }
    if is_qwen4_exp_model_type(_stream_source_model_type(config)):
        inputs, layer_masks, position_ids = _streamed_qwen4_exp_state(
            config, calib_data, inputs
        )
        mx.eval(inputs)
        return {
            "inputs": inputs,
            "mask": None,
            "layer_masks": layer_masks,
            "position_ids": _streamed_qwen4_exp_slot_state(
                calib_data, position_ids, 0, int(calib_data.shape[0])
            ),
            "scores": {},
        }
    inputs, masks, position_ids = _prepare_layer_inputs(
        _StreamingNoModel(),
        [None],
        calib_data,
        inputs,
        noncausal=_noncausal_attention(config),
    )
    mx.eval(inputs)
    return {
        "inputs": inputs,
        "mask": masks[0],
        "position_ids": position_ids,
        "scores": {},
    }


def _streamed_sensitivity_layer(
    state: dict[str, Any], layer_idx: int, block, config, oq_level
) -> None:
    """Measure one layer's qdq sensitivity while its block is resident.

    Exactly _measure_sensitivity_from_model's per-layer walk: float
    forward, temporary quantize-dequantize with the active predicate
    configuration, quantized forward, relative MSE, weight restore, float
    output propagated to the next layer. Runs on the pristine block after
    the imatrix capture wrappers are off, so nothing leaks into the
    imatrix statistic. A dead forward is fatal here where the resident
    path skips the layer: with streamed sourcing it means a weight-load
    bug, and a silently missing score would skew the bit allocation.
    """
    layer_masks = state.get("layer_masks")
    if state.get("block_driven_attention_mask"):
        layer_mask = None if bool(getattr(block, "is_linear", False)) else state["mask"]
    elif layer_masks is not None:
        layer_mask = layer_masks[layer_idx]
    elif _is_recurrent_layer(block):
        layer_mask = None
    else:
        layer_mask = state["mask"]
    out_float, _ = _forward_layer_result(
        block, state["inputs"], layer_mask, state["position_ids"], layer_idx=layer_idx
    )
    if out_float is None:
        raise RuntimeError(
            f"streamed sensitivity: layer {layer_idx} float forward returned "
            f"no output for {type(block).__name__}"
        )
    saved = _temporary_quantize_block(
        block, config, oq_level, _OQ_DEFAULT_GROUP_SIZE, layer_idx=layer_idx
    )
    try:
        out_quant, _ = _forward_layer_result(
            block,
            state["inputs"],
            layer_mask,
            state["position_ids"],
            layer_idx=layer_idx,
        )
        if out_quant is None:
            raise RuntimeError(
                f"streamed sensitivity: layer {layer_idx} quantized forward "
                f"returned no output for {type(block).__name__}"
            )
        raw_mse = ((out_float - out_quant) ** 2).mean()
        out_magnitude = (out_float**2).mean()
        mse_val = raw_mse / mx.maximum(out_magnitude, 1e-10)
        mx.eval(mse_val)
        state["scores"][layer_idx] = mse_val.item()
    finally:
        _restore_saved_weights(block, saved)
    # Materialize the boundary before the caller releases the block: a lazy
    # output would keep the whole layer's weights alive in its graph.
    mx.eval(out_float)
    state["inputs"] = out_float


def _log_streamed_sensitivity(oq_level, scores: dict[int, float]) -> None:
    if not scores:
        return
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    logger.info(
        f"oQ{oq_level:g} streamed: layer sensitivity (descending): "
        + ", ".join(f"L{i}={s:.4f}" for i, s in ranked)
    )


def _collect_streamed_qwen4_mtp(source, config, collector, calib_data, working, ranges):
    """Collect the head after the trunk generator has released its last block."""
    from mlx_vlm.models.qwen4_exp.config import TextConfig
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache, Qwen4ExpMTPModule

    plan = _streamed_source_plan(source, config, preserve_mtp=True)
    head = Qwen4ExpMTPModule(TextConfig.from_dict(config["text_config"]))
    head.eval()
    head.load_weights(
        [(key[4:], plan.pop(key)) for key in list(plan) if key.startswith("mtp.")],
        strict=True,
    )
    embed_weight = plan.pop(_STREAM_EMBED_KEY)
    embed = nn.Embedding(*embed_weight.shape)
    embed.weight = embed_weight
    del embed_weight
    mx.eval(head.parameters(), embed.parameters())
    installed = collector.install(head, name_prefix="mtp.")
    try:
        for hidden, (lo, hi) in zip(working, ranges):
            cache = [QSAKVCache() for _ in head.layers]
            outputs = head(hidden[:, :-1, :], calib_data[lo:hi, 1:], embed, cache)
            mx.eval(*outputs)
    finally:
        collector.restore(head)
    return installed


def _streamed_hy_v4_hc_head(plan, config: dict):
    """Hy4's stream-collapsing head, sourced from the checkpoint."""
    from omlx.patches.hy_v4.config import ModelConfig
    from omlx.patches.hy_v4.layers import HyperHead

    head = HyperHead(ModelConfig.from_dict(config).text_config)
    prefix = "language_model.model.hc_head."
    head.load_weights(
        [(k[len(prefix) :], plan.pop(k)) for k in list(plan) if k.startswith(prefix)],
        strict=True,
    )
    head.eval()
    mx.eval(head.parameters())
    return head


def _collect_streamed_untied_lm_head(source, config, collector, working) -> int:
    """Streamed counterpart of _collect_untied_lm_head_imatrix."""
    plan = _streamed_source_plan(source, config)
    norm_key = "language_model.model.norm.weight"
    head_key = "language_model.lm_head.weight"
    if head_key not in plan or norm_key not in plan:
        return 0
    collapse = None
    if _is_hy_v4_config(config):
        collapse = _streamed_hy_v4_hc_head(plan, config)
    head_weight = plan.pop(head_key)
    norm_weight = plan.pop(norm_key)
    text_config = config.get("text_config") or config
    hidden_size = int(head_weight.shape[1])
    norm = nn.RMSNorm(hidden_size, eps=float(text_config.get("rms_norm_eps") or 1e-6))
    norm.weight = norm_weight
    head = nn.Linear(hidden_size, int(head_weight.shape[0]), bias=False)
    head.weight = head_weight
    norm.eval()
    head.eval()
    mx.eval(norm.parameters(), head.parameters())
    before = len(collector.entries)
    for hidden in working:
        if collapse is not None:
            h = collapse(hidden)
        elif getattr(hidden, "ndim", 0) == 4:
            h = hidden.mean(axis=2)
        else:
            h = hidden
        collector.collect_dense("language_model.lm_head", head, norm(h))
    del norm, head, head_weight, norm_weight, collapse
    mx.clear_cache()
    return 1 if len(collector.entries) > before else 0


def _collect_streamed_glm5_next_mtp(
    source, config, collector, calib_data, working, ranges
) -> int:
    """Streamed counterpart of the glm5_next branch of _collect_mtp_head_imatrix."""
    from mlx_vlm.models.glm5_next import language as g5_lang
    from mlx_vlm.models.glm5_next.config import TextConfig

    from omlx.patches.mlx_vlm_mtp import glm5_next_vlm_runtime

    glm5_next_vlm_runtime.apply()
    prefix = "language_model.mtp.0."
    plan = _streamed_source_plan(source, config, preserve_mtp=True)
    head = g5_lang.Glm5NextMTPBlock(TextConfig.from_dict(config["text_config"]))
    head.eval()
    head.load_weights(
        [
            (key[len(prefix) :], plan.pop(key))
            for key in list(plan)
            if key.startswith(prefix)
        ],
        strict=True,
    )
    embed_weight = plan.pop(_STREAM_EMBED_KEY)
    embed = nn.Embedding(*embed_weight.shape)
    embed.weight = embed_weight
    del embed_weight
    mx.eval(head.parameters(), embed.parameters())
    installed = collector.install(head, name_prefix=prefix)
    try:
        for hidden, (lo, hi) in zip(working, ranges):
            _run_glm5_next_mtp_blocks([head], hidden, embed, calib_data[lo:hi, 1:])
    finally:
        collector.restore(head)
    return installed


def _qwen3_5_stream_mtp_head(config: dict):
    """The MTP head oMLX attaches to the resident Qwen3.5 model, and its args."""
    if _is_vlm_load(config):
        from omlx.patches.mlx_vlm_mtp import apply_mlx_vlm_mtp_runtime_patch

        apply_mlx_vlm_mtp_runtime_patch(_stream_source_model_type(config))
    else:
        from omlx.patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch

        apply_mlx_lm_mtp_patch()
    # Built after the patch, which keeps mtp_num_hidden_layers on the args.
    args, layer_cls = _qwen3_5_stream_text_args(config)
    return sys.modules[layer_cls.__module__].MTPModule(args), args


def _collect_streamed_qwen3_5_mtp(
    source, config, collector, calib_data, working, ranges
) -> int:
    """Streamed counterpart of the generic branch of _collect_mtp_head_imatrix."""
    from mlx_lm.models.cache import KVCache

    prefix = "language_model.mtp."
    plan = _streamed_source_plan(source, config, preserve_mtp=True)
    head, args = _qwen3_5_stream_mtp_head(config)
    head.eval()
    head.load_weights(
        [
            (key[len(prefix) :], plan.pop(key))
            for key in list(plan)
            if key.startswith(prefix)
        ],
        strict=True,
    )
    embed_weight = plan.pop(_STREAM_EMBED_KEY)
    embed = nn.Embedding(*embed_weight.shape)
    embed.weight = embed_weight
    norm = nn.RMSNorm(int(embed_weight.shape[1]), eps=float(args.rms_norm_eps))
    norm.weight = plan.pop("language_model.model.norm.weight")
    del embed_weight
    mx.eval(head.parameters(), embed.parameters(), norm.parameters())
    installed = collector.install(head, name_prefix=prefix)
    try:
        for hidden, (lo, hi) in zip(working, ranges):
            cache = [KVCache() for _ in head.layers]
            out = head(norm(hidden[:, :-1, :]), calib_data[lo:hi, 1:], embed, cache)
            mx.eval(out)
    finally:
        collector.restore(head)
    return installed


def _collect_imatrix_streaming(
    source,
    tokenizer,
    config,
    *,
    calib_dataset: str = _OQE_CALIB_DATASET,
    num_samples: int = 128,
    seq_length: int = 512,
    progress_callback=None,
    progress_start: float = 13.0,
    progress_end: float = 18.0,
    trust_remote_code: bool = False,
    calib_data=None,
    calib_seed: int = _OQE_STREAM_CALIB_SEED,
    measure_sensitivity: bool = False,
    sensitivity_oq_level=None,
    sensitivity_calib_dataset: str = "code_multilingual",
    sensitivity_num_samples: int = 32,
    sensitivity_seq_length: int = 256,
    sensitivity_calib_seed: int = _OQE_STREAM_CALIB_SEED,
    require_mtp_entries: bool = True,
) -> tuple[dict[str, OQImatrixEntry], dict[str, Any]]:
    """Collect the oQe imatrix with one decoder layer resident at a time.

    Same (entries, metadata) contract as _collect_imatrix_from_model, but
    round-outer / layer-outer: round r pushes the next ``num_samples``
    samples through every layer via _iter_streamed_layer_blocks before the
    coverage predicate is evaluated. The imatrix statistic is an additive
    token sum, so given the same calibration draw and the same micro-batch
    partitioning this walk is bit-identical to the resident sample-outer
    walk whenever coverage is reached at a round boundary (the expected
    case at default settings). On escalation every layer is re-streamed
    for the new samples, a full checkpoint re-read, and the run can
    overshoot the resident stop point by up to one round minus one
    micro-batch: layer-outer cannot stop mid-round because every layer
    must see the same sample multiset.

    ``calib_data`` injects a pre-drawn token array (tests); otherwise the
    draw happens here, seeded with ``calib_seed``.

    ``measure_sensitivity`` fuses the per-layer qdq sensitivity
    measurement into the first round, so one weight load serves both
    passes: each block is scored right after its imatrix forwards, once
    the capture wrappers are off and the weights are pristine again. The
    sensitivity boundary is completely separate from the imatrix boundary
    (its own corpus, sample count, sequence length, and seed via the
    ``sensitivity_*`` arguments), which keeps the imatrix accumulation
    byte-identical to a sensitivity-free run. Scores land in
    ``metadata["sensitivity_map"]`` as {layer_idx: relative_mse}, the
    exact metric _measure_sensitivity_from_model produces; requires
    ``sensitivity_oq_level`` for the qdq predicate.
    """
    if measure_sensitivity and sensitivity_oq_level is None:
        raise ValueError("measure_sensitivity requires sensitivity_oq_level")
    from omlx.utils.model_loading import _checkpoint_has_mtp_weights, _has_mtp_heads

    source = Path(source)
    is_glm5_next = _stream_source_model_type(config) == "glm5_next"
    collect_mtp = (
        require_mtp_entries
        and (
            is_qwen4_exp_model_type(_stream_source_model_type(config))
            or _stream_source_model_type(config) == "glm5_next"
            or _is_qwen3_5_stream(config)
        )
        and _has_mtp_heads(config)
        and _checkpoint_has_mtp_weights(source)
    )
    adaptive_max_samples = max(
        int(num_samples),
        min(
            int(num_samples) * _OQE_MAX_SAMPLE_MULTIPLIER,
            _OQE_MAX_ADAPTIVE_SAMPLES,
        ),
    )
    if calib_data is None:
        mx.random.seed(int(calib_seed))
        calib_data = _load_calibration_data(
            tokenizer,
            dataset=calib_dataset,
            num_samples=adaptive_max_samples,
            seq_length=seq_length,
        )
    if calib_data is None:
        return {}, {"dataset": calib_dataset, "processed_samples": 0}

    available_samples = int(calib_data.shape[0])
    max_samples = min(available_samples, adaptive_max_samples)
    step_samples = max(1, int(num_samples))
    batch_plan = _oqe_calibration_batch_plan(
        config,
        requested_samples=step_samples,
        seq_length=seq_length,
    )
    micro_batch_size = int(batch_plan["micro_batch_size"])

    # Stage 0 sources the embedding table for the sensitivity boundary and the
    # per-family masks. Each round re-sources it and embeds only its own rows,
    # so one round of layer-0 inputs is resident, not the whole adaptive draw.
    calib_data = calib_data[:max_samples]
    is_qwen4_exp = is_qwen4_exp_model_type(_stream_source_model_type(config))
    if is_qwen4_exp:
        # Must precede stage 0: the sanitize-plan discovery inside
        # _streamed_embed_weight needs mlx_vlm.models.qwen4_exp resolvable.
        # The mmap PLE configure happens inside _iter_streamed_layer_blocks,
        # AFTER the pre-load patches that could re-install the module.
        _qwen4_exp_apply_compat_patch()

    is_hy_v4 = _is_hy_v4_config(config)

    def embed_rows(weight, lo: int, hi: int):
        """Layer-0 inputs for draw rows [lo, hi)."""
        rows = _streamed_embed(weight, calib_data[lo:hi], config)
        if is_qwen4_exp:
            rows, _, _ = _streamed_qwen4_exp_state(config, calib_data[lo:hi], rows)
        elif is_glm5_next:
            rows, _ = _streamed_glm5_next_state(config, rows)
        elif is_hy_v4:
            rows, _, _ = _streamed_hy_v4_state(config, calib_data[lo:hi], rows)
        mx.eval(rows)
        return rows

    embed_weight = _streamed_embed_weight(source, config)
    # One row, only to derive the per-family masks and state below.
    embedded = _streamed_embed(embed_weight, calib_data[:1], config)
    mx.eval(embedded)
    sens_state = None
    if measure_sensitivity:
        # Build the sensitivity boundary while the embedding table is still
        # resident, so the fused sweep costs no extra stage-0 read.
        sens_state = _streamed_sensitivity_state(
            tokenizer,
            embed_weight,
            config,
            calib_dataset=sensitivity_calib_dataset,
            num_samples=sensitivity_num_samples,
            seq_length=sensitivity_seq_length,
            calib_seed=sensitivity_calib_seed,
        )
        if sens_state is None:
            logger.warning(
                "oQe imatrix streaming: sensitivity calibration draw failed, "
                "the sweep will return an empty sensitivity map"
            )
    del embed_weight
    mx.clear_cache()

    if is_qwen4_exp:
        # Build the per-layer mask schedule from config.layer_types. embed_rows
        # applies the hc tile per round (slicing commutes with the tile), and the
        # forward state is sliced per micro-batch below, like the resident
        # collector's per-batch _prepare_layer_inputs call.
        _, q4_layer_masks, q4_position_ids = _streamed_qwen4_exp_state(
            config, calib_data, embedded
        )
        mask = None
        position_ids = None
    elif is_glm5_next:
        _, glm5_attention_mask = _streamed_glm5_next_state(config, embedded)
        mask = glm5_attention_mask
        position_ids = {"kind": _GLM5_NEXT_LAYER_STATE_KIND}
    elif is_hy_v4:
        # Masks from one row serve every micro-batch; the Engram n-grams are
        # sliced per micro-batch below.
        _, hy_layer_masks, hy_state = _streamed_hy_v4_state(
            config, calib_data, embedded
        )
        mask = None
        position_ids = None
    elif _stream_source_model_type(config) == "flint":
        mask = None
        position_ids = {"kind": _FLINT_LAYER_STATE_KIND}
    else:
        # One causal mask serves every attention layer and micro-batch. Position
        # ids keep one row per sample, sliced per micro-batch below.
        _, layer_masks, position_ids = _prepare_layer_inputs(
            _StreamingNoModel(),
            [None],
            calib_data,
            embedded[:1],
            noncausal=_noncausal_attention(config),
        )
        mask = layer_masks[0]

    del embedded

    text_config = config.get("text_config") or {}
    total_layers = int(
        text_config.get("num_hidden_layers") or config.get("num_hidden_layers") or 0
    )

    collector = OQImatrixCollector(
        skip=config.get("_oq_imatrix_capture_skip", frozenset())
    )
    installed = 0
    switch_capture_modules = 0
    capture_module_classes: dict[str, int] = {}
    micro_batches = 0
    processed_samples = 0
    round_index = 0
    rounds: list[dict[str, Any]] = []
    require_expert_counts = False
    coverage = _imatrix_expert_coverage_stats(collector.entries)
    coverage_sufficient = False
    collection_sufficient = False

    logger.info(
        "oQe imatrix streaming: adaptive max=%d, step=%d, micro-batch=%d "
        "(available=%s, capture budget=%s)",
        max_samples,
        step_samples,
        micro_batch_size,
        _format_size(int(batch_plan["live_available_bytes"])),
        _format_size(int(batch_plan["capture_budget_bytes"])),
    )

    while processed_samples < max_samples:
        round_start = processed_samples
        round_stop = min(round_start + step_samples, max_samples)
        ranges = _stream_round_micro_ranges(round_start, round_stop, micro_batch_size)
        round_weight = _streamed_embed_weight(source, config)
        working = [embed_rows(round_weight, lo, hi) for lo, hi in ranges]
        del round_weight
        mx.clear_cache()
        if is_qwen4_exp:
            slot_states = [
                _streamed_qwen4_exp_slot_state(calib_data, q4_position_ids, lo, hi)
                for lo, hi in ranges
            ]
        elif is_hy_v4:
            slot_states = [_hy_v4_slot_state(hy_state, lo, hi) for lo, hi in ranges]
        elif isinstance(position_ids, mx.array):
            slot_states = [position_ids[lo:hi] for lo, hi in ranges]
        else:
            slot_states = None

        first_streamed_layer = round_index == 0
        for layer_idx, block, _is_moe in _iter_streamed_layer_blocks(
            source, config, trust_remote_code=trust_remote_code
        ):
            prefix = f"{_STREAM_TEXT_LAYER_PREFIX}{layer_idx}."
            layer_installed = collector.install(block, name_prefix=prefix)
            if round_index == 0:
                installed += layer_installed
            if first_streamed_layer:
                # Fail on the first layer, not after a full sweep: if the
                # capture predicate matches nothing on a real decoder block
                # the source layout is wrong and every layer would install
                # zero, so the imatrix would come back empty after streaming
                # the whole model for nothing.
                first_streamed_layer = False
                if layer_installed == 0:
                    collector.restore(block)
                    raise RuntimeError(
                        f"streamed layer {layer_idx}: collector installed 0 "
                        f"capture modules on {type(block).__name__}; the source "
                        "layout does not match the capture predicate. Refusing "
                        f"to sweep all {total_layers} layers for an empty imatrix"
                    )
            if is_qwen4_exp:
                layer_mask = q4_layer_masks[layer_idx]
            elif is_hy_v4:
                layer_mask = hy_layer_masks[layer_idx]
            elif is_glm5_next:
                layer_mask = None if bool(getattr(block, "is_linear", False)) else mask
            elif _is_recurrent_layer(block):
                # Gated delta nets read a mask as a padding mask.
                layer_mask = None
            else:
                layer_mask = mask
            try:
                for slot in range(len(working)):
                    out, _ = _forward_layer_result(
                        block,
                        working[slot],
                        layer_mask,
                        slot_states[slot] if slot_states is not None else position_ids,
                        layer_idx=layer_idx,
                    )
                    if out is None:
                        # The resident collector skips a dead layer forward;
                        # here it would mean a sourcing bug feeding silently
                        # corrupt statistics downstream, so abort instead.
                        raise RuntimeError(
                            f"streamed layer {layer_idx} forward returned no "
                            f"output for {type(block).__name__}: every "
                            "signature in the (inputs, mask, None, "
                            "position_ids) family failed; refusing to "
                            "continue with a partial imatrix"
                        )
                    mx.eval(out)
                    working[slot] = out
            finally:
                collector.restore(block)
            if sens_state is not None and round_index == 0:
                # One weight load serves both passes: with the capture
                # wrappers off the block is pristine again, so the qdq
                # sensitivity forwards ride the same residency. Sensitivity
                # is a single pass; escalation rounds skip it.
                _streamed_sensitivity_layer(
                    sens_state, layer_idx, block, config, sensitivity_oq_level
                )
            # The generator owns the other reference and releases it when
            # resumed, before sourcing the next layer.
            del block
            mx.synchronize()
            mx.clear_cache()
            active = mx.get_active_memory()
            logger.info(
                "oQe imatrix streaming: round %d layer %d/%d done "
                "(active %.1f GB, peak %.1f GB, cache %.1f GB)",
                round_index + 1,
                layer_idx + 1,
                total_layers,
                active / 1e9,
                mx.get_peak_memory() / 1e9,
                mx.get_cache_memory() / 1e9,
            )
            if active > _OQE_STREAM_ACTIVE_LIMIT_BYTES:
                raise RuntimeError(
                    f"streamed layer {layer_idx}: active memory "
                    f"{active / 1e9:.1f} GB exceeds the "
                    f"{_OQE_STREAM_ACTIVE_LIMIT_BYTES / 1e9:.0f} GB "
                    "streaming budget after release; aborting before the "
                    "leak compounds across layers"
                )
            layer_frac = (layer_idx + 1) / total_layers if total_layers else 1.0
            round_span = round_stop - round_start
            frac = (round_start + round_span * layer_frac) / max(max_samples, 1)
            pct = progress_start + min(max(frac, 0.0), 1.0) * (
                progress_end - progress_start
            )
            _emit_progress(
                progress_callback,
                "imatrix",
                pct,
                f"oQe imatrix streaming round {round_index + 1}: "
                f"layer {layer_idx + 1}/{total_layers or '?'}",
                {
                    "round": round_index + 1,
                    "layer": layer_idx,
                    "processed_samples": processed_samples,
                    "round_samples": round_span,
                    "max_samples": max_samples,
                    "micro_batch_size": micro_batch_size,
                    "active_memory_bytes": int(active),
                },
            )

        if is_glm5_next or is_hy_v4 or _stream_source_model_type(config) == "flint":
            head_entries = _collect_streamed_untied_lm_head(
                source, config, collector, working
            )
            if round_index == 0:
                installed += head_entries

        if collect_mtp:
            if is_glm5_next:
                collect_head = _collect_streamed_glm5_next_mtp
            elif _is_qwen3_5_stream(config):
                collect_head = _collect_streamed_qwen3_5_mtp
            else:
                collect_head = _collect_streamed_qwen4_mtp
            head_installed = collect_head(
                source, config, collector, calib_data, working, ranges
            )
            if round_index == 0:
                installed += head_installed

        if round_index == 0:
            # Counter snapshot after the first full sweep. Later rounds
            # re-install on freshly sourced blocks, which would double the
            # collector's per-class tallies.
            capture_module_classes = dict(collector.capture_module_classes)
            switch_capture_modules = int(collector.switch_capture_modules)
            require_expert_counts = _imatrix_requires_expert_counts(
                config, switch_capture_modules
            )
            if installed == 0:
                return {}, {
                    "dataset": calib_dataset,
                    "installed_modules": 0,
                    "processed_samples": 0,
                }
            if sens_state is not None:
                # Only the scores are needed past round 0; drop the float
                # boundary so escalation rounds do not carry it.
                sens_state["inputs"] = None

        del working, slot_states
        mx.clear_cache()

        processed_samples = round_stop
        micro_batches += len(ranges)
        round_index += 1
        coverage = _imatrix_expert_coverage_stats(collector.entries)
        coverage_sufficient = _imatrix_expert_coverage_sufficient(
            coverage, require_expert_counts=require_expert_counts
        )
        collection_sufficient = (
            processed_samples >= int(num_samples) and coverage_sufficient
        )
        rounds.append(
            {
                "processed_samples": processed_samples,
                "coverage_sufficient": coverage_sufficient,
                "collection_sufficient": collection_sufficient,
                "coverage": coverage,
            }
        )
        logger.info(
            "oQe imatrix streaming: round %d done, %d/%d samples, "
            "zero experts=%d, p05=%.1f, sufficient=%s",
            round_index,
            processed_samples,
            max_samples,
            int(coverage.get("zero_count_experts", 0)),
            float(coverage.get("p05_count", 0.0)),
            collection_sufficient,
        )
        if collection_sufficient:
            break

    if require_expert_counts and not coverage.get("has_expert_counts", False):
        logger.warning(
            "oQe imatrix streaming: model config expects routed experts, "
            "but no expert activation counts were captured"
        )

    metadata = {
        "dataset": calib_dataset,
        "requested_samples": int(num_samples),
        "seq_length": int(seq_length),
        "adaptive": True,
        "adaptive_step_samples": step_samples,
        "adaptive_max_samples": max_samples,
        "available_samples": available_samples,
        "micro_batch_size": micro_batch_size,
        "micro_batches": micro_batches,
        "batch_plan": batch_plan,
        "processed_samples": processed_samples,
        "installed_modules": installed,
        "capture_module_classes": dict(sorted(capture_module_classes.items())),
        "switch_capture_modules": switch_capture_modules,
        "requires_expert_counts": require_expert_counts,
        "coverage_sufficient": coverage_sufficient,
        "collection_sufficient": collection_sufficient,
        "coverage": coverage,
        "rounds": rounds,
        "load_kind": "streaming",
    }
    if measure_sensitivity:
        scores = sens_state["scores"] if sens_state is not None else {}
        _log_streamed_sensitivity(sensitivity_oq_level, scores)
        metadata["sensitivity_map"] = scores
    return _oq_imatrix_entries(collector.entries, config), metadata


_OQE_REFINE_SEQ_LENGTH = 512
_OQE_REFINE_EXPERT_BYTES = 4 << 30
# Quantizing an expert range keeps about this many float32 copies of its weights
# alive (input, rotation, error, error @ H, ...); down projections have few
# inputs and many outputs, so their ranges must count the weights too.
_OQE_REFINE_WEIGHT_COPIES = 10
# Model types whose calibration walk runs outside the generic layer path.
# V4.1 never reaches this path: its exporter refines its routed experts itself.
_OQE_REFINE_UNSUPPORTED_TYPES = frozenset({"deepseek_v41", "muse_spark"})


class _OQGramCollector(OQImatrixCollector):
    """Collect input Gram matrices X^T X for oQe code refinement.

    Routed expert inputs keep their rows; per-expert Grams are built in chunks.
    Modules called on the same input array (q/k/v, gate/up) share one entry.
    """

    def __init__(self):
        super().__init__()
        self.grams: dict[str, mx.array] = {}
        self.switch_rows: dict[str, list[tuple[mx.array, np.ndarray, np.ndarray]]] = {}
        self.aliases: dict[str, str] = {}
        self._readers: dict[tuple[int, ...], tuple[tuple, str]] = {}

    def begin_forward(self) -> None:
        self._readers = {}

    def _first_reader(self, name: str, *arrays) -> bool:
        key = tuple(id(a) for a in arrays)
        seen = self._readers.get(key)
        if seen is None:
            # Holding the arrays keeps their ids from being reused this forward.
            self._readers[key] = (arrays, name)
            return True
        if seen[1] != name:
            self.aliases[name] = seen[1]
        return False

    def collect_dense(self, name: str, module, x) -> None:
        try:
            in_dim = self._module_in_dim(module)
            if int(x.shape[-1]) != in_dim or not self._first_reader(name, x):
                return
            rows = x.reshape(-1, in_dim).astype(mx.float32)
            gram = rows.T @ rows
            if name in self.grams:
                gram = gram + self.grams[name]
            mx.eval(gram)
            self.grams[name] = gram
        except Exception as e:
            logger.debug("oQe refine dense capture skipped for %s: %s", name, e)

    def collect_multi(self, name: str, module, x, *, transpose: bool = True) -> None:
        return None

    def collect_switch(self, name: str, module, x, indices) -> None:
        try:
            in_dim = int(getattr(module, "input_dims", module.weight.shape[-1]))
            if int(x.shape[-1]) != in_dim or not self._first_reader(name, x, indices):
                return
            mx.eval(x, indices)
            rows = x.reshape(-1, in_dim).astype(mx.bfloat16)
            idx = np.asarray(indices).astype(np.int64)
            idx_2d = (
                idx.reshape(-1, idx.shape[-1]) if idx.ndim > 1 else idx.reshape(-1, 1)
            )
            if rows.shape[0] == idx_2d.shape[0]:
                row_ids = np.repeat(np.arange(idx_2d.shape[0]), idx_2d.shape[1])
            elif rows.shape[0] == idx_2d.size:
                row_ids = np.arange(idx_2d.size)
            else:
                return
            mx.eval(rows)
            self.switch_rows.setdefault(name, []).append(
                (rows, row_ids, idx_2d.reshape(-1))
            )
        except Exception as e:
            logger.debug("oQe refine switch capture skipped for %s: %s", name, e)

    def _merged_rows(self, name: str):
        parts = self.switch_rows[name]
        if len(parts) > 1:
            offsets = np.cumsum([0] + [int(p[0].shape[0]) for p in parts])
            merged = (
                mx.concatenate([p[0] for p in parts], axis=0),
                np.concatenate([p[1] + off for p, off in zip(parts, offsets)]),
                np.concatenate([p[2] for p in parts]),
            )
            mx.eval(merged[0])
            parts = self.switch_rows[name] = [merged]
        return parts[0]

    def expert_ranges(self, name: str, n_experts: int, in_dim: int, out_dim: int):
        """Expert ranges whose Grams, gathered rows and weight copies fit the budget."""
        counts = np.bincount(self._merged_rows(name)[2], minlength=n_experts)
        first, used = 0, 0
        for e in range(n_experts):
            rows = in_dim + int(counts[e]) + _OQE_REFINE_WEIGHT_COPIES * out_dim
            cost = rows * in_dim * 4
            if e > first and used + cost > _OQE_REFINE_EXPERT_BYTES:
                yield first, e
                first, used = e, 0
            used += cost
        yield first, n_experts

    def owner(self, name: str) -> str:
        owner = self.aliases.get(name, name)
        if owner not in self.switch_rows:
            raise RuntimeError(f"oQe: no calibration input for {name}")
        return owner

    def switch_gram(self, name: str, first: int, stop: int):
        rows, row_ids, experts = self._merged_rows(name)
        keep = (experts >= first) & (experts < stop)
        row_ids, experts = row_ids[keep], experts[keep] - first
        order = np.argsort(experts, kind="stable")
        counts = np.bincount(experts, minlength=stop - first)
        ends = np.cumsum(counts)
        segments = mx.array(np.stack([ends - counts, ends], axis=1).astype(np.uint32))
        picked = rows[mx.array(row_ids[order].astype(np.int32))].astype(mx.float32)
        gram = mx.segmented_mm(picked.T, picked, segments)
        mx.eval(gram)
        return gram


class _OQRefineWriter:
    """Read affine tensors from the output shards and write refined ones back.

    A shard is rewritten after the last layer that owns a refinable tensor in it.
    With ``quant_fmt``/``reader`` a shard's quant-format tensors refine too.
    """

    def __init__(
        self,
        output: Path,
        weight_map: dict[str, str],
        quantization: dict,
        skip: frozenset = frozenset(),
        *,
        quant_fmt=None,
        reader=None,
    ):
        self.output = output
        self.weight_map = weight_map
        self.quantization = quantization
        # Layers left as written: a quant format's (their mode is never affine,
        # _open_oq_run refuses MLX's modes, but the writer names them).
        self.skip = skip
        self.quant_fmt = quant_fmt
        self.reader = quant_fmt if reader is None else reader
        self.pending: dict[str, dict[str, mx.array]] = {}
        self.last_layer: dict[str, int] = {}
        self._read_name: str | None = None
        self._read_tensors: dict[str, mx.array] = {}
        for key, shard in weight_map.items():
            base = key.rsplit(".", 1)[0]
            if self.is_format(base):
                if not any(key == f"{base}.{part}" for part in self._parts()):
                    continue
            elif not key.endswith(".scales") or self.spec(base) is None:
                continue
            layer = _extract_layer_index(base)
            layer = layer if layer >= 0 else sys.maxsize
            self.last_layer[shard] = max(self.last_layer.get(shard, -1), layer)

    def _parts(self) -> tuple[str, ...]:
        if self.quant_fmt is None:
            return ()
        from . import formats

        return formats.all_tensor_names(self.quant_fmt)

    def is_format(self, base: str) -> bool:
        if self.quant_fmt is None or base in self.skip:
            return False
        entry = self.quantization.get(base)
        if not isinstance(entry, dict) or entry.get("mode") != self.quant_fmt.mode:
            return False
        return all(f"{base}.{part}" in self.weight_map for part in self._parts())

    def spec(self, base: str) -> tuple[int, int] | None:
        if base in self.skip:
            return None
        if self.is_format(base):
            entry = self.quantization[base]
            return int(entry["bits"]), int(entry["group_size"])
        for part in ("weight", "biases"):
            if f"{base}.{part}" not in self.weight_map:
                return None
        entry = self.quantization.get(base)
        cfg = entry if isinstance(entry, dict) else self.quantization
        if cfg.get("mode", "affine") != "affine":
            return None
        return int(cfg["bits"]), int(cfg["group_size"])

    def read(self, base: str):
        shard = self.weight_map[f"{base}.weight"]
        if self._read_name != shard:
            self._read_tensors = mx.load(str(self.output / shard))
            self._read_name = shard
        parts = ("weight", "scales", "biases")
        return tuple(self._read_tensors[f"{base}.{part}"] for part in parts)

    def read_format(self, base: str) -> dict[str, mx.array]:
        shard = self.weight_map[f"{base}.{self.quant_fmt.codes_name}"]
        if self._read_name != shard:
            self._read_tensors = mx.load(str(self.output / shard))
            self._read_name = shard
        return {part: self._read_tensors[f"{base}.{part}"] for part in self._parts()}

    def write(self, base: str, packed) -> None:
        if isinstance(packed, dict):
            shard = self.weight_map[f"{base}.{self.quant_fmt.codes_name}"]
            pending = self.pending.setdefault(shard, {})
            for part, tensor in packed.items():
                pending[f"{base}.{part}"] = tensor
            return
        shard = self.weight_map[f"{base}.weight"]
        self.pending.setdefault(shard, {})[f"{base}.weight"] = packed

    def process(self, collector, modules: dict, stats: dict) -> None:
        _refine_captured(collector, modules, self, stats)

    def layer_done(self, layer_idx: int) -> None:
        for shard, last in list(self.last_layer.items()):
            if last <= layer_idx:
                self._flush(shard)

    def finish(self) -> None:
        for shard in list(self.last_layer):
            self._flush(shard)

    def _flush(self, shard: str) -> None:
        self.last_layer.pop(shard, None)
        pending = self.pending.pop(shard, None)
        if not pending:
            return
        if self._read_name == shard:
            self._read_name, self._read_tensors = None, {}
        path = self.output / shard
        tensors = mx.load(str(path))
        tensors.update(pending)
        # Read every tensor before the file is replaced under the lazy loads.
        mx.eval(list(tensors.values()))
        tmp = path.with_name(f".refine-{shard}")
        mx.save_safetensors(str(tmp), tensors, metadata={"format": "mlx"})
        os.replace(tmp, path)
        del tensors, pending
        mx.clear_cache()


def _format_supports_refinement(quant_fmt) -> bool:
    """Whether a quant format takes part in oQe's #5292 code refinement."""
    from . import formats

    if quant_fmt is None:
        return False
    refine = getattr(quant_fmt, "refine", None)
    return (
        callable(refine)
        and refine is not formats.QuantFormat.refine
        and getattr(refine, "__func__", None) is not formats.QuantFormat.refine
    )


def _format_hessian_error(reader, w, tensors, hessian, bits, group_size) -> float:
    """The shrunk-Gram objective of decoded ``tensors`` against ``w``.

    Decodes whole matrices only (a plugin's side tensors may not slice along
    rows): 3-D stacks are chunked on the expert axis, 2-D matrices on rows.
    A format whose weights are in a rotated basis is inverted first: ``w``
    and ``hessian`` are in the source's plain basis."""
    from . import formats
    from .formats import transforms

    class _DecodeProxy(dict):
        pass

    proxy = _DecodeProxy(tensors)
    proxy.fmt = reader
    proxy.mode = getattr(reader, "mode", None)
    proxy.bits = bits
    proxy.group_size = group_size
    proxy.input_dims = int(w.shape[-1])
    proxy.output_dims = int(w.shape[-2])
    bound = formats.input_transform(proxy, refuse=False)

    def plain(value):
        if bound is None:
            return value.astype(mx.float32)
        return transforms.inverse_weight(value, *bound).astype(mx.float32)

    wf = w.astype(mx.float32)
    if wf.ndim == 2 and hessian.ndim == 3:
        hessian = hessian[0]
    if wf.ndim == 3:
        shared = set(getattr(reader, "shared_tensors", ()))
        e, n, k = wf.shape
        chunk = max(1, _OQE_REFINE_CHUNK_ELEMS // (2 * n * k))
        total = 0.0
        for e0 in range(0, e, chunk):
            e1 = min(e, e0 + chunk)
            part = plain(
                reader.decode(
                    {
                        name: tensor if name in shared else tensor[e0:e1]
                        for name, tensor in tensors.items()
                    },
                    bits,
                    group_size,
                )
            )
            diff = part - wf[e0:e1]
            grams = hessian[e0:e1] if hessian.ndim == 3 else hessian
            total += float(mx.sum((diff @ grams) * diff))
            del diff, part
            mx.clear_cache()
        return total
    k = int(wf.shape[-1])
    decoded = plain(reader.decode(tensors, bits, group_size))
    rows = max(1, _OQE_REFINE_CHUNK_ELEMS // k)
    total = 0.0
    for r0 in range(0, wf.shape[0], rows):
        r1 = min(wf.shape[0], r0 + rows)
        diff = decoded[r0:r1] - wf[r0:r1]
        total += float(mx.sum((diff @ hessian) * diff))
        del diff
    return total


def _refine_format_tensors(fmt, reader, name, w, tensors, hessian, bits, group_size):
    """A format's refine(...) for one tensor, validated fail-closed.

    Returns (refined, before, after) when the answer fits the reader's layout
    and does not raise the shrunk-Gram objective, else None (the encoded
    tensors stand)."""
    n, k = int(w.shape[-2]), int(w.shape[-1])
    layout = reader.layout(k, n, bits, group_size)
    if layout is None:
        return None
    experts = int(w.shape[0]) if w.ndim == 3 else None
    if w.ndim == 2 and hessian.ndim == 3:
        hessian = hessian[0]
    refined = fmt.refine(
        w,
        {part: mx.array(tensor) for part, tensor in tensors.items()},
        hessian,
        bits,
        group_size,
    )
    if refined is None:
        return None
    if not isinstance(refined, dict) or any(
        not isinstance(tensor, mx.array) for tensor in refined.values()
    ):
        raise TypeError(f"refine({name}) must return a dict of arrays or None")
    if set(refined) != set(layout):
        raise ValueError(
            f"refine({name}) returned {sorted(refined)}, not its layout's "
            f"{sorted(layout)}"
        )
    shared = set(getattr(reader, "shared_tensors", ()))
    for part, (shape, dtype) in layout.items():
        want = tuple(shape) if part in shared or experts is None else (experts, *shape)
        got = refined[part]
        dtype_ok = (
            got.dtype == dtype
            if dtype is not None
            else (
                got.dtype == tensors[part].dtype
                and mx.issubdtype(got.dtype, mx.floating)
            )
        )
        if tuple(got.shape) != want or not dtype_ok:
            expected = dtype if dtype is not None else tensors[part].dtype
            raise ValueError(
                f"refine({name}).{part} is {got.shape} {got.dtype}, not "
                f"{want} {expected}"
            )
    mx.eval(*refined.values())
    before = _format_hessian_error(reader, w, tensors, hessian, bits, group_size)
    after = _format_hessian_error(reader, w, refined, hessian, bits, group_size)
    if not (math.isfinite(before) and math.isfinite(after) and after <= before):
        logger.warning(
            "oQe refine: %s kept its format encoding (objective %s -> %s)",
            name,
            before,
            after,
        )
        return None
    return refined, before, after


def _load_oqe_refine_calibration(tokenizer, num_samples: int, seq_length: int):
    """The oQe base draw plus German, French, Spanish and extra code samples.

    Without European text, the learned channel correlations fail on those languages.
    """
    calib = _load_calibration_data(
        tokenizer,
        dataset=_OQE_CALIB_DATASET,
        num_samples=num_samples,
        seq_length=seq_length,
    )
    path = Path(__file__).parent / "oqe_refine_calibration_data.json"
    if not path.exists():
        raise FileNotFoundError(f"oQe refinement calibration data not found: {path}")
    if calib is None:
        return None
    extra = json.loads(path.read_text(encoding="utf-8"))
    base_data = json.loads(
        (Path(__file__).parent / "oqe_calibration_data.json").read_text(
            encoding="utf-8"
        )
    )
    n = _OQE_REFINE_EXTRA_SAMPLES
    rows = [calib]
    for lang in ("de", "fr", "es"):
        rows.append(_token_rows(tokenizer, extra[lang], seq_length)[:n])
    chunks = _token_rows(tokenizer, base_data["code"], seq_length)
    if chunks.shape[0] > 0:
        pick = mx.random.permutation(chunks.shape[0], key=mx.random.key(1))[:n]
        rows.append(chunks[pick])
    out = mx.concatenate([r.astype(calib.dtype) for r in rows], axis=0)
    logger.info(f"oQe refine calibration: {out.shape[0]} samples x {seq_length} tokens")
    return out


def _token_rows(tokenizer, texts, seq_length: int):
    ids = [i for text in texts for i in _encoded_ids(tokenizer, text)]
    usable = (len(ids) // seq_length) * seq_length
    return mx.array(ids[:usable], dtype=mx.int32).reshape(-1, seq_length)


def _refine_switch_codes(collector, owner, targets, writer):
    """Refine every target of one routed expert stack, per expert chunk.

    Affine targets re-pick their packed codes; format targets call their
    format's refine on the chunk; a mixed owner shares the chunk's hessian."""
    n_exp, in_dim = int(targets[0][1].shape[0]), int(targets[0][1].shape[-1])
    out_dim = int(targets[0][1].shape[-2])
    shared = set(getattr(writer.reader, "shared_tensors", ()))
    outputs = []
    for target in targets:
        if target[2] == "format":
            outputs.append({part: [] for part in target[3]})
        else:
            outputs.append([])
    sums = [[0.0, 0.0] for _ in targets]
    changed = [False] * len(targets)
    for first, stop in collector.expert_ranges(owner, n_exp, in_dim, out_dim):
        hessian = _shrunk_gram(collector.switch_gram(owner, first, stop))
        for i, (name, weight, kind, payload, bits, gs) in enumerate(targets):
            if kind == "affine":
                packed, scales, biases = payload
                result = _refine_affine_codes(
                    weight[first:stop],
                    packed[first:stop],
                    scales[first:stop],
                    biases[first:stop],
                    hessian,
                    bits,
                    gs,
                )
                if result is None:
                    outputs[i].append(packed[first:stop])
                    continue
                outputs[i].append(result[0])
            else:
                sub = {
                    part: tensor if part in shared else tensor[first:stop]
                    for part, tensor in payload.items()
                }
                result = _refine_format_tensors(
                    writer.quant_fmt,
                    writer.reader,
                    name,
                    weight[first:stop],
                    sub,
                    hessian,
                    bits,
                    gs,
                )
                if result is None:
                    for part, tensor in sub.items():
                        outputs[i][part].append(tensor)
                    continue
                for part, tensor in result[0].items():
                    outputs[i][part].append(tensor)
            sums[i][0] += result[1]
            sums[i][1] += result[2]
            changed[i] = True
        del hessian
        mx.clear_cache()
    results = []
    for i, (name, _weight, kind, _payload, _bits, _gs) in enumerate(targets):
        before, after = sums[i]
        if not changed[i]:
            results.append(None)
        elif kind == "affine":
            results.append((mx.concatenate(outputs[i], axis=0), before, after))
        else:
            joined = {}
            for part, chunks in outputs[i].items():
                if part in shared:
                    for chunk in chunks[1:]:
                        if (
                            chunk.dtype != chunks[0].dtype
                            or not mx.array_equal(chunk, chunks[0]).item()
                        ):
                            raise ValueError(
                                f"refine({name}) returned inconsistent shared tensor "
                                f"{part!r} across expert chunks"
                            )
                    joined[part] = chunks[0]
                else:
                    joined[part] = mx.concatenate(chunks, axis=0)
            results.append((joined, before, after))
    return results


def _refine_captured(collector, modules: dict, writer, stats: dict) -> None:
    groups: dict[str, list] = {}
    is_format = getattr(writer, "is_format", None)
    for name, module in modules.items():
        spec = writer.spec(name)
        weight = getattr(module, "weight", None)
        if spec is None or weight is None:
            continue
        if weight.dtype not in (mx.bfloat16, mx.float16, mx.float32):
            stats["quantized"] += 1
            continue
        if is_format is not None and is_format(name):
            ok = writer.quant_fmt.can_refine(
                int(weight.shape[-1]), int(weight.shape[-2]), spec[0], spec[1]
            )
            if type(ok) is not bool:
                raise TypeError(
                    f"{type(writer.quant_fmt).__name__}.can_refine returned "
                    f"{ok!r}, not a bool"
                )
            if not ok:
                continue
            tensors = writer.read_format(name)
            owner = collector.aliases.get(name, name)
            groups.setdefault(owner, []).append(
                (name, weight, "format", tensors, *spec)
            )
            continue
        packed, scales, biases = writer.read(name)
        if tuple(packed.shape[:-1]) != tuple(weight.shape[:-1]):
            continue
        if int(packed.shape[-1]) * 32 // spec[0] != int(weight.shape[-1]):
            continue
        owner = collector.aliases.get(name, name)
        groups.setdefault(owner, []).append(
            (name, weight, "affine", (packed, scales, biases), *spec)
        )
    for owner in list(groups):
        targets = groups.pop(owner)
        if owner in collector.grams:
            hessian = _shrunk_gram(collector.grams.pop(owner))
            results = []
            for name, w, kind, payload, bits, gs in targets:
                if kind == "affine":
                    results.append(_refine_affine_codes(w, *payload, hessian, bits, gs))
                else:
                    results.append(
                        _refine_format_tensors(
                            writer.quant_fmt,
                            writer.reader,
                            name,
                            w,
                            payload,
                            hessian,
                            bits,
                            gs,
                        )
                    )
            del hessian
        elif owner in collector.switch_rows:
            results = _refine_switch_codes(collector, owner, targets, writer)
            collector.switch_rows.pop(owner)
        else:
            continue
        for target, result in zip(targets, results):
            if result is None:
                if target[2] == "format":
                    stats["format_kept"] += 1
                else:
                    stats["kept"] += 1
                continue
            writer.write(target[0], result[0])
            if target[2] == "format":
                stats["format_tensors"] += 1
                stats["format_before"] += result[1]
                stats["format_after"] += result[2]
            else:
                stats["tensors"] += 1
                stats["before"] += result[1]
                stats["after"] += result[2]
        del targets, results
        mx.clear_cache()


def _float_experts(module, first: int, stop: int) -> mx.array:
    if "scales" not in module:
        return module.weight[first:stop].astype(mx.float32)
    biases = module.get("biases")
    return mx.dequantize(
        module.weight[first:stop],
        module.scales[first:stop],
        None if biases is None else biases[first:stop],
        group_size=module.group_size,
        bits=module.bits,
        mode=module.mode,
    ).astype(mx.float32)


def _refine_expert_grams(output, weight_map, quantization, names, grams, progress):
    expert_map = {k: v for k, v in weight_map.items() if k.rsplit(".", 1)[0] in names}
    writer = _OQRefineWriter(Path(output), expert_map, quantization)
    layer_count = len({_extract_layer_index(name) for name in names})
    stats = {"tensors": 0, "kept": 0, "before": 0.0, "after": 0.0}
    for done, (layer, modules, collector) in enumerate(grams, start=1):
        for name, module in modules.items():
            if name not in names:
                continue
            owner = collector.owner(name)
            packed, scales, biases = writer.read(name)
            bits, group_size = writer.spec(name)
            n_exp, out_dim = int(packed.shape[0]), int(packed.shape[1])
            in_dim = int(packed.shape[2]) * 32 // bits
            parts, before, after, changed = [], 0.0, 0.0, False
            for first, stop in collector.expert_ranges(owner, n_exp, in_dim, out_dim):
                hessian = _shrunk_gram(collector.switch_gram(owner, first, stop))
                result = _refine_affine_codes(
                    _float_experts(module, first, stop),
                    packed[first:stop],
                    scales[first:stop],
                    biases[first:stop],
                    hessian,
                    bits,
                    group_size,
                )
                del hessian
                if result is None:
                    parts.append(packed[first:stop])
                else:
                    parts.append(result[0])
                    before, after, changed = before + result[1], after + result[2], True
                mx.clear_cache()
            if changed:
                writer.write(name, mx.concatenate(parts))
                stats["tensors"] += 1
                stats["before"] += before
                stats["after"] += after
            else:
                stats["kept"] += 1
        writer.layer_done(layer)
        if progress is not None:
            progress(done, layer_count)
        logger.info(
            "oQe expert refine: layer %d done (%d/%d)", layer, done, layer_count
        )
    writer.finish()
    gain = 1.0 - stats["after"] / stats["before"] if stats["before"] > 0 else 0.0
    logger.info(
        "oQe expert refine: %d tensors refined (%d kept), Hessian error -%.1f%%",
        stats["tensors"],
        stats["kept"],
        100.0 * gain,
    )
    return {"status": "done", **stats, "hessian_error_reduction": round(gain, 4)}


def _refine_head(model, layers, hidden_states, writer, stats) -> None:
    """Refine an untied lm_head applied right after the text model's final norm."""
    norm = getattr(_find_layer_model(model, layers), "norm", None)
    heads = [
        (path, module)
        for path, module in model.named_modules()
        if path.split(".")[-1] == "lm_head"
        and "mtp" not in path
        and writer.spec(path) is not None
    ]
    if norm is None or len(heads) != 1:
        return
    name, module = heads[0]
    weight = getattr(module, "weight", None)
    if weight is None or weight.ndim != 2:
        return
    collector = _OQGramCollector()
    for hidden in hidden_states:
        collector.begin_forward()
        collector.collect_dense(name, module, norm(hidden))
    _refine_captured(collector, {name: module}, writer, stats)


def _refine_slots(block, prefix, layer_idx, run_slots, writer, stats) -> None:
    collector = _OQGramCollector()
    collector.install(block, name_prefix=prefix)
    modules = dict(collector._prefixed_modules)
    try:
        complete = run_slots(collector)
    finally:
        collector.restore(block)
    if complete:
        writer.process(collector, modules, stats)
    else:
        logger.warning("oQe refine: layer %d forward failed, layer skipped", layer_idx)
        stats["skipped_layers"] += 1
    # Inputs of modules the writer left alone (e.g. quantized source experts)
    # stay in the collector; drop them with the layer.
    collector.switch_rows.clear()
    collector.grams.clear()
    del collector
    writer.layer_done(layer_idx)
    mx.synchronize()
    mx.clear_cache()


def _refine_oqe_resident(
    model_path, config, writer, stats, *, trust_remote_code, progress
):
    model, tokenizer = _calibration_model(
        model_path, config, trust_remote_code=trust_remote_code
    )
    calib = _load_calibration_data(
        tokenizer,
        dataset=_OQE_REFINE_CALIB_DATASET,
        num_samples=_OQE_REFINE_SAMPLES,
        seq_length=_OQE_REFINE_SEQ_LENGTH,
    )
    embed_fn, layers = _find_model_layers(model)
    if calib is None or embed_fn is None or layers is None:
        logger.warning("oQe refine: no calibration data or decoder layers, skipped")
        return
    paths = {id(module): path for path, module in model.named_modules()}
    plan = _oqe_calibration_batch_plan(
        config,
        requested_samples=int(calib.shape[0]),
        seq_length=int(calib.shape[1]),
        model_bytes=_calibration_resident_checkpoint_bytes(model_path, config),
    )
    micro = max(1, int(plan["micro_batch_size"]))
    noncausal = _noncausal_attention(config)
    slots = []
    for lo in range(0, int(calib.shape[0]), micro):
        batch = calib[lo : lo + micro]
        hidden, masks, state = _prepare_layer_inputs(
            model, layers, batch, embed_fn(batch), noncausal=noncausal
        )
        mx.eval(hidden)
        slots.append([hidden, masks, state])

    for layer_idx, block in enumerate(layers):

        def run_slots(collector, layer_idx=layer_idx, block=block):
            complete = True
            for slot in slots:
                collector.begin_forward()
                state = slot[2]
                prev = (
                    state.get("prev_topk_indices")
                    if isinstance(state, dict) and state.get("kind") == "glm_moe_dsa"
                    else None
                )
                mask = slot[1][layer_idx] if layer_idx < len(slot[1]) else None
                out, aux = _forward_layer_result(
                    block, slot[0], mask, state, layer_idx=layer_idx
                )
                # Same as the imatrix walk: a failed forward keeps its input.
                if out is None:
                    complete = False
                    continue
                _commit_layer_forward_aux(state, layer_idx, aux, fallback=prev)
                mx.eval(out)
                slot[0] = out
            return complete

        _refine_slots(
            block, f"{paths[id(block)]}.", layer_idx, run_slots, writer, stats
        )
        progress(layer_idx + 1, len(layers))

    # Dict states and hyper-connection streams build the head input differently.
    plain = not any(isinstance(s[2], dict) or s[0].ndim != 3 for s in slots)
    if plain and stats["skipped_layers"] == 0:
        _refine_head(model, layers, [s[0] for s in slots], writer, stats)
    del model, tokenizer


def _refine_oqe_streamed(source, config, writer, stats, *, trust_remote_code, progress):
    tokenizer = load_mlx_lm_tokenizer(
        Path(source), {"trust_remote_code": trust_remote_code}
    )
    calib = _load_calibration_data(
        tokenizer,
        dataset=_OQE_REFINE_CALIB_DATASET,
        num_samples=_OQE_REFINE_SAMPLES,
        seq_length=_OQE_REFINE_SEQ_LENGTH,
    )
    if calib is None:
        logger.warning("oQe refine: no calibration data, skipped")
        return
    model_type = _stream_source_model_type(config)
    is_qwen4_exp = is_qwen4_exp_model_type(model_type)
    is_glm5_next = model_type == "glm5_next"
    if is_qwen4_exp:
        _qwen4_exp_apply_compat_patch()
    embed_weight = _streamed_embed_weight(source, config)
    embedded = _streamed_embed(embed_weight, calib, config)
    del embed_weight
    mx.eval(embedded)
    q4_masks = q4_position_ids = None
    hy_masks = hy_state = None
    if is_qwen4_exp:
        embedded, q4_masks, q4_position_ids = _streamed_qwen4_exp_state(
            config, calib, embedded
        )
        mask = position_ids = None
    elif _is_hy_v4_config(config):
        embedded, hy_masks, hy_state = _streamed_hy_v4_state(config, calib, embedded)
        mask = position_ids = None
    elif is_glm5_next:
        embedded, mask = _streamed_glm5_next_state(config, embedded)
        position_ids = {"kind": _GLM5_NEXT_LAYER_STATE_KIND}
    elif model_type == "flint":
        mask = None
        position_ids = {"kind": _FLINT_LAYER_STATE_KIND}
    else:
        _, masks, position_ids = _prepare_layer_inputs(
            _StreamingNoModel(),
            [None],
            calib[:1],
            embedded[:1],
            noncausal=_noncausal_attention(config),
        )
        mask = masks[0]
    mx.eval(embedded)
    plan = _oqe_calibration_batch_plan(
        config, requested_samples=int(calib.shape[0]), seq_length=int(calib.shape[1])
    )
    ranges = _stream_round_micro_ranges(
        0, int(calib.shape[0]), max(1, int(plan["micro_batch_size"]))
    )
    working = [embedded[lo:hi] for lo, hi in ranges]
    slot_states = None
    if is_qwen4_exp:
        slot_states = [
            _streamed_qwen4_exp_slot_state(calib, q4_position_ids, lo, hi)
            for lo, hi in ranges
        ]
    elif hy_state is not None:
        slot_states = [_hy_v4_slot_state(hy_state, lo, hi) for lo, hi in ranges]
    text_config = config.get("text_config") or config
    total_layers = int(text_config.get("num_hidden_layers") or 0)
    for layer_idx, block, _is_moe in _iter_streamed_layer_blocks(
        source, config, trust_remote_code=trust_remote_code
    ):
        if is_qwen4_exp:
            layer_mask = q4_masks[layer_idx]
        elif hy_masks is not None:
            layer_mask = hy_masks[layer_idx]
        elif is_glm5_next:
            layer_mask = None if bool(getattr(block, "is_linear", False)) else mask
        elif _is_recurrent_layer(block):
            # Gated delta nets read a mask as a padding mask.
            layer_mask = None
        else:
            layer_mask = mask

        def run_slots(
            collector, layer_idx=layer_idx, block=block, layer_mask=layer_mask
        ):
            complete = True
            for slot in range(len(working)):
                collector.begin_forward()
                out, _ = _forward_layer_result(
                    block,
                    working[slot],
                    layer_mask,
                    slot_states[slot] if slot_states is not None else position_ids,
                    layer_idx=layer_idx,
                )
                if out is None:
                    complete = False
                    continue
                mx.eval(out)
                working[slot] = out
            return complete

        _refine_slots(
            block,
            f"{_STREAM_TEXT_LAYER_PREFIX}{layer_idx}.",
            layer_idx,
            run_slots,
            writer,
            stats,
        )
        del block
        progress(layer_idx + 1, total_layers)


def _refine_oqe_output(
    source: Path,
    output: Path,
    config: dict,
    weight_map: dict[str, str],
    quantization: dict,
    *,
    streamed: bool,
    requires_proxy: bool,
    trust_remote_code: bool,
    progress_callback,
    skip: frozenset = frozenset(),
    quant_fmt=None,
    reader=None,
) -> dict | None:
    """Hessian code refinement of a finished oQe build, written in place.

    It needs the original weights: the resident model, or the streamed layer walk.
    Builds calibrated through a proxy have neither and keep the plain oQe codes.
    ``skip``: layers kept as written (a quant format's, see quantize_oq_streaming).
    """
    model_type = str(config.get("model_type", "")).replace("-", "_")
    unsupported = model_type in _OQE_REFINE_UNSUPPORTED_TYPES
    if unsupported or inkling2_layout.is_inkling2(config):
        logger.info("oQe refine: not available for model_type=%s, skipped", model_type)
        return {"status": "skipped", "reason": f"model_type {model_type}"}
    if requires_proxy and not streamed:
        logger.info(
            "oQe refine: the source does not fit in memory and this model type "
            "has no streamed calibration walk, skipped"
        )
        return {"status": "skipped", "reason": "calibrated through a proxy"}
    def progress(done: int, total: int) -> None:
        frac = done / max(total, 1)
        _emit_progress(
            progress_callback,
            "refine",
            90.0 + 2.0 * frac,
            f"oQe code refinement, layer {done}/{total}",
        )

    if model_type == "ernie5_5_moe":
        return ernie5_5_oq.refine_experts(
            source,
            output,
            weight_map,
            quantization,
            progress=progress,
        )
    writer = _OQRefineWriter(
        output, weight_map, quantization, skip, quant_fmt=quant_fmt, reader=reader
    )
    stats = {
        "tensors": 0,
        "kept": 0,
        "quantized": 0,
        "skipped_layers": 0,
        "before": 0.0,
        "after": 0.0,
        "format_tensors": 0,
        "format_kept": 0,
        "format_before": 0.0,
        "format_after": 0.0,
    }
    started = _time.monotonic()
    walk = _refine_oqe_streamed if streamed else _refine_oqe_resident
    walk(
        str(source),
        config,
        writer,
        stats,
        trust_remote_code=trust_remote_code,
        progress=progress,
    )
    writer.finish()
    mx.synchronize()
    mx.clear_cache()
    gain = 1.0 - stats["after"] / stats["before"] if stats["before"] > 0 else 0.0
    seconds = _time.monotonic() - started
    logger.info(
        "oQe refine: %d tensors refined (%d kept), Hessian error -%.1f%% in %.0fs",
        stats["tensors"],
        stats["kept"],
        100.0 * gain,
        seconds,
    )
    if stats["quantized"]:
        logger.warning(
            "oQe refine: %d modules with quantized source weights kept their rounding",
            stats["quantized"],
        )
    report = {
        "status": "done",
        "tensors": stats["tensors"],
        "kept": stats["kept"],
        "quantized_sources": stats["quantized"],
        "skipped_layers": stats["skipped_layers"],
        "hessian_error_reduction": round(gain, 4),
        "seconds": round(seconds, 1),
    }
    if stats["format_tensors"] or stats["format_kept"]:
        report["format_totals"] = {
            "refined": stats["format_tensors"],
            "kept": stats["format_kept"],
            "before": stats["format_before"],
            "after": stats["format_after"],
        }
    return report


def _plan_oqh_bits(
    shapes: dict[str, tuple],
    config: dict,
    oq_level,
    group_size: int,
    source_quant_info,
) -> dict[str, int]:
    """{path: bits} of the oQh targets within the bytes of their affine plan."""
    scheme = oqh_targets.scheme_for(config)
    planned = {}
    for path, shape in shapes.items():
        if not scheme.is_target(path, shape):
            continue
        bits, gs, mode = _get_predicate_bits(
            f"{path}.weight", config, oq_level, group_size
        )
        source = source_quant_info(f"{path}.weight")
        if source is not None and bits is not None and bits >= source["bits"]:
            continue
        if bits is not None and mode == "affine" and shape[-1] % gs == 0:
            planned[path] = {"bits": bits, "group_size": gs, "mode": mode}
    return oqh_targets.reinvest(
        shapes,
        planned,
        config.get("_oq_sensitivity_map") or {},
        scheme.group_size(oq_level),
    )


def _write_oqh_output(
    source: Path,
    output: Path,
    config: dict,
    weight_map: dict[str, str],
    quantization: dict,
    target_bits: dict[str, int],
    dtype,
    shard_index: int,
    *,
    group_size: int | None = None,
    streamed: bool,
    trust_remote_code: bool,
    progress_callback,
) -> dict:
    """The oQh tensors of a build, from the original weights and their input Grams.

    Walks the layers like _refine_oqe_output. The affine tensors it visits get the
    oQe refinement on the way. Returns the report with the shard count and the
    per-tensor config entries. Sources that need a calibration proxy are refused
    before the main pass.
    """
    writer = OqhWriter(
        _OQRefineWriter(output, weight_map, quantization),
        target_bits,
        dtype,
        shard_index,
        oqh_targets.scheme_for(config),
        group_size,
    )
    stats = {
        "tensors": 0,
        "kept": 0,
        "quantized": 0,
        "skipped_layers": 0,
        "before": 0.0,
        "after": 0.0,
    }
    started = _time.monotonic()

    def progress(done: int, total: int) -> None:
        frac = done / max(total, 1)
        _emit_progress(
            progress_callback,
            "oqh",
            70.0 + 22.0 * frac,
            f"oQh quantization, layer {done}/{total}",
        )

    if config.get("model_type") == "ernie5_5_moe":
        ernie5_5_oq.write_oqh(source, writer, stats, progress)
    else:
        walk = _refine_oqe_streamed if streamed else _refine_oqe_resident
        walk(
            str(source),
            config,
            writer,
            stats,
            trust_remote_code=trust_remote_code,
            progress=progress,
        )
    writer.finish()
    mx.synchronize()
    mx.clear_cache()
    before, after = stats.get("oqh_before", 0.0), stats.get("oqh_after", 0.0)
    gain = 1.0 - after / before if before > 0 else 0.0
    seconds = _time.monotonic() - started
    logger.info(
        "oQh: %d tensors, Hessian error -%.1f%% against plain rounding in %.0fs",
        stats.get("oqh_tensors", 0),
        100.0 * gain,
        seconds,
    )
    if stats["quantized"]:
        logger.warning(
            "oQe refine: %d modules with quantized source weights kept their rounding",
            stats["quantized"],
        )
    return {
        "status": "done",
        "tensors": stats.get("oqh_tensors", 0),
        "refined_affine": stats["tensors"],
        "skipped_layers": stats["skipped_layers"],
        "hessian_error_reduction": round(gain, 4),
        "seconds": round(seconds, 1),
        "entries": writer.entries,
        "shards": writer.shard_index,
    }


def _collect_imatrix(
    model_path: str,
    config: dict,
    *,
    calib_dataset: str = _OQE_CALIB_DATASET,
    num_samples: int = 128,
    seq_length: int = 512,
    trust_remote_code: bool = False,
    progress_callback=None,
    progress_start: float = 13.0,
    progress_end: float = 18.0,
) -> tuple[dict[str, OQImatrixEntry], dict[str, Any]]:
    if str(config.get("model_type", "")).replace("-", "_") == "deepseek_v41":
        from .patches.deepseek_v41.calibration import collect_checkpoint_imatrix

        return collect_checkpoint_imatrix(
            model_path,
            calib_dataset=calib_dataset,
            num_samples=num_samples,
            seq_length=seq_length,
            progress_callback=progress_callback,
            progress_start=progress_start,
            progress_end=progress_end,
        )
    if config.get("model_type") == "ernie5_5_moe":
        return ernie5_5_oq.collect_checkpoint_imatrix(
            model_path,
            calib_dataset=calib_dataset,
            num_samples=num_samples,
            seq_length=seq_length,
            progress_callback=progress_callback,
            progress_start=progress_start,
            progress_end=progress_end,
        )

    model, tokenizer = _calibration_model(
        model_path, config, trust_remote_code=trust_remote_code
    )
    try:
        model_bytes = _calibration_resident_checkpoint_bytes(model_path, config)
        return _collect_imatrix_from_model(
            model,
            tokenizer,
            config,
            calib_dataset=calib_dataset,
            num_samples=num_samples,
            seq_length=seq_length,
            progress_callback=progress_callback,
            progress_start=progress_start,
            progress_end=progress_end,
            model_bytes=model_bytes,
        )
    finally:
        del model, tokenizer
        mx.synchronize()
        mx.clear_cache()


# Process-wide state that the pre-load patches set for the model they load:
# the Lightning MTP flags, mlx-vlm's MTP attach, Qwen4-Exp's MTP and PLE
# runtime, the context windows. The walk of a format run keeps it as it was.
_LOAD_GLOBALS = (
    ("omlx.patches.mlx_lm_mtp", ("_MTP_ACTIVE", "_MTP_DEPTH", "_MTP_DEPTH_FIXED")),
    ("omlx.patches.mlx_vlm_mtp", ("_MTP_ATTACH_ENABLED",)),
    (
        "mlx_vlm.models.qwen4_exp.language",
        ("_MTP_RUNTIME", "_PLE_RUNTIME_MODEL_PATH", "_PLE_RUNTIME_MODE"),
    ),
    ("omlx.patches.qwen35_yarn", ("_context_windows",)),
)


@contextlib.contextmanager
def _load_globals_kept(config: dict):
    """After the block, the process-wide state of ``_LOAD_GLOBALS`` as it was
    before it (a dict in place). The modules are imported first, Qwen4-Exp's
    for a checkpoint of it (oMLX registers it), so that one the block would
    import is restored to what it had then."""
    for module_name, _ in _LOAD_GLOBALS:
        if module_name.startswith("omlx."):
            importlib.import_module(module_name)
    if _is_qwen4_exp_config(config):
        from omlx.patches.mlx_vlm_qwen4_exp_compat import (
            apply_mlx_vlm_qwen4_exp_compat_patch,
        )

        # It registers, and so imports, the module its runtime is in.
        apply_mlx_vlm_qwen4_exp_compat_patch()
    kept = [
        (module, name, getattr(module, name))
        for module_name, names in _LOAD_GLOBALS
        if (module := sys.modules.get(module_name)) is not None
        for name in names
    ]
    contents = [dict(value) for _, _, value in kept if isinstance(value, dict)]
    try:
        yield
    finally:
        for module, name, value in kept:
            setattr(module, name, value)
            if isinstance(value, dict):
                value.clear()
                value.update(contents.pop(0))


def _written_layout(
    config: dict,
    source: Path,
    *,
    text_only: bool,
    preserve_mtp: bool,
    dtype: str,
    quantization: dict,
) -> dict:
    """The config the run writes, but what it learns as it writes (its
    layers' quantization entries, the formats' record, an end-of-sequence
    token from the tokenizer): the writer's own steps on a copy of
    ``config``, with ``quantization``, the run's own, as its quantization."""
    written = copy.deepcopy(config)
    for key in (*_OQ_RUN_KEYS, *SOURCE_RECORDS):
        written.pop(key, None)
    if text_only:
        _normalize_text_only_in_config(written)
    else:
        _normalize_optiq_vision_in_config(written, source)
    bundled_draft = inkling2_layout.is_inkling2(config) and (
        inkling2_layout.has_bundled_draft(source)
    )
    if not preserve_mtp and not bundled_draft:
        _normalize_mtp_in_config(written)
    written["quantization"] = written["quantization_config"] = dict(quantization)
    if _is_minimax_m3_config(config) and (
        minimax_nvfp4.has_nvfp4_routed_experts(config)
    ):
        text_config = written["text_config"]
        written["text_config"] = {**text_config, "routed_expert_scales": True}
    _apply_output_dtype(written, dtype)
    return written


def _module_classes(model_path, config, *, trust_remote_code=False) -> dict:
    """``(class, loads, shape)`` of each module of the model that a checkpoint
    written with ``config`` loads as, by its path, which is the name the
    checkpoint keeps its matrix under: the module's class (its module and
    qualified name), whether a format's layer is built for it, and its
    weight's shape (None for a module without one).

    The model is built from ``config`` over a view of the source: links to
    its files but its weights and its config, the written config, an empty
    file of weights, and an index declaring each tensor the source holds
    (mlx-vlm drops a module beside the language model that no weight is
    declared for, so a module the source holds, an MTP head, is kept). It is
    built by the library that serves the written layout, with the source's
    pre-load patches, on the thread the engines load on (see
    ``_walk_model``): no weight is read, no tokenizer loaded, and the
    process-wide state the patches set is kept as it was. With no weight
    given, the loader quantizes only the layers ``config``'s quantization
    names (a run's has none yet): the others are the modules whose
    ``to_quantized`` builds the checkpoint's layers."""
    source = Path(model_path)
    with tempfile.TemporaryDirectory(prefix="omlx-oq-walk-") as directory:
        view = Path(directory)
        for item in source.iterdir():
            if item.name != "config.json" and not item.name.endswith(
                (".safetensors", ".safetensors.index.json")
            ):
                (view / item.name).symlink_to(item.absolute())
        (view / "config.json").write_text(json.dumps(config))
        # The loaders want a file of weights: one with none, and an index
        # that declares each tensor of the source in it.
        mx.save_safetensors(str(view / "model.safetensors"), {})
        weight_map = dict.fromkeys(_source_tensors(source), "model.safetensors")
        index = view / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": weight_map}))
        return _on_mlx_thread(
            lambda: _walk_model(source, view, config, trust_remote_code)
        )


def _walk_model(source: Path, view: Path, config: dict, trust_remote_code: bool):
    """Build, visit and close the model on its loader thread while the view exists."""
    from .patches.format_load import loads_in_format

    with (
        _load_globals_kept(config),
        _calibration_patches(source, config, walk=view) as is_vlm,
    ):
        built = {"lazy": True, "strict": False, "trust_remote_code": trust_remote_code}
        if is_vlm:
            from mlx_vlm import utils as vlm_utils

            model = vlm_utils.load_model(view, **built)
        else:
            import mlx_lm.utils as lm_utils

            # Without MiMo's MTP sidecar, which the model's sanitize would read.
            model = lm_utils.load_model(
                view,
                model_config=_sensitivity_lm_config_override(config),
                get_model_classes=_walk_lm_classes,
                **built,
            )[0]
        try:
            loads = {}
            walked = {}
            for name, module in model.named_modules():
                cls = f"{type(module).__module__}.{type(module).__qualname__}"
                if cls not in loads:
                    loads[cls] = loads_in_format(cls)
                weight = module.get("weight")
                shape = tuple(weight.shape) if isinstance(weight, mx.array) else None
                walked[name] = (cls, loads[cls], shape)
            return walked
        finally:
            close = getattr(model, "close", None)
            if callable(close):
                close()


def _walk_lm_classes(config):
    """Construct the real mlx-lm model without sanitizing an empty weight file."""
    from mlx_lm.utils import _get_classes

    model_class, args_class = _get_classes(config)

    def build(args):
        model = model_class(args)
        # Weight sanitizers such as Qwen3-VL's unpack a nonempty tensor tree.
        # This instance exists only in the walk, which supplies no tensors.
        object.__setattr__(model, "sanitize", lambda weights: weights)
        return model

    return build, args_class


def _on_mlx_thread(load):
    """``load()`` on the thread the engines load models on, so that the
    process-wide state a load sets is not another load's meanwhile."""
    if threading.current_thread().name.startswith("mlx-global"):
        return load()
    from .engine_core import get_mlx_executor

    # The job's context travels with it: a testing.verified block's families
    # (a contextvar) are visible to a writer's verification load, and to
    # nothing else on the executor.
    context = contextvars.copy_context()
    try:
        future = get_mlx_executor().submit(context.run, load)
    except RuntimeError:
        # Shut down between the two (the pool's shutdown): the next one.
        future = get_mlx_executor().submit(context.run, load)
    return future.result()


def _source_tensors(source: Path) -> list[str]:
    """The names of the tensors the checkpoint at ``source`` holds: its
    index's, or its files' headers'."""
    try:
        index = json.loads((source / "model.safetensors.index.json").read_text())
    except (OSError, ValueError):
        index = None
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if isinstance(weight_map, dict) and weight_map:
        return list(weight_map)
    # None, or not one: the files' headers.
    from safetensors import SafetensorError, safe_open

    names = []
    for shard in source.glob("*.safetensors"):
        try:
            with safe_open(str(shard), framework="numpy") as tensors:
                names += tensors.keys()
        except (OSError, SafetensorError):
            # Its tensors are declared nowhere: mlx-vlm drops a module beside
            # the language model that holds only them, which stays affine.
            continue
    return names


@contextlib.contextmanager
def _calibration_patches(
    model_path, config, *, walk: Path | None = None, serving_routing: bool = False
):
    """For the block, the pre-load patches oQe's resident calibration loads
    the checkpoint at ``model_path`` with, and its MTP head attached when it
    has one; yields whether mlx-vlm loads it.

    For the walk over the checkpoint a run writes (``walk``, its directory):
    the written layout selects the serving library and the runtime MTP
    patch. Qwen4-Exp's tables stay resident. ``serving_routing`` selects the
    serving library for a checkpoint that is loaded, not calibrated."""
    from omlx.utils.model_loading import (
        _checkpoint_has_mtp_weights,
        _has_mtp_heads,
        maybe_apply_pre_load_patches,
    )

    if walk is None and not serving_routing:
        is_vlm = _is_vlm_load(config)
    else:
        from omlx.model_discovery import (
            _gemma4_text_only_prefers_llm_engine,
            _gemma4_text_only_wants_vlm_engine,
            detect_model_type,
        )

        # Inkling 2's VLM engine uses mlx-lm's model. Flash-Next's text
        # tower and a Gemma 4 merged MTP head are implemented in mlx-vlm.
        is_vlm = (
            _is_qwen4_exp_config(config)
            or _gemma4_text_only_wants_vlm_engine(config)
            or (
                not inkling2_layout.is_inkling2(config)
                and not _gemma4_text_only_prefers_llm_engine(config)
                and detect_model_type(walk or Path(model_path)) == "vlm"
            )
        )
    has_mtp_weights = _checkpoint_has_mtp_weights(model_path)
    has_mtp_heads = _has_mtp_heads(config)
    calibration_settings = _calibration_model_settings(
        config,
        has_mtp_heads=has_mtp_heads,
        has_mtp_weights=has_mtp_weights,
    )
    if walk is not None and calibration_settings is not None:
        # The walk reads no weight: Qwen4-Exp's tables stay resident (none
        # is read), and no file of the source is opened for them.
        calibration_settings.qwen4_ple_ssd_offload = False
    patch_kwargs: dict[str, Any] = {"for_vlm": is_vlm}
    if calibration_settings is not None:
        patch_kwargs["model_settings"] = calibration_settings
    maybe_apply_pre_load_patches(walk or model_path, **patch_kwargs)

    restore_mtp_active = None
    if has_mtp_heads and has_mtp_weights:
        # Attach the MTP head on the temporary calibration model so the
        # head-forward pass in _collect_imatrix_from_model can exercise its
        # linears (they'd otherwise land in the imatrix "missing" list).
        try:
            from omlx.patches.mlx_lm_mtp import is_mtp_active, set_mtp_active

            if is_vlm:
                from omlx.patches.mlx_vlm_mtp import (
                    apply_mlx_vlm_mtp_patch,
                    apply_mlx_vlm_mtp_runtime_patch,
                )

                apply_mlx_vlm_mtp_patch()
                if walk is None and not serving_routing:
                    apply_mlx_vlm_mtp_runtime_patch()
                else:
                    apply_mlx_vlm_mtp_runtime_patch(config.get("model_type"))
            prev_active = is_mtp_active()
            set_mtp_active(True)

            def _restore_mtp_active():
                set_mtp_active(prev_active)

            restore_mtp_active = _restore_mtp_active
        except Exception as e:
            logger.debug("MTP runtime patch skipped for oQe imatrix: %s", e)

    try:
        yield is_vlm
    finally:
        if restore_mtp_active is not None:
            restore_mtp_active()


def _calibration_model(model_path, config, *, trust_remote_code=False):
    """(model, tokenizer) as oQe's resident calibration loads them, lazily,
    with the MTP head attached when the checkpoint has one: the imatrix's
    and the code refinement's (#5292; upstream's _load_calibration_model)."""
    with _calibration_patches(model_path, config) as is_vlm:
        try:
            if _is_muse_spark(config):
                model, tokenizer = _load_muse_spark_calibration_model(model_path)
            elif is_vlm:
                from mlx_vlm.utils import load_model as vlm_load_model

                # Calibration proxies deliberately retain SSD-mapped tensors that
                # are consumed by model-specific mmap modules rather than owned as
                # normal MLX parameters (Qwen4 PLE shards are the primary case).
                # mlx-vlm exposes ``strict`` specifically for this final weight
                # load; pass it directly instead of monkeypatching Module globally.
                model = vlm_load_model(
                    Path(model_path),
                    lazy=True,
                    trust_remote_code=trust_remote_code,
                    strict=False,
                )
                check_loaded(model)
                from mlx_lm.tokenizer_utils import load as load_tokenizer

                tokenizer = load_tokenizer(
                    Path(model_path), {"trust_remote_code": trust_remote_code}
                )
            else:
                from omlx.utils.model_loading import lm_load_compat as lm_load

                model, tokenizer = lm_load(
                    model_path,
                    lazy=True,
                    trust_remote_code=trust_remote_code,
                    model_config=_sensitivity_lm_config_override(config, model_path),
                )
        except (FormatRefusedError, LoadHookError):
            raise
        except Exception as e:
            logger.error("oQe calibration: model load failed (%s)", e)
            raise RuntimeError(f"oQe calibration model load failed: {e}") from e
    return model, tokenizer


def _oqe_cache_missing_mtp_entries(
    cache: OQImatrixData, config: dict, model_path: str
) -> bool:
    """True when the model declares MTP heads but the cache predates the
    MTP-head collection pass (no ``mtp.*`` entries) — force a recollect so
    the head gets calibrated quantization instead of landing in "missing"."""
    if _is_hy_v4_config(config):
        # DFly2 drafts from target caches; no calibration pass runs it, so
        # its linears quantize without imatrix entries.
        return False
    collection = cache.metadata.get("collection")
    if (
        config.get("model_type") in ("deepseek_v41", "ernie5_5_moe")
        and isinstance(collection, dict)
        and collection.get("uncalibrated_policy") == "preserve_source_precision"
    ):
        return False
    try:
        from omlx.utils.model_loading import (
            _checkpoint_has_mtp_weights,
            _has_mtp_heads,
        )

        if not _has_mtp_heads(config) or not _checkpoint_has_mtp_weights(model_path):
            return False
    except Exception:
        return False
    return not any(".mtp." in key or key.startswith("mtp.") for key in cache.entries)


def _load_or_collect_imatrix(
    model_path: str,
    config: dict,
    *,
    cache_path: str,
    reuse_cache: bool,
    num_samples: int,
    seq_length: int,
    strict: bool,
    trust_remote_code: bool,
    calib_dataset: str = _OQE_CALIB_DATASET,
    progress_callback=None,
    progress_start: float = 13.0,
    progress_end: float = 18.0,
    load_path_factory: Callable[[], str] | None = None,
    stream_calibration: bool = False,
    measure_sensitivity: bool = False,
    sensitivity_oq_level=None,
    sensitivity_num_samples: int = 32,
    sensitivity_seq_length: int = 256,
    require_mtp_entries: bool = True,
) -> OQImatrixData:
    source = Path(model_path)
    path = Path(cache_path)
    expected = _source_imatrix_signature(
        source,
        config,
        num_samples=num_samples,
        seq_length=seq_length,
        calib_dataset=calib_dataset,
    )
    if reuse_cache and path.exists():
        cache = _load_oqe_imatrix(path)
        if _oqe_cache_matches(cache, expected) and _oqe_cache_covers_capture_skip(
            cache, config
        ):
            cache_load_kind = _oqe_cache_load_kind(cache)
            if stream_calibration and cache_load_kind != "streaming":
                # The source signature cannot distinguish a cache collected
                # on a lossy proxy from one streamed off the real weights,
                # so a streaming request rejects anything not explicitly
                # marked as stream-collected (legacy caches included).
                logger.info(
                    "oQe imatrix: streaming calibration requested but cache "
                    "%s was collected as %s, recollecting",
                    path,
                    cache_load_kind or "an unknown load kind",
                )
            elif require_mtp_entries and _oqe_cache_missing_mtp_entries(
                cache, config, model_path
            ):
                logger.info(
                    "oQe imatrix: cache predates MTP-head collection "
                    "(no mtp.* entries), recollecting %s",
                    path,
                )
            elif _oqe_cache_has_required_expert_coverage(cache):
                cache.reused = True
                logger.info("oQe imatrix: using cache %s", path)
                _emit_progress(
                    progress_callback,
                    "imatrix",
                    progress_end,
                    f"Using oQe imatrix cache ({len(cache.entries)} entries)",
                    {"cache_path": str(path), "entry_count": len(cache.entries)},
                )
                return cache
            else:
                logger.info(
                    "oQe imatrix: cache missing required expert coverage, "
                    "recollecting %s",
                    path,
                )
        else:
            logger.info("oQe imatrix: cache metadata mismatch, recollecting %s", path)

    logger.info(
        "oQe imatrix: collecting %d samples x %d tokens from %s%s",
        num_samples,
        seq_length,
        calib_dataset,
        " (layer streaming)" if stream_calibration else "",
    )
    if stream_calibration:
        # The streaming collector reads the source checkpoint directly with
        # one decoder layer resident at a time, so the RAM-safe proxy
        # indirection below does not apply: it calibrates the real weights.
        from mlx_lm.tokenizer_utils import load as load_tokenizer

        if is_qwen4_exp_model_type(_stream_source_model_type(config)):
            _qwen4_exp_apply_compat_patch()
        tokenizer = load_tokenizer(
            Path(model_path), {"trust_remote_code": trust_remote_code}
        )
        entries, collection_metadata = _collect_imatrix_streaming(
            model_path,
            tokenizer,
            config,
            calib_dataset=calib_dataset,
            num_samples=num_samples,
            seq_length=seq_length,
            trust_remote_code=trust_remote_code,
            progress_callback=progress_callback,
            progress_start=progress_start,
            progress_end=progress_end,
            measure_sensitivity=measure_sensitivity,
            sensitivity_oq_level=sensitivity_oq_level,
            sensitivity_num_samples=sensitivity_num_samples,
            sensitivity_seq_length=sensitivity_seq_length,
            require_mtp_entries=require_mtp_entries,
        )
    else:
        # ``load_path_factory`` swaps in an alternate checkpoint for the
        # calibration forwards (a memory-safe quantized proxy of the source when
        # the source exceeds live calibration capacity). Resolved only on a cache
        # miss so a reusable cache never pays the proxy build. The cache signature stays
        # keyed to the source checkpoint either way.
        load_path = model_path
        if load_path_factory is not None:
            load_path = load_path_factory()
        entries, collection_metadata = _collect_imatrix(
            load_path,
            config,
            calib_dataset=calib_dataset,
            num_samples=num_samples,
            seq_length=seq_length,
            trust_remote_code=trust_remote_code,
            progress_callback=progress_callback,
            progress_start=progress_start,
            progress_end=progress_end,
        )
    if not entries:
        stage = str(collection_metadata.get("failure_stage", "unknown"))
        reason = str(
            collection_metadata.get(
                "failure_reason", "collector returned no captured activations"
            )
        )
        raise RuntimeError(
            "oQe imatrix collection produced no entries " f"(stage={stage}: {reason})"
        )
    metadata = {
        **expected,
        "capture_skip": sorted(config.get("_oq_imatrix_capture_skip", ())),
        "entry_count": len(entries),
        "load_kind": collection_metadata.get("load_kind", "resident"),
        "collection": collection_metadata,
        "expert_coverage": collection_metadata.get("coverage", {}),
        "requires_expert_counts": bool(
            collection_metadata.get("requires_expert_counts", False)
        ),
        "processed_samples": int(collection_metadata.get("processed_samples", 0)),
    }
    _save_oqe_imatrix(path, entries, metadata)
    logger.info("oQe imatrix: wrote cache %s (%d entries)", path, len(entries))
    return OQImatrixData(
        entries=entries,
        metadata=metadata,
        path=str(path),
        reused=False,
    )


def _measure_sensitivity_from_model(
    model,
    tokenizer,
    config,
    oq_level,
    calib_dataset="code_multilingual",
    num_samples=32,
    seq_length=256,
):
    """Measure per-layer quantization sensitivity on an already-loaded model.

    Does NOT modify weights — uses temporary quantize→dequantize per layer.
    Used by both streaming (after temporary load) and enhanced (before AWQ).

    Returns:
        Dict of {layer_idx: relative_mse_score}.
    """
    if str(config.get("model_type", "")).replace("-", "_") == "deepseek_v41":
        from .patches.deepseek_v41.sensitivity import measure_sensitivity

        return measure_sensitivity(
            model,
            tokenizer,
            bits=_base_bits_for_level(oq_level),
            calib_dataset=calib_dataset,
            num_samples=num_samples,
            seq_length=seq_length,
        )

    calib_data = _load_calibration_data(
        tokenizer,
        dataset=calib_dataset,
        num_samples=num_samples,
        seq_length=seq_length,
    )
    if calib_data is None:
        return {}

    embed_fn, layers = _find_model_layers(model)
    if embed_fn is None or layers is None:
        return {}

    inputs = embed_fn(calib_data)
    inputs, layer_masks, position_ids = _prepare_layer_inputs(
        model, layers, calib_data, inputs, noncausal=_noncausal_attention(config)
    )
    sensitivity = {}

    for layer_idx, block in enumerate(layers):
        layer_mask = layer_masks[layer_idx] if layer_idx < len(layer_masks) else None
        prev_aux = (
            position_ids.get("prev_topk_indices")
            if isinstance(position_ids, dict)
            and position_ids.get("kind") == "glm_moe_dsa"
            else None
        )
        out_float, baseline_aux = _forward_layer_result(
            block,
            inputs,
            layer_mask,
            position_ids,
            layer_idx=layer_idx,
        )
        if out_float is None:
            continue

        layer = _walk_layer_index(position_ids, layer_idx)
        saved = _temporary_quantize_block(
            block, config, oq_level, _OQ_DEFAULT_GROUP_SIZE, layer_idx=layer
        )
        if isinstance(position_ids, dict) and position_ids.get("kind") == "glm_moe_dsa":
            position_ids["prev_topk_indices"] = prev_aux
        out_quant, _ = _forward_layer_result(
            block,
            inputs,
            layer_mask,
            position_ids,
            layer_idx=layer_idx,
        )
        if out_quant is not None:
            raw_mse = ((out_float - out_quant) ** 2).mean()
            out_magnitude = (out_float**2).mean()
            mse_val = raw_mse / mx.maximum(out_magnitude, 1e-10)
            mx.eval(mse_val)
            value = mse_val.item()
            # A layer that runs more than once keeps its worst run.
            if layer in sensitivity:
                value = max(sensitivity[layer], value)
            sensitivity[layer] = value

        _restore_saved_weights(block, saved)

        if isinstance(position_ids, dict) and position_ids.get("kind") == "glm_moe_dsa":
            position_ids["prev_topk_indices"] = baseline_aux
        _commit_layer_forward_aux(
            position_ids, layer_idx, baseline_aux, fallback=prev_aux
        )
        inputs = out_float
        mx.synchronize()
        mx.clear_cache()

    if sensitivity:
        ranked = sorted(sensitivity.items(), key=lambda x: -x[1])
        logger.info(
            f"oQ{oq_level:g}: layer sensitivity (descending): "
            + ", ".join(f"L{i}={s:.4f}" for i, s in ranked)
        )

    return sensitivity


def _measure_sensitivity(
    model_path: str,
    config: dict,
    oq_level,
    calib_dataset="code_multilingual",
    num_samples=32,
    seq_length=256,
    trust_remote_code: bool = False,
):
    """Measure sensitivity by loading model temporarily. Used by streaming path."""
    from omlx.utils.model_loading import (
        _checkpoint_has_mtp_weights,
        _has_mtp_heads,
        maybe_apply_pre_load_patches,
    )

    # Route the MTP attach / load decision via _is_vlm_load: a vision
    # sub-config (vision_config / vit_config / mm_vision_tower) means VLM,
    # except for model types mlx-lm serves text-only (e.g. mimo_v2), which
    # ship a vision_config but must load through the patched mlx-lm class.
    is_vlm = _is_vlm_load(config)
    has_mtp_weights = _checkpoint_has_mtp_weights(model_path)
    has_mtp_heads = _has_mtp_heads(config)

    # Reuse the centralised pre-load dispatch so every current and future
    # patch (MTP sanitize, DeepSeek V4, nested-visual, load_config, …) is
    # applied exactly as in the production load path.
    calibration_settings = _calibration_model_settings(
        config,
        has_mtp_heads=has_mtp_heads,
        has_mtp_weights=has_mtp_weights,
    )
    patch_kwargs: dict[str, Any] = {"for_vlm": is_vlm}
    if calibration_settings is not None:
        patch_kwargs["model_settings"] = calibration_settings
    maybe_apply_pre_load_patches(model_path, **patch_kwargs)

    # The central dispatch receives an explicit MTP calibration setting so
    # model-specific constructors such as Qwen4's root-owned MTP head are
    # enabled before load. The VLM patch below also covers the generic
    # qwen3_5 classes whose MTP module is attached by the shared runtime.
    # Sensitivity only reads backbone decoder layers, so this is load-only.
    restore_mtp_active = None
    if is_vlm and has_mtp_heads and has_mtp_weights:
        try:
            from omlx.patches.mlx_lm_mtp import is_mtp_active, set_mtp_active
            from omlx.patches.mlx_vlm_mtp import (
                apply_mlx_vlm_mtp_patch,
                apply_mlx_vlm_mtp_runtime_patch,
            )

            apply_mlx_vlm_mtp_patch()
            apply_mlx_vlm_mtp_runtime_patch()
            prev_active = is_mtp_active()
            set_mtp_active(True)
            restore_mtp_active = lambda: set_mtp_active(prev_active)  # noqa: E731
        except Exception as e:
            logger.debug(f"mlx-vlm MTP runtime patch skipped for sensitivity: {e}")

    try:
        if _is_muse_spark(config):
            model, tokenizer = _load_muse_spark_calibration_model(model_path)
        elif is_vlm:
            from mlx_vlm.utils import load_model as vlm_load_model

            # Sensitivity uses the same proxy representation as imatrix
            # calibration. Allow intentionally unowned mmap/shared-KV tensors
            # through mlx-vlm's supported load option.
            model = vlm_load_model(
                Path(model_path),
                lazy=True,
                trust_remote_code=trust_remote_code,
                strict=False,
            )
            check_loaded(model)
            from mlx_lm.tokenizer_utils import load as load_tokenizer

            tokenizer = load_tokenizer(
                Path(model_path), {"trust_remote_code": trust_remote_code}
            )
        else:
            from omlx.utils.model_loading import lm_load_compat as lm_load

            model, tokenizer = lm_load(
                model_path,
                lazy=True,
                trust_remote_code=trust_remote_code,
                model_config=_sensitivity_lm_config_override(config, model_path),
            )
    except (FormatRefusedError, LoadHookError):
        raise
    except Exception as e:
        logger.error(f"Sensitivity measurement: model load failed ({e})")
        return {}
    finally:
        if restore_mtp_active is not None:
            restore_mtp_active()

    sensitivity = _measure_sensitivity_from_model(
        model,
        tokenizer,
        config,
        oq_level,
        calib_dataset,
        num_samples,
        seq_length,
    )

    del model, tokenizer
    mx.synchronize()
    mx.clear_cache()

    return sensitivity


def _measure_sensitivity_streaming(
    model_path,
    config: dict,
    oq_level,
    *,
    calib_dataset: str = "code_multilingual",
    num_samples: int = 32,
    seq_length: int = 256,
    trust_remote_code: bool = False,
    calib_seed: int = _OQE_STREAM_CALIB_SEED,
) -> dict[int, float]:
    """Measure per-layer qdq sensitivity with one decoder layer resident.

    Standalone counterpart to the fused pass in _collect_imatrix_streaming,
    for builds where the imatrix came out of the cache but the sensitivity
    map still has to be measured. Sources each block straight from the
    checkpoint, so it needs neither a whole-model load nor the RAM-safe
    proxy, and it scores the real weights rather than a lossy 4-bit stand-in.

    Returns {layer_idx: relative_mse}, the same metric and walk as
    _measure_sensitivity_from_model.
    """
    source = Path(model_path)
    from mlx_lm.tokenizer_utils import load as load_tokenizer

    if is_qwen4_exp_model_type(_stream_source_model_type(config)):
        _qwen4_exp_apply_compat_patch()
    tokenizer = load_tokenizer(source, {"trust_remote_code": trust_remote_code})
    embed_weight = _streamed_embed_weight(source, config)
    state = _streamed_sensitivity_state(
        tokenizer,
        embed_weight,
        config,
        calib_dataset=calib_dataset,
        num_samples=num_samples,
        seq_length=seq_length,
        calib_seed=calib_seed,
    )
    del embed_weight
    mx.clear_cache()
    if state is None:
        return {}

    for layer_idx, block, _is_moe in _iter_streamed_layer_blocks(
        source, config, trust_remote_code=trust_remote_code
    ):
        _streamed_sensitivity_layer(state, layer_idx, block, config, oq_level)
        del block
        mx.synchronize()
        mx.clear_cache()
        active = mx.get_active_memory()
        if active > _OQE_STREAM_ACTIVE_LIMIT_BYTES:
            raise RuntimeError(
                f"streamed sensitivity: layer {layer_idx} left "
                f"{active / 1e9:.1f} GB active, past the "
                f"{_OQE_STREAM_ACTIVE_LIMIT_BYTES / 1e9:.0f} GB streaming "
                "budget; aborting before the leak compounds across layers"
            )

    _log_streamed_sensitivity(oq_level, state["scores"])
    return state["scores"]


_REQUANT_VALID_BITS = {2, 3, 4, 5, 6, 8}
_AFFINE_GROUP_SIZES = (32, 64, 128)


def _perturb_bits_for(bits: int):
    """Closest valid re-quantization width below ``bits``, or None."""
    lower = [b for b in _REQUANT_VALID_BITS if b < bits]
    return max(lower) if lower else None


def _affine_perturb_group_size(group_size: int, in_dim: int):
    """Group size for an affine perturbation re-quant of a row of ``in_dim``.

    The sensitivity perturbation always re-quantizes with ``mode="affine"``,
    and affine kernels only implement group sizes 32/64/128. The source
    module's own group size is therefore not always reusable: nvfp4 modules
    carry ``group_size=16``, which mx.quantize rejects. Keep the module's size
    whenever affine supports it, so affine/mxfp4/mxfp8 sources perturb exactly
    as before; otherwise take the supported size closest to it (smallest on a
    tie) that still divides the row. Returns None when none divides it, in
    which case the module cannot be perturbed and is skipped.
    """
    usable = [g for g in _AFFINE_GROUP_SIZES if in_dim % g == 0]
    if not usable:
        return None
    if group_size in usable:
        return group_size
    return min(usable, key=lambda g: (abs(g - group_size), g))


def _build_proxy_for_sensitivity(
    model_path: str,
    *,
    config: dict | None = None,
    dtype: str,
    working_dir: str | None = None,
    trust_remote_code: bool = False,
    preserve_mtp: bool = False,
    text_only: bool = False,
) -> Path:
    """Build a temporary uniform 4-bit proxy for calibration passes.

    Used when the source model exceeds the live calibration budget and
    full-fp16 sensitivity measurement / oQe imatrix collection is not feasible. The
    proxy keeps oQ data-driven; without it, quantize_oq_streaming aborts
    the run with a RuntimeError.

    ``working_dir`` controls where the proxy is written. Defaults to the
    system temp dir when None, but callers should pass the parent of the
    output directory so the proxy lands on the same volume the user has
    already provisioned for the quantized output. This avoids the trap of
    Linux ``/tmp`` being tmpfs (RAM-backed), which would defeat the whole
    point of the OOM-driven proxy.

    ``preserve_mtp`` keeps the MTP head in the proxy so the imatrix head
    pass can exercise its linears; sensitivity-only proxies leave it off.

    ``text_only`` drops a declared OptiQ vision sidecar from the proxy config
    and skips copying it, as a text-only calibration never reads it.

    The caller is responsible for deleting the returned directory.
    """
    # Reserve a unique temp name and let the streaming writer create it.
    proxy_dir = Path(tempfile.mkdtemp(prefix="omlx_oq_proxy_", dir=working_dir))
    shutil.rmtree(proxy_dir)
    _build_streaming_proxy_for_sensitivity(
        model_path,
        proxy_dir,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        preserve_mtp=preserve_mtp,
        text_only=text_only,
    )
    return proxy_dir


def _build_streaming_proxy_for_sensitivity(
    model_path: str,
    output_path: Path,
    *,
    dtype: str,
    trust_remote_code: bool = False,
    preserve_mtp: bool = False,
    text_only: bool = False,
) -> None:
    """Build a loadable 4-bit sensitivity proxy without loading the source.

    This is the RAM-safe counterpart to ``mlx_lm.convert(..., quantize=True)``.
    It uses the same header-only tensor index, streaming sanitize discovery,
    FP8 dequantization, and chunked quantization path as oQ itself, but skips
    sensitivity measurement and dynamic boost planning. The proxy is only used
    to rank layer sensitivity, so a compact uniform-ish 4-bit model is enough.
    """
    del trust_remote_code  # Kept for API symmetry; model code comes from config.

    source = Path(model_path)
    output = Path(output_path)
    if output.exists():
        raise ValueError(f"Proxy output directory already exists: {output}")

    with open(source / "config.json") as f:
        config = json.load(f)
    _validate_oq_dtype_for_model(config, dtype)
    target_dtype = mx.bfloat16 if dtype == "bfloat16" else mx.float16

    weight_files = _source_weight_files(source)
    if not weight_files:
        raise ValueError(f"No .safetensors files found in {model_path}")

    all_weights = _LazyTensorIndex(weight_files, config=config)
    sanitize_fn = _build_model_sanitizer(
        config,
        text_only=False,
        model_path=source,
        preserve_mtp=preserve_mtp,
    )
    cast_predicate = getattr(sanitize_fn, "_omlx_cast_predicate", None)
    if sanitize_fn is not None:
        try:
            plan = _discover_sanitize_plan(sanitize_fn, all_weights)
            all_weights = _DiscoveredPlan(plan, all_weights)
            logger.info(
                "oQ proxy: discovered streaming sanitize plan, "
                f"{len(all_weights)} output tensors"
            )
        except Exception as e:
            raise RuntimeError(
                "oQ proxy: streaming sanitize-plan discovery failed "
                f"({e}). Extend _TrackedTensor for this sanitize pattern "
                "or provide sensitivity_model_path explicitly."
            ) from e

    config["_oq_non_quantizable"] = _build_non_quantizable_set(config)
    config["_oq_use_budget_plan"] = False
    config["_oq_boost_map"] = {}

    output.mkdir(parents=True, exist_ok=False)

    out_shard_data = {}
    out_shard_idx = 0
    weight_map = {}
    per_layer_config = {}
    tensor_names = list(all_weights.keys())
    base_bits = _PROXY_QUANT_BITS
    base_gs = _PROXY_QUANT_GROUP_SIZE
    base_mode = "affine"
    quantization_config = {
        "group_size": base_gs,
        "bits": base_bits,
        "mode": base_mode,
    }

    def _flush_shard() -> None:
        nonlocal out_shard_data, out_shard_idx
        if not out_shard_data:
            return
        shard_name = f"model-{out_shard_idx + 1:05d}-of-PLACEHOLDER.safetensors"
        shard_path = output / shard_name
        mx.save_safetensors(str(shard_path), out_shard_data, metadata={"format": "mlx"})
        for key in out_shard_data:
            weight_map[key] = shard_name
        out_shard_idx += 1
        out_shard_data = {}
        mx.synchronize()
        mx.clear_cache()

    for tensor_name in tensor_names:
        handled_packed = False
        if hasattr(all_weights, "pop_packed") and not _is_mtp_tensor(tensor_name):
            src_info = all_weights.source_quant_info(tensor_name)
            if src_info is not None and _should_quantize_tensor(
                tensor_name, all_weights.plan_shape(tensor_name)
            ):
                pred = universal_quant_predicate(
                    tensor_name, None, config, _PROXY_QUANT_BITS
                )
                if pred is not False and base_bits >= src_info["bits"]:
                    qw, scales = all_weights.pop_packed(tensor_name)
                    base = tensor_name[: -len(".weight")]
                    out_shard_data[f"{base}.weight"] = qw
                    out_shard_data[f"{base}.scales"] = scales
                    per_layer_config[base] = {
                        "bits": src_info["bits"],
                        "group_size": src_info["group_size"],
                        "mode": src_info["mode"],
                    }
                    del qw, scales
                    handled_packed = True

        if not handled_packed:
            w_mx = all_weights.pop(tensor_name)
            if isinstance(w_mx, _LazyTensor):
                w_mx = w_mx[:]
            shape = w_mx.shape

            if _is_mtp_tensor(tensor_name) and not preserve_mtp:
                del w_mx
                continue

            if _should_quantize_tensor(tensor_name, shape):
                pred = universal_quant_predicate(
                    tensor_name, None, config, _PROXY_QUANT_BITS
                )
                tensor_gs = (
                    _QWEN4_EXP_NGRAM_GROUP_SIZE
                    if _is_qwen4_exp_ngram_embedding_tensor(tensor_name, config)
                    else base_gs
                )
                if pred is not False and len(shape) >= 2 and shape[-1] % tensor_gs == 0:
                    if (
                        mx.issubdtype(w_mx.dtype, mx.floating)
                        and w_mx.dtype != target_dtype
                    ):
                        w_mx = w_mx.astype(target_dtype)
                    qw, scales, biases = _quantize_chunked(
                        w_mx, tensor_gs, base_bits, base_mode
                    )
                    base = (
                        tensor_name[:-7]
                        if tensor_name.endswith(".weight")
                        else tensor_name
                    )
                    out_shard_data[f"{base}.weight"] = qw
                    out_shard_data[f"{base}.scales"] = scales
                    if biases is not None:
                        out_shard_data[f"{base}.biases"] = biases
                    if tensor_gs != base_gs:
                        per_layer_config[base] = {
                            "bits": base_bits,
                            "group_size": tensor_gs,
                            "mode": base_mode,
                        }
                    del qw, scales, biases
                else:
                    if cast_predicate is None or cast_predicate(tensor_name):
                        w_mx = _cast_passthrough_tensor(tensor_name, w_mx, target_dtype)
                    out_shard_data[tensor_name] = w_mx
            else:
                if cast_predicate is None or cast_predicate(tensor_name):
                    w_mx = _cast_passthrough_tensor(tensor_name, w_mx, target_dtype)
                out_shard_data[tensor_name] = w_mx

            del w_mx

        if sum(v.nbytes for v in out_shard_data.values()) >= _MAX_SHARD_BYTES:
            _flush_shard()

    del all_weights
    mx.synchronize()
    mx.clear_cache()
    _flush_shard()

    total_shards = out_shard_idx
    if total_shards == 1:
        only = output / "model-00001-of-PLACEHOLDER.safetensors"
        final = output / "model.safetensors"
        only.rename(final)
        for key in list(weight_map):
            weight_map[key] = "model.safetensors"
    elif total_shards > 1:
        for i in range(total_shards):
            old_name = f"model-{i + 1:05d}-of-PLACEHOLDER.safetensors"
            new_name = f"model-{i + 1:05d}-of-{total_shards:05d}.safetensors"
            old_path = output / old_name
            new_path = output / new_name
            if old_path.exists():
                old_path.rename(new_path)
                for key, value in list(weight_map.items()):
                    if value == old_name:
                        weight_map[key] = new_name

        total_size = sum(f.stat().st_size for f in output.glob("*.safetensors"))
        index = {
            "metadata": {"total_size": total_size},
            "weight_map": dict(sorted(weight_map.items())),
        }
        with open(output / "model.safetensors.index.json", "w") as f:
            json.dump(index, f, indent=2)

    output_config = dict(config)
    for temp_key in (
        "_oq_sensitivity_map",
        "_oq_boost_map",
        "_oq_use_budget_plan",
        "_oq_non_quantizable",
        "_oq_imatrix_capture_skip",
        *SOURCE_RECORDS,
    ):
        output_config.pop(temp_key, None)
    if not preserve_mtp:
        _normalize_mtp_in_config(output_config)
    if text_only:
        output_config.pop("optiq_vision", None)
    else:
        _normalize_optiq_vision_in_config(output_config, source)
    quant_info = dict(quantization_config)
    for key, val in per_layer_config.items():
        quant_info[key] = val
    output_config["quantization"] = quant_info
    output_config["quantization_config"] = quant_info
    _apply_output_dtype(output_config, dtype)
    with open(output / "config.json", "w") as f:
        json.dump(output_config, f, indent=2, ensure_ascii=False)

    _copy_model_sidecars(source, output, text_only=text_only)


def _measure_sensitivity_from_quantized_model(
    model_path: str,
    config: dict,
    oq_level,
    calib_dataset="code_multilingual",
    num_samples=32,
    seq_length=256,
    trust_remote_code: bool = False,
):
    """Measure sensitivity via re-quantization on a quantized model.

    Loads a quantized model (~4x less memory than fp16) and perturbs each
    layer by re-quantizing one valid bit-width below the module's own
    bits. The relative MSE ranking matches fp16 qdq-MSE with ~90% top-10
    overlap.
    """
    if config.get("model_type") == "ernie5_5_moe":
        return ernie5_5_oq.measure_sensitivity(
            model_path,
            bits=_base_bits_for_level(oq_level),
            calib_dataset=calib_dataset,
            num_samples=num_samples,
            seq_length=seq_length,
        )
    from omlx.utils.model_loading import (
        _checkpoint_has_mtp_weights,
        _has_mtp_heads,
        maybe_apply_pre_load_patches,
    )
    from omlx.utils.model_loading import (
        lm_load_compat as lm_load,
    )

    # Reuse the centralised pre-load dispatch (DeepSeek V4 base patch,
    # load_model replacement for F8_E8M0 checkpoints, MTP sanitize, ...)
    # so the quantized source/proxy loads exactly as in production.
    # Idempotent; harmless for plain mlx-lm proxies.
    is_vlm = _is_vlm_load(config)
    has_mtp_weights = _checkpoint_has_mtp_weights(model_path)
    has_mtp_heads = _has_mtp_heads(config)
    calibration_settings = _calibration_model_settings(
        config,
        has_mtp_heads=has_mtp_heads,
        has_mtp_weights=has_mtp_weights,
    )
    patch_kwargs: dict[str, Any] = {"for_vlm": is_vlm}
    if calibration_settings is not None:
        patch_kwargs["model_settings"] = calibration_settings
    maybe_apply_pre_load_patches(model_path, **patch_kwargs)

    restore_mtp_active = None
    try:
        if _is_muse_spark(config):
            model, tokenizer = _load_muse_spark_calibration_model(model_path)
        elif is_vlm:
            if has_mtp_heads and has_mtp_weights:
                try:
                    from omlx.patches.mlx_lm_mtp import is_mtp_active, set_mtp_active
                    from omlx.patches.mlx_vlm_mtp import (
                        apply_mlx_vlm_mtp_patch,
                        apply_mlx_vlm_mtp_runtime_patch,
                    )

                    apply_mlx_vlm_mtp_patch()
                    apply_mlx_vlm_mtp_runtime_patch()
                    prev_active = is_mtp_active()
                    set_mtp_active(True)
                    restore_mtp_active = lambda: set_mtp_active(
                        prev_active
                    )  # noqa: E731
                except Exception as e:
                    logger.debug(
                        f"mlx-vlm MTP runtime patch skipped for proxy sensitivity: {e}"
                    )

            from mlx_lm.tokenizer_utils import load as load_tokenizer
            from mlx_vlm.utils import load_model as vlm_load_model

            model = vlm_load_model(
                Path(model_path),
                lazy=True,
                trust_remote_code=trust_remote_code,
                # Quantized calibration proxies may retain model-specific
                # tensors consumed directly by mmap modules rather than
                # represented as ordinary MLX parameters (Qwen4 PLE shards).
                # Match the imatrix and non-proxy sensitivity load paths.
                strict=False,
            )
            check_loaded(model)
            tokenizer = load_tokenizer(
                Path(model_path), {"trust_remote_code": trust_remote_code}
            )
        else:
            # Mirror the main quantize path's MTP patch sequence so an
            # MTP-bearing quantized proxy (e.g. a Qwen3.5 LLM oQ output with
            # preserve_mtp=True) loads cleanly. Without set_mtp_active(True) the
            # mlx-lm __init__ skips ``self.mtp`` and the load rejects the
            # ``mtp.*`` weights present in the proxy.
            try:
                from omlx.patches.mlx_lm_mtp import (
                    apply_mlx_lm_mtp_patch,
                    is_mtp_active,
                    set_mtp_active,
                )

                apply_mlx_lm_mtp_patch()
                # apply() is idempotent and returns whether it changed live
                # classes, not whether the patch is available. A prior oQe
                # phase commonly installed it already.
                have_lm_patch = True
            except Exception:
                have_lm_patch = False
                is_mtp_active = None
                set_mtp_active = None

            if have_lm_patch:
                prev_active = is_mtp_active()
                set_mtp_active(True)
                restore_mtp_active = lambda: set_mtp_active(prev_active)  # noqa: E731

            model, tokenizer = lm_load(
                model_path,
                lazy=True,
                trust_remote_code=trust_remote_code,
            )
    except (FormatRefusedError, LoadHookError):
        raise
    except Exception as e:
        logger.error(f"Sensitivity proxy load failed ({e})")
        return {}
    finally:
        if restore_mtp_active is not None:
            restore_mtp_active()

    if config.get("model_type") == "glm_moe_dsa":
        capped_samples = min(num_samples, 16)
        capped_seq = min(seq_length, 128)
        if capped_samples != num_samples or capped_seq != seq_length:
            logger.info(
                "GLM MoE DSA proxy sensitivity: capping calibration to "
                f"{capped_samples} samples x {capped_seq} tokens"
            )
        num_samples = capped_samples
        seq_length = capped_seq

    calib_data = _load_calibration_data(
        tokenizer,
        dataset=calib_dataset,
        num_samples=num_samples,
        seq_length=seq_length,
    )
    if calib_data is None:
        del model, tokenizer
        mx.synchronize()
        mx.clear_cache()
        return {}

    embed_fn, layers = _find_model_layers(model)
    if embed_fn is None or layers is None:
        del model, tokenizer
        mx.synchronize()
        mx.clear_cache()
        return {}

    inputs = embed_fn(calib_data)
    inputs, layer_masks, position_ids = _prepare_layer_inputs(
        model, layers, calib_data, inputs, noncausal=_noncausal_attention(config)
    )
    sensitivity = {}

    for layer_idx, block in enumerate(layers):
        layer_mask = layer_masks[layer_idx] if layer_idx < len(layer_masks) else None
        prev_aux = (
            position_ids.get("prev_topk_indices")
            if isinstance(position_ids, dict)
            and position_ids.get("kind") == "glm_moe_dsa"
            else None
        )
        out_baseline, baseline_aux = _forward_layer_result(
            block,
            inputs,
            layer_mask,
            position_ids,
            layer_idx=layer_idx,
        )
        if out_baseline is None:
            continue
        # Materialize the baseline before mutating module weights below.
        # Without this, the lazy graph would resolve baseline against the
        # already-perturbed weights and the MSE would always be ~0.
        mx.eval(out_baseline)

        saved = {}
        for p, m in tree_flatten(block.leaf_modules(), is_leaf=nn.Module.is_module):
            if not hasattr(m, "scales") or not hasattr(m, "weight"):
                continue
            bits = getattr(m, "bits", 4)
            gs = getattr(m, "group_size", 64)
            mode = getattr(m, "mode", "affine")
            # Perturb at the closest valid bit-width below the module's own
            # bits (8→6, 4→3, ...). bits-1 alone silently skipped every
            # 8-bit module (7 is not a valid width), which made the whole
            # measurement a no-op on 8-bit-dominated checkpoints.
            perturb_bits = _perturb_bits_for(bits)
            if perturb_bits is None:
                continue
            w_float = mx.dequantize(
                m.weight,
                m.scales,
                getattr(m, "biases", None),
                group_size=gs,
                bits=bits,
                mode=mode,
            )
            # Affine kernels only ship group sizes 32/64/128, so the module's
            # own size cannot always be reused for the perturbation re-quant.
            perturb_gs = _affine_perturb_group_size(gs, w_float.shape[-1])
            if perturb_gs is None:
                logger.debug(
                    f"Sensitivity perturbation skipped for {p}: no affine group "
                    f"size divides an input dim of {w_float.shape[-1]}"
                )
                continue
            saved[p] = (m.weight, m.scales, getattr(m, "biases", None), bits, mode, gs)
            qw, sc, *rest = mx.quantize(
                w_float, group_size=perturb_gs, bits=perturb_bits, mode="affine"
            )
            m.weight = qw
            m.scales = sc
            m.biases = rest[0] if rest else None
            m.bits = perturb_bits
            m.mode = "affine"
            # The perturbed forward reads group_size off the module, so it has
            # to track the re-quantized layout; the restore below puts the
            # source module's own size back.
            m.group_size = perturb_gs
            # Force re-quant materialization so the next forward sees the
            # perturbed weights instead of the lazy reference to the originals.
            if m.biases is not None:
                mx.eval(m.weight, m.scales, m.biases)
            else:
                mx.eval(m.weight, m.scales)

        if isinstance(position_ids, dict) and position_ids.get("kind") == "glm_moe_dsa":
            position_ids["prev_topk_indices"] = prev_aux
        out_perturbed, _ = _forward_layer_result(
            block,
            inputs,
            layer_mask,
            position_ids,
            layer_idx=layer_idx,
        )

        modules_by_path = dict(
            tree_flatten(block.leaf_modules(), is_leaf=nn.Module.is_module)
        )
        for p, (w, s, b, orig_bits, orig_mode, orig_gs) in saved.items():
            if p in modules_by_path:
                mod = modules_by_path[p]
                mod.weight = w
                mod.scales = s
                if b is not None:
                    mod.biases = b
                elif hasattr(mod, "biases"):
                    del mod.biases
                mod.bits = orig_bits
                mod.mode = orig_mode
                mod.group_size = orig_gs

        if out_perturbed is not None:
            # Cast to float32 first: float16 squared differences overflow
            # easily on long sequences, producing NaN sensitivity scores.
            ob32 = out_baseline.astype(mx.float32)
            op32 = out_perturbed.astype(mx.float32)
            raw_mse = ((ob32 - op32) ** 2).mean()
            out_mag = (ob32**2).mean()
            mse_val = raw_mse / mx.maximum(out_mag, 1e-10)
            mx.eval(mse_val)
            layer = _walk_layer_index(position_ids, layer_idx)
            value = mse_val.item()
            # A layer that runs more than once keeps its worst run.
            if layer in sensitivity:
                value = max(sensitivity[layer], value)
            sensitivity[layer] = value

        if isinstance(position_ids, dict) and position_ids.get("kind") == "glm_moe_dsa":
            position_ids["prev_topk_indices"] = baseline_aux
        _commit_layer_forward_aux(
            position_ids, layer_idx, baseline_aux, fallback=prev_aux
        )
        inputs = out_baseline
        mx.eval(inputs)
        mx.synchronize()
        mx.clear_cache()

    del model, tokenizer
    mx.synchronize()
    mx.clear_cache()

    if sensitivity:
        ranked = sorted(sensitivity.items(), key=lambda x: -x[1])
        logger.info(
            f"oQ{oq_level:g}: proxy sensitivity (descending): "
            + ", ".join(f"L{i}={s:.4f}" for i, s in ranked)
        )

    return sensitivity
