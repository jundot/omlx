# SPDX-License-Identifier: Apache-2.0
"""Planning surface shared by the Qwen3.5 dense and MoE families.

Both families share one checkpoint layout: the same ``language_model.`` tree
holds the embedding and the layers, and the layer kinds come from the same
``text_config``. A family's ``__init__`` re-exports this module, so it must
stay importable without a GPU library — it reads only the safetensors headers
and ``config.json``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .. import checkpoint

CONTRACT = 1
FIRST_STAGE_MIN = 1
# Both families keep affine weights packed when that holds more layers.
PACKS_WEIGHTS = True


def resident(tensor: str) -> bool:
    """Whether a helper loads this tensor: the embedding and the layers."""
    name = tensor.removeprefix("model.")
    return (
        name.startswith("language_model.")
        and ".mtp." not in name
        and (".layers." in name or ".embed_tokens." in name)
    )


def text_config(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("text_config") or config


def linear_layers(text: dict[str, Any]) -> list[bool]:
    """Whether each layer is a gated delta net; the others are attention."""
    kinds = text.get("layer_types")
    if kinds:
        return [kind == "linear_attention" for kind in kinds]
    interval = text.get("full_attention_interval", 4)
    return [(i + 1) % interval != 0 for i in range(text["num_hidden_layers"])]


def check_layout(tensors: dict[str, Any]) -> None:
    """Refuse a checkpoint that is not in the MLX layout.

    A Hugging Face checkpoint keeps its conv taps on another axis and its
    norm gains minus one; the host converts them while it loads.
    """
    if not any(name.startswith("language_model.model.layers.") for name in tensors):
        raise ValueError("Only checkpoints converted to the MLX layout are supported")


def plan(model_dir: str | Path, packed_weights: bool = False) -> tuple[int, list[int]]:
    """(bytes outside the layers, bytes per layer) a helper holds, keeping
    affine weights packed with ``packed_weights``."""
    config = checkpoint.load_config(model_dir)
    check_layout(checkpoint.tensors(model_dir))
    shared, layers = checkpoint.memory_plan(model_dir, resident)
    # An unpacked linear takes its dense 16-bit size. The embedding stays packed.
    index = checkpoint.tensors(model_dir)
    for name, weight in index.items():
        base = name.removesuffix(".weight")
        layer = checkpoint.layer_of(name)
        growth = checkpoint.trellis_growth(index, name)
        if growth is not None:
            if layer is not None and resident(name) and not packed_weights:
                layers[layer] += growth
            continue
        if base == name or layer is None or not resident(name):
            continue
        # An expert bank is 3-D [experts, out, in]; unpacking one to dense
        # 16-bit would multiply the memory estimate by the expert count.
        if len(weight.shape) != 2:
            continue
        signs = index.get(f"{base}.{checkpoint.OQH_SIGNS}")
        if signs is not None:
            # oQh: dense weight [N, K]; only the signs stay next to it.
            parts = ("rscale", "oqh_scales", "oqh_biases")
            packed = [t for p in parts if (t := index.get(f"{base}.{p}")) is not None]
            dense = weight.shape[0] * math.prod(signs.shape) * 2
            layers[layer] += dense - weight.nbytes - sum(t.nbytes for t in packed)
            continue
        if f"{base}.scales" not in index:
            continue
        # The floating point modes have no biases.
        stored = ("scales", "biases")
        packed = [t for p in stored if (t := index.get(f"{base}.{p}")) is not None]
        quant = checkpoint.quantization(config, base)
        if quant is None:
            continue
        if packed_weights and checkpoint.packable(quant):
            continue
        dense = weight.shape[0] * (weight.shape[1] * 32 // quant["bits"]) * 2
        layers[layer] += dense - weight.nbytes - sum(t.nbytes for t in packed)
    return shared, layers
