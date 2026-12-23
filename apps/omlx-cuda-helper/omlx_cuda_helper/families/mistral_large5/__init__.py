# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5 / NemoChonk (``mistral_large5``): planning without a GPU library.

The wide-residual streams and the per-layer GDP/KV/indexer state cross the
cut; the embedding and the layers stay on the helper, the head, final norm,
vision tower and MTP head stay on the host.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ... import checkpoint

CONTRACT = 1
FIRST_STAGE_MIN = 1
PACKS_WEIGHTS = True

_MIXERS = {"M": "linear_attention", "*": "full_attention"}
_FFNS = {"-": "dense", "E": "moe"}
_BYTES = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "U64": 8,
    "I32": 4,
    "U32": 4,
    "I16": 2,
    "U16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


def resident(tensor: str) -> bool:
    """Whether a helper loads this tensor: language layers and the embedding."""
    name = tensor.removeprefix("model.")
    return (
        name.startswith("language_model.")
        and ".mtp." not in name
        and (".layers." in name or ".embed_tokens." in name)
    )


def text_config(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("text_config") or config


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str]]:
    """Split a Mistral Large 5 hybrid layer pattern into mixer and FFN lists."""
    mixers: list[str] = []
    ffns: list[str] = []
    for index, symbol in enumerate(pattern):
        if symbol in _MIXERS:
            mixers.append(_MIXERS[symbol])
            ffns.append("none")
        elif symbol in _FFNS and ffns and ffns[-1] == "none":
            ffns[-1] = _FFNS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern "
                f"{pattern!r}: blocks are a mixer (M or *) and at most one FFN (- or E)."
            )
    return mixers, ffns


def needs_shared_topk(specs: list[tuple[str, str, bool, bool]], after: int) -> bool:
    """Whether the first full-attention layer above ``after`` lacks an indexer."""
    for mixer, _ffn, _sparse, has_indexer in specs[after:]:
        if mixer == "full_attention":
            return not has_indexer
    return False


def layer_specs(
    text: dict[str, Any],
) -> list[tuple[str, str, bool, bool]]:
    """(mixer, ffn, use_sparse, has_indexer) for each layer."""
    layer_types = text.get("layer_types")
    ffn_types = text.get("ffn_layer_types")
    if not layer_types or not ffn_types:
        pattern = text.get("hybrid_layer_pattern")
        if not pattern:
            raise ValueError(
                "mistral_large5 config needs hybrid_layer_pattern or "
                "layer_types/ffn_layer_types"
            )
        layer_types, ffn_types = parse_hybrid_layer_pattern(pattern)
    count = len(layer_types)
    if len(ffn_types) < count:
        raise ValueError("ffn_layer_types is shorter than layer_types")
    use_dsa = text.get("index_topk") is not None
    index_pattern = list(text.get("index_topk_pattern") or [])
    if not index_pattern and use_dsa:
        index_pattern = [
            "F" if kind == "full_attention" else "D" for kind in layer_types
        ]
    specs = []
    for index, mixer in enumerate(layer_types):
        if not use_dsa or mixer != "full_attention":
            sparse = False
            has_indexer = False
        elif index < len(index_pattern):
            mode = index_pattern[index]
            sparse = mode in ("F", "S")
            has_indexer = mode == "F"
        else:
            sparse = True
            has_indexer = True
        specs.append((mixer, ffn_types[index], sparse, has_indexer))
    return specs


def plan(model_dir: str | Path, packed_weights: bool = False) -> tuple[int, list[int]]:
    """(bytes outside the layers, bytes per layer) a stage holds on its GPU."""
    config = checkpoint.load_config(model_dir)
    shared, layers = checkpoint.memory_plan(model_dir, resident)
    index = checkpoint.tensors(model_dir)
    for name, weight in index.items():
        if not resident(name) or not name.endswith(".weight"):
            continue
        layer = checkpoint.layer_of(name)
        if layer is None or len(weight.shape) != 2:
            # The embedding stays packed; a 3-D expert bank stays as stored.
            continue
        base = name.removesuffix(".weight")
        if f"{base}.scales" not in index:
            continue
        quant = checkpoint.quantization(config, base)
        if quant is None or (packed_weights and checkpoint.packable(quant)):
            continue
        mode = quant.get("mode", "affine")
        target = _BYTES.get(index[f"{base}.scales"].dtype, 2) if mode == "affine" else 2
        bits = int(quant["bits"])
        dense = weight.shape[0] * (weight.shape[1] * 32 // bits) * target
        parts = [
            index[f"{base}.{p}"] for p in ("scales", "biases") if f"{base}.{p}" in index
        ]
        growth = dense - weight.nbytes - sum(part.nbytes for part in parts)
        if layer < len(layers):
            layers[layer] += growth
        else:
            shared += growth
    return shared, layers
