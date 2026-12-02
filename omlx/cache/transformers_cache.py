# SPDX-License-Identifier: Apache-2.0
"""Prefix-cache adapter for Transformers models.

Maps a Transformers ``DynamicCache`` onto the extracted layer states that
``BlockAwarePrefixCache`` stores (mlx-lm cache class names, mx arrays) and
maps restored mlx-lm caches back into a ``DynamicCache``.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import mlx.core as mx
import numpy as np
import transformers
from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache

from .type_handlers import SizedArraysCache
from .type_registry import CacheTypeRegistry

try:
    import torch
    from transformers import cache_utils as hf_cache
except ImportError:
    torch = None
    hf_cache = None

MlxCache = KVCache | RotatingKVCache | ArraysCache | SizedArraysCache
HostStates = list[tuple["torch.Tensor", ...]]

_MAMBA1_REASON = "Mamba1 layers cannot resume a prompt from a cached state"
_REFUSED_MODEL_TYPES = {
    "mamba": _MAMBA1_REASON,
    "falcon_mamba": _MAMBA1_REASON,
    "jamba": _MAMBA1_REASON,
    "deepseek_v4": "DeepSeek V4 compressed attention caches are not supported",
}

_MLX_CACHES: dict[str, Callable[[int], MlxCache]] = {
    "KVCache": lambda _size: KVCache(),
    "RotatingKVCache": lambda size: RotatingKVCache(max_size=size),
    "ArraysCache": ArraysCache,
}

_CANARY_TOKENS = 32
_CANARY_MAX_WINDOW = 256


class UnsupportedCacheLayoutError(ValueError):
    """The model's cache cannot be stored in the oMLX prefix cache."""


class LayerSpec(NamedTuple):
    """oMLX cache class of one Transformers cache layer.

    ``size`` is the window of a sliding layer and the array count of a
    linear-attention layer.
    """

    class_name: str
    size: int = 0


@dataclass(frozen=True)
class CacheLayout:
    """oMLX cache layer of each Transformers cache layer.

    ``specs`` has one entry per ``DynamicCache`` layer, None for a layer that
    holds no cache. ``BlockAwarePrefixCache`` takes the layout as its model:
    it only calls ``make_cache()``.
    """

    specs: tuple[LayerSpec | None, ...]

    @property
    def layer_cache_types(self) -> list[str]:
        return [spec.class_name for spec in self.specs if spec is not None]

    def make_cache(self) -> list[MlxCache]:
        return [
            _MLX_CACHES[spec.class_name](spec.size)
            for spec in self.specs
            if spec is not None
        ]


def describe_cache_layout(model: transformers.PreTrainedModel) -> CacheLayout:
    """Map each cache layer of a loaded Transformers model.

    Raises UnsupportedCacheLayoutError, with a reason a user can read, for refused
    model families, custom cache classes and unmapped layer kinds.
    """
    config = model.config
    text_config = config.get_text_config(decoder=True)
    for model_type in (config.model_type, text_config.model_type):
        if model_type in _REFUSED_MODEL_TYPES:
            raise UnsupportedCacheLayoutError(
                f"{model_type}: {_REFUSED_MODEL_TYPES[model_type]}"
            )
    for module_name in {type(module).__module__ for module in model.modules()}:
        for value in vars(sys.modules[module_name]).values():
            if (
                isinstance(value, type)
                and issubclass(value, hf_cache.Cache)
                and value.__module__ == module_name
            ):
                raise UnsupportedCacheLayoutError(
                    f"{config.model_type}: unsupported cache class {value.__name__}"
                )
    layer_types, layer_kwargs = hf_cache.get_layer_types_and_kwargs(text_config)
    return CacheLayout(
        tuple(
            _layer_spec(config.model_type, layer_type, kwargs)
            for layer_type, kwargs in zip(layer_types, layer_kwargs)
        )
    )


def _layer_spec(model_type: str, layer_type: str, kwargs: dict) -> LayerSpec | None:
    layer_class = hf_cache.DYNAMIC_LAYER_TYPE_MAPPING.get(layer_type)
    if layer_class is hf_cache.DummyLayer:
        return None
    if layer_class is hf_cache.DynamicLayer:
        return LayerSpec("KVCache")
    if layer_class is hf_cache.DynamicSlidingWindowLayer:
        return LayerSpec("RotatingKVCache", kwargs["sliding_window"])
    if layer_class is hf_cache.LinearAttentionLayer and kwargs["number_of_states"] == 1:
        return LayerSpec("ArraysCache", 1 if layer_type == "conv" else 2)
    name = layer_class.__name__ if layer_class is not None else layer_type
    raise UnsupportedCacheLayoutError(f"{model_type}: unsupported cache layer {name}")


def export_cache_states(
    cache: hf_cache.DynamicCache,
    layout: CacheLayout,
    token_count: int,
    *,
    include_kv: bool = True,
) -> list[dict[str, Any]]:
    """Copy a live cache into extracted layer states of CPU tensors.

    Torch thread. Full-attention layers are cut to ``token_count``, or left
    as the empty placeholders of a boundary snapshot when ``include_kv`` is
    False. Sliding and linear layers are copied whole, so they must sit at
    ``token_count``; ValueError otherwise.
    """
    states = []
    for layer, spec in zip(cache.layers, layout.specs):
        if spec is None:
            continue
        position = token_count
        meta: tuple[str, ...] = ()
        if spec.class_name == "ArraysCache":
            position = int(layer.cumulative_length_linear)
            state = (layer.conv_states[0], layer.recurrent_states[0])[: spec.size]
        elif spec.class_name == "RotatingKVCache":
            position = layer.cumulative_length
            state = (layer.keys, layer.values)
            held = layer.keys.shape[-2]
            meta = ("0", str(spec.size), str(position), str(held))
        elif include_kv:
            state = (
                layer.keys[..., :token_count, :],
                layer.values[..., :token_count, :],
            )
        else:
            state = ()
        if position != token_count:
            raise ValueError(
                f"{spec.class_name} layer sits at token {position}, not {token_count}"
            )
        states.append(
            {
                "state": tuple(_to_host(tensor) for tensor in state),
                "meta_state": meta,
                "class_name": spec.class_name,
                "cache_type": spec.class_name,
            }
        )
    return states


def states_to_mlx(states: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Turn exported layer states into evaluated mx arrays. MLX thread."""
    converted = [
        {**layer, "state": tuple(_to_mx(tensor) for tensor in layer["state"])}
        for layer in states
    ]
    mx.eval([array for layer in converted for array in layer["state"]])
    return converted


def restored_to_host(caches: list[MlxCache]) -> HostStates:
    """Copy reconstructed mlx-lm caches into CPU tensors. MLX thread."""
    return [
        tuple(
            _to_torch(array)
            for array in CacheTypeRegistry.get_handler_for_object(
                cache
            ).serialize_state(cache)
        )
        for cache in caches
    ]


def import_cache_states(
    model: transformers.PreTrainedModel,
    layout: CacheLayout,
    restored: HostStates,
    token_count: int,
) -> hf_cache.DynamicCache:
    """Build a ``DynamicCache`` at ``token_count`` from restored CPU tensors.

    Torch thread. Linear-attention states are copied into buffers the cache
    owns, because Transformers updates them in place.
    """
    cache = hf_cache.DynamicCache(config=model.config)
    tensors = iter(restored)
    for layer, spec in zip(cache.layers, layout.specs):
        if spec is None:
            continue
        state = [tensor.to(model.device) for tensor in next(tensors)]
        layer.lazy_initialization(*state)
        if spec.class_name == "ArraysCache":
            buffers = (layer.conv_states[0], layer.recurrent_states[0])
            for buffer, tensor in zip(buffers, state):
                buffer.copy_(tensor)
            layer.has_previous_state[0] = True
            layer.cumulative_length_linear.fill_(token_count)
            continue
        layer.keys, layer.values = state
        if spec.class_name == "RotatingKVCache":
            layer.cumulative_length = token_count
    return cache


def numerics_revision(model: transformers.PreTrainedModel) -> str:
    """Name what makes torch-computed cache blocks differ between runs."""
    return (
        f"transformers-{transformers.__version__},torch-{torch.__version__},"
        f"{model.device.type},{model.dtype},{model.config._attn_implementation}"
    )


def verify_cache_round_trip(
    model: transformers.PreTrainedModel,
    layout: CacheLayout,
    *,
    on_mlx_thread: Callable[[Callable[[], HostStates]], HostStates],
) -> str | None:
    """Check that a cache survives the adapter bit for bit.

    Prefills a synthetic prompt twice with the same chunk boundaries: once
    into one cache, and once resuming at each boundary from a cache moved
    through the adapter (CPU tensors, mx arrays, mlx-lm cache objects and
    back). Returns the first difference in logits or final cache state, or
    None when every value is identical. The prompt crosses sliding windows of
    up to 256 tokens; wider windows resume inside the window, which moves the
    same fields (held keys and cumulative length). Torch thread;
    ``on_mlx_thread(fn)`` runs ``fn`` on the MLX thread and returns its
    result.
    """
    windows = [
        spec.size
        for spec in layout.specs
        if spec is not None
        and spec.class_name == "RotatingKVCache"
        and spec.size <= _CANARY_MAX_WINDOW
    ]
    split = max([_CANARY_TOKENS, *(window + 1 for window in windows)])
    bounds = [(0, split), (split, split + 1), (split + 1, split + 1 + _CANARY_TOKENS)]
    vocab_size = model.config.get_text_config().vocab_size
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(vocab_size, (1, bounds[-1][1]), generator=generator)
    ids = ids.to(model.device)

    with torch.inference_mode():
        cache_a = hf_cache.DynamicCache(config=model.config)
        logits_a = [_last_logits(model, ids, cache_a, bound) for bound in bounds]
        cache_b = hf_cache.DynamicCache(config=model.config)
        _last_logits(model, ids, cache_b, bounds[0])
        for step, (start, end) in enumerate(bounds[1:], 1):
            states = export_cache_states(cache_b, layout, start)
            restored = on_mlx_thread(lambda states=states: _mlx_round_trip(states))
            cache_b = import_cache_states(model, layout, restored, start)
            logits_b = _last_logits(model, ids, cache_b, (start, end))
            if not torch.equal(logits_a[step], logits_b):
                diff = (logits_a[step].float() - logits_b.float()).abs().max()
                return f"logits after resuming at token {start} differ by {diff.item()}"

    total = bounds[-1][1]
    final_a = export_cache_states(cache_a, layout, total)
    final_b = export_cache_states(cache_b, layout, total)
    for index, (layer_a, layer_b) in enumerate(zip(final_a, final_b)):
        if layer_a["meta_state"] != layer_b["meta_state"] or not all(
            torch.equal(a, b) for a, b in zip(layer_a["state"], layer_b["state"])
        ):
            return (
                f"cache layer {index} ({layer_a['class_name']}) differs after resuming"
            )
    return None


def _mlx_round_trip(states: list[dict[str, Any]]) -> HostStates:
    caches = [
        CacheTypeRegistry.get_handler_by_class_name(
            layer["class_name"]
        ).deserialize_state(layer["state"], layer["meta_state"])
        for layer in states_to_mlx(states)
    ]
    return restored_to_host(caches)


def _last_logits(
    model: transformers.PreTrainedModel,
    ids: torch.Tensor,
    cache: hf_cache.DynamicCache,
    bound: tuple[int, int],
) -> torch.Tensor:
    start, end = bound
    output = model(
        input_ids=ids[:, start:end], cache=cache, use_cache=True, logits_to_keep=1
    )
    return output.logits[:, -1]


def _to_host(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to("cpu", copy=True, memory_format=torch.contiguous_format)


def _to_mx(tensor: torch.Tensor) -> mx.array:
    if tensor.dtype == torch.bfloat16:
        return mx.array(tensor.view(torch.uint16).numpy()).view(mx.bfloat16)
    return mx.array(tensor.numpy())


def _to_torch(array: mx.array) -> torch.Tensor:
    if array.dtype == mx.bfloat16:
        return torch.from_numpy(np.array(array.view(mx.uint16))).view(torch.bfloat16)
    return torch.from_numpy(np.array(array))
