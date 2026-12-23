# SPDX-License-Identifier: Apache-2.0
"""Prefix-cache adapter for Transformers models.

Maps a Transformers ``DynamicCache`` onto the extracted layer states that
``BlockAwarePrefixCache`` stores (oMLX cache class names, mx arrays) and
maps restored oMLX caches back into a ``DynamicCache``.
"""

from __future__ import annotations

import functools
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import mlx.core as mx
import numpy as np
import transformers
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache

from .type_handlers import SizedArraysCache
from .type_registry import CacheTypeRegistry

if TYPE_CHECKING:
    from transformers import cache_utils as hf_cache

try:
    import torch
except ImportError:
    torch = None

MlxCache = KVCache | RotatingKVCache | ArraysCache | SizedArraysCache | CacheList
HostStates = list[tuple["torch.Tensor", ...]]
Exported = tuple[tuple["torch.Tensor", ...], tuple]

_MAMBA1_REASON = "Mamba1 layers cannot resume a prompt from a cached state"
_REFUSED_MODEL_TYPES = {
    "mamba": _MAMBA1_REASON,
    "falcon_mamba": _MAMBA1_REASON,
    "jamba": _MAMBA1_REASON,
    "zamba": _MAMBA1_REASON,
    "deepseek_v4": "DeepSeek V4 compressed attention caches are not supported",
}

_CANARY_TOKENS = 32
_CANARY_MAX_WINDOW = 256


class UnsupportedCacheLayoutError(ValueError):
    """The model's cache cannot be stored in the oMLX prefix cache."""


@dataclass(frozen=True)
class _Attention:
    window: int = 0
    width = 2

    @property
    def class_name(self) -> str:
        return "RotatingKVCache" if self.window else "KVCache"

    @property
    def sliceable(self) -> bool:
        return not self.window

    def make(self) -> MlxCache:
        return RotatingKVCache(max_size=self.window) if self.window else KVCache()

    def export(self, cache: hf_cache.Cache, index: int, token_count: int) -> Exported:
        layer = cache.layers[index]
        if not self.window:
            keys = layer.keys[..., :token_count, :]
            return (keys, layer.values[..., :token_count, :]), ()
        _check_position(self.class_name, layer.cumulative_length, token_count)
        held = layer.keys.shape[-2]
        meta = ("0", str(self.window), str(token_count), str(held))
        return (layer.keys, layer.values), meta

    def restore(
        self,
        cache: hf_cache.Cache,
        index: int,
        tensors: list[torch.Tensor],
        token_count: int,
    ) -> None:
        while len(cache.layers) <= index:
            cache.layers.append(cache.layer_class_to_replicate())
        layer = cache.layers[index]
        layer.lazy_initialization(*tensors)
        layer.keys, layer.values = tensors
        if self.window:
            layer.cumulative_length = token_count


@dataclass(frozen=True)
class _LinearStates:
    slots: tuple[tuple[str, int], ...]
    class_name = "ArraysCache"
    sliceable = False

    @property
    def width(self) -> int:
        return len(self.slots)

    def make(self) -> MlxCache:
        return ArraysCache(len(self.slots))

    def export(self, cache: hf_cache.Cache, index: int, token_count: int) -> Exported:
        layer = cache.layers[index]
        position = int(layer.cumulative_length_linear)
        _check_position(self.class_name, position, token_count)
        return tuple(getattr(layer, name)[slot] for name, slot in self.slots), ()

    def restore(
        self,
        cache: hf_cache.Cache,
        index: int,
        tensors: list[torch.Tensor],
        token_count: int,
    ) -> None:
        layer = cache.layers[index]
        for (name, slot), tensor in zip(self.slots, tensors):
            layer.lazy_initialization(**{name: tensor, "state_idx": slot})
            getattr(layer, name)[slot].copy_(tensor)
            layer.has_previous_state[slot] = True
        layer.cumulative_length_linear.fill_(token_count)


@dataclass(frozen=True)
class _IndexerKeys:
    class_name = "KVCache"
    width = 2
    sliceable = True

    def make(self) -> MlxCache:
        return KVCache()

    def export(self, cache: hf_cache.Cache, index: int, token_count: int) -> Exported:
        keys = cache.layers[index].indexer_keys[:, None, :token_count]
        return (keys, keys[..., :0]), ()

    def restore(
        self,
        cache: hf_cache.Cache,
        index: int,
        tensors: list[torch.Tensor],
        token_count: int,
    ) -> None:
        layer = cache.layers[index]
        keys = tensors[0][:, 0]
        layer.lazy_initialization_indexer(keys)
        layer.indexer_keys = keys


@dataclass(frozen=True)
class _QSAAttention:
    positions_layer: int
    class_name = "TransformersQSAKVCache"
    width = 4
    sliceable = True

    def make(self) -> MlxCache:
        return _empty_cache(self.class_name, self.width)

    def export(self, cache: hf_cache.Cache, index: int, token_count: int) -> Exported:
        attention, _ = _FULL.export(cache, index, token_count)
        index_keys = cache.layers[index].indexer_keys[:, :token_count]
        positions = cache.layers[self.positions_layer].indexer_position_ids
        positions = positions[..., :token_count].transpose(0, 1)
        return (*attention, index_keys, positions), ()

    def restore(
        self,
        cache: hf_cache.Cache,
        index: int,
        tensors: list[torch.Tensor],
        token_count: int,
    ) -> None:
        _FULL.restore(cache, index, tensors[:2], token_count)
        layer = cache.layers[index]
        index_keys, positions = tensors[2:]
        layer.lazy_initialization_indexer(index_keys)
        layer.indexer_keys = index_keys
        if index == self.positions_layer:
            layer.indexer_position_ids = positions.transpose(0, 1)


@dataclass(frozen=True)
class _SparseAttention:
    class_name = "MiniMaxM3KVCache"
    width = 3
    sliceable = True

    def make(self) -> MlxCache:
        return _empty_cache(self.class_name, self.width)

    def export(self, cache: hf_cache.Cache, index: int, token_count: int) -> Exported:
        attention, _ = _FULL.export(cache, index, token_count)
        index_keys = cache.layers[index].idx_keys[..., :token_count, :]
        return (*attention, index_keys), ()

    def restore(
        self,
        cache: hf_cache.Cache,
        index: int,
        tensors: list[torch.Tensor],
        token_count: int,
    ) -> None:
        _FULL.restore(cache, index, tensors[:2], token_count)
        cache.layers[index].idx_keys = tensors[2]


@dataclass(frozen=True)
class _LightningState:
    class_name = "ArraysCache"
    width = 1
    sliceable = False

    def make(self) -> MlxCache:
        return ArraysCache(1)

    def export(self, cache: hf_cache.Cache, index: int, token_count: int) -> Exported:
        return (cache.linear_cache[index],), ()

    def restore(
        self,
        cache: hf_cache.Cache,
        index: int,
        tensors: list[torch.Tensor],
        token_count: int,
    ) -> None:
        cache.set_linear_cache(index, tensors[0])


_Part = (
    _Attention
    | _LinearStates
    | _IndexerKeys
    | _QSAAttention
    | _SparseAttention
    | _LightningState
)
_FULL = _Attention()


class LayerSpec(NamedTuple):
    """oMLX cache of one Transformers cache layer.

    ``parts`` are the pieces of Transformers state the layer stores: one part
    is stored as its own oMLX class, several as the members of a
    ``CacheList``.
    """

    parts: tuple[_Part, ...]

    @property
    def class_name(self) -> str:
        return self.parts[0].class_name if len(self.parts) == 1 else "CacheList"

    def make(self) -> MlxCache:
        if len(self.parts) == 1:
            return self.parts[0].make()
        return CacheList(*(part.make() for part in self.parts))


@dataclass(frozen=True)
class CacheLayout:
    """oMLX cache layer of each Transformers cache layer.

    ``specs`` has one entry per Transformers cache layer, None for a layer
    that holds no cache. ``new_cache()`` returns an empty Transformers cache
    of the model's own class. ``BlockAwarePrefixCache`` takes the layout as
    its model: it only calls ``make_cache()``.
    """

    specs: tuple[LayerSpec | None, ...]
    new_cache: Callable[[], hf_cache.Cache]

    @property
    def layer_cache_types(self) -> list[str]:
        return [spec.class_name for spec in self.specs if spec is not None]

    def make_cache(self) -> list[MlxCache]:
        return [spec.make() for spec in self.specs if spec is not None]


def empty_cache_factory(
    model: transformers.PreTrainedModel,
) -> Callable[[], hf_cache.Cache]:
    """Return the constructor of an empty cache for a loaded Transformers model.

    Raises UnsupportedCacheLayoutError, with a reason a user can read, for
    refused model families and custom cache classes.
    """
    config = model.config
    text_config = config.get_text_config(decoder=True)
    for model_type in (config.model_type, text_config.model_type):
        if model_type in _REFUSED_MODEL_TYPES:
            raise UnsupportedCacheLayoutError(
                f"{model_type}: {_REFUSED_MODEL_TYPES[model_type]}"
            )
    new_cache = functools.partial(transformers.DynamicCache, config=config)
    for module_name in {type(module).__module__ for module in model.modules()}:
        for value in vars(sys.modules[module_name]).values():
            if not (
                isinstance(value, type)
                and issubclass(value, transformers.Cache)
                and value.__module__ == module_name
            ):
                continue
            if value.__name__ != "MiniMaxCache":
                raise UnsupportedCacheLayoutError(
                    f"{config.model_type}: unsupported cache class {value.__name__}"
                )
            new_cache = value
    return new_cache


def describe_cache_layout(model: transformers.PreTrainedModel) -> CacheLayout:
    """Map each cache layer of a loaded Transformers model.

    Runs one token through the model to see which states each layer keeps.
    Torch thread. Raises UnsupportedCacheLayoutError, with a reason a user can
    read, for the models ``empty_cache_factory`` refuses and unmapped layer
    kinds.
    """
    new_cache = empty_cache_factory(model)
    cache = new_cache()
    with torch.inference_mode():
        model(
            input_ids=torch.zeros((1, 1), dtype=torch.long, device=model.device),
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
        )
    positions_layer = next(
        (
            index
            for index, layer in enumerate(cache.layers)
            if isinstance(layer, transformers.DynamicIndexedLayer)
            and layer.indexer_position_ids is not None
        ),
        None,
    )
    lightning = getattr(cache, "linear_cache", [])
    specs = []
    for index in range(len(cache)):
        if index < len(lightning) and isinstance(lightning[index], torch.Tensor):
            specs.append(LayerSpec((_LightningState(),)))
            continue
        layer = cache.layers[index]
        name = type(layer).__name__
        if name not in _LAYER_PARTS:
            raise UnsupportedCacheLayoutError(
                f"{model.config.model_type}: unsupported cache layer {name}"
            )
        parts = _LAYER_PARTS[name](layer, positions_layer)
        specs.append(LayerSpec(parts) if parts else None)
    return CacheLayout(tuple(specs), new_cache)


def _linear_states(layer: hf_cache.LinearAttentionLayer) -> _LinearStates:
    states = (
        ("conv_states", layer.is_conv_states_initialized),
        ("recurrent_states", layer.is_recurrent_states_initialized),
    )
    return _LinearStates(
        tuple(
            (name, slot)
            for slot in range(layer.number_of_states)
            for name, initialized in states
            if initialized[slot]
        )
    )


def _indexed_parts(
    layer: hf_cache.DynamicIndexedLayer, positions_layer: int | None
) -> tuple[_Part, ...]:
    if not layer.is_indexer_initialized:
        return (_FULL,)
    if positions_layer is None:
        return (_FULL, _IndexerKeys())
    return (_QSAAttention(positions_layer),)


_LAYER_PARTS: dict[str, Callable[..., tuple[_Part, ...]]] = {
    "DummyLayer": lambda layer, positions_layer: (),
    "DynamicLayer": lambda layer, positions_layer: (_FULL,),
    "DynamicSlidingWindowLayer": lambda layer, positions_layer: (
        _Attention(layer.sliding_window),
    ),
    "LinearAttentionLayer": lambda layer, positions_layer: (_linear_states(layer),),
    "LinearAttentionAndFullAttentionLayer": lambda layer, positions_layer: (
        _FULL,
        _linear_states(layer),
    ),
    "LinearAttentionAndSlidingWindowAttentionLayer": lambda layer, positions_layer: (
        _Attention(layer.sliding_window),
        _linear_states(layer),
    ),
    "DynamicIndexedLayer": _indexed_parts,
    "MiniMaxM3VLSparseCacheLayer": lambda layer, positions_layer: (_SparseAttention(),),
}


def _empty_cache(class_name: str, width: int) -> MlxCache:
    handler = CacheTypeRegistry.get_handler_by_class_name(class_name)
    return handler.deserialize_state((None,) * width)


def _check_position(class_name: str, position: int, token_count: int) -> None:
    if position != token_count:
        raise ValueError(
            f"{class_name} layer sits at token {position}, not {token_count}"
        )


def export_cache_states(
    cache: hf_cache.DynamicCache,
    layout: CacheLayout,
    token_count: int,
    *,
    include_kv: bool = True,
) -> list[dict[str, Any]]:
    """Copy a live cache into extracted layer states of CPU tensors.

    Torch thread. Attention keys are cut to ``token_count``, or left as the
    empty placeholders of a boundary snapshot when ``include_kv`` is False.
    Sliding and linear layers are copied whole, so they must sit at
    ``token_count``; ValueError otherwise.
    """
    states = []
    for index, spec in enumerate(layout.specs):
        if spec is None:
            continue
        exported = [
            (
                part.export(cache, index, token_count)
                if include_kv or not part.sliceable
                else ((), ())
            )
            for part in spec.parts
        ]
        tensors = [tuple(_to_host(t) for t in part_state) for part_state, _ in exported]
        metas = [meta for _, meta in exported]
        layer = {"class_name": spec.class_name, "cache_type": spec.class_name}
        if len(spec.parts) == 1:
            states.append({**layer, "state": tensors[0], "meta_state": metas[0]})
            continue
        names = [part.class_name for part in spec.parts]
        states.append(
            {
                **layer,
                "state": tensors if any(tensors) else (),
                "meta_state": (names, metas),
                "sub_class_names": names,
            }
        )
    return states


def states_to_mlx(states: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Turn exported layer states into evaluated mx arrays. MLX thread."""
    converted = [
        {
            **layer,
            "state": (
                [tuple(_to_mx(t) for t in member) for member in layer["state"]]
                if isinstance(layer["state"], list)
                else tuple(_to_mx(t) for t in layer["state"])
            ),
        }
        for layer in states
    ]
    mx.eval([array for layer in converted for array in _flat(layer["state"])])
    return converted


def restored_to_host(caches: list[MlxCache]) -> HostStates:
    """Copy reconstructed oMLX caches into CPU tensors. MLX thread."""
    return [
        tuple(
            _to_torch(array)
            for array in _flat(
                CacheTypeRegistry.get_handler_for_object(cache).serialize_state(cache)
            )
        )
        for cache in caches
    ]


def import_cache_states(
    model: transformers.PreTrainedModel,
    layout: CacheLayout,
    restored: HostStates,
    token_count: int,
) -> hf_cache.DynamicCache:
    """Build a cache at ``token_count`` from restored CPU tensors.

    Torch thread. Linear-attention states are copied into buffers the cache
    owns, because Transformers updates them in place.
    """
    cache = layout.new_cache()
    present = [
        (index, spec) for index, spec in enumerate(layout.specs) if spec is not None
    ]
    for (index, spec), host in zip(present, restored):
        tensors = [tensor.to(model.device) for tensor in host]
        for part in spec.parts:
            part.restore(cache, index, tensors[: part.width], token_count)
            tensors = tensors[part.width :]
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
    through the adapter (CPU tensors, mx arrays, oMLX cache objects and
    back). Returns the first difference in logits or final cache state, or
    None when every value is identical. The prompt crosses sliding windows of
    up to 256 tokens; wider windows resume inside the window, which moves the
    same fields (held keys and cumulative length). Torch thread;
    ``on_mlx_thread(fn)`` runs ``fn`` on the MLX thread and returns its
    result.
    """
    windows = [
        part.window
        for spec in layout.specs
        if spec is not None
        for part in spec.parts
        if isinstance(part, _Attention) and 0 < part.window <= _CANARY_MAX_WINDOW
    ]
    split = max([_CANARY_TOKENS, *(window + 1 for window in windows)])
    bounds = [(0, split), (split, split + 1), (split + 1, split + 1 + _CANARY_TOKENS)]
    vocab_size = model.config.get_text_config().vocab_size
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(vocab_size, (1, bounds[-1][1]), generator=generator)
    ids = ids.to(model.device)

    with torch.inference_mode():
        cache_a = layout.new_cache()
        logits_a = [_last_logits(model, ids, cache_a, bound) for bound in bounds]
        cache_b = layout.new_cache()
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
            torch.equal(a, b)
            for a, b in zip(_flat(layer_a["state"]), _flat(layer_b["state"]))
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


def _flat(state: tuple | list) -> Iterator[Any]:
    for element in state:
        if isinstance(element, (list, tuple)):
            yield from element
        else:
            yield element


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
