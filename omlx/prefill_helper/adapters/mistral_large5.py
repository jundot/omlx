# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5 / NemoChonk (mistral_large5): split at any layer.

The wide-residual streams ``h`` [B, L, streams, hidden] cross the cut. A
gated-linear (GDP) layer sends its conv window and recurrent state whole; a
full-attention layer sends the K/V rows the chunk appended, and an indexer
layer its index-key rows too. The shared top-k ids travel on the boundary
when an indexer layer below the cut feeds a shared-selection layer above it.
Attention is NoPE and GDP has no positions, so no rope/position delta is
needed. Vision and the MTP head stay on this Mac.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import ArraysCache, CacheList

from ...patches.mistral_large5 import loading as mistral_loading
from ...patches.mlx_lm_mtp import prompt_priming
from ...utils.model_loading import maybe_apply_pre_load_patches
from ..adapter import Arrays, Capture, HostArrays, StageAdapter, language_tensor

logger = logging.getLogger(__name__)


def _layers(lm: Any) -> list:
    return lm.model.layers


def _is_linear(layer: Any) -> bool:
    return bool(getattr(layer, "is_linear_attention", False))


def _needs_shared_topk(lm: Any, after: int) -> bool:
    """Whether the first full-attention layer above the cut has no indexer."""
    specs = getattr(getattr(lm, "model", None), "specs", None)
    if not specs:
        return True
    for spec in specs[after:]:
        if getattr(spec, "mixer_type", None) == "full_attention":
            return not getattr(spec, "has_indexer", False)
    return False


def _offset(item: Any) -> int:
    if isinstance(item, ArraysCache):
        return 0
    if isinstance(item, CacheList) or hasattr(item, "caches"):
        return int(getattr(item[0], "offset", 0) or 0)
    return int(getattr(item, "offset", 0) or 0)


def _run_layers(
    streams: mx.array,
    layers: list,
    cache: list,
    shared_topk: mx.array | None = None,
) -> tuple[mx.array, mx.array | None]:
    """Run ``layers`` on the streams with the masks the model-level forward uses."""
    sample = streams[:, :, 0]
    attention = next(
        ((layer, c) for layer, c in zip(layers, cache) if not _is_linear(layer)),
        None,
    )
    linear = next(
        ((layer, c) for layer, c in zip(layers, cache) if _is_linear(layer)), None
    )
    fa_mask = None
    if attention is not None:
        item = attention[1]
        kv = item[0] if isinstance(item, CacheList) or hasattr(item, "caches") else item
        fa_mask = create_attention_mask(sample, kv)
    ssm_mask = create_ssm_mask(sample, linear[1]) if linear is not None else None
    for layer, item in zip(layers, cache):
        streams, shared_topk = layer(
            streams,
            mask=ssm_mask if _is_linear(layer) else fa_mask,
            cache=item,
            shared_topk_idx=shared_topk,
        )
    return streams, shared_topk


def _full_state(i: int, item: Any, since: int) -> Arrays:
    out: Arrays = {}
    if isinstance(item, CacheList) or hasattr(item, "caches"):
        kv, index = item[0], item[1]
    else:
        kv, index = item, None
    if kv.keys is not None and kv.offset > since:
        out[f"{i}.k"] = kv.keys[..., since : kv.offset, :]
        out[f"{i}.v"] = kv.values[..., since : kv.offset, :]
    if index is not None and index.keys is not None and index.offset > since:
        out[f"{i}.ik"] = index.keys[..., since : index.offset, :]
    return out


def _cache_state(i: int, item: Any, since: int) -> Arrays:
    if isinstance(item, ArraysCache):
        out: Arrays = {}
        if item[0] is not None:
            out[f"{i}.conv"] = item[0]
        if item[1] is not None:
            out[f"{i}.rec"] = item[1]
        return out
    return _full_state(i, item, since)


class MistralLarge5Adapter(StageAdapter):
    model_types = ("mistral_large5",)
    contract = 1

    def layer_count(self, lm: Any) -> int:
        return len(_layers(lm))

    def resident(self, tensor: str) -> bool:
        # The embedding and the layers; the head, final norm/readout, vision
        # and the Lightning MTP head stay on this Mac.
        return (
            language_tensor(tensor)
            and ".mtp." not in tensor
            and (".layers." in tensor or ".embed_tokens." in tensor)
        )

    def keep_first(self, lm: Any, k: int) -> None:
        lm.model.layers = _layers(lm)[:k]
        for name in ("lm_head", "mtp"):
            if name in lm:
                del lm[name]
        for name in ("norm", "wide_residual_readout"):
            if name in lm.model:
                del lm.model[name]

    @contextmanager
    def use_first(self, lm: Any, k: int):
        layers = _layers(lm)
        lm.model.layers = layers[:k]
        try:
            yield
        finally:
            lm.model.layers = layers

    def load_first(self, path: str, k: int, a8_min_tokens: int | None = None) -> Any:
        del a8_min_tokens
        maybe_apply_pre_load_patches(path, None, for_vlm=True)
        model, _ = mistral_loading.load(
            path,
            lazy=True,
            load_vision=False,
            load_mtp=False,
            keep_layers=k,
            with_processor=False,
        )
        lm = model.language_model
        self.keep_first(lm, k)
        mx.eval(lm.parameters())
        return lm

    def run_first(
        self,
        lm: Any,
        cache: list,
        tokens: mx.array,
        next_tokens: int,
        inputs: HostArrays | None = None,
        capture: Capture | None = None,
    ) -> tuple[Arrays, Arrays]:
        del next_tokens, inputs
        before = [_offset(item) for item in cache]
        h = lm.model.embed_tokens(tokens)
        streams = mx.broadcast_to(
            mx.expand_dims(h, axis=-2),
            (h.shape[0], h.shape[1], lm.model.num_residual_streams, h.shape[2]),
        )
        streams, shared_topk = _run_layers(streams, _layers(lm), cache)
        state: Arrays = {}
        for i, item in enumerate(cache):
            state.update(_cache_state(i, item, before[i]))
        boundary: Arrays = {"h": streams}
        keep_topk = shared_topk is not None and _needs_shared_topk(lm, len(_layers(lm)))
        if keep_topk:
            boundary["topk"] = shared_topk
        arrays = [boundary["h"], *state.values()]
        if keep_topk:
            arrays.append(shared_topk)
        mx.eval(arrays, list(capture.out.values()) if capture else [])
        return boundary, state

    def run_rest(
        self,
        prefill: Callable[..., Any],
        lm: Any,
        cache: list,
        tokens: mx.array,
        k: int,
        boundary: Arrays,
        state: Arrays,
        capture: Capture | None = None,
        **kwargs: Any,
    ) -> Any:
        del prefill, tokens, state, kwargs
        streams, _ = _run_layers(
            boundary["h"],
            _layers(lm)[k:],
            cache[k:],
            shared_topk=boundary.get("topk"),
        )
        if capture is not None:
            return streams
        if not prompt_priming.capture_eligible(lm, cache):
            return None
        return lm.model.wide_residual_readout.read_normed(streams, lm.model.norm)

    def apply_state(self, cache: list, k: int, state: Arrays) -> None:
        for i in range(k):
            item = cache[i]
            if isinstance(item, ArraysCache):
                conv = state.get(f"{i}.conv")
                rec = state.get(f"{i}.rec")
                if conv is not None:
                    item[0] = conv
                if rec is not None:
                    item[1] = rec
            elif isinstance(item, CacheList) or hasattr(item, "caches"):
                keys = state.get(f"{i}.k")
                if keys is not None and keys.shape[2]:
                    item[0].update_and_fetch(keys, state[f"{i}.v"])
                index_keys = state.get(f"{i}.ik")
                if index_keys is not None and index_keys.shape[2]:
                    zeros = mx.zeros((*index_keys.shape[:3], 0), dtype=index_keys.dtype)
                    item[1].update_and_fetch(index_keys, zeros)
            else:
                keys = state.get(f"{i}.k")
                if keys is not None and keys.shape[2]:
                    item.update_and_fetch(keys, state[f"{i}.v"])

    def finish_chunk(self, lm: Any, tokens: mx.array, output: Any, cache: list) -> None:
        if output is None:
            return
        try:
            prompt_priming.maybe_capture(lm, tokens, output, cache)
        except Exception:
            logger.debug("MTP prompt-priming capture failed", exc_info=True)

    def prefix_state(self, cache: list, k: int) -> Arrays:
        state: Arrays = {}
        for i in range(k):
            state.update(_cache_state(i, cache[i], 0))
        if state:
            mx.eval(list(state.values()))
        return state

    def load_prefix(self, cache: list, state: Arrays) -> None:
        self.apply_state(cache, len(cache), state)
