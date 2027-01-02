# SPDX-License-Identifier: Apache-2.0
"""Ling 3.3 Flash (bailing_moe_v3_vl): split at any layer up to the draft's first.

Only the hidden state [B, L, hidden] crosses the cut. A linear-attention layer
sends its four cache slots whole each chunk, an attention layer the cache rows
the chunk added: the latent and rotary key and the index features.

The DSpark draft reads layers on this Mac. The helper ends at the first of them
at the latest, whose output is then the boundary.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import ArraysCache
from mlx_lm.utils import load_model

from ...patches.bailing_moe_v3_vl import (
    LING_DSPARK_TAPS,
    MODEL_TYPE,
    is_ling_dspark_target,
)
from ...patches.bailing_moe_v3_vl import model as ling
from ...patches.mlx_lm_mtp import deepseek_v4_dspark, prompt_priming
from ...utils.layer_pipeline import LayerPipeline
from ...utils.model_loading import maybe_apply_pre_load_patches
from ..adapter import Arrays, Capture, HostArrays, StageAdapter, layer_tensors


def _layers(lm: Any) -> list:
    return lm.model.layers


def _run_layers(
    h: mx.array,
    layers: list,
    cache: list,
    first: int = 0,
    capture: Capture | None = None,
) -> Iterator[mx.array]:
    masks: dict[bool, mx.array | None] = {}
    pipeline = (
        LayerPipeline(on_evaluated=mx.clear_cache, lazy_last=True)
        if h.shape[1] >= 256
        else None
    )
    for i, (layer, c) in enumerate(zip(layers, cache), first):
        if layer.is_global not in masks:
            masks[layer.is_global] = (
                create_attention_mask(h, c, return_array=True)
                if layer.is_global
                else create_ssm_mask(h, c)
            )
        h = layer(h, masks[layer.is_global], c)
        if capture is not None:
            capture.take(i, h)
        if pipeline is not None:
            pipeline.push(h, c.state)
            if layer is layers[-1]:
                pipeline.drain()
        yield h


def _cache_state(i: int, item: Any, since: int = 0) -> Arrays:
    if isinstance(item, ArraysCache):
        return {f"{i}.{slot}": value for slot, value in enumerate(item.cache)}
    rows = slice(since, item.offset)
    return {f"{i}.k": item.keys[:, :, rows], f"{i}.v": item.values[:, :, rows]}


def _fuse_without_keeping_a_copy(attention: Any) -> None:
    names = ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj", "b_proj")
    projections, fuse = [attention[n] for n in names], attention._fused_in_proj

    def project(x: mx.array, *args: Any) -> Any:
        held = [dict(projection) for projection in projections]
        out = fuse(x, *args)
        for projection, weights in zip(projections, held):
            projection.update(weights)
        object.__setattr__(attention, "_fused_in_bank", None)
        return out

    attention._fused_in_proj = project


class LingAdapter(StageAdapter):
    model_types = (MODEL_TYPE,)
    contract = 1
    streams_layers = True

    def serves(self, engine_type: str | None, model_path: str | Path | None) -> bool:
        try:
            config = json.loads((Path(model_path) / "config.json").read_text())
        except (OSError, TypeError, ValueError):
            return False
        converted = "quantization" in config
        return engine_type == "vlm" and converted and is_ling_dspark_target(config)

    def layer_count(self, lm: Any) -> int:
        return len(_layers(lm))

    def split_limit(self, n_layers: int) -> int:
        return LING_DSPARK_TAPS[0] + 1

    def resident(self, tensor: str) -> bool:
        return tensor.startswith(("model.word_embeddings.", "model.layers."))

    def keep_first(self, lm: Any, k: int) -> None:
        lm.model.layers = _layers(lm)[:k]
        for module, names in (
            (lm, ("lm_head", "linear_proj")),
            (lm.model, ("visual", "norm")),
        ):
            for name in names:
                module.pop(name, None)

    @contextmanager
    def use_first(self, lm: Any, k: int):
        layers = _layers(lm)
        lm.model.layers = layers[:k]
        try:
            yield
        finally:
            lm.model.layers = layers

    def load_first(
        self, path: str, k: int, a8_min_tokens: int | None = None, stream: Any = None
    ) -> Any:
        maybe_apply_pre_load_patches(path, None, for_vlm=True)
        adapter = self

        class First(ling.Model):
            def sanitize(self, weights: dict) -> dict:
                layers = layer_tensors(adapter, weights)
                later = {n for i in layers if i >= k for n in layers[i].values()}
                held = {
                    name: value
                    for name, value in weights.items()
                    if adapter.resident(name) and name not in later
                }
                out = super().sanitize(held)
                adapter.keep_first(self, k)
                return out

        lm, _ = load_model(
            Path(path),
            lazy=True,
            get_model_classes=lambda config: (First, ling.ModelArgs),
        )
        if stream is not None:
            resident = {id(layer) for layer in stream.attach(_layers(lm))}
            for layer in _layers(lm):
                if id(layer) not in resident and not layer.is_global:
                    _fuse_without_keeping_a_copy(layer.attention)
        mx.eval(lm.parameters())
        return lm

    def first_layers(
        self,
        lm: Any,
        cache: list,
        tokens: mx.array,
        next_tokens: int,
        inputs: HostArrays | None = None,
        capture: Capture | None = None,
    ) -> Iterator[tuple[Arrays, Arrays]]:
        run = _run_layers(lm.model.word_embeddings(tokens), _layers(lm), cache)
        for i, c in enumerate(cache):
            before = getattr(c, "offset", 0)
            h = next(run)
            yield {"h": h}, _cache_state(i, c, before)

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
        taps = Capture(list(LING_DSPARK_TAPS), 0, {k - 1: boundary["h"]})
        run = _run_layers(boundary["h"], _layers(lm)[k:], cache[k:], k, taps)
        deque(run, maxlen=0)
        if not prompt_priming.capture_eligible(lm, cache):
            return None
        return mx.concatenate([taps.out[i] for i in LING_DSPARK_TAPS], axis=-1)

    def apply_state(self, cache: list, k: int, state: Arrays) -> None:
        for i, item in enumerate(cache[:k]):
            if isinstance(item, ArraysCache):
                item.cache = [state[f"{i}.{slot}"] for slot in range(4)]
            else:
                item.update_and_fetch(state[f"{i}.k"], state[f"{i}.v"])

    def finish_chunk(self, lm: Any, tokens: mx.array, output: Any, cache: list) -> None:
        if output is not None:
            deepseek_v4_dspark.capture_prompt(lm, tokens, output, cache)

    def prefix_state(self, cache: list, k: int) -> Arrays:
        state: Arrays = {}
        for i, item in enumerate(cache[:k]):
            state.update(_cache_state(i, item))
        mx.eval(list(state.values()))
        return state

    def load_prefix(self, cache: list, state: Arrays) -> None:
        self.apply_state(cache, len(cache), state)
