# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer (muse_glimmer): split at any layer.

Only the hidden state [B, L, hidden] crosses the cut. A full-attention layer
sends the K/V rows the chunk appended, a sliding-window layer those its window
can still reach. Every layer takes its positions from its cache offset, which
the rows of a sliding layer do not show, so a cached prefix sends it too.

Prefill never reads the output of the last layer, so that layer costs next to
nothing and does not time this Mac. The split leaves one more layer here.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx_vlm.utils as vlm_utils
from mlx_vlm.models.base import create_attention_mask

from ...patches.qwen35_oq_a8 import apply_qwen35_oq_a8_patch
from ...patches.qwen35_q4_mlp import apply_muse_glimmer_q4_prefill_patch
from ...utils.model_loading import (
    expand_per_layer_quant_keys,
    maybe_apply_pre_load_patches,
)
from ..adapter import Arrays, Capture, HostArrays, StageAdapter, language_tensor


def _layers(lm: Any) -> list:
    return lm.model.layers


def _run_layers(
    h: mx.array,
    layers: list,
    cache: list,
    first: int = 0,
    capture: Capture | None = None,
) -> Iterator[mx.array]:
    full_mask = create_attention_mask(h)
    for i, (layer, c) in enumerate(zip(layers, cache), first):
        h = layer(h, mask=None if layer.is_sliding else full_mask, cache=c)
        if capture is not None:
            capture.take(i, h)
        yield h


def _newest_rows(item: Any, rows: int) -> tuple[mx.array, mx.array]:
    if hasattr(item, "max_size"):
        rows = min(rows, item.max_size)
        keys, values = (item._temporal_order(a) for a in (item.keys, item.values))
    else:
        keys, values = (a[..., : item.offset, :] for a in (item.keys, item.values))
    return keys[..., -rows:, :], values[..., -rows:, :]


class MuseGlimmerAdapter(StageAdapter):
    model_types = ("muse_glimmer",)
    contract = 1
    streams_layers = True
    captures_layers = True

    def layer_count(self, lm: Any) -> int:
        return len(_layers(lm))

    def split_limit(self, n_layers: int) -> int:
        return n_layers - 2

    def layer_work(self, lm: Any) -> list[float]:
        return [1.0] * (self.layer_count(lm) - 1) + [0.0]

    def resident(self, tensor: str) -> bool:
        return language_tensor(tensor) and (
            ".layers." in tensor or ".embed_tokens." in tensor
        )

    def keep_first(self, lm: Any, k: int) -> None:
        lm.model.layers = _layers(lm)[:k]
        if "lm_head" in lm:
            del lm["lm_head"]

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
        load_config = vlm_utils.load_config

        def expanded(model_path: Any, **kwargs: Any) -> dict:
            return expand_per_layer_quant_keys(load_config(model_path, **kwargs))

        vlm_utils.load_config = expanded
        try:
            model = vlm_utils.load_model(Path(path), lazy=True, strict=False)
        finally:
            vlm_utils.load_config = load_config
        lm = model.language_model
        self.keep_first(lm, k)
        if stream is not None:
            stream.attach(lm.model.layers)
        apply_muse_glimmer_q4_prefill_patch()
        if a8_min_tokens is not None:
            apply_qwen35_oq_a8_patch(model, min_tokens=a8_min_tokens)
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
        h = lm.model.embed_norm(lm.model.embed_tokens(tokens))
        run = _run_layers(h, _layers(lm), cache, capture=capture)
        for i, c in enumerate(cache):
            h = next(run)
            keys, values = _newest_rows(c, tokens.shape[1])
            yield {"h": h}, {f"{i}.k": keys, f"{i}.v": values}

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
        run = _run_layers(boundary["h"], _layers(lm)[k:], cache[k:], k, capture)
        deque(run, maxlen=0)
        return None

    def apply_state(self, cache: list, k: int, state: Arrays) -> None:
        end_of_chunk = cache[k].offset
        for i, item in enumerate(cache[:k]):
            item.update_and_fetch(state[f"{i}.k"], state[f"{i}.v"])
            item.offset = end_of_chunk

    def prefix_state(self, cache: list, k: int) -> Arrays:
        state: Arrays = {}
        for i, item in enumerate(cache[:k]):
            state[f"{i}.k"], state[f"{i}.v"] = _newest_rows(item, item.offset)
            state[f"{i}.offset"] = mx.array([item.offset])
        mx.eval(state)
        return state

    def load_prefix(self, cache: list, state: Arrays) -> None:
        for i, item in enumerate(cache):
            item.update_and_fetch(state[f"{i}.k"], state[f"{i}.v"])
            item.offset = state[f"{i}.offset"].item()
