# SPDX-License-Identifier: Apache-2.0
"""One GPU stage of Qwen3.5: layers ``[first, last)``.

The boundary of every cut is the hidden state ``h`` [1, L, hidden], with the
host's rotary frequencies ``rope`` when the job runs an attention layer on the
helper. A linear layer's state is its conv window and recurrent state, sent
whole; an attention layer's state is the K/V rows the chunk appended.
"""

from __future__ import annotations

import time
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ... import checkpoint
from ...streaming import Arrays, LayerwiseStage
from ...tensors import Embedding, from_host, load, to_host
from . import check_layout, kernels, linear_layers, resident
from . import text_config as read_text_config
from .layers import KVCache, Layer, Weights, rotary_frequencies


class Stage(LayerwiseStage):
    def __init__(self, model_dir: str | Path, first: int, last: int):
        config = checkpoint.load_config(model_dir)
        text = read_text_config(config)
        self.first, self.last = first, last
        info = mx.device_info()
        self.device = str(info.get("device_name") or info.get("architecture") or "")
        self.hidden = text["hidden_size"]
        self.vocab = text["vocab_size"]

        index = checkpoint.tensors(model_dir)
        check_layout(index)
        root = "language_model.model."
        names = [name for name in index if resident(name)]

        def load_layer(i: int) -> Layer:
            wanted = [n for n in names if n.startswith(f"{root}layers.{i}.")]
            weights = Weights(load(model_dir, wanted), config, root)
            return self.build_layer(weights.at(f"layers.{i}"), text, i)

        self.load_layers(load_layer)
        self.embedding = None
        if first == 0:
            name = f"{root}embed_tokens"
            quant = checkpoint.quantization(config, name)
            self.embedding = Embedding(model_dir, name, quant)
        self.dtype = self.layers[0].input_norm.dtype
        self.frequencies = rotary_frequencies(text)
        mx.eval(self.frequencies)

    def build_layer(self, weights: Weights, text: dict[str, Any], index: int) -> Any:
        return Layer(weights, text, linear_layers(text)[index])

    def embed(self, tokens: mx.array | np.ndarray) -> mx.array:
        return self.embedding(tokens)[None]

    def new_job(self, layers: int) -> list:
        return [layer.new_cache() for layer in self.layers[:layers]]

    def load_prefix(self, job: list, state: Arrays) -> None:
        for j, cache in enumerate(job):
            name = f"{self.first + j}."
            if isinstance(cache, KVCache):
                if name + "k" in state:
                    cache.append(
                        from_host(state[name + "k"]), from_host(state[name + "v"])
                    )
            else:
                for slot in range(len(cache)):
                    if f"{name}{slot}" in state:
                        cache[slot] = from_host(state[f"{name}{slot}"])
        held = [c.arrays() if isinstance(c, KVCache) else c for c in job]
        mx.eval([a for arrays in held for a in arrays if a is not None])

    def _forward(
        self,
        job: list,
        h: mx.array,
        frequencies: mx.array | None,
        keep: dict[int, int] | None = None,
    ) -> Generator[
        None, None, tuple[mx.array, dict[str, mx.array], dict[int, mx.array]]
    ]:
        """Run the job's layers on ``h``.

        Returns the hidden state, the chunk's state and, for each layer in
        ``keep``, its output from that chunk row on.
        """
        state: dict[str, mx.array] = {}
        kept: dict[int, mx.array] = {}
        for j, cache in enumerate(job):
            layer, index = self.layers[j], self.first + j
            h = layer(h, cache, frequencies)
            if layer.linear:
                state[f"{index}.0"], state[f"{index}.1"] = cache
            else:
                state[f"{index}.k"], state[f"{index}.v"] = cache.appended
            if keep and index in keep:
                kept[index] = h[:, keep[index] :]
            # Bound the lazy graph (and its temporaries) to one layer.
            mx.eval(h, *state.values(), *(() if layer.linear else cache.arrays()))
            yield
        return h, state, kept

    def take_kernels(self, layer: Layer) -> None:
        if kernels.available():
            layer.enable_kernels()

    def enable_kernels(self) -> None:
        """Take the CUDA kernels whose results match the plain-ops reference."""
        for layer in self.in_turn(len(self.layers)):
            self.take_kernels(layer)

    def warm(self, tokens: int) -> float:
        self.enable_kernels()
        ids = mx.arange(tokens, dtype=mx.int32) % (self.vocab - 3) + 3
        if self.first:
            h = mx.random.normal((1, tokens, self.hidden)).astype(self.dtype)
        else:
            h = self.embed(ids)
        mx.eval(h)
        seconds = 0.0
        # The first pass compiles kernels; the second one is the pace.
        for _ in range(2):
            began = time.perf_counter()
            chunk = self._forward(self.new_job(len(self.layers)), h, self.frequencies)
            for _ in self.in_turn(len(self.layers)):
                next(chunk)
            chunk.close()
            mx.synchronize()
            seconds = time.perf_counter() - began
        mx.clear_cache()
        return seconds

    def steps(
        self,
        job: list,
        *,
        start: int,
        tokens: np.ndarray,
        boundary: Arrays | None,
        inputs: Arrays,
        following: int,
        capture: dict | None,
    ) -> Iterator[tuple[Arrays, Arrays] | None]:
        # The host's frequencies reach the first stage as an input and every
        # later stage with the hidden state.
        if boundary is None:
            h = self.embed(tokens)
            rope = inputs.get("rope")
        else:
            h = from_host(boundary["h"])
            rope = boundary.get("rope")
        frequencies = None if rope is None else from_host(rope)
        if rope is not None and frequencies.shape != self.frequencies.shape:
            raise ValueError("The rotary frequencies do not fit this model (rope)")
        keep = None
        if capture and start + h.shape[1] > capture["from"]:
            row = max(0, capture["from"] - start)
            keep = {i: row for i in capture["layers"]}
        h, state, kept = yield from self._forward(job, h, frequencies, keep)
        out = {f"cap.{i}": to_host(rows) for i, rows in kept.items()}
        out["h"] = to_host(h)
        if rope is not None:
            out["rope"] = rope
        yield out, {name: to_host(a) for name, a in state.items()}


def load_stage(model_dir: str | Path, first: int, last: int) -> Stage:
    return Stage(model_dir, first, last)
