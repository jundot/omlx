# SPDX-License-Identifier: Apache-2.0
"""Layers [first, last) of Mistral Large 5 / NemoChonk on one GPU.

The boundary is the 4-D wide-residual stream and, when a sparse indexer layer
ran below the cut, its shared top-k ids. Each GDP layer's conv/recurrent
state and each attention layer's appended K/V and index-key rows cross the
link per chunk. Vision and the MTP head stay on the host.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ... import checkpoint, tensors
from ...tensors import from_host, load, peak_bytes, to_host
from ...wire import HostArray
from . import needs_shared_topk, text_config
from .model import Config, Layer

Arrays = dict[str, HostArray]


class _Embedding:
    """The embedding table, kept packed and dequantized per looked-up row."""

    def __init__(
        self, weights: dict[str, mx.array], prefix: str, config: dict[str, Any]
    ):
        self.weight = weights[f"{prefix}weight"]
        self.scales = weights.get(f"{prefix}scales")
        self.biases = weights.get(f"{prefix}biases")
        self.quant = (
            checkpoint.quantization(config, prefix.removesuffix("."))
            if self.scales is not None
            else None
        )

    def parameters(self) -> list[mx.array]:
        return [a for a in (self.weight, self.scales, self.biases) if a is not None]

    def __call__(self, ids: mx.array) -> mx.array:
        if self.scales is None:
            return self.weight[ids]
        biases = None if self.biases is None else self.biases[ids]
        return tensors.unpack(self.weight[ids], self.scales[ids], biases, self.quant)


def _root_of(names: list[str]) -> str:
    for name in names:
        if ".layers." in name:
            root = name.split("layers.", 1)[0]
            if root.endswith("."):
                return root
    raise ValueError("the checkpoint has no language-model layers")


class Stage:
    def __init__(self, model_dir: str | Path, first: int, last: int):
        raw_config = checkpoint.load_config(model_dir)
        text = text_config(raw_config)
        self.cfg = Config(text)
        self.raw_config = raw_config
        self.first, self.last = first, last
        names = list(checkpoint.tensors(model_dir))
        root = _root_of(names)
        self.root = root
        self.vocab = int(text.get("vocab_size", 262144))
        self.hidden = self.cfg.hidden
        self.device = str(
            mx.device_info().get("device_name")
            or mx.device_info().get("architecture")
            or ""
        )
        if last > len(self.cfg.specs):
            raise ValueError(
                f"layers [{first}, {last}) exceed the {len(self.cfg.specs)} "
                "layers of the configuration"
            )

        def load_layer(index: int) -> Layer:
            prefix = f"{root}layers.{index}."
            wanted = [n for n in names if n.startswith(prefix)]
            weights = load(model_dir, wanted)
            layer = Layer(
                weights,
                raw_config,
                self.cfg,
                index,
                self.cfg.specs[index],
                prefix_root=root,
            )
            mx.eval(layer.parameters())
            mx.clear_cache()
            return layer

        self._load_layer = load_layer
        self.layers = [load_layer(index) for index in range(first, last)]
        self.embedding: _Embedding | None = None
        if first == 0:
            prefix = f"{root}embed_tokens."
            wanted = [n for n in names if n.startswith(prefix)]
            self.embedding = _Embedding(load(model_dir, wanted), prefix, raw_config)
            mx.eval(self.embedding.parameters())
        self.dtype = self.layers[0].dtype if self.layers else mx.bfloat16

    def memory_bytes(self) -> int:
        return mx.get_active_memory()

    def peak_bytes(self) -> int:
        return peak_bytes()

    def enable_kernels(self) -> None:
        """No CUDA-specific kernels; every op is the portable reference."""

    def drop_layer(self) -> None:
        self.layers.pop()
        self.last -= 1
        mx.clear_cache()

    def add_layer(self) -> None:
        self.layers.append(self._load_layer(self.last))
        self.last += 1

    def new_job(self, layers: int) -> list[Any]:
        return [layer.new_cache() for layer in self.layers[:layers]]

    def trim(self, job: list[Any], layers: int) -> None:
        del job[layers:]

    def load_prefix(self, job: list[Any], state: Arrays) -> None:
        arrays: list[mx.array] = []
        for local, cache in enumerate(job):
            layer = self.layers[local]
            index = layer.index
            if layer.is_linear:
                conv = state.get(f"{index}.conv")
                rec = state.get(f"{index}.rec")
                if conv is not None:
                    cache.conv = from_host(conv)
                    arrays.append(cache.conv)
                if rec is not None:
                    cache.rec = from_host(rec)
                    arrays.append(cache.rec)
            else:
                keys = state.get(f"{index}.k")
                values = state.get(f"{index}.v")
                index_keys = state.get(f"{index}.ik")
                k = None if keys is None else from_host(keys)
                v = None if values is None else from_host(values)
                ik = None if index_keys is None else from_host(index_keys)
                cache.load_prefix(k, v, ik)
                arrays.extend(a for a in (k, v, ik) if a is not None)
        if arrays:
            mx.eval(arrays)

    def warm(self, tokens: int) -> float:
        seconds = 0.0
        ids = np.arange(tokens, dtype=np.int32) % max(1, min(1000, self.vocab - 3)) + 3
        for _ in range(2):
            boundary = None
            if self.first:
                h = mx.random.normal((1, tokens, self.cfg.streams, self.hidden)).astype(
                    self.dtype
                )
                boundary = {"h": to_host(h)}
            began = time.perf_counter()
            self.run(
                self.new_job(len(self.layers)),
                start=0,
                tokens=ids,
                boundary=boundary,
                inputs={},
                following=0,
                capture=None,
            )
            seconds = time.perf_counter() - began
        mx.clear_cache()
        return seconds

    def run(
        self,
        job: list[Any],
        *,
        start: int,
        tokens: np.ndarray,
        boundary: Arrays | None,
        inputs: Arrays,
        following: int,
        capture: dict[str, Any] | None,
    ) -> tuple[Arrays, Arrays]:
        del start, inputs, following, capture
        if boundary is None:
            ids = mx.array(np.asarray(tokens, dtype=np.int32))[None]
            h = self.embedding(ids)
            h = mx.broadcast_to(
                mx.expand_dims(h, axis=-2),
                (h.shape[0], h.shape[1], self.cfg.streams, h.shape[2]),
            )
            shared_topk = None
        else:
            h = from_host(boundary["h"])
            topk = boundary.get("topk")
            shared_topk = None if topk is None else from_host(topk)
        length = h.shape[1]
        mask = None if length == 1 else "causal"
        out: Arrays = {}
        state: Arrays = {}
        for local, cache in enumerate(job):
            layer = self.layers[local]
            h, shared_topk = layer(h, cache, shared_topk, mask)
            index = layer.index
            appended = cache.appended_state()
            arrays = [h, *cache.arrays(), *appended.values()]
            mx.eval(arrays)
            for slot, value in appended.items():
                state[f"{index}.{slot}"] = to_host(value)
        out["h"] = to_host(h)
        if (
            job
            and shared_topk is not None
            and needs_shared_topk(self.cfg.specs, self.first + len(job))
        ):
            out["topk"] = to_host(shared_topk)
        return out, state


def load_stage(model_dir: str | Path, first: int, last: int) -> Stage:
    return Stage(model_dir, first, last)
