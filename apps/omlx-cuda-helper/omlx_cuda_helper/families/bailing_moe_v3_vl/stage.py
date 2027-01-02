# SPDX-License-Identifier: Apache-2.0
"""Layers [first, last) of Ling 3.3 Flash on one GPU."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ... import checkpoint, tensors
from ..glm5_next import stage as glm5_next
from . import EMBEDDING
from .model import Config, Layer


class Stage(glm5_next.Stage):
    def hidden_shape(self, tokens: int) -> tuple[int, ...]:
        return (1, tokens, self.config.hidden)

    def embed(self, tokens: np.ndarray) -> mx.array:
        return self.embedding(tokens[None])


def load_stage(model_dir: str | Path, first: int, last: int) -> Stage:
    raw = checkpoint.load_config(model_dir)
    config = Config.from_dict(raw["text_config"])
    names = list(checkpoint.tensors(model_dir))

    def load_layer(index: int) -> Layer:
        if raw["text_config"]["expert_swiglu_limit_list"][index]:
            raise ValueError(f"layer {index} clamps its experts, which is not built")
        scope = f"model.layers.{index}."

        def quant(module: str) -> dict[str, Any] | None:
            return checkpoint.quantization(raw, scope + module)

        found = tensors.load(model_dir, [n for n in names if n.startswith(scope)])
        weights = {name.removeprefix(scope): value for name, value in found.items()}
        return Layer(weights, quant, config)

    embedding = None
    if first == 0:
        quantized = checkpoint.quantization(raw, EMBEDDING)
        embedding = tensors.Embedding(model_dir, EMBEDDING, quantized)
    return Stage(config, embedding, first, last, load_layer)
