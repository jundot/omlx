# SPDX-License-Identifier: Apache-2.0
"""One GPU stage of Muse Glimmer: layers ``[first, last)``.

The boundary of every cut is the hidden state ``h`` [1, L, hidden]. A layer's
state is the K/V rows the chunk appended, of a sliding layer only those its
window can still reach.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ...streaming import Arrays
from ...tensors import from_host
from ..qwen3_5 import stage as qwen3_5
from ..qwen3_5.layers import Weights
from .layers import KVCache, Layer


class Stage(qwen3_5.Stage):
    def build_layer(self, weights: Weights, text: dict[str, Any], index: int) -> Layer:
        return Layer(weights, text, index)

    def embed(self, tokens: mx.array | np.ndarray) -> mx.array:
        return mx.fast.rms_norm(super().embed(tokens), None, self.layers[0].eps)

    def load_prefix(self, job: list[KVCache], state: Arrays) -> None:
        for i, cache in enumerate(job, self.first):
            if f"{i}.k" in state:
                cache.append(from_host(state[f"{i}.k"]), from_host(state[f"{i}.v"]))
                cache.offset = int(state[f"{i}.offset"][0].item())
        mx.eval([cache.arrays() for cache in job])


def load_stage(model_dir: str | Path, first: int, last: int) -> Stage:
    return Stage(model_dir, first, last)
