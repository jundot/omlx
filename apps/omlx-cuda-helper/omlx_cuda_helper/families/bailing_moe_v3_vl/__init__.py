# SPDX-License-Identifier: Apache-2.0
"""Ling 3.3 Flash (bailing_moe_v3_vl): KDA and compressed sparse MLA layers.

Only the hidden state ``h`` [B, L, hidden] crosses a cut, and every layer keeps
its own state, so a stage continues from ``h`` alone at any layer.
"""

from __future__ import annotations

from pathlib import Path

from ... import checkpoint

EMBEDDING = "model.word_embeddings"
_STAY_PACKED = (".mlp.switch_mlp.", f"{EMBEDDING}.")


def resident(tensor: str) -> bool:
    """Whether a stage loads this tensor: the layers and the embedding."""
    return tensor.startswith(("model.layers.", f"{EMBEDDING}."))


def plan(model_dir: str | Path) -> tuple[int, list[int]]:
    """(bytes outside the layers, bytes per layer) a helper holds on the GPU."""
    return checkpoint.unpacked_plan(model_dir, resident, _STAY_PACKED)
