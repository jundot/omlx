# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 (glm5_next): KDA and sparse MLA layers on hyper-connection streams.

Only the streams ``h`` [B, L, hc_mult, D] cross a cut, and every layer keeps
its own state, so a stage continues from ``h`` alone at any layer.
"""

from __future__ import annotations

from pathlib import Path

from ... import checkpoint

CONTRACT = 1
FIRST_STAGE_MIN = 1

_ROOTS = ("language_model.model.", "model.language_model.")
# Tensors that stay packed: the expert banks and the embedding table.
_PACKED = (".mlp.switch_mlp.", ".mlp.experts.", "embed_tokens.")


def root(tensor: str) -> str | None:
    """Checkpoint prefix of a language-model tensor: MLX or Hugging Face."""
    return next((r for r in _ROOTS if tensor.startswith(r)), None)


def resident(tensor: str) -> bool:
    """Whether a stage loads this tensor: the layers and the embedding."""
    prefix = root(tensor)
    if prefix is None or ".mtp." in tensor:
        return False
    return tensor[len(prefix) :].startswith(("layers.", "embed_tokens."))


def plan(model_dir: str | Path) -> tuple[int, list[int]]:
    """(bytes outside the layers, bytes per layer) a helper holds on the GPU."""
    return checkpoint.unpacked_plan(model_dir, resident, _PACKED)
