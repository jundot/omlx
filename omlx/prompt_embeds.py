# SPDX-License-Identifier: Apache-2.0
"""Model capability helpers for prompt-embedding prefixes."""

from __future__ import annotations

import inspect
from typing import Any


def _get_attr_path(value: Any, path: tuple[str, ...]) -> Any:
    for name in path:
        value = getattr(value, name, None)
        if value is None:
            return None
    return value


def prompt_embedding_layer(model: Any) -> Any | None:
    """Return the text token embedding module for a loaded language model."""
    for path in (
        ("model", "embed_tokens"),
        ("language_model", "model", "embed_tokens"),
        ("language_model", "embed"),
        ("embed_tokens",),
        ("embed",),
    ):
        layer = _get_attr_path(model, path)
        if callable(layer):
            return layer
    return None


def prompt_embedding_argument(model: Any) -> str | None:
    """Return the model forward keyword that accepts precomputed embeddings."""
    try:
        parameters = inspect.signature(type(model).__call__).parameters
    except (TypeError, ValueError):
        return None
    if "inputs_embeds" in parameters:
        return "inputs_embeds"
    if "input_embeddings" in parameters:
        return "input_embeddings"
    return None


def _positive_int(value: Any) -> int | None:
    return int(value) if isinstance(value, int) and value > 0 else None


def prompt_embedding_hidden_size(model: Any) -> int | None:
    """Resolve the model's text embedding width without running a forward pass."""
    for path in (
        ("config", "hidden_size"),
        ("config", "dim"),
        ("args", "hidden_size"),
        ("args", "dim"),
        ("model", "args", "hidden_size"),
        ("model", "args", "dim"),
        ("language_model", "_config", "dim"),
        ("language_model", "config", "hidden_size"),
    ):
        if size := _positive_int(_get_attr_path(model, path)):
            return size

    layer = prompt_embedding_layer(model)
    weight = getattr(layer, "weight", None)
    shape = getattr(weight, "shape", ())
    if len(shape) == 2 and (size := _positive_int(shape[-1])):
        return size
    return None
