# SPDX-License-Identifier: Apache-2.0
"""Validation and decoding for externally supplied prompt embeddings."""

from __future__ import annotations

import base64
import binascii

import mlx.core as mx
import numpy as np

from ..exceptions import InvalidRequestError
from .openai_models import PromptEmbeds

_BYTES_PER_ELEMENT = {"float16": 2, "bfloat16": 2, "float32": 4}


def decode_prompt_embeds(
    payload: PromptEmbeds,
    *,
    hidden_size: int,
    max_prefix_tokens: int,
) -> mx.array:
    """Validate and decode a prompt-embedding prefix into an MLX array."""
    rows, width = payload.shape
    if width != hidden_size:
        raise InvalidRequestError(
            "prompt_embeds.shape must be [k, "
            f"{hidden_size}] for this model; received [{rows}, {width}] "
            f"(expected [k, {hidden_size}]).",
            field="prompt_embeds.shape",
        )
    if rows > max_prefix_tokens:
        raise InvalidRequestError(
            "prompt_embeds may contain at most "
            f"{max_prefix_tokens} prefix tokens; received {rows}.",
            field="prompt_embeds.shape",
        )

    try:
        raw = base64.b64decode(payload.data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidRequestError(
            "prompt_embeds.data must be valid base64.",
            field="prompt_embeds.data",
        ) from exc

    expected_bytes = rows * width * _BYTES_PER_ELEMENT[payload.dtype]
    if len(raw) != expected_bytes:
        raise InvalidRequestError(
            "prompt_embeds.data has an invalid size: "
            f"expected {expected_bytes} bytes for shape [{rows}, {width}] "
            f"and dtype {payload.dtype}, received {len(raw)} bytes.",
            field="prompt_embeds.data",
        )

    if payload.dtype == "bfloat16":
        bits = np.frombuffer(raw, dtype=np.uint16).reshape(rows, width).copy()
        return mx.array(bits).view(mx.bfloat16)

    np_dtype = np.float16 if payload.dtype == "float16" else np.float32
    values = np.frombuffer(raw, dtype=np_dtype).reshape(rows, width).copy()
    return mx.array(values)
