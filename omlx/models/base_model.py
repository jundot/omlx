# SPDX-License-Identifier: Apache-2.0
"""
Base model utilities for omlx custom model implementations.

This module provides common utilities for implementing custom models
that are not yet supported by mlx-embeddings.
"""

from dataclasses import dataclass
from typing import Optional

import mlx.core as mx

# Padded tokens per encoder forward. Bounds activation memory and keeps eager
# softmax rows (heads x tokens) far below the Metal 2^32-thread grid limit.
ENCODER_BATCH_TOKEN_BUDGET = 32768

# Token-equivalent cost of an extra encoder forward; a split must save more
# padded tokens than this overhead.
ENCODER_BATCH_LAUNCH_OVERHEAD_TOKENS = 1536

# mlx: mx.compile keeps one traced graph per input shape and never evicts it.
MAX_COMPILED_TOKENS = 64


def uses_compiled_forward(input_ids: mx.array) -> bool:
    """Return whether a batch is one short row, which bounds the compiled shapes."""
    rows, tokens = input_ids.shape
    return rows == 1 and tokens <= MAX_COMPILED_TOKENS


@dataclass
class BaseModelArgs:
    """Base class for model configuration arguments."""

    pass


@dataclass
class BaseModelOutput:
    """Base output class for model forward pass."""

    last_hidden_state: mx.array
    """Hidden states from the last layer."""

    text_embeds: Optional[mx.array] = None
    """Normalized text embeddings."""

    pooler_output: Optional[mx.array] = None
    """Pooled output (e.g., CLS token or mean pooling)."""

    hidden_states: Optional[tuple] = None
    """All hidden states if output_hidden_states=True."""


def token_budget_batches(lengths: list[int], budget: int) -> list[list[int]]:
    """Group indices by ascending length within ``budget``, minimizing padding.

    An item longer than ``budget`` gets a batch of its own. Zero-length items
    join a non-empty batch when they fit.
    """
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    n = len(order)
    cost = [0] * (n + 1)
    stop = [n] * (n + 1)
    run_end = [n] * (n + 1)
    # An optimal batch ends where the length changes or where it is full.
    for start in reversed(range(n)):
        if start + 1 < n and lengths[order[start]] != lengths[order[start + 1]]:
            run_end[start] = start + 1
        else:
            run_end[start] = run_end[start + 1]
        end = start
        while end < n:
            width = max(lengths[order[end]], 1)
            last = run_end[end]
            if (last - start) * width > budget:
                last = max(start + budget // width, end, start + 1)
            if last == end:
                break
            total = (last - start) * width + cost[last]
            total += ENCODER_BATCH_LAUNCH_OVERHEAD_TOKENS
            if end == start or total <= cost[start] or lengths[order[end - 1]] == 0:
                cost[start] = total
                stop[start] = last
            if last < run_end[end]:
                break
            end = last
    batches = []
    start = 0
    while start < n:
        batches.append(order[start : stop[start]])
        start = stop[start]
    return batches


def mean_pooling(hidden_states: mx.array, attention_mask: mx.array) -> mx.array:
    """
    Perform mean pooling over sequence with attention mask.

    Args:
        hidden_states: Shape (batch_size, seq_len, hidden_size)
        attention_mask: Shape (batch_size, seq_len)

    Returns:
        Pooled output of shape (batch_size, hidden_size)
    """
    # Expand mask to match hidden states shape
    mask_expanded = attention_mask[:, :, None].astype(hidden_states.dtype)

    # Sum embeddings weighted by mask
    sum_embeddings = mx.sum(hidden_states * mask_expanded, axis=1)

    # Sum mask values (clip to avoid division by zero)
    sum_mask = mx.clip(mx.sum(mask_expanded, axis=1), a_min=1e-9, a_max=None)

    return sum_embeddings / sum_mask


def last_token_pool(
    hidden_states: mx.array, attention_mask: Optional[mx.array] = None
) -> mx.array:
    """
    Pool the last *non-pad* token of each sequence (mask-aware).

    Decoder embedding models (Qwen2/Qwen3, gte-Qwen2, jina-code) represent a
    sequence by its final token's hidden state. The pool must be
    mask-aware because these tokenizers may pad on either side: a hardcoded
    ``[:, -1]`` is only correct under left padding and silently corrupts vectors
    under right padding.

    Args:
        hidden_states: Shape (batch_size, seq_len, hidden_size)
        attention_mask: Shape (batch_size, seq_len). If None, uses the last
            position.

    Returns:
        Pooled output of shape (batch_size, hidden_size)
    """
    if attention_mask is None:
        return hidden_states[:, -1]

    # Locate the final unmasked position per row without evaluating an array
    # in Python, which keeps this helper safe to trace with ``mx.compile``.
    reverse_indices = mx.argmax(attention_mask[:, ::-1], axis=1)
    sequence_lengths = attention_mask.shape[1] - reverse_indices - 1
    return hidden_states[mx.arange(hidden_states.shape[0]), sequence_lengths]


def check_media_input_length(input_ids: mx.array, max_length: int) -> None:
    """Reject a long media batch, since truncation can cut media placeholders."""
    length = input_ids.shape[1]
    if length > max_length:
        raise ValueError(
            f"Embedding input is {length} tokens, which exceeds the "
            f"{max_length}-token limit for media inputs"
        )


def normalize_embeddings(embeddings: mx.array) -> mx.array:
    """
    L2 normalize embeddings.

    Args:
        embeddings: Shape (..., hidden_size)

    Returns:
        Normalized embeddings with same shape
    """
    return embeddings / mx.linalg.norm(embeddings, axis=-1, keepdims=True)
