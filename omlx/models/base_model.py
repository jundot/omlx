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

# Maximum padding fraction allowed in a multi-item encoder batch once total
# padding waste exceeds ENCODER_BATCH_MIN_PAD_TOKENS tokens. Keeps short inputs
# from being padded to a much longer outlier without splitting tiny batches.
ENCODER_BATCH_MAX_PAD_RATIO = 0.25
ENCODER_BATCH_MIN_PAD_TOKENS = 512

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


def token_budget_batches(
    lengths: list[int],
    budget: int,
    max_pad_ratio: float = ENCODER_BATCH_MAX_PAD_RATIO,
    min_pad_tokens: int = ENCODER_BATCH_MIN_PAD_TOKENS,
) -> list[list[int]]:
    """Group indices by ascending length within ``budget`` and bounded padding.

    Starts a new batch whenever adding the next (longer) item would either
    exceed ``budget`` padded tokens or waste more than ``min_pad_tokens``
    tokens AND more than ``max_pad_ratio`` of the padded batch on padding.
    An item longer than ``budget`` gets a batch of its own.
    """
    batches: list[list[int]] = []
    batch: list[int] = []
    real_tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__):
        length = lengths[index]
        # Ascending order makes this item's length the batch's padded length.
        padded = (len(batch) + 1) * length
        waste = padded - (real_tokens + length)
        if batch and (
            padded > budget
            or (waste > min_pad_tokens and waste > max_pad_ratio * padded)
        ):
            batches.append(batch)
            batch = []
            real_tokens = 0
        batch.append(index)
        real_tokens += length
    if batch:
        batches.append(batch)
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
