# SPDX-License-Identifier: Apache-2.0
"""
Pydantic models for OpenAI-compatible Embeddings API.

These models define the request and response schemas for:
- /v1/embeddings endpoint
- /v1/embeddings/tokens endpoint (per-token / late-interaction vectors)
"""

import time
import uuid
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, model_validator


class EmbeddingInputItem(BaseModel):
    """Structured input item for multimodal embeddings."""

    text: Optional[str] = None
    # Image values are request-facing and must be inline data URIs. Remote URLs
    # and filesystem paths are rejected before processor-specific preparation.
    image: Optional[str] = None
    # Audio values follow the chat input_audio rule: a base64 data URI or bare
    # base64, never a URL or filesystem path.
    audio: Optional[str] = None
    video: str | None = None

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def validate_fields(self) -> "EmbeddingInputItem":
        """Require at least one supported field."""
        if all(
            value is None for value in (self.text, self.image, self.audio, self.video)
        ):
            raise ValueError(
                "Embedding input item must include text, image, audio, or video"
            )
        return self


class EmbeddingRequest(BaseModel):
    """
    Request for creating embeddings.

    OpenAI-compatible request format for the /v1/embeddings endpoint.
    """

    input: Optional[Union[str, List[Union[str, Dict[str, Any]]]]] = None
    """Input text(s) to embed.

    Accepts a single string, a list of strings, or OpenAI-style multimodal
    content parts (a list containing ``{"type": "text"|"image_url"|
    "input_audio", ...}`` dicts), which describe one multimodal input and
    are folded into the same internal shape as ``items``. In an OpenRouter-style
    batch, each object with a ``content`` array produces one embedding.
    """

    items: Optional[List[EmbeddingInputItem]] = None
    """Structured embedding items for multimodal inputs."""

    model: str
    """ID of the model to use."""

    encoding_format: Literal["float", "base64"] = "float"
    """
    The format to return embeddings in.
    - "float": Returns a list of floats (default)
    - "base64": Returns a base64-encoded string of little-endian floats
    """

    dimensions: Optional[int] = Field(default=None, gt=0)
    """
    The number of dimensions the output embeddings should have.
    Only supported by some models. If not supported, returns full dimensions.
    Must be positive: 0 inconsistently returned the full vector and negative
    values truncated from the end instead of being rejected.
    """

    max_length: Optional[int] = Field(default=None, gt=0)
    """
    Optional maximum token length for each input text. When omitted, the
    server uses the model's effective context window.
    """

    truncation: bool = True
    """
    Whether to truncate inputs longer than max_length.
    """

    @model_validator(mode="after")
    def validate_input_source(self) -> "EmbeddingRequest":
        """Require exactly one input source."""
        if self.input is None and self.items is None:
            raise ValueError("Either input or items must be provided")
        if self.input is not None and self.items is not None:
            raise ValueError("input and items cannot be provided together")
        if self.items is not None and len(self.items) == 0:
            raise ValueError("items cannot be empty")
        return self


class EmbeddingData(BaseModel):
    """A single embedding result."""

    object: str = "embedding"
    """The object type, always "embedding"."""

    index: int
    """The index of the embedding in the input list."""

    embedding: Union[List[float], str]
    """
    The embedding vector.
    - List[float] when encoding_format="float"
    - str (base64) when encoding_format="base64"
    """


class EmbeddingUsage(BaseModel):
    """Token usage statistics for embedding request."""

    prompt_tokens: int
    """Number of tokens in the input."""

    total_tokens: int
    """Total number of tokens used (same as prompt_tokens for embeddings)."""


class EmbeddingResponse(BaseModel):
    """
    Response from creating embeddings.

    OpenAI-compatible response format for the /v1/embeddings endpoint.
    """

    object: str = "list"
    """The object type, always "list"."""

    data: List[EmbeddingData]
    """List of embedding objects."""

    model: str
    """The model used for embedding."""

    usage: EmbeddingUsage
    """Usage statistics."""


# Hard per-request ceiling on caller-supplied token ids. The response is
# proportional to the number of tokens returned, so this bounds both the
# forwards and the Python/JSON materialization done for one request.
MAX_TOKEN_IDS_PER_REQUEST = 32768


class TokenEmbeddingRequest(BaseModel):
    """
    Request for per-token (late-interaction / MaxSim) embeddings.

    Unlike ``/v1/embeddings`` the caller supplies the EXACT token ids — not
    text — so the returned rows line up one-to-one with the text window the
    caller already computed a pooled embedding over. This is used by the
    offline ColBERT-style producers, which build the ids from the pinned
    tokenizer (head-truncated, special tokens preserved).
    """

    model: str
    """ID of the model to use."""

    input_ids: List[List[int]]
    """One list of token ids per input sequence. All sequences must be non-empty."""

    max_length: Optional[int] = Field(default=None, gt=0)
    """
    Optional maximum token length for each input sequence. A sequence longer
    than this is rejected, never truncated; the effective limit is the smaller
    of this value and the model's own context window. When omitted, the server
    uses the model's effective context window.
    """

    @model_validator(mode="after")
    def validate_input_ids(self) -> "TokenEmbeddingRequest":
        """Reject an empty batch, an oversized request, or a negative token id."""
        if not self.input_ids:
            raise ValueError("input_ids must not be empty")
        total_ids = 0
        for ids in self.input_ids:
            if not ids:
                raise ValueError("every input_ids entry must be non-empty")
            total_ids += len(ids)
        if total_ids > MAX_TOKEN_IDS_PER_REQUEST:
            raise ValueError(
                f"input_ids contains {total_ids} token ids, which exceeds the "
                f"per-request limit of {MAX_TOKEN_IDS_PER_REQUEST}; split the "
                "request into smaller batches"
            )
        for ids in self.input_ids:
            for token_id in ids:
                if token_id < 0:
                    raise ValueError("token ids must be non-negative integers")
        return self


class TokenEmbeddingData(BaseModel):
    """A single per-token embedding result."""

    object: str = "embedding"
    """The object type, always "embedding"."""

    index: int
    """The index of the input sequence in the request."""

    embedding: List[List[float]]
    """One vector per token id of that sequence (padding is never included)."""


class TokenEmbeddingResponse(BaseModel):
    """
    Response from creating per-token embeddings.

    OpenAI-shaped envelope (`object`/`data`/`model`/`usage`) that reuses
    ``EmbeddingUsage`` so the usage fields match ``/v1/embeddings``. Note that
    ``embedding`` is ragged: one vector per token id, not one pooled vector.
    """

    object: str = "list"
    """The object type, always "list"."""

    data: List[TokenEmbeddingData]
    """List of per-token embedding objects, in request order."""

    model: str
    """The model used for embedding."""

    usage: EmbeddingUsage
    """Usage statistics."""
