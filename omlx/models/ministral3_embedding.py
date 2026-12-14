# SPDX-License-Identifier: Apache-2.0
"""Native Ministral-3 embedding adapter for oMLX (e.g. Nemotron-3-Embed-1B)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.ministral3 import (
    ModelArgs as _Ministral3LMArgs,
    TransformerBlock,
    _get_llama_4_attn_scale,
)

from .base_model import (
    BaseModelArgs,
    BaseModelOutput,
    last_token_pool,
    mean_pooling,
    normalize_embeddings,
)


@dataclass
class ModelArgs(BaseModelArgs):
    """Ministral-3 embedding model configuration."""

    model_type: str = "ministral3"
    hidden_size: int = 2048
    num_hidden_layers: int = 16
    intermediate_size: int = 6144
    num_attention_heads: int = 24
    num_key_value_heads: Optional[int] = 8
    head_dim: Optional[int] = 128
    rms_norm_eps: float = 1e-5
    vocab_size: int = 131072
    max_position_embeddings: int = 262144
    rope_theta: float = 1000000.0
    rope_parameters: Optional[dict[str, Any]] = None
    llama_4_scaling: Optional[dict[str, Any]] = None
    layer_types: Optional[List[str]] = None
    sliding_window: Optional[int] = None
    is_causal: bool = False
    pooling: str = "avg"
    tie_word_embeddings: bool = True
    bos_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None
    pad_token_id: Optional[int] = None
    architectures: List[str] = field(default_factory=lambda: ["Ministral3Model"])

    def __post_init__(self):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.layer_types is None:
            self.layer_types = ["full_attention"] * self.num_hidden_layers
        params = dict(self.rope_parameters or {})
        params.setdefault("rope_theta", self.rope_theta)
        l4 = self.llama_4_scaling or {}
        params.setdefault("llama_4_scaling_beta", float(l4.get("beta", 0.0)))
        params.setdefault(
            "original_max_position_embeddings",
            int(l4.get("original_max_position_embeddings", self.max_position_embeddings)),
        )
        self.rope_parameters = params


def _build_attention_mask(
    attention_mask: Optional[mx.array],
    seq_length: int,
    dtype: mx.Dtype,
    *,
    is_causal: bool,
    sliding_window: Optional[int] = None,
) -> mx.array:
    # Invariant: single finite finfo.min fill keeps fully-masked pad rows NaN-free.
    if is_causal or sliding_window is not None:
        pos = mx.arange(seq_length)
        diff = pos[:, None] - pos[None, :]
        keep = mx.ones((seq_length, seq_length), dtype=mx.bool_)
        if is_causal:
            keep = keep & (diff >= 0)
        if sliding_window is not None:
            keep = keep & (mx.abs(diff) < sliding_window)
        keep = keep[None, None]
    else:
        keep = mx.ones((1, 1, seq_length, seq_length), dtype=mx.bool_)
    if attention_mask is not None:
        keep = keep & (attention_mask != 0)[:, None, None, :]
    return mx.where(keep, 0.0, mx.finfo(dtype).min).astype(dtype)


class Ministral3Backbone(nn.Module):
    """Ministral-3 transformer stack supporting bidirectional and causal masking."""

    def __init__(self, config: ModelArgs):
        super().__init__()
        self.config = config
        lm_args = _Ministral3LMArgs(
            model_type=config.model_type,
            hidden_size=config.hidden_size,
            num_hidden_layers=config.num_hidden_layers,
            intermediate_size=config.intermediate_size,
            num_attention_heads=config.num_attention_heads,
            rms_norm_eps=config.rms_norm_eps,
            vocab_size=config.vocab_size,
            head_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            num_key_value_heads=config.num_key_value_heads,
            rope_parameters=config.rope_parameters,
            tie_word_embeddings=config.tie_word_embeddings,
            layer_types=config.layer_types,
            sliding_window=config.sliding_window,
        )
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            TransformerBlock(lm_args, use_sliding=lt == "sliding_attention")
            for lt in config.layer_types
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._beta = float(config.rope_parameters["llama_4_scaling_beta"])
        self._orig_max = int(config.rope_parameters["original_max_position_embeddings"])

    def __call__(
        self, input_ids: mx.array, attention_mask: Optional[mx.array] = None
    ) -> mx.array:
        _, seq_len = input_ids.shape
        h = self.embed_tokens(input_ids)
        if attention_mask is not None and attention_mask.ndim != 2:
            fa_mask = swa_mask = attention_mask
        else:
            fa_mask = _build_attention_mask(
                attention_mask, seq_len, h.dtype, is_causal=self.config.is_causal
            )
            swa_mask = (
                _build_attention_mask(
                    attention_mask,
                    seq_len,
                    h.dtype,
                    is_causal=self.config.is_causal,
                    sliding_window=self.config.sliding_window,
                )
                if self.config.sliding_window is not None
                and any(layer.use_sliding for layer in self.layers)
                else fa_mask
            )
        attn_scale = _get_llama_4_attn_scale(
            seq_len, 0, self._beta, self._orig_max
        ).astype(h.dtype)
        for layer in self.layers:
            mask = swa_mask if layer.use_sliding else fa_mask
            h = layer(h, attn_scale=attn_scale, mask=mask)
        return self.norm(h)


class Model(nn.Module):
    """Ministral-3 embedding model with configurable pooling and L2 normalization."""

    def __init__(self, config: ModelArgs):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.model = Ministral3Backbone(config)

    def __call__(
        self, input_ids: mx.array, attention_mask: Optional[mx.array] = None
    ) -> BaseModelOutput:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D, got shape {input_ids.shape}")
        batch_size, seq_len = input_ids.shape
        if attention_mask is None:
            attention_mask = mx.ones((batch_size, seq_len), dtype=mx.int32)
        elif attention_mask.shape != (batch_size, seq_len):
            raise ValueError(
                f"attention_mask shape {attention_mask.shape} doesn't match "
                f"input_ids shape {input_ids.shape}"
            )
        last_hidden_state = self.model(input_ids, attention_mask=attention_mask)
        mode = (self.config.pooling or "avg").lower()
        if mode in ("last", "lasttoken", "last_token"):
            pooled = last_token_pool(last_hidden_state, attention_mask)
        elif mode == "cls":
            pooled = last_hidden_state[:, 0]
        else:
            pooled = mean_pooling(last_hidden_state, attention_mask)
        return BaseModelOutput(
            text_embeds=normalize_embeddings(pooled),
            last_hidden_state=last_hidden_state,
        )

    def sanitize(self, weights: dict) -> dict:
        """Map HuggingFace or MLX Ministral-3 weights onto this module tree."""
        sanitized = {}
        for key, value in weights.items():
            if "lm_head." in key or "rotary_emb.inv_freq" in key:
                continue
            if key.startswith("transformer."):
                new_key = key.replace("transformer.", "model.", 1)
            elif not key.startswith("model.") and "." in key:
                new_key = f"model.{key}"
            else:
                new_key = key
            sanitized[new_key] = value
        return sanitized
