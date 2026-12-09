# SPDX-License-Identifier: Apache-2.0
"""
Native QZhou-Embedding-Zh (``QZhouModel``) adapter for omlx.

A Qwen3 decoder with Token Prepending on zero-based layers 1-7, last-token
pooling and the sentence-transformers Dense projection (4096 -> 1792), as in
Kingsoft's ``modeling_qzhou.py``. Inputs must use the publisher's PromptEOL
template, which contains ``<|im_start|>``.
"""

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_causal_mask
from mlx_vlm.models.qwen3.config import ModelConfig as _Qwen3Config
from mlx_vlm.models.qwen3.language import Qwen3Model

from .base_model import BaseModelOutput

PST_TOKEN_ID = 151644  # <|im_start|>, the Token Prepending placeholder
TP_LAYERS = range(1, 8)


@dataclass
class ModelArgs(_Qwen3Config):
    architectures: list[str] | None = None


class Model(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.model = Qwen3Model(config)

    def __call__(
        self, input_ids: mx.array, attention_mask: mx.array
    ) -> BaseModelOutput:
        length = input_ids.shape[1]
        is_pst = input_ids == PST_TOKEN_ID
        if not mx.all(mx.any(is_pst, axis=1)).item():
            raise ValueError(
                "QZhou-Embedding input must use the PromptEOL template "
                "(missing <|im_start|>)"
            )
        h = self.model.embed_tokens(input_ids)
        keep = create_causal_mask(length) & (attention_mask != 0)[:, None, None, :]
        mask = mx.where(keep, 0.0, mx.finfo(h.dtype).min).astype(h.dtype)
        first = mx.argmax(is_pst.astype(mx.int32), axis=1)
        slot = (mx.arange(length)[None, :] == first[:, None])[..., None]
        for index, layer in enumerate(self.model.layers):
            if index in TP_LAYERS:
                # The tokenizer pads left, so position -1 is a real token in every row.
                h = mx.where(slot, h[:, -1:, :], h)
            h = layer(h, mask)
        return BaseModelOutput(last_hidden_state=self.model.norm(h))

    def sanitize(self, weights: dict) -> dict:
        return {
            f"model.{key}": (
                value.astype(mx.float16) if value.dtype == mx.bfloat16 else value
            )
            for key, value in weights.items()
        }
