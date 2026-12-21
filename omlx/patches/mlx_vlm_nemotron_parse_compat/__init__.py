# SPDX-License-Identifier: Apache-2.0
"""Give Nemotron 3.5 Parse prompts one placeholder per visual-prefix embedding."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
from mlx_vlm.models.nemotron_parse_v3_5 import config as np_config
from mlx_vlm.models.nemotron_parse_v3_5 import nemotron_parse_v3_5 as np_model
from mlx_vlm.models.nemotron_parse_v3_5 import (
    processing_nemotron_parse_v3_5 as np_processing,
)

_APPLIED = False
_original_processor_call = np_processing.Processor.__call__


def apply_mlx_vlm_nemotron_parse_compat_patch() -> bool:
    """Install the placeholder hooks on mlx-vlm's nemotron_parse_v3_5."""
    global _APPLIED
    if _APPLIED:
        return False

    np_config.ModelConfig.image_token_id = np_config.ModelConfig.pad_token_id
    np_model.Model.get_input_embeddings = _get_input_embeddings
    np_processing.Processor.__call__ = _processor_call
    _APPLIED = True
    return True


def _get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
    if input_ids is None or pixel_values is None:
        raise ValueError("Nemotron 3.5 requires prompt input_ids and pixel_values")
    vision = self.vision_tower(
        pixel_values, kwargs.get("image_sizes"), kwargs.get("content_sizes")
    )
    count = vision.shape[1]
    if (
        input_ids.shape[1] > count
        and mx.all(input_ids[:, :count] == self.config.pad_token_id).item()
    ):
        input_ids = input_ids[:, count:]
    text = self.language_model.embed(input_ids)
    return np_model.InputEmbeddingsFeatures(
        inputs_embeds=mx.concatenate([vision.astype(text.dtype), text], axis=1)
    )


def _processor_call(self, images=None, text=None, return_tensors=None, **kwargs):
    data = _original_processor_call(self, images, text, return_tensors, **kwargs)
    if images is None or text is None:
        return data

    height, width = (int(v) for v in data["image_sizes"][0])
    count = (height // 16) * (width // 64) + 1
    ids = np.asarray(data["input_ids"])
    placeholders = np.full(
        (ids.shape[0], count), np_config.ModelConfig.pad_token_id, ids.dtype
    )
    data["input_ids"] = np.concatenate([placeholders, ids], axis=1)
    mask = data.get("attention_mask")
    if mask is not None:
        mask = np.asarray(mask)
        data["attention_mask"] = np.concatenate(
            [np.ones((mask.shape[0], count), mask.dtype), mask], axis=1
        )
    return data
