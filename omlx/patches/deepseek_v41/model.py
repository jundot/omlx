# SPDX-License-Identifier: MIT
"""V4.1 text/vision model exposing the mlx-vlm embedding adapter contract."""

import logging

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.base import InputEmbeddingsFeatures

from .config import ModelConfig
from .language import LanguageModel
from .vision import Aligner, ViT

logger = logging.getLogger(__name__)


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = LanguageModel(config)
        if config.vision_enabled:
            self.vision = ViT(config)
            self.aligner = Aligner(config)
            self.image_start = mx.zeros((config.dim,))
            self.image_newline = mx.zeros((config.dim,))
            self.image_end = mx.zeros((config.dim,))

    def encode_images(self, pixel_values, image_grids):
        if not self.config.vision_enabled:
            raise ValueError("No vision encoder in this configuration")
        features = []
        offset = 0
        for height, width in image_grids:
            count = height * width
            features.append(
                self.aligner(
                    self.vision(pixel_values[offset : offset + count], height, width),
                    height,
                    width,
                )
            )
            offset += count
        if offset != pixel_values.shape[0]:
            raise ValueError("Unused image patches")
        return features

    def get_input_embeddings(self, input_ids, pixel_values=None, **kwargs):
        h = self.language_model.embed(input_ids)
        cached = kwargs.get("cached_image_features")
        if pixel_values is None and cached is None:
            if bool(mx.any(input_ids == self.config.image_token_id).item()):
                raise ValueError("Missing pixels for image tokens")
            return InputEmbeddingsFeatures(inputs_embeds=h)
        if not self.config.vision_enabled:
            raise ValueError("No vision encoder in this configuration")
        if input_ids.shape[0] != 1:
            raise ValueError("Prepare image embeddings per request")
        spans, types = kwargs["image_spans"], kwargs["image_types"]
        if cached is not None:
            image_features = cached
        else:
            grids = kwargs["image_grids"]
            if len(grids) != len(spans):
                raise ValueError("Image metadata counts differ")
            image_features = self.encode_images(pixel_values, grids)
        if not (len(image_features) == len(spans) == len(types)):
            raise ValueError("Image metadata counts differ")
        delimiters = {0: self.image_start, 2: self.image_newline, 3: self.image_end}
        for features, (start, length), kinds in zip(image_features, spans, types):
            if kinds.count(1) != len(features) or length != len(kinds):
                raise ValueError("Image layout does not match aligned features")
            values, index = [], 0
            for kind in kinds:
                if kind == 1:
                    values.append(features[index])
                    index += 1
                else:
                    values.append(delimiters[kind])
            if not bool(
                mx.all(
                    input_ids[0, start : start + length] == self.config.image_token_id
                ).item()
            ):
                raise ValueError("Image span does not cover image token ids")
            h[:, start : start + length] = mx.stack(values).astype(h.dtype)
        return InputEmbeddingsFeatures(inputs_embeds=h)

    def __call__(self, input_ids, pixel_values=None, cache=None, **kwargs):
        embeddings = self.get_input_embeddings(input_ids, pixel_values, **kwargs)
        return self.language_model(
            input_ids,
            cache=cache,
            inputs_embeds=(
                embeddings.inputs_embeds if pixel_values is not None else None
            ),
            **{
                k: kwargs[k]
                for k in ("return_hidden", "return_dspark_hidden", "n_confirmed")
                if k in kwargs
            },
        )

    def _engram_tables(self):
        layers = self.language_model.pipeline_layers
        embeds = [layer.engram.embed for layer in layers if "engram" in layer]
        return [embed for embed in embeds if hasattr(embed, "code_scales")]

    def code_engram_scales(self, free_bytes):
        """Keep the scales of n-gram tables on the SSD in RAM, for as many as fit."""
        for table in self._engram_tables():
            needed = table.code_bytes()
            if needed > free_bytes:
                logger.info(
                    "The scales of an n-gram table stay on the SSD: they take %.1f GB "
                    "of RAM, %.1f GB is free below the memory guard's soft limit",
                    needed / 1024**3,
                    max(0, free_bytes) / 1024**3,
                )
            elif needed:
                table.code_scales()
                free_bytes -= needed

    def drop_engram_codes(self):
        """Give that RAM back. Return the bytes."""
        return sum(table.drop_codes() for table in self._engram_tables())

    def close(self):
        closers = []
        offload = getattr(self, "_moe_offload_plan", None)
        if offload is not None:
            closers.append(offload.close)
        for name in ("_engram_prefetch", "_engram_next_prefetch"):
            prefetch = getattr(self.language_model, name, None)
            if prefetch is not None:
                closers.append(prefetch.close)
        for layer in self.language_model.pipeline_layers:
            if "engram" in layer:
                close = getattr(layer.engram.embed, "close", None)
                if close is not None:
                    closers.append(close)

        # Drain the prefetch worker before unmapping tables, even if another
        # cleanup fails. Attempt every closer and preserve the first error.
        error = None
        for close in closers:
            try:
                close()
            except BaseException as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise error
