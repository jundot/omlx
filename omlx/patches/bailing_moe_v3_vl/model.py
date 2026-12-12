# SPDX-License-Identifier: Apache-2.0
"""Ling 3.2 Flash vision-language model on the vendored Ling 3.x text model.

The M-RoPE layout (``apply_video_rope``) and the image position index
(``get_rope_index``) follow inclusionAI's ``modeling_bailing_moe_v3_vl.py``
(Apache-2.0) at revision e3042e5 of inclusionAI/Ling-3.2-flash.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import BaseModelArgs
from mlx_lm.models.cache import KVCache
from mlx_vlm.models.base import InputEmbeddingsFeatures
from mlx_vlm.models.qwen3_vl.config import VisionConfig
from mlx_vlm.models.qwen3_vl.qwen3_vl import masked_scatter
from mlx_vlm.models.qwen3_vl.vision import VisionModel

from ..bailing_hybrid import apply_bailing_hybrid_patch
from . import with_nextn_default

apply_bailing_hybrid_patch()
bailing_hybrid = importlib.import_module("mlx_lm.models.bailing_hybrid")


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    text_config: dict
    vision_config: dict
    image_token_id: int
    quantization_config: dict | None = None


# Ling sets disable_merger_proj: Qwen3-VL's merger keeps only its LayerNorm.
class _Merger(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.hidden_size = config.hidden_size * config.spatial_merge_size**2
        self.norm = nn.LayerNorm(config.hidden_size, eps=1e-6)

    def __call__(self, x: mx.array) -> mx.array:
        return self.norm(x).reshape(-1, self.hidden_size)


class _HeadCache(KVCache):
    # M-RoPE offset of the head's next row; None keeps Ling's 1-D head rope.
    rope_deltas = None


def text_model_args(args: ModelArgs):
    """The Ling 3.x text model arguments of a Ling 3.2 Flash config."""
    text_config = with_nextn_default(vars(args))["text_config"]
    # The released config omits num_shared_experts; the reference config defaults it to 1.
    text = {
        "num_shared_experts": 1,
        **text_config,
        "quantization_config": args.quantization_config,
    }
    return bailing_hybrid.ModelArgs.from_dict(text)


class Model(bailing_hybrid.Model):
    def __init__(self, args: ModelArgs):
        super().__init__(text_model_args(args))
        if not self.args.rope_interleave:
            raise ValueError("Ling VL checkpoints need rope_interleave=true")
        if self.args.rope_scaling is not None:
            raise ValueError("Ling VL M-RoPE does not support rope_scaling")
        self.model_type = args.model_type
        self.image_token_id = args.image_token_id

        vision = VisionConfig.from_dict(
            {
                **args.vision_config,
                "model_type": "qwen3_vl",
                "deepstack_visual_indexes": [],
            }
        )
        self.model.visual = VisionModel(vision)
        self.model.visual.merger = _Merger(vision)
        hidden = self.args.hidden_size
        self.linear_proj = nn.Sequential(
            nn.Linear(self.model.visual.merger.hidden_size, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )

        self._mrope_section = tuple(args.text_config["mrope_section"])
        temporal, height, width = self._mrope_section
        rope_dims = self.args.qk_rope_head_dim
        if 2 * (temporal + height + width) != rope_dims:
            raise ValueError(f"mrope_section does not cover {rope_dims} rotary dims")
        # Each rotated pair reads one position plane: H and W alternate over the
        # first height + width pairs and T covers the rest.
        self._mrope_planes = mx.array(
            [1 + i % 2 for i in range(height + width)] + [0] * temporal
        )
        self._inv_freq = 1.0 / self.args.rope_theta ** (
            mx.arange(0, rope_dims, 2, dtype=mx.float32) / rope_dims
        )
        # Per-prompt M-RoPE state the VLM engine reads and clears.
        self._position_ids = None
        self._rope_deltas = None

    @property
    def language_model(self) -> Model:
        # The model is its own text decoder, so Lightning MTP primes on the
        # object whose forward captures the prompt.
        return self

    def __call__(self, inputs, cache=None, *args, position_ids=None, **kwargs):
        """The text forward; ``position_ids`` are ``(3, batch, length)``.

        Token-only rows hold one consecutive position in all three planes, where
        M-RoPE is plain RoPE from each row's first position.
        """
        if position_ids is not None and kwargs.get("rotary") is None:
            if kwargs.get("inputs_embeds") is None:
                kwargs["rotary"] = position_ids[0, :, 0]
            else:
                kwargs["rotary"] = self.rotary(position_ids)
                # Image prompt rows come with their embeddings; the MTP head
                # continues decode at the last offset, so only these reach it.
                offset = cache[self.model._attn_idx].offset if cache else 0
                rows = mx.array(offset).reshape(-1, 1) + mx.arange(inputs.shape[1])
                kwargs["rope_deltas"] = position_ids - rows
        return super().__call__(inputs, cache, *args, **kwargs)

    def make_mtp_cache(self):
        return [_HeadCache() for _ in self.mtp] if hasattr(self, "mtp") else []

    def mtp_forward(
        self,
        h,
        input_ids,
        cache=None,
        return_hidden=False,
        logits_keep=0,
        rope_deltas=None,
    ):
        """Ling's MTP head at the trunk's M-RoPE positions.

        ``rope_deltas`` are the ``(3, batch, length)`` position offsets of the
        trunk rows of ``h``. Without them the head continues at the last
        offset its cache saw.
        """
        head = cache[0] if cache else None
        if rope_deltas is None and head is not None:
            rope_deltas = head.rope_deltas
        if rope_deltas is None:
            return super().mtp_forward(h, input_ids, cache, return_hidden, logits_keep)
        start = 0 if head is None else head.offset
        rotary = self.rotary(start + mx.arange(h.shape[1]) + rope_deltas)
        if head is not None:
            head.rope_deltas = rope_deltas[..., -1:]
        return super().mtp_forward(
            h, input_ids, cache, return_hidden, logits_keep, rotary=rotary
        )

    @property
    def vision_tower(self) -> VisionModel:
        return self.model.visual

    def rotary(self, position_ids: mx.array) -> tuple[mx.array, mx.array]:
        """Cos and sin of the M-RoPE angles for ``(3, batch, length)`` positions."""
        planes = position_ids.astype(mx.float32)[self._mrope_planes]
        angles = (planes.transpose(1, 2, 0) * self._inv_freq)[:, None]
        return mx.cos(angles), mx.sin(angles)

    def encode_image(self, pixel_values, image_grid_thw=None, **kwargs):
        dtype = self.model.visual.patch_embed.proj.weight.dtype
        features, _ = self.model.visual(pixel_values.astype(dtype), image_grid_thw)
        return self.linear_proj(features)

    def image_position_ids(self, input_ids, image_grid_thw):
        """M-RoPE positions and per-row deltas, as the reference get_rope_index."""
        merge = self.model.visual.spatial_merge_size
        ids = np.array(input_ids)
        grids = iter(np.array(image_grid_thw).tolist())
        batch, length = ids.shape
        positions = np.zeros((3, batch, length), dtype=np.int32)
        deltas = np.zeros((batch, 1), dtype=np.int32)
        for row in range(batch):
            index = current = 0
            while index < length:
                if ids[row, index] != self.image_token_id:
                    positions[:, row, index] = current
                    current += 1
                    index += 1
                    continue
                t, h, w = next(grids)
                h, w = h // merge, w // merge
                offsets = np.arange(t * h * w)
                span = slice(index, index + offsets.size)
                positions[0, row, span] = current
                positions[1, row, span] = current + offsets // (w * t)
                positions[2, row, span] = current + offsets % w
                current += max(h, w)
                index += offsets.size
            deltas[row] = positions[:, row].max() + 1 - length
        return mx.array(positions), mx.array(deltas)

    def get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        embeds = self.model.word_embeddings(input_ids)
        if pixel_values is None:
            self._rope_deltas = None
            return InputEmbeddingsFeatures(inputs_embeds=embeds)
        image_grid_thw = kwargs["image_grid_thw"]
        features = kwargs.get("cached_image_features")
        if features is None:
            features = self.encode_image(pixel_values, image_grid_thw)
        mask = mx.broadcast_to(
            (input_ids == self.image_token_id)[..., None], embeds.shape
        )
        embeds = masked_scatter(embeds, mask, features.astype(embeds.dtype))
        position_ids, deltas = self.image_position_ids(input_ids, image_grid_thw)
        self._rope_deltas = deltas
        return InputEmbeddingsFeatures(inputs_embeds=embeds, position_ids=position_ids)

    def sanitize(self, weights):
        weights = self.model.visual.sanitize(weights)
        weights = {
            re.sub(r"^linear_proj\.(\d+)\.", r"linear_proj.layers.\1.", k): v
            for k, v in weights.items()
        }
        return super().sanitize(weights)
