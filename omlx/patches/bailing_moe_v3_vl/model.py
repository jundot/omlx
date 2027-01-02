# SPDX-License-Identifier: Apache-2.0
"""Ling 3.2 and 3.3 Flash vision-language models on the Ling 3.x text model.

The M-RoPE layout (``apply_video_rope``) and the image position index
(``get_rope_index``) follow inclusionAI's ``modeling_bailing_moe_v3_vl.py``
(Apache-2.0) at revision e3042e5 of inclusionAI/Ling-3.2-flash.
Ling 3.3 uses the centered spatial coordinates from inclusionAI/Ling-3.3-flash
at revision dc830a5 (``modeling_bailing_moe_v3_3.py``).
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
from mlx_vlm.models.qwen3_vl.vision import VisionModel

from ..bailing_hybrid import apply_bailing_hybrid_patch, dspark
from ..bailing_hybrid.kda_decode import MAX_FUSED_TOKENS
from ..deepseek_v41.mtp import ConfidenceCut
from ..mlx_lm_mtp import deepseek_v4_dspark, get_mtp_depth, is_mtp_depth_fixed
from ..mlx_vlm_masked_scatter import masked_scatter
from . import LING_DSPARK_BLOCK, with_nextn_default

apply_bailing_hybrid_patch()
bailing_hybrid = importlib.import_module("mlx_lm.models.bailing_hybrid")

_DRAFT_CUT = 0.25


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    text_config: dict
    vision_config: dict
    image_token_id: int
    quantization_config: dict | None = None
    video_token_id: int | None = None


class _Merger(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.hidden_size = config.hidden_size * config.spatial_merge_size**2
        self.norm = nn.LayerNorm(config.hidden_size, eps=1e-6)

    def __call__(self, x: mx.array) -> mx.array:
        return self.norm(x).reshape(-1, self.hidden_size)


class _HeadCache(KVCache):
    rope_deltas = None


def text_model_args(args: ModelArgs):
    """The Ling 3.x text model arguments of a Ling Flash config."""
    text_config = with_nextn_default(vars(args))["text_config"]
    text = {
        "num_shared_experts": 1,
        **text_config,
        "quantization_config": args.quantization_config,
    }
    return bailing_hybrid.ModelArgs.from_dict(text)


class Model(bailing_hybrid.Model):
    _omlx_dspark_decode_enabled = False

    def __init__(self, args: ModelArgs):
        super().__init__(text_model_args(args))
        if not self.args.rope_interleave:
            raise ValueError("Ling VL checkpoints need rope_interleave=true")
        if self.args.rope_scaling is not None:
            raise ValueError("Ling VL M-RoPE does not support rope_scaling")
        self.model_type = args.model_type
        self.image_token_id = args.image_token_id
        self.video_token_id = args.video_token_id
        self._interleaved_frames = args.text_config.get(
            "use_interleaved_frame_timestamp", False
        )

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
        self._mrope_planes = mx.array(
            [1 + i % 2 for i in range(height + width)] + [0] * temporal
        )
        self._inv_freq = 1.0 / self.args.rope_theta ** (
            mx.arange(0, rope_dims, 2, dtype=mx.float32) / rope_dims
        )
        self._rope_deltas = None

    @property
    def language_model(self) -> Model:
        return self

    def __call__(self, inputs, cache=None, *args, position_ids=None, **kwargs):
        if position_ids is not None and kwargs.get("rotary") is None:
            if kwargs.get("inputs_embeds") is None:
                kwargs["rotary"] = position_ids[0, :, 0]
            else:
                kwargs["rotary"] = self.rotary(position_ids)
                offset = cache[self.model._attn_idx].offset if cache else 0
                rows = mx.array(offset).reshape(-1, 1) + mx.arange(inputs.shape[1])
                kwargs["rope_deltas"] = position_ids - rows
        return super().__call__(inputs, cache, *args, **kwargs)

    def attach_dspark(self, path):
        """Bind the separate Ling 3.3 draft after loading the target weights."""
        self.mtp = dspark.Drafter(path, self)
        self._omlx_dspark_decode_enabled = True
        self._omlx_mtp_decode_enabled = True
        self._omlx_mtp_row_exact_verify = True
        self._omlx_mtp_max_verify_rows = MAX_FUSED_TOKENS
        self._omlx_mtp_chain = True
        self._omlx_mtp_depth = min(get_mtp_depth(), LING_DSPARK_BLOCK)
        self._omlx_mtp_depth_fixed = is_mtp_depth_fixed()

    def make_mtp_depth_sizer(self, gen_batch, depth):
        return ConfidenceCut(_DRAFT_CUT, depth)

    def _omlx_mtp_sampled_multi_row(self, rows, cache):
        return True

    def dspark_append_context(self, hidden_rows, cache, *, start_offset=None):
        self.mtp.append_context(hidden_rows, cache, start_offset=start_offset)

    def dspark_forward(self, hidden_rows, anchor, cache, *, draft_length):
        logits, hidden = self.mtp.forward(hidden_rows, anchor, cache, draft_length)
        object.__setattr__(self, "_dspark_hidden", hidden)
        return logits, hidden

    def dspark_markov(self, previous):
        return self.mtp.markov(previous)

    def dspark_confidence(self, previous):
        return self.mtp.confidence(self._dspark_hidden, previous)

    def mtp_take_primed(self, cache, main_token, cache_offset=None):
        if self._omlx_dspark_decode_enabled:
            return deepseek_v4_dspark.take_primed(self, cache, main_token, cache_offset)
        return None

    def make_mtp_cache(self):
        if self._omlx_dspark_decode_enabled:
            return self.mtp.make_cache()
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

    def image_position_ids(
        self, input_ids, image_grid_thw, video_grid_thw=None, mask=None
    ):
        """M-RoPE positions and per-row deltas, as the reference get_rope_index."""
        merge = self.model.visual.spatial_merge_size
        ids = np.array(input_ids)
        valid = None if mask is None else np.asarray(mask, dtype=bool)
        grids = {}
        if image_grid_thw is not None:
            grids[self.image_token_id] = iter(image_grid_thw.tolist())
        if video_grid_thw is not None:
            frames = video_grid_thw.tolist()
            if self._interleaved_frames:
                frames = [(1, h, w) for t, h, w in frames for _ in range(t)]
            grids[self.video_token_id] = iter(frames)
        batch, length = ids.shape
        positions = np.zeros((3, batch, length), dtype=np.int32)
        deltas = np.zeros((batch, 1), dtype=np.int32)
        for row in range(batch):
            columns = np.arange(length) if valid is None else np.flatnonzero(valid[row])
            tokens = ids[row, columns]
            index = current = 0
            while index < len(tokens):
                token = tokens[index]
                if token not in grids:
                    positions[:, row, columns[index]] = current
                    current += 1
                    index += 1
                    continue
                grid = next(grids[token], None)
                if grid is None:
                    raise ValueError("Visual placeholder has no grid")
                t, h, w = grid
                h, w = h // merge, w // merge
                stop = index + t * h * w
                if (
                    stop <= index
                    or stop > len(tokens)
                    or not np.all(tokens[index:stop] == token)
                ):
                    raise ValueError("Visual placeholder span does not match its grid")
                offsets = np.arange(stop - index)
                span = columns[index:stop]
                if self.args.index_compress_ratio > 1:
                    time = current + 2 * (offsets // (h * w))
                    positions[0, row, span] = time
                    positions[1, row, span] = time + offsets // w % h - (h - 1) // 2
                    positions[2, row, span] = time + offsets % w - (w - 1) // 2
                    current = time[-1] + 1
                else:
                    positions[0, row, span] = current
                    positions[1, row, span] = current + offsets // (w * t)
                    positions[2, row, span] = current + offsets % w
                    current += max(h, w)
                index = stop
            deltas[row] = current - len(tokens)
        if any(next(grid, None) is not None for grid in grids.values()):
            raise ValueError("Visual grid has no matching placeholder")
        return mx.array(positions), mx.array(deltas)

    def get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        embeds = self.model.word_embeddings(input_ids)
        video = kwargs.get("pixel_values_videos")
        if pixel_values is None and video is None:
            self._rope_deltas = None
            return InputEmbeddingsFeatures(inputs_embeds=embeds)
        image_grid = kwargs.get("image_grid_thw")
        video_grid = kwargs.get("video_grid_thw")
        position_ids, deltas = self.image_position_ids(
            input_ids, image_grid, video_grid, kwargs.get("mask")
        )
        cached = kwargs.get("cached_image_features")
        for pixels, grid, token in (
            (pixel_values, image_grid, self.image_token_id),
            (video, video_grid, self.video_token_id),
        ):
            if pixels is None:
                continue
            if grid is None or token is None:
                raise ValueError(
                    "Visual input requires a grid and a placeholder token ID"
                )
            features = cached if cached is not None else self.encode_image(pixels, grid)
            cached = None
            mask = mx.broadcast_to((input_ids == token)[..., None], embeds.shape)
            embeds = masked_scatter(embeds, mask, features.astype(embeds.dtype))
        self._rope_deltas = deltas
        return InputEmbeddingsFeatures(inputs_embeds=embeds, position_ids=position_ids)

    def sanitize(self, weights):
        weights = self.model.visual.sanitize(weights)
        weights = {
            re.sub(r"^linear_proj\.(\d+)\.", r"linear_proj.layers.\1.", k): v
            for k, v in weights.items()
        }
        return super().sanitize(weights)
