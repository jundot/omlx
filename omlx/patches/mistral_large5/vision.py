# SPDX-License-Identifier: Apache-2.0
"""Pixtral vision tower wrapper and multimodal projector for Mistral Large 5."""

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.pixtral.vision import PixtralVisionModel

from .config import ModelConfig, VisionConfig


class MistralLarge5PatchMerger(nn.Module):
    """Vectorized spatial patch merger matching Mistral's unfold channel-major order."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        assert config.vision_config is not None
        hidden_size = config.vision_config.hidden_size
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.vision_config.patch_size
        self.merging_layer = nn.Linear(
            hidden_size * (self.spatial_merge_size**2),
            hidden_size,
            bias=False,
        )

    def __call__(self, image_features: mx.array, image_sizes: mx.array) -> mx.array:
        m = self.spatial_merge_size
        grid_sizes = [
            (
                int(sz[0].item() if hasattr(sz[0], "item") else sz[0]) // self.patch_size,
                int(sz[1].item() if hasattr(sz[1], "item") else sz[1]) // self.patch_size,
            )
            for sz in image_sizes
        ]
        if image_features.ndim == 3 and image_features.shape[0] == 1:
            image_features = image_features.squeeze(0)
        d = image_features.shape[-1]

        merged_chunks = []
        offset = 0
        for h, w in grid_sizes:
            n_toks = h * w
            tokens = image_features[offset : offset + n_toks]
            offset += n_toks
            h_m, w_m = h // m, w // m
            # Channel-major unfold order: (h_m, m, w_m, m, d) -> (h_m, w_m, d, m, m)
            grid = (
                tokens.reshape(h_m, m, w_m, m, d)
                .transpose(0, 2, 4, 1, 3)
                .reshape(h_m * w_m, d * m * m)
            )
            merged_chunks.append(grid)

        return self.merging_layer(mx.concatenate(merged_chunks, axis=0))


class MistralLarge5MultiModalProjector(nn.Module):
    """Pre-norm + spatial patch merger + 2-layer GELU adapter for Mistral Large 5."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        assert config.vision_config is not None
        vis_dim = config.vision_config.hidden_size
        text_dim = config.text_config.hidden_size
        self.add_pre_norm = config.add_pre_mm_projector_layer_norm
        if self.add_pre_norm:
            self.norm = nn.RMSNorm(vis_dim, eps=config.text_config.rms_norm_eps)
        self.patch_merger = MistralLarge5PatchMerger(config)
        self.linear_1 = nn.Linear(vis_dim, text_dim, bias=config.adapter_bias)
        self.gelu = nn.GELU(
            approx="tanh" if config.projector_gelu_tanh_approximate else "none"
        )
        self.linear_2 = nn.Linear(text_dim, text_dim, bias=config.adapter_bias)

    def __call__(self, x: mx.array, image_sizes: mx.array) -> mx.array:
        if self.add_pre_norm:
            x = self.norm(x)
        x = self.patch_merger(x, image_sizes)
        return self.linear_2(self.gelu(self.linear_1(x)))


def build_vision_tower(config: VisionConfig) -> PixtralVisionModel:
    """Instantiate mlx_vlm's PixtralVisionModel from our VisionConfig."""
    from mlx_vlm.models.pixtral.config import VisionConfig as PixtralVisionConfig

    pix_cfg = PixtralVisionConfig.from_dict(
        {
            "model_type": "pixtral",
            "hidden_size": config.hidden_size,
            "intermediate_size": config.intermediate_size,
            "num_hidden_layers": config.num_hidden_layers,
            "num_attention_heads": config.num_attention_heads,
            "head_dim": config.head_dim,
            "num_channels": config.num_channels,
            "image_size": config.image_size,
            "patch_size": config.patch_size,
            "rope_theta": config.rope_theta,
        }
    )
    return PixtralVisionModel(pix_cfg)
