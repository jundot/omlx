# SPDX-License-Identifier: Apache-2.0
"""Top-level Mistral Large 5 VLM/LLM Model class for oMLX."""

from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.base import InputEmbeddingsFeatures

from .config import ModelConfig
from .language import LanguageModel
from .vision import MistralLarge5MultiModalProjector, build_vision_tower


class Model(nn.Module):
    """Mistral Large 5 multimodal (Pixtral + hybrid GDP/DSA MoE) model."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = LanguageModel(config.text_config)
        if config.vision_config is not None:
            self.vision_tower: nn.Module | None = build_vision_tower(
                config.vision_config
            )
            self.multi_modal_projector: MistralLarge5MultiModalProjector | None = (
                MistralLarge5MultiModalProjector(config)
            )
        else:
            self.vision_tower = None
            self.multi_modal_projector = None

    @staticmethod
    def _merge_image_features(
        image_token_index: int,
        image_features: mx.array,
        inputs_embeds: mx.array,
        input_ids: mx.array,
    ) -> mx.array:
        if image_features.ndim == 3 and image_features.shape[0] == 1:
            image_features = image_features.squeeze(0)
        image_features = image_features.astype(inputs_embeds.dtype)

        batch_size, seq_len = input_ids.shape
        outputs = []
        feat_offset = 0
        for b in range(batch_size):
            ids_b = input_ids[b]
            emb_b = inputs_embeds[b]
            mask_b = ids_b == image_token_index
            positions = mx.where(mask_b, mx.arange(seq_len, dtype=mx.int32), -1)
            pos_list = [int(p) for p in positions.tolist() if p >= 0]
            n_img = len(pos_list)
            if n_img == 0:
                outputs.append(emb_b)
                continue
            feats_b = image_features[feat_offset : feat_offset + n_img]
            feat_offset += n_img
            idx_arr = mx.array(pos_list, dtype=mx.int32)
            emb_b = emb_b.at[idx_arr].add(feats_b - emb_b[idx_arr])
            outputs.append(emb_b)
        return mx.stack(outputs, axis=0)

    def get_input_embeddings(
        self,
        input_ids: mx.array | None = None,
        pixel_values: mx.array | None = None,
        **kwargs: Any,
    ) -> InputEmbeddingsFeatures:
        assert input_ids is not None
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        if pixel_values is None or self.vision_tower is None or self.multi_modal_projector is None:
            return InputEmbeddingsFeatures(inputs_embeds=inputs_embeds)

        image_sizes = kwargs.get("image_sizes")
        cached = kwargs.get("cached_image_features")
        if cached is not None:
            merged = self._merge_image_features(
                self.config.image_token_index,
                cached,
                inputs_embeds,
                input_ids,
            )
            return InputEmbeddingsFeatures(inputs_embeds=merged)

        if isinstance(pixel_values, list):
            images = pixel_values
        elif pixel_values.ndim == 3:
            images = [pixel_values]
        else:
            images = [pixel_values[i : i + 1] for i in range(pixel_values.shape[0])]

        if image_sizes is None or len(image_sizes) != len(images):
            got_len = 0 if image_sizes is None else len(image_sizes)
            raise ValueError(
                f"image_sizes length ({got_len}) must match batch size ({len(images)})"
            )

        # PixtralVisionModel builds a dense (total_patches)^2 block mask
        # across batched images; encode one image at a time.
        feats_list: list[mx.array] = []
        for idx_img, pv in enumerate(images):
            pv_arr = pv if isinstance(pv, mx.array) else mx.array(pv)
            if pv_arr.ndim == 3:
                pv_arr = pv_arr[None, ...]
            raw_size = image_sizes[idx_img]
            h_i, w_i = int(raw_size[0]), int(raw_size[1])
            single_size = [[h_i, w_i]]
            pv_arr = pv_arr[:, :, :h_i, :w_i]
            selected, _ = self.vision_tower(
                pv_arr.transpose(0, 2, 3, 1),
                output_hidden_states=False,
                image_sizes=single_size,
            )
            if selected.ndim == 3 and selected.shape[0] == 1:
                selected = selected.squeeze(0)
            feat = self.multi_modal_projector(selected, single_size)
            if len(images) > 1:
                mx.eval(feat)
            feats_list.append(feat)
        image_features = (
            feats_list[0]
            if len(feats_list) == 1
            else mx.concatenate(feats_list, axis=0)
        )

        merged = self._merge_image_features(
            self.config.image_token_index,
            image_features,
            inputs_embeds,
            input_ids,
        )
        return InputEmbeddingsFeatures(inputs_embeds=merged)

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: mx.array | None = None,
        cache: list[Any] | None = None,
        **kwargs: Any,
    ):
        emb = self.get_input_embeddings(input_ids, pixel_values, **kwargs)
        return self.language_model(
            inputs=None,
            inputs_embeds=emb.inputs_embeds,
            cache=cache,
            skip_logits=kwargs.get("skip_logits", False),
            return_hidden=kwargs.get("return_hidden", False),
        )

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        cleaned: dict[str, mx.array] = {}
        for k, v in weights.items():
            if k.endswith((".qscale_weight", ".qscale_act")):
                continue
            if k.startswith("language_model.mtp.") and "mtp" not in self.language_model:
                continue
            if k == "vision_tower.patch_conv.weight" and v.ndim == 4 and v.shape[1] == 3 and v.shape[-1] != 3:
                v = v.transpose(0, 2, 3, 1)
            cleaned[k] = v
        return cleaned
