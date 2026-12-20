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

    @property
    def _omlx_mtp_multi_request(self) -> bool:
        return bool(getattr(self.language_model, "_omlx_mtp_multi_request", False))

    @property
    def _omlx_mtp_batch_rollback(self) -> bool:
        return bool(getattr(self.language_model, "_omlx_mtp_batch_rollback", False))

    @property
    def _omlx_mtp_max_batch(self) -> int | None:
        return getattr(self.language_model, "_omlx_mtp_max_batch", None)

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
            image_features = cached
        elif isinstance(pixel_values, list):
            feats_list: list[mx.array] = []
            for idx_img, pv in enumerate(pixel_values):
                pv_arr = mx.array(pv)
                if pv_arr.ndim == 3:
                    pv_arr = pv_arr[None, ...]
                sz = [image_sizes[idx_img]] if image_sizes is not None else None
                *_, hidden_states = self.vision_tower(
                    pv_arr.transpose(0, 2, 3, 1),
                    output_hidden_states=True,
                    image_sizes=sz,
                )
                selected = hidden_states[-1]
                if selected.ndim == 3 and selected.shape[0] == 1:
                    selected = selected.squeeze(0)
                feats_list.append(self.multi_modal_projector(selected, sz))
            image_features = mx.concatenate(feats_list, axis=0)
        else:
            if pixel_values.ndim == 3:
                pixel_values = pixel_values[None, ...]
            *_, hidden_states = self.vision_tower(
                pixel_values.transpose(0, 2, 3, 1),
                output_hidden_states=True,
                image_sizes=image_sizes,
            )
            selected = hidden_states[-1]
            if selected.ndim == 3 and selected.shape[0] == 1:
                selected = selected.squeeze(0)
            image_features = self.multi_modal_projector(selected, image_sizes)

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
