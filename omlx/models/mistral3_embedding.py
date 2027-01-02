# SPDX-License-Identifier: Apache-2.0
"""Mistral3 / Nemotron-3.5-Embed multimodal embedding adapter.

Supports text, image and mixed image+text embedding for composite
``Mistral3Model`` checkpoints (e.g. nvidia/Nemotron-3.5-Embed-8B-NVFP4).
The text tower is a bidirectional Ministral-3 model, images go through the
checkpoint's Pixtral vision encoder + Mistral3 projector and replace the
[IMG] token embeddings before the text tower runs.

The chat template / image-token layout / pooling follow NVIDIA's reference
implementation; the vision/projector layout follows mlx-vlm.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.ministral3 import (
    LanguageModel,
    _get_llama_4_attn_scale,
)
from mlx_lm.models.ministral3 import ModelArgs as _Ministral3LMArgs
from mlx_vlm.models.mistral3.mistral3 import Mistral3MultiModalProjector
from mlx_vlm.models.pixtral.image_processing_pixtral import PixtralImageProcessor
from mlx_vlm.models.pixtral.vision import VisionModel
from mlx_vlm.utils import get_model_and_args, update_module_configs

from ..utils.image import load_image
from .base_model import BaseModelOutput, normalize_embeddings

_DEFAULT_MAX_INPUT_TOKENS = 32768
_IMG_TOKEN = "[IMG]"
_IMG_BREAK_TOKEN = "[IMG_BREAK]"
_IMG_END_TOKEN = "[IMG_END]"


@dataclass
class ModelArgs:
    text_config: dict[str, Any]
    vision_config: dict[str, Any] | None = None
    image_token_index: int = 10
    vision_feature_layer: int = -1
    spatial_merge_size: int = 2
    multimodal_projector_bias: bool = False
    pooling: str = "avg"
    is_causal: bool = False
    max_input_length: int = _DEFAULT_MAX_INPUT_TOKENS

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> ModelArgs:
        text_config = dict(config.get("text_config") or config)
        text_config["model_type"] = "ministral3"
        vision_config = config.get("vision_config")
        return cls(
            text_config=text_config,
            vision_config=(
                dict(vision_config) if isinstance(vision_config, dict) else None
            ),
            image_token_index=int(
                config.get("image_token_index", config.get("image_token_id", 10))
            ),
            vision_feature_layer=int(config.get("vision_feature_layer", -1)),
            spatial_merge_size=int(config.get("spatial_merge_size", 2)),
            multimodal_projector_bias=bool(
                config.get("multimodal_projector_bias", False)
            ),
            pooling=str(config.get("pooling", text_config.get("pooling", "avg"))),
            is_causal=bool(
                config.get("is_causal", text_config.get("is_causal", False))
            ),
        )

    @property
    def hidden_size(self) -> int:
        return int(self.text_config["hidden_size"])

    @property
    def vocab_size(self) -> int:
        return int(self.text_config.get("vocab_size", 0))

    @property
    def max_position_embeddings(self) -> int:
        return int(self.text_config.get("max_position_embeddings", 0))

    @property
    def model_type(self) -> str:
        return "mistral3"


class Model(nn.Module):
    """Bidirectional Ministral-3 text tower + Pixtral vision + Mistral3 projector."""

    def __init__(self, config: ModelArgs):
        super().__init__()
        self.config = config
        self.max_input_length = int(config.max_input_length)
        self.image_token_index = int(config.image_token_index)
        self.is_causal = bool(config.is_causal)
        self.language_model = LanguageModel(
            _Ministral3LMArgs.from_dict(config.text_config)
        )
        self.vision_tower = None
        self.multi_modal_projector = None
        self.patch_size = 14
        self.spatial_merge_size = int(config.spatial_merge_size)
        self.vision_feature_layer = int(config.vision_feature_layer)
        if config.vision_config:
            cfg = {
                "model_type": "mistral3",
                "text_config": config.text_config,
                "vision_config": config.vision_config,
                "image_token_index": self.image_token_index,
                "vision_feature_layer": self.vision_feature_layer,
                "spatial_merge_size": self.spatial_merge_size,
                "multimodal_projector_bias": bool(config.multimodal_projector_bias),
            }
            arch, _ = get_model_and_args(config={"model_type": "mistral3"})
            mc = update_module_configs(
                arch.ModelConfig.from_dict(cfg), arch, cfg, ["text", "vision"]
            )
            self.vision_tower = VisionModel(mc.vision_config)
            self.multi_modal_projector = Mistral3MultiModalProjector(mc)
            self.patch_size = int(mc.vision_config.patch_size)
            self.spatial_merge_size = int(mc.spatial_merge_size)
            self.vision_feature_layer = int(mc.vision_feature_layer)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        sanitized: dict[str, mx.array] = {}
        vision_cfg = self.config.vision_config or {}
        num_channels = vision_cfg.get("num_channels", 3)
        for key, value in weights.items():
            if key.startswith("model."):
                key = key[len("model.") :]
            if "rotary_emb.inv_freq" in key or key == "lm_head.weight":
                continue
            if key.startswith("language_model."):
                sanitized[key] = value
                continue
            if key.startswith("vision_tower."):
                if not key.startswith("vision_tower.vision_model."):
                    key = "vision_tower.vision_model." + key[len("vision_tower.") :]
                if "position_ids" in key:
                    continue
                if (
                    key.endswith("patch_conv.weight")
                    and value.ndim == 4
                    and value.shape[1] == num_channels
                    and value.shape[-1] != value.shape[1]
                ):
                    value = value.transpose(0, 2, 3, 1)
                sanitized[key] = value
                continue
            if key.startswith("multi_modal_projector."):
                sanitized[key] = value
        return sanitized

    def _vision_features(
        self, pixel_values: mx.array, image_size: tuple[int, int]
    ) -> mx.array:
        if self.vision_tower is None or self.multi_modal_projector is None:
            raise ValueError("this checkpoint was loaded without its vision tower")
        h, w = int(image_size[0]), int(image_size[1])
        x = mx.array(pixel_values)[None].transpose(0, 2, 3, 1)
        *_, states = self.vision_tower(
            x, output_hidden_states=True, image_sizes=[(h, w)]
        )
        f = states[self.vision_feature_layer][0]
        proj = self.multi_modal_projector
        f = proj.norm(f)
        patch = self.patch_size
        merge = self.spatial_merge_size
        d = f.shape[-1]
        ph, pw = h // patch, w // patch
        if ph < merge or pw < merge:
            raise ValueError(f"image {h}x{w} is too small for Pixtral patch merging")
        f = (
            f.reshape(ph // merge, merge, pw // merge, merge, d)
            .transpose(0, 2, 4, 1, 3)
            .reshape(-1, d * merge * merge)
        )
        f = proj.patch_merger.merging_layer(f)
        return proj.linear_2(proj.gelu(proj.linear_1(f)))

    def __call__(
        self,
        input_ids: mx.array,
        attention_mask: mx.array | None = None,
        pixel_values: mx.array | None = None,
        image_sizes: list[tuple[int, int]] | None = None,
    ) -> BaseModelOutput:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D, got {tuple(input_ids.shape)}")
        batch, seq_len = input_ids.shape
        if attention_mask is None:
            attention_mask = mx.ones((batch, seq_len), dtype=mx.int32)
        hidden = self.language_model.embed_tokens(input_ids)
        if pixel_values is not None:
            if batch != 1:
                raise ValueError("image inputs must be embedded one item at a time")
            if not image_sizes:
                raise ValueError("image_sizes is required with pixel_values")
            size = image_sizes[0]
            feats = self._vision_features(pixel_values, size).astype(hidden.dtype)
            is_img = input_ids[0] == self.image_token_index
            img_tokens = int(mx.sum(is_img.astype(mx.int32)).item())
            if img_tokens != feats.shape[0]:
                raise ValueError(
                    f"{img_tokens} image tokens but {feats.shape[0]} image features"
                )
            gather = mx.array(
                np.maximum(np.cumsum(np.array(is_img.astype(mx.int32))) - 1, 0).astype(
                    np.int32
                )
            )
            row = mx.where(is_img[:, None], feats[gather], hidden[0])
            hidden = row[None]
        valid = attention_mask != 0
        mask = None if bool(mx.all(valid).item()) else valid[:, None, None, :]
        lm_args = self.language_model.args
        scale = _get_llama_4_attn_scale(
            seq_len,
            0,
            lm_args.rope_parameters["llama_4_scaling_beta"],
            lm_args.rope_parameters["original_max_position_embeddings"],
        ).astype(hidden.dtype)
        for layer in self.language_model.layers:
            hidden = layer(hidden, scale, mask, cache=None)
        hidden = self.language_model.norm(hidden).astype(mx.float32)
        m = valid.astype(mx.float32)[..., None]
        pooled = (hidden * m).sum(axis=1) / m.sum(axis=1)
        return BaseModelOutput(
            last_hidden_state=hidden,
            text_embeds=normalize_embeddings(pooled),
        )


class EmbeddingInputs:
    """Build NVIDIA chat-template inputs and Pixtral pixels for Mistral3 embeddings."""

    # Lets MLXEmbeddingModel route prompt/instruction text into the chat template
    # instead of blindly prepending it to the user content.
    default_embedding_instruction = None
    separate_media_items = True

    def __init__(self, model_path: Path, config: ModelArgs, tokenizer: Any):
        self.model_path = Path(model_path)
        self.tokenizer = tokenizer
        self.tokenizer.padding_side = "right"
        tpl = self.model_path / "chat_template.jinja"
        if tpl.is_file():
            self.tokenizer.chat_template = tpl.read_text()
        self.prompts: dict[str, str] = {}
        prompts_path = self.model_path / "config_sentence_transformers.json"
        if prompts_path.is_file():
            try:
                self.prompts = json.loads(prompts_path.read_text()).get("prompts") or {}
            except (OSError, ValueError):
                self.prompts = {}
        self.default_prompt = (
            self.prompts.get("document") or self.prompts.get("query") or "passage: "
        )

        image_config: dict[str, Any] = {}
        pc_path = self.model_path / "processor_config.json"
        if pc_path.is_file():
            try:
                image_config = json.loads(pc_path.read_text())
            except (OSError, ValueError):
                image_config = {}
        ip = image_config.get("image_processor") or {}
        vision_cfg = config.vision_config or {}
        self.patch_size = int(vision_cfg.get("patch_size", ip.get("patch_size", 14)))
        self.merge_size = int(
            config.spatial_merge_size or image_config.get("spatial_merge_size", 2)
        )
        size = ip.get("size") or {}
        longest_edge = int(size.get("longest_edge", 1120))
        self.image_processor = PixtralImageProcessor(
            size={"longest_edge": longest_edge},
            patch_size=self.patch_size * self.merge_size,
            image_mean=ip.get("image_mean"),
            image_std=ip.get("image_std"),
            resample=ip.get("resample", 3),
        )
        self.image_token = image_config.get("image_token", _IMG_TOKEN)
        self.image_break_token = image_config.get("image_break_token", _IMG_BREAK_TOKEN)
        self.image_end_token = image_config.get("image_end_token", _IMG_END_TOKEN)
        self.max_input_tokens = int(
            getattr(config, "max_input_length", _DEFAULT_MAX_INPUT_TOKENS)
        )
        self.pad_token_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)

    def _prepare_image(self, image: Any) -> tuple[np.ndarray, tuple[int, int], str]:
        if isinstance(image, str):
            pil = load_image(image, field="items[].image")
        else:
            from PIL import Image

            if isinstance(image, Image.Image):
                pil = image.convert("RGB")
            elif isinstance(image, (bytes, bytearray)):
                import io

                pil = Image.open(io.BytesIO(bytes(image))).convert("RGB")
            else:
                raise ValueError("image must be a data URI, PIL image or bytes")
        out = self.image_processor.preprocess([pil])
        pv = np.asarray(out["pixel_values"][0], dtype=np.float32)
        h, w = (int(v) for v in out["image_sizes"][0])
        step = self.patch_size * self.merge_size
        rows, cols = h // step, w // step
        if rows < 1 or cols < 1:
            raise ValueError(f"image {h}x{w} is too small for Pixtral preprocessing")
        text = "".join(
            self.image_token * cols
            + (self.image_break_token if r < rows - 1 else self.image_end_token)
            for r in range(rows)
        )
        return pv, (h, w), text

    def _render(
        self, item: dict[str, Any]
    ) -> tuple[str, tuple[np.ndarray, tuple[int, int]] | None]:
        text = item.get("text")
        image = item.get("image")
        instruction = item.get("instruction")
        if instruction is None:
            instruction = self.default_prompt
        content: list[dict[str, Any]] = []
        if image is not None:
            content.append({"type": "image"})
        if text is not None:
            content.append({"type": "text", "text": str(text)})
        if not content:
            raise ValueError("an embedding input needs 'text' and/or 'image'")
        messages = (
            [{"role": "system", "content": str(instruction)}] if instruction else []
        ) + [{"role": "user", "content": content}]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False)
        prepared = None
        if image is not None:
            parts = rendered.split(self.image_token)
            if len(parts) != 2:
                raise ValueError("image placeholder count does not match the images")
            pv, size, token_text = self._prepare_image(image)
            rendered = parts[0] + token_text + parts[1]
            prepared = (pv, size)
        return rendered, prepared

    def _ids(self, text: str) -> list[int]:
        encoded = self.tokenizer(text, add_special_tokens=False)
        ids = encoded["input_ids"]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]

    def prepare_embedding_inputs(
        self, inputs: list[dict[str, Any]], return_tensors: str = "mlx"
    ) -> dict[str, Any]:
        if isinstance(inputs, dict):
            inputs = [inputs]
        if not inputs:
            raise ValueError("empty embedding inputs")
        media_rows = [
            i for i, item in enumerate(inputs) if item.get("image") is not None
        ]
        if media_rows and (len(inputs) > 1 or len(media_rows) > 1):
            raise ValueError("image inputs must be embedded one item at a time")
        rendered: list[str] = []
        prepared: list[tuple[np.ndarray, tuple[int, int]] | None] = []
        for item in inputs:
            text, media = self._render(item)
            rendered.append(text)
            prepared.append(media)
        id_lists = []
        for text in rendered:
            ids = self._ids(text)
            if len(ids) > self.max_input_tokens:
                raise ValueError(
                    f"input of {len(ids)} tokens exceeds {self.max_input_tokens}; "
                    "shorten the text or lower the image size"
                )
            id_lists.append(ids)
        length = max(len(ids) for ids in id_lists)
        ids_array = np.zeros((len(id_lists), length), dtype=np.int32)
        mask_array = np.zeros((len(id_lists), length), dtype=np.int32)
        for i, ids in enumerate(id_lists):
            ids_array[i, : len(ids)] = ids
            mask_array[i, : len(ids)] = 1
        result: dict[str, Any] = {
            "input_ids": mx.array(ids_array),
            "attention_mask": mx.array(mask_array),
        }
        if media_rows:
            pv, size = prepared[media_rows[0]]  # type: ignore[misc]
            result["pixel_values"] = mx.array(pv)
            result["image_sizes"] = [size]
        return result
