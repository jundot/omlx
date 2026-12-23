# SPDX-License-Identifier: Apache-2.0
"""Jina Embeddings v5 omni (small and nano): text, image, audio, and video inputs."""

import io
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_audio.stt.models.qwen2_audio.config import EncoderConfig
from mlx_audio.stt.models.qwen2_audio.qwen2_audio import Qwen2AudioEncoder
from mlx_vlm.models.llama.config import ModelConfig as LlamaConfig
from mlx_vlm.models.llama.language import LlamaModel
from mlx_vlm.models.qwen3.config import ModelConfig as Qwen3Config
from mlx_vlm.models.qwen3.language import Qwen3Model
from mlx_vlm.models.qwen3_vl.config import VisionConfig
from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import (
    Qwen3VLImageProcessor,
    Qwen3VLVideoProcessor,
)
from mlx_vlm.models.qwen3_vl.vision import VisionModel
from mlx_vlm.utils import load_audio
from transformers import (
    BatchEncoding,
    PreTrainedTokenizerFast,
    WhisperFeatureExtractor,
)

from ..patches.mlx_vlm_masked_scatter import masked_scatter
from ..utils.image import load_image
from .base_model import (
    BaseModelOutput,
    check_media_input_length,
    last_token_pool,
    normalize_embeddings,
)

_VIDEO_TIMESTAMP_FPS = 24


class JinaOmniModel(nn.Module):
    """Qwen3 (small) or bidirectional Llama (nano) with vision and audio towers.

    Weights load as float16: same size as the stored bfloat16, closer to float32.
    """

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        text = config["text_config"]
        text = {**text, "rope_theta": text["rope_parameters"]["rope_theta"]}
        self.is_causal = text.get("is_causal", True)
        self.language_model = (
            Qwen3Model(Qwen3Config.from_dict(text))
            if self.is_causal
            else LlamaModel(LlamaConfig.from_dict(text))
        )
        self.config = self.language_model.args
        self.vision_tower = VisionModel(
            VisionConfig.from_dict(
                {
                    **config["vision_config"],
                    "model_type": "qwen3_vl",
                    "out_hidden_size": text["hidden_size"],
                }
            )
        )
        self._vision_token_ids = [
            config[key]
            for key in ("image_token_id", "image_token_index", "video_token_id")
            if key in config
        ]
        self._audio_token_ids = [config["audio_token_id"]]
        self.audio_tower = self.audio_projector = None
        audio = config["audio_config"]
        if audio is not None:
            self.audio_tower = Qwen2AudioEncoder(EncoderConfig.from_dict(audio))
            # mlx-audio: the float32 position table promotes the whole tower unless cast.
            self.audio_tower._embed_positions = self.audio_tower.embed_positions.astype(
                mx.float16
            )
            self.audio_projector = nn.Linear(audio["d_model"], text["hidden_size"])
            self.audio_chunk_frames = 2 * audio["n_window"]

    @classmethod
    def from_pretrained(
        cls, model_path: Path, config: dict[str, Any]
    ) -> "JinaOmniModel":
        model = cls(config)
        weights = model.sanitize(mx.load(str(model_path / "model.safetensors")))
        model.load_weights(list(weights.items()))
        mx.eval(model.parameters())
        return model

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        sanitized = {}
        for key, value in weights.items():
            if "audio_bos_eos_token" in key or (
                self.audio_tower is None and key.startswith("audio_")
            ):
                continue
            if key.startswith("visual."):
                key = "vision_tower." + key.removeprefix("visual.")
            elif key.startswith("merger."):
                key = "vision_tower." + key
            key = key.replace("audio_tower.ln_post.", "audio_tower.layer_norm.")
            if key.endswith("patch_embed.proj.weight") and value.shape[-1] != 3:
                value = value.transpose(0, 2, 3, 4, 1)
            elif ".conv" in key and value.ndim == 3 and value.shape[1] != 3:
                value = value.transpose(0, 2, 1)
            sanitized[key] = value.astype(mx.float16)
        return sanitized

    def _encode_audio(self, mel: mx.array) -> mx.array:
        chunk = self.audio_chunk_frames
        bins, frames = mel.shape
        whole = frames - frames % chunk
        features = []
        if whole:
            chunks = mel[:, :whole].reshape(bins, -1, chunk).transpose(1, 0, 2)
            features.append(self.audio_tower(chunks).flatten(0, 1))
        if whole < frames:
            features.append(self.audio_tower(mel[None, :, whole:])[0])
        return self.audio_projector(mx.concatenate(features))

    @staticmethod
    def _insert(
        hidden: mx.array, input_ids: mx.array, token_ids: list[int], features: mx.array
    ) -> mx.array:
        slots = (input_ids[..., None] == mx.array(token_ids)).any(-1)
        # Invariant: media follow the user's text, so literal tokens there come first.
        remaining = mx.cumsum(slots.astype(mx.int32), axis=1, reverse=True)
        slots = slots & (remaining <= features.shape[0])
        return masked_scatter(hidden, slots[..., None], features)

    def __call__(
        self,
        input_ids: mx.array,
        attention_mask: mx.array,
        pixel_values: mx.array | None = None,
        grid_thw: mx.array | None = None,
        audio_mel: mx.array | None = None,
    ) -> BaseModelOutput:
        hidden = self.language_model.embed_tokens(input_ids)
        if pixel_values is not None:
            features, _ = self.vision_tower(pixel_values.astype(hidden.dtype), grid_thw)
            hidden = self._insert(hidden, input_ids, self._vision_token_ids, features)
        if audio_mel is not None:
            features = self._encode_audio(audio_mel.astype(hidden.dtype))
            hidden = self._insert(hidden, input_ids, self._audio_token_ids, features)
        # Invariant: JinaOmniInputs pads on the right, so a causal mask hides padding.
        mask = (
            "causal"
            if self.is_causal
            else attention_mask[:, None, None, :].astype(mx.bool_)
        )
        for layer in self.language_model.layers:
            hidden = layer(hidden, mask, None)
        hidden = self.language_model.norm(hidden)
        pooled = last_token_pool(hidden, attention_mask).astype(mx.float32)
        return BaseModelOutput(
            last_hidden_state=hidden, text_embeds=normalize_embeddings(pooled)
        )


class JinaOmniInputs:
    """Build model inputs with the prompts and media limits the models were trained on."""

    def __init__(
        self,
        model_path: Path,
        config: dict[str, Any],
        max_length: int,
        audio_max_seconds: float | None,
    ):
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(
            model_path, padding_side="right"
        )
        self.image_processor = Qwen3VLImageProcessor(
            min_pixels=262144, max_pixels=1310720
        )
        self.video_processor = Qwen3VLVideoProcessor(
            min_pixels=262144, max_pixels=12845056, max_frames=32, fps=None
        )
        self._feature_extractor = WhisperFeatureExtractor(feature_size=128)
        self._audio_samples = int(
            (audio_max_seconds or 30) * self._feature_extractor.sampling_rate
        )
        self._max_length = max_length

        def token(key: str) -> str:
            return self.tokenizer.convert_ids_to_tokens(config[key])

        self._audio_tokens = [
            token(f"audio_{part}token_id") for part in ("start_", "", "end_")
        ]
        self._is_nano = "image_token_index" in config
        if self._is_nano:
            self._image_token = self._video_token = token("image_token_index")
            self._vision_start = self._vision_end = ""
        else:
            self._image_token = token("image_token_id")
            self._video_token = token("video_token_id")
            self._vision_start = token("vision_start_token_id")
            self._vision_end = token("vision_end_token_id")

    def _vision_text(self, token: str, patches: int) -> str:
        count = patches // self.image_processor.merge_size**2
        return f"{self._vision_start}{token * count}{self._vision_end}"

    def _video_text(self, frame_count: int, grid: np.ndarray) -> str:
        groups, height, width = grid.tolist()
        block = self._vision_text(self._video_token, height * width)
        if self._is_nano:
            return block * groups
        text = ""
        for first in range(0, 2 * groups, 2):
            last = min(first + 1, frame_count - 1)
            seconds = (first + last) / 2 / _VIDEO_TIMESTAMP_FPS
            text += f"<{seconds:.1f} seconds>{block}"
        return text

    def _audio_mel(self, audio: bytes) -> np.ndarray:
        rate = self._feature_extractor.sampling_rate
        waveform = load_audio(io.BytesIO(audio), sr=rate)
        features = self._feature_extractor(
            waveform / max(1.0, np.abs(waveform).max()),
            sampling_rate=rate,
            max_length=self._audio_samples,
            return_attention_mask=True,
            return_tensors="np",
        )
        return features["input_features"][0][:, features["attention_mask"][0] == 1]

    def _audio_text(self, frames: int) -> str:
        start, token, end = self._audio_tokens
        return f"{start}{token * (((frames - 1) // 2 + 1) // 2)}{end}"

    def prepare_embedding_inputs(
        self, inputs: list[dict[str, Any]], return_tensors: str = "mlx"
    ) -> BatchEncoding:
        [item] = inputs
        content = item.get("text", "")
        pixels, grids, media = [], [], {}
        if "image" in item:
            image = load_image(item["image"], field="items[].image")
            vision = self.image_processor(images=[image])
            pixels.append(vision["pixel_values"])
            grids.append(vision["image_grid_thw"])
            content += self._vision_text(self._image_token, int(grids[-1].prod()))
        if "audio" in item:
            media["audio_mel"] = mx.array(self._audio_mel(item["audio"]))
            content += self._audio_text(media["audio_mel"].shape[1])
        if "video" in item:
            vision = self.video_processor(videos=item["video"])
            pixels.append(vision["pixel_values_videos"])
            grids.append(vision["video_grid_thw"])
            content += self._video_text(len(item["video"]), grids[-1][0])
        if pixels:
            media["pixel_values"] = mx.array(np.concatenate(pixels))
            media["grid_thw"] = mx.array(np.concatenate(grids))
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False
        )
        batch = self.tokenizer([prompt], return_tensors=return_tensors)
        check_media_input_length(batch["input_ids"], self._max_length)
        batch.update(media)
        return batch
