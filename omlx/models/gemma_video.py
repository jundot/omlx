# SPDX-License-Identifier: Apache-2.0
"""
Gemma-video-classifier decision model for ``/v1/systemone``.

A bidirectional EmbeddingGemma 2 encoder that embeds one clip and compares it
with written options (``choice``) or with a statement (``noul``).
"""

import json
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx_vlm.models.embedding_gemma2 import (
    EmbeddingGemma2Processor,
    Model,
    ModelConfig,
)
from PIL import Image

from ..patches.mlx_vlm_embedding_gemma2_compat import (
    apply_mlx_vlm_embedding_gemma2_compat_patch,
)
from ..utils.video import require_opencv, write_video_data_uri
from .decision import (
    IMAGE_ONLY_STATE,
    ChunkSize,
    DecisionRequestError,
    decode_images,
    round4,
)

# Frames are spread between these fractions of the video, as in training.
VIDEO_SPAN = (0.05, 0.95)
TEXT_PROMPT = "task: classification | query: "


def sample_video(url: str, count: int) -> list[Image.Image]:
    """Read ``count`` frames spread over an inline video."""
    cv2 = require_opencv(field="videos")
    path, _ = write_video_data_uri(url, field="videos", subject="the video")
    reader = cv2.VideoCapture(str(path))
    frames = []
    try:
        total = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        start, stop = VIDEO_SPAN
        wanted = np.linspace(total * start, max(total * stop - 1, 0), count)
        for index in wanted.round().astype(int):
            reader.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = reader.read()
            if ok:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    finally:
        reader.release()
        path.unlink()
    if not frames:
        raise DecisionRequestError("no frame of the video could be decoded")
    return frames


def question_texts(question_id: str, question: dict) -> list[str]:
    """The phrases a question compares with the clip."""
    where = f"questions.{question_id}"
    if question["type"] == "choice":
        criteria = question["criteria"]
        if not isinstance(criteria, dict) or not criteria:
            raise DecisionRequestError(
                f"{where}: choice criteria must map option keys to descriptions"
            )
        texts = [text or key for key, text in criteria.items()]
    elif question["type"] == "noul":
        texts = [question["instructions"]]
    else:
        raise DecisionRequestError(
            f"{where}: this model answers choice and noul questions"
        )
    if not all(isinstance(text, str) and text for text in texts):
        raise DecisionRequestError(f"{where}: options and statements must be text")
    return texts


@dataclass
class GemmaVideoPlan:
    """CPU-side inputs of one request."""

    questions: dict[str, dict]
    clip: dict[str, np.ndarray]
    texts: dict[str, dict[str, np.ndarray]]


class GemmaVideoModel:
    """EmbeddingGemma 2 with calibrated readouts over a clip embedding."""

    has_vision = True

    def __init__(self, model_path: str, trust_remote_code: bool = False):
        self.model_path = model_path
        self.config: dict[str, Any] = {}
        self.model: Model | None = None
        self.processor: EmbeddingGemma2Processor | None = None
        self.action_text: mx.array | None = None

    def load(self) -> None:
        path = Path(self.model_path)
        self.config = json.loads((path / "config.json").read_text())
        weights = mx.load(str(path / "model.safetensors"))
        # The trained 735-action head has no System One question type.
        del weights["action_head.weight"], weights["action_head.bias"]
        self.action_text = weights.pop("action_text").astype(mx.float32)
        model = Model(ModelConfig.from_dict(self.config))
        model.load_weights(list(weights.items()))
        model.eval()
        mx.eval(model.parameters(), self.action_text)
        self.model = model
        apply_mlx_vlm_embedding_gemma2_compat_patch()
        self.processor = EmbeddingGemma2Processor.from_pretrained(self.model_path)

    def close(self) -> None:
        self.model = None
        self.processor = None
        self.action_text = None

    def encode(self, request: dict, truncate: bool = True) -> GemmaVideoPlan:
        """Validate, decode media and tokenize the questions on the CPU."""
        if request["state"] not in ("", IMAGE_ONLY_STATE):
            raise DecisionRequestError(
                "this model reads images or a video; state must be an empty string"
            )
        texts = {
            question_id: self._tokenize(question_texts(question_id, question))
            for question_id, question in request["questions"].items()
        }
        images, videos = request.get("images"), request.get("videos")
        if bool(images) == bool(videos):
            raise DecisionRequestError("send either images or one video")
        if videos and len(videos) > 1:
            raise DecisionRequestError("this model reads one video per request")
        frames = (
            sample_video(videos[0], self.config["num_frames"])
            if videos
            else decode_images(images)
        )
        return GemmaVideoPlan(request["questions"], self._preprocess(frames), texts)

    def _tokenize(self, phrases: list[str]) -> dict[str, np.ndarray]:
        return dict(
            self.processor.tokenizer(
                [TEXT_PROMPT + phrase for phrase in phrases],
                padding=True,
                return_tensors="np",
            )
        )

    def _preprocess(self, frames: list[Image.Image]) -> dict[str, np.ndarray]:
        if len(frames) == 1:
            return dict(self.processor(images=frames, return_tensors="np"))
        if len({frame.size for frame in frames}) != 1:
            raise DecisionRequestError("the frames of a clip must have the same size")
        clip = np.stack([np.asarray(frame.convert("RGB")) for frame in frames])
        return dict(
            self.processor(videos=[clip], do_sample_frames=False, return_tensors="np")
        )

    def _embed(self, inputs: dict[str, np.ndarray]) -> mx.array:
        arrays = {name: mx.array(value) for name, value in inputs.items()}
        return self.model(**arrays).text_embeds.astype(mx.float32)

    def run(
        self, plan: GemmaVideoPlan, chunk_size: ChunkSize
    ) -> Generator[int, None, dict]:
        """Embed the clip once, then answer one question per step."""
        clip = self._embed(plan.clip)[0]
        mx.eval(clip)
        input_tokens = plan.clip["input_ids"].size
        yield input_tokens
        answers = {}
        for question_id, question in plan.questions.items():
            inputs = plan.texts[question_id]
            phrases = self._embed(inputs)
            if question["type"] == "choice":
                answers[question_id] = self._choice(clip, phrases, question["criteria"])
            else:
                answers[question_id] = self._noul(clip, phrases[0])
            tokens = int(inputs["attention_mask"].sum())
            input_tokens += tokens
            yield tokens
        return {"answers": answers, "input_tokens": input_tokens}

    def _choice(self, clip: mx.array, options: mx.array, criteria: dict) -> dict:
        scale = self.config["choice_scale"]
        scores = mx.softmax(options @ clip * scale).tolist()
        probabilities = {
            key: round4(score) for key, score in zip(criteria, scores, strict=True)
        }
        choice = max(probabilities, key=probabilities.__getitem__)
        return {
            "type": "choice",
            "choice": choice,
            "confidence": probabilities[choice],
            "probabilities": probabilities,
        }

    def _noul(self, clip: mx.array, statement: mx.array) -> dict:
        calibration = self.config["bool_calibration"]
        cosine = statement @ clip
        # The rival is the closest trained action that does not say the same.
        same = self.action_text @ statement > calibration["same_meaning"]
        rival = mx.where(same, -mx.inf, self.action_text @ clip).max()
        margin = mx.where(mx.isinf(rival), 0.0, cosine - rival)
        probability = mx.sigmoid(
            calibration["cosine"] * cosine
            + calibration["margin"] * margin
            + calibration["bias"]
        )
        return {"type": "noul", "noul": round4(probability.item())}
