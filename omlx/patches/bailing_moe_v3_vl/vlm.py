# SPDX-License-Identifier: Apache-2.0
"""Load Ling 3.2 Flash checkpoints for the VLM engine."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlx_vlm.prompt_utils as prompt_utils
from mlx_lm.utils import load_model
from mlx_vlm.models.base import install_auto_processor_patch
from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
from mlx_vlm.utils import get_model_path, load_processor

from . import MODEL_TYPE
from .model import Model, ModelArgs

# Outside an image block these stay plain text, as in the reference processor;
# Qwen3-VL's processor would count or expand them as image placeholders.
_MARKERS = (
    "<|vision_start|>",
    "<|image_pad|>",
    "<|vision_end|>",
    "<|video_start|>",
    "<|video_pad|>",
    "<|video_end|>",
    "<|placeholder|>",
)
_REGISTERED = False


def _escape_markers(text: str) -> str:
    for marker in _MARKERS:
        text = text.replace(marker, marker[:1] + "\\" + marker[1:])
    return text


class Processor(Qwen3VLProcessor):
    """Qwen3-VL image processing with Ling's image block, which ends in a newline."""

    def __call__(self, images=None, text=None, **kwargs):
        if images is not None:
            block = self.vision_start_token + self.image_token + self.vision_end_token
            texts = [text] if isinstance(text, str) else text
            text = [
                f"{block}\n".join(map(_escape_markers, item.split(block)))
                for item in texts
            ]
        return super().__call__(images=images, text=text, **kwargs)


def _register_mlx_vlm() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    install_auto_processor_patch(MODEL_TYPE, Processor)
    # Without a MODEL_CONFIG entry apply_chat_template drops the image parts.
    prompt_utils.MODEL_CONFIG.setdefault(
        MODEL_TYPE, prompt_utils.MessageFormat.LIST_WITH_IMAGE_FIRST
    )
    _REGISTERED = True


def load(model_path: str | Path):
    """Load a Ling 3.2 Flash checkpoint with mlx-lm and its processor."""
    _register_mlx_vlm()
    path = get_model_path(str(model_path))
    model, config = load_model(
        path, get_model_classes=lambda config: (Model, ModelArgs)
    )
    text_config = config["text_config"]
    # The VLM adapter switches to M-RoPE positions when it finds a section.
    rope_parameters = {
        **(text_config.get("rope_parameters") or {}),
        "mrope_section": list(model._mrope_section),
    }
    model.config = SimpleNamespace(
        model_type=MODEL_TYPE,
        image_token_id=model.image_token_id,
        eos_token_id=text_config.get("eos_token_id"),
        vocab_size=model.args.vocab_size,
        text_config=SimpleNamespace(
            **{**text_config, "rope_parameters": rope_parameters}
        ),
        vision_config=SimpleNamespace(**config["vision_config"]),
    )
    processor = load_processor(path, True, eos_token_ids=model.config.eos_token_id)
    return model, processor
