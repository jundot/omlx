# SPDX-License-Identifier: Apache-2.0
"""Load Ling Flash checkpoints for the VLM engine."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import mlx_vlm.prompt_utils as prompt_utils
from mlx_lm.utils import load_model
from mlx_vlm.models.base import install_auto_processor_patch
from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
from mlx_vlm.utils import get_model_path, load_processor

from ..mlx_lm_mtp import is_mtp_active
from . import MODEL_TYPE, ling_dspark_weights
from .model import Model, ModelArgs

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
    """Use Ling's image and clip boundaries with the Qwen3-VL processor."""

    # mlx-vlm's process_inputs forwards only named video arguments.
    def __call__(
        self,
        images=None,
        text=None,
        videos=None,
        fps=None,
        video_metadata=None,
        **kwargs,
    ):
        blocks = {}
        if images is not None:
            block = self.vision_start_token + self.image_token + self.vision_end_token
            blocks[block] = block + "\n"
        if videos is not None:
            # Qwen3-VL expands only vision-wrapped patches into timestamped frames.
            clip = f"<|video_start|>{self.video_token}<|video_end|>"
            frame = self.vision_start_token + self.video_token + self.vision_end_token
            blocks[clip] = f"<|video_start|>{frame}<|video_end|>"
            blocks[frame] = frame
        if blocks:
            pattern = re.compile("(" + "|".join(map(re.escape, blocks)) + ")")
            texts = [text] if isinstance(text, str) else text
            text = [
                "".join(
                    blocks[part] if part in blocks else _escape_markers(part)
                    for part in pattern.split(item)
                )
                for item in texts
            ]
        return super().__call__(
            images=images,
            text=text,
            videos=videos,
            fps=fps,
            video_metadata=video_metadata,
            **kwargs,
        )


def _register_mlx_vlm() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    install_auto_processor_patch(MODEL_TYPE, Processor)
    # mlx-vlm: apply_chat_template drops image parts of types missing from MODEL_CONFIG.
    prompt_utils.MODEL_CONFIG.setdefault(
        MODEL_TYPE, prompt_utils.MessageFormat.LIST_WITH_IMAGE_FIRST
    )
    _REGISTERED = True


def load(model_path: str | Path, *, lazy: bool = False):
    """Load a Ling Flash checkpoint with mlx-lm and its processor.

    ``lazy`` keeps the trunk unmaterialized so expert offload can wrap it
    before the non-resident experts ever load.
    """
    _register_mlx_vlm()
    path = get_model_path(str(model_path))
    model, config = load_model(
        path, lazy=lazy, get_model_classes=lambda config: (Model, ModelArgs)
    )
    if is_mtp_active():
        draft = ling_dspark_weights(path, config)
        if draft is not None:
            model.attach_dspark(draft.parent)
    text_config = config["text_config"]
    rope_parameters = {
        **(text_config.get("rope_parameters") or {}),
        "mrope_section": list(model._mrope_section),
    }
    model.config = SimpleNamespace(
        model_type=MODEL_TYPE,
        image_token_id=model.image_token_id,
        video_token_id=model.video_token_id if model._interleaved_frames else None,
        eos_token_id=text_config.get("eos_token_id"),
        vocab_size=model.args.vocab_size,
        text_config=SimpleNamespace(
            **{**text_config, "rope_parameters": rope_parameters}
        ),
        vision_config=SimpleNamespace(**config["vision_config"]),
    )
    processor = load_processor(path, True, eos_token_ids=model.config.eos_token_id)
    return model, processor
