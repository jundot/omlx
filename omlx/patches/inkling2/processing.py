# SPDX-License-Identifier: Apache-2.0
"""Torch-free port of transformers' Inkling 2 image processor and processor.

Images are not resized: they are padded right and bottom to 40 px blocks (fill
-1 on the 0-255 scale, before normalization), normalized to [-1, 1] and cut
into one block per image token. Transparent images are composited over a
checkerboard first.
"""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image
from transformers import PreTrainedTokenizerFast


class Inkling2ImageProcessor:
    model_input_names = ["pixel_values", "image_grid_thw"]

    def __init__(
        self,
        size=None,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        rescale_factor=1 / 255,
        **kwargs,
    ):
        size = size or {"height": 40, "width": 40}
        self.block_h = int(size["height"])
        self.block_w = int(size["width"])
        self.mean = np.asarray(image_mean, dtype=np.float32)
        self.std = np.asarray(image_std, dtype=np.float32)
        self.rescale_factor = float(rescale_factor)

    @staticmethod
    def _rgb(image) -> np.ndarray:
        """HWC float32 RGB on the 0-255 scale."""
        if isinstance(image, np.ndarray):
            array = image
            if array.ndim == 2:
                array = np.repeat(array[..., None], 3, axis=-1)
            return array[..., :3].astype(np.float32)
        if image.has_transparency_data:
            rgba = np.asarray(image.convert("RGBA"), dtype=np.int32)
            rows = np.arange(rgba.shape[0])[:, None] // 8
            cols = np.arange(rgba.shape[1])[None, :] // 8
            background = np.where((rows + cols) % 2 == 0, 204, 153)[..., None]
            alpha = rgba[..., 3:4]
            rgb = (rgba[..., :3] * alpha + background * (255 - alpha) + 127) // 255
            return rgb.astype(np.float32)
        return np.asarray(image.convert("RGB"), dtype=np.float32)

    def preprocess(self, images):
        if isinstance(images, (Image.Image, np.ndarray)):
            images = [images]
        blocks, grids = [], []
        for image in images:
            x = self._rgb(image)
            height, width, channels = x.shape
            rows = math.ceil(height / self.block_h)
            cols = math.ceil(width / self.block_w)
            padded = np.full(
                (rows * self.block_h, cols * self.block_w, channels), -1.0, np.float32
            )
            padded[:height, :width] = x
            x = (padded * self.rescale_factor - self.mean) / self.std
            x = x.reshape(rows, self.block_h, cols, self.block_w, channels)
            blocks.append(
                x.transpose(0, 2, 1, 3, 4).reshape(
                    -1, self.block_h, self.block_w, channels
                )
            )
            grids.append([1, rows, cols])
        return {
            "pixel_values": np.concatenate(blocks, axis=0),
            "image_grid_thw": np.asarray(grids, dtype=np.int64),
        }

    def __call__(self, images, **kwargs):
        return self.preprocess(images)


class Inkling2LiteralImageTokenGuard:
    """Keep image-token text from preserved history out of media expansion.

    The chat template emits real image markers separately from message text.
    Replacing literal occurrences in request data with an unused special token
    lets the processor count only template markers. The temporary token is
    expanded to ordinary text tokens immediately after encoding.
    """

    def __init__(
        self,
        tokenizer,
        image_token: str,
        reserved_text: str = "",
        reserved_values=None,
    ):
        self._tokenizer = tokenizer
        self.image_token = image_token
        self.marker = None
        self.marker_id = None
        self.text_ids = None
        if not image_token:
            return

        if reserved_values is not None:
            reserved_text = f"{reserved_text}\n{reserved_values!r}"
        reserved_text = (
            f"{reserved_text}\n"
            f"{getattr(tokenizer, 'chat_template', '') or ''}"
        )
        candidates = []
        added = getattr(tokenizer, "added_tokens_decoder", {}) or {}
        for token_id, token in added.items():
            content = getattr(token, "content", None) or str(token)
            if content.startswith("<|unused") and content != image_token:
                candidates.append((int(token_id), content))
        for token_id, content in sorted(candidates, reverse=True):
            if content in reserved_text:
                continue
            if len(tokenizer.encode(content, add_special_tokens=False)) == 1:
                self.marker = content
                self.marker_id = token_id
                break
        if self.marker is None:
            raise ValueError("No unused token available to protect Inkling text")
        self.text_ids = tokenizer.encode(
            image_token, add_special_tokens=False, split_special_tokens=True
        )

    @property
    def active(self) -> bool:
        return self.marker is not None and bool(self.text_ids)

    @classmethod
    def contains_image_token(cls, value, image_token: str) -> bool:
        if isinstance(value, str):
            return image_token in value
        if isinstance(value, dict):
            return any(
                cls.contains_image_token(key, image_token)
                or cls.contains_image_token(item, image_token)
                for key, item in value.items()
            )
        if isinstance(value, (list, tuple)):
            return any(cls.contains_image_token(item, image_token) for item in value)
        return False

    def contains(self, value) -> bool:
        return self.contains_image_token(value, self.image_token)

    def protect(self, value):
        if isinstance(value, str):
            return value.replace(self.image_token, self.marker)
        if isinstance(value, dict):
            return {
                self.protect(key): self.protect(item) for key, item in value.items()
            }
        if isinstance(value, list):
            return [self.protect(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.protect(item) for item in value)
        return value

    def restore_prompt(self, prompt):
        if isinstance(prompt, str):
            return prompt.replace(self.marker, self.image_token)
        return prompt

    def restore_ids(self, input_ids, attention_mask=None):
        if not self.active or self.marker_id is None:
            return input_ids, attention_mask
        import numpy as np

        ids = np.asarray(input_ids)
        was_1d = ids.ndim == 1
        if was_1d:
            ids = ids[None, :]
        mask = (
            np.asarray(attention_mask)
            if attention_mask is not None
            else np.ones(ids.shape, dtype=np.int32)
        )
        row_ids, row_masks = [], []
        changed = False
        for row, row_mask in zip(ids, mask):
            out, out_mask = [], []
            for token_id, token_mask in zip(row.tolist(), row_mask.tolist()):
                if token_id == self.marker_id:
                    out.extend(self.text_ids)
                    out_mask.extend([token_mask] * len(self.text_ids))
                    changed = True
                else:
                    out.append(token_id)
                    out_mask.append(token_mask)
            row_ids.append(out)
            row_masks.append(out_mask)
        if not changed:
            return input_ids, attention_mask
        width = max(len(row) for row in row_ids)
        pad_id = int(getattr(self._tokenizer, "pad_token_id", 0) or 0)
        padding_side = getattr(self._tokenizer, "padding_side", "left")
        for index, (row, row_mask) in enumerate(zip(row_ids, row_masks)):
            padding = width - len(row)
            if not padding:
                continue
            left_padded = row_masks[index][0] == 0 or padding_side == "left"
            if left_padded:
                row[:0] = [pad_id] * padding
                row_mask[:0] = [0] * padding
            else:
                row.extend([pad_id] * padding)
                row_mask.extend([0] * padding)
        output_ids = np.asarray(row_ids, dtype=np.int32)
        output_mask = np.asarray(row_masks, dtype=np.int32)
        if was_1d:
            output_ids = output_ids[0]
            output_mask = output_mask[0]
        return mx.array(output_ids), mx.array(output_mask)


class Inkling2Processor:
    """Tokenizer plus image processor; expands each image placeholder."""

    def __init__(
        self, tokenizer, image_processor=None, image_token="<|unused_200054|>"
    ):
        self.tokenizer = tokenizer
        self.image_processor = image_processor or Inkling2ImageProcessor()
        self.image_token = image_token
        self.image_token_id = tokenizer.convert_tokens_to_ids(image_token)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        path = Path(pretrained_model_name_or_path)
        config = {}
        if (path / "processor_config.json").exists():
            config = json.loads((path / "processor_config.json").read_text())
        tokenizer = PreTrainedTokenizerFast.from_pretrained(path)
        _ensure_pad_token(tokenizer, path)
        image_processor = Inkling2ImageProcessor(**config.get("image_processor", {}))
        image_token = config.get("image_token", "<|unused_200054|>")
        return cls(tokenizer, image_processor, image_token=image_token)

    def apply_chat_template(self, *args, **kwargs):
        return self.tokenizer.apply_chat_template(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    @property
    def model_input_names(self):
        names = self.image_processor.model_input_names + list(
            self.tokenizer.model_input_names
        )
        return list(dict.fromkeys(names))

    def __call__(
        self,
        text=None,
        images=None,
        padding=True,
        padding_side="left",
        add_special_tokens=False,
        **kwargs,
    ):
        if kwargs.get("videos") is not None or kwargs.get("audio") is not None:
            raise ValueError("Inkling 2 takes text and images only.")
        if text is None:
            raise ValueError("text is required")
        texts = [text] if isinstance(text, str) else list(text)
        outputs = {}
        if images is not None and (not hasattr(images, "__len__") or len(images)):
            processed = self.image_processor.preprocess(images)
            outputs.update(processed)
            counts = [int(r * c) for _, r, c in processed["image_grid_thw"].tolist()]
            cursor = 0
            expanded = []
            for prompt in texts:
                pieces = prompt.split(self.image_token)
                if cursor + len(pieces) - 1 > len(counts):
                    raise ValueError(
                        f"The prompts hold more image placeholders than the "
                        f"{len(counts)} images given."
                    )
                rebuilt = pieces[0]
                for piece in pieces[1:]:
                    rebuilt += self.image_token * counts[cursor] + piece
                    cursor += 1
                expanded.append(rebuilt)
            if cursor != len(counts):
                raise ValueError(
                    f"{len(counts)} images were given for {cursor} image placeholders."
                )
            texts = expanded
        encoded = self.tokenizer(
            texts,
            padding=padding,
            padding_side=padding_side,
            add_special_tokens=add_special_tokens,
            return_tensors="np",
        )
        outputs["input_ids"] = encoded["input_ids"]
        outputs["attention_mask"] = encoded["attention_mask"]
        return outputs


def _ensure_pad_token(tokenizer, path: Path) -> None:
    """The checkpoint names no pad or eos token string; use the config's eos."""
    if tokenizer.pad_token is not None:
        return
    eos = None
    with contextlib.suppress(OSError, ValueError):
        eos = json.loads((path / "config.json").read_text()).get("eos_token_id")
    if eos is None:
        return
    eos = eos[0] if isinstance(eos, (list, tuple)) else eos
    token = tokenizer.convert_ids_to_tokens(int(eos))
    if tokenizer.eos_token is None:
        tokenizer.eos_token = token
    tokenizer.pad_token = token
