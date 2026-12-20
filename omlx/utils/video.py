# SPDX-License-Identifier: Apache-2.0
"""Bounded frame sampling for MiMo and native clips for Qwen3-VL and Muse Glimmer."""

import base64
import binascii
import hashlib
import json
import logging
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image

from ..exceptions import InvalidRequestError

logger = logging.getLogger(__name__)

DEFAULT_MAX_VIDEO_BYTES = 200 * 1024 * 1024
DEFAULT_MAX_VIDEO_FRAMES = 16

# Qwen3.5/3.6/3.8 checkpoints (dense and MoE) carry the Qwen3-VL video tower:
# temporal patches of two frames and 3D mRoPE with a time axis. mlx-vlm's
# torch-free Qwen3-VL video processor turns a clip into pixel_values_videos +
# video_grid_thw and renders the per-patch timestamps into the prompt.
NATIVE_VIDEO_MODEL_TYPES = frozenset(
    {"qwen3_5", "qwen3_5_moe", "qwen4_moe", "muse_glimmer"}
)
# Upper bound on sampled frames per clip (default sampling is 2 fps). Frames are
# decoded at source resolution before resizing, so this bounds host memory
# (~400 MB at 1080p); the prompt-token budget is set by max_pixels, not by it.
NATIVE_VIDEO_MAX_FRAMES = 64
# size.shortest_edge / size.longest_edge from the video_preprocessor_config.json
# that ships with Qwen3-VL, Qwen3.5, Qwen3.6 and Qwen3.8. The budget covers all
# sampled frames of a clip, so it caps a clip at 12,288 vision tokens.
_QWEN3_VL_VIDEO_PIXELS = {"min_pixels": 4096, "max_pixels": 25165824}
_VIDEO_PROCESSOR_KEYS = (
    "patch_size",
    "temporal_patch_size",
    "merge_size",
    "image_mean",
    "image_std",
    "fps",
    "min_frames",
    "max_frames",
    "min_pixels",
    "max_pixels",
)
_VIDEO_INPUT_ERROR = (
    "Video inputs must be base64 data URIs (data:video/...;base64,...). "
    "Remote URLs and local file paths are not supported."
)


def _video_url(part: Any) -> str | None:
    value = (
        part.get("video_url", part.get("input_video"))
        if isinstance(part, dict)
        else getattr(part, "video_url", None)
    )
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return value.get("url")
    if value is not None:
        return getattr(value, "url", None)
    return None


def _decode_video_data_uri(
    value: str, field: str = "messages", subject: str = "video_url"
) -> tuple[bytes, str]:
    if not isinstance(value, str) or not value.strip().startswith("data:"):
        raise InvalidRequestError(_VIDEO_INPUT_ERROR, field=field)

    prefix, separator, encoded = value.strip().partition(",")
    prefix_lower = prefix.lower()
    if (
        separator != ","
        or not prefix_lower.startswith("data:video/")
        or ";base64" not in prefix_lower
    ):
        raise InvalidRequestError(
            f"{subject} must use a base64 video data URI.", field=field
        )

    max_encoded_size = 4 * ((DEFAULT_MAX_VIDEO_BYTES + 2) // 3)
    if len(encoded) > max_encoded_size:
        raise InvalidRequestError(
            f"Video payload exceeds {DEFAULT_MAX_VIDEO_BYTES} bytes.",
            field=field,
        )
    try:
        payload = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidRequestError(
            f"{subject} contains invalid base64 data.", field=field
        ) from exc
    if len(payload) > DEFAULT_MAX_VIDEO_BYTES:
        raise InvalidRequestError(
            f"Video payload exceeds {DEFAULT_MAX_VIDEO_BYTES} bytes.", field=field
        )
    if not payload:
        raise InvalidRequestError("Video payload is empty.", field=field)

    media_type = prefix.split(";", 1)[0].split("/", 1)[-1].lower()
    suffix = {"quicktime": ".mov", "x-matroska": ".mkv"}.get(
        media_type, f".{media_type}"
    )
    return payload, suffix


def _sample_indices(frame_count: int, max_frames: int) -> list[int]:
    if frame_count <= 0 or max_frames <= 0:
        return []
    count = min(frame_count, max_frames)
    if count == 1:
        return [0]
    return [round(i * (frame_count - 1) / (count - 1)) for i in range(count)]


def _decode_video_frames(
    value: str,
    max_frames: int,
    field: str = "messages",
    fps: float | None = None,
) -> list[Image.Image]:
    try:
        import cv2
    except ImportError as exc:
        raise InvalidRequestError(
            "Video input requires OpenCV (opencv-python-headless).",
            field=field,
        ) from exc

    payload, suffix = _decode_video_data_uri(value, field)
    path: Path | None = None
    capture = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            handle.write(payload)
            path = Path(handle.name)

        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise InvalidRequestError("Could not decode video input.", field=field)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        if fps and source_fps > 0:
            seconds = frame_count / source_fps
            max_frames = min(max_frames, max(1, int(seconds * fps)))
        indices = _sample_indices(frame_count, max_frames)
        if not indices:
            raise InvalidRequestError(
                "Video contains no decodable frames.", field=field
            )

        frames: list[Image.Image] = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if ok:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        if not frames:
            raise InvalidRequestError(
                "Video contains no decodable frames.", field=field
            )
        return frames
    finally:
        if capture is not None:
            capture.release()
        if path is not None:
            path.unlink(missing_ok=True)


def expand_video_parts(
    messages: list[dict[str, Any]],
    *,
    max_frames: int = DEFAULT_MAX_VIDEO_FRAMES,
) -> list[dict[str, Any]]:
    """Replace each video content part with sampled in-memory image frames."""
    expanded: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            expanded.append(message)
            continue

        new_content: list[Any] = []
        changed = False
        for part in content:
            part_type = (
                part.get("type")
                if isinstance(part, dict)
                else getattr(part, "type", None)
            )
            if part_type not in ("video", "video_url", "input_video"):
                new_content.append(part)
                continue

            url = _video_url(part)
            if not url:
                raise InvalidRequestError(
                    "Video content part is missing video_url.", field="messages"
                )
            new_content.extend(
                {"type": "image", "image": frame}
                for frame in _decode_video_frames(url, max_frames)
            )
            changed = True

        if changed:
            updated = dict(message)
            updated["content"] = new_content
            expanded.append(updated)
        else:
            expanded.append(message)
    return expanded


def require_opencv(field: str = "messages"):
    """Import OpenCV for frame decoding, or reject the request clearly."""
    try:
        import cv2
    except ImportError as exc:
        raise InvalidRequestError(
            "Video input requires OpenCV (opencv-python-headless).",
            field=field,
        ) from exc
    return cv2


def write_video_data_uri(
    value: str, field: str = "messages", subject: str = "video_url"
) -> tuple[Path, str]:
    """Write an inline video to a temporary file for the native video path.

    Applies the same validation and size limit as MiMo's frame sampler. Returns
    the file path and the SHA-256 of the payload, which identifies the clip in
    the prefix cache. The caller deletes the file once preprocessing is done.
    """
    payload, suffix = _decode_video_data_uri(value, field, subject)
    digest = hashlib.sha256(payload).hexdigest()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(payload)
    return Path(handle.name), digest


@dataclass(frozen=True)
class VideoInfo:
    """Container metadata of a clip, read without decoding any frame."""

    frame_count: int
    fps: float
    width: int
    height: int


def probe_video(path: Path) -> VideoInfo:
    """Read a clip's metadata, rejecting files mlx-vlm could not sample."""
    cv2 = require_opencv()
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise InvalidRequestError("Could not decode video input.", field="messages")
        info = VideoInfo(
            frame_count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            fps=float(capture.get(cv2.CAP_PROP_FPS) or 0.0),
            width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        capture.release()
    # Frames are sampled in pairs (one temporal patch), so a clip needs two.
    if info.frame_count < 2 or info.width <= 0 or info.height <= 0:
        raise InvalidRequestError(
            "Video must contain at least two decodable frames.", field="messages"
        )
    return info


class GlimmerVideoProcessor:
    """Pack consecutive samples into temporal patches for Muse Glimmer."""

    def __init__(self, settings: dict):
        self.cache_key = json.dumps(settings, sort_keys=True, separators=(",", ":"))
        self.fps = settings.get("fps", 2.0)
        self.max_frames = min(settings.get("num_frames", 96), NATIVE_VIDEO_MAX_FRAMES)
        self.max_video_frame_tokens = settings.get("max_video_frame_tokens", 144)
        self.timestamp_format = settings.get(
            "frame_timestamp_format", "Time: {timestamp:.1f}s"
        )
        self.patch_size = settings.get("patch_size", 14)
        self.merge_size = settings.get("merge_size", 2)
        self.temporal_patch_size = settings.get("temporal_patch_size", 2)
        self.scale = settings.get("rescale_factor", 1 / 255)
        self.mean = np.asarray(settings.get("image_mean", [0.5] * 3), dtype=np.float32)
        self.std = np.asarray(settings.get("image_std", [0.5] * 3), dtype=np.float32)

    def layout(self, info: VideoInfo) -> tuple[int, int, int]:
        """Return the temporal and spatial patch counts before merging."""
        from mlx_vlm.models.muse_glimmer.processing_muse_glimmer import smart_resize

        step = self.temporal_patch_size
        fps = info.fps if info.fps > 0 else 24.0
        frames = min(
            int(info.frame_count * self.fps / fps), self.max_frames, info.frame_count
        )
        groups = max(1, frames // step)
        patch = self.patch_size
        h, w = smart_resize(
            info.height,
            info.width,
            patch * self.merge_size,
            self.max_video_frame_tokens,
        )
        if h * w > self.max_video_frame_tokens * (patch * self.merge_size) ** 2:
            raise InvalidRequestError("Unsupported video dimensions.", field="messages")
        return groups, h // patch, w // patch

    def prepare(
        self, prompt: str, paths: list[Path]
    ) -> tuple[str, np.ndarray, list[list[int]]]:
        """Expand clip markers in order and return packed pixels and grids."""
        parts = prompt.split("<|video|>")
        if len(parts) != len(paths) + 1:
            raise InvalidRequestError(
                "Video placeholder count does not match attached clips.",
                field="messages",
            )
        cv2 = require_opencv()
        rendered = [parts[0]]
        patches = []
        grids = []
        step, patch = self.temporal_patch_size, self.patch_size
        for path, tail in zip(paths, parts[1:]):
            info = probe_video(path)
            groups, height, width = self.layout(info)
            grids.append([groups, height, width])
            indices = np.linspace(0, info.frame_count - 1, groups * step, dtype=int)
            tokens = "<|video|>" * (height * width // self.merge_size**2)
            rendered.append("<|vid_start|>")
            rows = np.empty((groups, height, width, step, 3, patch, patch), np.float32)
            capture = cv2.VideoCapture(str(path))
            try:
                for i, index in enumerate(indices):
                    group, offset = divmod(i, step)
                    if offset == 0:
                        if group:
                            rendered.append("<|vid_frame_separator|>")
                        timestamp = index / (info.fps if info.fps > 0 else 24.0)
                        rendered.append(
                            self.timestamp_format.format(timestamp=timestamp)
                        )
                        rendered.append(tokens)
                    if not capture.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
                        raise InvalidRequestError(
                            "Could not seek to a sampled video frame.", field="messages"
                        )
                    ok, frame = capture.read()
                    if not ok:
                        raise InvalidRequestError(
                            "Could not decode a sampled video frame.", field="messages"
                        )
                    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    image = image.resize(
                        (width * patch, height * patch), Image.Resampling.LANCZOS
                    )
                    rgb = np.asarray(image, dtype=np.float32) * self.scale
                    normalized = (rgb - self.mean) / self.std
                    # Glimmer flattens time before channels, in raster patch order.
                    rows[group, :, :, offset] = normalized.reshape(
                        height, patch, width, patch, 3
                    ).transpose(0, 2, 4, 1, 3)
            finally:
                capture.release()
            patches.append(rows.reshape(-1, step * 3 * patch * patch))
            rendered.extend(("<|vid_end|>", tail))
        pixels = patches[0] if len(patches) == 1 else np.concatenate(patches)
        return "".join(rendered), pixels, grids


def _read_video_preprocessor_config(model_path: str | Path | None) -> dict[str, Any]:
    if model_path is None:
        return {}
    path = Path(model_path) / "video_preprocessor_config.json"
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("Ignoring unreadable %s", path)
        return {}
    if not isinstance(raw, dict):
        return {}
    options = {key: raw[key] for key in _VIDEO_PROCESSOR_KEYS if key in raw}
    size = raw.get("size")
    if isinstance(size, dict):
        if size.get("shortest_edge") is not None:
            options.setdefault("min_pixels", size["shortest_edge"])
        if size.get("longest_edge") is not None:
            options.setdefault("max_pixels", size["longest_edge"])
    return options


def attach_native_video_processor(
    processor: Any, model_path: str | Path | None = None
) -> bool:
    """Attach a torch-free video processor for a supported checkpoint.

    oMLX drops ``video_processor`` while loading processors because the
    transformers implementations require torchvision, and quantized
    checkpoints often ship without ``video_preprocessor_config.json``. The
    processor is rebuilt from mlx-vlm's numpy port: patch, merge and
    normalization come from the checkpoint's image processor, the pixel budget
    from the checkpoint's video config or else the official Qwen3-VL one.
    Returns True when the processor can take video input afterwards.
    """
    if type(processor).__name__ == "MuseGlimmerProcessor" and model_path:
        config_path = Path(model_path) / "processor_config.json"
        if not config_path.is_file():
            return False
        settings = json.loads(config_path.read_text()).get("video_processor")
        if not settings:
            return False
        processor.video_processor = GlimmerVideoProcessor(settings)
        return True
    try:
        from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import (
            Qwen3VLProcessor,
            Qwen3VLVideoProcessor,
        )
    except ImportError:
        logger.warning("mlx-vlm has no Qwen3-VL video processor; video input disabled")
        return False
    # Only mlx-vlm's processor renders timestamped video placeholders without
    # transformers' torch-backed video metadata.
    if not isinstance(processor, Qwen3VLProcessor):
        return False
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        return False

    options: dict[str, Any] = {
        name: getattr(image_processor, name)
        for name in (
            "patch_size",
            "temporal_patch_size",
            "merge_size",
            "image_mean",
            "image_std",
        )
        if getattr(image_processor, name, None) is not None
    }
    options.update(_QWEN3_VL_VIDEO_PIXELS)
    options.update(_read_video_preprocessor_config(model_path))
    options["max_frames"] = min(
        int(options.get("max_frames", NATIVE_VIDEO_MAX_FRAMES)),
        NATIVE_VIDEO_MAX_FRAMES,
    )
    processor.video_processor = Qwen3VLVideoProcessor(**options)
    return True


def native_video_token_count(info: VideoInfo, video_processor: Any) -> int:
    """Count the prompt tokens a clip expands to under mlx-vlm's sampling.

    Mirrors ``mlx_vlm.utils.load_video`` (frame count from fps, bounded by
    min/max frames, in pairs) and the processor's resize, so the result equals
    what preprocessing produces. Each temporal patch also carries a
    ``<t.t seconds>`` marker and vision start/end tokens, bounded here by 12.
    """
    if isinstance(video_processor, GlimmerVideoProcessor):
        groups, height, width = video_processor.layout(info)
        return groups * (height * width // video_processor.merge_size**2 + 12)

    from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import _smart_resize_video
    from mlx_vlm.utils import resolve_video_sampling

    sampling = resolve_video_sampling(
        SimpleNamespace(video_processor=video_processor), {}
    )
    step = sampling.frame_factor
    low = math.ceil(sampling.min_frames / step) * step
    high = math.floor(min(sampling.max_frames, info.frame_count) / step) * step
    fps = info.fps if info.fps > 0 else 1.0
    frames = min(
        max(info.frame_count / fps * sampling.fps, low), high, info.frame_count
    )
    frames = math.floor(frames / step) * step

    patch = video_processor.patch_size
    merge = video_processor.merge_size
    temporal = video_processor.temporal_patch_size
    try:
        height, width = _smart_resize_video(
            num_frames=frames,
            height=info.height,
            width=info.width,
            temporal_factor=temporal,
            factor=patch * merge,
            min_pixels=video_processor.min_pixels,
            max_pixels=video_processor.max_pixels,
        )
    except ValueError as exc:
        raise InvalidRequestError(
            f"Unsupported video dimensions: {exc}", field="messages"
        ) from exc
    groups = math.ceil(frames / temporal)
    per_group = (height // patch) * (width // patch) // (merge * merge)
    return groups * (per_group + 12)


def estimate_native_video_tokens(value: str, video_processor: Any) -> int:
    """Prompt tokens of an inline clip, for the prefill preflight.

    Reads only container metadata; no frame is decoded.
    """
    path, _ = write_video_data_uri(value)
    try:
        info = probe_video(path)
    finally:
        path.unlink(missing_ok=True)
    return native_video_token_count(info, video_processor)
