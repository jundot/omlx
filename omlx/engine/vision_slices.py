# SPDX-License-Identifier: Apache-2.0
# QwenViTSlices and Gemma4ViTSlices adapt the vision forward passes in
# mlx-vlm's qwen3_vl/vision.py and gemma4/vision.py (Copyright (c) 2025
# Prince Canuma, MIT license).
"""Vision encoding in time-bounded slices between decode steps.

A ViT's only state between two layers is its patch hidden states, so an
image can be encoded a few layers at a time on the engine's MLX thread, with
decode bursts in between, and give the same features as one call.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_vlm.models.gemma4.vision import VisionModel as Gemma4VisionModel
from mlx_vlm.models.qwen3_vl.vision import VisionModel as QwenVisionModel
from mlx_vlm.utils import prepare_inputs

from ..patches.inkling2 import INKLING2_MODEL_TYPES
from ..patches.inkling2.vision import VisionTower as Inkling2VisionTower
from ..patches.inkling2.vision import _axial_rope

# Longest decode stall one slice causes.
VISION_SLICE_TARGET_S = 0.25

# Per-layer time ~ n * (1 + n / knee) for n patches. Fits on an M5 Pro put the
# knee at 5,400 (Qwen3.6 ViT) and 3,600 (Gemma 4).
_ATTENTION_KNEE_PATCHES = 4500.0

# A gate check queues behind the next decode burst; this only paces idle gaps.
_GATE_POLL_S = 0.005

_QWEN_VIT_MODEL_TYPES = frozenset(
    {
        "qwen3_5",
        "qwen3_5_moe",
        "prism_hadamard_qwen35",
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen4_exp",
        "qwen4_moe",
    }
)


def _cost_units(patches: int) -> float:
    return patches * (1.0 + patches / _ATTENTION_KNEE_PATCHES)


class SliceCosts:
    """Seconds per unit of encoder work, learned from measured units."""

    def __init__(self) -> None:
        self.layer_s_per_unit: float | None = None
        self.begin_s_per_pixel: float | None = None

    @staticmethod
    def _blend(old: float | None, new: float) -> float:
        return new if old is None else 0.5 * (old + new)

    def layer_estimate(self, patches: int) -> float | None:
        if self.layer_s_per_unit is None:
            return None
        return self.layer_s_per_unit * _cost_units(patches)

    def observe_layer(self, patches: int, seconds: float) -> None:
        unit = seconds / _cost_units(patches)
        self.layer_s_per_unit = self._blend(self.layer_s_per_unit, unit)

    def begin_estimate(self, pixels: int) -> float | None:
        if self.begin_s_per_pixel is None:
            return None
        return self.begin_s_per_pixel * pixels

    def observe_begin(self, pixels: int, seconds: float) -> None:
        self.begin_s_per_pixel = self._blend(self.begin_s_per_pixel, seconds / pixels)


@dataclass
class ImageWork:
    """One image of a request: its features, or its encoder state between slices."""

    image: Any
    image_hash: str
    features: mx.array | None = None
    grid: list[int] | None = None
    hidden: mx.array | None = None
    context: Any = None
    patches: int = 0
    next_layer: int = 0
    layer_s: float | None = None
    claim: bool = False

    @property
    def pixels(self) -> int:
        width, height = self.image.size
        return width * height


class QwenViTSlices:
    """Qwen3-VL-family ViT (Qwen3.5, Qwen3.6, Qwen4), one image at a time.

    Mirrors ``qwen3_vl.vision.VisionModel.__call__`` and stores the per-image
    entries with grids that the cached-input fast path reads.
    """

    def __init__(self, model: Any, processor: Any):
        tower = model.vision_tower
        config = model.config
        self.tower = tower
        self.processor = processor
        # The cached-input fast path's marker: one image per prompt.
        self.marker = "".join(
            processor.tokenizer.convert_ids_to_tokens(
                [
                    config.vision_start_token_id,
                    config.image_token_id,
                    config.vision_end_token_id,
                ]
            )
        )
        self.num_layers = len(tower.blocks)
        self.dtype = tower.patch_embed.proj.weight.dtype
        self.merge_sq = tower.spatial_merge_size**2

    def plan(
        self, cache: Any, model_name: str, works: list[ImageWork], whole_hash: str
    ) -> list[ImageWork]:
        missing = []
        for work in works:
            features = cache.get(work.image_hash, model_name)
            grid = cache.get_grid(work.image_hash, model_name)
            if (
                features is not None
                and grid is not None
                and features.shape[0] == (grid[0] * grid[1] * grid[2]) // self.merge_sq
            ):
                continue
            work.claim = True
            missing.append(work)
        return missing

    def begin(self, image: Any) -> tuple:
        inputs = prepare_inputs(self.processor, images=[image], prompts=[self.marker])
        grid_thw = inputs["image_grid_thw"]
        t, h, w = (int(v) for v in grid_thw[0].tolist())
        tower = self.tower
        hidden = tower.patch_embed(inputs["pixel_values"].astype(self.dtype))
        hidden = hidden + tower.fast_pos_embed_interpolate(grid_thw)
        rotary = tower.rot_pos_emb(grid_thw)
        rows = hidden.shape[0]
        hidden = hidden.reshape(rows, -1)
        rotary = rotary.reshape(rows, -1)
        cu_seqlens = mx.array(np.arange(t + 1, dtype=np.int32) * (h * w))
        mx.eval(hidden, rotary, cu_seqlens)
        return hidden, (cu_seqlens, rotary), rows, [t, h, w]

    def layer(self, index: int, hidden: mx.array, context: tuple) -> mx.array:
        cu_seqlens, rotary = context
        return self.tower.blocks[index](
            hidden, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary
        )

    def finish(self, hidden: mx.array, context: tuple) -> mx.array:
        return self.tower.merger(hidden)

    def store(
        self,
        cache: Any,
        model_name: str,
        work: ImageWork,
        works: list[ImageWork],
        whole_hash: str,
    ) -> None:
        cache.put(work.image_hash, model_name, work.features, grid=work.grid)


class Gemma4ViTSlices:
    """Gemma 4 ViT plus ``embed_vision``, one image at a time.

    Mirrors ``gemma4.vision.VisionModel.__call__`` without position ids, then
    ``Model.encode_image``. Stores the entries the preparation job stores: per
    image for one image, one for the whole request otherwise.
    """

    def __init__(self, model: Any, processor: Any):
        self.model = model
        self.tower = model.vision_tower
        self.processor = processor
        self.num_layers = len(self.tower.encoder.layers)

    def plan(
        self, cache: Any, model_name: str, works: list[ImageWork], whole_hash: str
    ) -> list[ImageWork]:
        if len(works) == 1:
            if cache.get(works[0].image_hash, model_name) is not None:
                return []
            works[0].claim = True
            return works
        if cache.get(whole_hash, model_name) is not None:
            return []
        per_image = [cache.get(work.image_hash, model_name) for work in works]
        if (
            all(f is not None for f in per_image)
            and len({f.shape[1:] for f in per_image}) == 1
        ):
            return []
        missing = []
        for work, features in zip(works, per_image):
            if features is None:
                missing.append(work)
            work.features = features
        return missing

    def begin(self, image: Any) -> tuple:
        inputs = prepare_inputs(
            self.processor, images=[image], prompts=[self.processor.image_token]
        )
        pixel_values = inputs["pixel_values"]
        tower = self.tower
        _, _, height, width = pixel_values.shape
        num_real = (height // tower.patch_size) * (width // tower.patch_size)
        positions, padding, _ = tower._patch_positions_single(
            height, width, max_patches=num_real
        )
        patch_positions = mx.array(positions[None])
        padding_positions = mx.array(padding[None])
        hidden = tower.patch_embedder(pixel_values, patch_positions, padding_positions)
        valid = ~padding_positions
        allowed = mx.expand_dims(valid, 1) * mx.expand_dims(valid, 2)
        mask = mx.where(
            allowed,
            mx.array(0.0, dtype=hidden.dtype),
            mx.array(-1e4, dtype=hidden.dtype),
        )
        mask = mx.expand_dims(mask, 1)
        output_length = num_real // tower.pooling_kernel_size**2
        mx.eval(hidden, patch_positions, padding_positions, mask)
        context = (patch_positions, padding_positions, mask, output_length)
        return hidden, context, num_real, None

    def layer(self, index: int, hidden: mx.array, context: tuple) -> mx.array:
        patch_positions, _, mask, _ = context
        return self.tower.encoder.layers[index](hidden, patch_positions, mask)

    def finish(self, hidden: mx.array, context: tuple) -> mx.array:
        patch_positions, padding_positions, _, output_length = context
        tower = self.tower
        pooled, pool_mask = tower.pooler(
            hidden, patch_positions, padding_positions, output_length=output_length
        )
        valid = pool_mask if pool_mask.shape[1] == output_length else ~pool_mask
        count = int(valid[0].astype(mx.int32).sum().item())
        hidden = pooled[0, :count][None]
        if tower.config.standardize:
            hidden = (hidden - tower.std_bias) * tower.std_scale
        return self.model.embed_vision(hidden)

    def store(
        self,
        cache: Any,
        model_name: str,
        work: ImageWork,
        works: list[ImageWork],
        whole_hash: str,
    ) -> None:
        if len(works) == 1:
            cache.put(work.image_hash, model_name, work.features)
            return
        if all(w.features is not None for w in works):
            combined = mx.concatenate([w.features for w in works], axis=1)
            mx.eval(combined)
            cache.put(whole_hash, model_name, combined)


class Inkling2ViTSlices:
    """Inkling 2 ViT, one image at a time.

    Mirrors ``inkling2.vision.VisionTower.__call__``. Its features are flat
    rows, so per-image entries also serve multi-image requests.
    """

    def __init__(self, model: Any, processor: Any):
        self.tower = model.vision_tower
        self.processor = processor
        self.merge = self.tower.args.spatial_merge_size
        self.num_layers = len(self.tower.backbone.layers)

    def plan(
        self, cache: Any, model_name: str, works: list[ImageWork], whole_hash: str
    ) -> list[ImageWork]:
        if cache.get(whole_hash, model_name) is not None:
            return []
        missing = []
        for work in works:
            if cache.get(work.image_hash, model_name) is None:
                work.claim = True
                missing.append(work)
        return missing

    def begin(self, image: Any) -> tuple:
        inputs = prepare_inputs(
            self.processor, images=[image], prompts=[self.processor.image_token]
        )
        _, rows, cols = (int(v) for v in inputs["image_grid_thw"][0].tolist())
        backbone = self.tower.backbone
        hidden = backbone.ln_pre(
            backbone.embeddings(inputs["pixel_values"], rows, cols)
        )
        cos, sin = _axial_rope(rows, cols, self.tower.args)
        mx.eval(hidden, cos, sin)
        return hidden, (cos, sin, rows * cols), hidden.shape[0], None

    def layer(self, index: int, hidden: mx.array, context: tuple) -> mx.array:
        cos, sin, _ = context
        return self.tower.backbone.layers[index](hidden, cos, sin)

    def finish(self, hidden: mx.array, context: tuple) -> mx.array:
        count = context[2]
        patches = hidden[1:].reshape(count, self.merge**2 * hidden.shape[-1])
        return self.tower.proj_out(nn.gelu(self.tower.proj_in(patches)))

    def store(
        self,
        cache: Any,
        model_name: str,
        work: ImageWork,
        works: list[ImageWork],
        whole_hash: str,
    ) -> None:
        cache.put(work.image_hash, model_name, work.features)


def vision_slicer_for(model: Any, model_type: str, processor: Any) -> Any | None:
    """The slicer for this model's vision tower, or None to encode in one job."""
    # Text-only conversions of vision models load without a tower.
    tower = getattr(model, "vision_tower", None)
    if model_type in _QWEN_VIT_MODEL_TYPES and isinstance(tower, QwenVisionModel):
        # Cached features drop DeepStack's mid-layer features.
        if tower.deepstack_visual_indexes:
            return None
        return QwenViTSlices(model, processor)
    if model_type == "gemma4" and isinstance(tower, Gemma4VisionModel):
        return Gemma4ViTSlices(model, processor)
    if model_type in INKLING2_MODEL_TYPES and isinstance(tower, Inkling2VisionTower):
        return Inkling2ViTSlices(model, processor)
    return None


class SlicedVisionEncode:
    """A request's uncached images, encoded across slices on the MLX thread."""

    def __init__(
        self,
        vit: Any,
        works: list[ImageWork],
        missing: list[ImageWork],
        store: Callable[[ImageWork], None],
        costs: SliceCosts,
    ):
        self.vit = vit
        self.works = works
        self.queue = deque(missing)
        self.slices = 0
        self._store = store
        self._costs = costs

    @property
    def done(self) -> bool:
        return not self.queue

    def _estimate(self, work: ImageWork) -> float | None:
        if work.hidden is None:
            return self._costs.begin_estimate(work.pixels)
        if work.layer_s is not None:
            return work.layer_s
        return self._costs.layer_estimate(work.patches)

    def run_slice(self, budget_s: float) -> None:
        """Run whole units, one image's setup or one layer, up to the budget.

        The first unit always runs, so a layer longer than the budget still
        advances one per slice.
        """
        started = time.perf_counter()
        worked = False
        vit = self.vit
        while self.queue:
            work = self.queue[0]
            if worked:
                estimate = self._estimate(work)
                if estimate is None or (
                    time.perf_counter() - started + estimate > budget_s
                ):
                    break
            unit_started = time.perf_counter()
            worked = True
            if work.hidden is None:
                work.hidden, work.context, work.patches, work.grid = vit.begin(
                    work.image
                )
                self._costs.observe_begin(
                    work.pixels, time.perf_counter() - unit_started
                )
                continue
            work.hidden = vit.layer(work.next_layer, work.hidden, work.context)
            work.next_layer += 1
            if work.next_layer < vit.num_layers:
                mx.eval(work.hidden)
                work.layer_s = time.perf_counter() - unit_started
                self._costs.observe_layer(work.patches, work.layer_s)
                continue
            work.features = vit.finish(work.hidden, work.context)
            mx.eval(work.features)
            work.hidden = None
            work.context = None
            self.queue.popleft()
            self._store(work)
        self.slices += 1


class VisionSliceLane:
    """Runs requests' image encodes one slice at a time on an engine's MLX thread.

    Each slice waits for the scheduler's decode-fairness gate and is charged
    to decode debt, like a prefill chunk. Requests encode in arrival order.
    """

    def __init__(
        self,
        vit: Any,
        *,
        executor: Any,
        scheduler: Any,
        cache: Any,
        model_name: str,
        budget_s: float = VISION_SLICE_TARGET_S,
    ):
        self.vit = vit
        self.budget_s = budget_s
        self._executor = executor
        self._scheduler = scheduler
        self._cache = cache
        self._model_name = model_name
        self._costs = SliceCosts()
        self._lock = asyncio.Lock()
        self._claims: dict[str, asyncio.Future] = {}

    async def encode(
        self, images: Sequence[Any], hashes: Sequence[str], whole_hash: str
    ) -> None:
        """Put the images' features in the vision feature cache."""
        loop = asyncio.get_running_loop()
        plan = await loop.run_in_executor(
            self._executor, self._plan, list(images), list(hashes), whole_hash
        )
        if plan is None:
            return
        waits = self._claim(plan, loop)
        try:
            async with self._lock:
                while not plan.done:
                    ran = await loop.run_in_executor(self._executor, self._slice, plan)
                    if not ran:
                        await asyncio.sleep(_GATE_POLL_S)
        finally:
            self._release(plan)
        if waits:
            await asyncio.wait(waits)

    def _plan(
        self, images: list[Any], hashes: list[str], whole_hash: str
    ) -> SlicedVisionEncode | None:
        works = [ImageWork(image=i, image_hash=h) for i, h in zip(images, hashes)]
        missing = self.vit.plan(self._cache, self._model_name, works, whole_hash)
        if not missing:
            return None

        def store(work: ImageWork) -> None:
            self.vit.store(self._cache, self._model_name, work, works, whole_hash)

        return SlicedVisionEncode(self.vit, works, missing, store, self._costs)

    def _claim(self, plan: SlicedVisionEncode, loop) -> list[asyncio.Future]:
        # Another request encoding the same image: wait for its cache entry.
        waits = []
        for work in list(plan.queue):
            if not work.claim:
                continue
            owner = self._claims.get(work.image_hash)
            if owner is None:
                self._claims[work.image_hash] = loop.create_future()
                continue
            plan.queue.remove(work)
            work.claim = False
            waits.append(owner)
        return waits

    def _release(self, plan: SlicedVisionEncode) -> None:
        for work in plan.works:
            if work.claim:
                self._claims.pop(work.image_hash).set_result(None)

    def _slice(self, plan: SlicedVisionEncode) -> bool:
        if not self._scheduler._prefill_gate_open():
            return False
        started = time.perf_counter()
        try:
            plan.run_slice(self.budget_s)
        finally:
            self._scheduler._accrue_decode_debt(time.perf_counter() - started)
        return True
