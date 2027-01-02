# SPDX-License-Identifier: Apache-2.0
"""Serve text generation for Hugging Face checkpoints with Transformers on
PyTorch MPS, with oMLX's prompt handling and prefix cache."""

from __future__ import annotations

import asyncio
import copy
import functools
import gc
import inspect
import itertools
import logging
import math
import secrets
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import transformers
from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_lm.utils import load_config, load_tokenizer
from PIL import Image
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    BatchFeature,
    Cache,
    GradientCheckpointingLayer,
    PreTrainedModel,
    ProcessorMixin,
)
from transformers.models.auto.processing_auto import PROCESSOR_MAPPING

from ..adapter.muse_glimmer import MUSE_GLIMMER_MODEL_TYPES
from ..adapter.output_parser import detect_output_parser, repair_tool_parser
from ..api.thinking import final_turn_start
from ..api.tool_calling import convert_tools_for_template
from ..cache.boundary_snapshot_store import BoundarySnapshotSSDStore
from ..cache.paged_cache import PagedCacheManager
from ..cache.paged_ssd_cache import PagedSSDCacheManager, weights_revision
from ..cache.prefix_cache import BlockAwarePrefixCache
from ..cache.stats import PrefixCacheStats
from ..cache.transformers_cache import (
    CacheLayout,
    describe_cache_layout,
    empty_cache_factory,
    export_cache_states,
    import_cache_states,
    numerics_revision,
    restored_to_host,
    states_to_mlx,
    verify_cache_round_trip,
)
from ..engine_core import (
    AsyncEngineCore,
    EngineConfig,
    EngineCore,
    get_mlx_executor,
    get_torch_executor,
)
from ..exceptions import InvalidRequestError
from ..output_collector import RequestOutputCollector
from ..prefill_boundaries import clamp_prefill_chunk_to_boundary
from ..request import Request, RequestOutput, SamplingParams
from ..scheduler import (
    Scheduler,
    SchedulerConfig,
    _BoundarySnapshotProvider,
    _DisplacedPromptTailTracker,
    _output_tokens_cacheable,
    _ThinkTracker,
    displaced_prompt_tail_digest,
    displaced_prompt_tail_end,
    junction_end,
    opened_think_end,
    paged_cache_block_size,
    select_boundary_terminal,
    system_prefix_end,
)
from ..utils.image import extract_images_from_messages, image_hash_prefixes
from ..utils.prefix_tokens import prefix_token_cache_for
from ..utils.tokenizer import (
    create_streaming_detokenizer,
    get_tokenizer_config,
    is_mimo_tool_template,
)
from .base import GenerationOutput
from .batched import BatchedEngine
from .transformers_engine import _load_on_mps, record_mps_memory
from .vlm import _patch_video_processor_bug

try:
    import torch
except ImportError:
    torch = None

logger = logging.getLogger(__name__)

_MODEL_NAME_SUFFIX = ":transformers"
_IMAGE_PARTS = frozenset({"image_url", "input_image"})
_VIDEO_AND_AUDIO_PARTS = frozenset({"video_url", "input_audio"})
_IMAGE_MODEL_TYPES = frozenset({"qwen3_5", "qwen3_5_moe", "gemma4"})


def _on_mlx_thread(fn):
    return get_mlx_executor().submit(fn).result()


def _log_store_failure(request_id: str, future: Future) -> None:
    if future.exception() is not None:
        logger.warning(
            "Prefix cache store for %s failed: %s", request_id, future.exception()
        )


def _drain_to_mlx(states: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted = []
    while states:
        converted.extend(states_to_mlx([states.pop(0)]))
    return converted


def _encode_marker(tokenizer: TokenizerWrapper, text: str | None) -> tuple[int, ...]:
    if not text:
        return ()
    return tuple(tokenizer.encode(text, add_special_tokens=False))


def _sample(
    logits: torch.Tensor,
    params: SamplingParams,
    recent: list[int],
    output: list[int],
    generator: torch.Generator | None,
) -> int:
    logits = logits.float()
    if params.repetition_penalty != 1.0:
        ids = torch.tensor(
            recent[-(params.repetition_context_size or 20) :], device=logits.device
        )
        selected = logits[ids]
        logits[ids] = torch.where(
            selected < 0,
            selected * params.repetition_penalty,
            selected / params.repetition_penalty,
        )
    if output and params.presence_penalty != 0.0:
        logits[torch.tensor(output, device=logits.device)] -= params.presence_penalty
    if params.frequency_penalty != 0.0:
        ids = torch.tensor(recent[-20:], device=logits.device)
        logits.index_add_(
            0, ids, torch.full(ids.shape, -params.frequency_penalty, device=ids.device)
        )
    if params.temperature == 0:
        return int(logits.argmax())
    logprobs = torch.log_softmax(logits, dim=-1)
    if 0 < params.top_p < 1.0:
        ordered, _ = logprobs.sort(descending=True)
        probs = ordered.exp()
        mass_above = probs.cumsum(0) - probs
        kept = int((mass_above < params.top_p * probs.sum()).sum())
        logprobs = logprobs.masked_fill(logprobs < ordered[kept - 1], -float("inf"))
    if params.min_p != 0.0:
        floor = logprobs.max() + math.log(params.min_p)
        logprobs = logprobs.masked_fill(logprobs < floor, -float("inf"))
    if 0 < params.top_k < logprobs.numel():
        values, indices = logprobs.topk(params.top_k)
        logprobs = torch.full_like(logprobs, -float("inf")).scatter(0, indices, values)
    probs = torch.softmax(logprobs / params.temperature, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator))


def _submit_queued_kernels(module: torch.nn.Module, args: tuple[object, ...]) -> None:
    # PyTorch MPS: queued kernels reach the GPU only at a sync or an event record.
    torch.mps.Event().record()


def _with_image_slots(message: dict[str, Any]) -> dict[str, Any]:
    content = message.get("content")
    if not isinstance(content, list):
        return message
    parts = [
        {"type": "image"} if part.get("type") in _IMAGE_PARTS else part
        for part in content
    ]
    return {**message, "content": parts}


class _ImagePrompt(list):
    def __init__(
        self, batch: BatchFeature, images: list[Image.Image], model: PreTrainedModel
    ) -> None:
        input_ids = batch["input_ids"]
        super().__init__(input_ids[0].tolist())
        self.images = images
        self.token_types = batch["mm_token_type_ids"]
        self.image_spans = []
        start = 0
        for is_image, group in itertools.groupby(self.token_types[0].tolist()):
            end = start + len(list(group))
            if is_image:
                self.image_spans.append((start, end))
            start = end
        self.cache_key_ranges = [
            (start, (key,))
            for (start, _), key in zip(self.image_spans, image_hash_prefixes(images))
        ]
        self.rope_positions = None
        rope_index = getattr(model.model, "get_rope_index", None)
        if rope_index is not None:
            inputs = {k: v for k, v in batch.items() if k != "input_ids"}
            positions, offset = rope_index(input_ids, **inputs)
            self.rope_positions = positions, int(offset)

    def chunk_end_outside_images(self, start: int, end: int) -> int:
        for image_start, image_end in self.image_spans:
            if image_start < end < image_end:
                return image_start if image_start > start else image_end
        return end


class _PrefixCache:
    def __init__(
        self,
        model: PreTrainedModel,
        layout: CacheLayout,
        config: SchedulerConfig,
        model_name: str,
        block_size: int,
    ) -> None:
        cache_dir = Path(config.paged_ssd_cache_dir)
        self.config = replace(config, model_name=model_name)
        self.block_size = block_size
        self.ssd = PagedSSDCacheManager(
            cache_dir=cache_dir,
            max_size_bytes=config.paged_ssd_cache_max_size,
            auto_size=config.paged_ssd_cache_auto_size,
            hot_cache_max_bytes=config.hot_cache_max_size,
            hot_cache_only=config.hot_cache_only,
            compression=config.cache_compression,
            hot_cache_write_through=config.hot_cache_write_through,
            hot_cache_budget=config.hot_cache_budget,
            gdn_ssd_split_enabled=config.gdn_ssd_split_enabled,
            expected_model_name=model_name,
            expected_num_layers=len(layout.layer_cache_types),
            expected_block_size=block_size,
            expected_block_size_tokens=block_size,
            gdn_sidecar_state_dtype=config.gdn_sidecar_state_dtype,
        )
        weights = weights_revision(model.name_or_path)
        numerics = f"{numerics_revision(model)},weights-{weights}"
        self.ssd.set_expected_layer_signature(
            layout.layer_cache_types, numerics=numerics
        )
        self.ssd.invalidate_stale_layer_signature()
        self.paged = PagedCacheManager(
            block_size=block_size,
            max_blocks=config.max_cache_blocks or 100000,
            model_name=model_name,
            initial_blocks=config.initial_cache_blocks,
        )
        self.paged.cache_revision = numerics
        self.paged.set_paged_ssd_cache_manager(self.ssd)
        self.blocks = BlockAwarePrefixCache(
            layout,
            self.paged,
            self.ssd,
            gdn_ssd_split_enabled=config.gdn_ssd_split_enabled,
        )
        self.snapshots = None
        if not config.hot_cache_only:
            self.snapshots = BoundarySnapshotSSDStore(
                base_dir=cache_dir,
                pending_max_bytes=config.gdn_ssd_pending_max_bytes,
                gdn_sidecar_state_dtype=(
                    config.gdn_sidecar_state_dtype
                    if config.gdn_ssd_split_enabled
                    else "fp32"
                ),
                compression=config.cache_compression,
                gdn_ssd_split_enabled=config.gdn_ssd_split_enabled,
            )
            self.blocks.set_gdn_checkpoint_loader(self.snapshots.load_file)
        self.gdn_split = self.snapshots is not None and (
            self.blocks._gdn_split_layout_supported(layout.layer_cache_types)
        )
        self.snapshots_needed = any(
            not part.sliceable
            for spec in layout.specs
            if spec is not None
            for part in spec.parts
        )

    def lookup(
        self,
        request_id: str,
        tokens: list[int],
        key_ranges: list[tuple[int, tuple[str]]] | None,
    ) -> tuple[list[tuple[torch.Tensor, ...]] | None, int]:
        table, _ = self.blocks.fetch_cache(
            request_id, tokens, extra_key_ranges=key_ranges, record_stats=False
        )
        if (
            self.gdn_split
            and table
            and table.block_ids
            and table.num_tokens >= len(tokens)
        ):
            last = self.paged.allocated_blocks.get(table.block_ids[-1])
            table.num_tokens -= (
                last.token_count
                if last is not None and last.token_count > 0
                else self.block_size
            )
            self.paged.free_block(table.block_ids.pop())
        caches = (
            self.blocks.reconstruct_cache(table)
            if table and table.num_tokens > 0
            else None
        )
        cached = table.num_tokens if caches else 0
        if caches and cached == len(tokens):
            if self.snapshots_needed:
                caches, cached = None, 0
            else:
                for cache in caches:
                    cache.trim(1)
                cached -= 1
        if table and not caches:
            self.paged.delete_block_table(request_id)
        self.blocks.record_cache_result(len(tokens), cached)
        return (restored_to_host(caches) if caches else None), cached

    def save_snapshot(
        self, request_id: str, token_count: int, host: list[dict[str, Any]]
    ) -> list[dict[str, Any]] | None:
        states = states_to_mlx(host)
        if self.snapshots is not None and self.snapshots.save(
            request_id,
            token_count,
            states,
            lambda extracted: (extracted, None),
            block_size=self.block_size,
        ):
            return None
        return states

    def store(
        self,
        request_id: str,
        tokens: list[int],
        full_host: list[dict[str, Any]],
        snapshots: dict[int, Future] | None,
        terminal: tuple[int, bool, list[int]] | None,
        shared_tokens: list[int],
        key_ranges: list[tuple[int, tuple[str]]] | None,
    ) -> None:
        full = _drain_to_mlx(full_host)
        try:
            data, provider, shared = full, None, None
            if terminal is not None:
                captured = {tc: future.result() for tc, future in snapshots.items()}
                token_count, is_tail, aligned = terminal
                boundary = self._boundary_data(
                    request_id,
                    captured,
                    token_count,
                    is_tail,
                    [tc for tc in aligned if tc != token_count],
                    full,
                )
                if boundary is None:
                    return
                data, provider = boundary
                if shared_tokens:
                    shared = self._boundary_data(
                        request_id, captured, len(shared_tokens), True, [], full
                    )
            self.blocks.store_cache(
                request_id,
                tokens,
                data,
                boundary_snapshots=provider,
                extra_key_ranges=key_ranges,
                _store_tail_terminal=provider is not None
                and provider.tail_terminal_token_count == len(tokens),
            )
            if shared is not None:
                self._store_shared_tail(request_id, shared_tokens, *shared, key_ranges)
        finally:
            self.release(request_id)

    def _boundary_data(
        self,
        request_id: str,
        captured: dict[int, list[dict[str, Any]] | None],
        token_count: int,
        is_tail: bool,
        intermediate: list[int],
        full: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], _BoundarySnapshotProvider] | None:
        latest = captured[token_count] or self.snapshots.load(request_id, token_count)
        if not latest:
            return None
        provider = _BoundarySnapshotProvider(
            store=self.snapshots,
            request_id=request_id,
            valid_tcs=intermediate,
            in_memory_snapshots={
                tc: states for tc, states in captured.items() if states is not None
            },
            paged_ssd_manager=self.ssd,
            tail_terminal_token_count=token_count if is_tail else None,
        )
        return Scheduler._merge_boundary_with_full_cache(latest, full), provider

    def _store_shared_tail(
        self,
        request_id: str,
        tokens: list[int],
        data: list[dict[str, Any]],
        provider: _BoundarySnapshotProvider,
        key_ranges: list[tuple[int, tuple[str]]] | None,
    ) -> None:
        store_id = f"{request_id}#system"
        grid = len(tokens) // self.block_size * self.block_size
        try:
            if grid:
                table, _ = self.blocks.fetch_cache(
                    store_id,
                    tokens[:grid],
                    extra_key_ranges=key_ranges,
                    record_stats=False,
                )
                if table is None or table.num_tokens != grid:
                    return
            self.blocks.store_cache(
                store_id,
                tokens,
                data,
                boundary_snapshots=provider,
                extra_key_ranges=key_ranges,
                _store_tail_terminal=True,
                _store_shared_tail=True,
            )
        finally:
            table = self.paged.detach_block_table(store_id)
            if table is not None:
                self.paged.release_for_eviction(table.block_ids)
            self.blocks.clear_request_entry(store_id)

    def release(self, request_id: str) -> None:
        table = self.paged.detach_block_table(request_id)
        if table is not None:
            self.paged.release_for_eviction(table.block_ids)
        self.blocks.clear_request_entry(request_id)
        if self.snapshots is not None:
            self.snapshots.cleanup_request(request_id)

    def active_block_hashes(self, request_ids: list[str]) -> set[bytes]:
        hashes = set()
        for request_id in request_ids:
            table = self.paged.get_block_table(request_id)
            for block_id in table.block_ids if table else ():
                block = self.paged.allocated_blocks.get(block_id)
                if block is not None and block.block_hash is not None:
                    hashes.add(bytes(block.block_hash))
        return hashes

    def close(self) -> None:
        if self.snapshots is not None:
            self.snapshots.cleanup_all()
            self.snapshots.shutdown()
        self.ssd.close()


@dataclass(eq=False)
class _Sequence:
    request: Request
    vision: _ImagePrompt | None = None
    image_features: dict[int, torch.Tensor] = field(default_factory=dict)
    cache: Cache | None = None
    position: int = 0
    prefill_end: int = 0
    tail_at: int | None = None
    system_at: int | None = None
    end_tail: bool = False
    snapshots: dict[int, Future] | None = None
    next_token: int | None = None
    sampled: list[int] = field(default_factory=list)
    generator: torch.Generator | None = None
    detokenizer: Any = None
    parser: Any = None
    think: _ThinkTracker | None = None
    held_text: str = ""
    answer_start: int = 0
    stopped_on_text: bool = False


class _TorchRunner:
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: TokenizerWrapper,
        layout: CacheLayout,
        config: SchedulerConfig,
        model_name: str,
        model_path: str,
        processor: ProcessorMixin | None,
    ) -> None:
        self.model = model
        for module in model.get_decoder().modules():
            if isinstance(module, GradientCheckpointingLayer):
                module.register_forward_pre_hook(_submit_queued_kernels)
        self.prefix_cache: _PrefixCache | None = None
        self._tokenizer = copy.deepcopy(tokenizer)
        self._layout = layout
        self._model_path = model_path
        self._step_size = config.prefill_step_size
        self._image_processor = processor.image_processor if processor else None
        text_config = model.config.get_text_config()
        self._bidirectional_images = (
            getattr(text_config, "use_bidirectional_attention", None) == "vision"
        )
        self._parser = detect_output_parser(
            model_name,
            self._tokenizer,
            model.config.to_dict(),
            model_path=model_path,
        )
        self._stop_ids = frozenset(self._tokenizer.eos_token_ids)
        parser = self._parser
        self._think_start = (
            _encode_marker(self._tokenizer, parser.thinking_start_text)
            if parser is not None and parser.thinking_start_text
            else tuple(self._tokenizer.think_start_tokens or ())
        )
        self._think_end = (
            _encode_marker(self._tokenizer, parser.thinking_end_text)
            if parser is not None and parser.thinking_end_text
            else tuple(self._tokenizer.think_end_tokens or ())
        )
        self._think_prefix = (
            parser.thinking_start_output_text or ""
            if parser is not None
            else self._tokenizer.think_start or ""
        )
        self._think_pairs = {
            self._tokenizer.convert_tokens_to_ids(start): (
                self._tokenizer.convert_tokens_to_ids(end)
            )
            for start, end in (parser.thinking_marker_pairs if parser else ())
        }
        self._incoming: deque[_Sequence] = deque()
        self._active: deque[_Sequence] = deque()
        self._aborts: set[str] = set()
        self._recent_stores: deque[list[int]] = deque(maxlen=4)
        self._displaced_prompt_tails = _DisplacedPromptTailTracker()

    def has_work(self) -> bool:
        return bool(self._incoming or self._active or self._aborts)

    def request_ids(self) -> list[str]:
        return [seq.request.request_id for seq in (*self._incoming, *self._active)]

    def add(self, request: Request) -> None:
        params = request.sampling_params
        unsupported = [
            name
            for name, used in (
                ("thinking_budget", params.thinking_budget is not None),
                ("xtc_probability", params.xtc_probability > 0),
                ("no_repeat_ngram_size", params.no_repeat_ngram_size > 0),
                ("logit_bias", bool(params.logit_bias)),
                ("logits_observer", params.logits_observer is not None),
            )
            if used
        ]
        if unsupported:
            raise InvalidRequestError(
                "The Transformers engine does not support " + ", ".join(unsupported)
            )
        request.prompt_token_ids = (
            self._tokenizer.encode(request.prompt)
            if isinstance(request.prompt, str)
            else list(request.prompt)
        )
        request.num_prompt_tokens = len(request.prompt_token_ids)
        if not request.prompt_token_ids:
            raise InvalidRequestError(
                "prompt must contain at least one token", field="prompt"
            )
        tokens = request.prompt_token_ids
        suffix = _encode_marker(self._tokenizer, request.generation_prompt_text)
        if 0 < len(suffix) < len(tokens) and tuple(tokens[-len(suffix) :]) == suffix:
            request.generation_prompt_start = len(tokens) - len(suffix)
        if self.prefix_cache is not None:
            request.system_prefix_end = system_prefix_end(
                request, self.prefix_cache.block_size
            )
        think_end = opened_think_end(
            tokens,
            self._think_start,
            self._think_end,
            self._think_pairs,
            turn_start=final_turn_start(self._tokenizer, tokens),
        )
        request.needs_think_prefix = think_end is not None
        seq = _Sequence(
            request,
            request.prompt if isinstance(request.prompt, _ImagePrompt) else None,
        )
        seq.generator = torch.Generator(device=self.model.device).manual_seed(
            secrets.randbits(63) if params.seed is None else params.seed % 2**64
        )
        if self._parser is not None:
            create = self._parser.create_session_with_tools
            seq.parser = (
                create(self._tokenizer, request.tools)
                if create is not None
                else self._parser.create_session(self._tokenizer)
            )
            notify = getattr(seq.parser, "notify_prefilled_thought", None)
            if request.needs_think_prefix and callable(notify):
                notify()
        else:
            seq.detokenizer = create_streaming_detokenizer(
                self._tokenizer, model_path=self._model_path
            )
            seq.detokenizer.reset()
        if params.stop and params.stop_skips_reasoning and self._think_end:
            seq.think = _ThinkTracker(
                self._think_start,
                think_end or self._think_end,
                request.needs_think_prefix,
            )
        self._incoming.append(seq)

    def abort(self, request_id: str) -> None:
        self._aborts.add(request_id)

    def step(self) -> list[RequestOutput]:
        with torch.inference_mode():
            outputs = self._step()
        torch.mps.synchronize()
        record_mps_memory()
        return outputs

    def _step(self) -> list[RequestOutput]:
        while self._aborts:
            self._drop(self._aborts.pop())
        self._active.extend(self._incoming)
        self._incoming.clear()
        if not self._active:
            return []
        self._active.rotate(-1)
        seq = self._active[-1]
        try:
            output = self._advance(seq)
        except Exception as e:
            logger.exception(
                "Transformers engine request %s failed", seq.request.request_id
            )
            self._active.pop()
            self._release(seq)
            self._empty_cache_when_idle()
            return [
                RequestOutput(
                    request_id=seq.request.request_id,
                    finished=True,
                    finish_reason="error",
                    error=str(e),
                )
            ]
        if output is not None and output.finished:
            self._finish(seq)
            self._active.pop()
        return [output] if output is not None else []

    def _drop(self, request_id: str) -> None:
        for queue in (self._incoming, self._active):
            for seq in list(queue):
                if seq.request.request_id == request_id:
                    queue.remove(seq)
                    self._release(seq)
        self._empty_cache_when_idle()

    def fail_all(self) -> list[str]:
        failed = []
        for queue in (self._incoming, self._active):
            while queue:
                seq = queue.popleft()
                failed.append(seq.request.request_id)
                self._release(seq)
        self._aborts.clear()
        self._empty_cache_when_idle()
        record_mps_memory()
        return failed

    def _release(self, seq: _Sequence) -> None:
        seq.cache = None
        if self.prefix_cache is not None:
            get_mlx_executor().submit(self.prefix_cache.release, seq.request.request_id)

    def _empty_cache_when_idle(self) -> None:
        if not self._active and not self._incoming:
            torch.mps.empty_cache()

    def _advance(self, seq: _Sequence) -> RequestOutput | None:
        if seq.cache is None:
            self._admit(seq)
        if seq.position < seq.prefill_end:
            self._prefill_chunk(seq)
            return None
        return self._decode(seq)

    def _admit(self, seq: _Sequence) -> None:
        request = seq.request
        tokens = request.prompt_token_ids
        restored, cached = None, 0
        prefix_cache = None if request.bypass_prefix_cache else self.prefix_cache
        if prefix_cache is not None:
            restored, cached = _on_mlx_thread(
                functools.partial(
                    prefix_cache.lookup,
                    request.request_id,
                    tokens,
                    seq.vision.cache_key_ranges if seq.vision else None,
                )
            )
        seq.cache = (
            self._layout.new_cache()
            if restored is None
            else import_cache_states(self.model, self._layout, restored, cached)
        )
        request.cached_tokens = cached
        seq.position = cached
        seq.prefill_end = len(tokens) - 1
        if prefix_cache is None or not prefix_cache.snapshots_needed:
            return
        seq.snapshots = {}
        branch = max(
            (
                Scheduler._common_prefix_len(tokens, stored)
                for stored in self._recent_stores
            ),
            default=0,
        )
        request.junction_end = junction_end(
            request, branch, prefix_cache.block_size, Scheduler._JUNCTION_MIN_TOKENS
        )
        gen_start = request.generation_prompt_start
        if gen_start <= 0 or gen_start == seq.prefill_end:
            seq.end_tail = True
        elif cached < gen_start < seq.prefill_end:
            seq.tail_at = gen_start
        seq.system_at = next(
            (
                end
                for end in (request.system_prefix_end, request.junction_end)
                if cached < end < seq.prefill_end
            ),
            None,
        )

    def _forward(self, seq: _Sequence, ids: list[int]) -> torch.Tensor:
        start = seq.position
        output = self.model(
            input_ids=torch.tensor([ids], device=self.model.device),
            cache=seq.cache,
            use_cache=True,
            logits_to_keep=1,
            **self._image_inputs(seq, start, start + len(ids)),
        )
        seq.position += len(ids)
        return output.logits[0, -1]

    def _image_inputs(self, seq: _Sequence, start: int, end: int) -> dict[str, Any]:
        vision = seq.vision
        if vision is None:
            return {}
        inputs = {}
        if vision.rope_positions is not None:
            positions, offset = vision.rope_positions
            text = torch.arange(start, end).view(1, 1, -1)
            rope = (
                positions[..., start:end]
                if start < positions.shape[-1]
                else (text + offset).expand(3, 1, -1)
            )
            inputs["position_ids"] = torch.cat([text, rope]).to(self.model.device)
        features = []
        for index, (image_start, image_end) in enumerate(vision.image_spans):
            if image_end <= start or end <= image_start:
                continue
            if index not in seq.image_features:
                seq.image_features[index] = self._encode_image(vision.images[index])
            first = max(start, image_start) - image_start
            features.append(seq.image_features[index][first : end - image_start])
            if image_end <= end:
                del seq.image_features[index]
        if features:
            inputs["mm_token_type_ids"] = vision.token_types[:, :end].to(
                self.model.device
            )
            inputs["mm_encoder_outputs"] = {
                "image": transformers.modeling_outputs.BaseModelOutputWithPooling(
                    pooler_output=tuple(features)
                )
            }
        return inputs

    def _encode_image(self, image: Image.Image) -> torch.Tensor:
        pixels = self._image_processor(images=[image], return_tensors="pt")
        accepted = inspect.signature(self.model.get_image_features).parameters
        inputs = {
            name: tensor.to(self.model.device)
            for name, tensor in pixels.items()
            if name in accepted
        }
        return self.model.get_image_features(**inputs).pooler_output[0]

    def _prefill_chunk(self, seq: _Sequence) -> None:
        start = seq.position
        size = min(self._step_size, seq.prefill_end - start)
        if seq.snapshots is not None:
            size = clamp_prefill_chunk_to_boundary(
                size, cache_tokens=start, block_size=self.prefix_cache.block_size
            )
            for stop in (seq.system_at, seq.tail_at):
                if stop is not None and start < stop:
                    size = min(size, stop - start)
        end = start + size
        if self._bidirectional_images and seq.vision is not None:
            end = seq.vision.chunk_end_outside_images(start, end)
        self._forward(seq, seq.request.prompt_token_ids[start:end])
        if seq.snapshots is not None and (
            seq.position % self.prefix_cache.block_size == 0
            or seq.position in (seq.tail_at, seq.system_at)
            or (seq.end_tail and seq.position == seq.prefill_end)
        ):
            self._snapshot(seq)

    def _snapshot(self, seq: _Sequence) -> None:
        request = seq.request
        if request.skip_cache_store or seq.position in seq.snapshots:
            return
        try:
            host = export_cache_states(
                seq.cache, self._layout, seq.position, include_kv=False
            )
            seq.snapshots[seq.position] = get_mlx_executor().submit(
                self.prefix_cache.save_snapshot, request.request_id, seq.position, host
            )
        except (RuntimeError, ValueError) as e:
            logger.warning(
                "Prefix cache snapshot for %s failed: %s", request.request_id, e
            )
            request.skip_cache_store = True

    def _decode(self, seq: _Sequence) -> RequestOutput:
        request = seq.request
        fed = request.prompt_token_ids[-1] if seq.next_token is None else seq.next_token
        logits = self._forward(seq, [fed])
        if (
            seq.next_token is not None
            and seq.snapshots is not None
            and seq.position % self.prefix_cache.block_size == 0
        ):
            self._snapshot(seq)
        window = max(request.sampling_params.repetition_context_size or 0, 20)
        token = _sample(
            logits,
            request.sampling_params,
            (request.prompt_token_ids[-window:] + seq.sampled[-window:])[-window:],
            seq.sampled,
            seq.generator,
        )
        seq.sampled.append(token)
        seq.next_token = token
        return self._emit(seq, token)

    def _emit(self, seq: _Sequence, token: int) -> RequestOutput:
        request = seq.request
        params = request.sampling_params
        appended_before = request.num_output_tokens
        stop_ids = set(params.stop_token_ids or ())
        if not params.ignore_eos:
            stop_ids |= self._stop_ids
        is_stop = token in stop_ids
        text = ""
        if seq.parser is not None and not is_stop:
            result = seq.parser.process_token(token)
            text = result.stream_text
            request.output_text += result.visible_text
            parser_stop = result.is_stop and not params.ignore_eos
            is_stop = parser_stop
            record = (
                result.record_token
                if result.record_token is not None
                else not parser_stop
            )
            if record or (result.is_stop and params.ignore_eos):
                request.append_output_token(token)
        elif not is_stop:
            request.append_output_token(token)
            seq.detokenizer.add_token(token)
            text = seq.detokenizer.last_segment
        closed = seq.think is not None and not is_stop and seq.think.advance(token)
        if closed:
            seq.answer_start = (
                len(request.output_text)
                if seq.parser is not None
                else len(request.output_token_ids)
            )
        in_reasoning = closed or (seq.think is not None and seq.think.in_thinking)
        if params.stop and not in_reasoning:
            text = self._match_stop(seq, text)
            is_stop = is_stop or seq.stopped_on_text
        elif in_reasoning:
            text, seq.held_text = seq.held_text + text, ""
        finish_reason = None
        if is_stop:
            finish_reason = "stop"
        elif len(seq.sampled) >= params.max_tokens:
            finish_reason = "length"
        if request.needs_think_prefix and not request.think_prefix_sent:
            text = self._think_prefix + text
            if seq.parser is not None:
                request.output_text = self._think_prefix + request.output_text
            request.think_prefix_sent = True
        generated_at = (
            time.perf_counter() if request.num_output_tokens > appended_before else None
        )
        output = RequestOutput(
            request_id=request.request_id,
            new_token_ids=[] if is_stop else [token],
            new_text=text,
            prompt_tokens=request.num_prompt_tokens,
            completion_tokens=request.num_output_tokens,
            generated_at=generated_at,
            generated_until=generated_at,
            cached_tokens=request.cached_tokens,
        )
        if finish_reason is not None:
            self._finalize_output(seq, output, finish_reason)
        return output

    def _match_stop(self, seq: _Sequence, text: str) -> str:
        buffer = seq.held_text + text
        found = [
            pos
            for stop in seq.request.sampling_params.stop
            if stop and (pos := buffer.find(stop)) >= 0
        ]
        if found:
            seq.held_text = ""
            seq.stopped_on_text = True
            return buffer[: min(found)]
        keep = max(
            (
                size
                for stop in seq.request.sampling_params.stop
                for size in range(min(len(stop) - 1, len(buffer)), 0, -1)
                if buffer.endswith(stop[:size])
            ),
            default=0,
        )
        seq.held_text = buffer[len(buffer) - keep :] if keep else ""
        return buffer[: len(buffer) - keep]

    def _finalize_output(
        self, seq: _Sequence, output: RequestOutput, finish_reason: str
    ) -> None:
        request = seq.request
        output.finished = True
        output.finish_reason = finish_reason
        streamed_stop = seq.stopped_on_text
        if seq.parser is not None:
            notify = getattr(seq.parser, "notify_finish_reason", None)
            if callable(notify):
                notify(finish_reason)
            final = seq.parser.finalize()
            tail = "" if streamed_stop else final.stream_text
            seq.answer_start += len(final.output_text_prefix)
            request.output_text = final.output_text_prefix + request.output_text
            if not streamed_stop:
                request.output_text += final.visible_text
                output.tool_calls = final.tool_calls or None
                if final.finish_reason and finish_reason != "length":
                    output.finish_reason = final.finish_reason
                elif (
                    final.tool_call_failed and finish_reason == "stop" and request.tools
                ):
                    output.finish_reason = "tool_calls"
        else:
            seq.detokenizer.finalize()
            tail = "" if streamed_stop else seq.detokenizer.last_segment
            request.output_text = self._tokenizer.decode(request.output_token_ids)
        if request.sampling_params.stop and not (seq.think and seq.think.in_thinking):
            tail = self._match_stop(seq, tail)
        output.new_text += tail if seq.stopped_on_text else tail + seq.held_text
        if seq.stopped_on_text and not streamed_stop:
            output.finish_reason = "stop"
            output.new_token_ids = []
            output.tool_calls = None
        if seq.stopped_on_text:
            answer_start = seq.answer_start
            if seq.parser is None:
                answer_start = len(
                    self._tokenizer.decode(request.output_token_ids[:answer_start])
                )
            cuts = [
                pos
                for stop in request.sampling_params.stop
                if stop and (pos := request.output_text.find(stop, answer_start)) >= 0
            ]
            request.output_text = request.output_text[: min(cuts, default=None)]
        output.output_text = request.output_text
        output.output_token_ids = list(request.output_token_ids)
        output.completion_tokens = request.num_output_tokens

    def _finish(self, seq: _Sequence) -> None:
        request = seq.request
        if self.prefix_cache is None:
            seq.cache = None
        elif request.skip_cache_store:
            self._release(seq)
        else:
            try:
                self._store(seq)
            except (RuntimeError, ValueError) as e:
                logger.warning(
                    "Prefix cache store for %s failed: %s", request.request_id, e
                )
                self._release(seq)
        self._empty_cache_when_idle()

    def _store(self, seq: _Sequence) -> None:
        request = seq.request
        cacheable = list(request.prompt_token_ids)
        if _output_tokens_cacheable(request):
            cacheable += request.output_token_ids
        if seq.snapshots is None:
            tokens, terminal, shared_tokens = cacheable[: seq.position], None, []
        else:
            if (
                len(cacheable) == seq.position
                and seq.position % self.prefix_cache.block_size == 0
            ):
                self._snapshot(seq)
            terminal = select_boundary_terminal(
                seq.snapshots,
                len(cacheable),
                self.prefix_cache.block_size,
                stop_at=(
                    0
                    if request.generation_prompt_persists
                    else request.generation_prompt_start
                ),
                shared_ends={request.system_prefix_end, request.junction_end},
                system_tail=False,
            )
            if terminal is None:
                self._release(seq)
                return
            tokens = cacheable[: terminal[0]]
            shared_end = next(
                (
                    end
                    for end in (request.system_prefix_end, request.junction_end)
                    if end > 0 and end in seq.snapshots
                ),
                0,
            )
            displaced_end = displaced_prompt_tail_end(
                request,
                len(tokens),
                self.prefix_cache.block_size,
                seq.snapshots,
                min_tokens=Scheduler._JUNCTION_MIN_TOKENS,
            )
            if displaced_end > 0 and displaced_end != shared_end:
                digest = displaced_prompt_tail_digest(
                    request.prompt_token_ids[:displaced_end],
                    extra_key_ranges=(
                        seq.vision.cache_key_ranges if seq.vision else None
                    ),
                )
                if shared_end <= 0 and self._displaced_prompt_tails.contains(digest):
                    self._displaced_prompt_tails.consume(digest)
                    shared_end = displaced_end
                else:
                    self._displaced_prompt_tails.record(digest)
            shared_tokens = request.prompt_token_ids[:shared_end]
        full = export_cache_states(seq.cache, self._layout, seq.position)
        seq.cache = None
        self._recent_stores.append(tokens)
        future = get_mlx_executor().submit(
            self.prefix_cache.store,
            request.request_id,
            tokens,
            full,
            seq.snapshots,
            terminal,
            shared_tokens,
            seq.vision.cache_key_ranges if seq.vision else None,
        )
        future.add_done_callback(
            functools.partial(_log_store_failure, request.request_id)
        )

    def close(self) -> None:
        self.fail_all()
        self.model = None


class _SchedulerView:
    def __init__(self, runner: _TorchRunner) -> None:
        self._runner = runner

    def has_requests(self) -> bool:
        return self._runner.has_work()

    @property
    def paged_ssd_cache_manager(self) -> PagedSSDCacheManager | None:
        prefix_cache = self._runner.prefix_cache
        return prefix_cache.ssd if prefix_cache is not None else None

    def get_active_hot_cache_block_hashes(self) -> set[bytes]:
        prefix_cache = self._runner.prefix_cache
        if prefix_cache is None:
            return set()
        return prefix_cache.active_block_hashes(self._runner.request_ids())

    @property
    def config(self) -> SchedulerConfig | None:
        prefix_cache = self._runner.prefix_cache
        return prefix_cache.config if prefix_cache is not None else None

    def get_ssd_cache_stats(self) -> dict[str, int]:
        prefix_cache = self._runner.prefix_cache
        if prefix_cache is None:
            return {}
        return {
            "block_size": prefix_cache.block_size,
            "indexed_blocks": prefix_cache.paged.cold_block_count,
        }


class TransformersEngineCore(EngineCore):
    """EngineCore that runs requests on a Transformers model instead of the
    MLX scheduler.

    Output collectors, streaming, finish bookkeeping and orphan reaping are
    EngineCore's. Requests take turns on the PyTorch thread, one prefill chunk
    or one decode token per step.
    """

    def __init__(self, runner: _TorchRunner, config: EngineConfig) -> None:
        self.config = config
        self.runner = runner
        self.scheduler_view = _SchedulerView(runner)
        self._engine_id = str(uuid.uuid4())
        self._owns_model = False
        self._closed = False
        self._output_collectors: dict[str, RequestOutputCollector] = {}
        self._stream_states: dict[str, object] = {}
        self._finished_events: dict[str, asyncio.Event] = {}
        self._finished_at: dict[str, float] = {}
        self._last_reap = 0.0
        self._running = False
        self._task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake_event: asyncio.Event | None = None
        self._start_time: float | None = None
        self._steps_executed = 0

    async def _engine_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while self._running:
            now = time.monotonic()
            if now - self._last_reap >= 1.0:
                self._last_reap = now
                self._reap_orphaned_collectors(now)
            if not self.runner.has_work():
                await self._wait_for_work()
                continue
            try:
                outputs = await loop.run_in_executor(
                    get_torch_executor(), self.runner.step
                )
            except Exception as e:
                logger.exception("Transformers engine step failed")
                failed = await loop.run_in_executor(
                    get_torch_executor(), self.runner.fail_all
                )
                outputs = [
                    RequestOutput(
                        request_id=request_id,
                        finished=True,
                        finish_reason="error",
                        error=str(e),
                    )
                    for request_id in failed
                ]
            self._steps_executed += 1
            for output in outputs:
                collector = self._output_collectors.get(output.request_id)
                if collector is not None:
                    collector.put(output)
                if output.finished:
                    self._mark_request_finished(output.request_id)
            await asyncio.sleep(0)

    async def _wait_for_work(self) -> None:
        self._wake_event.clear()
        if self.runner.has_work():
            return
        with suppress(TimeoutError):
            await asyncio.wait_for(
                self._wake_event.wait(), timeout=self.config.step_interval
            )

    async def add_request(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        *,
        tools: list[dict[str, Any]] | None = None,
        skip_cache_store: bool = False,
        bypass_prefix_cache: bool = False,
        preserve_reasoning: bool = False,
        generation_prompt_text: str | None = None,
        generation_prompt_persists: bool = False,
        system_prefix_ids: list[int] | None = None,
        **_engine_core_only: object,
    ) -> str:
        """Queue a request; returns its id."""
        request_id = request_id or str(uuid.uuid4())
        request = Request(
            request_id=request_id,
            prompt=prompt,
            sampling_params=sampling_params or SamplingParams(),
            tools=tools,
            skip_cache_store=skip_cache_store,
            bypass_prefix_cache=bypass_prefix_cache,
            preserve_reasoning=preserve_reasoning,
            generation_prompt_text=generation_prompt_text,
            generation_prompt_persists=bool(generation_prompt_persists),
            system_prefix_ids=system_prefix_ids,
        )
        self._output_collectors[request_id] = RequestOutputCollector(aggregate=True)
        self._finished_events[request_id] = asyncio.Event()
        try:
            await asyncio.get_running_loop().run_in_executor(
                get_torch_executor(), self.runner.add, request
            )
        except BaseException:
            self._cleanup_request(request_id)
            raise
        self._wake_engine_loop()
        return request_id

    async def abort_request(
        self,
        request_id: str,
        *,
        reason: str | None = None,
        error_code: str | None = None,
    ) -> bool:
        """Abort one request; its state is dropped before the next step."""
        self.runner.abort(request_id)
        collector = self._output_collectors.get(request_id)
        if collector is not None:
            collector.put(
                RequestOutput(
                    request_id=request_id,
                    finished=True,
                    finish_reason="abort" if reason is None else "error",
                    new_text="" if reason is None else f"\n\n[Error: {reason}]",
                    error="Request aborted" if reason is None else reason,
                    error_code=error_code,
                )
            )
        self._mark_request_finished(request_id)
        self._wake_engine_loop()
        return True

    async def abort_all_requests(
        self,
        *,
        reason: str | None = None,
        error_code: str | None = None,
    ) -> int:
        """Abort every unfinished request, by default for memory pressure."""
        message = reason or "Request aborted: process memory limit exceeded"
        request_ids = [
            request_id
            for request_id in self._output_collectors
            if request_id not in self._finished_at
        ]
        for request_id in request_ids:
            self.runner.abort(request_id)
            self._output_collectors[request_id].put(
                RequestOutput(
                    request_id=request_id,
                    finished=True,
                    finish_reason="error",
                    new_text=f"\n\n[Error: {message}]",
                    error=message,
                    error_code=error_code
                    or (None if reason else "prefill_memory_aborted"),
                )
            )
            self._mark_request_finished(request_id)
        self._wake_engine_loop()
        return len(request_ids)

    def get_stats(self) -> dict[str, Any]:
        """Engine loop statistics."""
        return {
            "running": self._running,
            "uptime_seconds": time.time() - self._start_time if self._start_time else 0,
            "steps_executed": self._steps_executed,
            "active_requests": len(self._output_collectors),
            "stream_interval": self.config.stream_interval,
        }

    def get_cache_stats(self) -> PrefixCacheStats | None:
        """Prefix cache statistics, or None without a prefix cache."""
        prefix_cache = self.runner.prefix_cache
        return prefix_cache.blocks.get_stats() if prefix_cache is not None else None

    def close(self) -> None:
        """Drop all requests, wait for pending cache stores and close the cache."""
        if self._closed:
            return
        prefix_cache = self.runner.prefix_cache
        get_torch_executor().submit(self.runner.close).result()
        if prefix_cache is not None:
            _on_mlx_thread(prefix_cache.close)
        for collector in self._output_collectors.values():
            collector.clear()
        self._output_collectors.clear()
        self._stream_states.clear()
        self._finished_events.clear()
        self._finished_at.clear()
        self._closed = True


class _AsyncTransformersCore(AsyncEngineCore):
    def __init__(self, core: TransformersEngineCore) -> None:
        self.engine = core


class TransformersLLMEngine(BatchedEngine):
    """Text generation for a Hugging Face checkpoint on PyTorch MPS.

    Chat templates, prompt tokenization and the request API are BatchedEngine's.
    A checkpoint Transformers loads as image-text-to-text also reads images,
    through its own processor; video and audio are refused. The prefix cache
    stores blocks under ``<model path>:transformers`` with the same block size
    and boundary rules as the MLX engines, keyed by image content from each
    image's first placeholder token.
    """

    _processor: ProcessorMixin | None = None

    @property
    def accepts_image_input(self) -> bool:
        """Image content parts reach the engine for a vision checkpoint."""
        return self._processor is not None

    @property
    def supports_logprobs(self) -> bool:
        return False

    @property
    def grammar_compiler(self) -> None:
        """Structured output is not supported."""
        return None

    @property
    def scheduler(self) -> _SchedulerView | None:
        """Request and prefix-cache state for the engine pool and the process
        memory enforcer."""
        if self._engine is None:
            return None
        return self._engine.engine.scheduler_view

    async def preflight_chat(
        self, messages: list[dict[str, Any]], *args: object, **kwargs: object
    ) -> None:
        """Refuse video and audio parts before a response starts.

        No prefill memory estimate exists for PyTorch models.
        """
        for message in messages:
            content = message.get("content")
            for part in content if isinstance(content, list) else ():
                if part.get("type") in _VIDEO_AND_AUDIO_PARTS:
                    raise InvalidRequestError(
                        "The Transformers engine takes text and image input, "
                        f"not {part['type']!r} content",
                        field="messages",
                    )

    async def preflight_completion(self, *args: object, **kwargs: object) -> None:
        """No prefill memory estimate exists for PyTorch models."""

    def _preprocess_messages(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        return [_with_image_slots(m) for m in super()._preprocess_messages(messages)]

    async def chat(
        self, messages: list[dict[str, Any]], **kwargs: object
    ) -> GenerationOutput:
        """Chat completion; images go through the checkpoint's processor."""
        await self._prepare_image_prompt(messages, kwargs)
        return await super().chat(messages, **kwargs)

    async def stream_chat(
        self, messages: list[dict[str, Any]], **kwargs: object
    ) -> AsyncIterator[GenerationOutput]:
        """Streaming chat completion; images go through the checkpoint's processor."""
        await self._prepare_image_prompt(messages, kwargs)
        async for output in super().stream_chat(messages, **kwargs):
            yield output

    async def _prepare_image_prompt(
        self, messages: list[dict[str, Any]], kwargs: dict[str, object]
    ) -> None:
        if not self._loaded:
            await self.start()
        if self._processor is None:
            return
        prepared = await asyncio.to_thread(self._image_prompt, messages, kwargs)
        if prepared is not None:
            kwargs["_prepared_prompt"] = prepared

    def _image_prompt(
        self, messages: list[dict[str, Any]], kwargs: dict[str, object]
    ) -> tuple[str, _ImagePrompt] | None:
        _, images, _ = extract_images_from_messages(messages)
        if not images:
            return None
        tools = kwargs.get("tools")
        text = self._apply_chat_template(
            self._preprocess_messages(messages),
            convert_tools_for_template(tools) if tools else None,
            chat_template_kwargs=kwargs.get("chat_template_kwargs"),
            is_partial=kwargs.get("is_partial"),
        )
        batch = self._processor(text=[text], images=images, return_tensors="pt")
        return text, _ImagePrompt(batch, images, self._model)

    async def start(self) -> None:
        """Load the tokenizer and model, check the prefix cache, start the core."""
        if self._loaded:
            return
        config = self._scheduler_config or SchedulerConfig()
        checkpoint_config = load_config(Path(self._model_name))
        self._tokenizer = await asyncio.to_thread(
            load_tokenizer,
            Path(self._model_name),
            get_tokenizer_config(self._model_name, self._trust_remote_code),
            eos_token_ids=checkpoint_config.get("eos_token_id"),
        )
        if is_mimo_tool_template(getattr(self._tokenizer, "chat_template", None)):
            repair_tool_parser(self._tokenizer)
        if checkpoint_config.get("model_type") in MUSE_GLIMMER_MODEL_TYPES:
            # mlx-lm: its Muse parser also reads calls quoted in notes and answers.
            self._tokenizer._tool_call_start = None
        self._prefix_tokens = prefix_token_cache_for(self._tokenizer)
        auto_class = AutoModelForCausalLM
        if (
            checkpoint_config.get("model_type") in _IMAGE_MODEL_TYPES
            and checkpoint_config.get("vision_config")
        ):
            hf_config = await asyncio.to_thread(
                AutoConfig.from_pretrained,
                self._model_name,
                trust_remote_code=self._trust_remote_code,
            )
            _patch_video_processor_bug()
            self._processor = await asyncio.to_thread(
                PROCESSOR_MAPPING[type(hf_config)].from_pretrained,
                self._model_name,
                trust_remote_code=self._trust_remote_code,
            )
            auto_class = AutoModelForImageTextToText
        loop = asyncio.get_running_loop()
        self._model = await loop.run_in_executor(
            get_torch_executor(),
            _load_on_mps,
            auto_class,
            self._model_name,
            self._trust_remote_code,
        )
        try:
            runner = await loop.run_in_executor(
                get_torch_executor(), self._build_runner, config
            )
        except BaseException:
            await self._release_model()
            raise
        core = TransformersEngineCore(
            runner,
            EngineConfig(
                model_name=self._model_name,
                scheduler_config=config,
                stream_interval=self._stream_interval,
            ),
        )
        self._engine = _AsyncTransformersCore(core)
        await core.start()
        self._loaded = True
        logger.info(
            "Transformers engine loaded %s (%s, block size %s)",
            self._model_name,
            self._model.dtype,
            runner.prefix_cache.block_size if runner.prefix_cache else "no cache",
        )

    def _build_runner(self, config: SchedulerConfig) -> _TorchRunner:
        model = self._model
        if config.paged_ssd_cache_dir:
            layout = describe_cache_layout(model)
            mismatch = verify_cache_round_trip(
                model, layout, on_mlx_thread=_on_mlx_thread
            )
            if mismatch is not None:
                raise ValueError(
                    f"{model.config.model_type}: the prefix cache does not restore "
                    f"this model exactly ({mismatch})"
                )
        else:
            layout = CacheLayout((), empty_cache_factory(model))
        runner = _TorchRunner(
            model,
            self._tokenizer,
            layout,
            config,
            config.model_name or self._model_name,
            self._model_name,
            self._processor,
        )
        if config.paged_ssd_cache_dir:
            runner.prefix_cache = _on_mlx_thread(
                functools.partial(
                    _PrefixCache,
                    model,
                    layout,
                    config,
                    self._model_name + _MODEL_NAME_SUFFIX,
                    paged_cache_block_size(
                        layout.make_cache(),
                        config.paged_cache_block_size,
                        config.prefill_step_size,
                    ),
                )
            )
        return runner

    async def _release_model(self) -> None:
        self._model = None
        await asyncio.get_running_loop().run_in_executor(
            get_torch_executor(),
            lambda: (gc.collect(), torch.mps.empty_cache(), record_mps_memory()),
        )

    async def stop(self) -> None:
        """Stop the core, close the prefix cache and free the model."""
        engine = self._engine
        if engine is not None:
            await engine.stop()
            await asyncio.to_thread(engine.engine.close)
        self._engine = None
        self._tokenizer = None
        self._prefix_tokens = None
        self._processor = None
        await self._release_model()
        self._loaded = False
        logger.info("Transformers engine stopped: %s", self._model_name)
