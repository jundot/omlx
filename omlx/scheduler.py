# SPDX-License-Identifier: Apache-2.0
"""
Scheduler for oMLX continuous batching.

This module provides a Scheduler class that manages request scheduling
using mlx-lm's BatchGenerator for efficient continuous batching.

The scheduler follows vLLM's design with:
- Waiting queue for pending requests
- Running set for active requests
- Continuous batching via BatchGenerator
"""

import concurrent.futures
import copy
import gc
import importlib
import inspect
import logging
import sys
import threading
import time
import weakref
from array import array
from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable, Collection, Container
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple, Optional

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.generate import (
    BatchGenerator,
    GenerationBatch,
    PromptProcessingBatch,
    StopSequences,
)
from mlx_lm.models.cache import (
    ArraysCache as _MLXArraysCache,
)
from mlx_lm.models.cache import (
    BatchKVCache as _MLXBatchKVCache,
)
from mlx_lm.models.cache import (
    KVCache as _MLXKVCache,
)
from mlx_lm.models.cache import (
    RotatingKVCache as _MLXRotatingKVCache,
)
from mlx_lm.models.cache import (
    make_prompt_cache,
)
from mlx_lm.sample_utils import make_logits_processors
from mlx_lm.tokenizer_utils import _byte_decoder
from mlx_vlm.models import cache as _vlm_cache

from .affine4 import Affine4KVCache
from .api.thinking import final_turn_start
from .cache.deepseek_v41_delta import CACHE_CLASS as V41_CACHE_CLASS
from .cache.deepseek_v41_delta import compact_snapshot as compact_deepseek_v41_snapshot
from .cache.deepseek_v41_delta import is_delta as is_deepseek_v41_delta
from .cache.observability import BoundarySnapshotDiagnostics, CacheRateTracker
from .cache.paged_cache import PagedCacheManager, resolve_block_extra_keys
from .cache.pooling_delta import compact_pooling_cache_snapshot
from .cache.prefix_cache import (
    _RESTORE_POOL_FLUSH_BYTES,
    BlockAwarePrefixCache,
    cachelist_pm_member_plan,
)
from .custom_kernels import nax
from .decode_activity import get_decode_activity
from .exceptions import (
    InvalidRequestError,
    PrefillMemoryExceededError,
    describe_ceiling_binding,
    is_cache_corruption_error,
)
from .lora_adapters import AdapterError, AdapterSwitch
from .memory_monitor import _ane_prefill_transient_bytes, _prefill_scratch_requirements
from .model_settings import is_qwen4_exp_model_type
from .patches.inkling2 import INKLING2_MODEL_TYPES
from .patches.inkling2.kernels import (
    prefill_mask_elements as inkling2_prefill_mask_elements,
)
from .patches.mlx_lm_mtp import prompt_priming as _mtp_priming
from .patches.mlx_lm_mtp.batch_generator import _drafter_for as _block_drafter_for
from .patches.mlx_lm_mtp.batch_generator import (
    _advance_processors,
    _live_cache_arrays,
    _live_processors,
    interrupt_batch_timing,
)
from .patches.vlm_batch_kv_capacity import (
    _EARLY_GROWTH_MIN_BYTES,
    allow_early_kv_growth,
    apply_batch_kv_capacity_patch,
    grow_kv_capacity,
    join_growth_cells,
    take_early_kv_growth,
)
from .prefill.packed import (
    PackedRow,
    _is_vlm_adapter,
    install_packed_prefill,
    packed_contended_finish_only,
    packed_min_row_tokens,
    packed_prefill_family,
    run_packed_prefill,
)
from .prefill_boundaries import (
    clamp_prefill_chunk_to_boundary,
    should_emit_prefill_boundary,
    spread_throttled_chunk,
)
from .prefill_helper.adapter import Capture
from .prefill_helper.client import HelperError
from .prefill_helper.session import MIN_TOKENS, HelperPrefill, PrefillHelperSession
from .prefill_progress import get_prefill_tracker
from .prefill_transient_tracker import PrefillTransientTracker
from .request import (
    Request,
    RequestOutput,
    RequestStatus,
    SamplingParams,
    TokenLogprob,
)
from .speculative.processing_sampler import (
    MTPProcessingSampler,
    MTPProcessorContractError,
    supports_vlm_mtp_processing,
)
from .speculative.vlm_mtp import (
    VLMMTPDrafter,
    run_vlm_mtp_decode,
    vlm_mtp_positioned_sampling_available,
)
from .utils.fatal import (
    FATAL_TEARDOWN_TIMEOUT_S,
    fatal_exit,
    is_command_buffer_error,
)
from .utils.generation_config import load_generation_config_token_ids
from .utils.hardware import format_bytes, get_max_working_set_bytes
from .utils.metal_sync import (
    _default_generation_stream,
    _mx_buffer_access_lock,
    _sync_and_clear_cache,
    chunk_peak,
    clear_thread_streams,
    set_chunk_memory_limit,
    unreleased_graphics_bytes,
)
from .utils.proc_memory import (
    get_graphics_footprint,
    get_graphics_footprint_compressed,
    get_non_graphics_footprint,
    get_phys_footprint,
)
from .utils.sampling import (
    make_logit_bias_processor,
    make_no_repeat_ngram_processor,
    make_presence_penalty_processor,
    seed_request_stream,
    select_logprobs,
)
from .utils.sampling import make_sampler as omlx_make_sampler
from .utils.sampling import make_shared_sampler as omlx_make_shared_sampler
from .utils.tokenizer import create_streaming_detokenizer


def _token_bytes(detokenizer: Any, tokenizer: Any, token_id: int) -> bytes:
    """Return the bytes one token adds to the decoded text."""
    tokenmap = getattr(detokenizer, "tokenmap", None)
    if tokenmap is not None and 0 <= token_id < len(tokenmap):
        piece = tokenmap[token_id]
        if isinstance(piece, bytes):
            # SPM: byte-fallback tokens already hold their byte value.
            return piece.replace("\u2581".encode(), b" ")
        byte_decoder = _byte_decoder()
        return b"".join(
            bytes([byte_decoder[ch]]) if ch in byte_decoder else ch.encode()
            for ch in piece
        )
    return tokenizer.decode([token_id]).encode()


def _compact_boundary_snapshot_value(
    value: Any, token_count: int, block_size: int, stream: Any
) -> Any:
    """Compact an extracted in-memory boundary snapshot when available."""
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and value[0] == "__prefill_extracted__"
        and isinstance(value[1], list)
    ):
        with mx.stream(stream):
            compact_pooling_cache_snapshot(value[1], token_count, block_size)
            compact_deepseek_v41_snapshot(value[1], token_count, block_size)
            delta_arrays = []
            for layer in value[1]:
                if layer.get("class_name") == "DeepseekV41Cache" and (
                    is_deepseek_v41_delta(layer.get("state", ()))
                ):
                    delta_arrays.extend(layer["state"][i] for i in (2, 3))
                for sub_idx in layer.get("pooling_delta_ranges", {}):
                    pooled = layer["state"][int(sub_idx)][2]
                    if isinstance(pooled, mx.array):
                        delta_arrays.append(pooled)
            if delta_arrays:
                mx.eval(*delta_arrays)
    return value


def _contains_pooling_cache(snapshot_cache: list[Any]) -> bool:
    """Return whether a boundary snapshot contains a PoolingCache sub-cache."""
    for layer_cache in snapshot_cache:
        if type(layer_cache).__name__ != "CacheList":
            continue
        if any(
            type(sub_cache).__name__ == "PoolingCache"
            for sub_cache in getattr(layer_cache, "caches", ())
        ):
            return True
    return False


def _apply_suppress_token_ids(logits: Any, suppress_token_ids: tuple[int, ...]) -> Any:
    if suppress_token_ids:
        logits[..., list(suppress_token_ids)] = mx.array(float("-inf"))
    return logits


def _make_suppress_logits_processor(
    suppress_token_ids: set[int],
) -> Callable[[Any, Any], Any] | None:
    suppress_tuple = tuple(sorted(int(t) for t in suppress_token_ids))
    if not suppress_tuple:
        return None

    def _suppress_logits(tokens: Any, logits: Any) -> Any:
        return _apply_suppress_token_ids(logits, suppress_tuple)

    # Marker for _route_to_vlm_mtp: this model-level processor is the one
    # kind the vlm_mtp path reproduces on its own (folded into the sampler
    # via _make_suppressing_sampler), so it must not block routing.
    _suppress_logits._omlx_suppress_processor = True  # type: ignore[attr-defined]

    return _suppress_logits


def _masks_suppress_tokens(model: Any) -> bool:
    if not _is_vlm_adapter(model):
        return False
    verifies_without_adapter = hasattr(model._language_model, "mtp_verify_rows")
    return not verifies_without_adapter


def _make_suppressing_sampler(
    sampler: Callable[[Any], Any],
    suppress_token_ids: set[int],
) -> Callable[[Any], Any]:
    suppress_tuple = tuple(sorted(int(t) for t in suppress_token_ids))
    if not suppress_tuple:
        return sampler

    def _sample(logits: Any) -> Any:
        return sampler(_apply_suppress_token_ids(logits, suppress_tuple))

    return _sample


@dataclass
class _PreflightRejection:
    """Typed return for ``_preflight_memory_check`` / its token-count
    helper. Carries the human-readable diagnostic plus the numeric
    estimated / limit bytes so callers can populate
    ``PrefillMemoryExceededError`` without parsing the string.

    Same shim as ``preflight_or_raise`` (restored on main after the
    upstream merge dropped it); the typed shape is what
    ``tests/test_scheduler_prefill_memory_guard.py`` asserts against,
    and what PR #1452 carries upstream.
    """

    message: str
    estimated_bytes: int
    limit_bytes: int


_JOIN_WAIT = _PreflightRejection("waiting for batch KV headroom", 0, 0)


@dataclass
class _AdmissionEstimate:
    """Single deterministic admission estimate shared by every preflight
    path: ``current + kv_exact + transient`` is compared against both the
    dynamic hard limit and the prefill safety cap. ``kv_exact`` is the
    exact-shape resident KV (full + window-capped rotating + fixed state),
    ``transient`` the floor-chunk charge including the session's observed
    max chunk transient."""

    kv_exact: int
    transient: int
    floor_chunk: int
    kv_len: int
    estimated: int


@dataclass
class _VLMMTPDecodeState:
    """Per-request state for vlm_mtp decode that bypasses BatchGenerator.

    The wrapper generator yields plain Python ints (single-request mode).
    Scheduler iterates it one token per ``step()`` and feeds each token
    into ``_process_batch_responses`` via a synthesized ``_VLMMTPResponse``.
    """

    generator: Any  # Generator[int, None, None] from run_vlm_mtp_decode
    request: Request
    prompt_cache: list[Any]
    sampler: Callable[[Any], Any]
    state_machine: Any
    max_tokens: int
    # Plain stop-token set (EOS + request-specific) for direct membership
    # check; mlx-lm's StopSequences doesn't expose a "did the last
    # token finish" helper, so we keep a copy.
    stop_token_ids: set[int] = field(default_factory=set)
    emitted: int = 0
    finished: bool = False


@dataclass
class _VLMMTPResponse:
    """BatchGenerator.Response shim emitted by the vlm_mtp decode loop.

    Same field surface used by ``_process_batch_responses``: ``uid``,
    ``token``, ``finish_reason``, ``logprobs``, and an optional
    ``prompt_cache`` returned on the terminal yield so paged-cache reuse
    keeps working.
    """

    uid: int
    token: int
    finish_reason: Optional[str] = None
    logprobs: Any = None
    prompt_cache: Any = None
    error: str | None = None


class _ThinkTracker:
    """Follows the leading think block of a generated token stream (#3943).

    Only the block the prompt opened, or one that opens the output, is
    reasoning. After it closes, or when the output starts with anything
    else, later think markers are answer text.
    """

    def __init__(self, start: tuple[int, ...], end: tuple[int, ...], in_thinking: bool):
        self.start = start
        self.end = end
        self.in_thinking = in_thinking
        self.done = False
        self._recent: list[int] = []

    def __copy__(self) -> "_ThinkTracker":
        clone = _ThinkTracker(self.start, self.end, self.in_thinking)
        clone.done = self.done
        clone._recent = list(self._recent)
        return clone

    def advance(self, token: int) -> bool:
        """Consume one token. Returns True on the token that closes the block."""
        if self.done:
            return False
        recent = self._recent
        recent.append(int(token))
        if self.in_thinking:
            del recent[: -len(self.end)]
            if tuple(recent) == self.end:
                self.in_thinking = False
                self.done = True
                return True
        elif tuple(recent) != self.start[: len(recent)]:
            self.done = True
        elif len(recent) == len(self.start):
            self.in_thinking = True
            recent.clear()
        return False


class _ReasoningAwareStopSequences(StopSequences):
    """StopSequences whose stop strings skip the leading think block (#3943).

    EOS and ``stop_token_ids`` always match. Each matcher follows the block
    over its own tokens, so MTP draft copies stay exact.
    """

    def __init__(
        self, always: list[list[int]], strings: list[list[int]], think: _ThinkTracker
    ):
        super().__init__(always)
        self._strings = StopSequences(strings)
        self._think = think

    def matcher(self) -> "_ReasoningAwareMatcher":
        return _ReasoningAwareMatcher(self)


class _ReasoningAwareMatcher:
    """One row's position in a ``_ReasoningAwareStopSequences``."""

    def __init__(self, owner: _ReasoningAwareStopSequences):
        self._owner = owner
        self._always = StopSequences.Matcher(owner._root)
        self._strings = owner._strings.matcher()
        self._think = copy.copy(owner._think)

    def __copy__(self) -> "_ReasoningAwareMatcher":
        clone = object.__new__(_ReasoningAwareMatcher)
        clone._owner = self._owner
        clone._always = copy.copy(self._always)
        clone._strings = copy.copy(self._strings)
        clone._think = copy.copy(self._think)
        return clone

    def advance(self, token: int) -> bool:
        hit = self._always.advance(token)
        if self._think.advance(token):
            # A prefix matched before the block does not continue after it.
            self._strings = self._owner._strings.matcher()
            return hit
        if self._think.in_thinking:
            return hit
        return self._strings.advance(token) or hit


@dataclass
class _StopOutputState:
    """Request-local output held while it can still match a stop string."""

    strings: dict[tuple[int, ...], str]
    pending: deque[tuple[int, RequestOutput]] = field(default_factory=deque)
    # Set when the stop strings skip the leading think block (#3943). When
    # it closes, the answer start is recorded in each text the matcher reads.
    think: _ThinkTracker | None = None
    search_start: int = 0  # Streaming detokenizer text.
    visible_start: int = 0  # Parser visible text.
    answer_token_start: int = 0  # Output token ids.


def _safe_sync_stream(stream=None):
    """mx.synchronize(stream) that tolerates cross-thread calls.

    The per-engine stream is owned by the engine's executor thread. Teardown
    paths that run on the main thread (via EngineCore.close) hit "no Stream in
    current thread" RuntimeError. Swallow that specific case so cleanup can
    proceed; re-raise anything else so real GPU errors stay visible.
    """
    target = stream if stream is not None else _default_generation_stream
    try:
        mx.synchronize(target)
    except RuntimeError as e:
        if "no Stream" not in str(e):
            raise


def _collect_mx_arrays(value, out: list[mx.array]) -> None:
    if isinstance(value, mx.array):
        out.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_mx_arrays(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_mx_arrays(item, out)


def _eval_generation_batch_cache(batch_generator) -> int:
    generation_batch = getattr(batch_generator, "_generation_batch", None)
    prompt_cache = getattr(generation_batch, "prompt_cache", None)
    if not prompt_cache:
        return 0
    arrays: list[mx.array] = []
    for cache in prompt_cache:
        state = _live_cache_arrays(cache)
        if state is not None:
            _collect_mx_arrays(state, arrays)
    if arrays:
        mx.async_eval(*arrays)
    return len(arrays)


class _StoreCacheGate:
    """Non-blocking counter that bounds in-flight store-cache submissions.

    Tracks how many KV caches are alive in the post-completion store-cache
    pipeline. _cleanup_finished records each submission with note_submitted()
    and _drain_pending_async_removes clears it with note_done() after the
    deferred batch_generator.remove() releases the request cache references;
    neither blocks the generation step. Backpressure is applied at admission
    instead — _schedule_waiting declines to admit new prefills while
    in_flight >= cap (see has_capacity), so token generation never stalls
    waiting for an SSD write (#1496).

    cap still bounds the concurrent extracted-KV count, which is the OOM
    guard for the burst-finish RAM growth reported in #1383. It is adjusted
    at runtime from ProcessMemoryEnforcer so the pipeline shrinks under
    memory pressure on smaller systems.
    """

    def __init__(self, cap: int) -> None:
        self._cap = max(1, cap)
        self._in_flight = 0
        self._lock = threading.Lock()

    def note_submitted(self) -> None:
        """Record a store-cache job handed to the executor (never blocks)."""
        with self._lock:
            self._in_flight += 1

    def note_done(self) -> None:
        """Record a store-cache job finished (future done callback)."""
        with self._lock:
            if self._in_flight > 0:
                self._in_flight -= 1

    def set_cap(self, cap: int) -> None:
        with self._lock:
            self._cap = max(1, cap)

    @property
    def cap(self) -> int:
        with self._lock:
            return self._cap

    @property
    def in_flight(self) -> int:
        with self._lock:
            return self._in_flight

    @property
    def has_capacity(self) -> bool:
        """True when another submission would stay within cap.

        Read by _schedule_waiting to decide whether to admit a new prefill.
        """
        with self._lock:
            return self._in_flight < self._cap


# Import tiered cache components
try:
    from .cache.boundary_snapshot_store import BoundarySnapshotSSDStore
    from .cache.paged_ssd_cache import (
        PagedSSDCacheManager,
        numerics_revision_for_model,
    )
    from .memory_monitor import (
        MemoryMonitor,
        collect_kv_layer_specs,
        estimate_mistral_large5_kv_bytes_per_token,
        estimate_mla_kv_bytes_per_token,
        estimate_qwen4_exp_kv_bytes_per_token,
        make_prefill_memory_profile,
    )

    HAS_TIERED_CACHE = True
except ImportError:
    PagedSSDCacheManager = None
    numerics_revision_for_model = None
    BoundarySnapshotSSDStore = None
    MemoryMonitor = None
    collect_kv_layer_specs = None
    estimate_mistral_large5_kv_bytes_per_token = None
    estimate_mla_kv_bytes_per_token = None
    estimate_qwen4_exp_kv_bytes_per_token = None
    make_prefill_memory_profile = None
    HAS_TIERED_CACHE = False

# Import cache type handlers for hybrid cache support
try:
    from .cache.hybrid_cache import ModelCacheConfig
    from .cache.type_registry import CacheTypeRegistry

    HAS_CACHE_TYPE_HANDLERS = True
except ImportError:
    CacheTypeRegistry = None
    ModelCacheConfig = None
    HAS_CACHE_TYPE_HANDLERS = False

# Import protocol-specific output parser support
try:
    from .adapter.output_parser import (
        OutputParserFactory,
        OutputParserSession,
        detect_output_parser,
    )

    HAS_OUTPUT_PARSER = True
except ImportError:
    OutputParserFactory = None
    OutputParserSession = None
    detect_output_parser = None
    HAS_OUTPUT_PARSER = False

logger = logging.getLogger(__name__)


_MLX_ACTIVE_MEMORY_SAMPLE_STALE_S = 2.0


class _PrefillAbortedError(Exception):
    """Raised when prefill is interrupted by a pending abort."""

    def __init__(self, aborted_uids: list[int], processed_tokens: int):
        self.aborted_uids = aborted_uids
        self.processed_tokens = processed_tokens
        super().__init__(
            f"Prefill aborted for UIDs {aborted_uids} " f"at {processed_tokens} tokens"
        )


class _PackedPrefillError(Exception):
    """A packed prefill forward failed; every row's cache is suspect."""

    def __init__(self, error: Exception):
        self.error = error
        super().__init__(str(error))


@dataclass
class PrefillEvictionRequest:
    """Internal request for async LRU model eviction before prefill."""

    request_id: str
    model_id: str
    current_bytes: int
    target_cap_bytes: int
    predicted_transient_bytes: int
    requested_tokens: int
    reason: str
    stale_usage: bool = False


class _PrefillEvictionNeeded(Exception):
    """Raised inside scheduler.step() to pause and request async eviction."""

    def __init__(self, request: PrefillEvictionRequest):
        super().__init__(request.reason)
        self.request = request


class _PrefillYieldNeeded(Exception):
    pass


def _prefill_memory_error_output(
    request_id: str,
    message: str,
    *,
    estimated_bytes: int | None = None,
    limit_bytes: int | None = None,
) -> RequestOutput:
    metadata: dict[str, int | str] = {"request_id": request_id}
    if estimated_bytes is not None:
        metadata["estimated_bytes"] = estimated_bytes
    if limit_bytes is not None:
        metadata["limit_bytes"] = limit_bytes
    return RequestOutput(
        request_id=request_id,
        finished=True,
        finish_reason="error",
        error=message,
        error_code="prefill_memory_exceeded",
        error_metadata=metadata,
    )


def _prefill_memory_exception_output(
    request_id: str,
    exc: PrefillMemoryExceededError,
) -> RequestOutput:
    return _prefill_memory_error_output(
        request_id,
        str(exc),
        estimated_bytes=exc.estimated_bytes,
        limit_bytes=exc.limit_bytes,
    )


@dataclass
class _PrefillState:
    """Intermediate state for a request undergoing chunked prefill.

    When chunked_prefill=True, a long prefill is spread across multiple
    step() calls (one prefill_step_size chunk per step). This dataclass
    holds all the state needed to resume prefill between steps.
    """

    request: Any
    cache: list  # Accumulated prompt_cache (mutated in-place by each chunk)
    tokens_remaining: Any  # mx.array shape (1, N) — tokens not yet prefilled
    last_token: list  # tokens[-1:] — passed to batch_generator.insert()
    tokens_processed: int  # Cumulative count for boundary snapshot math
    base_size: int  # Prefix cache offset at prefill start (for alignment)
    emitted_boundaries: dict  # {request_id: int} — last emitted boundary count
    boundary_enabled: bool  # Whether boundary snapshots are active
    block_size: int  # Copied from config.paged_cache_block_size
    total_length: int  # len(original tokens) for completeness
    # Pre-built insert-time params (set by _schedule_waiting before enqueuing)
    sampler: Any = None
    sm: Any = None
    per_row_lps: Any = None
    # Tail snapshot plan, see _prefill_tail_plan and _prefill_system_stop.
    tail_at: int | None = None
    end_tail: bool = False
    system_at: int | None = None
    # Set while a prefill helper runs the first layers of this request.
    helper: HelperPrefill | None = None
    # The helper session that left this request to this Mac, to time it.
    alone: PrefillHelperSession | None = None


@dataclass
class _PrefillChunkPlan:
    """The next chunk of one resumable prefill, sized before the forward."""

    state: _PrefillState
    tokens: int
    requested_step: int
    gathered_core: bool
    qwen4_accounting: bool
    throttled: bool
    started: float
    # The prefill helper ran the first layers (the time is only this Mac's).
    helper: bool = False


@dataclass
class _InflightStoreInfo:
    tokens: list[int]
    extra_keys: tuple[Any, ...] | None = None
    extra_key_token_start: int | None = None
    extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None = None
    shared_prefix_len: int = 0  # Shared system-prefix tail the store also writes
    extra_tail_len: int = 0  # Generation-prompt tail the store also writes


class _CacheKeys(NamedTuple):
    extra_keys: tuple[Any, ...] | None
    extra_key_token_start: int | None
    extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None


@dataclass
class _KeptTurnCache:
    request_id: str
    tokens: list[int]
    keys: _CacheKeys
    layers: list[tuple[Any, dict[str, Any] | None]]
    nbytes: int
    expires_at: float


def _cache_keys(request: Request) -> _CacheKeys:
    return _CacheKeys(
        request.vlm_extra_keys_for_cache,
        request.vlm_extra_key_token_start_for_cache,
        request.vlm_extra_key_ranges_for_cache,
    )


@dataclass
class _CacheFreshnessWait:
    store_request_id: str
    future: concurrent.futures.Future
    common_prefix: int
    prompt_len: int
    deadline_s: float


@dataclass
class _SsdPrefetch:
    future: concurrent.futures.Future
    started_s: float
    blocks: int


# ---------------------------------------------------------------------------
# Monkey-patch GenerationBatch._step to feed grammar processors the token
# that was sampled from their bitmask.  In the pipelined _step(), logits
# processors fill the bitmask (constrain the NEXT token) but can't know which
# token was just drawn from it; only the step can, via self._next_tokens.
# The accept runs at the TOP of the following step, where _next_tokens is
# about to become the model input anyway — see _omlx_advance_grammar_rows.
# ---------------------------------------------------------------------------
# Authoritative per-uid row state for the generation batch.
#
# mlx-lm keeps ``samplers`` / ``logits_processors`` as positional lists that
# must stay aligned with ``uids``.  Heterogeneous continuous batching
# (extend/filter/split across prompt and generation batches) can leave stale
# or offset row slots behind; #1799 made the step crash-safe by normalising
# ``None`` slots, but a misaligned row silently runs the WRONG sampler and
# logits processors (e.g. a grammar/thinking-budget request decoding with no
# constraints at all).  The registry below records, at insert time, what each
# uid is supposed to run; the step chokepoint realigns the positional lists
# from it.  Bounded so a missing cleanup can never grow it unbounded.
class _RegisteredRow(NamedTuple):
    """What a uid is supposed to run, recorded at request insert."""

    sampler: Any
    logits_processors: list
    prompt_logits: list


_UID_ROW_REGISTRY_MAX = 4096
_QWEN4_WIDE_PREFILL_STEP = 8192
_MISTRAL5_WIDE_PREFILL_STEP = 8192
# Keyed by (id(model), uid): mlx-lm's BatchGenerator numbers uids per
# instance starting at 0, so two engines serving concurrently (or an engine
# reload) produce colliding uid sequences. The model object is the one
# identity both the insert sites and the step chokepoint can see.
_uid_row_registry: "OrderedDict[tuple[int, int], _RegisteredRow]" = OrderedDict()
# Engines run on separate executor threads and share this module-level
# registry; a plain OrderedDict is not safe under concurrent mutation.
_uid_row_registry_lock = threading.Lock()
# Drift corrections are worth one log line each, but a pathological batching
# pattern could correct on every merge; cap the WARNING rate and route the
# rest to DEBUG so the signal survives without flooding the logs.
_UID_ROW_DRIFT_WARNING_INTERVAL_S = 60.0
_uid_row_drift_last_warning = float("-inf")


def _register_uid_rows(model, uids, samplers, lps_rows, prompt_logits=None) -> None:
    """Record the sampler and logits processors each freshly-inserted uid must run.

    Each (model, uid) key is inserted exactly once per request, so plain
    insertion order is enough for the oldest-first backstop eviction.
    """
    with _uid_row_registry_lock:
        for uid, sampler, lps in zip(uids, samplers, lps_rows):
            _uid_row_registry[(id(model), uid)] = _RegisteredRow(
                sampler,
                list(lps or ()),
                [] if prompt_logits is None else [prompt_logits],
            )
        while len(_uid_row_registry) > _UID_ROW_REGISTRY_MAX:
            _uid_row_registry.popitem(last=False)


def _take_prompt_logits(model, uids) -> mx.array | None:
    # Invariant: a request takes its first step in a batch of its own.
    if len(uids) != 1:
        return None
    with _uid_row_registry_lock:
        row = _uid_row_registry.get((id(model), uids[0]))
    return row.prompt_logits.pop() if row and row.prompt_logits else None


def _unregister_uid_row(model, uid) -> None:
    """Drop a finished request's row so heavy processors are not pinned
    until FIFO eviction; the bounded size stays as the backstop."""
    with _uid_row_registry_lock:
        _uid_row_registry.pop((id(model), uid), None)


def _unregister_uid_rows_for_model(model) -> None:
    """Drop every registry row for a model (generator reset, recovery, shutdown).

    The recovery and reset paths clear the uid maps wholesale instead of
    finishing requests one by one; releasing by model covers them, and leaves
    nothing behind that a later engine load could match if ``id(model)`` were
    recycled.
    """
    model_id = id(model)
    with _uid_row_registry_lock:
        for key in [key for key in _uid_row_registry if key[0] == model_id]:
            del _uid_row_registry[key]


def _row_drifted(current_lps, expected_lps) -> bool:
    """True when a slot's processors genuinely differ from the registered row.

    Two distinct empty lists are equivalent — the #1799 normalisation mints
    fresh ``[]`` objects every step — so only differing content counts. The
    caller's identity check is the steady-state fast path; this only runs
    past it. mlx-lm stores each row as a tuple while the registry keeps a
    list, so compare contents rather than container types.
    """
    if not current_lps and not expected_lps:
        return False
    return tuple(current_lps) != tuple(expected_lps)


def _log_drift_correction(uids, slot_count) -> None:
    """Log a corrected drift: one WARNING per window, the rest at DEBUG."""
    global _uid_row_drift_last_warning
    now = time.monotonic()
    rate_limited = now - _uid_row_drift_last_warning < _UID_ROW_DRIFT_WARNING_INTERVAL_S
    if not rate_limited:
        _uid_row_drift_last_warning = now
    (logger.debug if rate_limited else logger.warning)(
        "Realigned generation-batch row state from the uid registry "
        f"(uids={list(uids)}, had {slot_count} processor slots); "
        "stale or offset slots would have run the wrong sampler/processors."
    )


def _realigned_rows(model, uids, cur_samplers, cur_lps):
    """Rebuild the positional row lists in uid order from the registry.

    Registered uids take their recorded row; unregistered uids keep their
    current slot (the #1799 fallback), padding when the lists are shorter
    than ``uids``. Returns ``(samplers, logits_processors, drift)`` — drift
    only drives logging, the rebuilt lists are always installed. In steady
    state the slots already are the registry lists, so the identity check
    skips any comparison work.
    """
    model_id = id(model)
    with _uid_row_registry_lock:
        rows = [_uid_row_registry.get((model_id, uid)) for uid in uids]

    drift = len(cur_lps) != len(uids)
    samplers, lps = [], []
    for i, row in enumerate(rows):
        if row is not None:
            if not drift:
                if i >= len(cur_samplers):
                    drift = row.sampler is not None
                elif cur_samplers[i] is not row.sampler:
                    drift = True
            if (
                not drift
                and i < len(cur_lps)
                and cur_lps[i] is not row.logits_processors
            ):
                drift = _row_drifted(cur_lps[i], row.logits_processors)
            samplers.append(row.sampler)
            lps.append(row.logits_processors)
        else:
            samplers.append(cur_samplers[i] if i < len(cur_samplers) else None)
            lps.append(cur_lps[i] if i < len(cur_lps) else [])
    return samplers, lps, drift


def _omlx_realign_generation_batch_rows(self) -> None:
    """Realign positional row state with ``uids`` before any decode path reads it."""
    uids = getattr(self, "uids", None) or []
    if not uids:
        return

    new_samplers, new_lps, drift = _realigned_rows(
        getattr(self, "model", None),
        uids,
        getattr(self, "samplers", None) or [],
        self.logits_processors,
    )
    if drift:
        _log_drift_correction(uids, len(self.logits_processors))
    self.logits_processors = new_lps
    self.samplers = new_samplers


def _omlx_advance_grammar_rows(self) -> None:
    """Accept the token each grammar row sampled during the previous step.

    ``_next_tokens`` still holds the previous step's samples here, and the
    original step is what promotes them to the model input, so this is both
    the last point at which the matcher can still be advanced in time for
    the next bitmask and the first at which reading the ids costs nothing:
    the forward pass about to run needs them evaluated regardless.

    Doing it here rather than immediately after the previous dispatch is
    what keeps mlx-lm's one-step lookahead intact.  The old placement forced
    ``mx.eval`` on the freshly dispatched samples, so every bit of host work
    that follows a step — ``next()``'s epilogue, stop-token matching,
    ``filter``, detokenisation, the output collector, SSE streaming — ran
    with the GPU idle instead of behind it.  That serialisation, not the
    bitmask itself, is where constrained decoding lost its throughput.
    """
    from .api.grammar import GrammarConstraintProcessor

    rows = [
        (e, proc)
        for e, procs in enumerate(self.logits_processors)
        for proc in procs
        if isinstance(proc, GrammarConstraintProcessor) and proc.pending
    ]
    if not rows:
        return

    # filter([]) leaves _next_tokens as None (mlx-lm generate.py), and a row
    # count that disagrees with uids means the positional state is mid-drift;
    # in both cases there is no id this row can be told to accept.
    next_tokens = self._next_tokens
    if next_tokens is None or not (
        len(next_tokens) == len(self.uids) == len(self.logits_processors)
    ):
        return

    mx.eval(next_tokens)
    sampled = next_tokens.tolist()
    for e, proc in rows:
        proc.sync(self._token_context[e].tokens)
        proc.accept_token(sampled[e])


_original_generation_batch_step = GenerationBatch._step


def _keep_logits(tokens, logits):
    return logits


def _patched_generation_batch_step(self):
    # Build per-batch mRoPE deltas from UID mapping before each step.
    # This handles batch size changes during prompt split/generate.
    model = self.model
    prompt_logits = _take_prompt_logits(model, self.uids)
    if (
        prompt_logits is None
        and getattr(model, "_uses_mrope", False)
        and getattr(model, "_uid_rope_deltas", None)
        and self.uids
    ):
        deltas = [model._uid_rope_deltas.get(uid, 0.0) for uid in self.uids]
        _bind_step_rope_deltas(model, mx.array(deltas), self.uids)

    # Realign sampler/processor rows with uids before the original step and
    # the grammar-accept loop read them by position.
    _omlx_realign_generation_batch_rows(self)

    # Must run after the realignment: it reads self.logits_processors[e] as
    # the row state for uids[e], which is exactly what the realignment above
    # is there to guarantee.
    _omlx_advance_grammar_rows(self)

    rows = self.logits_processors
    live = [_live_processors(procs, 1) or [] for procs in rows]
    inert = [
        [p for p in procs or [] if p not in kept] for procs, kept in zip(rows, live)
    ]
    if any(inert):
        self.logits_processors = [
            [*kept, _keep_logits] if skipped else kept
            for kept, skipped in zip(live, inert)
        ]
    if prompt_logits is not None:
        self.model = lambda *args, **kwargs: prompt_logits
    try:
        result = _original_generation_batch_step(self)
    finally:
        self.model = model
        self.logits_processors = rows
    for e, procs in enumerate(inert):
        if procs:
            seen = len(self._token_context[e].tokens)
            _advance_processors(procs, seen - 1, [result[0][e]])
    return result


GenerationBatch._omlx_realign_rows = _omlx_realign_generation_batch_rows
GenerationBatch._step = _patched_generation_batch_step


_TQ_SINGLETON_CACHE_TYPE: type[Any] | None = None

# Monkey-patch TurboQuantKVCache.merge so _merge_caches() works
try:
    from mlx_vlm.turboquant import TurboQuantKVCache as _TQCache

    from .turboquant_kv import BatchTurboQuantKVCache as _BTQCache

    _TQ_SINGLETON_CACHE_TYPE = _TQCache
    if not hasattr(_TQCache, "merge"):
        _TQCache.merge = _BTQCache.merge
except ImportError:
    pass


# Regular singleton KV caches are already the fastest decode representation.
# mlx-lm's default _merge_caches([cache]) turns them into BatchKVCache even
# when there is only one active row, which slows text-only VLM decode. Install
# the minimal BatchGenerator methods needed while the row count remains one;
# _patched_extend_cache converts them back to batched caches before a second
# row is appended.
def _batch_indices_len(batch_indices: Any) -> int:
    try:
        return len(batch_indices)
    except TypeError:
        return int(getattr(batch_indices, "shape", (0,))[0] or 0)


def _regular_kv_filter_singleton(self, batch_indices):
    n = _batch_indices_len(batch_indices)
    if n == 0:
        self.keys = None
        self.values = None
        self.offset = 0
        return
    if n == 1:
        return
    raise NotImplementedError(
        f"{type(self).__name__}.filter only supports singleton pass-through; "
        "convert to a batched cache before keeping multiple rows."
    )


def _regular_rotating_kv_filter_singleton(self, batch_indices):
    n = _batch_indices_len(batch_indices)
    if n == 0:
        self.keys = None
        self.values = None
        self.offset = 0
        self._idx = 0
        return
    if n == 1:
        return
    raise NotImplementedError(
        f"{type(self).__name__}.filter only supports singleton pass-through; "
        "convert to a batched cache before keeping multiple rows."
    )


def _regular_cache_extract_singleton(self, idx: int):
    if int(idx) != 0:
        raise IndexError(f"{type(self).__name__} singleton cache only has row 0")
    return self


def _regular_cache_extend_singleton(self, other):
    raise NotImplementedError(
        f"{type(self).__name__}.extend requires batched conversion first"
    )


def _turboquant_filter_singleton(self, batch_indices):
    n = _batch_indices_len(batch_indices)
    if n == 0:
        self.keys = None
        self.values = None
        self.offset = 0
        self._cached_state = None
        self._cached_state_offset = -1
        if hasattr(self, "_shadow_keys"):
            self._shadow_keys = None
        if hasattr(self, "_shadow_values"):
            self._shadow_values = None
        return
    if n == 1:
        return
    raise NotImplementedError(
        f"{type(self).__name__}.filter only supports singleton pass-through; "
        "convert to a batched cache before keeping multiple rows."
    )


if not hasattr(_MLXKVCache, "filter"):
    _MLXKVCache.filter = _regular_kv_filter_singleton
if not hasattr(_MLXKVCache, "extract"):
    _MLXKVCache.extract = _regular_cache_extract_singleton
if not hasattr(_MLXKVCache, "extend"):
    _MLXKVCache.extend = _regular_cache_extend_singleton

if not hasattr(_MLXRotatingKVCache, "filter"):
    _MLXRotatingKVCache.filter = _regular_rotating_kv_filter_singleton
if not hasattr(_MLXRotatingKVCache, "extract"):
    _MLXRotatingKVCache.extract = _regular_cache_extract_singleton
if not hasattr(_MLXRotatingKVCache, "extend"):
    _MLXRotatingKVCache.extend = _regular_cache_extend_singleton

if _TQ_SINGLETON_CACHE_TYPE is not None:
    if not hasattr(_TQ_SINGLETON_CACHE_TYPE, "filter"):
        _TQ_SINGLETON_CACHE_TYPE.filter = _turboquant_filter_singleton
    if not hasattr(_TQ_SINGLETON_CACHE_TYPE, "extract"):
        _TQ_SINGLETON_CACHE_TYPE.extract = _regular_cache_extract_singleton
    if not hasattr(_TQ_SINGLETON_CACHE_TYPE, "extend"):
        _TQ_SINGLETON_CACHE_TYPE.extend = _regular_cache_extend_singleton

_mlx_lm_generate_module = importlib.import_module("mlx_lm.generate")
_original_merge_caches = _mlx_lm_generate_module._merge_caches
_original_ppb_split = PromptProcessingBatch.split

apply_batch_kv_capacity_patch()

_REGULAR_SINGLETON_CACHE_TYPES = (
    _MLXKVCache,
    _MLXRotatingKVCache,
    _vlm_cache.KVCache,
    _vlm_cache.RotatingKVCache,
)
for _cache_cls, _filter in (
    (_vlm_cache.KVCache, _regular_kv_filter_singleton),
    (_vlm_cache.RotatingKVCache, _regular_rotating_kv_filter_singleton),
):
    _cache_cls.filter = _filter
    _cache_cls.extract = _regular_cache_extract_singleton
    _cache_cls.extend = _regular_cache_extend_singleton


def _cache_layer_supports_singleton_passthrough(cache_obj: Any) -> bool:
    sub_caches = getattr(cache_obj, "caches", None)
    if isinstance(sub_caches, (list, tuple)):
        return all(_cache_layer_supports_singleton_passthrough(c) for c in sub_caches)
    return hasattr(cache_obj, "filter") and hasattr(cache_obj, "extract")


def _to_batched_cache_layer(cache_obj: Any) -> Any:
    sub_caches = getattr(cache_obj, "caches", None)
    if isinstance(sub_caches, (list, tuple)):
        converted = tuple(_to_batched_cache_layer(c) for c in sub_caches)
        if all(a is b for a, b in zip(sub_caches, converted)):
            return cache_obj
        return type(cache_obj)(*converted)
    if isinstance(cache_obj, _REGULAR_SINGLETON_CACHE_TYPES):
        return cache_obj.merge([cache_obj])
    if (
        _TQ_SINGLETON_CACHE_TYPE is not None
        and (
            type(cache_obj) is _TQ_SINGLETON_CACHE_TYPE
            or type(cache_obj).__name__ in ("Affine4KVCache", "Affine8KVCache")
        )
    ):
        return cache_obj.merge([cache_obj])
    # Model-owned conversion preserves extra state when a singleton joins a batch.
    to_batch = getattr(cache_obj, "to_batch", None)
    is_batch = isinstance(getattr(cache_obj, "offset", None), mx.array)
    if callable(to_batch) and not is_batch:
        return to_batch([0])
    return cache_obj


def _extend_cache_layer(cache_a: Any, cache_b: Any) -> Any:
    sub_a = getattr(cache_a, "caches", None)
    sub_b = getattr(cache_b, "caches", None)
    if isinstance(sub_a, (list, tuple)) and isinstance(sub_b, (list, tuple)):
        cache_a.caches = tuple(
            _extend_cache_layer(ca, cb) for ca, cb in zip(sub_a, sub_b)
        )
        return cache_a

    cache_a = _to_batched_cache_layer(cache_a)
    cache_b = _to_batched_cache_layer(cache_b)
    cache_a.extend(cache_b)
    return cache_a


def _patched_merge_caches(caches):
    if not caches:
        return []
    if len(caches) == 1:
        merged = []
        for layer_cache in caches[0]:
            if _cache_layer_supports_singleton_passthrough(layer_cache):
                merged.append(layer_cache)
            elif hasattr(layer_cache, "merge"):
                merged.append(layer_cache.merge([layer_cache]))
            else:
                raise ValueError(
                    f"{type(layer_cache)} does not yet support batching with history"
                )
        return merged
    # Merge layer by layer and drop each donor layer once merged; the stock
    # loop keeps every request's cache alive until the last layer.
    merged = []
    # Indexed: zip/enumerate would keep the last donor tuple alive.
    for i in range(len(caches[0])):
        if not hasattr(caches[0][i], "merge"):
            raise ValueError(
                f"{type(caches[0][i])} does not yet support batching with history"
            )
        layer = caches[0][i].merge([c[i] for c in caches])
        for c in caches:
            if isinstance(c, list):
                c[i] = None
        _eval_cache_layer(layer)
        merged.append(layer)
    return merged


# mlx: every eval is a round trip to the GPU, whatever it holds.
_JOINT_EVAL_BYTES = 256 * 1024**2


def _row_local_pool_limit(layer: Any) -> int | None:
    if getattr(layer, "_omlx_row_local_kv", False) is not True:
        return None
    limit = _RESTORE_POOL_FLUSH_BYTES
    if mx.get_active_memory() + 2 * limit <= get_max_working_set_bytes():
        return None
    index = layer.index_keys
    return min(limit, index.nbytes) if index is not None else None


def _eval_cache_layer(layer: Any, finished: tuple | list = ()) -> None:
    """Materialize a merged or joined layer and flush the pool of its donors."""
    try:
        state = _live_cache_arrays(layer)
    except (AttributeError, NotImplementedError):
        state = None
    mx.eval(finished, () if state is None else state)
    limit = _row_local_pool_limit(layer) or _RESTORE_POOL_FLUSH_BYTES
    if _is_turboquant_kv_cache(layer) and layer.nbytes >= _EARLY_GROWTH_MIN_BYTES:
        # Metal: donor buffers can reach the pool only after the command buffer completes.
        mx.synchronize()
        limit = min(limit, layer.nbytes)
    BlockAwarePrefixCache._flush_restore_pool_if_over(limit)


class _SmallLayers:
    def __init__(self):
        self._arrays: list = []
        self._finished: list = []
        self._bytes = 0

    def add(self, layer: Any, finished: tuple | list = ()) -> None:
        try:
            state, size = _live_cache_arrays(layer), layer.nbytes
        except (AttributeError, NotImplementedError):
            state = None
        if (
            state is None
            or _row_local_pool_limit(layer)
            or self._bytes + size > _JOINT_EVAL_BYTES
        ):
            self.settle()
            _eval_cache_layer(layer, finished)
            return
        self._arrays.append(state)
        self._finished.extend(finished)
        self._bytes += size

    def settle(self) -> None:
        if not self._arrays:
            return
        mx.async_eval(self._arrays, self._finished)
        if self._finished:
            # Invariant: the store worker reads a finished row on its own thread.
            mx.eval(self._finished)
        self._arrays, self._finished, self._bytes = [], [], 0
        BlockAwarePrefixCache._flush_restore_pool_if_over(_RESTORE_POOL_FLUSH_BYTES)


def _patched_extend_cache(cache_a, cache_b):
    if not cache_a:
        return cache_b
    if not cache_b:
        return cache_a
    # Materialize one layer before joining the next; otherwise all old,
    # padded and joined banks coexist in the lazy graph. The donor is consumed.
    extended = []
    pending = _SmallLayers()
    # Indexed: zip/enumerate would keep the last donor tuple alive.
    for i in range(min(len(cache_a), len(cache_b))):
        ca, cb = cache_a[i], cache_b[i]
        layer = _extend_cache_layer(ca, cb)
        if isinstance(cache_b, list):
            cache_b[i] = None
        # A singleton converted to a new batch layer is a donor too.
        if isinstance(cache_a, list) and layer is not ca:
            cache_a[i] = None
        del ca, cb
        pending.add(layer)
        extended.append(layer)
    pending.settle()
    return extended


def _patched_ppb_split(self, indices):
    sorted_indices = sorted(indices)
    if sorted_indices and sorted_indices == list(range(len(self.uids))):
        new_batch = self.__class__.__new__(self.__class__)
        new_batch.model = self.model
        new_batch.uids = self.uids
        new_batch.prompt_cache = self.prompt_cache
        new_batch.tokens = self.tokens
        new_batch.prefill_step_size = self.prefill_step_size
        new_batch.samplers = self.samplers
        new_batch.fallback_sampler = self.fallback_sampler
        new_batch.logits_processors = self.logits_processors
        new_batch.stop_sequences = self.stop_sequences
        new_batch.max_tokens = self.max_tokens
        if hasattr(self, "_omlx_glm_dsa_adaptive_prefill"):
            new_batch._omlx_glm_dsa_adaptive_prefill = (
                self._omlx_glm_dsa_adaptive_prefill
            )

        self.uids = []
        self.prompt_cache = []
        self.tokens = []
        self.samplers = []
        self.logits_processors = []
        self.stop_sequences = []
        self.max_tokens = []
        return new_batch
    return _original_ppb_split(self, indices)


_mlx_lm_generate_module._merge_caches = _patched_merge_caches
_mlx_lm_generate_module._extend_cache = _patched_extend_cache
PromptProcessingBatch.split = _patched_ppb_split


class _EvalEachLayer(list):
    # mlx-lm: GenerationBatch.filter filters every layer before anything evaluates.
    def __init__(self, layers, finished):
        super().__init__(layers)
        self.finished = finished

    def __iter__(self):
        pending = _SmallLayers()
        for i, layer in enumerate(list.__iter__(self)):
            yield layer
            _detach_finished_row([row[i] for row in self.finished], layer, pending)
        pending.settle()


class _ExtractedRow(list):
    token_start = None
    cache_config = None


_original_generation_batch_extract_cache = GenerationBatch.extract_cache
_original_generation_batch_filter = GenerationBatch.filter
_original_batch_generator_extract_cache = BatchGenerator.extract_cache


def _patched_generation_batch_extract_cache(self, idx):
    row = _ExtractedRow(_original_generation_batch_extract_cache(self, idx))
    self.__dict__.setdefault("_omlx_extracted", {})[idx] = weakref.ref(row)
    return row


def _patched_generation_batch_filter(self, keep):
    extracted = self.__dict__.pop("_omlx_extracted", {})
    store_start = getattr(self, "_omlx_row_store_start", None)
    drop_unstorable = getattr(self, "_omlx_drop_unstorable_state", None)
    finished = []
    for idx, ref in extracted.items():
        row = None if idx in keep else ref()
        if row is None:
            continue
        start = 0
        if store_start is not None:
            start = store_start(self.uids[idx], self.prompt_cache)
        if start is None:
            row.clear()
            continue
        if start:
            row[:] = [bank.extract(idx, start) for bank in self.prompt_cache]
            row.token_start = start
        if drop_unstorable is not None:
            drop_unstorable(row)
        finished.append(row)
    if not keep or len(keep) == len(self.uids):
        return _original_generation_batch_filter(self, keep)
    layers = self.prompt_cache
    self.prompt_cache = _EvalEachLayer(layers, finished)
    try:
        _original_generation_batch_filter(self, keep)
    finally:
        self.prompt_cache = layers
    if len(keep) == 1:
        for i in range(len(layers)):
            if hasattr(layers[i], "to_singleton"):
                layers[i] = layers[i].to_singleton()
                _eval_cache_layer(layers[i])


def _patched_batch_generator_extract_cache(self, uids):
    caches = _original_batch_generator_extract_cache(self, uids)
    self._generation_batch.__dict__.pop("_omlx_extracted", None)
    return caches


GenerationBatch.extract_cache = _patched_generation_batch_extract_cache
GenerationBatch.filter = _patched_generation_batch_filter
BatchGenerator.extract_cache = _patched_batch_generator_extract_cache


# Monkey-patch ChunkedKVCache for Llama-4 (Scout / Maverick): mlx_lm's
# ChunkedKVCache lacks the batch-aware methods (`merge`, `filter`, `extract`,
# `size`, `extend`) that BatchGenerator's continuous-batching code path
# expects, so any chat completion targeting a Llama-4 model raises
# `Cache corruption not recoverable: <ChunkedKVCache> does not yet support
# batching with history` and returns 500.
#
# Real continuous batching with chunked attention is unimplemented upstream;
# this patch installs batch=1 pass-throughs so serialized requests work.
# Run the server with `--max-concurrent-requests 1` to honor the assumption.
try:
    from mlx_lm.models.cache import ChunkedKVCache as _CKVCache

    _ckvcache_methods_skipped: list[str] = []

    if not hasattr(_CKVCache, "merge"):

        @classmethod
        def _ckvcache_merge_passthrough(cls, caches):
            if len(caches) == 1:
                return caches[0]
            raise NotImplementedError(
                "ChunkedKVCache.merge for batch_size > 1 is not implemented. "
                "Run with --max-concurrent-requests 1 when serving Llama-4."
            )

        _CKVCache.merge = _ckvcache_merge_passthrough
    else:
        _ckvcache_methods_skipped.append("merge")

    if not hasattr(_CKVCache, "filter"):

        def _ckvcache_filter_passthrough(self, batch_indices):
            try:
                n = len(batch_indices)
            except TypeError:
                n = int(getattr(batch_indices, "shape", (0,))[0] or 0)
            if n == 0:
                self.keys = None
                self.values = None
                self.offset = 0
                self.start_position = 0
                return
            if n == 1:
                return
            raise NotImplementedError(
                f"ChunkedKVCache.filter with batch_size={n} > 1 is not "
                "implemented. Run with --max-concurrent-requests 1 when "
                "serving Llama-4."
            )

        _CKVCache.filter = _ckvcache_filter_passthrough
    else:
        _ckvcache_methods_skipped.append("filter")

    if not hasattr(_CKVCache, "extract"):

        def _ckvcache_extract_passthrough(self, idx):
            return self

        _CKVCache.extract = _ckvcache_extract_passthrough
    else:
        _ckvcache_methods_skipped.append("extract")

    if not hasattr(_CKVCache, "size"):

        def _ckvcache_size(self):
            return max(0, self.offset - self.start_position)

        _CKVCache.size = _ckvcache_size
    else:
        _ckvcache_methods_skipped.append("size")

    if not hasattr(_CKVCache, "extend"):

        def _ckvcache_extend_passthrough(self, other):
            if other is None or other.empty():
                return
            if self.empty():
                self.keys = other.keys
                self.values = other.values
                self.offset = other.offset
                self.start_position = other.start_position
                return
            raise NotImplementedError(
                "ChunkedKVCache.extend across non-empty caches is not "
                "supported. Run with --max-concurrent-requests 1."
            )

        _CKVCache.extend = _ckvcache_extend_passthrough
    else:
        _ckvcache_methods_skipped.append("extend")

    _vlm_cache.ChunkedKVCache.merge = classmethod(_CKVCache.merge.__func__)
    _vlm_cache.ChunkedKVCache.filter = _CKVCache.filter
    _vlm_cache.ChunkedKVCache.extract = _CKVCache.extract
    _vlm_cache.ChunkedKVCache.extend = _CKVCache.extend

    if _ckvcache_methods_skipped:
        # Upstream may have landed implementations between mlx_lm upgrades.
        # Surface which ones so a regression in Llama-4 batching is visible
        # to operators without diffing the patch against installed mlx_lm.
        logger.info(
            "ChunkedKVCache patch: methods already present upstream, " "skipped: %s",
            ", ".join(_ckvcache_methods_skipped),
        )
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Monkey-patch PromptProcessingBatch.prompt to set mRoPE deltas before the
# prompt processing loop.  Without this, batched VLM prompt processing
# (e.g. the 1-token final prompt after external prefill) would use
# per-request offsets without rope_deltas, corrupting attention masks
# for concurrent VLM requests.
# ---------------------------------------------------------------------------
_original_ppb_prompt = PromptProcessingBatch.prompt


def _prepare_mrope_prompt(self):
    model = self.model
    if (
        getattr(model, "_uses_mrope", False)
        and getattr(model, "_uid_rope_deltas", None)
        and self.uids
    ):
        deltas = [model._uid_rope_deltas.get(uid, 0.0) for uid in self.uids]
        model.set_batch_rope_deltas(mx.array(deltas))


def _patched_ppb_prompt(self, tokens):
    _prepare_mrope_prompt(self)
    # Late-bound so model patches can swap the loop under this wrapper.
    with _mtp_priming.prefill_scope(self.model, self.uids, tokens, self.prompt_cache):
        return PromptProcessingBatch._omlx_base_prompt(self, tokens)


PromptProcessingBatch._omlx_base_prompt = _original_ppb_prompt
PromptProcessingBatch._omlx_before_prompt = _prepare_mrope_prompt
PromptProcessingBatch._omlx_prompt_wrapper = _patched_ppb_prompt
PromptProcessingBatch.prompt = _patched_ppb_prompt


# Cache class names known to be sliceable (no boundary snapshots needed).
# ChunkedKVCache is included once the batch=1 patch above installs its
# extract/filter/size pass-throughs; without it Llama-4 requests fall
# back to the snapshot path unnecessarily.
_KNOWN_SLICEABLE_CACHE_TYPES = frozenset(
    {
        "KVCache",
        "BatchKVCache",
        "QuantizedKVCache",
        "TurboQuantKVCache",
        "BatchTurboQuantKVCache",
        "Affine4KVCache",
        "BatchAffine4KVCache",
        "Affine8KVCache",
        "BatchAffine8KVCache",
        "ChunkedKVCache",
        "MiniMaxM3KVCache",
        # Both QSA handlers support block slicing, so their growing KV and
        # index state must not be copied into every boundary snapshot.
        "QSAKVCache",
        "QSAQuantizedKVCache",
    }
)


_TURBOQUANT_KV_CACHE_TYPES = frozenset(
    {
        "TurboQuantKVCache",
        "BatchTurboQuantKVCache",
        "Affine4KVCache",
        "BatchAffine4KVCache",
        "Affine8KVCache",
        "BatchAffine8KVCache",
    }
)

_QSA_KV_CACHE_TYPES = frozenset(
    {
        "QSAKVCache",
        "QSAQuantizedKVCache",
        "BatchQSAKVCache",
        "BatchQSAQuantizedKVCache",
    }
)


# Snapshot sources allowed off the block grid: the generation-prompt tail
# captured while prefilling, and the completion tail captured at request end.
_TAIL_SNAPSHOT_SOURCE = "prefill_tail"
_COMPLETION_TAIL_SOURCE = "completion_tail"
_TAIL_SNAPSHOT_SOURCES = (_TAIL_SNAPSHOT_SOURCE, _COMPLETION_TAIL_SOURCE)


def _is_turboquant_kv_cache(cache_obj: Any) -> bool:
    return type(cache_obj).__name__ in _TURBOQUANT_KV_CACHE_TYPES


def _is_qsa_kv_cache(cache_obj: Any) -> bool:
    return type(cache_obj).__name__ in _QSA_KV_CACHE_TYPES


def _is_turboquant_kv_family_cache(cache_obj: Any) -> bool:
    """Cache layer counted by TurboQuant's skip-last full-attention rule."""
    return (
        isinstance(cache_obj, (_MLXKVCache, _vlm_cache.KVCache))
        or _is_turboquant_kv_cache(cache_obj)
        or _is_qsa_kv_cache(cache_obj)
    )


class _BoundaryStoreUnavailable(Exception):
    """No boundary-aligned snapshot exists for non-sliceable cache state.

    Raised inside the final-response store path when the model needs
    boundary snapshots but none were captured (e.g. every capture was
    skipped by the speculative-decode skew guard). Storing the live
    state instead would label off-boundary recurrent/rotating state
    with a block-boundary token count and corrupt later prefix hits;
    the handler skips the store and releases the block references.
    """


def _output_tokens_cacheable(request: "Request") -> bool:
    """Output tokens are reusable unless the next turn drops a <think> block."""
    return not getattr(request, "needs_think_prefix", False) or bool(
        getattr(request, "preserve_reasoning", False)
    )


def _detach(value, copies: list, seen: set, depth: int):
    if isinstance(value, mx.array):
        copy = mx.array(value)
        copies.append(copy)
        return copy
    if depth > 4:
        return value
    if isinstance(value, list):
        return [_detach(v, copies, seen, depth + 1) for v in value]
    if isinstance(value, tuple):
        items = [_detach(v, copies, seen, depth + 1) for v in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    attrs = getattr(value, "__dict__", None)
    if attrs is None or isinstance(value, type) or id(value) in seen:
        return value
    seen.add(id(value))
    for key, item in list(attrs.items()):
        if key in ("keys", "values") and attrs.get("_omlx_row_local_kv") is True:
            copies.append(item)
            continue
        if isinstance(item, (mx.array, list, tuple)) or hasattr(item, "__dict__"):
            attrs[key] = _detach(item, copies, seen, depth + 1)
    return value


def _detach_finished_row(
    caches: list[Any],
    live_layer: Any = None,
    pending: _SmallLayers | None = None,
) -> list[Any]:
    copies: list[mx.array] = []
    out = []
    for cache in caches:
        out.append(_detach(cache, copies, set(), 0))
        if getattr(cache, "_omlx_row_local_kv", False) is True:
            _eval_cache_layer(cache)
    if live_layer is None:
        mx.eval(copies)
    elif pending is not None:
        pending.add(live_layer, copies)
    else:
        _eval_cache_layer(live_layer, copies)
    return out


def _first_leaf_cache_offset(cache_obj: Any) -> int | None:
    """First integer ``offset`` found walking into composite caches.

    CacheList-style wrappers (DeepSeek-V4 / GLM per-layer caches) expose
    no ``offset`` themselves — the token position lives on their leading
    sub-cache (RotatingKVCache / KVCache, whose ``offset`` counts
    forwarded tokens). Walk depth-first so that leading leaf decides;
    later sub-caches may count something else entirely (PoolingCache's
    ``offset`` is the pooled-window count).
    """
    subs = getattr(cache_obj, "caches", None)
    if isinstance(subs, (list, tuple)):
        for sub in subs:
            offset = _first_leaf_cache_offset(sub)
            if offset is not None:
                return offset
        return None
    offset = getattr(cache_obj, "offset", None)
    if offset is None:
        return None
    try:
        return int(offset)
    except Exception:
        return None


def _prompt_cache_needs_snapshots(prompt_cache: list[Any]) -> bool:
    """Return True if any layer cache is non-sliceable (needs snapshots).

    Checks the cache objects created during prefill. If all layers
    are known-sliceable types (e.g. KVCache), boundary snapshots
    are unnecessary and can be skipped entirely.
    """
    for cache_obj in prompt_cache:
        sub_caches = getattr(cache_obj, "caches", None)
        if isinstance(sub_caches, (list, tuple)):
            for sub in sub_caches:
                if type(sub).__name__ not in _KNOWN_SLICEABLE_CACHE_TYPES:
                    return True
        elif type(cache_obj).__name__ not in _KNOWN_SLICEABLE_CACHE_TYPES:
            return True
    return False


def _request_count(request: Any, name: str) -> int:
    """An integer requeue field, or 0 for duck-typed requests."""
    value = getattr(request, name, 0)
    return value if isinstance(value, int) else 0


def _requeue_row_state(request: Any) -> tuple | None:
    state = getattr(request, "requeue_row_state", None)
    return state if isinstance(state, tuple) else None


def _start_request_stream(request: Request, requests: dict[str, Request]) -> None:
    if _request_count(request, "requeued_output_tokens"):
        return
    seed = request.sampling_params.seed
    if seed is None and any(
        row.sampling_params.seed is not None
        and row.generation_started_at is not None
        and not row.is_finished()
        for row in requests.values()
    ):
        return
    seed_request_stream(seed)


def _insert_max_tokens(request: Any) -> int:
    folded = _request_count(request, "requeued_output_tokens")
    return max(1, request.sampling_params.max_tokens - folded)


def _mark_generation_resumed(request: Any, now: float) -> None:
    # A requeued row keeps its first decode start time.
    folded = _request_count(request, "requeued_output_tokens")
    if not folded or request.generation_started_at is None:
        request.generation_started_at = now
    request.requeue_row_state = None


def _batch_generator_all_tokens(request: Any) -> list[int]:
    """Seed tokens for mlx-lm's TokenBuffer before the kickoff token."""
    token_ids = getattr(request, "prompt_token_ids", None)
    if token_ids is None:
        return []
    return list(token_ids[:-1])


def _cache_layer_token_count(cache_obj: Any) -> int:
    """Return the number of tokens stored in a single cache layer."""
    sub_caches = getattr(cache_obj, "caches", None)
    if isinstance(sub_caches, (list, tuple)) and sub_caches:
        return max(_cache_layer_token_count(sub_cache) for sub_cache in sub_caches)

    offset = getattr(cache_obj, "offset", None)
    if isinstance(offset, (int, float)):
        return int(offset)

    size_fn = getattr(cache_obj, "size", None)
    if callable(size_fn):
        try:
            return int(size_fn())
        except Exception:
            return 0

    return 0


def _cache_base_sizes(caches: list[Any]) -> int:
    """Return the base token count of a single-request cache list."""
    if not caches:
        return 0
    try:
        return max(_cache_layer_token_count(c) for c in caches)
    except Exception:
        return 0


# Plain KV caches that grow by copying the whole cache into a new buffer
# every 256 tokens (see Scheduler._reserve_prefill_capacity).
_STEP_GROWN_KV_CACHE_TYPES = (_MLXKVCache, _vlm_cache.KVCache)


def _iter_leaf_caches(caches: Any):
    """Yield per-layer caches, descending into CacheList members."""
    for c in caches or ():
        sub = getattr(c, "caches", None)
        if isinstance(sub, (list, tuple)):
            yield from _iter_leaf_caches(sub)
        else:
            yield c


def _kv_decode_headroom(tokens: int, step: int) -> int:
    return (int(tokens) >> 6) // step * step


def _kv_capacity_plan(
    cache_obj: Any, tokens: int, *, headroom: bool = False
) -> tuple[int, int]:
    """Return (capacity, added bytes) to hold ``tokens`` in a plain KV cache."""
    if type(cache_obj) not in _STEP_GROWN_KV_CACHE_TYPES:
        return 0, 0
    keys, values = cache_obj.keys, cache_obj.values
    if keys is None or values is None or keys.shape[2] >= tokens:
        return 0, 0
    step = max(1, int(cache_obj.step))
    capacity = -(-int(tokens) // step) * step
    if headroom:
        capacity += _kv_decode_headroom(tokens, step)
    per_token = (keys.nbytes + values.nbytes) // max(1, keys.shape[2])
    return capacity, (capacity - keys.shape[2]) * per_token


def _reserved_spare_bytes(caches: Any, tokens: int | None = None) -> int:
    """Bytes of cache capacity allocated beyond the tokens written so far."""
    spare = 0
    for c in _iter_leaf_caches(caches):
        if type(c) in _STEP_GROWN_KV_CACHE_TYPES and c.keys is not None:
            per_token = (c.keys.nbytes + c.values.nbytes) // max(1, c.keys.shape[2])
            held = c.keys.shape[2]
            if tokens is not None:
                step = max(1, int(c.step))
                held = min(held, -(-int(tokens) // step) * step)
            spare += max(0, held - c.offset) * per_token
        else:
            hook = getattr(c, "prefill_spare_bytes", None)
            spare += int(hook()) if callable(hook) else 0
    return spare


def _prefill_cache_cells(state: _PrefillState) -> int:
    return min(
        (
            c.keys.shape[2] if c.keys is not None else 0
            for c in _iter_leaf_caches(state.cache)
            if type(c) in _STEP_GROWN_KV_CACHE_TYPES
        ),
        default=state.base_size + state.tokens_processed,
    )


# Holds the restored TurboQuant cache on the dense layer that replaces it
# during a long suffix prefill.
_RESTORED_TQ_PREFIX_ATTR = "_omlx_restored_turboquant_prefix"


def _dense_kv_template(prompt_cache: list[Any], model: Any) -> tuple[type, Any]:
    """Return the KVCache class and dtype a cold prefill uses (dtype may be None)."""
    for c in _iter_leaf_caches(prompt_cache):
        if type(c) in _STEP_GROWN_KV_CACHE_TYPES and c.keys is not None:
            return type(c), c.keys.dtype
    dtype = getattr(model, "dtype", None)
    if not isinstance(dtype, mx.Dtype):
        embed_tokens = getattr(getattr(model, "model", None), "embed_tokens", None)
        # A quantized embedding packs its weight as uint32 and outputs its
        # scales dtype.
        source = getattr(embed_tokens, "scales", None)
        if source is None:
            source = getattr(embed_tokens, "weight", None)
        dtype = getattr(source, "dtype", None)
    if not isinstance(dtype, mx.Dtype) or not mx.issubdtype(dtype, mx.floating):
        return _MLXKVCache, None
    return _MLXKVCache, dtype


def _turboquant_dense_bytes_per_token(cache_obj: Any, dtype: Any) -> int:
    """Bytes per token of a TurboQuant layer once dequantized to ``dtype``."""
    keys_state, _ = cache_obj.state
    shaped = [a for _, a in tree_flatten(keys_state) if a.ndim >= 3]
    if not shaped:
        return 0
    rows = int(shaped[0].shape[0]) * int(shaped[0].shape[1])
    width = int(cache_obj.key_codec.dim) + int(cache_obj.value_codec.dim)
    return rows * width * int(dtype.size)


def _requantize_onto_restored_prefix(prefix: Any, dense: Any) -> Any:
    """Quantize only the suffix onto the TurboQuant cache the dense layer replaced."""
    start, end = int(prefix.offset), int(dense.offset)
    if end < start:
        prefix.trim(start - end)
    elif end > start:
        prefix.update_and_fetch(
            dense.keys[..., start:end, :], dense.values[..., start:end, :]
        )
    delattr(dense, _RESTORED_TQ_PREFIX_ATTR)
    return prefix


def _collect_cache_storage_arrays(cache_obj: Any) -> list[mx.array]:
    """Collect concrete backing arrays from cache objects, not state slices."""
    arrays: list[mx.array] = []

    if isinstance(cache_obj, mx.array):
        return [cache_obj]

    sub_caches = getattr(cache_obj, "caches", None)
    if isinstance(sub_caches, (list, tuple)):
        for sub_cache in sub_caches:
            arrays.extend(_collect_cache_storage_arrays(sub_cache))

    array_cache = getattr(cache_obj, "cache", None)
    if isinstance(array_cache, (list, tuple)):
        for item in array_cache:
            arrays.extend(_collect_cache_storage_arrays(item))

    for attr in ("keys", "values", "left_padding", "lengths"):
        value = getattr(cache_obj, attr, None)
        if isinstance(value, mx.array):
            arrays.append(value)

    return arrays


def _materialize_cache_storage(cache_list: list[Any]) -> None:
    """Force restored cache backing arrays concrete before decode begins."""
    arrays: list[mx.array] = []
    for cache_obj in cache_list:
        arrays.extend(_collect_cache_storage_arrays(cache_obj))
    if arrays:
        with _mx_buffer_access_lock:
            mx.eval(*arrays)


def _seed_text_only_mrope_delta_for_cached_prefill(model: Any, request: Any) -> None:
    """Seed zero mRoPE delta after clearing text-only cached-prefix state."""
    if getattr(request, "cached_tokens", 0) <= 0:
        return
    lm = getattr(model, "_language_model", None)
    if lm is None or not hasattr(lm, "_rope_deltas"):
        return
    lm._rope_deltas = mx.zeros((1, 1), dtype=mx.int64)
    # Keep the restore-only seed concrete before the engine-stream graph uses it.
    mx.eval(lm._rope_deltas)


def _bind_text_prefill_rope_delta(model: Any, delta: float) -> None:
    """Rebind one non-media prefill row without widening Qwen4 positions.

    ``VLMModelAdapter`` exposes a dedicated seam that records the scheduler's
    text-only proof. Other model wrappers retain the original generic mRoPE
    binder. Looking up the dedicated method on the class avoids treating an
    auto-created ``MagicMock`` instance attribute as a production capability.
    """

    text_setter = getattr(type(model), "set_text_prefill_rope_delta", None)
    if callable(text_setter):
        text_setter(model, delta)
        return
    generic_setter = getattr(model, "set_batch_rope_deltas", None)
    if callable(generic_setter):
        generic_setter(mx.array([delta]))


def _bind_prefill_prompt_ids(model: Any, request: Any) -> None:
    """Hand the request's full prompt ids to the imminent prefill call."""
    binder = getattr(type(model), "bind_prefill_prompt_ids", None)
    if callable(binder):
        binder(model, getattr(request, "prompt_token_ids", None))


def _mark_text_positions(model: Any, request: Any, uid: int) -> None:
    """Hand a text-proven request's batch uid to the adapter after insert(); the
    prefill chunks ran under a temporary uid and only marked the request."""

    if not getattr(request, "text_positions_proven", False):
        # A complete text cache hit skips the prefill that normally proves this.
        if not (
            getattr(request, "cached_tokens", 0) > 0
            and request.cached_tokens >= request.num_prompt_tokens - 1
            and request.vlm_inputs_embeds is None
            and not request.vlm_extra_kwargs
            and not request.vlm_image_hash
            and not request.vlm_cache_key_ranges
            and request.rope_deltas == 0.0
        ):
            return
        request.text_positions_proven = True
    marker = getattr(type(model), "mark_text_positions", None)
    if callable(marker):
        marker(model, uid)


def _bind_step_rope_deltas(model: Any, deltas: mx.array, uids) -> None:
    """Bind per-row rope deltas for one decode step through the uid-aware
    ``set_step_rope_deltas`` when the wrapper has it, else ``set_batch_rope_deltas``."""

    step_setter = getattr(type(model), "set_step_rope_deltas", None)
    if callable(step_setter):
        step_setter(model, deltas, list(uids))
        return
    model.set_batch_rope_deltas(deltas)


def _vlm_extra_seq_slice(val: mx.array, s: slice) -> mx.array:
    """Slice a VLM extra tensor along its seq dimension.

    Standard layout (batch=1, seq, ...): seq at dim 1.
    Special layout (e.g. mRoPE (3, batch, seq)): seq at last dim.
    """
    if val.ndim >= 3 and val.shape[0] == 1:
        return val[:, s]
    if val.ndim >= 3:
        return val[..., s]
    return val[:, s]


def _slice_vlm_extra(extra: dict[str, Any], n: int) -> dict[str, Any]:
    """Slice VLM extra kwargs to first n tokens along seq dimension."""
    sliced: dict[str, Any] = {}
    for key, val in extra.items():
        if (
            key not in ("rope_deltas", "_captured_rope_deltas")
            and isinstance(val, mx.array)
            and val.ndim >= 2
        ):
            sliced[key] = _vlm_extra_seq_slice(val, slice(None, n))
        else:
            sliced[key] = val
    return sliced


def _advance_vlm_extra(extra: dict[str, Any], n: int) -> dict[str, Any]:
    """Advance VLM extra kwargs past first n tokens along seq dimension."""
    advanced: dict[str, Any] = {}
    for key, val in extra.items():
        if (
            key not in ("rope_deltas", "_captured_rope_deltas")
            and isinstance(val, mx.array)
            and val.ndim >= 2
        ):
            advanced[key] = _vlm_extra_seq_slice(val, slice(n, None))
        else:
            advanced[key] = val
    return advanced


def _get_attr_or_key(obj: Any, name: str) -> Any:
    # nn.Module is a dict of its arrays and child modules; also read attributes.
    if isinstance(obj, dict) and name in obj:
        return obj[name]
    try:
        value = getattr(obj, name)
    except Exception:
        return None
    if type(value).__module__.startswith("unittest.mock"):
        return None
    return value


# Decode fairness (issues #2031 / #2622): while decode requests are running
# (own engine or another engine on the shared GPU), prefill work is chunked,
# each chunk is capped, and every chunk accrues a decode time debt that must
# be repaid by decode steps before the next chunk runs. Metal cannot preempt
# a running kernel, so bounding chunk duration IS the interleave mechanism.
# _DECODE_FAIR_SHARE is the debt ratio: 1.0 = a 50/50 GPU-time split between
# prefill and decode while both are active. The 0.5 default (decode gets
# ~1/3 of wall time) is the measured sweet spot on M3 Ultra: contended
# decode holds ~3x the unthrottled rate while the mixed-batch completion
# time stays at parity with fairness off; 1.0 buys ~5x decode at ~16%
# batch-completion cost.
_DECODE_FAIR_SHARE = 0.5
# Per-row decode rate that the adaptive share leaves to running requests.
# Decode time beyond it only delays queued prompts, so the debt stops there.
_DECODE_RATE_FLOOR_TPS = 10.0
# Contended chunks are sized in TIME, not tokens: a chunk is the victim's
# decode stall, and stall tolerance is a human constant while tokens/second
# is a machine constant. The cap in tokens is derived per engine from the
# measured prefill throughput; the fixed token value below is only the
# cold-start fallback before the first chunk has been timed.
_DECODE_STALL_TARGET_MS = 500.0
_CONTENDED_PREFILL_CHUNK = 512
_CONTENDED_CHUNK_FLOOR = 256  # below this, per-chunk overheads dominate
_HELPER_FIRST_CHUNK_HALVINGS = 2
# A helper chunk is only taken once it has arrived; the timeout guards a take
# that finds the frame queue empty after all.
_HELPER_TAKE_TIMEOUT_S = 120.0
# While every prefill waits on the helper and nothing decodes, a step sleeps
# this long on the next chunk instead of spinning the engine loop.
_HELPER_POLL_S = 0.02
# Contended chunks stay on the 64-token grid: the DSv4 native indexer only
# engages when the chunk length is a multiple of 64 (deepseek_v4_model.py
# L % 64 gate), and an arbitrary tps-derived cap (e.g. 297) would silently
# route every contended chunk onto the ~4x-slower MLX fallback.
_CONTENDED_CHUNK_GRID = 64
_DECODE_ACTIVITY_TTL_S = 2.5
# Most requests whose resumable prefill chunks share one forward.
_PACKED_PREFILL_MAX_ROWS = 4
_POOL_RELEASE_WAIT_S = 2.0
_POOL_RELEASE_POLL_S = 0.01
_POOL_RELEASE_SLACK_BYTES = 256 * 1024**2
_KEPT_TURN_CACHE_S = 600.0


def _graphics_residual() -> int | None:
    graphics = get_graphics_footprint()
    if graphics <= 0:
        return None
    return (
        graphics
        + get_graphics_footprint_compressed()
        - mx.get_active_memory()
        - mx.get_cache_memory()
    )


def _decode_share_for_floor(row_decode_tps: float | None) -> float:
    """Debt ratio that holds each running row at the rate floor.

    A row at ``row_decode_tps`` needs ``floor / row_decode_tps`` of wall time.
    It never exceeds the fixed share, which also applies before any measurement.
    """
    if not row_decode_tps or row_decode_tps <= 0.0:
        return _DECODE_FAIR_SHARE
    fraction = _DECODE_RATE_FLOOR_TPS / row_decode_tps
    if fraction >= 1.0:
        return _DECODE_FAIR_SHARE
    return min(_DECODE_FAIR_SHARE, fraction / (1.0 - fraction))


def _ceil_to_contended_grid(tokens: int) -> int:
    return -(-tokens // _CONTENDED_CHUNK_GRID) * _CONTENDED_CHUNK_GRID


# Model types whose caches cannot join a multi-row batch yet: Llama 4's
# ChunkedKVCache and Unlimited-OCR's R-SWA ring and DASH caches.
_SERIAL_MODEL_TYPES = frozenset({"llama4", "unlimited-ocr"})


def _serial_model_type(model: Any) -> str | None:
    """Return the model_type in the model/config tree that needs serial requests."""
    seen: set[int] = set()
    stack = [model]
    while stack:
        obj = stack.pop()
        if obj is None:
            continue
        obj_id = id(obj)
        if obj_id in seen:
            continue
        seen.add(obj_id)

        model_type = _get_attr_or_key(obj, "model_type")
        if model_type in _SERIAL_MODEL_TYPES:
            return model_type

        for attr in ("config", "args", "text_config", "language_config", "llm_config"):
            child = _get_attr_or_key(obj, attr)
            if child is not None and not isinstance(
                child, (str, bytes, int, float, bool)
            ):
                stack.append(child)
    return None


class SchedulingPolicy(Enum):
    """Scheduling policy for request ordering."""

    FCFS = "fcfs"  # First-Come-First-Served
    PRIORITY = "priority"  # Priority-based


def _takes_next_prefill_tokens(prefill_model: Any) -> bool:
    """Whether a cache-only prefill hook accepts the next chunk's size."""
    try:
        return "next_prefill_tokens" in inspect.signature(prefill_model).parameters
    except (TypeError, ValueError):
        return False


def _expected_chunk_len(step_size: int, remaining: int, kv_total: int, boundary_enabled: bool, block_size: int, stops: tuple[int | None, ...] = ()) -> int:
    """Size the prefill loops give the next chunk: the step, clamped to the next block boundary."""
    next_n = min(step_size, remaining)
    if boundary_enabled and block_size > 0:
        delta = ((kv_total // block_size) + 1) * block_size - kv_total
        if delta > 0:
            next_n = min(next_n, delta)
    for stop_at in stops:
        if stop_at is not None and kv_total < stop_at:
            next_n = min(next_n, stop_at - kv_total)
    return max(1, next_n)


_HY_V4_PREFILL_FLOOR = 4096


def _glm5_next_prefill_floor() -> int:
    """Return the wide-prefill floor for GLM-5.3 (0 when the host cannot use it).

    Wider chunks require the native sparse MLA path. NAX hosts also need the
    tensor-unit sparse MLA: its attention cost per query does not depend on
    the chunk, so a wider chunk feeds the MoE more rows.
    """
    try:
        from .custom_kernels.attention import fast
        from .custom_kernels.nax import is_nax_available
        from .patches.glm_moe_dsa.sparse_mla_nax import nax_sparse_mla_available
        from .settings import get_system_memory

        if not fast.is_native_available() or not fast.has_symbol(
            "sparse_mla_attention"
        ):
            return 0
        if get_system_memory() < 64 * 1024**3:
            return 0
        if not is_nax_available() or nax_sparse_mla_available():
            return 4096
    except Exception:
        logger.debug("glm5_next prefill floor probe failed", exc_info=True)
    return 0


def _mimo_fused_full_attention() -> bool:
    """True when MiMo's 192/128 full-attention layers run a fused kernel.

    Stock mlx has no fused SDPA for these head dims; the fused route comes
    from ``omlx.utils.fast_attention`` (native kernel when the installed mlx
    supports the dims, else the tensor-unit kernel with padded heads).
    """
    try:
        from .utils import fast_attention
    except ImportError:
        return False
    try:
        if fast_attention._native_mixed_dims_supported(192, 128):
            return True
        return bool(fast_attention._nax_available())
    except Exception:
        return False


@dataclass
class SchedulerConfig:
    """Configuration for the scheduler."""

    # Maximum number of concurrent requests in the batch
    max_num_seqs: int = 256
    # Maximum tokens to process per step (for prefill chunking)
    max_num_batched_tokens: int = 8192
    # Scheduling policy
    policy: SchedulingPolicy = SchedulingPolicy.FCFS
    # BatchGenerator settings (passed directly to mlx-lm)
    completion_batch_size: int = 32
    # Per-forward embedding input chunk size
    embedding_batch_size: int = 32
    prefill_step_size: int = 2048
    # When True, long prefills are processed one chunk per step() call,
    # interleaved with decode steps for already-running requests. This
    # reduces TTFT for concurrent requests but adds per-step overhead.
    chunked_prefill: bool = False
    # When True, the memory guard never shrinks prefill chunks: admission
    # charges the full prefill_step_size and prompts that would only fit
    # via throttled floor-size chunks are rejected upfront instead.
    prefill_speed_priority: bool = False
    # When True (default), prefill yields GPU time to running decodes:
    # prompts are force-chunked under contention, chunks are capped while
    # any engine decodes, and each chunk accrues a decode time debt repaid
    # before the next chunk. Inert while nothing is decoding.
    decode_fairness: bool = True
    # When True, own-engine debt shrinks while running rows stay above the floor.
    adaptive_decode_share: bool = True
    # Set by the engine when MoE expert offload wrapped the model.
    moe_offload_active: bool = False

    # Paged cache settings (internal defaults)
    paged_cache_block_size: int = 256  # Tokens per block
    max_cache_blocks: int | None = (
        None  # Auto-calculated from available KV cache memory
    )
    initial_cache_blocks: int = (
        256  # Starting blocks (grows dynamically to max_cache_blocks)
    )

    # paged SSD cache settings (oMLX only supports paged SSD-based caching)
    # When paged_ssd_cache_dir is set, oMLX stores KV cache on paged SSD for prefix reuse.
    # When None, no oMLX caching (mlx-lm BatchGenerator manages KV internally).
    paged_ssd_cache_dir: str | None = (
        None  # Path for paged SSD cache storage (None = disabled)
    )
    hot_cache_only: bool = False
    cache_compression: bool = False
    # When True (and the hot cache is enabled), every saved block is kept in
    # RAM *and* persisted to SSD immediately, instead of deferring the SSD
    # write to hot-cache eviction or shutdown.
    hot_cache_write_through: bool = False
    paged_ssd_cache_max_size: int = 100 * 1024 * 1024 * 1024  # 100GB default
    paged_ssd_cache_auto_size: bool = False
    hot_cache_max_size: int = 0  # In-memory hot cache size in bytes (0 = disabled)
    hot_cache_budget: Any | None = None  # Shared process-wide hot cache budget
    # Store top-level ArraysCache recurrent state as SSD sidecars while the
    # ordinary block retains only KV/sliceable payloads.
    gdn_ssd_split_enabled: bool = False
    gdn_ssd_pending_max_bytes: int = 512 * 1024 * 1024
    gdn_sidecar_state_dtype: str = "fp32"

    # Model identification (for cache isolation between different models)
    model_name: str = ""  # OpenAI API model name (e.g., "mlx-community/Llama-3.2-3B")
    model_path: str = ""  # Filesystem path to the model (e.g., "/cache/models--Org--Name/snapshots/abc123")

    # GC/cleanup settings (memory optimization)
    gc_cleanup_interval: int = 0  # Steps between gc.collect() calls (0=disabled)
    mlx_cache_cleanup_interval: int = 512  # Steps between mx.clear_cache() calls


@dataclass
class SchedulerOutput:
    """
    Output from a scheduling step.

    Contains information about what was scheduled and results.
    """

    # Requests scheduled in this step
    scheduled_request_ids: list[str] = field(default_factory=list)
    # Total tokens scheduled
    num_scheduled_tokens: int = 0
    # Requests that finished in this step
    finished_request_ids: set[str] = field(default_factory=set)
    # Request outputs (tokens generated)
    outputs: list[RequestOutput] = field(default_factory=list)
    # Internal signal consumed by EngineCore; not part of any API response.
    prefill_eviction_request: PrefillEvictionRequest | None = None
    # Whether any work was done
    has_work: bool = False
    # Whether this step ran a chunked-prefill forward. EngineCore ends a
    # decode burst after a slow one so queued admissions run first.
    ran_prefill_chunk: bool = False


class _ResumedStopSequences:
    """Hands a requeued row's live stop matcher to its next generation batch.

    GenerationBatch calls ``matcher()`` once per inserted row, so returning the
    saved matcher keeps a partly matched stop sequence across the requeue.
    """

    def __init__(self, matcher: Any) -> None:
        self._matcher = matcher

    def matcher(self) -> Any:
        return self._matcher


def select_boundary_terminal(
    snapshot_counts: Collection[int],
    total_tokens: int,
    block_size: int,
    *,
    stop_at: int,
    shared_ends: Container[int],
    system_tail: bool,
) -> tuple[int, bool, list[int]] | None:
    """Pick the boundary snapshot a store of ``total_tokens`` tokens ends on.

    The newest snapshot wins, whether block-aligned or a tail off the block
    grid. A tail at a shared end (system prefix or branch point) competes only
    with ``system_tail``, any other tail only without it. A ``stop_at``
    marker inside the sequence caps the count. Returns ``(token_count,
    is_tail, aligned_counts)``, or None when no snapshot qualifies.
    """
    limit = stop_at if 0 < stop_at < total_tokens else total_tokens
    aligned = sorted(
        tc for tc in snapshot_counts if 0 < tc <= limit and tc % block_size == 0
    )
    tails = [
        tc
        for tc in snapshot_counts
        if 0 < tc <= limit
        and tc % block_size != 0
        and (tc in shared_ends) == system_tail
    ]
    if not aligned and not tails:
        return None
    latest_aligned = aligned[-1] if aligned else 0
    latest_tail = max(tails, default=0)
    if latest_tail > latest_aligned:
        return latest_tail, True, aligned
    return latest_aligned, False, aligned


def paged_cache_block_size(
    caches: list[Any],
    block_size: int,
    prefill_step_size: int,
    *,
    rotating_block: int = 0,
    rotating_floor: int = 0,
    arrays_floor: int = 0,
) -> int:
    """Return the paged-cache block size for a model whose ``make_cache()``
    returns ``caches``.

    A block holds whole rotating windows: the smallest multiple of the window
    from 512 to 1024 tokens, or of ``rotating_block`` tokens when given
    (``rotating_floor`` when it is larger and a multiple of the window).
    Without a window, ArraysCache layers raise the block to at least 2048
    tokens, the prefill step and ``arrays_floor``, so that prefill runs the
    same forwards with the cache on and off. Raises ValueError when the
    layers use more than one window size.
    """
    windows: set[int] = set()
    for cache in caches:
        Scheduler._collect_rotating_window_sizes(cache, windows)
    if not windows:
        if any(Scheduler._cache_tree_has_arrays_cache(cache) for cache in caches):
            return max(
                block_size,
                Scheduler._ARRAYS_CACHE_BLOCK_SIZE,
                prefill_step_size,
                arrays_floor,
            )
        return block_size
    if len(windows) > 1:
        raise ValueError(
            "Multiple RotatingKVCache window sizes detected "
            f"({sorted(windows)}). Set a single aligned block size or "
            "disable paged cache for this model."
        )
    window = windows.pop()
    lo, hi = (
        (rotating_block, rotating_block)
        if rotating_block
        else (Scheduler._ROTATING_BLOCK_SIZE_MIN, Scheduler._ROTATING_BLOCK_SIZE_MAX)
    )
    if rotating_floor > hi and rotating_floor % window == 0:
        lo = hi = rotating_floor
    if window >= lo:
        return window
    target = -(-lo // window) * window
    return target if target <= hi else max(hi // window * window, window)


def system_prefix_end(request: Request, block_size: int) -> int:
    """Return where the request's shared system prefix ends, or 0.

    The end counts only off the block grid and before the generation prompt.
    A prompt may differ from ``system_prefix_ids`` in up to four trailing
    header tokens, which merge with the user text when tokenized together.
    """
    prefix_ids = getattr(request, "system_prefix_ids", None)
    token_ids = getattr(request, "prompt_token_ids", None)
    if not prefix_ids or not token_ids or block_size <= 0:
        return 0
    n = len(prefix_ids)
    if list(token_ids[:n]) != list(prefix_ids):
        n = Scheduler._common_prefix_len(prefix_ids, token_ids)
        if len(prefix_ids) - n > 4:
            return 0
    limit = getattr(request, "generation_prompt_start", 0) or len(token_ids) - 1
    return n if 0 < n < limit and n % block_size else 0


def junction_end(
    request: Request, branch: int, block_size: int, min_tokens: int
) -> int:
    """Return where the request leaves a stored prompt it shares ``branch``
    tokens with, or 0.

    Prefill stops there to store a shared tail when that saves at least
    ``min_tokens`` re-prefill tokens over the cached prefix and the branch
    lies off the block grid, before the generation prompt.
    """
    limit = (
        getattr(request, "generation_prompt_start", 0)
        or len(request.prompt_token_ids or []) - 1
    )
    if (
        branch - (request.cached_tokens or 0) < min_tokens
        or branch % block_size == 0
        or branch >= limit
    ):
        return 0
    return branch


def opened_think_end(
    prompt_token_ids: list[int],
    start_ids: list[int] | tuple[int, ...],
    end_ids: list[int] | tuple[int, ...],
    marker_pairs: dict[int, int] | None = None,
    turn_start: int | None = None,
) -> tuple[int, ...] | None:
    """Return the end marker of the think block the prompt leaves open, or None.

    With ``marker_pairs`` (start token -> end token), the last of the final
    three tokens that is a marker decides. Otherwise the last ``start_ids``
    among the final tokens opens a block unless ``end_ids``, or the first
    token of an ``end_ids`` cut short by the prompt end, follows it. Given
    ``turn_start``, that search spans from that index instead of the tail.
    """
    if marker_pairs:
        for token in reversed(prompt_token_ids[-3:]):
            if token in marker_pairs.values():
                return None
            if token in marker_pairs:
                return (marker_pairs[token],)
        return None
    start, end = list(start_ids), list(end_ids)
    if not start:
        return None
    tail = (
        list(prompt_token_ids[turn_start:])
        if turn_start is not None
        else list(prompt_token_ids[-max(3, len(start) + 2) :])
    )
    for index in range(len(tail) - len(start), -1, -1):
        if tail[index : index + len(start)] == start:
            after = tail[index + len(start) :]
            break
    else:
        return None
    if after and end:
        if len(after) >= len(end):
            if any(
                after[i : i + len(end)] == end for i in range(len(after) - len(end) + 1)
            ):
                return None
        elif end[0] in after:
            return None
    return tuple(end)


class _BoundarySnapshotProvider:
    """Dict-like loader for extracted boundary snapshots.

    Used by ``store_cache()`` to load snapshots from SSD one block at a time
    or serve pre-extracted in-memory snapshots. In-memory snapshots must already
    be in the ``_extract_cache_states`` dict format so this provider can be used
    safely from the async store-cache worker without touching raw MLX cache
    objects on the wrong thread.
    """

    def __init__(
        self,
        store: Any,  # Optional[BoundarySnapshotSSDStore]
        request_id: str,
        valid_tcs: list[int],
        in_memory_snapshots: dict[int, Any],
        paged_ssd_manager: Any | None = None,
        tail_terminal_token_count: int | None = None,
        extra_tail_token_count: int | None = None,
        extra_tail_snapshot: Any | None = None,
    ) -> None:
        self._store = store
        self._request_id = request_id
        self._valid_tcs = set(valid_tcs)
        self._in_memory = in_memory_snapshots
        self._paged_ssd_manager = paged_ssd_manager
        # Set when the stored sequence ends on a tail snapshot, not a boundary.
        self.tail_terminal_token_count = tail_terminal_token_count
        # A shallower tail stored beside the terminal (the generation-prompt
        # tail under a deeper completion tail); not a block boundary itself.
        self.extra_tail_token_count = extra_tail_token_count
        self._extra_tail_snapshot = extra_tail_snapshot
        self.keep_staged_files = False

    def __contains__(self, tc: int) -> bool:
        return tc in self._valid_tcs

    def __getitem__(self, tc: int) -> Any:
        snap = self._in_memory.get(tc)
        if snap is not None:
            return snap
        if self._store is not None:
            with _mx_buffer_access_lock:
                return self._store.load(self._request_id, tc)
        return None

    def release(self, tc: int) -> None:
        """Delete the staged snapshot of a boundary whose block is stored."""
        if self._store is not None and not self.keep_staged_files:
            self._store.discard(self._request_id, tc)

    def keys(self):
        return self._valid_tcs

    def __len__(self) -> int:
        return len(self._valid_tcs)

    def __bool__(self) -> bool:
        return bool(self._valid_tcs)

    def iter_in_memory_extracted(self):
        """Yield pre-extracted in-memory snapshots for pre-evaluation."""
        for tc in sorted(self._valid_tcs):
            snap = self._in_memory.get(tc)
            if snap is not None:
                yield snap
        if self._extra_tail_snapshot is not None:
            yield self._extra_tail_snapshot

    def extra_tail_provider(self) -> "_BoundarySnapshotProvider | None":
        """Provider for the generation-prompt tail stored beside the terminal."""
        tc = self.extra_tail_token_count
        if tc is None:
            return None
        snapshot = self._extra_tail_snapshot
        if snapshot is None and self._store is not None:
            snapshot = self._store.load(self._request_id, tc)
        if snapshot is None:
            return None
        provider = _BoundarySnapshotProvider(
            store=self._store,
            request_id=self._request_id,
            valid_tcs=[tc],
            in_memory_snapshots={tc: snapshot},
            paged_ssd_manager=self._paged_ssd_manager,
            tail_terminal_token_count=tc,
        )
        provider.keep_staged_files = self.keep_staged_files
        return provider

    def staged_snapshot(self, token_count: int) -> Path | None:
        return self._store and self._store._file_path(self._request_id, token_count)

    def commit_gdn_checkpoint(
        self,
        token_count: int,
        source_block_hash: bytes,
        *,
        layer_cache_types: list[str] | None,
        layer_meta_states: list[Any] | None,
        model_name: str,
        block_size: int,
    ) -> bool:
        """Promote one request-local boundary snapshot to durable sidecar storage."""
        if self._store is None or self._paged_ssd_manager is None:
            return False
        staged_path = self._store.take_staged_file(
            self._request_id, token_count, keep=self.keep_staged_files
        )
        if staged_path is None:
            return False
        try:
            signature_builder = getattr(
                self._paged_ssd_manager, "gdn_cache_signature_for", None
            )
            if not callable(signature_builder):
                signature_builder = self._paged_ssd_manager.cache_signature_for
            signature = signature_builder(
                model_name=model_name,
                num_layers=len(layer_cache_types or []),
                block_size=block_size,
                layer_cache_types=layer_cache_types or [],
            )
            committed = self._paged_ssd_manager.commit_gdn_checkpoint_file(
                source_block_hash,
                staged_path,
                token_count=token_count,
                model_name=model_name,
                cache_signature=signature,
                block_size=block_size,
            )
            if committed is None:
                with suppress(OSError):
                    staged_path.unlink()
            return committed is not None
        except Exception:
            with suppress(OSError):
                staged_path.unlink()
            return False

    @classmethod
    def stage_and_commit(
        cls,
        *,
        store: Any,
        paged_ssd_manager: Any,
        request_id: str,
        token_count: int,
        snapshot: list[dict[str, Any]],
        source_block_hash: bytes,
        layer_cache_types: list[str] | tuple[str, ...] | None,
        layer_meta_states: list[Any] | None,
        model_name: str,
        block_size: int,
    ) -> bool:
        """Stage one extracted recurrent snapshot and promote it to a sidecar."""
        if store is None or paged_ssd_manager is None:
            return False
        if not store.save(
            request_id,
            token_count,
            snapshot,
            lambda extracted: (extracted, None),
            block_size=block_size,
        ):
            return False
        provider = cls(
            store=store,
            request_id=request_id,
            valid_tcs=[token_count],
            in_memory_snapshots={},
            paged_ssd_manager=paged_ssd_manager,
        )
        return provider.commit_gdn_checkpoint(
            token_count,
            source_block_hash,
            layer_cache_types=list(layer_cache_types or []),
            layer_meta_states=layer_meta_states,
            model_name=model_name,
            block_size=block_size,
        )


class Scheduler:
    """
    Scheduler for continuous batching using mlx-lm BatchGenerator.

    This scheduler manages the lifecycle of requests:
    1. Requests arrive and are added to the waiting queue
    2. Scheduler moves requests from waiting to running (via BatchGenerator)
    3. BatchGenerator processes all running requests together
    4. Finished requests are removed and outputs returned

    .. note::

       ``_DEFERRED_CLEAR_DELAY`` controls how many generation steps to wait
       after the last request completion before calling ``mx.clear_cache()``.
       Immediate clearing races with IOKit's asynchronous ``completeMemory()``
       callbacks, causing 'prepare count underflow' kernel panics (#435).
       8 steps (~10-40 ms at typical generation speeds) gives IOKit ample
       time to process those callbacks while still reclaiming Metal buffers
       fast enough to prevent TTFT spikes (#411).

    The key insight is that mlx-lm's BatchGenerator already implements
    continuous batching at the token level, so we use it as the backend.
    """

    _DEFERRED_CLEAR_DELAY: int = 8
    _kept_turn_cache: _KeptTurnCache | None = None
    _GENERATION_OVERFLOW_PATTERN = "__next_prime overflow"
    _MAX_GENERATION_OVERFLOW_RETRIES = 1
    _v41_cache = False

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        config: SchedulerConfig | None = None,
        stream: Any | None = None,
    ):
        """
        Initialize the scheduler.

        Args:
            model: The MLX model
            tokenizer: The tokenizer
            config: Scheduler configuration
            stream: Optional mx.Stream for this engine. Falls back to the
                module-level _default_generation_stream when not provided.
        """
        self.model = model
        # Deep-copy the tokenizer so the scheduler owns an independent Rust
        # tokenizer backend.  Without this, concurrent access from the asyncio
        # event loop (encode/apply_chat_template in engine handlers) and the
        # MLX executor thread (scheduler.step) causes
        # "RuntimeError: Already borrowed" from the HuggingFace tokenizers
        # Rust RefCell.  See: https://github.com/huggingface/tokenizers/issues/537
        self.tokenizer = copy.deepcopy(tokenizer)
        self.model._omlx_copy_tokenizer = self.tokenizer
        self.config = copy.copy(config) if config else SchedulerConfig()
        self._stream = stream if stream is not None else _default_generation_stream
        serial_model_type = _serial_model_type(model)
        self._serialize_requests = serial_model_type is not None
        if self._serialize_requests and self.config.max_num_seqs > 1:
            logger.info(
                "%s detected; serializing requests because its KV cache "
                "does not support multi-row batching yet",
                serial_model_type,
            )

        # Load additional EOS tokens from generation_config.json.
        # Some models (e.g. GLM-4.6V) define multiple EOS tokens there
        # that are not in tokenizer.eos_token_id.
        self._generation_config_eos: set[int] | None = (
            self._load_generation_config_eos()
        )

        # Load generation_config.suppress_tokens once and apply them on every
        # sampling path. Gemma 4 uses this to suppress multimodal close markers.
        self._model_suppress_tokens: set[int] = self._load_model_suppress_tokens()
        if _masks_suppress_tokens(self.model):
            self.model.suppress_token_ids = tuple(sorted(self._model_suppress_tokens))

        # Compute model-specific prefill geometry before aligning paged-cache
        # boundaries. ArraysCache snapshots materialize recurrent GDN state at
        # every block boundary, so a boundary narrower than the effective
        # prefill step changes cache-ON from one forward into multiple forwards.
        self._qwen35_prefill_floor = self._detect_qwen35_prefill_floor()
        self._qwen4_wide_prefill_step = self._detect_qwen4_wide_prefill_step()
        self._groups_offloaded_experts = (
            self.config.moe_offload_active
            and getattr(model, "model_type", None) == "mistral_large5"
        )
        # A narrow first chunk lets the next chunk's PLE gather overlap GPU
        # work, but with offloaded experts it costs one more full expert stream.
        self._qwen4_wide_first_chunk = bool(self._qwen4_wide_prefill_step) and (
            self.config.moe_offload_active or not self._qwen4_ple_gathers_ahead()
        )

        self._align_paged_cache_block_size()

        # TurboQuant KV cache (set by engine if model_settings has it enabled)
        self._turboquant_kv_bits: float | None = None
        self._turboquant_kv_scheme = "turboquant"
        self._turboquant_skip_last: bool = True
        # Memoized MLA-architecture detection (see _model_uses_mla / #1613).
        self._mla_model: bool | None = None
        self._mla_latent_model: bool | None = None
        self._glm_dsa_adaptive_prefill = None
        try:
            from .patches.glm_moe_dsa.generate_patch import (
                _glm_dsa_adaptive_prefill_config,
            )

            self._glm_dsa_adaptive_prefill = _glm_dsa_adaptive_prefill_config(
                model, self.config.prefill_step_size
            )
        except Exception:
            logger.debug("GLM DSA adaptive prefill config unavailable", exc_info=True)
        if self._glm_dsa_adaptive_prefill is not None:
            logger.info(
                "GLM DSA adaptive scheduler prefill enabled: step=%d after=%d "
                "min_remaining=%d",
                self._glm_dsa_adaptive_prefill.step_size,
                self._glm_dsa_adaptive_prefill.after,
                self._glm_dsa_adaptive_prefill.min_remaining,
            )
        self._minimax_m3_adaptive_prefill = None
        try:
            from .patches.minimax_m3.generate_patch import (
                _minimax_m3_adaptive_prefill_config,
            )

            self._minimax_m3_adaptive_prefill = _minimax_m3_adaptive_prefill_config(
                model,
                self.config.prefill_step_size,
                getattr(self.config, "model_name", None),
            )
        except Exception:
            logger.debug(
                "MiniMax M3 adaptive prefill config unavailable", exc_info=True
            )
        if self._minimax_m3_adaptive_prefill is not None:
            logger.info(
                "MiniMax M3 adaptive scheduler prefill enabled: step=%d after=%d "
                "min_remaining=%d",
                self._minimax_m3_adaptive_prefill.step_size,
                self._minimax_m3_adaptive_prefill.after,
                self._minimax_m3_adaptive_prefill.min_remaining,
            )

        # Request management - following vLLM's design
        self.waiting: deque[Request] = deque()  # Waiting queue (FCFS)
        self.running: dict[str, Request] = {}  # Running requests by ID
        # Chunked prefill queue: requests whose prefill spans multiple steps.
        # Populated when chunked_prefill=True and prompt exceeds prefill_step_size.
        self.prefilling: deque[Request] = deque()
        self._chunk_prefilled_tokens = 0
        self._lora_switch: AdapterSwitch | None = None
        self._prefill_states: dict[str, _PrefillState] = {}
        # Prefill Accelerator session for this model (see attach_prefill_helper).
        self._prefill_helper = None
        self._prefill_helper_retry: Callable[[], None] | None = None
        # Packed prefill: "" once the model is known to be unsupported.
        self._packed_prefill_family: str | None = None
        self._packed_prefill_disabled: str | None = None
        self._packed_min_row_tokens: int | None = None
        self._packed_prefill_stats = {
            "forwards": 0,
            "rows": 0,
            "tokens": 0,
            "max_rows": 0,
            "failures": 0,
        }
        self.requests: dict[str, Request] = {}  # All requests by ID
        self.finished_req_ids: set[str] = set()  # Recently finished
        self._generation_overflow_recovery_ids: set[str] = set()
        # Memory-pressure requeue. ProcessMemoryEnforcer sets the flag on the
        # asyncio thread and step() drains it; requeued ids are re-admitted one
        # at a time until they leave the scheduler.
        self._pending_memory_requeue = False
        self._memory_requeue_ids: set[str] = set()

        # Thread-safe set for deferred aborts (main thread → executor thread)
        # CPython GIL guarantees set.add() and `x in set` are atomic.
        self._pending_abort_ids: set[str] = set()
        # Client cancels whose computed prefix is stored before the abort.
        self._abort_keep_cache_ids: set[str] = set()

        # Deferred between-turn Metal reclaim, requested by the (asyncio-thread)
        # ProcessMemoryEnforcer under pinned-model memory pressure. A bare bool
        # is GIL-atomic to set; it is drained on the inference thread at the top
        # of step() (same cross-thread idiom as _pending_abort_ids) because the
        # enforcer must never touch Metal directly.
        self._pending_reclaim_request: bool = False

        # Set by ProcessMemoryEnforcer.request_pressure_reclaim() when memory
        # pressure is hard. Unlike _pending_reclaim_request (idle-gated), this
        # drains at the next step boundary even under load — the pressure
        # shrink has already dropped hot-cache refs and _sync_and_clear_cache
        # synchronizes in-flight work before clearing, so it is safe
        # mid-decode. GIL-atomic flag; the enforcer never touches Metal
        # directly.
        self._pending_pressure_clear: bool = False

        # Lock-free admin snapshot. Published at the end of each step() while
        # the engine thread is the sole writer of running/waiting; the admin
        # endpoint reads the dict reference atomically (GIL) and never iterates
        # the live mutable structures.
        self._admin_snapshot: dict[str, Any] = {
            "running_by_id": {},
            "waiting": [],
        }

        # Memory limits for inline prefill checking.
        # Set by ProcessMemoryEnforcer; propagated to BatchGenerator.
        self._memory_limit_bytes: int = 0  # soft limit (dynamic, jittery)
        self._memory_hard_limit_bytes: int = 0  # dynamic ceiling (throttle target)
        # Hard watermark (ceiling * hard_threshold) — the line whose crossing
        # makes the enforcer abort active requests. Propagated so the
        # client-facing abort message can name the threshold that actually
        # tripped instead of the ceiling above it (issue #2321).
        self._memory_hard_watermark_bytes: int = 0
        # Stable physical cap = min(static_ceiling, metal_cap). Used ONLY to
        # abort an in-flight prefill, so a transient dynamic-ceiling dip can't
        # kill a near-complete request that actually fits. 0 => fall back to
        # _memory_hard_limit_bytes (pre-propagation / old enforcer).
        self._memory_abort_limit_bytes: int = 0
        # Last mx.get_active_memory() sample taken on this scheduler's MLX
        # executor thread. The background memory enforcer reads this cached
        # value during active decode instead of touching MLX/Metal directly.
        self._last_mlx_active_memory_bytes: int = 0
        self._last_mlx_cache_memory_bytes: int = 0
        self._last_mlx_active_memory_at: float = 0.0
        # Component ceilings — propagated alongside the hard limit so the
        # rejection-path error message can identify which constraint is
        # binding and suggest the right remedy (close apps / raise tier /
        # raise iogpu.wired_limit_mb / reduce context). 0 = not set yet.
        self._memory_static_ceiling_bytes: int = 0
        self._memory_metal_cap_raw_bytes: int = 0
        self._memory_dynamic_ceiling_bytes: int = 0
        self._memory_metal_cap_bytes: int = 0
        self._memory_hot_cache_reserved_bytes: int = 0
        # Tier name propagated alongside the breakdown. For ``custom`` the
        # "dynamic" ceiling is the user-pinned ``custom_ceiling_bytes``
        # rather than computed reclaimable memory, so the advice ladder
        # must steer the user to that knob instead of "close other apps".
        self._memory_guard_tier: str = "balanced"
        self._prefill_memory_guard: bool = False  # set by ProcessMemoryEnforcer
        # Set to True by ProcessMemoryEnforcer when phys_footprint crosses
        # soft_threshold. Schedulers stop admitting new prefills while this is
        # set; in-flight requests proceed.
        self._admission_paused: bool = False
        # Adaptive prefill throttle params, propagated from enforcer.
        # Until set, _adaptive_chunk_size is a no-op (returns requested as-is).
        self._prefill_headroom_safety: float = self._PREFILL_HEADROOM_SAFETY
        self._prefill_safe_zone_ratio: float = 0.80
        self._prefill_min_chunk_tokens: int = 256
        self._prefill_abort_margin: float = self._PREFILL_ABORT_MARGIN
        # Prefill Priority (global setting, live-toggled by the admin API):
        # False = "context" (default) — throttle shrinks chunks to fit the
        # largest possible prompt; True = "speed" — never shrink, charge
        # admission at full step size, abort what does not fit at speed.
        self._prefill_speed_priority: bool = bool(
            getattr(self.config, "prefill_speed_priority", False)
        )
        # Decode fairness (live-toggled by the admin API): prefill yields
        # GPU time to running decodes. The debt is the wall-clock the next
        # decode steps must consume before another prefill chunk may run.
        self._decode_fairness: bool = bool(
            getattr(self.config, "decode_fairness", True)
        )
        self._adaptive_decode_share: bool = bool(
            getattr(self.config, "adaptive_decode_share", True)
        )
        self._decode_time_owed_s: float = 0.0
        self._row_decode_tps: float | None = None
        self._row_decode_acc: list[float] = [0.0, 0.0]
        self._prefill_hold_until: float = 0.0
        self._admit_prefill_next: bool = False
        # Chunked-prefill forwards run so far; step() reports whether it ran one.
        self._prefill_forwards: int = 0
        # Measured throughputs feeding the adaptive fairness constants.
        # Best-observed prefill tok/s sizes the contended chunk (stall-time
        # target): contended chunks only measure SLOWER, so a running max
        # cannot feed back into ever-smaller caps the way an EMA does. The
        # solo/contended decode EMAs are observability — they verify the
        # share guarantee (contended ~= share/(1+share) of solo) without
        # steering it; rates are bucketed over >=100ms of decode wall time
        # because MTP queue-pop steps emit in microseconds.
        self._prefill_tps_best: float | None = None
        self._solo_decode_tps_ema: float | None = None
        self._contended_decode_tps_ema: float | None = None
        self._decode_rate_acc: dict[bool, list[float]] = {
            False: [0.0, 0.0],
            True: [0.0, 0.0],
        }
        self._fairness_contended_samples: int = 0
        _model_label = ""
        if config is not None and config.model_name:
            _model_label = config.model_name
        self._decode_activity_key: str = f"{_model_label}:{id(self):x}"
        # Requests that already emitted the INFO throttle notice. The per-chunk
        # shrink log is DEBUG, so a throttled prefill used to be silent at the
        # default level even while it ran an order of magnitude slower; one
        # line per request keeps that visible without a line per chunk.
        self._throttle_notified_requests: set[str] = set()
        self._pending_prefill_eviction_request: PrefillEvictionRequest | None = None
        self._memory_admission_blocked_request_id: str | None = None
        self._memory_admission_blocked_since: float = 0.0
        self._store_cache_admission_blocked_request_id: str | None = None
        self._store_cache_admission_blocked_since: float = 0.0
        # EWMA estimator of per-token chunk transient bytes, used by
        # _adaptive_chunk_size in the caution zone. Owned per-scheduler.
        _tracker_model_id = ""
        if config is not None and config.model_name:
            _tracker_model_id = config.model_name
        self._prefill_transient_tracker = PrefillTransientTracker(
            model_id=_tracker_model_id
        )
        # (pool bytes, tokens) left by the last prefill chunk until a clear.
        self._prefill_chunk_pool: tuple[int, int] | None = None
        self._pool_release: tuple[float, int] | None = None
        # One-shot probe of the GDN/Mamba fixed recurrent-state footprint,
        # armed by _set_model_info_for_monitor when ArraysCache layers exist
        # and taken after the first prefill chunk's eval.
        self._fixed_state_measure_armed: bool = False
        self._fixed_state_recorded: bool = False
        # SpecPrefill: draft model for attention-based sparse prefill
        self._specprefill_draft_model: Any | None = None
        self._specprefill_default_keep_pct: float | None = None
        self._specprefill_default_threshold: int | None = None
        self._specprefill_default_enabled = False
        self._draft_paged_ssd_cache_manager: Any | None = None
        self._draft_prefix_cache: Any | None = None
        # Track active specprefill request for RoPE cleanup
        self._specprefill_active_request_id: str | None = None

        # DEBUG-only prefix-cache divergence probe (issue #1003): recent
        # stored cache sequences, so a miss can be traced to the exact
        # token where the new prompt diverges from what was cached.
        # Always maintained (int32 arrays, maxlen=4) so large re-prefills
        # can log their divergence point at INFO (#2333).
        self._cache_probe_seqs: deque[tuple[str, array | list[int], _CacheKeys]] = (
            deque(maxlen=4)
        )

        # Hybrid models whose recurrent state is REBOUND per decode step
        # (ArraysCache/SizedArraysCache: MiniMax, Qwen3.5-Next, GLM-5.3, ...)
        # never materialize those states through mx.async_eval alone. The
        # unevaluated per-step chain pins every intermediate Metal buffer,
        # and the allocator's per-process resource count (499,000 buffers)
        # is exhausted long before any byte limit — the
        # "[metal::malloc] Resource limit (499000) exceeded" failure (#3226).
        # Periodic materialization collapses the chain; enable it for every
        # ArraysCache hybrid, not just MiniMax.
        model_name_lower = (self.config.model_name or "").lower()
        self._decode_eval_kv_cache_interval: int = (
            256
            if "minimax" in model_name_lower
            or self._model_has_arrays_cache()
            or self._detect_pooling_cache()
            else 0
        )
        self._row_steps_since_kv_cache_eval: int = 0
        if self._decode_eval_kv_cache_interval > 0:
            logger.info(
                "Decode KV cache materialization interval set to %d row steps",
                self._decode_eval_kv_cache_interval,
            )

        # VLM MTP: gemma4_assistant drafter attached by VLMBatchedEngine.
        # When set, eligible requests bypass mlx-lm BatchGenerator for decode
        # and run through mlx-vlm's _mtp_rounds round loop instead.
        self._vlm_mtp_drafter: VLMMTPDrafter | None = None
        # Active vlm_mtp decode generators keyed by synthesized negative uid
        # (negative to make collision with BatchGenerator uids impossible).
        self._vlm_mtp_active: dict[int, _VLMMTPDecodeState] = {}
        self._vlm_mtp_next_uid: int = -1
        # Per-request settings snapshot for vlm_mtp routing (block size etc.).
        # Injected by VLMBatchedEngine.set_vlm_mtp_drafter alongside the drafter.
        self._vlm_mtp_draft_block_size: int | None = None

        # Phase timing instrumentation for cache-on overhead diagnostics.
        # Accumulated wall-time per phase + invocation count, dumped at request
        # end or via get_phase_stats(). Adds ~100ns per measurement.
        self._phase_total_ms: dict[str, float] = defaultdict(float)
        self._phase_count: dict[str, int] = defaultdict(int)

        # Async store_cache executor (G2-async). Offloads the post-finish
        # bulk memcpy (28GB+ per 32k request) off the inference thread so
        # response streaming isn't blocked by it.
        self._store_cache_executor: concurrent.futures.ThreadPoolExecutor | None = None
        # Gate that caps in-flight store-cache submissions. Set only when
        # tiered cache is enabled (alongside _store_cache_executor).
        self._store_cache_gate: _StoreCacheGate | None = None
        # Pending (uid, request_id, future) entries waiting for async store
        # to finish before batch_generator.remove() can safely run. Drained
        # at the start of every step.
        self._pending_async_removes: deque = deque()
        # Track in-flight store futures per request_id for lookup wait /
        # shutdown wait.
        self._inflight_store_futures: dict[str, concurrent.futures.Future] = {}
        self._inflight_store_info: dict[str, _InflightStoreInfo] = {}
        # Admission-only cache freshness waits. A waiting request can pause at
        # the front of the queue for a relevant in-flight store without
        # blocking the scheduler step that continues existing decode/prefill.
        self._cache_freshness_waits: dict[str, _CacheFreshnessWait] = {}
        self._ssd_prefetches: dict[str, _SsdPrefetch | None] = {}
        self._ssd_prefetch_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._ssd_prefetch_stop = threading.Event()
        self._prefix_cache_prepared: set[str] = set()

        # Mapping between our request IDs and BatchGenerator UIDs
        self.request_id_to_uid: dict[str, int] = {}
        self.uid_to_request_id: dict[int, str] = {}

        # BatchGenerator - the actual batching engine
        self.batch_generator: BatchGenerator | None = None
        self._current_sampler_params: tuple | None = None
        # Boundary cache snapshots for stateful non-sliceable caches (e.g., ArraysCache).
        # request_id -> {token_count -> snapshot_cache_or_None}
        # Multiple snapshots per request to support per-block ArraysCache state storage.
        # Values are None when offloaded to SSD via _boundary_snapshot_store.
        self._boundary_cache_snapshots: dict[str, dict[int, Any]] = {}
        # Lazy detection flag: True/False once determined, None before first check.
        self._boundary_snapshot_required: bool | None = None
        # SSD store for offloading boundary snapshots (initialized in _init_tiered_cache).
        self._boundary_snapshot_store: BoundarySnapshotSSDStore | None = None
        self._boundary_snapshot_diagnostics = BoundarySnapshotDiagnostics()

        # paged SSD cache for KV state persistence (oMLX only supports paged SSD-based caching)
        self.paged_cache_manager: PagedCacheManager | None = None
        self.block_aware_cache: BlockAwarePrefixCache | None = None
        self.paged_ssd_cache_manager: PagedSSDCacheManager | None = None
        self._cache_rate_tracker = CacheRateTracker()
        self._last_prefix_cache_lookup: dict[str, Any] | None = None
        # Prefill-peak estimator used by ``_preflight_memory_check`` /
        # ``preflight_or_raise``. Only the estimator path is exercised
        # here (it reads head_dim / num_layers / num_kv_heads via
        # ``set_model_info`` below); ``eviction_enabled=False`` so the
        # monitor does not gate on ``max_kv_cache_memory`` — paged SSD
        # mode never wants this monitor making eviction decisions, and
        # we have no real value to pass for that field at this point.
        #
        # This auto-init was wired up in b6a69c4 then silently dropped
        # by an upstream merge (same pattern as ``preflight_or_raise``
        # in d40ab80). Without it the guard short-circuits at the
        # ``memory_monitor is None`` gate for every request — Pi prompts
        # that should be rejected by the configured hard limit instead
        # sail straight into chunked prefill and OOM at the Metal cap.
        if MemoryMonitor is not None:
            self.memory_monitor: MemoryMonitor | None = MemoryMonitor(
                max_kv_cache_memory=None,
                eviction_enabled=False,
            )
            self._set_model_info_for_monitor()
        else:
            self.memory_monitor: MemoryMonitor | None = None

        # Initialize paged SSD cache if paged_ssd_cache_dir is specified
        if self.config.paged_ssd_cache_dir:
            # Calculate max_blocks automatically if not specified
            if self.config.max_cache_blocks is not None:
                max_blocks = self.config.max_cache_blocks
            else:
                max_blocks = self._calculate_max_blocks()

            # Initialize paged cache manager for block metadata
            self.paged_cache_manager = PagedCacheManager(
                block_size=self.config.paged_cache_block_size,
                max_blocks=max_blocks,
                model_name=self.config.model_name,
                initial_blocks=self.config.initial_cache_blocks,
            )
            self.block_aware_cache = BlockAwarePrefixCache(
                model=model,
                paged_cache_manager=self.paged_cache_manager,
                gdn_ssd_split_enabled=self.config.gdn_ssd_split_enabled,
            )

            # Initialize paged SSD cache. If the backing directory is not
            # usable (for example, an external cache drive is disconnected),
            # continue with cache disabled instead of leaving partial state.
            cache_initialized = self._init_tiered_cache()

            # Set cold restore callback for prefix cache
            if cache_initialized and self.paged_ssd_cache_manager is not None:
                self.block_aware_cache.set_cold_restore_callback(
                    self._restore_block_from_cold
                )
                if self.config.hot_cache_only:
                    logger.info(
                        f"hot-cache-only mode enabled: "
                        f"block_size={self.config.paged_cache_block_size}, "
                        f"max_blocks={max_blocks}"
                    )
                else:
                    logger.info(
                        f"paged SSD cache enabled: {self.config.paged_ssd_cache_dir}, "
                        f"block_size={self.config.paged_cache_block_size}, "
                        f"max_blocks={max_blocks}"
                    )

                # Async store_cache executor: single worker so submissions are
                # serialized (matches the original synchronous order) and we
                # never have two stores racing on the same paged_ssd index.
                self._store_cache_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="omlx-store-cache",
                )
                # Gate caps the post-completion store-cache pipeline so a burst
                # of finishes cannot pile up unbounded KV caches in memory while
                # the single writer drains. Cap starts at max_concurrent_requests
                # and is shrunk by ProcessMemoryEnforcer under pressure (#1383).
                self._store_cache_gate = _StoreCacheGate(cap=self.config.max_num_seqs)
            else:
                self._disable_paged_cache_components()
                logger.info(
                    "oMLX cache disabled after paged SSD cache initialization failed"
                )
        else:
            logger.info(
                "oMLX cache disabled (mlx-lm BatchGenerator manages KV internally)"
            )

        # Streaming detokenizers for proper UTF-8 handling (one per active request)
        # NOTE: No pooling - each request gets a fresh instance to prevent state contamination
        self._request_detokenizers: dict[str, Any] = (
            {}
        )  # request_id → active detokenizer
        # Only its token table is read, so one instance serves every request.
        self._logprob_detokenizer: Any = None

        # Protocol-specific output parser support (e.g. Harmony, Gemma 4)
        self._output_parser_factory: OutputParserFactory | None = None
        self._output_parser_kind: str | None = None
        self._output_parser_sessions: dict[str, OutputParserSession] = {}
        self._is_harmony_model: bool = False
        if HAS_OUTPUT_PARSER and detect_output_parser is not None:
            try:
                model_config = None
                if hasattr(model, "config"):
                    # model.config may be a Pydantic model or dict
                    try:
                        if hasattr(model.config, "model_dump"):
                            model_config = model.config.model_dump()
                        elif hasattr(model.config, "dict"):
                            model_config = model.config.dict()
                        elif isinstance(model.config, dict):
                            model_config = model.config
                        else:
                            # Try to convert to dict via __dict__
                            model_config = getattr(model.config, "__dict__", None)
                    except Exception as e:
                        logger.debug(f"Failed to extract model.config: {e}")
                elif hasattr(model, "args"):
                    try:
                        if hasattr(model.args, "model_dump"):
                            model_config = model.args.model_dump()
                        elif hasattr(model.args, "__dict__"):
                            model_config = model.args.__dict__
                    except Exception as e:
                        logger.debug(f"Failed to extract model.args: {e}")

                self._output_parser_factory = detect_output_parser(
                    self.config.model_name,
                    self.tokenizer,
                    model_config,
                    model_path=self.config.model_path,
                )
                if self._output_parser_factory is not None:
                    self._output_parser_kind = self._output_parser_factory.kind
                    self._is_harmony_model = self._output_parser_kind == "harmony"
                    logger.info(
                        "Output parser detected: %s for %s, stop_tokens=%s",
                        self._output_parser_kind,
                        self.config.model_name,
                        sorted(self._output_parser_factory.stop_token_ids),
                    )
            except Exception as e:
                logger.warning(f"Error detecting output parser: {e}, assuming none")
                self._output_parser_factory = None
                self._output_parser_kind = None
                self._is_harmony_model = False

        # Statistics
        self.num_requests_processed = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        # Set by the engine when MoE expert offload wrapped the model.
        self.moe_offload_stats: Callable[[], dict] | None = None
        self.moe_offload_release: Callable[..., int] | None = None
        self.moe_offload_restore: Callable[..., None] | None = None
        self.moe_offload_releasable: Callable[[], int] | None = None
        self._moe_offload_slots_released = False

        # Step counter for periodic cleanup
        self._step_counter = 0
        # Deferred Metal cache cleanup after request completion.
        # Immediate mx.clear_cache() after request completion races with
        # IOKit's asynchronous completeMemory() callbacks, causing
        # 'prepare count underflow' kernel panics. Deferring the clear
        # by a few generation steps gives IOKit time to process callbacks.
        #
        # Stored as the absolute step number at which the clear should fire,
        # rather than a countdown integer.  This avoids the burst-completion
        # bug (#557): with max_num_seqs > 1 two requests can finish in the
        # same batch.  The old "only set if None" guard meant the second
        # completion never extended the window, so the first request's KV
        # cache blocks could be re-allocated before IOKit finished its
        # completeMemory() callbacks.  Using max() ensures the window always
        # covers the *latest* completion.
        # None = no deferred clear pending; int = step at which to fire.
        self._deferred_clear_at: int | None = None

        # Cache XTC special tokens (newline + EOS) — stable per tokenizer.
        # Must be after _is_harmony_model / _generation_config_eos init
        # since _get_xtc_special_tokens() delegates to _get_stop_tokens().
        self._xtc_special_tokens: list[int] = self._get_xtc_special_tokens()

        # Drop transient aliases after ownership moves to scheduler fields;
        # close()/deep_reset() clear those fields during teardown.
        model = None
        tokenizer = None

    @contextmanager
    def _phase_timer(self, phase: str):
        """Lightweight wall-time accumulator for cache-on overhead diagnostics.

        Tracks total ms and invocation count per named phase. Intended for
        boundary capture / store_cache / hot cache eviction hot paths.
        """
        # Focused cache-contract tests and third-party embedders sometimes
        # construct Scheduler via __new__ to avoid loading a model. Keep
        # diagnostics backward-compatible with those constructor-bypassing
        # callers; production instances initialize both maps in __init__.
        if not hasattr(self, "_phase_total_ms"):
            self._phase_total_ms = defaultdict(float)
        if not hasattr(self, "_phase_count"):
            self._phase_count = defaultdict(int)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._phase_total_ms[phase] += (time.perf_counter() - t0) * 1000.0
            self._phase_count[phase] += 1

    def get_phase_stats(self) -> dict[str, dict[str, float]]:
        """Return accumulated phase timings for diagnostics.

        Returns dict of phase -> {total_ms, count, avg_ms}.
        """
        result = {}
        for phase, total in self._phase_total_ms.items():
            count = self._phase_count.get(phase, 0)
            result[phase] = {
                "total_ms": total,
                "count": count,
                "avg_ms": total / count if count else 0.0,
            }
        return result

    def _periodic_clear_threshold_bytes(self) -> int:
        """Cache-bytes threshold above which the periodic clear runs.

        Defaults to memory_limit/3 when a process memory limit is set,
        otherwise an absolute 2 GiB floor. Each periodic clear releases
        the entire MLX buffer pool in one batch; gating it on accumulated
        bytes avoids producing IOGPUFamily refcount bursts when the pool
        is already small.

        The memory_limit/3 term is additionally capped at 16 GiB: on
        large-memory machines (soft limit ~438 GB on a 512 GB Studio) an
        uncapped threshold (~146 GB) meant the periodic clear effectively
        never fired, letting the pool hoard buffer *handles* against the
        Metal per-process resource count even while byte usage stayed
        modest (#3226).
        """
        cap = 16 * 1024**3
        if self._memory_limit_bytes > 0:
            return min(max(self._memory_limit_bytes // 3, 2 * 1024**3), cap)

        return 2 * 1024**3

    def _should_periodic_clear_cache(self) -> bool:
        """Decide whether the per-step periodic clear should fire.

        Returns False unless ``mlx_cache_cleanup_interval`` is configured,
        the step counter just landed on the interval boundary, AND the
        MLX buffer pool exceeds the threshold. See #978 / #1040 for the
        kernel panic class this gating is meant to mitigate.
        """
        interval = self.config.mlx_cache_cleanup_interval
        if interval <= 0 or self._step_counter % interval != 0:
            return False
        return mx.get_cache_memory() > self._periodic_clear_threshold_bytes()

    @staticmethod
    def _collect_arrays_from_extracted_cache(
        extracted_cache: list[Any],
    ) -> list[Any]:
        """Collect lazy mx.array references from an _extracted_cache payload.

        Used by G2-async to force a single batched mx.eval on the inference
        thread before handing the cache off to the store_cache worker. The
        worker can then call _extract_tensor_bytes safely (no further Metal
        graph evaluation needed for non-bfloat16, no-op for already-evaluated).

        Walks the per-layer dict format produced by _extract_cache_states:
        each layer is {state, meta_state, class_name, cache_type}, where
        state is a tuple of mx.arrays (or nested for CacheList / TurboQuant).
        """
        arrays: list[Any] = []
        for layer in extracted_cache or []:
            if not isinstance(layer, dict):
                continue
            state = layer.get("state", ())
            if isinstance(state, mx.array):
                arrays.append(state)
                continue
            if not isinstance(state, (list, tuple)):
                continue
            for item in state:
                if isinstance(item, mx.array):
                    arrays.append(item)
                elif isinstance(item, (list, tuple)):
                    for sub in item:
                        if isinstance(sub, mx.array):
                            arrays.append(sub)
                        elif hasattr(sub, "_fields"):
                            # NamedTuple state (TurboQuant). Walk fields.
                            for fname in sub._fields:
                                val = getattr(sub, fname, None)
                                if isinstance(val, mx.array):
                                    arrays.append(val)
                elif hasattr(item, "_fields"):
                    for fname in item._fields:
                        val = getattr(item, fname, None)
                        if isinstance(val, mx.array):
                            arrays.append(val)
        return arrays

    def _async_store_cache_worker(
        self,
        request_id: str,
        token_sequence_to_store: list[int],
        cache_to_store: list[Any],
        model_cache_config: Any | None,
        intermediate_snapshots: dict[int, list[Any]] | None,
        extra_keys: tuple[Any, ...] | None,
        extra_key_token_start: int | None,
        extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None,
        hot_cache_write_back: bool = True,
        system_store: tuple[list[int], list[Any], Any, Any] | None = None,
        cache_token_start: int | None = None,
    ) -> None:
        """Run store_cache + paged_cache cleanup off the inference thread.

        Pre-conditions enforced by the caller (_cleanup_finished):
        - mx.eval() (a FULL, blocking eval — NOT async_eval) was called on
          the inference thread for all KV cache arrays in cache_to_store, so
          they are fully materialized concrete buffers before this worker
          runs. This is the load-bearing invariant: MLX streams ARE
          thread-local (each engine's generation stream is created via
          mx.new_thread_local_stream on the inference thread). A KV array
          left lazy and bound to self._stream cannot be materialized on this
          worker thread — _extract_block_tensor_slice (slices) and
          _extract_tensor_bytes (bf16 -> uint16 view) would re-dispatch the
          source op to self._stream's index, which does NOT exist on this
          thread, aborting the process ("There is no Stream(gpu, N) in
          current thread"). Boundary snapshots get the same treatment via
          _eval_snapshot_cache at capture time.
        - Because the sources are concrete, the worker's own slice/view ops
          consume materialized buffers and bind their new ops to the
          always-present default stream (gpu,0). The _safe_sync_stream call
          below is now belt-and-suspenders (the owner already drained the
          work); correctness no longer depends on its cross-thread
          mx.synchronize, whose "no Stream" RuntimeError it tolerantly
          swallows.
        - batch_generator.remove(uid) is deferred until this worker
          completes (handled by _drain_pending_async_removes).

        paged_cache_manager and block_aware_cache rely on
        threading.RLock so concurrent access from main and worker is safe.
        """
        self._store_cache_thread_id = threading.get_ident()
        block_table = None
        try:
            with (
                _mx_buffer_access_lock,
                self._phase_timer("store_cache_worker_sync"),
            ):
                _safe_sync_stream(self._stream)
            store_tail_terminal = getattr(
                intermediate_snapshots, "tail_terminal_token_count", None
            ) == len(token_sequence_to_store)
            block_table = self.block_aware_cache.store_cache(
                request_id,
                token_sequence_to_store,
                cache_to_store,
                model_cache_config=model_cache_config,
                boundary_snapshots=intermediate_snapshots,
                extra_keys=extra_keys,
                extra_key_token_start=extra_key_token_start,
                extra_key_ranges=extra_key_ranges,
                hot_cache_write_back=hot_cache_write_back,
                cache_token_start=cache_token_start,
                _store_tail_terminal=store_tail_terminal,
            )
            if system_store is not None:
                # Invariant: shared blocks stay pinned until release_for_eviction.
                self._store_system_prefix(
                    request_id,
                    system_store,
                    extra_keys,
                    extra_key_token_start,
                    extra_key_ranges,
                    hot_cache_write_back,
                )
            tail_provider = getattr(
                intermediate_snapshots, "extra_tail_provider", None
            )
            if callable(tail_provider):
                provider = tail_provider()
                if provider is not None:
                    self._store_branch_tail(
                        request_id,
                        token_sequence_to_store[
                            : provider.tail_terminal_token_count
                        ],
                        cache_to_store,
                        model_cache_config,
                        provider,
                        extra_keys,
                        extra_key_token_start,
                        extra_key_ranges,
                        hot_cache_write_back,
                    )
        finally:
            if self.paged_cache_manager is not None:
                block_table = (
                    self.paged_cache_manager.detach_block_table(request_id)
                    or block_table
                )
            if block_table and self.paged_cache_manager is not None:
                self.paged_cache_manager.release_for_eviction(block_table.block_ids)
            if self.block_aware_cache is not None:
                self.block_aware_cache.clear_request_entry(request_id)

    def _prepare_system_prefix_store(
        self, request: "Request", full_cache: list[Any]
    ) -> tuple[list[int], list[Any], Any, Any] | None:
        """Build the shared-tail payload (system prefix or branch point)."""
        snapshots = self._boundary_cache_snapshots.get(request.request_id) or {}
        ends = (
            getattr(request, "system_prefix_end", 0) or 0,
            getattr(request, "junction_end", 0) or 0,
        )
        system_end = next((end for end in ends if end > 0 and end in snapshots), 0)
        if system_end <= 0:
            return None
        try:
            override = self._get_boundary_store_override(
                request.request_id,
                list(request.prompt_token_ids[:system_end]),
                system_tail=True,
            )
        except Exception as e:
            logger.debug(
                "Shared tail snapshot unavailable for %s: %s", request.request_id, e
            )
            return None
        if override is None:
            return None
        tokens, boundary_cache, model_cache_config, provider = override
        if getattr(provider, "tail_terminal_token_count", None) != system_end:
            return None
        return (
            tokens,
            self._merge_boundary_with_full_cache(boundary_cache, full_cache),
            model_cache_config or getattr(request, "_model_cache_config", None),
            provider,
        )

    def _store_system_prefix(
        self,
        request_id: str,
        system_store: tuple[list[int], list[Any], Any, Any],
        extra_keys: tuple[Any, ...] | None,
        extra_key_token_start: int | None,
        extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None,
        hot_cache_write_back: bool,
    ) -> None:
        """Store the shared tail (system prefix or branch point) by the request."""
        tokens, cache, model_cache_config, provider = system_store
        store_id = f"{request_id}#system"
        block_size = self.config.paged_cache_block_size
        grid = len(tokens) // block_size * block_size
        try:
            if grid:
                # Start the table from the cached grid so the tail is the only
                # new block and hangs under the right parent.
                table, _ = self.block_aware_cache.fetch_cache(
                    store_id,
                    tokens[:grid],
                    extra_keys=extra_keys,
                    extra_key_token_start=extra_key_token_start,
                    extra_key_ranges=extra_key_ranges,
                    record_stats=False,
                )
                if table is None or table.num_tokens != grid:
                    return
            self.block_aware_cache.store_cache(
                store_id,
                tokens,
                cache,
                model_cache_config=model_cache_config,
                boundary_snapshots=provider,
                extra_keys=extra_keys,
                extra_key_token_start=extra_key_token_start,
                extra_key_ranges=extra_key_ranges,
                hot_cache_write_back=hot_cache_write_back,
                _store_tail_terminal=True,
                _store_shared_tail=True,
            )
        except Exception as e:
            logger.debug("Shared tail store failed for %s: %s", request_id, e)
        finally:
            table = (
                self.paged_cache_manager.detach_block_table(store_id)
                if self.paged_cache_manager is not None
                else None
            )
            if table is not None:
                self.paged_cache_manager.release_for_eviction(table.block_ids)
            self.block_aware_cache.clear_request_entry(store_id)

    def _store_branch_tail(
        self,
        request_id: str,
        tokens: list[int],
        cache: list[Any],
        model_cache_config: Any | None,
        provider: "_BoundarySnapshotProvider",
        extra_keys: tuple[Any, ...] | None,
        extra_key_token_start: int | None,
        extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None,
        hot_cache_write_back: bool,
    ) -> None:
        """Store a tail that branches off the grid blocks of a stored sequence."""
        store_id = f"{request_id}#tail"
        block_size = self.config.paged_cache_block_size
        grid = len(tokens) // block_size * block_size
        try:
            if grid:
                # Start the table from the stored grid so the tail is the only
                # new block and hangs under the right parent.
                table, _ = self.block_aware_cache.fetch_cache(
                    store_id,
                    tokens[:grid],
                    extra_keys=extra_keys,
                    extra_key_token_start=extra_key_token_start,
                    extra_key_ranges=extra_key_ranges,
                    record_stats=False,
                )
                if table is None or table.num_tokens != grid:
                    return
            self.block_aware_cache.store_cache(
                store_id,
                tokens,
                cache,
                model_cache_config=model_cache_config,
                boundary_snapshots=provider,
                extra_keys=extra_keys,
                extra_key_token_start=extra_key_token_start,
                extra_key_ranges=extra_key_ranges,
                hot_cache_write_back=hot_cache_write_back,
                _store_tail_terminal=True,
            )
        except Exception as e:
            if is_command_buffer_error(e):
                raise
            logger.debug("Branch tail store failed for %s: %s", request_id, e)
        finally:
            table = (
                self.paged_cache_manager.detach_block_table(store_id)
                if self.paged_cache_manager is not None
                else None
            )
            if table is not None:
                self.paged_cache_manager.release_for_eviction(table.block_ids)
            self.block_aware_cache.clear_request_entry(store_id)

    def _drain_pending_async_removes(self) -> bool:
        """Process deferred batch_generator.remove() calls from prior steps.

        Called at the start of every step. For each pending entry whose async
        store_cache future has finished, perform batch_generator.remove() on
        the inference thread (Metal-safe) and finalize cleanup state. Entries
        whose futures are still in flight are kept for a later step, but they
        do not block later completed entries from releasing cache references.
        """
        if not self._pending_async_removes:
            return False
        drained = False
        pending: deque = deque()
        while self._pending_async_removes:
            uid, request_id, future = self._pending_async_removes.popleft()
            if future is not None and not future.done():
                # Worker still busy. Keep it for the next step, but continue
                # scanning so later completed futures can release memory now.
                pending.append((uid, request_id, future))
                continue
            # Surface worker exceptions for visibility (don't crash step loop).
            if future is not None:
                try:
                    exc = future.exception()
                except concurrent.futures.CancelledError:
                    logger.warning("Async store_cache for %s was cancelled", request_id)
                else:
                    if exc is not None:
                        logger.warning(
                            "Async store_cache for %s raised: %s", request_id, exc
                        )
            try:
                # A batch generator reset drops this row and the next generator
                # reuses uids from 0. Touch the uid only while this request owns it.
                if self.uid_to_request_id.get(uid) == request_id:
                    # Run batch_generator.remove on the inference thread.
                    try:
                        _safe_sync_stream(self._stream)
                        self._remove_uid_from_active_batch(uid)
                        if hasattr(self.model, "unregister_rope_delta"):
                            self.model.unregister_rope_delta(uid)
                    except Exception as e:
                        if is_command_buffer_error(e):
                            raise
                        logger.warning(
                            "Deferred batch_generator.remove(uid=%s) failed: %s",
                            uid,
                            e,
                        )
                    # Cleanup uid maps now that the slot is reclaimable.
                    _unregister_uid_row(self.model, uid)
                    del self.uid_to_request_id[uid]
                if uid is not None and self.request_id_to_uid.get(request_id) == uid:
                    del self.request_id_to_uid[request_id]
                self._inflight_store_futures.pop(request_id, None)
                self._inflight_store_info.pop(request_id, None)
                self._clear_request_admission_bookkeeping(request_id)
                # Boundary snapshots were kept on disk for the worker; safe to
                # delete now that the future has completed. Cleanup was
                # deferred from _cleanup_finished to avoid racing the worker's
                # boundary_snapshot_store.load() calls with rmtree.
                if self._boundary_snapshot_store is not None:
                    self._boundary_snapshot_store.cleanup_request(request_id)
                # Worker no longer holds extracted_cache — pop request from
                # self.requests and drop the cache buffer references so MLX
                # arrays can be freed.
                req_to_remove = self.requests.pop(request_id, None)
                if req_to_remove is not None:
                    req_to_remove._extracted_cache = None
                    req_to_remove.prompt_cache = None
            finally:
                gate = self._store_cache_gate
                if gate is not None:
                    gate.note_done()
                drained = True
        self._pending_async_removes = pending
        if drained:
            self._note_memory_admission_progress()
            # The completion-time deferred clear may have already fired while
            # the async store worker still owned extracted KV buffers. Anchor
            # another ordinary deferred clear to the point where those final
            # references are actually released; clearing earlier cannot
            # reclaim them and leaves the next route preflight charging both
            # requests until macOS eventually settles the footprint.
            self._schedule_deferred_metal_clear()
        return drained

    def _calculate_max_blocks(self) -> int:
        """
        Calculate maximum cache blocks for paged SSD-only mode.

        In paged SSD-only mode, blocks don't consume GPU memory (data is on paged SSD),
        so we use a large default that can be limited by SSD capacity.

        Returns:
            Maximum number of cache blocks to allocate.
        """
        # In paged SSD-only mode, use a large default since blocks don't consume GPU memory
        # The actual limit is SSD capacity (paged_ssd_cache_max_size)
        max_blocks = 100000  # Large default for paged SSD-only mode

        block_size = self.config.paged_cache_block_size
        logger.info(
            f"paged SSD-only mode: max_blocks={max_blocks}, block_size={block_size} tokens"
        )

        return max_blocks

    @staticmethod
    def _collect_rotating_window_sizes(
        cache_obj: Any,
        window_sizes: set[int],
    ) -> None:
        sub_caches = getattr(cache_obj, "caches", None)
        if isinstance(sub_caches, (list, tuple)):
            for sub_cache in sub_caches:
                Scheduler._collect_rotating_window_sizes(sub_cache, window_sizes)

        class_name = type(cache_obj).__name__
        is_rotating_cache = class_name in ("RotatingKVCache", "BatchRotatingKVCache")
        if HAS_CACHE_TYPE_HANDLERS and CacheTypeRegistry is not None:
            is_rotating_cache = (
                is_rotating_cache or CacheTypeRegistry.is_rotating_family(class_name)
            )
        if is_rotating_cache:
            max_size = getattr(cache_obj, "max_size", 0)
            if isinstance(max_size, int) and max_size > 0:
                window_sizes.add(max_size)

    def _detect_pooling_cache(self) -> bool:
        """Return True if model.make_cache() contains a PoolingCache."""
        if not hasattr(self.model, "make_cache"):
            return False

        try:
            cache_list = self.model.make_cache()
        except Exception as e:
            logger.debug(f"Failed to inspect model pooling caches: {e}")
            return False

        if cache_list is None:
            return False

        return any(
            self._cache_tree_has_pooling_cache(cache_obj) for cache_obj in cache_list
        )

    @staticmethod
    def _cache_tree_has_pooling_cache(cache_obj: Any) -> bool:
        """Return True if cache_obj contains PoolingCache (recursively)."""
        sub_caches = getattr(cache_obj, "caches", None)
        if isinstance(sub_caches, (list, tuple)):
            return any(
                Scheduler._cache_tree_has_pooling_cache(sub) for sub in sub_caches
            )
        return type(cache_obj).__name__ in ("PoolingCache", "BatchPoolingCache")

    # Target range for RotatingKVCache block size alignment.
    # Using a multiple of window_size within this range reduces SSD I/O
    # overhead (fewer, larger block files) while keeping cache restore
    # reprocessing reasonable.
    _ROTATING_BLOCK_SIZE_MIN = 512
    _ROTATING_BLOCK_SIZE_MAX = 1024

    # Models with a PoolingCache (DeepSeek V4 family) get 2048 instead.
    # Prefill chunks are clamped to the block boundary, and the native
    # ratio-128 attention and MXFP4 block kernels only reach their measured
    # gains at 2048-token chunks (+12-19% cold prefill vs 512 on M3 Ultra,
    # cache-on matching cache-off). The cost is coarser warm-hit flooring:
    # cached prefixes floor to 2048-token multiples instead of 512.
    _POOLING_ROTATING_BLOCK_SIZE = 2048

    # MiMo prefill chunk (and, with the prefix cache on, paged-cache block) on
    # NAX hosts with at least 128 GB; other large hosts keep 4096.
    _MIMO_NAX_PREFILL_FLOOR = 8192

    def _is_mimo_hybrid(self) -> bool:
        """MiMo hybrid MoE (standard softmax attn + rotating KV).

        Wides prefill blocks so gather_qmm tiles fill at realistic
        skewed top-k routing. Detected by model family name.
        """
        for target in (self.model, getattr(self.model, "model", None)):
            if target is None:
                continue
            mt = str(getattr(target, "model_type", "") or "")
            if not mt:
                mt = str(getattr(getattr(target, "config", None),
                               "model_type", "") or "")
            if "mimo" in mt.lower():
                return True
        return False

    def _align_paged_cache_block_size(self) -> None:
        if not self.config.paged_ssd_cache_dir or not hasattr(self.model, "make_cache"):
            return
        try:
            caches = self.model.make_cache()
        except Exception as e:
            logger.debug(f"Failed to inspect model cache layers: {e}")
            return
        if caches is None:
            return
        wide = self._detect_pooling_cache() or self._is_mimo_hybrid()
        block_size = paged_cache_block_size(
            caches,
            self.config.paged_cache_block_size,
            int(self.config.prefill_step_size or 0),
            rotating_block=(
                self._POOLING_ROTATING_BLOCK_SIZE
                if wide or getattr(self.model, "model_type", None) == "hy_v4_flash"
                else 0
            ),
            rotating_floor=self._qwen35_prefill_floor if wide else 0,
            arrays_floor=max(
                self._qwen35_prefill_floor,
                self._qwen4_wide_prefill_step,
            ),
        )
        if block_size != self.config.paged_cache_block_size:
            logger.info(
                "Paged cache block_size=%s set to %s for the model's cache layers",
                self.config.paged_cache_block_size,
                block_size,
            )
            self.config.paged_cache_block_size = block_size

    def _detect_qwen35_ane_causal_prefill_floor(self) -> int:
        """Return 2 * sequence_length when Qwen ANE causal 2-chunk pipelining is active."""
        for candidate in (
            self.model,
            getattr(self.model, "_vlm_model", None),
            getattr(self.model, "_language_model", None),
            getattr(self.model, "language_model", None),
        ):
            pipeline = getattr(candidate, "_omlx_ane_causal_pipeline_config", None)
            if getattr(pipeline, "active", False) is True:
                self._qwen35_ane_pipeline = pipeline
                return 2 * pipeline.sequence_length
        return 0

    def _detect_qwen35_prefill_floor(self) -> int:
        """Return the wide-prefill floor for Qwen/GLM hybrid architectures."""
        try:
            causal_floor = self._detect_qwen35_ane_causal_prefill_floor()
            if causal_floor > 0:
                return causal_floor
            model_type = str(getattr(self.model, "model_type", "") or "")
            if not model_type:
                model_type = str(
                    getattr(getattr(self.model, "config", None), "model_type", "") or ""
                )
            # Wider chunks feed the Qwen3.5 MoE expert GEMMs more rows. Dense
            # Qwen3.5 gains under 2% and keeps the default chunk and block.
            is_qwen35_moe = model_type.startswith("qwen3_5_moe")
            is_qwen4 = is_qwen4_exp_model_type(model_type)
            if is_qwen4:
                from .custom_kernels.attention import fast

                if not fast.is_native_available() or not fast.has_symbol(
                    "sparse_gqa_attention"
                ):
                    return 0
            if model_type.startswith("glm5_next"):
                return _glm5_next_prefill_floor()
            if model_type.startswith("hy_v4"):
                from .settings import get_system_memory

                # Top-16-of-512 (Hy4-flash) and top-8-of-256 (Hy4) routing
                # leave ~64 rows per expert at a 2048-token chunk. Attention per
                # query does not grow with the chunk: sparse layers read 2048
                # slots and sliding ones 512.
                if get_system_memory() >= 64 * 1024**3:
                    return _HY_V4_PREFILL_FLOOR
                return 0
            if model_type == "deepseek_v41":
                # Top-6-of-384 routing leaves ~32 rows per expert at 2048 tokens;
                # 8192 fills the gather_qmm tiles better.
                return 8192
            if is_qwen35_moe or is_qwen4:
                from .custom_kernels.nax import is_nax_available
                from .settings import get_system_memory

                if get_system_memory() < 64 * 1024**3:
                    return 0
                # NAX hosts keep the default chunk.
                if not is_nax_available():
                    return 4096
            if self._is_mimo_hybrid():
                from .custom_kernels.nax import is_nax_available
                from .settings import get_system_memory

                # MiMo's top-8-of-256 routing leaves ~64 rows per expert at a
                # 2048-token chunk; 4096 fills the gather_qmm tiles better and
                # the doubled activation footprint is small next to the model
                # on hosts with this much memory. Only with fused full
                # attention: otherwise its 9 full-attention layers (192/128
                # head dims) materialise [heads, chunk, context] scores and
                # the wider chunk is slower. On NAX GPUs 8192 (~256 rows per
                # expert) lifts the expert GEMMs further: the >32768-row
                # sorted gather runs as one dispatch (the fused attention's
                # causal work is the same in any chunking).
                if (
                    get_system_memory() >= 128 * 1024**3
                    and _mimo_fused_full_attention()
                ):
                    if is_nax_available():
                        return self._MIMO_NAX_PREFILL_FLOOR
                    return 4096
        except Exception:
            logger.debug("qwen3_5 prefill floor probe failed", exc_info=True)
        return 0

    def _detect_qwen4_wide_prefill_step(self) -> int:
        try:
            model_type = str(getattr(self.model, "model_type", "") or "")
            if not model_type:
                model_type = str(
                    getattr(getattr(self.model, "config", None), "model_type", "") or ""
                )
            if model_type == "mistral_large5":
                wide = self.config.moe_offload_active or nax.is_nax_available()
                return _MISTRAL5_WIDE_PREFILL_STEP if wide else 0
            if not is_qwen4_exp_model_type(model_type):
                return 0
            from .custom_kernels.attention import fast
            from .custom_kernels.nax import is_nax_available
            from .settings import get_system_memory

            if not (
                fast.is_native_available()
                and fast.has_symbol("sparse_gqa_attention")
            ):
                return 0
            # Offloaded experts are streamed once per prefill forward, so a
            # wider step reads them fewer times; the memory guard still clamps it.
            if self.config.moe_offload_active or (
                is_nax_available() and get_system_memory() >= 64 * 1024**3
            ):
                return _QWEN4_WIDE_PREFILL_STEP
        except Exception:
            logger.debug("qwen4 wide prefill probe failed", exc_info=True)
        return 0

    def _qwen4_ple_gathers_ahead(self) -> bool:
        """True when SSD-backed PLE rows are gathered one prefill chunk ahead.

        Only then does a narrow first chunk buy anything: it lets the gather
        of the next chunk overlap GPU work. Models without a probe count as
        gathering ahead.
        """
        if getattr(self.model, "prefetch_ple", None) is None:
            return False
        probe = getattr(self.model, "ple_gathers_ahead", None)
        if probe is None:
            return True
        try:
            return bool(probe())
        except Exception:
            logger.debug("qwen4 PLE gather-ahead probe failed", exc_info=True)
            return True

    # Default block size for ArraysCache-only hybrid models. Raise the effective
    # target to the configured/model-specific prefill step so cache ON/OFF use
    # identical forward boundaries, avoiding GatedDeltaNet recurrent-state
    # materialization differences. Larger blocks coarsen cache-hit granularity:
    # e.g. a 4096-token block cannot serve a 3k-token prefix. A geometry change
    # also leaves old SSD blocks cold until normal eviction removes them.
    _ARRAYS_CACHE_BLOCK_SIZE = 2048

    def _model_has_arrays_cache(self) -> bool:
        """Whether the model's cache layout contains ArraysCache layers."""
        if not hasattr(self.model, "make_cache"):
            return False
        try:
            cache_list = self.model.make_cache()
        except Exception:
            return False
        if not cache_list:
            return False

        return any(
            self._cache_tree_has_arrays_cache(cache_obj) for cache_obj in cache_list
        )

    @staticmethod
    def _cache_tree_has_arrays_cache(cache_obj: Any) -> bool:
        """Return True if cache_obj contains ArraysCache (recursively)."""
        sub_caches = getattr(cache_obj, "caches", None)
        if isinstance(sub_caches, (list, tuple)):
            return any(
                Scheduler._cache_tree_has_arrays_cache(sub) for sub in sub_caches
            )
        return isinstance(cache_obj, _MLXArraysCache) or type(cache_obj).__name__ in (
            "ArraysCache",
            "SizedArraysCache",
        )

    def _load_generation_config_eos(self) -> set[int] | None:
        """Load EOS token IDs from generation_config.json if available."""
        try:
            model_ref = getattr(self.tokenizer, "name_or_path", None) or getattr(
                self.config, "model_name", None
            )
            if not model_ref:
                return None

            result = load_generation_config_token_ids(model_ref, "eos_token_id")
            if result is None:
                return None

            # Only return if there are tokens beyond what tokenizer already provides
            tokenizer_eos = getattr(self.tokenizer, "eos_token_id", None)
            if tokenizer_eos is not None:
                existing = (
                    {tokenizer_eos}
                    if isinstance(tokenizer_eos, int)
                    else set(tokenizer_eos)
                )
                extra = result - existing
                if extra:
                    logger.info(
                        f"Loaded {len(extra)} additional EOS token(s) from "
                        f"generation_config.json: {extra}"
                    )
                    return result
            return result
        except Exception as e:
            logger.debug(f"Could not load generation_config.json: {e}")
            return None

    def _load_model_suppress_tokens(self) -> set[int]:
        """Load suppress_tokens from generation_config.json if available.

        These tokens are set to -inf during generation. For Gemma 4 unified,
        generation_config marks the multimodal close markers (<image|>,
        <audio|>) this way.
        """
        try:
            model_ref = getattr(self.tokenizer, "name_or_path", None) or getattr(
                self.config, "model_name", None
            )
            if not model_ref:
                return set()

            result = load_generation_config_token_ids(model_ref, "suppress_tokens")
            if not result:
                return set()
            logger.info(
                f"Loaded {len(result)} suppress token(s) from "
                f"generation_config.json: {result}"
            )
            return result
        except Exception as e:
            logger.debug(f"Could not load suppress_tokens from generation_config: {e}")
            return set()

    def _get_stop_tokens(self) -> set[int]:
        """Get stop token IDs from tokenizer and generation_config."""
        stop_tokens = set()
        if (
            hasattr(self.tokenizer, "eos_token_id")
            and self.tokenizer.eos_token_id is not None
        ):
            if isinstance(self.tokenizer.eos_token_id, list):
                stop_tokens.update(self.tokenizer.eos_token_id)
            else:
                stop_tokens.add(self.tokenizer.eos_token_id)
        if (
            hasattr(self.tokenizer, "eos_token_ids")
            and self.tokenizer.eos_token_ids is not None
        ):
            eos_ids = self.tokenizer.eos_token_ids
            if isinstance(eos_ids, int):
                stop_tokens.add(eos_ids)
            else:
                stop_tokens.update(eos_ids)

        # Include end-of-turn token for models that use turn-based
        # conversation delimiters (e.g. Gemma 4 with <turn|>).  Without
        # this the model generates the full next turn after its response.
        eot_token_id = getattr(self.tokenizer, "eot_token_id", None)
        if eot_token_id is not None:
            if isinstance(eot_token_id, list):
                stop_tokens.update(eot_token_id)
            else:
                stop_tokens.add(eot_token_id)
        elif hasattr(self.tokenizer, "eot_token") and self.tokenizer.eot_token:
            # Encode the string value if eot_token_id isn't directly exposed
            try:
                encoded = self.tokenizer.encode(
                    self.tokenizer.eot_token, add_special_tokens=False
                )
                if encoded:
                    stop_tokens.update(encoded)
            except Exception:
                pass

        # Read additional EOS tokens from generation_config.json.
        # Some models (e.g. GLM-4.6V) define multiple EOS tokens there
        # that are not reflected in tokenizer.eos_token_id.
        if self._generation_config_eos is not None:
            stop_tokens.update(self._generation_config_eos)

        # Protocol parsers need to observe their own stop tokens so they can
        # apply channel-aware handling (for example, Harmony analysis end
        # should continue into the final channel).

        return stop_tokens

    # _update_stop_tokens deleted — per-request stop tokens are now
    # handled via StopSequences passed to insert().

    def _get_detokenizer(self, request_id: str):
        """Get or create a streaming detokenizer for a request.

        This enables proper UTF-8 handling for multi-byte characters
        (Korean, Chinese, Japanese, etc.) during streaming.

        NOTE: Each request gets a fresh detokenizer instance. Pooling was removed
        because internal state (byte buffers) can leak between requests even after
        finalize()/reset(), causing text corruption (e.g., spaces inserted in paths,
        character swaps like 'features' -> 'featurse').
        """
        if request_id not in self._request_detokenizers:
            # Always create a fresh detokenizer - no pooling to prevent state contamination
            detok = create_streaming_detokenizer(
                self.tokenizer,
                model_path=self.config.model_path,
            )
            if detok is None:
                # Fallback: return None, we'll use decode([token])
                return None
            detok.reset()
            self._request_detokenizers[request_id] = detok
        return self._request_detokenizers[request_id]

    def _token_logprob(self, response: Any, top_n: int) -> TokenLogprob:
        if self._logprob_detokenizer is None:
            self._logprob_detokenizer = create_streaming_detokenizer(
                self.tokenizer, model_path=self.config.model_path
            )

        def entry(token_id: int, logprob: float) -> TokenLogprob:
            raw = _token_bytes(self._logprob_detokenizer, self.tokenizer, token_id)
            return TokenLogprob(
                token_id=token_id,
                text=raw.decode(errors="replace"),
                token_bytes=list(raw),
                logprob=logprob,
            )

        chosen, top = select_logprobs(response.logprobs, response.token, top_n)
        result = entry(response.token, chosen)
        result.top = [entry(token_id, logprob) for token_id, logprob in top]
        return result

    def _cleanup_detokenizer(self, request_id: str):
        """Clean up detokenizer for a finished request.

        NOTE: Detokenizers are NOT pooled - each request gets a fresh instance
        to prevent state contamination that causes text corruption.
        """
        self._request_detokenizers.pop(request_id, None)
        # Let GC collect - no pooling to prevent state contamination

    def _get_output_parser_session(
        self, request_id: str
    ) -> Optional["OutputParserSession"]:
        """Get or create a protocol-specific output parser session."""
        if self._output_parser_factory is None:
            return None

        if request_id not in self._output_parser_sessions:
            request = self.requests.get(request_id)
            create_with_tools = self._output_parser_factory.create_session_with_tools
            if create_with_tools is not None:
                parser_session = create_with_tools(
                    self.tokenizer,
                    request.tools if request is not None else None,
                )
            else:
                parser_session = self._output_parser_factory.create_session(
                    self.tokenizer
                )
            if request is not None and getattr(request, "needs_think_prefix", False):
                notify = getattr(parser_session, "notify_prefilled_thought", None)
                if callable(notify):
                    notify()
            self._output_parser_sessions[request_id] = parser_session
        return self._output_parser_sessions[request_id]

    def _cleanup_output_parser_session(self, request_id: str):
        """Remove any per-request protocol parser session."""
        self._output_parser_sessions.pop(request_id, None)

    def _get_xtc_special_tokens(self) -> list[int]:
        """Get special tokens to exclude from XTC sampling.

        Parser-owned stop tokens stay out of BatchGenerator stop-token matching
        so protocol parsers can handle them channel-aware, but XTC must still
        protect them from diversity masking.
        """
        tokens = self.tokenizer.encode("\n")
        tokens.extend(self._get_stop_tokens())
        if self._output_parser_factory is not None:
            tokens.extend(self._output_parser_factory.stop_token_ids)
        return tokens

    def _create_batch_generator(
        self, sampling_params: SamplingParams
    ) -> BatchGenerator:
        """Create a BatchGenerator with the given sampling parameters."""
        sampler = omlx_make_sampler(
            temp=sampling_params.temperature,
            top_p=sampling_params.top_p,
            min_p=sampling_params.min_p,
            top_k=sampling_params.top_k,
            xtc_probability=sampling_params.xtc_probability,
            xtc_threshold=sampling_params.xtc_threshold,
            xtc_special_tokens=self._xtc_special_tokens,
        )

        # Create logits processors for repetition/presence/frequency penalties
        logits_processors = make_logits_processors(
            repetition_penalty=(
                sampling_params.repetition_penalty
                if sampling_params.repetition_penalty != 1.0
                else None
            ),
            frequency_penalty=(
                sampling_params.frequency_penalty
                if sampling_params.frequency_penalty != 0.0
                else None
            ),
            **(
                {"repetition_context_size": sampling_params.repetition_context_size}
                if sampling_params.repetition_context_size is not None
                else {}
            ),
        )

        suppress_processor = _make_suppress_logits_processor(
            self._model_suppress_tokens
        )
        if suppress_processor is not None and not _masks_suppress_tokens(self.model):
            logits_processors.append(suppress_processor)

        # Convert stop tokens from Set[int] to Sequence[Sequence[int]]
        # for the new BatchGenerator API (each stop token is a sequence).
        # ignore_eos (forced-length bench): drop the model's own stop set;
        # request-level stop_token_ids still apply.
        stop_tokens_set = (
            set() if getattr(sampling_params, "ignore_eos", False)
            else self._get_stop_tokens()
        )
        if sampling_params.stop_token_ids:
            stop_tokens_set.update(sampling_params.stop_token_ids)
        stop_tokens_seq = [[t] for t in stop_tokens_set] if stop_tokens_set else None

        bg = BatchGenerator(
            model=self.model,
            max_tokens=sampling_params.max_tokens,
            stop_tokens=stop_tokens_seq,
            sampler=sampler,
            logits_processors=logits_processors if logits_processors else [],
            prefill_batch_size=1,
            completion_batch_size=self.config.completion_batch_size,
            prefill_step_size=self.config.prefill_step_size,
            stream=self._stream,
        )
        # The wired limit is process-wide. Restoring this generator's snapshot
        # on close would unwire models that other generators still serve.
        bg._old_wired_limit = None
        bg._generation_batch._omlx_row_store_start = self._finished_row_store_start
        bg._generation_batch._omlx_drop_unstorable_state = self._drop_unstorable_state

        return bg

    def _finished_row_store_start(self, uid: int, banks: list[Any]) -> int | None:
        if self.block_aware_cache is None:
            return None
        if self._detect_boundary_snapshot_need() or any(
            type(bank) not in (_MLXBatchKVCache, _vlm_cache.BatchKVCache)
            for bank in banks
        ):
            return 0
        table = self.paged_cache_manager.get_block_table(
            self.uid_to_request_id.get(uid)
        )
        if table is None:
            return 0
        block_size = self.block_aware_cache.block_size
        return table.num_tokens // block_size * block_size

    def _drop_unstorable_state(self, row: _ExtractedRow) -> None:
        block_size = self.config.paged_cache_block_size
        end = next(filter(None, map(_first_leaf_cache_offset, row)), 0)
        if (
            block_size <= 0
            or end % block_size == 0
            or not self._detect_boundary_snapshot_need()
        ):
            return
        row.cache_config = ModelCacheConfig.from_cache_list(row)
        recurrent = (_MLXArraysCache, _vlm_cache.ArraysCache)
        row[:] = [None if type(layer) in recurrent else layer for layer in row]

    def _on_prompt_progress(self, updates: list[tuple[int, int, int]]) -> None:
        """Callback from BatchGenerator's prefill loop.

        Called once per prefill chunk (default 2048 tokens) with a list of
        (uid, processed_tokens, total_tokens) tuples.  Updates the global
        PrefillProgressTracker so the admin dashboard can display per-request
        prefill progress.  Only touches CPU counters — zero GPU overhead.
        """
        tracker = get_prefill_tracker()
        model_id = self.config.model_name
        for uid, processed, total in updates:
            request_id = self.uid_to_request_id.get(uid)
            if request_id is None:
                continue
            request = self.requests.get(request_id)
            tracker.update(
                request_id=request_id,
                processed=processed,
                total=total,
                model_id=model_id,
                extra={
                    "prompt_tokens": getattr(request, "num_prompt_tokens", 0),
                    "cached_tokens": getattr(request, "cached_tokens", 0),
                    "prefill_started_at": getattr(request, "prefill_started_at", None),
                },
            )

    # ------------------------------------------------------------------
    # External prefill (composition pattern — replaces _process_prompts)
    # ------------------------------------------------------------------

    def _model_stores_mla_latent(self) -> bool:
        """True for absorbed MLA, whose cache holds the latent, not full K/V.

        Absorbed MLA projects through ``embed_q``/``unembed_out`` at attention
        time; expanded MLA (``kv_b_proj``) caches full per-head K/V.
        """
        cached = getattr(self, "_mla_latent_model", None)
        if cached is not None:
            return cached
        detected = False
        modules = getattr(getattr(self, "model", None), "modules", None)
        if callable(modules):
            try:
                detected = any(
                    hasattr(module, "embed_q") and hasattr(module, "unembed_out")
                    for module in modules()
                )
            except Exception:
                detected = False
        self._mla_latent_model = detected
        return detected

    def _model_uses_mla(self) -> bool:
        """Detect Multi-head Latent Attention models (DeepSeek-V2/V3/V4,
        GLM-4-MoE / GLM-4.7-Flash, Kimi-K2, ...).

        MLA compresses K/V into a low-rank latent plus a separate rope key and
        reads the *fetched* cache tensors directly — e.g.
        ``kv_latent, k_pe = cache.update_and_fetch(...)`` then
        ``k_pe.swapaxes(-1, -2)`` (mlx_lm/models/glm4_moe_lite.py). TurboQuant
        replaces the cache state with quantized NamedTuples that have no array
        methods, so that ``.swapaxes`` raises ``AttributeError`` (#1613). MLA
        also stores keys/values with mismatched head dims, which the codec does
        not support. Such models stay fp16 — no crash, no TurboQuant.

        Result is memoized: the model never changes for a scheduler instance.
        """
        cached = getattr(self, "_mla_model", None)
        if cached is not None:
            return cached

        detected = False
        model = getattr(self, "model", None)

        # kv_lora_rank is the defining MLA hyperparameter and is an int on real
        # models. It may sit on the top-level config or be nested under a
        # text/LM sub-config (VLM MLA, e.g. kimi_vl -> text_config). The
        # isinstance(int) check guards against mocks where it is a sentinel.
        def _cfg_has_kv_lora(cfg: Any, depth: int = 0) -> bool:
            if cfg is None or depth > 3:
                return False
            if isinstance(getattr(cfg, "kv_lora_rank", None), int):
                return True
            return any(
                _cfg_has_kv_lora(getattr(cfg, sub, None), depth + 1)
                for sub in (
                    "text_config",
                    "llm_config",
                    "language_config",
                    "thinker_config",
                )
            )

        # Config signal. For VLMs the scheduler sees VLMModelAdapter, whose
        # .args delegates to the language model; also probe (_)language_model.
        for holder in (
            model,
            getattr(model, "_language_model", None),
            getattr(model, "language_model", None),
        ):
            if holder is None:
                continue
            if _cfg_has_kv_lora(getattr(holder, "args", None)) or _cfg_has_kv_lora(
                getattr(holder, "config", None)
            ):
                detected = True
                break

        # Architecture signal: an attention submodule carrying the MLA
        # down-projection, latent layernorm, or latent rank. Covers models
        # whose config does not surface kv_lora_rank where the scheduler can
        # see it (e.g. a directly-loaded VLM with a nested text config).
        if not detected and model is not None and hasattr(model, "modules"):
            try:
                for m in model.modules():
                    if (
                        hasattr(m, "kv_a_proj_with_mqa")
                        or hasattr(m, "kv_a_layernorm")
                        or isinstance(getattr(m, "kv_lora_rank", None), int)
                    ):
                        detected = True
                        break
            except Exception:
                pass

        if detected:
            logger.info(
                "TurboQuant disabled: model uses Multi-head Latent Attention "
                "(MLA), which is incompatible with quantized KV cache states; "
                "keeping fp16 KV cache (#1613)."
            )
        self._mla_model = detected
        return detected

    def _model_uses_attention_sinks(self) -> bool:
        """Detect models whose attention path passes sink logits to SDPA.

        TurboQuant's quantized attention kernels currently do not implement the
        sink term used by attention-sink models. Ignoring it silently changes
        the model's attention distribution, so these models must keep fp16 KV
        unless the attention patch falls back to dequantized sink-aware SDPA.
        """
        cached = getattr(self, "_attention_sink_model", None)
        if cached is not None:
            return cached

        detected = False
        model = getattr(self, "model", None)

        def _has_real_sink_attr(obj: Any) -> bool:
            for name in ("sinks", "attention_sink_bias", "attn_sink"):
                value = None
                if isinstance(obj, dict):
                    value = obj.get(name)
                if value is None:
                    data = getattr(obj, "__dict__", {})
                    if isinstance(data, dict):
                        value = data.get(name)
                if isinstance(value, mx.array):
                    return True
                if value is not None and isinstance(value, (int, float, list, tuple)):
                    return True
            return False

        try:
            modules = getattr(model, "modules", None)
        except Exception:
            modules = None
        if type(modules).__module__.startswith("unittest.mock"):
            modules = None
        if not detected and callable(modules):
            try:
                for m in modules():
                    if _has_real_sink_attr(m):
                        detected = True
                        break
            except Exception:
                pass

        if detected:
            logger.info(
                "TurboQuant disabled: model uses attention sinks, which are "
                "not supported by TurboQuant's quantized attention kernels; "
                "keeping fp16 KV cache."
            )
        self._attention_sink_model = detected
        return detected

    def _turboquant_eligible(self, prompt_cache: list[Any]) -> bool:
        """True if this cache layout can safely mix TQ and pass-through caches.

        Plain KVCache layers are TurboQuant-convertible. State-array caches and
        rotating/sliding-window caches are pass-through: they stay in their
        native form while adjacent full-attention KVCache layers are converted.

        MLA models (DeepSeek / GLM-4.7-Flash) and attention-sink models are
        excluded because their attention paths need semantics TurboQuant's
        quantized cache states/kernels do not currently provide.
        """
        from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

        if self._model_uses_mla():
            return False
        if (
            getattr(getattr(self, "model", None), "affine8_kv_attention", False) is True
            and getattr(self, "_turboquant_kv_scheme", "turboquant") != "affine8"
        ):
            return False
        if (
            getattr(self, "_turboquant_kv_scheme", "turboquant")
            not in ("affine4", "affine8")
            and self._model_uses_attention_sinks()
        ):
            return False

        scheme = getattr(self, "_turboquant_kv_scheme", "turboquant")
        uniform_qsa = scheme in ("affine4", "affine8")

        def _ok(c: Any) -> bool:
            class_name = type(c).__name__
            if uniform_qsa and class_name in _QSA_KV_CACHE_TYPES:
                return True
            # Unlimited-OCR's DASH caches keep router state beside K/V and its
            # R-SWA cache overwrites a decode ring. A packed cache drops both.
            if getattr(c, "preserve_auxiliary_kv_state", False) or (
                class_name == "RingSlidingKVCache"
            ):
                return False
            if isinstance(c, (KVCache, _vlm_cache.KVCache)):
                return True
            if isinstance(c, (ArraysCache, _vlm_cache.ArraysCache)):
                return True
            if class_name in (
                "SizedArraysCache",
                "RotatingKVCache",
                "BatchRotatingKVCache",
                "PrefillReadyRotatingKVCache",
                "BufferedRotatingKVCache",
                "TurboQuantKVCache",
                "BatchTurboQuantKVCache",
                "Affine4KVCache",
                "BatchAffine4KVCache",
                "Affine8KVCache",
                "BatchAffine8KVCache",
            ):
                return True
            if class_name in ("MiniMaxM3KVCache", "MiniMaxM3BatchKVCache"):
                return False
            if isinstance(c, (CacheList, _vlm_cache.CacheList)):
                # A KVCache member inside a CacheList converts fine at
                # runtime, but the prefix/SSD store paths dispatch on the
                # layer class ("CacheList") and have no TurboQuant
                # sub-state serialization: the converted member's
                # NamedTuple state is flattened to an anonymous tuple on
                # store and rebuilt as a corrupt dense cache on restore.
                # Until CacheList-level TQ serialization exists, exclude
                # composite layers that contain a convertible KVCache
                # (e.g. inkling's CacheList(KVCache, ArraysCache)).
                if any(
                    type(inner) in (KVCache, _vlm_cache.KVCache) for inner in c.caches
                ):
                    if not getattr(self, "_tq_cachelist_guard_logged", False):
                        self._tq_cachelist_guard_logged = True
                        logger.info(
                            "TurboQuant KV disabled: composite CacheList "
                            "layers with KVCache members have no TQ "
                            "store/restore path yet"
                        )
                    return False
                return all(_ok(inner) for inner in c.caches)
            return False

        return bool(prompt_cache) and all(_ok(c) for c in prompt_cache)

    def _apply_turboquant_kv_empty(self, prompt_cache: list[Any]) -> None:
        """Replace empty KVCache layers with empty TurboQuantKVCache.

        Tokens are quantized on the fly during update_and_fetch, avoiding
        the peak memory spike from storing full-precision KV then converting.
        Used only when there is no prefill history to preserve (the single
        last token is quantized during insert()'s prompt step). Skips the
        last KVCache layer if turboquant_skip_last is set.
        """
        from mlx_lm.models.cache import CacheList, KVCache

        from .turboquant_kv import quantized_cache_class

        scheme = getattr(self, "_turboquant_kv_scheme", "turboquant")
        cache_class = quantized_cache_class(scheme)

        kv_indices = [
            i for i, c in enumerate(prompt_cache) if _is_turboquant_kv_family_cache(c)
        ]
        skip_last = self._turboquant_skip_last and len(kv_indices) > 1
        last_kv_idx = kv_indices[-1] if skip_last else -1

        converted = 0
        bits = float(self._turboquant_kv_bits)
        qsa_bits = int(round(bits))
        for i, cache_obj in enumerate(prompt_cache):
            if type(cache_obj).__name__ == "QSAKVCache" and scheme in (
                "affine4",
                "affine8",
            ):
                if i == last_kv_idx:
                    continue
                prompt_cache[i] = cache_obj.to_quantized(group_size=64, bits=qsa_bits)
                converted += 1
            elif isinstance(cache_obj, (KVCache, _vlm_cache.KVCache)):
                if i == last_kv_idx:
                    continue
                prompt_cache[i] = cache_class(bits=bits)
                converted += 1
            elif isinstance(cache_obj, (CacheList, _vlm_cache.CacheList)):
                new_caches = []
                for c in cache_obj.caches:
                    if isinstance(c, (KVCache, _vlm_cache.KVCache)):
                        new_caches.append(cache_class(bits=bits))
                        converted += 1
                    else:
                        new_caches.append(c)
                cache_obj.caches = tuple(new_caches)
        if converted > 0:
            skip_msg = ", skipped last KVCache layer" if skip_last else ""
            logger.info(
                f"{scheme}: {converted}/{len(prompt_cache)} "
                f"cache layers set to {bits}-bit{skip_msg}"
            )

    def _apply_turboquant_kv_convert(self, prompt_cache: list[Any]) -> None:
        """Convert native full-attention caches to the selected packed format.

        TurboQuant converts after cold prefill to preserve its hidden states.
        Affine formats also convert at prefill entry so subsequent updates
        retain compressed history throughout the request.
        """
        from mlx_lm.models.cache import CacheList, KVCache

        from .turboquant_kv import quantized_cache_class

        scheme = getattr(self, "_turboquant_kv_scheme", "turboquant")
        cache_class = quantized_cache_class(scheme)

        kv_indices = [
            i for i, c in enumerate(prompt_cache) if _is_turboquant_kv_family_cache(c)
        ]
        skip_last = self._turboquant_skip_last and len(kv_indices) > 1
        last_kv_idx = kv_indices[-1] if skip_last else -1

        converted = 0
        bits = float(self._turboquant_kv_bits)
        qsa_bits = int(round(bits))
        for i, cache_obj in enumerate(prompt_cache):
            if type(cache_obj).__name__ == "QSAKVCache" and scheme in (
                "affine4",
                "affine8",
            ):
                if i == last_kv_idx:
                    continue
                prompt_cache[i] = cache_obj.to_quantized(group_size=64, bits=qsa_bits)
                converted += 1
            elif isinstance(cache_obj, (KVCache, _vlm_cache.KVCache)):
                restored_prefix = getattr(cache_obj, _RESTORED_TQ_PREFIX_ATTR, None)
                if restored_prefix is not None:
                    prompt_cache[i] = _requantize_onto_restored_prefix(
                        restored_prefix, cache_obj
                    )
                    converted += 1
                    continue
                if i == last_kv_idx:
                    continue
                prompt_cache[i] = cache_class.from_cache(cache_obj, bits=bits)
                converted += 1
            elif isinstance(cache_obj, (CacheList, _vlm_cache.CacheList)):
                new_caches = []
                for c in cache_obj.caches:
                    if isinstance(c, (KVCache, _vlm_cache.KVCache)):
                        new_caches.append(cache_class.from_cache(c, bits=bits))
                        converted += 1
                    else:
                        new_caches.append(c)
                cache_obj.caches = tuple(new_caches)
        if converted > 0:
            skip_msg = ", skipped last KVCache layer" if skip_last else ""
            logger.info(
                f"{scheme}: converted {converted}/{len(prompt_cache)} "
                f"cache layers to {bits}-bit{skip_msg}"
            )

    def _dequantize_restored_turboquant_prefix(
        self,
        prompt_cache: list[Any],
        prefill_tokens: int,
        request_id: str | None = None,
    ) -> int:
        """Prefill a long suffix over a dense copy of a restored TQ prefix.

        Prefilling over restored TurboQuant layers runs every chunk through
        the slower tiled quantized attention. A suffix longer than one chunk
        dequantizes each layer once instead, if the dense copy fits under the
        prefill peak target. Returns the number of layers converted.
        """
        if getattr(self, "_turboquant_kv_bits", None) is None or not prompt_cache:
            return 0
        restored = [
            (i, c)
            for i, c in enumerate(prompt_cache)
            if type(c).__name__ == "TurboQuantKVCache"
            and c.keys is not None
            and c.offset > 0
        ]
        if not restored:
            return 0
        prefill_tokens = int(prefill_tokens)
        if prefill_tokens <= self._prefill_step_size_for_progress(0, prefill_tokens):
            return 0
        # The end-of-prefill conversion must run, or the layers stay dense.
        if not self._turboquant_eligible(prompt_cache):
            return 0
        dense_type, dtype = _dense_kv_template(prompt_cache, self.model)
        if dtype is None:
            return 0

        horizon = _cache_base_sizes(prompt_cache) + prefill_tokens + 1
        dense_bytes = horizon * sum(
            _turboquant_dense_bytes_per_token(c, dtype) for _, c in restored
        )
        target = Scheduler._prefill_peak_target(self)
        if target > 0:
            current = self._current_usage_bytes()
            floor = 0
            if Scheduler._prefill_shares_memory(self, request_id):
                floor = self._admission_transient_bound(
                    Scheduler._admission_charge_tokens(self, horizon), horizon
                )
            if current + dense_bytes + floor > target:
                logger.info(
                    "Kept restored TurboQuant prefix quantized for a %d-token "
                    "suffix: %.2fGB + dense %.2fGB + floor chunk %.2fGB exceeds "
                    "prefill peak target %.2fGB",
                    prefill_tokens,
                    current / 1024**3,
                    dense_bytes / 1024**3,
                    floor / 1024**3,
                    target / 1024**3,
                )
                return 0

        started = time.perf_counter()
        with mx.stream(self._stream):
            for i, cache_obj in restored:
                keys, values = cache_obj.dequantize()
                dense = dense_type()
                dense.keys = keys.astype(dtype)
                dense.values = values.astype(dtype)
                dense.offset = int(cache_obj.offset)
                mx.eval(dense.keys, dense.values)
                setattr(dense, _RESTORED_TQ_PREFIX_ATTR, cache_obj)
                prompt_cache[i] = dense
                # Return this layer's float32 dequantize buffers before the
                # next layer allocates its own.
                _sync_and_clear_cache(self._stream)
        logger.info(
            "TurboQuant: dequantized %d restored TurboQuant layers "
            "(%d tokens) for a %d-token suffix prefill in %.2fs (+%.2fGB "
            "for the prompt)",
            len(restored),
            int(max(c.offset for _, c in restored)),
            prefill_tokens,
            time.perf_counter() - started,
            dense_bytes / 1024**3,
        )
        return len(restored)

    def _qwen4_prefill_accounting_enabled(self) -> bool:
        monitor = getattr(self, "memory_monitor", None)
        checker = getattr(monitor, "is_qwen4_gathered_prefill_profile", None)
        return callable(checker) and checker() is True

    def _prefill_flat_overhead_enabled(self) -> bool:
        """Use shared flat-overhead accounting without changing Qwen4 route gates."""
        monitor = getattr(self, "memory_monitor", None)
        checker = getattr(monitor, "uses_flat_overhead_accounting", None)
        if callable(checker):
            return checker() is True
        return Scheduler._qwen4_prefill_accounting_enabled(self)

    def _qwen4_text_gathered_pricing(
        self,
        *,
        query_tokens: int,
        cache_tokens: int,
        prompt_cache: list[Any] | None = None,
    ) -> bool:
        if prompt_cache is not None:
            qsa_caches = [
                cache
                for cache in prompt_cache
                if callable(getattr(cache, "reserve_index_capacity", None))
            ]
            if not qsa_caches or any(
                type(cache).__name__ not in ("QSAKVCache", "QSAQuantizedKVCache")
                for cache in qsa_caches
            ):
                return False
        monitor = getattr(self, "memory_monitor", None)
        checker = getattr(monitor, "qwen4_gathered_prefill_route", None)
        return callable(checker) and checker(query_tokens, cache_tokens) is True

    def _prepare_affine_prefill_cache(self, prompt_cache: list[Any]) -> None:
        """Keep full-attention history packed throughout affine prefill."""
        if (
            getattr(self, "_turboquant_kv_bits", None) is not None
            and getattr(self, "_turboquant_kv_scheme", "turboquant")
            in ("affine4", "affine8")
            and self._turboquant_eligible(prompt_cache)
        ):
            with mx.stream(self._stream):
                self._apply_turboquant_kv_convert(prompt_cache)
            if prompt_cache and isinstance(prompt_cache[-1], Affine4KVCache):
                prompt_cache[-1].final_layer = True

    @staticmethod
    def _qwen4_actual_gathered_pricing(
        cache: list[Any], predicted: bool
    ) -> bool:
        """Return the QSA route that the just-finished chunk actually used."""
        routes = [
            route
            for item in cache
            if isinstance(
                route := getattr(item, "_omlx_last_prefill_gathered", None), bool
            )
        ]
        return all(routes) if routes else predicted

    def _guard_prefill_chunk_route(
        self,
        n_tokens: int,
        route: Callable[[int], bool],
        **guard_kwargs: Any,
    ) -> tuple[int, bool]:
        """Guard a chunk, then guard again if the final width changes its route."""
        gathered_core = route(n_tokens)
        n_tokens = self._guard_prefill_chunk(
            n_tokens, gathered_core=gathered_core, **guard_kwargs
        )
        final_route = route(n_tokens)
        if final_route != gathered_core:
            gathered_core = final_route
            n_tokens = self._guard_prefill_chunk(
                n_tokens, gathered_core=gathered_core, **guard_kwargs
            )
        return n_tokens, gathered_core

    def _do_external_prefill(
        self,
        request: "Request",
        tokens: list[int],
        existing_cache: list[Any] | None,
        vlm_embeds: tuple[mx.array, dict[str, Any], int] | None = None,
    ) -> tuple[list[Any], list[int]]:
        """Run prefill externally (outside BatchGenerator) for a single request.

        Args:
            request: The request being prefilled.
            tokens: Full token list to prefill.
            existing_cache: Restored cache from paged SSD (or None).
            vlm_embeds: Optional (inputs_embeds, extra_kwargs, start_offset)
                tuple for VLM requests.

        Returns:
            (prefilled_cache, last_token_list) where last_token_list contains
            the single last token to pass to insert().

        Raises:
            _PrefillAbortedError: If prefill is interrupted by a pending abort.
            RuntimeError: If memory limit exceeded during prefill.
        """
        _mtp_priming.activate_request(self.model, request.request_id)
        request.prefill_started_at = time.monotonic()
        n_tokens = len(tokens)
        if n_tokens <= 1:
            # Nothing to prefill, return cache + tokens as-is.
            Scheduler._dflash_prepare_request(
                self, request, len(request.prompt_token_ids) - n_tokens
            )
            cache = existing_cache or make_prompt_cache(self.model)
            # TurboQuant: a TQ cache here makes _merge_caches() build a
            # BatchTurboQuantKVCache (via the monkey-patched merge), so the
            # one decode token quantizes against TQ history. An empty fresh
            # cache gets empty TQ layers; a restored cache preserves its data.
            if self._turboquant_kv_bits is not None and self._turboquant_eligible(
                cache
            ):
                if existing_cache is None:
                    self._apply_turboquant_kv_empty(cache)
                else:
                    self._apply_turboquant_kv_convert(cache)
            return cache, tokens

        interrupt_batch_timing(getattr(self, "batch_generator", None))
        # Create or reuse cache
        if existing_cache is not None:
            prompt_cache = existing_cache
        else:
            prompt_cache = make_prompt_cache(self.model)

        # Fresh TurboQuant requests run fp16 during the cold prefill loop and
        # are quantized once at the end. A restored TurboQuant prefix runs a
        # long suffix over a dense copy. Affine formats pack each layer's new
        # KV during prefill. Rotating/sliding-window layers remain native
        # pass-through caches; only full-attention KVCache layers are converted.
        Scheduler._dequantize_restored_turboquant_prefix(
            self, prompt_cache, n_tokens - 1, request.request_id
        )
        Scheduler._prepare_affine_prefill_cache(self, prompt_cache)

        # Clear stale mRoPE position state for text-only requests.
        if vlm_embeds is None and hasattr(self.model, "clear_vlm_position_state"):
            self.model.clear_vlm_position_state()
            _seed_text_only_mrope_delta_for_cached_prefill(self.model, request)

        # Boundary snapshot setup
        block_size = self.config.paged_cache_block_size
        boundary_enabled = (
            block_size > 0
            and self.block_aware_cache is not None
            and not getattr(request, "skip_cache_store", False)
            and _prompt_cache_needs_snapshots(prompt_cache)
            # Unsupported layouts never store snapshots; keep full prefill chunks.
            and not self._model_has_unreconstructible_cache()
        )
        if getattr(request, "benchmark_trace", False):
            request.benchmark_boundary_enabled = boundary_enabled
            request.benchmark_cache_block_size = block_size if boundary_enabled else 0
        base_size = max(int(getattr(request, "cached_tokens", 0)), 0)
        if boundary_enabled:
            base_size = _cache_base_sizes(prompt_cache)
        # Sanity check: base_size from cache offsets should match the number
        # of tokens actually cached. A mismatch indicates stale meta_state
        # in a restored RotatingKVCache (e.g. shared layer_meta_states from
        # an earlier store_cache bug). Use cached_tokens which is always
        # derived from block_table.num_tokens and therefore trustworthy.
        if (
            boundary_enabled
            and hasattr(request, "cached_tokens")
            and request.cached_tokens > 0
        ):
            if base_size != request.cached_tokens:
                logger.debug(
                    "Cache base_size mismatch: computed %d, expected %d "
                    "(cached_tokens). Using cached_tokens for boundary "
                    "alignment.",
                    base_size,
                    request.cached_tokens,
                )
                base_size = request.cached_tokens

        # Prepare VLM embeddings for prefill
        embeds_array: mx.array | None = None
        extra_kwargs: dict[str, Any] | None = None
        if vlm_embeds is not None:
            embeds_array, extra_kwargs, start_offset = vlm_embeds
            # Build the restored-prefix views on the engine stream. A
            # worker-default-stream slice here sits at the head of the chunk
            # graph, so MLX bridges it with a cross-stream fence whose
            # producer buffer is only committed at the end of the eval. The
            # Qwen ANE prefill primitive commits and waits on the engine
            # stream buffer mid-eval, so that fence can never be satisfied
            # and the driver times the buffer out (#3305). Fresh prefills
            # never hit this: a full-range slice is a no-op in MLX.
            with mx.stream(self._stream):
                embeds_array = embeds_array[:, start_offset:]  # skip cached portion
                if start_offset > 0 and extra_kwargs:
                    extra_kwargs = _advance_vlm_extra(extra_kwargs, start_offset)
            # Force _position_ids path in language model for cached VLM
            # prefill. Without this, the delta approach gives sequential
            # positions to image tokens that need 3D mRoPE positions.
            # Setting _rope_deltas=None makes the language model use
            # _position_ids (set by get_input_embeddings) instead.
            # Saved and restored after prefill for decode rope_deltas capture.
            # Only applies to mRoPE VLMs (Qwen2-VL, Qwen2.5-VL, GLM-4V, etc.);
            # non-mRoPE VLMs like Gemma 4 have no _rope_deltas attribute.
            _saved_rope_deltas = None
            if start_offset > 0:
                lm = getattr(self.model, "_language_model", None)
                if lm is not None and hasattr(lm, "_rope_deltas"):
                    _saved_rope_deltas = lm._rope_deltas
                    lm._rope_deltas = None
            # Stash so the #1405 requeue path can restore it if this prefill
            # raises before the normal restore below runs.
            request._prefill_saved_rope_deltas = _saved_rope_deltas

        prefix_hook = getattr(self.model, "minimum_prefill_prefix", None)
        minimum_prefix = (
            prefix_hook(tokens)
            if vlm_embeds is not None and callable(prefix_hook)
            else 0
        )
        if not isinstance(minimum_prefix, int):
            minimum_prefix = 0
        if minimum_prefix >= len(tokens):
            raise ValueError("DeepSeek V4 image prompts must end with a text token")
        if minimum_prefix and request.cached_tokens:
            raise ValueError(
                "DeepSeek V4 image prefill requires an uncached image prefix"
            )

        whole_prompt = (
            embeds_array is None
            and getattr(self.model, "prefills_last_token", False) is True
            and not (boundary_enabled and (base_size + n_tokens) % block_size == 0)
        )
        prefill_tokens = tokens if whole_prompt else tokens[:-1]
        last_token = tokens[-1:]
        total_length = len(tokens)

        # Build the input row on the engine stream: the chunk forwards below
        # run inside mx.stream(self._stream), and a worker-default-stream
        # view would split the chunk eval graph across two streams (see the
        # loop comment below).
        with mx.stream(self._stream):
            input_arr = mx.array(prefill_tokens)[None]  # (1, seq_len)
        processed_tokens = 0
        uid = self.request_id_to_uid.get(request.request_id)

        emitted_boundaries: dict[int, int] = {}
        tail_at, end_tail = self._prefill_tail_plan(
            request, base_size, n_tokens, boundary_enabled
        )
        system_at = self._prefill_system_stop(
            request, base_size, n_tokens, boundary_enabled
        )

        # The full prompt length is known here; hand it to the QSA indexer so
        # its arrays are sized once instead of doubling mid-prefill.
        reserve_tokens = _cache_base_sizes(prompt_cache) + n_tokens
        self._reserve_qsa_index_capacity(prompt_cache, reserve_tokens)

        if end_tail and whole_prompt:
            tail_at, end_tail = base_size + n_tokens - 1, False

        Scheduler._announce_first_prefill_chunk(self, input_arr, base_size, boundary_enabled, block_size, embeds_array, prompt_cache, (system_at, tail_at))

        def _chunk_route(n_tokens: int, cache_tokens: int) -> bool:
            return self._qwen4_text_gathered_pricing(
                query_tokens=n_tokens,
                cache_tokens=cache_tokens,
                prompt_cache=prompt_cache,
            )

        while input_arr.shape[1] > 0:
            _trace_chunk_start = time.perf_counter()
            _trace_processed_before = processed_tokens
            remaining = input_arr.shape[1]
            prefill_step_size = self._prefill_step_size_for_progress(
                processed_tokens, remaining
            )
            if reserve_tokens > prefill_step_size:
                Scheduler._reserve_prefill_capacity(
                    self, prompt_cache, reserve_tokens, request
                )
            n_to_process = min(prefill_step_size, remaining)

            if processed_tokens == 0 and self._should_clear_prompt_pool(n_tokens):
                Scheduler._clear_cache(self)

            # Boundary-limited step size
            if boundary_enabled and block_size > 0:
                n_to_process = clamp_prefill_chunk_to_boundary(
                    n_to_process,
                    cache_tokens=base_size + processed_tokens,
                    block_size=block_size,
                )
            # Stop once more at each tail position so its state is captured.
            for stop_at in (system_at, tail_at):
                if stop_at is not None and base_size + processed_tokens < stop_at:
                    n_to_process = min(
                        n_to_process, stop_at - base_size - processed_tokens
                    )

            atomic_prefix = minimum_prefix if processed_tokens == 0 else 0
            if atomic_prefix:
                if boundary_enabled and block_size > 0:
                    atomic_prefix = min(
                        remaining,
                        ((atomic_prefix + block_size - 1) // block_size) * block_size,
                    )
                n_to_process = max(n_to_process, atomic_prefix)

            span = n_to_process
            cache_tokens = base_size + processed_tokens
            gathered_core = _chunk_route(n_to_process, cache_tokens)
            try:
                if not atomic_prefix:
                    needed = self._current_usage_bytes() + self._predicted_chunk_transient(
                        span, cache_tokens, gathered_core=gathered_core
                    )
                    if needed > Scheduler._prefill_peak_target(self) > 0:
                        Scheduler._clear_cache(self)
                    n_to_process = self._adaptive_chunk_size(
                        n_to_process,
                        request_id=request.request_id,
                        loop_label="external",
                        kv_len=cache_tokens,
                        gathered_core=gathered_core,
                    )
                    if Scheduler._prefill_span_ends_at_stop(
                        cache_tokens + span,
                        span >= remaining,
                        block_size if boundary_enabled else 0,
                        (system_at, tail_at),
                    ):
                        n_to_process = spread_throttled_chunk(
                            n_to_process, span, self._prefill_min_chunk_tokens
                        )
                # Check the predicted peak before submitting work to Metal.
                n_to_process, gathered_core = Scheduler._guard_prefill_chunk_route(
                    self,
                    n_to_process,
                    lambda n, kv=cache_tokens: _chunk_route(n, kv),
                    kv_len=cache_tokens,
                    progress=processed_tokens,
                    loop_label="external",
                    request_id=request.request_id,
                    **({"minimum_tokens": atomic_prefix} if atomic_prefix else {}),
                )
            except _PrefillEvictionNeeded:
                # Keep token progress aligned with the advanced KV on retry.
                # Cold requests must also retain their locally created cache.
                if processed_tokens > 0:
                    if existing_cache is None:
                        request.prompt_cache = prompt_cache
                    request.cached_tokens += processed_tokens
                    request.prefill_resumed_tokens += processed_tokens
                    request.remaining_tokens = tokens[processed_tokens:]
                # Admission already passed. A resumed run can pause again
                # before its first chunk and must not be re-admitted.
                request._prefill_resumed = True
                raise

            # Keep token and embedding slices aligned at the final prefill chunk.
            n_to_process = min(n_to_process, remaining)
            throttled = n_to_process < span
            if getattr(request, "benchmark_trace", False):
                request.benchmark_prefill_chunks.append(int(n_to_process))
                request.benchmark_requested_steps.append(int(prefill_step_size))

            _pre_active, _pre_total, _pre_cpu = Scheduler._chunk_memory_sample()
            # External prefill bypasses BatchGenerator, so it must establish
            # the per-engine stream context itself. Native lazy primitives
            # otherwise bind to the worker's unrelated default stream and can
            # fail at mx.eval with "There is no Stream(gpu, X) in current
            # thread" (issue #2170). The chunk views (input slices, VLM embed
            # slices, and the advance views for the next chunk) stay inside
            # the same context: a worker-default-stream view splits the chunk
            # eval graph across two streams and adds a per-chunk cross-stream
            # fence, the synchronization pattern implicated in the #2197 and
            # #2183 engine hangs on macOS 26.
            _trace_model_start = time.perf_counter()
            with (
                Scheduler._chunk_backpressure(self),
                chunk_peak(_pre_active) as peak,
                mx.stream(self._stream),
            ):
                model_kwargs = Scheduler._prefill_forward_kwargs(
                    self,
                    n_to_process,
                    keep_last_logit=whole_prompt and n_to_process == remaining,
                )
                if embeds_array is None:
                    # External text prefill is interleaved chunk-by-chunk with
                    # active decode. A finishing VLM row clears the adapter's
                    # process-local position state, and a decode step may leave
                    # a differently shaped batch delta behind. Rebind this
                    # request immediately before every forward so neither
                    # event can make a singleton Qwen mRoPE chunk restart at
                    # local position zero inside an absolute QSA timeline.
                    _bind_text_prefill_rope_delta(
                        self.model,
                        getattr(request, "rope_deltas", 0.0),
                    )
                    request.text_positions_proven = True
                if embeds_array is not None and embeds_array.shape[1] > 0:
                    model_kwargs["inputs_embeds"] = embeds_array[:, :n_to_process]
                    if extra_kwargs:
                        model_kwargs["vlm_extra_kwargs"] = _slice_vlm_extra(
                            extra_kwargs, n_to_process
                        )
                # Tell gather-ahead models which tokens come next. PLE starts
                # the next chunk's rows; Engram starts its first table read,
                # including on the final chunk so it can activate the carry.
                prefetch = getattr(self.model, "prefetch_ple", None)
                engram_prefetch = getattr(self.model, "prefetch_engram", None)
                rest = remaining - n_to_process
                if embeds_array is None:
                    next_n = (
                        _expected_chunk_len(
                            self._prefill_step_size_for_progress(
                                processed_tokens + n_to_process, rest
                            ),
                            rest,
                            base_size + processed_tokens + n_to_process,
                            boundary_enabled,
                            block_size,
                            (system_at, tail_at),
                        )
                        if rest > 0
                        else 0
                    )
                    if engram_prefetch is not None:
                        engram_prefetch(
                            input_arr[:, n_to_process : n_to_process + next_n],
                            input_arr[:, :n_to_process],
                            cache=prompt_cache,
                        )
                    if prefetch is not None and rest > 0:
                        prefetch(
                            input_arr[:, n_to_process : n_to_process + next_n],
                            input_arr[:, :n_to_process],
                        )
                prefill_model = getattr(self.model, "_omlx_prefill", self.model)
                if _takes_next_prefill_tokens(prefill_model):
                    # A cache-only model may skip work the next chunk replaces.
                    after = processed_tokens + n_to_process
                    model_kwargs["next_prefill_tokens"] = (
                        _expected_chunk_len(
                            self._prefill_step_size_for_progress(after, rest),
                            rest,
                            base_size + after,
                            boundary_enabled,
                            block_size,
                            (system_at, tail_at),
                        )
                        if rest > 0
                        else 0
                    )
                chunk_start = base_size + processed_tokens
                capture_from = self._dflash_prefill_capture(
                    request,
                    prefill_model,
                    chunk_start,
                    n_to_process,
                    model_kwargs,
                    first_chunk=processed_tokens == 0,
                )
                _bind_prefill_prompt_ids(self.model, request)
                prefill_out = prefill_model(
                    input_arr[:, :n_to_process],
                    cache=prompt_cache,
                    **model_kwargs,
                )
                if capture_from is not None:
                    self._dflash_seed_prefill(
                        request, prefill_out, capture_from, chunk_start + capture_from
                    )
                if "logits_to_keep" in model_kwargs:
                    request.prompt_logits = getattr(prefill_out, "logits", prefill_out)
                del prefill_out
                mx.eval(
                    [] if request.prompt_logits is None else request.prompt_logits,
                    [c.state for c in prompt_cache],
                )
                input_arr = input_arr[:, n_to_process:]
                if embeds_array is not None:
                    embeds_array = embeds_array[:, n_to_process:]
                    if extra_kwargs:
                        extra_kwargs = _advance_vlm_extra(extra_kwargs, n_to_process)
            _trace_model_ms = (time.perf_counter() - _trace_model_start) * 1000.0
            Scheduler._note_prefill_speed(self, n_to_process, _trace_model_ms)
            _post_active, _post_total, _post_cpu = Scheduler._chunk_memory_sample()
            _throttle_pre = _pre_active + _pre_cpu
            _throttle_post = _post_total + max(_pre_cpu, _post_cpu)
            if Scheduler._qwen4_prefill_accounting_enabled(self):
                actual_gathered_core = Scheduler._qwen4_actual_gathered_pricing(
                    prompt_cache, gathered_core
                )
                if actual_gathered_core != gathered_core:
                    logger.info(
                        "Qwen4 prefill pricing route corrected after execution: "
                        "rid=%s predicted=%s actual=%s query=%d kv_len=%d",
                        request.request_id,
                        "gathered" if gathered_core else "mask_dense",
                        "gathered" if actual_gathered_core else "mask_dense",
                        n_to_process,
                        base_size + processed_tokens,
                    )
                gathered_core = actual_gathered_core
            self._record_chunk_transient(
                n_to_process,
                _throttle_pre,
                _throttle_post,
                request_id=request.request_id,
                loop_label="external",
                kv_len=base_size + processed_tokens,
                requested_step=prefill_step_size,
                throttled=throttled,
                gathered_core=gathered_core,
                peak_growth_bytes=peak.growth_bytes,
                unowned_pool_bytes=Scheduler._unowned_pool_bytes(
                    self,
                    n_to_process,
                    _pre_total - _pre_active,
                    _post_total - _post_active,
                ),
            )
            self._maybe_record_fixed_state_bytes(prompt_cache)
            # Enforcer-requested hard-pressure drain. The flag's normal
            # consumption point is the end-of-step cleanup, but this loop
            # runs inside a single step() for the whole prefill — minutes at
            # a time — so without a chunk-boundary drain the enforcer's
            # reclaim request can never land before its abort escalation
            # (measured: aborts 0.1GB over the watermark with 3.7GB pooled).
            if self._consume_pressure_clear():
                Scheduler._clear_cache(self)

            processed_tokens += n_to_process

            # Progress callback
            if uid is not None:
                self._on_prompt_progress([(uid, processed_tokens, total_length)])

            # Boundary snapshot emission
            if boundary_enabled:
                total_tokens = base_size + processed_tokens
                if should_emit_prefill_boundary(
                    total_tokens=total_tokens,
                    block_size=block_size,
                    last_emitted_tokens=emitted_boundaries.get(request.request_id, -1),
                ):
                    self._emit_prefill_boundary_snapshot(
                        request, prompt_cache, total_tokens
                    )
                    emitted_boundaries[request.request_id] = total_tokens
                elif total_tokens in (tail_at, system_at):
                    self._emit_prefill_tail_snapshot(
                        request, prompt_cache, total_tokens
                    )

            Scheduler._check_post_prefill_memory(
                self,
                request_id=request.request_id,
                chunk_tokens=n_to_process,
                processed_tokens=processed_tokens,
                total_tokens=total_length,
                loop_label="external",
            )

            # Check for pending aborts between prefill chunks.
            abort_uids = self._check_pending_aborts_for_uids(
                [uid] if uid is not None else []
            )
            if abort_uids:
                logger.info(
                    f"Prefill interrupted at {processed_tokens}/"
                    f"{total_length} tokens: "
                    f"{len(abort_uids)} request(s) aborted"
                )
                if vlm_embeds is not None and _saved_rope_deltas is not None:
                    self.model._language_model._rope_deltas = _saved_rope_deltas
                request._prefill_saved_rope_deltas = None
                # A client cancel keeps this progress; the cache is only
                # reachable here, so extract it before the references drop.
                if (
                    request.request_id in self._abort_keep_cache_ids
                    and self._abort_keeps_cache(request)
                ):
                    request._abort_store_prepared = self._prepare_abort_prefill_store(
                        request, prompt_cache
                    )

                # Drop partial-prefill references before clearing the Metal pool.
                # Otherwise the traceback frame can keep large KV/cache arrays
                # alive until after the abort handler returns.
                input_arr = None
                embeds_array = None
                extra_kwargs = None
                model_kwargs = {}
                prompt_cache = None
                Scheduler._clear_cache(self)
                raise _PrefillAbortedError(abort_uids, processed_tokens)

            if self._should_clear_prompt_pool(
                n_tokens
            ) and not Scheduler._next_chunk_fits_beside_pool(
                self,
                _expected_chunk_len(
                    self._prefill_step_size_for_progress(processed_tokens, rest),
                    rest,
                    base_size + processed_tokens,
                    boundary_enabled,
                    block_size,
                    (system_at, tail_at),
                )
                if rest > 0
                else 0,
                base_size + processed_tokens,
            ):
                Scheduler._clear_cache(self)
            self._accrue_decode_debt(time.perf_counter() - _trace_chunk_start)
            if getattr(request, "benchmark_trace", False):
                _trace_total_ms = (
                    time.perf_counter() - _trace_chunk_start
                ) * 1000.0
                _ane_sequence = int(
                    getattr(request, "benchmark_ane_sequence_length", 0) or 0
                )
                _ane_full_tiles, _ane_tail_tokens = (0, n_to_process)
                if _ane_sequence > 0:
                    _ane_full_tiles, _ane_tail_tokens = divmod(
                        n_to_process, _ane_sequence
                    )
                logger.info(
                    "[benchmark-prefill] rid=%s path=external chunk_tokens=%d "
                    "processed=%d->%d kv_before=%d requested_step=%d "
                    "boundary_enabled=%s cache_block_size=%d ane_tile=%d "
                    "ane_full_tiles=%d ane_tail_tokens=%d model_cache_ms=%.3f "
                    "total_ms=%.3f overhead_ms=%.3f",
                    request.request_id,
                    n_to_process,
                    _trace_processed_before,
                    processed_tokens,
                    base_size + _trace_processed_before,
                    prefill_step_size,
                    boundary_enabled,
                    block_size if boundary_enabled else 0,
                    _ane_sequence,
                    _ane_full_tiles,
                    _ane_tail_tokens,
                    _trace_model_ms,
                    _trace_total_ms,
                    max(0.0, _trace_total_ms - _trace_model_ms),
                )

            if vlm_embeds is not None and Scheduler._media_prefill_should_yield(
                self,
                request,
                remaining=input_arr.shape[1],
                position=base_size + processed_tokens,
                processed=processed_tokens,
                minimum_prefix=minimum_prefix,
                tail_at=tail_at,
            ):
                if existing_cache is None:
                    request.prompt_cache = prompt_cache
                request.cached_tokens += processed_tokens
                request.prefill_resumed_tokens += processed_tokens
                request.remaining_tokens = tokens[processed_tokens:]
                request._prefill_resumed = True
                if _saved_rope_deltas is not None:
                    self.model._language_model._rope_deltas = _saved_rope_deltas
                request._prefill_saved_rope_deltas = None
                raise _PrefillYieldNeeded

        # Emit final boundary snapshot if prompt lands exactly on boundary,
        # otherwise capture the tail state the prefill just produced.
        if boundary_enabled:
            total_tokens = base_size + processed_tokens
            if should_emit_prefill_boundary(
                total_tokens=total_tokens,
                block_size=block_size,
                last_emitted_tokens=emitted_boundaries.get(request.request_id, -1),
            ):
                self._emit_prefill_boundary_snapshot(
                    request, prompt_cache, total_tokens
                )
            elif end_tail and processed_tokens > 0 and total_tokens % block_size != 0:
                self._emit_prefill_tail_snapshot(request, prompt_cache, total_tokens)

        if self._should_clear_prompt_pool(n_tokens):
            Scheduler._clear_cache(self)

        # Restore _rope_deltas after cached VLM prefill (for decode capture)
        if vlm_embeds is not None and _saved_rope_deltas is not None:
            self.model._language_model._rope_deltas = _saved_rope_deltas
        request._prefill_saved_rope_deltas = None

        # Quantize the completed fp16 KV cache to TurboQuant for decode.
        # Done here (after the prefill loop, after boundary snapshots are
        # captured fp16) so prefill hidden states stay exact and the paged-SSD
        # format is unchanged. _merge_caches() then builds a
        # BatchTurboQuantKVCache when this request is inserted. Gated to dense
        # KVCache models — chunked/rotating caches stay fp16.
        if self._turboquant_kv_bits is not None and self._turboquant_eligible(
            prompt_cache
        ):
            self._apply_turboquant_kv_convert(prompt_cache)

        if getattr(request, "cached_tokens", 0) > 0:
            with mx.stream(self._stream):
                _materialize_cache_storage(prompt_cache)

        return prompt_cache, last_token

    # ------------------------------------------------------------------
    # Adaptive prefill throttle
    # ------------------------------------------------------------------

    # Discrete step sizes used by the watermark-based throttle. Each tier
    # halves SDPA-fallback transient (∝ query_len × kv_len), so crossing
    # one tier under memory pressure roughly doubles the available
    # headroom for the next chunk's intermediates.
    _PREFILL_STEP_TIERS: tuple[int, ...] = (1024, 512)

    # Safety margin applied to the headroom (hard_cap - current) when sizing
    # a chunk predictively. The remaining 10% absorbs estimator error and
    # Metal command-buffer overhead above the modeled SDPA + KV growth.
    _PREFILL_HEADROOM_SAFETY: float = 0.90

    # Default fraction of the physical abort cap we allow a chunk's predicted
    # PEAK to reach. ProcessMemoryEnforcer can override this per tier. The
    # remaining headroom is reserved for Metal command-buffer overhead: a chunk
    # whose peak lands on the wired limit can make Metal abort the command
    # buffer asynchronously (kIOGPUCommandBufferCallbackError OutOfMemory) —
    # an uncatchable SIGABRT — so we keep a hard margin below it.
    _PREFILL_ABORT_MARGIN: float = 0.90

    # Safety multiplier on the predicted per-chunk transient. The transient
    # scales with query_len * kv_len, so per-token cost grows with context
    # length; this covers one chunk's worth of growth + measurement noise.
    _PREFILL_TRANSIENT_SAFETY: float = 1.3
    _MEMORY_ADMISSION_STALL_TIMEOUT_S: float = 60.0
    _STORE_CACHE_ADMISSION_STALL_TIMEOUT_S: float = 60.0

    def _predicted_chunk_transient(
        self, n_tokens: int, kv_len: int, *, gathered_core: bool = False
    ) -> float:
        """Predict additional memory needed for the next prefill chunk.

        Generic models use the largest static, EWMA, or last-chunk estimate,
        including recent reclaim. Flat-overhead profiles (Qwen4 QSA, GLM-5.x
        DSA) use their nonlinear static profile plus observed overhead
        released from the pool. Retained overhead is already included in
        current footprint and must not be charged again.
        """
        if n_tokens <= 0:
            return 0.0
        per_token = 0.0
        static_per_token = 0.0
        recent_reclaim = 0
        tracker = self._prefill_transient_tracker
        if self.memory_monitor is not None:
            static = self.memory_monitor.estimate_chunk_transient_bytes(
                n_tokens,
                kv_len + n_tokens,
                gathered_core=gathered_core,
            )
            static += self.memory_monitor.estimate_prompt_kv_bytes(n_tokens)
            static_per_token = float(static) / n_tokens
            per_token = static_per_token
        qwen4_flat_overhead = Scheduler._prefill_flat_overhead_enabled(self)
        if tracker is not None:
            if qwen4_flat_overhead:
                # Qwen4 models token-scaled work statically. Add measured
                # overhead only after the pool releases it for reallocation.
                return (
                    static_per_token * n_tokens * self._PREFILL_TRANSIENT_SAFETY
                    + tracker.flat_overhead_charge_for(gathered_core, n_tokens)
                )
            # Dense SDPA and gathered QSA have different cost curves. The
            # tracker keeps their measured histories separate, so switching
            # paths cannot reintroduce a stale dense charge after the first
            # gathered sample.
            ewma = tracker.bytes_per_token_for(gathered_core)
            recent_reclaim = tracker.recent_reclaim_bytes
            scaled = tracker.scaled_tokens_for(gathered_core, n_tokens) / n_tokens
            per_token = max(per_token, ewma * scaled)
            last_n_tokens = tracker.last_n_tokens_for(gathered_core)
            last_delta_bytes = tracker.last_delta_bytes_for(gathered_core)
            # Charge an EWMA outlier only while its own prefill runs. Once
            # admission rejects every full step, nothing else replaces it.
            owner = tracker.outlier_owner_for(gathered_core)
            if owner is not None:
                request = self.requests.get(owner)
                if request is None or request.status != RequestStatus.WAITING:
                    last_delta_bytes = 0
            if last_n_tokens > 0 and last_delta_bytes > 0:
                measured = last_delta_bytes / last_n_tokens
                per_token = max(per_token, measured * scaled)
        base_prediction = per_token * n_tokens * self._PREFILL_TRANSIENT_SAFETY
        reallocation_prediction = (
            static_per_token * n_tokens * self._PREFILL_TRANSIENT_SAFETY
            + recent_reclaim
        )
        return max(base_prediction, reallocation_prediction)

    def full_chunk_bytes(self) -> int:
        """Memory the prefill guard predicts for one chunk of the full size."""
        step = self._base_prefill_step_size(0, sys.maxsize)
        return int(self._predicted_chunk_transient(step, step))

    def _admission_transient_bound(
        self, n_tokens: int, kv_len: int, *, gathered_core: bool = False
    ) -> float:
        """Transient charge for admission and the guard's pass/abort gates.

        The largest FLOOR-SIZE chunk transient observed this session is a
        floor no prediction should undercut: a throttled prefill cannot get
        under it by shrinking (gemma-4 measured 786-1177MB at 32-token
        chunks), so admitting below it converts a deterministic pre-abort
        into a probabilistic mid-prefill abort. Only floor-size samples
        feed the max — big-chunk transients differ by an order of magnitude
        on some models (Qwen3.6: ~3GB at 2048 tokens) and belong to the
        throttle, which shrinks chunks long before admission's charge is
        relevant. The observed max gets no extra safety multiplier — it is
        already the max of noisy samples, kv_len growth is covered by the
        predicted term, and the abort cap itself keeps a margin below the
        ceiling.

        Chunk sizing uses ``_predicted_chunk_transient`` after the guard
        verifies this floor can fit. Shrinking cannot reduce the observed
        size-invariant bound.
        """

        bound = self._predicted_chunk_transient(
            n_tokens, kv_len, gathered_core=gathered_core
        )
        tracker = self._prefill_transient_tracker
        if tracker is not None:
            bound = max(
                bound,
                float(tracker.observed_max_bytes_for(gathered_core)),
            )
        return bound

    def _prefill_abort_cap(self) -> int:
        """Safety cap a chunk's predicted peak must stay under.

        Uses the stable abort limit (min(static, metal_cap)) with a margin so
        we never submit a chunk that could trip the async Metal OOM. Falls back
        to the dynamic hard limit before the abort limit is propagated.
        """
        cap = self._memory_abort_limit_bytes or self._memory_hard_limit_bytes
        return int(cap * self._prefill_abort_margin) if cap > 0 else 0

    def _admission_limit_bytes(self) -> int:
        """The line admission estimates must stay under.

        The enforcer kills running requests at the hard WATERMARK
        (ceiling * hard_threshold, typically 95%), not at the raw hard
        limit — the remaining 5% is its reaction margin. Admitting a
        request whose predicted peak lands in that band means it starts,
        burns a minute of prefill, and dies at the watermark anyway
        (measured: every residual mid-abort across three A/B regimes sat
        in this band). Comparing against the watermark converts those into
        upfront 400s. Falls back to the hard limit before the enforcer has
        propagated a watermark.

        The chunk sizer and MLX backpressure hold a prefill under hard limit
        x headroom safety, below the watermark. Admission uses that line too,
        or a final KV between the two runs its tail at the floor chunk and
        aborts in the watermark band. The physical safety cap has its own
        check in _preflight_safety_rejection.
        """
        hard_limit = self._memory_hard_limit_bytes
        watermark = self._memory_hard_watermark_bytes
        limits = [v for v in (hard_limit, watermark) if v > 0]
        if hard_limit > 0:
            headroom = getattr(self, "_prefill_headroom_safety", None)
            if headroom is None:
                headroom = Scheduler._PREFILL_HEADROOM_SAFETY
            limits.append(int(hard_limit * headroom))
        return min(limits) if limits else 0

    def _hot_cache_limit_factor(self) -> float:
        """Least a prefill limit rises per byte the hot-cache reservation drops.

        Each limit is (ceiling - reservation) times one of these ratios.
        """
        headroom = getattr(self, "_prefill_headroom_safety", None)
        if headroom is None:
            headroom = Scheduler._PREFILL_HEADROOM_SAFETY
        ratios = [headroom, self._prefill_abort_margin]
        hard_limit = self._memory_hard_limit_bytes
        watermark = self._memory_hard_watermark_bytes
        if hard_limit > 0 and watermark > 0:
            ratios.append(watermark / hard_limit)
        return max(0.0, min(1.0, *ratios))

    def _cached_prefix_bytes(self, cached_tokens: int) -> int:
        monitor = self.memory_monitor
        if monitor is None or cached_tokens <= 0:
            return 0
        return int(monitor.estimate_resident_kv_bytes(cached_tokens))

    def _releasable_hot_cache_credit(self, own_prefix_bytes: int) -> int:
        """Limit the hot cache gives back once a request is admitted.

        Route preflight cannot protect the request's prefix blocks yet, so it
        counts this instead of releasing hot cache. ``own_prefix_bytes``
        bounds the request's own cached prefix, which stays protected.
        """
        reserved = self._memory_hot_cache_reserved_bytes
        if reserved <= 0:
            return 0
        releasable = getattr(
            getattr(self.config, "hot_cache_budget", None), "releasable_bytes", None
        )
        if callable(releasable):
            held = releasable(self.get_active_hot_cache_block_hashes())
        else:
            held = self._hot_cache_cpu_bytes()
        held = min(held - own_prefix_bytes, reserved)
        return int(max(0, held) * self._hot_cache_limit_factor())

    def _prefill_abort_description(self) -> tuple[int, int, float]:
        """Return (base cap, safety cap, margin) for diagnostics."""
        base_cap = self._memory_abort_limit_bytes or self._memory_hard_limit_bytes
        safety_cap = self._prefill_abort_cap()
        return base_cap, safety_cap, self._prefill_abort_margin

    # Two pauses, not one: a marginal pooled-buffer reclaim can satisfy the
    # first pass's target check while buying only a couple of minutes of KV
    # growth on a long prompt — and the durable rung behind it (shedding the
    # requesting model's ANE prefill banks) is then unreachable when the
    # pressure returns, because the request has spent its only retry. The
    # second pause is bounded the same way the first is: every rung in
    # EnginePool's ladder is attempt-once per call, idle victims are
    # naturally exhausted, and a pass with nothing left to give costs one
    # ~100ms pause before the guard falls back to throttling as before.
    _MAX_PREFILL_EVICTION_RETRIES = 2
    # A sized offload slot release reaches the floor in at most four steps.
    _MAX_OFFLOAD_SLOT_PAUSES = 4

    def _offload_slot_pause(self, request_id: str, request: Any) -> bool:
        """True when this pause's ladder will release MoE offload slots.

        Such pauses keep the two counted pauses for the hot cache and idle
        models. The release is skipped while another request runs, so then
        the pause counts."""
        releasable = getattr(self, "moe_offload_releasable", None)
        if releasable is None:
            return False
        if getattr(request, "prefill_offload_pauses", 0) >= getattr(
            self, "_MAX_OFFLOAD_SLOT_PAUSES", Scheduler._MAX_OFFLOAD_SLOT_PAUSES
        ):
            return False
        if any(rid != request_id for rid in getattr(self, "running", {})):
            return False
        return releasable() > 0

    def _releasable_offload_bytes(self) -> int:
        releasable = self.moe_offload_releasable
        return releasable() if releasable is not None else 0

    def _waits_for_offload_slots(self, request: "Request") -> bool:
        if self.running and self._moe_offload_slots_released:
            return True
        return (
            request.prefill_eviction_retries >= self._MAX_PREFILL_EVICTION_RETRIES
            and not getattr(request, "_prefill_resumed", False)
            and self._num_admitted_requests() > 0
            and self._releasable_offload_bytes() > 0
            and self.preflight_eviction_request(
                num_prompt_tokens=request.num_prompt_tokens,
                cached_tokens=request.cached_tokens,
            )
            is not None
        )

    def _raise_prefill_eviction_if_available(
        self,
        *,
        request_id: str,
        current: int,
        target_cap: int,
        predicted_transient: int,
        requested_tokens: int,
        reason: str,
    ) -> None:
        """Pause a request once so EngineCore can evict idle LRU models."""
        request = self.requests.get(request_id)
        if request is None:
            return
        max_retries = getattr(
            self,
            "_MAX_PREFILL_EVICTION_RETRIES",
            Scheduler._MAX_PREFILL_EVICTION_RETRIES,
        )
        if target_cap <= 0 or predicted_transient <= 0:
            return
        if Scheduler._offload_slot_pause(self, request_id, request):
            request.prefill_offload_pauses = (
                getattr(request, "prefill_offload_pauses", 0) + 1
            )
        elif request.prefill_eviction_retries >= max_retries:
            return
        else:
            request.prefill_eviction_retries += 1
        config = getattr(self, "config", None)
        eviction_request = PrefillEvictionRequest(
            request_id=request_id,
            model_id=getattr(config, "model_name", ""),
            current_bytes=int(current),
            target_cap_bytes=int(target_cap),
            predicted_transient_bytes=int(predicted_transient),
            requested_tokens=int(requested_tokens),
            reason=reason,
        )
        logger.info(
            "Request %s needs prefill headroom before throttling "
            "(reason=%s, current=%.2fGB, predicted=%.2fGB, target=%.2fGB)",
            request_id,
            reason,
            current / 1024**3,
            predicted_transient / 1024**3,
            target_cap / 1024**3,
        )
        raise _PrefillEvictionNeeded(eviction_request)

    def _guard_prefill_chunk(
        self,
        n_tokens: int,
        *,
        kv_len: int,
        progress: int,
        loop_label: str,
        request_id: str | None = None,
        gathered_core: bool = False,
        minimum_tokens: int = 0,
    ) -> int:
        """Clamp/abort a prefill chunk so its predicted peak can never reach
        the physical Metal cap (the uncatchable async OOM crash).

        Returns a chunk size whose predicted peak fits under the margined cap
        (possibly shrunk from ``n_tokens``). If even the minimum chunk would
        not fit after a reclaim, raises a clean RuntimeError — the context is
        genuinely too large for available memory. That message intentionally
        does NOT contain "Memory limit exceeded", so ``_requeue_or_fail_prefill``
        fails it fast with a clear error rather than looping a doomed retry.
        """
        base_cap, cap, margin = self._prefill_abort_description()
        if cap <= 0:
            return n_tokens
        current = self._current_usage_bytes()
        if (
            current
            + self._admission_transient_bound(
                n_tokens, kv_len, gathered_core=gathered_core
            )
            <= cap
        ):
            return n_tokens

        # Predicted to breach — reclaim transients and re-measure once.
        current = Scheduler._reclaim_settled_headroom(self)
        min_chunk = max(
            1, min(self._prefill_min_chunk_tokens, n_tokens), minimum_tokens
        )
        min_transient = self._admission_transient_bound(
            min_chunk, kv_len, gathered_core=gathered_core
        )
        if current + min_transient > cap:
            maybe_raise_eviction = getattr(
                self, "_raise_prefill_eviction_if_available", None
            )
            if request_id is not None and callable(maybe_raise_eviction):
                maybe_raise_eviction(
                    request_id=request_id,
                    current=current,
                    target_cap=cap,
                    predicted_transient=int(min_transient),
                    requested_tokens=min_chunk,
                    reason="prefill_safety_cap",
                )
            logger.warning(
                "[guard:%s] context too large at progress=%d kv_len=%d: "
                "%.2fGB + min-chunk transient exceeds prefill safety cap "
                "%.2fGB (%d%% of effective ceiling %.2fGB)",
                loop_label,
                progress,
                kv_len,
                current / 1024**3,
                cap / 1024**3,
                round(margin * 100),
                base_cap / 1024**3,
            )
            # Instrumentation for the qwen35 memory-guard investigation
            # (docs/qwen35-hardening-and-optimization.md Phase 0.1): the
            # admission bound is dominated near the ceiling by terms that
            # don't shrink with KV bit-depth, but which term actually binds
            # is unconfirmed. Log each contributor separately so a rejection
            # is diagnosable from one log line instead of re-deriving it.
            tracker = self._prefill_transient_tracker
            observed_max = (
                float(tracker.observed_max_bytes_for(gathered_core))
                if tracker is not None
                else 0.0
            )
            ane_reservation = (
                float(getattr(self.memory_monitor, "_ane_prefill_transient_bytes", 0))
                if self.memory_monitor is not None
                else 0.0
            )
            logger.warning(
                "[guard:%s] admission terms: current=%.2fGB predicted_transient=%.2fGB "
                "observed_max_bytes=%.2fGB ane_prefill_transient_bytes=%.2fGB",
                loop_label,
                current / 1024**3,
                min_transient / 1024**3,
                observed_max / 1024**3,
                ane_reservation / 1024**3,
            )
            binding_str, advice = describe_ceiling_binding(
                static=self._memory_static_ceiling_bytes,
                # See _preflight_safety_rejection: the abort limit this cap
                # derives from is min(static, metal_cap) by design.
                dynamic=(
                    0
                    if self._memory_abort_limit_bytes
                    else self._memory_dynamic_ceiling_bytes
                ),
                metal_cap=self._memory_metal_cap_bytes,
                metal_cap_raw=getattr(self, "_memory_metal_cap_raw_bytes", 0),
                tier=self._memory_guard_tier,
                current=current,
                fmt=format_bytes,
                tail="reduce context length",
                hot_cache=getattr(self, "_memory_hot_cache_reserved_bytes", 0),
            )
            message = (
                "Prefill context too large for available memory "
                f"(pre-chunk guard at {progress} tokens, kv_len={kv_len}): "
                "predicted peak would exceed prefill safety cap "
                f"{cap / 1024**3:.1f}GB "
                f"({round(margin * 100)}% of {binding_str} ceiling "
                f"{base_cap / 1024**3:.1f}GB). {advice}."
            )
            raise PrefillMemoryExceededError(
                message=message,
                request_id=request_id,
                estimated_bytes=int(current + min_transient),
                limit_bytes=int(cap),
            )

        # The floor fits — size against the actual candidate prediction.
        n_fit = Scheduler._largest_fitting_prefill_chunk(
            self,
            n_tokens,
            min_chunk,
            cap - current,
            kv_len,
            gathered_core=gathered_core,
        )
        # Same quantization as the adaptive throttle: an off-grid size here
        # would reintroduce the near-miss buffers _snap_chunk_size exists to
        # avoid.
        n_fit = max(minimum_tokens, self._snap_chunk_size(n_fit, n_tokens))
        if n_fit < n_tokens:
            logger.debug(
                "[guard:%s] shrink %d -> %d at progress=%d kv_len=%d "
                "(current=%.2fGB cap=%.2fGB)",
                loop_label,
                n_tokens,
                n_fit,
                progress,
                kv_len,
                current / 1024**3,
                cap / 1024**3,
            )
        return n_fit

    def _largest_fitting_prefill_chunk(
        self,
        requested: int,
        min_chunk: int,
        headroom: float,
        kv_len: int,
        *,
        gathered_core: bool,
    ) -> int:
        """Size against the candidate's prediction, including fixed costs.

        Generic models also include size-independent reclaimed pool bytes.
        Scaling a larger chunk's prediction proportionally discounts that
        charge and can return a chunk whose predicted peak exceeds headroom.
        The floor remains the caller's fallback when no candidate fits; the
        pre-chunk guard must reject that case before submitting work.
        """
        if (
            self._predicted_chunk_transient(
                requested, kv_len, gathered_core=gathered_core
            )
            <= headroom
        ):
            # Reclaim may have made the original (possibly off-grid) slice
            # fit. Do not shrink it or enlarge a tail to the configured floor.
            return requested
        step = max(1, self._prefill_min_chunk_tokens)
        low = max(1, (min_chunk + step - 1) // step)
        high = requested // step
        best = min(requested, min_chunk)
        while low <= high:
            units = (low + high) // 2
            candidate = units * step
            predicted = self._predicted_chunk_transient(
                candidate, kv_len, gathered_core=gathered_core
            )
            if predicted <= headroom:
                best = candidate
                low = units + 1
            else:
                high = units - 1
        return best

    def _snap_chunk_size(self, n: int, requested: int) -> int:
        """Quantize a throttled chunk to a multiple of the min-chunk floor.

        A sliding-window layer allocates ``max_size + n - 1`` per chunk
        (mlx_lm RotatingKVCache._update_concat), so each distinct chunk size
        asks MLX for a distinct buffer size. MLX only reuses a pooled buffer
        within ``min(2*size, size + 2*page_size)`` of the request, which above
        ~32KB is a near-exact match (mlx/backend/common/buffer_cache.h). The
        throttle used to emit 33, 34, 36, 40, 41, 56 ... as headroom/per_token
        happened to land, so the pool filled with buffers 1-3% off from each
        other and none could serve the next request.

        Traced over one 20k gemma-4 prefill: of 10,143 requests for the
        chunk-32 buffer, 5,329 missed, and the pool's nearest candidate was
        only 0.9-3% larger in most of them — buffers left by neighbouring
        chunk sizes. Quantizing collapses those onto one size per multiple.

        Chunks at or below the floor keep their size (a short tail before a
        block boundary), and an unthrottled chunk is returned untouched.
        """
        grid = max(1, self._prefill_min_chunk_tokens)
        if n >= requested or n <= grid:
            return n
        return (n // grid) * grid

    def _adaptive_chunk_size(
        self,
        requested: int,
        *,
        request_id: str,
        loop_label: str,
        kv_len: int = 0,
        gathered_core: bool = False,
        probe: bool = False,
    ) -> int:
        """Size the next prefill chunk so its predicted peak stays under a
        safety margin below the hard cap.

        The chunk is sized so that ``current + predicted_transient(n) <=
        hard_cap * safety``. If the full requested chunk already fits, it runs
        unchanged — no behavior change on healthy traffic. Crucially the gate
        is on the *predicted peak*, not on current memory crossing the soft
        watermark: a single large chunk's transient (e.g. MoE prefill at tens
        of MB/token) can blow the ceiling from a low baseline before current
        ever reaches the watermark, which is the failure this prevents.

        Two predictors feed the sizing:
          - Measured: once the per-scheduler EWMA has samples, use its
            ``bytes_per_token`` (× the same 1.2 safety factor ``predict()``
            applies) — this is measurement-based and model-agnostic.
          - First chunk (no samples yet): fall back to the static SDPA + KV
            growth estimate for the requested candidate chunk. ``kv_len`` is
            the current context span (cached prefix + already-prefilled
            tokens), so a large prefix-cache hit with a small suffix is
            throttled correctly without classifying large prefill chunks as
            vector-path traffic.

        The discrete watermark tiers are retained as a *secondary clamp* —
        they only ever shrink further, never enlarge the predicted size.

        The chunk-end memory check (``self._memory_hard_limit_bytes``
        comparison in the prefill loops) remains the safety net: if memory
        still exceeds the cap after this shrink, the loop attempts reclaim
        (``_reclaim_prefill_headroom``) and, failing that, raises so the
        #1405 cleanup path can requeue or emit ``finish_reason="error"``.

        Args:
            requested: The chunk size the caller would have used without
                throttle (already clamped by boundary alignment).
            request_id: For debug log correlation.
            loop_label: "external" or "chunked_step", used only for debug
                log identification.
            kv_len: Current context span (base/cached + processed tokens)
                used for the first-chunk static peak-growth estimate.

        Returns:
            The chunk size to actually process (>= 1, <= requested).
        """
        soft_base = self._memory_limit_bytes
        hard_cap = self._memory_hard_limit_bytes
        if soft_base <= 0 or hard_cap <= 0 or requested <= 0:
            return requested

        current = self._current_usage_bytes()
        min_chunk = max(1, self._prefill_min_chunk_tokens)
        # Conservative per-token peak growth (measured-last / EWMA / static, ×
        # safety) — see _predicted_chunk_transient. Anchored on the most recent
        # measurement so it tracks growth with kv_len instead of lagging behind
        # a long-run average.
        per_token = self._predicted_chunk_transient(
            requested, kv_len, gathered_core=gathered_core
        ) / requested
        predictor = "measured" if per_token > 0 else "none"

        # Keep each chunk's predicted peak under the LOWER of the dynamic
        # throttle target and the prefill safety cap, so the peak can never
        # reach the Metal wall (the uncatchable async OOM).
        target = Scheduler._prefill_peak_target(self)
        soft_watermark = int(soft_base * self._prefill_safe_zone_ratio)

        store = getattr(self, "_boundary_snapshot_store", None)
        if not probe and store is not None and store.pending_bytes:
            floor = self._admission_transient_bound(
                min(min_chunk, requested), kv_len, gathered_core=gathered_core
            )
            needed = current + floor - self._prefill_abort_cap()
            if needed > 0:
                store.wait_for_release(needed, timeout=_POOL_RELEASE_WAIT_S)
                current = self._current_usage_bytes()

        if per_token <= 0:
            # No usable predictor (e.g. model info unavailable). Fall back to
            # the legacy watermark gate so we never run unbounded.
            if current < soft_watermark:
                return requested
            if self._prefill_speed_priority:
                return requested
            n_fit = requested
        else:
            # Predicted-peak gate: if the FULL requested chunk fits under the
            # target it runs unchanged (covers all healthy traffic). Gated on
            # the predicted peak, not on current crossing the soft watermark —
            # a single big chunk's transient can blow the cap from a low
            # baseline (MoE prefill at tens of MB/token), the failure this
            # prevents.
            if current + per_token * requested <= target:
                return requested
            maybe_raise_eviction = getattr(
                self, "_raise_prefill_eviction_if_available", None
            )
            # A probe only prices the chunk: no eviction pause or notice.
            if callable(maybe_raise_eviction) and not probe:
                maybe_raise_eviction(
                    request_id=request_id,
                    current=current,
                    target_cap=target,
                    predicted_transient=int(per_token * requested),
                    requested_tokens=requested,
                    reason="adaptive_prefill_throttle",
                )
            if self._prefill_speed_priority:
                # Speed priority: never shrink. Idle-model eviction above
                # still gets its chance to free memory; beyond that, the
                # pre-chunk guard and the post-chunk memory check abort
                # cleanly instead of crawling at floor-size chunks.
                return requested
            headroom = max(target - current, 0)
            n_fit = Scheduler._largest_fitting_prefill_chunk(
                self,
                requested,
                min_chunk,
                headroom,
                kv_len,
                gathered_core=gathered_core,
            )

        n = max(min_chunk, min(requested, n_fit))

        # Secondary clamp: once in the watermark caution zone, cap by the
        # discrete tiers so a mispredicting EWMA can't run an oversized chunk
        # in deep pressure. Skipped below the watermark so a low-baseline chunk
        # with ample headroom isn't needlessly shrunk. Descending through the
        # tiers instead of dropping to the floor once the target is crossed was
        # measured and rejected: gemma-4 at a 31.56GB ceiling aborted at both
        # 60k and 70k tokens, because the chunks spent at 512/256/128 while
        # already over the target pushed usage past the abort watermark before
        # the ladder reached the floor.
        # Flat-overhead profiles never read the EWMA: they size from the static
        # profile plus measured pool overhead, so a tier would only discard the
        # chunk that prediction fits. Weights alone above the watermark
        # (Qwen3.8-Flash-Next on 128 GB) cut every throttled chunk to 512.
        band_ratio = -1.0
        if (
            current >= soft_watermark
            and hard_cap > soft_watermark
            and not Scheduler._prefill_flat_overhead_enabled(self)
        ):
            band = hard_cap - soft_watermark
            band_ratio = max(0.0, min(1.0, (current - soft_watermark) / band))
            if band_ratio < 0.50:
                bucket = self._PREFILL_STEP_TIERS[0]  # 1024
            else:
                bucket = self._PREFILL_STEP_TIERS[1]  # 512
            n = max(min_chunk, min(n, bucket))

        # The minimum chunk must not enlarge a short tail or boundary slice.
        n = min(requested, n)
        default_step = self.config.prefill_step_size
        if n < default_step < requested:
            default_step_charge = self._predicted_chunk_transient(
                default_step, kv_len, gathered_core=gathered_core
            )
            tracker = self._prefill_transient_tracker
            measured_width = tracker.last_n_tokens_for(gathered_core)
            if measured_width > default_step:
                default_step_charge = max(
                    default_step_charge, tracker.last_delta_bytes_for(gathered_core)
                )
            if measured_width > 0 and current + default_step_charge <= target:
                n = default_step

        n = self._snap_chunk_size(n, requested)

        if (
            n < requested
            and not probe
            and request_id not in self._throttle_notified_requests
        ):
            self._throttle_notified_requests.add(request_id)
            binding_str, advice = describe_ceiling_binding(
                static=self._memory_static_ceiling_bytes,
                dynamic=self._memory_dynamic_ceiling_bytes,
                metal_cap=self._memory_metal_cap_bytes,
                metal_cap_raw=getattr(self, "_memory_metal_cap_raw_bytes", 0),
                tier=self._memory_guard_tier,
                current=current,
                fmt=format_bytes,
                tail="reduce context length",
                hot_cache=getattr(self, "_memory_hot_cache_reserved_bytes", 0),
            )
            logger.info(
                "Prefill throttled for %s: chunk %d -> %d "
                "(usage %.2fGB vs sizing target %.2fGB, %s ceiling %.2fGB, "
                "per_token=%.1fKB, floor=%d). Prefill runs slower until usage "
                "drops. %s.",
                request_id,
                requested,
                n,
                current / 1024**3,
                target / 1024**3,
                binding_str,
                hard_cap / 1024**3,
                per_token / 1024,
                min_chunk,
                advice,
            )

        if n < requested:
            logger.debug(
                "[throttle:%s] shrink rid=%s chunk %d -> %d "
                "(predictor=%s per_token=%.1fKB current=%.2fGB "
                "target=%.2fGB ceiling=%.2fGB kv_len=%d band_ratio=%.2f)",
                loop_label,
                request_id,
                requested,
                n,
                predictor,
                per_token / 1024,
                current / 1024**3,
                target / 1024**3,
                hard_cap / 1024**3,
                kv_len,
                band_ratio,
            )
        return n

    def get_cached_mlx_active_memory_bytes(self) -> int:
        """Return the last MLX active-memory sample taken on the executor."""
        return self._last_mlx_active_memory_bytes

    def get_cached_mlx_memory_bytes(self) -> int:
        """Return the last MLX active + buffer-pool sample from the executor."""
        return self._last_mlx_active_memory_bytes + getattr(
            self, "_last_mlx_cache_memory_bytes", 0
        )

    def _hot_cache_cpu_bytes(self) -> int:
        """Return serialized hot-cache bytes safe to exclude from phys guard."""
        config = getattr(self, "config", None)
        budget = getattr(config, "hot_cache_budget", None)
        if budget is not None:
            try:
                return max(0, int(getattr(budget, "total_bytes", 0)))
            except Exception:
                logger.debug("Failed to read shared hot-cache byte budget")
                return 0

        manager = getattr(self, "paged_ssd_cache_manager", None)
        if manager is None:
            return 0

        try:
            stats = manager.get_stats()
            return max(0, int(getattr(stats, "hot_cache_size_bytes", 0)))
        except Exception:
            try:
                return max(0, int(getattr(manager, "_hot_cache_total_bytes", 0)))
            except Exception:
                logger.debug("Failed to read local hot-cache byte counter")
                return 0

    def _reserve_qsa_index_capacity(self, cache_list: Any, tokens: int) -> int:
        """Reserve the full prompt length on caches that expose the QSA hook."""
        if not cache_list or tokens <= 0:
            return 0
        reserved = 0
        for c in cache_list:
            reserve = getattr(c, "reserve_index_capacity", None)
            if reserve is None:
                continue
            reserve(int(tokens))
            reserved += 1
        if reserved:
            logger.info(
                f"Reserved QSA indexer capacity for {int(tokens)} tokens "
                f"across {reserved} caches"
            )
        return reserved

    def _admission_charge_tokens(self, prefill_tokens: int) -> int:
        """Chunk width admission charges for a prefill of ``prefill_tokens``.

        Context priority can shrink any chunk to the floor. Speed priority
        never shrinks, so it charges the widest step of the prompt's
        schedule, which model schedules raise past the configured size
        (Qwen4-Exp runs 8192 after the first chunk of a long prompt).
        """
        if not getattr(self, "_prefill_speed_priority", False):
            return max(1, self._prefill_min_chunk_tokens)
        total = max(1, int(prefill_tokens))
        widest = processed = 0
        while processed < total:
            step = max(
                1, int(self._base_prefill_step_size(processed, total - processed))
            )
            widest = max(widest, step)
            processed += step
        return widest

    def _prefill_shares_memory(self, request_id: str | None) -> bool:
        """Whether another request in this process is decoding or prefilling."""
        if getattr(self, "running", None):
            return True
        for other in getattr(self, "prefilling", ()):
            if getattr(other, "request_id", None) != request_id:
                return True
        others_decoding = getattr(self, "_others_decoding", None)
        return bool(others_decoding()) if callable(others_decoding) else False

    def _reserve_prefill_capacity(
        self, cache_list: Any, tokens: int, request: Request | None = None
    ) -> int:
        """Size growing caches for the whole prompt in one allocation.

        A plain KVCache grows in 256-token steps by copying the whole cache
        into a new buffer, and each old copy stays in the MLX pool. Head
        shapes are known once a chunk has run, so the first call after that
        grows each cache once and later chunks write in place. Caches with a
        ``reserve_prefill_capacity`` hook (DeepSeek V4 PoolingCache, the
        affine4/affine8 and Qwen4-Exp QSA caches) can bound the decode
        headroom by the remaining reply length.

        Skipped unless the grown caches fit under the prefill peak target.
        While other requests are in flight, one admission charge chunk must
        also fit, so the reserve cannot starve their next chunk. A lone
        prompt was already charged for that chunk at admission. A skipped
        prompt grows as before under the chunk guard.
        Returns the number of caches grown.
        """
        if not cache_list or tokens <= 0:
            return 0

        def plan(headroom: bool) -> tuple[list, int]:
            plans, total = [], 0
            for c in _iter_leaf_caches(cache_list):
                capacity, added = _kv_capacity_plan(c, tokens, headroom=headroom)
                hook = getattr(c, "prefill_capacity_bytes", None)
                if not added and callable(hook):
                    extra = (
                        _kv_decode_headroom(tokens, _MLXKVCache.step) if headroom else 0
                    )
                    bound = getattr(c, "prefill_decode_headroom", None)
                    if callable(bound):
                        remaining = _insert_max_tokens(request) if request else None
                        extra = bound(extra, remaining)
                    capacity = int(tokens) + extra
                    added = int(hook(capacity))
                if added > 0:
                    plans.append((c, capacity))
                    total += added
            return plans, total

        plans, total = plan(True)
        if not plans:
            return 0
        # A prefix restored from the SSD cache may still be lazy. Load it
        # before measuring, so this check and the chunk guard see it.
        with mx.stream(self._stream):
            mx.eval(
                [
                    a
                    for c, _ in plans
                    for a in (getattr(c, "keys", None), getattr(c, "values", None))
                    if isinstance(a, mx.array)
                ]
            )
        target = Scheduler._prefill_peak_target(self)
        if target > 0:
            current = self._current_usage_bytes()
            chunk = self._admission_transient_bound(
                Scheduler._admission_charge_tokens(self, int(tokens)), int(tokens)
            )
            request_id = request.request_id if request else None
            floor = chunk if Scheduler._prefill_shares_memory(self, request_id) else 0
            if current + total + chunk > target:
                exact_plans, exact_total = plan(False)
                pool = self._last_mlx_cache_memory_bytes
                if (
                    current + exact_total + floor > target
                    and current - pool + exact_total + floor <= target
                ):
                    _sync_and_clear_cache(self._stream)
                    logger.info(
                        "Cleared %.2fGB of pooled Metal buffers to reserve "
                        "prefill capacity for %d tokens",
                        pool / 1024**3,
                        int(tokens),
                    )
                    current = self._current_usage_bytes()
                if current + total + chunk > target:
                    plans, total = exact_plans, exact_total
            if current + total + floor > target:
                # Once per prompt; the check repeats every chunk.
                if getattr(self, "_reserve_skip_logged", None) == id(cache_list):
                    return 0
                self._reserve_skip_logged = id(cache_list)
                logger.info(
                    "Skipped prefill capacity reserve for %d tokens: "
                    "%.2fGB + %.2fGB + floor chunk %.2fGB exceeds prefill "
                    "peak target %.2fGB",
                    int(tokens),
                    current / 1024**3,
                    total / 1024**3,
                    floor / 1024**3,
                    target / 1024**3,
                )
                return 0
        with mx.stream(self._stream):
            for c, capacity in plans:
                if type(c) in _STEP_GROWN_KV_CACHE_TYPES:
                    mx.eval(grow_kv_capacity(c, capacity))
                else:
                    mx.eval(c.reserve_prefill_capacity(capacity))
                # Return each replaced buffer before growing the next cache,
                # so a large restored prefix is never held twice across all
                # layers. Nothing later reuses these sizes.
                _sync_and_clear_cache(self._stream)
        self._prefill_chunk_pool = None
        logger.info(
            "Reserved prefill capacity for %d tokens across %d caches (+%.2fGB)",
            int(tokens),
            len(plans),
            total / 1024**3,
        )
        return len(plans)

    def _current_usage_bytes(self, *, refresh_mlx_active: bool = True) -> int:
        """Current memory usage for scheduler-side guard checks.

        Scheduler steps run on the MLX executor thread, so they can refresh
        mx.get_active_memory() safely. Event-loop callers such as early
        preflight use the cached executor sample and phys_footprint instead.
        """
        active = self._last_mlx_active_memory_bytes
        cache = getattr(self, "_last_mlx_cache_memory_bytes", 0)
        if refresh_mlx_active:
            active = max(0, int(mx.get_active_memory()))
            cache = max(0, int(mx.get_cache_memory()))
            self._last_mlx_active_memory_bytes = active
            self._last_mlx_cache_memory_bytes = cache
            self._last_mlx_active_memory_at = time.monotonic()
        hot_cache_cpu_bytes = getattr(self, "_hot_cache_cpu_bytes", None)
        if callable(hot_cache_cpu_bytes):
            hot_cache_bytes = hot_cache_cpu_bytes()
        else:
            hot_cache_bytes = Scheduler._hot_cache_cpu_bytes(self)
        phys = (
            int(get_phys_footprint())
            - unreleased_graphics_bytes(active + cache, fresh=refresh_mlx_active)
            - hot_cache_bytes
        )
        # Invariant: a kept cache is dropped unless the priced request takes it.
        kept = getattr(self, "_kept_turn_cache", None)
        if kept is not None and kept.request_id not in self.requests:
            active -= kept.nbytes
            phys -= kept.nbytes
        return max(active, phys, 0)

    def get_active_hot_cache_block_hashes(self) -> set[bytes]:
        """Return hot-cache block hashes owned by admitted or queued requests."""
        manager = getattr(self, "paged_cache_manager", None)
        if manager is None:
            return set()

        hashes: set[bytes] = set()
        # A request paused for prefill eviction waits with its block table.
        active_requests = (
            list(self.running.values()) + list(self.prefilling) + list(self.waiting)
        )
        for request in active_requests:
            block_table = getattr(request, "block_table", None)
            if block_table is None:
                continue
            for block_id in getattr(block_table, "block_ids", []) or []:
                try:
                    block = manager.blocks[block_id]
                    block_hash = getattr(block, "block_hash", None)
                except Exception:
                    continue
                if block_hash is not None:
                    hashes.add(bytes(block_hash))
        return hashes

    def _clear_memory_admission_blocker(self, request_id: str | None = None) -> None:
        if (
            request_id is not None
            and request_id != self._memory_admission_blocked_request_id
        ):
            return
        self._memory_admission_blocked_request_id = None
        self._memory_admission_blocked_since = 0.0

    def _clear_store_cache_admission_blocker(
        self, request_id: str | None = None
    ) -> None:
        if (
            request_id is not None
            and request_id != self._store_cache_admission_blocked_request_id
        ):
            return
        self._store_cache_admission_blocked_request_id = None
        self._store_cache_admission_blocked_since = 0.0

    def _dflash_prefill_capture(
        self,
        request: "Request",
        prefill_model: Any,
        start: int,
        n_tokens: int,
        model_kwargs: dict,
        first_chunk: bool = False,
    ) -> Optional[int]:
        drafter = _block_drafter_for(self.model)
        # The VLM adapter's _omlx_prefill is a bound method that forwards to
        # the same model; other prefill hooks cannot return layer captures.
        prefill_owner = getattr(prefill_model, "__self__", prefill_model)
        if drafter is None or prefill_owner is not self.model:
            return None
        keep_from = len(request.prompt_token_ids) - drafter.window
        if first_chunk:
            Scheduler._dflash_prepare_request(self, request, start)
        end = start + n_tokens
        if end <= keep_from:
            return None
        model_kwargs["capture_layer_ids"] = list(drafter.target_layer_ids)
        return max(0, keep_from - start)

    def _dflash_prepare_request(self, request: "Request", cached: int) -> None:
        drafter = _block_drafter_for(self.model)
        if drafter is None or request.bypass_prefix_cache:
            return
        if cached > max(len(request.prompt_token_ids) - drafter.window, 0):
            drafter.prepare_request(
                request.request_id,
                request.prompt_token_ids,
                cached,
                _cache_keys(request),
            )

    def _dflash_seed_prefill(
        self, request: "Request", output: Any, keep_from: int, position: int
    ) -> None:
        drafter = _block_drafter_for(self.model)
        hidden = getattr(output, "hidden_states", None)
        if drafter is None or not hidden:
            return
        captured = [layer[:, keep_from:] for layer in hidden]
        mx.eval(captured)
        drafter.seed_request(request.request_id, captured, position)

    def _dflash_bind_uid(self, request_id: str, uid: int) -> None:
        drafter = _block_drafter_for(self.model)
        if drafter is not None:
            drafter.bind_uid(request_id, uid)

    def _clear_request_admission_bookkeeping(self, request_id: str) -> None:
        _mtp_priming.release_request(getattr(self, "model", None), request_id)
        drafter = _block_drafter_for(getattr(self, "model", None))
        if drafter is not None:
            drafter.release_request(request_id)
        self._cache_freshness_waits.pop(request_id, None)
        prefetch = self._ssd_prefetches.pop(request_id, None)
        if prefetch is not None:
            prefetch.future.cancel()
        self._prefix_cache_prepared.discard(request_id)
        self._throttle_notified_requests.discard(request_id)
        self._clear_memory_admission_blocker(request_id)
        self._clear_store_cache_admission_blocker(request_id)

    def _note_memory_admission_progress(self, now: float | None = None) -> None:
        """Restart the memory admission timeout after completed work."""
        if self._memory_admission_blocked_request_id is not None:
            self._memory_admission_blocked_since = (
                time.monotonic() if now is None else now
            )

    def _memory_admission_stall_output(self, reason: str) -> RequestOutput | None:
        """Fail one head-of-line request after persistent memory admission stall."""
        if not self.waiting:
            self._clear_memory_admission_blocker()
            return None

        request = self.waiting[0]
        request_id = request.request_id
        now = time.monotonic()
        if request_id != self._memory_admission_blocked_request_id:
            self._memory_admission_blocked_request_id = request_id
            self._memory_admission_blocked_since = now
            return None

        timeout = getattr(
            self,
            "_MEMORY_ADMISSION_STALL_TIMEOUT_S",
            Scheduler._MEMORY_ADMISSION_STALL_TIMEOUT_S,
        )
        if now - self._memory_admission_blocked_since < timeout:
            return None

        stalled_for = now - self._memory_admission_blocked_since
        self.waiting.popleft()
        self._release_paged_cache_for_request(request_id)
        self.requests.pop(request_id, None)
        self._clear_request_admission_bookkeeping(request_id)
        get_prefill_tracker().remove(request_id)
        self._clear_memory_admission_blocker(request_id)

        _binding, advice = describe_ceiling_binding(
            static=self._memory_static_ceiling_bytes,
            dynamic=self._memory_dynamic_ceiling_bytes,
            metal_cap=self._memory_metal_cap_bytes,
            metal_cap_raw=getattr(self, "_memory_metal_cap_raw_bytes", 0),
            tier=self._memory_guard_tier,
            current=self._current_usage_bytes(refresh_mlx_active=False),
            fmt=format_bytes,
            tail=["reduce context length", "lower hot_cache_max_size"],
        )
        message = (
            "Request could not be admitted because no request or cache cleanup "
            "progress was observed "
            f"for {stalled_for:.1f}s ({reason}). {advice}."
        )
        logger.warning("Memory admission stalled for %s: %s", request_id, message)
        return RequestOutput(
            request_id=request_id,
            finished=True,
            finish_reason="error",
            error=message,
            error_code="memory_admission_stalled",
            error_metadata={
                "request_id": request_id,
                "reason": reason,
                "stalled_seconds": int(stalled_for),
            },
        )

    def _store_cache_admission_stall_output(
        self,
        reason: str,
        *,
        gate_in_flight: int,
        gate_cap: int,
        pending_cleanups: int,
    ) -> RequestOutput | None:
        """Fail one head-of-line request after persistent store-cache stall."""
        if not self.waiting:
            self._clear_store_cache_admission_blocker()
            return None

        request = self.waiting[0]
        request_id = request.request_id
        now = time.monotonic()
        if request_id != self._store_cache_admission_blocked_request_id:
            self._store_cache_admission_blocked_request_id = request_id
            self._store_cache_admission_blocked_since = now
            return None

        timeout = getattr(
            self,
            "_STORE_CACHE_ADMISSION_STALL_TIMEOUT_S",
            Scheduler._STORE_CACHE_ADMISSION_STALL_TIMEOUT_S,
        )
        if now - self._store_cache_admission_blocked_since < timeout:
            return None

        stalled_for = now - self._store_cache_admission_blocked_since
        self.waiting.popleft()
        self._release_paged_cache_for_request(request_id)
        self.requests.pop(request_id, None)
        self._clear_request_admission_bookkeeping(request_id)
        get_prefill_tracker().remove(request_id)

        message = (
            "Request could not be admitted because store-cache cleanup stayed "
            f"full for {stalled_for:.1f}s ({reason}). The previous response "
            "cache is still being persisted; retry after the cache writer drains "
            "or reduce cache/write pressure."
        )
        logger.warning(
            "Store-cache admission stalled for %s: %s "
            "(in_flight=%d pending_cleanups=%d cap=%d)",
            request_id,
            message,
            gate_in_flight,
            pending_cleanups,
            gate_cap,
        )
        return RequestOutput(
            request_id=request_id,
            finished=True,
            finish_reason="error",
            error=message,
            error_code="store_cache_admission_stalled",
            error_metadata={
                "request_id": request_id,
                "reason": reason,
                "stalled_seconds": int(stalled_for),
                "store_cache_in_flight": gate_in_flight,
                "pending_store_cleanups": pending_cleanups,
                "store_cache_cap": gate_cap,
            },
        )

    def _bypass_hot_cache_under_pressure(self) -> bool:
        """Return True when SSD-backed hot-cache acceleration should be bypassed."""
        if not self._prefill_memory_guard:
            return False
        if self._memory_limit_bytes <= 0:
            return False
        config = getattr(self, "config", None)
        if config is None:
            return False
        if getattr(config, "hot_cache_only", False):
            return False
        if int(getattr(config, "hot_cache_max_size", 0) or 0) <= 0:
            return False
        if getattr(self, "paged_ssd_cache_manager", None) is None:
            return False
        try:
            current = self._current_usage_bytes()
        except Exception:
            logger.debug("Failed to sample memory for hot-cache pressure bypass")
            return False
        return current >= self._memory_limit_bytes

    def _clear_cache(self) -> None:
        """Clear the Metal pool and account for flat-overhead buffers that may return."""
        tracker = getattr(self, "_prefill_transient_tracker", None)
        track = (
            tracker is not None
            and Scheduler._prefill_flat_overhead_enabled(self)
        )
        # The pool size is exact at clear time. The kernel footprint lags the
        # release, so a footprint delta read here can miss the whole pool.
        pooled = int(mx.get_cache_memory())
        residual = _graphics_residual() if pooled > 0 else None
        _sync_and_clear_cache(self._stream)
        if residual is not None:
            Scheduler._note_pool_release(self, residual)
        self._prefill_chunk_pool = None
        if track:
            tracker.record_flat_reclaim(max(0, pooled))

    # Matches ProcessMemoryEnforcer._POOL_RECLAIM_FLOOR.
    _PRE_STORE_POOL_CLEAR_FLOOR_BYTES = 2 * 1024**3
    _SHORT_PROMPT_POOL_BYTES = 2 * 1024**3

    def _clear_pool_before_store(self) -> None:
        if not self._prefill_memory_guard or self._memory_limit_bytes <= 0:
            return
        pooled = int(mx.get_cache_memory())
        if pooled <= self._PRE_STORE_POOL_CLEAR_FLOOR_BYTES:
            return
        if self._current_usage_bytes() < self._memory_limit_bytes:
            return
        # Do not wait behind a store that already holds the lock.
        if not _mx_buffer_access_lock.acquire(blocking=False):
            return
        try:
            Scheduler._clear_cache(self)
        finally:
            _mx_buffer_access_lock.release()
        logger.info(
            "Cleared %.2fGB of pooled Metal buffers before cache store",
            pooled / 1024**3,
        )

    # A chunk always gets this much room above live MLX memory, so a tight
    # headroom makes MLX run the chunk slower instead of one op at a time.
    _CHUNK_BACKPRESSURE_FLOOR_BYTES = 512 * 1024**2

    def _prefill_peak_target(self) -> int:
        """Usage a prefill chunk's peak must stay under (0 = no target)."""
        hard_cap = self._memory_hard_limit_bytes
        if hard_cap <= 0:
            return 0
        headroom_safety = getattr(self, "_prefill_headroom_safety", None)
        if headroom_safety is None:
            headroom_safety = Scheduler._PREFILL_HEADROOM_SAFETY
        safe_target = int(hard_cap * headroom_safety)
        abort_cap = self._prefill_abort_cap()
        return min(safe_target, abort_cap) if abort_cap > 0 else safe_target

    @contextmanager
    def _chunk_backpressure(self):
        """Hold MLX memory at the prefill peak target while a chunk runs.

        The guard sizes a chunk from a prediction. If the chunk needs more,
        MLX waits for in-flight command buffers to retire before it encodes
        further ops, so the chunk runs slower instead of crossing the target.
        """
        target = (
            Scheduler._prefill_peak_target(self)
            if getattr(self, "_prefill_memory_guard", False)
            else 0
        )
        if target <= 0:
            yield
            return
        current = self._current_usage_bytes()
        headroom = max(target - current, Scheduler._CHUNK_BACKPRESSURE_FLOOR_BYTES)
        set_chunk_memory_limit(id(self), self._last_mlx_active_memory_bytes + headroom)
        try:
            yield
        finally:
            set_chunk_memory_limit(id(self), None)

    @staticmethod
    def _chunk_memory_sample() -> tuple[int, int, int]:
        """Return (MLX active, MLX active + pool, CPU footprint) bytes.

        MLX counters change as soon as buffers are allocated or pooled. The
        kernel footprint keeps charging a cleared pool for a while, so only
        its CPU part (phys minus graphics) is read.
        """
        active = max(0, int(mx.get_active_memory()))
        pooled = max(0, int(mx.get_cache_memory()))
        return active, active + pooled, get_non_graphics_footprint()

    def _unowned_pool_bytes(self, n_tokens: int, pre_pool: int, post_pool: int) -> int:
        """Return pre-chunk pool this chunk did not fill, and record what it owns.

        Only a previous chunk of the same width leaves reusable buffers.
        Decode buffers and a wider chunk's pool are already in current usage.
        """
        owned = 0
        last = getattr(self, "_prefill_chunk_pool", None)
        if last is not None and last[1] == n_tokens:
            owned = last[0]
        unowned = min(max(0, pre_pool - owned), post_pool)
        self._prefill_chunk_pool = (post_pool - unowned, n_tokens)
        return unowned

    def _record_chunk_transient(
        self,
        n_tokens: int,
        pre_bytes: int,
        post_bytes: int,
        *,
        request_id: str,
        loop_label: str,
        kv_len: int = 0,
        requested_step: int | None = None,
        throttled: bool = False,
        gathered_core: bool = False,
        peak_growth_bytes: int | None = None,
        unowned_pool_bytes: int = 0,
    ) -> None:
        """Record footprint growth after a completed prefill chunk.

        Qwen4 subtracts static work and records residual allocator overhead
        without scaling it by token count. Other models retain token-linear
        observations. Negative deltas record released buffers; positive deltas
        repay reallocation charges. Partial speed-priority chunks do not
        replace representative overhead or full-step measurements.
        """
        delta = post_bytes - pre_bytes - unowned_pool_bytes
        monitor = getattr(self, "memory_monitor", None)
        if (
            MemoryMonitor is not None
            and isinstance(monitor, MemoryMonitor)
            and monitor.uses_flat_overhead_accounting()
        ):
            if peak_growth_bytes is None:
                return
            min_chunk = max(1, self._prefill_min_chunk_tokens)
            representative = n_tokens >= min_chunk and not (
                getattr(self, "_prefill_speed_priority", False)
                and requested_step is not None
                and n_tokens < requested_step
            )
            static = monitor.estimate_chunk_transient_bytes(
                n_tokens,
                kv_len + n_tokens,
                gathered_core=gathered_core,
            ) + monitor.estimate_prompt_kv_bytes(n_tokens)
            self._prefill_transient_tracker.observe_flat_overhead(
                n_tokens,
                peak_growth_bytes,
                static_bytes=static,
                gathered_core=gathered_core,
                representative=representative,
            )
            logger.debug(
                "[throttle:%s] flat-overhead rid=%s n=%d kv_len=%d "
                "peak=%.2fMB static=%.2fMB overhead=%.2fMB debt=%.2fMB",
                loop_label,
                request_id,
                n_tokens,
                kv_len,
                peak_growth_bytes / 1024**2,
                static / 1024**2,
                self._prefill_transient_tracker.flat_overhead_bytes_for(
                    gathered_core
                )
                / 1024**2,
                self._prefill_transient_tracker.reclaim_debt_bytes_for(
                    gathered_core
                )
                / 1024**2,
            )
            return
        # The reclaim ledger sees every measurement, including samples the
        # EWMA gates below skip: a release on a sub-floor tail must still be
        # priced, and any positive growth confirms the pool reallocation and
        # drops the one-shot charge — leaving it armed after the footprint
        # recovered would double count against the guard's gates.
        if delta <= 0:
            self._prefill_transient_tracker.record_reclaim(-delta)
        else:
            self._prefill_transient_tracker.clear_reclaim()
        min_chunk = max(1, self._prefill_min_chunk_tokens)
        if n_tokens < min_chunk:
            logger.debug(
                "[throttle:%s] measure rid=%s n=%d delta=%.2fMB "
                "(skipped: tail < min_chunk=%d)",
                loop_label,
                request_id,
                n_tokens,
                delta / 1024**2,
                min_chunk,
            )
            return
        if delta <= 0:
            logger.debug(
                "[throttle:%s] measure rid=%s n=%d delta=%dB "
                "(excluded from EWMA; tracked as reclaim)",
                loop_label,
                request_id,
                n_tokens,
                delta,
            )
            return
        partial = requested_step is not None and n_tokens < requested_step
        if getattr(self, "_prefill_speed_priority", False) and partial:
            logger.debug(
                "[throttle:%s] measure rid=%s n=%d delta=%.2fMB "
                "(skipped: speed partial < requested_step=%d)",
                loop_label,
                request_id,
                n_tokens,
                delta / 1024**2,
                requested_step,
            )
            return
        if (
            unowned_pool_bytes > 0
            and delta
            < self._prefill_transient_tracker.bytes_per_token_for(gathered_core)
            * self._prefill_transient_tracker.scaled_tokens_for(gathered_core, n_tokens)
        ):
            return
        self._prefill_transient_tracker.update(
            n_tokens,
            delta,
            floor_sample=n_tokens <= min_chunk,
            gathered_core=gathered_core,
            request_id=request_id,
            cut_short=partial and not throttled,
        )
        logger.debug(
            "[throttle:%s] measure rid=%s n=%d kv_len=%d transient=%.2fMB unowned_pool=%.2fMB per_token=%.1fKB ewma=%.1fKB observed_max=%.1fMB samples=%d",
            loop_label,
            request_id,
            n_tokens,
            kv_len,
            delta / 1024**2,
            unowned_pool_bytes / 1024**2,
            (delta / max(n_tokens, 1)) / 1024,
            self._prefill_transient_tracker.bytes_per_token_for(gathered_core)
            / 1024,
            self._prefill_transient_tracker.observed_max_bytes_for(gathered_core)
            / 1024**2,
            self._prefill_transient_tracker.samples_for(gathered_core),
        )

    def _prefill_forward_kwargs(self, n: int, *, keep_last_logit: bool = False) -> dict:
        kwargs = {}
        if keep_last_logit:
            kwargs["logits_to_keep"] = 1
        elif self._supports_skip_lm_head():
            kwargs["skip_lm_head"] = True
        if self._groups_offloaded_experts and n > self.config.prefill_step_size:
            kwargs["expert_batch_step"] = self.config.prefill_step_size
        return kwargs

    def _supports_skip_lm_head(self) -> bool:
        """Whether prefill can omit the vocabulary projection.

        Wrappers may accept the flag without implementing it for every model.
        Honor their explicit capability before checking the call signature.
        The result is cached once per scheduler.
        """
        supported = getattr(self, "_skip_lm_head_supported", None)
        if supported is None:
            try:
                call = getattr(type(self.model), "__call__", None)
                capability = getattr(self.model, "supports_skip_lm_head", None)
                supported = bool(
                    capability is not False
                    and call is not None
                    and "skip_lm_head" in inspect.signature(call).parameters
                )
            except Exception:
                supported = False
            self._skip_lm_head_supported = supported
            if supported:
                logger.info(
                    "Prefill lm_head skip enabled: chunk logits are discarded, "
                    "vocabulary projection deferred to first decode step."
                )
        return supported

    def _maybe_record_fixed_state_bytes(self, cache_list: Any) -> None:
        """Measure the GDN/Mamba fixed recurrent-state footprint once.

        ArraysCache state shapes are unknown until the first forward, so
        this probe runs right after the first prefill chunk's eval and
        feeds the per-sequence constant term of
        ``MemoryMonitor.estimate_resident_kv_bytes``. One-shot: after the
        first attempt (successful or empty) the hot path is a flag check.
        """
        if self._fixed_state_recorded or not self._fixed_state_measure_armed:
            return
        if self.memory_monitor is None or not cache_list:
            return

        def _walk(c: Any) -> int:
            sub = getattr(c, "caches", None)
            if isinstance(sub, (list, tuple)):
                return sum(_walk(inner) for inner in sub)
            if type(c).__name__ in ("ArraysCache", "SizedArraysCache", "MambaCache"):
                state = getattr(c, "state", None)
                if isinstance(state, (list, tuple)):
                    return sum(int(getattr(a, "nbytes", 0) or 0) for a in state)
            return 0

        try:
            total = sum(_walk(c) for c in cache_list)
        except Exception as e:
            logger.debug(f"Fixed-state probe failed: {e}")
            return
        self._fixed_state_recorded = True
        if total > 0:
            self.memory_monitor.set_fixed_state_bytes(total)
            logger.debug(
                "Fixed recurrent state measured: %.1fMB per sequence",
                total / 1024**2,
            )

    def release_moe_offload_slots(
        self, request_id: str, need_bytes: int | None = None
    ) -> int:
        """Release the offload slots for ``request_id``'s prefill; return the bytes.

        ``need_bytes`` is the prefill's shortfall: the release covers it in
        coarse steps instead of shrinking every cache to its floor. Skipped
        while another request runs; the next decode step restores them."""
        if self.moe_offload_release is None or any(
            rid != request_id for rid in self.running
        ):
            return 0
        self._moe_offload_slots_released = True
        released = self.moe_offload_release(
            need_bytes, lambda: Scheduler._clear_cache(self)
        )
        if released:
            self._reclaim_prefill_headroom()
        return released

    def _reclaim_prefill_headroom(self) -> int:
        """Reclaim Metal headroom mid-prefill and return the re-measured usage.

        The prefill loops measure the hard-limit at the chunk boundary, which
        is *before* the per-chunk ``_sync_and_clear_cache`` runs — so the
        just-completed forward pass's SDPA intermediates are still resident
        when the limit is checked. Synchronizing and clearing the Metal buffer
        cache here releases those transients, which is exactly the spike that
        drives prefill OOM (observed: 42.8GB at the check → 24.6GB after the
        buffers are reclaimed). This is the only lever that actually lowers
        the physical footprint: paged-cache block eviction merely recycles
        ``CacheBlock`` metadata back into the free queue (the pool never
        shrinks, see ``PagedCacheManager._grow_blocks``), so it is deliberately
        not attempted here — it would drop reusable prefix-cache entries for no
        memory benefit.

        Returns:
            ``max(active, phys_footprint)`` after reclaim.
        """
        self._kept_turn_cache = None
        Scheduler._clear_cache(self)
        return self._current_usage_bytes()

    def _reclaim_settled_headroom(self) -> int:
        current = self._reclaim_prefill_headroom()
        if Scheduler._await_pool_release(self):
            current = self._current_usage_bytes()
        return current

    def _note_pool_release(self, residual: int) -> None:
        if Scheduler._pool_release_pending(self, residual):
            return
        self._pool_release = (time.monotonic(), residual)

    def _pool_release_pending(self, residual: int) -> bool:
        if self._pool_release is None:
            return False
        cleared_at, settled = self._pool_release
        return (
            time.monotonic() - cleared_at < _POOL_RELEASE_WAIT_S
            and residual > settled + _POOL_RELEASE_SLACK_BYTES
        )

    def _await_pool_release(self) -> bool:
        waited = False
        residual = _graphics_residual()
        while residual is not None and Scheduler._pool_release_pending(self, residual):
            waited = True
            time.sleep(_POOL_RELEASE_POLL_S)
            residual = _graphics_residual()
        return waited

    def _check_post_prefill_memory(
        self,
        *,
        request_id: str,
        chunk_tokens: int,
        processed_tokens: int,
        total_tokens: int,
        loop_label: str,
    ) -> None:
        """Check materialized usage independently of predicted admission costs.

        Use max(MLX active memory, physical footprint), reclaim once above the
        stable physical cap, and stop if still over it. RuntimeError preserves
        the existing bounded memory-pressure retry path.
        """
        if self._memory_limit_bytes > 0:
            current = self._current_usage_bytes()
            _hard = self._memory_hard_limit_bytes
            _soft = self._memory_limit_bytes
            # Only log when crossing the soft watermark.
            if current > _soft:
                logger.debug(
                    "[memcheck:%s] rid=%s n=%d processed=%d/%d "
                    "current=%.3fGB soft=%.3fGB hard=%.3fGB %s",
                    loop_label,
                    request_id,
                    chunk_tokens,
                    processed_tokens,
                    total_tokens,
                    current / 1024**3,
                    _soft / 1024**3,
                    _hard / 1024**3,
                    "OVER_HARD" if _hard > 0 and current > _hard else "OVER_SOFT",
                )
            # Abort on the stable physical cap, not the jittery dynamic ceiling
            # used by admission estimates.
            _abort = self._memory_abort_limit_bytes or self._memory_hard_limit_bytes
            if _abort > 0 and current > _abort:
                # Release Metal transients from the completed chunk before
                # deciding whether the physical cap is still exceeded.
                current = self._reclaim_prefill_headroom()
                if current > _abort:
                    raise RuntimeError(
                        f"Memory limit exceeded during prefill ({loop_label}) at "
                        f"{processed_tokens}/{total_tokens} tokens: "
                        f"{current / 1024**3:.1f}GB exceeds physical cap "
                        f"{_abort / 1024**3:.1f}GB (after reclaim)"
                    )
                logger.info(
                    "Prefill recovered after reclaim at %d/%d tokens "
                    "(%.1fGB <= cap %.1fGB)",
                    processed_tokens,
                    total_tokens,
                    current / 1024**3,
                    _abort / 1024**3,
                )
            elif current > self._memory_limit_bytes:
                # Speed priority runs full chunks through this caution band
                # by design - the per-chunk notice is DEBUG there, not a
                # warning about an unexpected state.
                _log = (
                    logger.debug if self._prefill_speed_priority else logger.warning
                )
                _log(
                    f"Prefill above max_bytes at "
                    f"{processed_tokens} tokens: "
                    f"{current / 1024**3:.1f}GB > "
                    f"{self._memory_limit_bytes / 1024**3:.1f}GB "
                    f"(ceiling: "
                    f"{self._memory_hard_limit_bytes / 1024**3:.1f}GB)"
                )

    # ------------------------------------------------------------------
    # Chunked prefill helpers (used when config.chunked_prefill=True)
    # ------------------------------------------------------------------

    def _others_decoding(self) -> bool:
        """True when another engine published a live decode recently."""
        try:
            return get_decode_activity().others_decoding(
                self._decode_activity_key, _DECODE_ACTIVITY_TTL_S
            )
        except Exception as exc:
            logger.debug("decode-activity check failed: %s", exc)
            return False

    def _decode_contention(self) -> bool:
        """Any decode (own engine or another engine) this prefill contends
        with."""
        return bool(self.running) or self._others_decoding()

    def _contended_prefill_cap(self) -> int:
        """Chunk cap while decodes contend with this prefill (0 = no cap).

        Derived from the stall-time target and this engine's measured
        prefill throughput, so the victim's stall stays ~constant in wall
        time across machines and model sizes. Falls back to a fixed token
        count until the first chunk has been timed.
        """
        if not self._decode_fairness:
            return 0
        if not self._decode_contention():
            return 0
        return Scheduler._contended_chunk_size(self)

    def _contended_chunk_size(self) -> int:
        """Chunk size used while a decode contends with this prefill."""
        tps = self._prefill_tps_best
        if tps and tps > 0.0:
            cap = int(_DECODE_STALL_TARGET_MS / 1000.0 * tps)
            cap = (cap // _CONTENDED_CHUNK_GRID) * _CONTENDED_CHUNK_GRID
            return max(
                _CONTENDED_CHUNK_FLOOR,
                min(cap, self.config.prefill_step_size),
            )
        return _CONTENDED_PREFILL_CHUNK

    def _prefill_hold_deadline(self) -> float:
        """Effective hold deadline: own deadline or the shared one.

        The shared deadline (decode_activity registry) is what keeps two
        engines prefilling against the same victim from covering each
        other's hold windows with their own chunks.
        """
        deadline = self._prefill_hold_until
        with suppress(Exception):
            deadline = max(deadline, get_decode_activity().hold_until())
        return deadline

    def _prefill_gate_open(self) -> bool:
        """Whether prefill chunks may advance this step.

        Two repayment channels, one per contention shape:
        - Own-engine decodes repay ``_decode_time_owed_s`` with measured
          decode wall time (the decode step runs inside this same loop).
        - Other engines' decodes repay in real time while this engine
          holds: ``_prefill_hold_until`` is a wall deadline, because their
          progress is not observable from here. Capped chunks bound how
          long each hold has to be, and the deadline is shared process-wide
          so concurrent prefillers pause together.
        The debt resets whenever no decode is running anywhere.
        The measured row rate resets with it, since the next rows may differ.
        """
        if not self._decode_fairness:
            return True
        if self.running and self._decode_time_owed_s > 0.0:
            return False
        if not self.running:
            self._decode_time_owed_s = 0.0
            self._row_decode_tps = None
        return time.perf_counter() >= self._prefill_hold_deadline()

    def _accrue_decode_debt(self, chunk_seconds: float) -> None:
        if not self._decode_fairness:
            return
        chunk_seconds = max(0.0, chunk_seconds)
        if chunk_seconds <= 0.0:
            return
        # Another engine's decode rate is not visible here, so it gets the fixed share.
        others_decoding = self._others_decoding()
        if self.running:
            ratio = _DECODE_FAIR_SHARE
            if self._adaptive_decode_share and not others_decoding:
                ratio = _decode_share_for_floor(self._row_decode_tps)
            self._decode_time_owed_s += chunk_seconds * ratio
        elif others_decoding:
            deadline = time.perf_counter() + chunk_seconds * _DECODE_FAIR_SHARE
            self._prefill_hold_until = deadline
            with suppress(Exception):
                get_decode_activity().extend_hold(deadline)

    def _repay_decode_debt(self, decode_seconds: float) -> None:
        if self._decode_time_owed_s <= 0.0:
            return
        self._decode_time_owed_s = max(
            0.0, self._decode_time_owed_s - max(0.0, decode_seconds)
        )

    def _sample_row_decode_rate(self, tokens: int, decode_dt: float) -> None:
        """Track tokens per running row per second of decode time.

        Uses 100 ms buckets like ``_sample_decode_rate``; one MTP pop is not a rate.
        """
        rows = len(self.running)
        if tokens <= 0 or decode_dt <= 0.0 or rows <= 0:
            return
        acc = self._row_decode_acc
        acc[0] += tokens / rows
        acc[1] += decode_dt
        if acc[1] < 0.1:
            return
        rate = acc[0] / acc[1]
        acc[0] = 0.0
        acc[1] = 0.0
        prev = self._row_decode_tps
        self._row_decode_tps = rate if prev is None else 0.5 * prev + 0.5 * rate

    def _sample_decode_rate(self, tokens: int, decode_dt: float) -> None:
        """Track solo vs contended decode rate (observability only).

        Quiet samples (no prefill active anywhere in the process) feed the
        solo baseline; the rest feed the contended EMA. Neither steers anything.
        With the fixed share, contended should hover around share/(1+share) of solo.
        The adaptive share can sit lower, down to the decode rate floor.

        Per-step rates are useless here: an MTP queue pop emits a token in
        microseconds, so single steps read as tens of thousands of tok/s.
        Samples accumulate into a per-regime bucket and only a bucket with
        >=100ms of decode wall time updates the EMA.
        """
        if tokens <= 0 or decode_dt <= 0.0:
            return
        try:
            prefill_busy = get_prefill_tracker().recently_active(0.5)
        except Exception:
            prefill_busy = False
        acc = self._decode_rate_acc[prefill_busy]
        acc[0] += tokens
        acc[1] += decode_dt
        if acc[1] < 0.1:
            return
        rate = acc[0] / acc[1]
        acc[0] = 0.0
        acc[1] = 0.0
        if not prefill_busy:
            prev = self._solo_decode_tps_ema
            self._solo_decode_tps_ema = (
                rate if prev is None else 0.8 * prev + 0.2 * rate
            )
            return
        prev = self._contended_decode_tps_ema
        self._contended_decode_tps_ema = (
            rate if prev is None else 0.8 * prev + 0.2 * rate
        )
        self._fairness_contended_samples += 1
        if self._fairness_contended_samples % 16 == 0:
            solo = self._solo_decode_tps_ema
            contended = self._contended_decode_tps_ema
            logger.debug(
                "[fairness] contended decode %.1f tok/s%s",
                contended,
                (
                    f" ({contended / solo:.0%} of solo {solo:.1f})"
                    if solo
                    else " (no solo baseline yet)"
                ),
            )

    def _next_chunk_fits_beside_pool(self, next_tokens: int, kv_len: int) -> bool:
        if next_tokens <= 0 or getattr(self.model, "bounds_prefill_pool", False) is not True:
            return False
        current = self._current_usage_bytes()
        if 0 < self._memory_limit_bytes < current:
            return False
        target = Scheduler._prefill_peak_target(self)
        return current + self._predicted_chunk_transient(next_tokens, kv_len) <= target

    def _should_clear_after_chunk(self, next_tokens: int = 0, kv_len: int = 0) -> bool:
        """Whether the end-of-chunk Metal pool flush should run.

        The flush is process-global (``mx.clear_cache``), so under decode
        contention it dumps the other engine's warm buffer pool on every
        chunk. Skip it while contended and comfortably below the soft
        watermark; the pool legitimately retains reusable chunk transients
        there (set_cache_limit spans total memory). Crossing soft resumes
        today's per-chunk clearing, so guard behavior in the caution zone
        is unchanged.
        """
        if not self._decode_fairness or not self._decode_contention():
            return not Scheduler._next_chunk_fits_beside_pool(self, next_tokens, kv_len)
        if self._memory_limit_bytes <= 0:
            return True
        return self._current_usage_bytes() >= self._memory_limit_bytes

    def _should_clear_prompt_pool(self, prompt_tokens: int) -> bool:
        limit = self._memory_limit_bytes
        if (
            prompt_tokens <= self.config.prefill_step_size
            and mx.get_cache_memory() <= self._SHORT_PROMPT_POOL_BYTES
            and (limit <= 0 or self._current_usage_bytes() < limit)
        ):
            return False
        return self._should_clear_after_chunk()

    def _prefill_step_size_for_progress(
        self, processed_tokens: int, remaining_tokens: int
    ) -> int:
        """Return the scheduler prefill chunk size for the current progress."""
        size = self._base_prefill_step_size(processed_tokens, remaining_tokens)
        cap = self._contended_prefill_cap()
        if cap and size > cap:
            logger.debug(
                "[fairness] Prefill chunk reduced from %d to %d tokens "
                "to share GPU time with concurrent responses",
                size,
                cap,
            )
            size = cap
        return size

    def _base_prefill_step_size(
        self, processed_tokens: int, remaining_tokens: int
    ) -> int:
        adaptive_prefill = self._glm_dsa_adaptive_prefill
        if adaptive_prefill is not None:
            from .patches.glm_moe_dsa.generate_patch import (
                _prefill_step_size_for_progress,
            )

            return _prefill_step_size_for_progress(
                self.config.prefill_step_size,
                processed_tokens,
                remaining_tokens,
                adaptive_prefill,
            )

        adaptive_prefill = getattr(self, "_minimax_m3_adaptive_prefill", None)
        if adaptive_prefill is None:
            size = self.config.prefill_step_size
            pipeline = getattr(self, "_qwen35_ane_pipeline", None)
            if pipeline is not None and not pipeline.active:
                self._qwen35_ane_pipeline = None
                self._qwen35_prefill_floor = self._detect_qwen35_prefill_floor()
            floor = getattr(self, "_qwen35_prefill_floor", 0)
            if floor and size < floor:
                size = floor
            wide = getattr(self, "_qwen4_wide_prefill_step", 0)
            if wide and (
                processed_tokens > 0 or getattr(self, "_qwen4_wide_first_chunk", False)
            ):
                # Wide steps feed the expert GEMMs more rows per expert. With
                # SSD-backed PLE the first chunk stays narrow so the n-gram
                # gather for the next chunk overlaps GPU work; resident PLE has
                # nothing to overlap, so the first chunk is wide too.
                size = max(size, wide)
                if getattr(self, "block_aware_cache", None) is None:
                    # No block clamp runs; end on the grid that cache-ON uses.
                    size = wide - processed_tokens % wide
            return size
        from .patches.minimax_m3.generate_patch import (
            _prefill_step_size_for_progress as _minimax_prefill_step_size,
        )

        return _minimax_prefill_step_size(
            self.config.prefill_step_size,
            processed_tokens,
            remaining_tokens,
            adaptive_prefill,
        )

    def _begin_prefill(
        self,
        request: "Request",
        tokens: list[int],
        existing_cache: "list[Any] | None",
    ) -> _PrefillState:
        """Initialise a _PrefillState for a non-VLM request.

        Performs all once-per-request setup (cache creation, boundary config,
        token splitting) without running any model forward passes.
        """
        request.prefill_started_at = time.monotonic()
        request.prefill_due = self._chunk_prefilled_tokens + len(tokens)
        if hasattr(self.model, "clear_vlm_position_state"):
            self.model.clear_vlm_position_state()
            _seed_text_only_mrope_delta_for_cached_prefill(self.model, request)

        prompt_cache = (
            existing_cache
            if existing_cache is not None
            else make_prompt_cache(self.model)
        )
        Scheduler._dequantize_restored_turboquant_prefix(
            self, prompt_cache, len(tokens) - 1, request.request_id
        )
        Scheduler._prepare_affine_prefill_cache(self, prompt_cache)

        block_size = self.config.paged_cache_block_size
        boundary_enabled = (
            block_size > 0
            and self.block_aware_cache is not None
            and not getattr(request, "skip_cache_store", False)
            and _prompt_cache_needs_snapshots(prompt_cache)
            # Unsupported layouts never store snapshots; keep full prefill chunks.
            and not self._model_has_unreconstructible_cache()
        )
        if getattr(request, "benchmark_trace", False):
            request.benchmark_boundary_enabled = boundary_enabled
            request.benchmark_cache_block_size = block_size if boundary_enabled else 0
        base_size = _cache_base_sizes(prompt_cache)
        if (
            boundary_enabled
            and hasattr(request, "cached_tokens")
            and request.cached_tokens > 0
            and base_size != request.cached_tokens
        ):
            logger.debug(
                "Cache base_size mismatch: computed %d, expected %d "
                "(cached_tokens). Using cached_tokens for boundary alignment.",
                base_size,
                request.cached_tokens,
            )
            base_size = request.cached_tokens

        prefill_tokens = tokens[:-1]
        last_token = tokens[-1:]
        # Build the input row on the engine stream so chunk eval graphs stay
        # single-stream (see _do_external_prefill, #2197/#2183).
        with mx.stream(self._stream):
            input_arr = mx.array(prefill_tokens)[None]  # (1, N-1)

        state = _PrefillState(
            request=request,
            cache=prompt_cache,
            tokens_remaining=input_arr,
            last_token=last_token,
            tokens_processed=0,
            base_size=base_size,
            emitted_boundaries={},
            boundary_enabled=boundary_enabled,
            block_size=block_size,
            total_length=len(tokens),
        )
        state.tail_at, state.end_tail = self._prefill_tail_plan(
            request, base_size, len(tokens), boundary_enabled
        )
        state.system_at = self._prefill_system_stop(
            request, base_size, len(tokens), boundary_enabled
        )
        return state

    def _announce_first_prefill_chunk(self, tokens, base_size, boundary_enabled, block_size, embeds_array, cache=None, stops=()) -> None:
        """Let gather-ahead models start on the first chunk before the loop reaches it (empty current chunk)."""
        prefetch = getattr(self.model, "prefetch_ple", None)
        engram_prefetch = getattr(self.model, "prefetch_engram", None)
        if (prefetch is None and engram_prefetch is None) or embeds_array is not None or tokens.shape[1] == 0:
            return
        remaining = tokens.shape[1]
        first_n = _expected_chunk_len(
            self._prefill_step_size_for_progress(0, remaining), remaining, base_size, boundary_enabled, block_size, stops
        )
        if prefetch is not None:
            prefetch(tokens[:, :first_n], tokens[:, :0])
        if engram_prefetch is not None:
            engram_prefetch(tokens[:, :first_n], tokens[:, :0], cache=cache)

    def attach_prefill_helper(self, session: Any) -> None:
        """Use a Prefill Accelerator session, or stop using one with None.

        Safe from any thread: requests a replaced session was serving notice
        at their next chunk and continue on this Mac.
        """
        self._prefill_helper = session

    def _start_helper_prefill(
        self,
        request: "Request",
        tokens: list[int],
        cache: "list[Any] | None",
        sampler: Any,
        logits_processors: Any,
    ) -> bool:
        """Queue *request* for the prefill helper; False to prefill it here.

        Its first chunk runs in _advance_chunked_prefills once the helper sends
        it. A block drafter's layers come back from whichever Mac runs them.
        """
        session = self._prefill_helper
        if (
            session is None
            and self._prefill_helper_retry is not None
            and len(tokens) - 1 >= MIN_TOKENS
        ):
            # A helper back after a sleep can wait minutes in backoff.
            self._prefill_helper_retry()
        drafter = _block_drafter_for(self.model)
        if (
            session is None
            or (drafter is not None and not session.adapter.captures_layers)
            or not session.accepts(len(tokens) - 1)
        ):
            return False
        state = self._begin_prefill(request, tokens, cache)
        state.sampler = sampler
        state.sm = self._stop_sequences_for_insert(request)
        state.per_row_lps = list(logits_processors) if logits_processors else []
        capture = None
        if drafter is not None:
            # The drafter keeps the prompt's last window rows (job rows here).
            window_start = len(request.prompt_token_ids) - drafter.window
            capture = (
                list(drafter.target_layer_ids),
                window_start - Scheduler._prefill_start(state),
            )
        # Prefix state and the job feed build arrays: keep them on the
        # engine stream (#2197/#2183).
        with mx.stream(self._stream):
            state.helper = session.start(
                request.request_id,
                tokens[:-1],
                Scheduler._helper_chunk_grid(self, state),
                state.cache if state.base_size > 0 else None,
                capture,
            )
        if state.helper is None:
            state.alone = session
        # Without a job the request still prefills here in chunks.
        self.prefilling.append(request)
        self._prefill_states[request.request_id] = state
        return True

    def _helper_chunk_grid(self, state: _PrefillState) -> list[int]:
        grid, processed = [], 0
        remaining = int(state.tokens_remaining.shape[1])
        while remaining > 0:
            step = self._base_prefill_step_size(processed, remaining)
            if not self.config.moe_offload_active:
                short = step >> max(0, _HELPER_FIRST_CHUNK_HALVINGS - len(grid))
                step = min(max(short, _CONTENDED_CHUNK_FLOOR), step)
            n = min(step, remaining)
            cache_tokens = state.base_size + processed
            if state.boundary_enabled and state.block_size > 0:
                n = clamp_prefill_chunk_to_boundary(
                    n, cache_tokens=cache_tokens, block_size=state.block_size
                )
            for stop_at in (state.system_at, state.tail_at):
                if stop_at is not None and cache_tokens < stop_at:
                    n = min(n, stop_at - cache_tokens)
            grid.append(n)
            processed += n
            remaining -= n
        return grid

    def _plan_helper_chunk(
        self, state: _PrefillState, started: float, guarded: bool
    ) -> "_PrefillChunkPlan | None":
        """Take the helper's next grid chunk, or drop the helper and return
        None when the chunk is missing or the memory guard wants it smaller."""
        helper = state.helper
        if helper.session is not self._prefill_helper:
            Scheduler._drop_helper(self, state, "the accelerator was turned off")
            return None
        n = helper.next_size()
        cache_tokens = state.base_size + state.tokens_processed
        qwen4_accounting = Scheduler._qwen4_prefill_accounting_enabled(self)

        def qwen4_route(query_tokens: int) -> bool:
            return qwen4_accounting and self._qwen4_text_gathered_pricing(
                query_tokens=query_tokens,
                cache_tokens=cache_tokens,
                prompt_cache=state.cache,
            )

        gathered_core = qwen4_route(n)
        if guarded:
            try:
                allowed = self._adaptive_chunk_size(
                    n,
                    request_id=state.request.request_id,
                    loop_label="chunked_step",
                    kv_len=cache_tokens,
                    gathered_core=gathered_core,
                )
                allowed, gathered_core = Scheduler._guard_prefill_chunk_route(
                    self,
                    allowed,
                    qwen4_route,
                    kv_len=cache_tokens,
                    progress=state.tokens_processed,
                    loop_label="chunked_step",
                    request_id=state.request.request_id,
                )
            except (_PrefillEvictionNeeded, PrefillMemoryExceededError):
                Scheduler._drop_helper(self, state, "memory guard paused the prefill")
                raise
            if allowed < n:
                Scheduler._drop_helper(
                    self, state, f"memory guard allows {allowed} of {n} tokens"
                )
                return None
        try:
            with mx.stream(self._stream):
                chunk = helper.job.take(timeout=_HELPER_TAKE_TIMEOUT_S)
        except HelperError as error:
            Scheduler._drop_helper(self, state, str(error))
            return None
        if (chunk.index, chunk.start, chunk.size) != (
            helper.index,
            state.tokens_processed,
            n,
        ):
            Scheduler._drop_helper(self, state, "the helper sent a different chunk")
            return None
        helper.chunk = chunk
        helper.index += 1
        return _PrefillChunkPlan(
            state=state,
            tokens=n,
            requested_step=n,
            gathered_core=gathered_core,
            qwen4_accounting=qwen4_accounting,
            throttled=False,
            started=started,
            helper=True,
        )

    def _helper_waiting_jobs(self) -> list:
        """The helper jobs, when every prefilling request waits on one."""
        jobs = []
        for request in self.prefilling:
            state = self._prefill_states.get(request.request_id)
            helper = state.helper if state is not None else None
            if helper is None or helper.job.ready():
                return []
            jobs.append(helper.job)
        return jobs

    def _drop_helper(self, state: _PrefillState, reason: str) -> None:
        """Prefill the rest of *state* here; every cache is at a chunk end."""
        helper, state.helper = state.helper, None
        if helper is not None:
            helper.session.drop(state.request.request_id, reason)

    @staticmethod
    def _prefill_start(state: _PrefillState) -> int:
        """Prompt position of the first prefill row, as chunks count it."""
        if state.boundary_enabled:
            return state.base_size
        return max(int(getattr(state.request, "cached_tokens", 0) or 0), 0)

    def _forward_helper_chunk(
        self,
        state: _PrefillState,
        chunk: Any,
        prefill_model: Any,
        chunk_kwargs: dict,
    ) -> None:
        """Run this Mac's layers on a chunk the helper started, then bring the
        helper's layers to the same offset."""
        helper = state.helper
        session = helper.session
        part, helper.chunk = helper.chunk, None
        if part.layers is not None and part.layers < helper.layers:
            # The helper dropped its last layers for a long prompt; this Mac
            # holds their cache and runs them from this chunk on.
            helper.layers = part.layers
        drafter = _block_drafter_for(self.model) if helper.capture else None
        capture = None
        if drafter is not None:
            layers, window_start = helper.capture
            if part.index == 0:
                Scheduler._dflash_prepare_request(
                    self, state.request, Scheduler._prefill_start(state)
                )
            if part.start + part.size > window_start:
                capture = Capture(
                    [i for i in layers if i >= helper.layers],
                    max(0, window_start - part.start),
                )
        if "next_prefill_tokens" in chunk_kwargs:
            # The grid is exact, unlike the throttled estimate.
            chunk_kwargs["next_prefill_tokens"] = helper.next_size()
        adapter = session.adapter
        lm = adapter.language_model(self.model)
        began = time.perf_counter()
        # This Mac reads ahead only for its own layers.
        if part.index == 0:
            adapter.prefetch(lm, state.cache, chunk[:, :0], chunk, start=helper.layers)
        adapter.prefetch(
            lm,
            state.cache,
            chunk,
            state.tokens_remaining[:, : helper.next_size()],
            start=helper.layers,
        )
        output = adapter.run_rest(
            prefill_model,
            lm,
            state.cache,
            chunk,
            helper.layers,
            part.boundary,
            part.state,
            capture=capture,
            **chunk_kwargs,
        )
        # Timed apart: the estimate for this Mac alone counts only its layers.
        mx.eval(
            [c.state for c in state.cache[helper.layers :]],
            [v for _, v in tree_flatten(output) if isinstance(v, mx.array)],
        )
        layers_done = time.perf_counter()
        adapter.apply_state(state.cache, helper.layers, part.state)
        adapter.finish_chunk(lm, chunk, output, state.cache)
        if capture is not None:
            drafter.seed_request(
                state.request.request_id,
                [
                    capture.out[i] if i >= helper.layers else part.boundary[f"cap.{i}"]
                    for i in helper.capture[0]
                ],
                Scheduler._prefill_start(state) + part.start + capture.start,
            )
        mx.eval([c.state for c in state.cache])
        session.observe(
            helper.layers,
            part.size,
            part.seconds,
            layers_done - began,
            extra_s=time.perf_counter() - layers_done,
        )

    def _next_prefill_chunk_len(self, state: _PrefillState, n: int) -> int:
        remaining = state.tokens_remaining.shape[1]
        processed = state.tokens_processed + n
        return _expected_chunk_len(
            self._prefill_step_size_for_progress(processed, remaining),
            remaining,
            state.base_size + processed,
            state.boundary_enabled,
            state.block_size,
            (state.system_at, state.tail_at),
        )

    def _step_prefill_chunk(self, state: _PrefillState) -> bool:
        """Process one prefill chunk from *state*.

        Runs the model on at most prefill_step_size tokens, evals the cache,
        emits any due boundary snapshot, updates the prefill progress
        tracker, and clears Metal intermediates.

        Returns:
            True when all tokens_remaining have been consumed (prefill done).

        Raises:
            RuntimeError: If the hard memory limit is exceeded.
        """
        _mtp_priming.activate_request(self.model, state.request.request_id)
        if state.tokens_remaining.shape[1] == 0:
            return True
        return Scheduler._run_prefill_chunks(
            self, [Scheduler._plan_prefill_chunk(self, state)]
        )[0]

    @staticmethod
    def _prefill_span_ends_at_stop(
        end_tokens: int,
        reaches_prompt_end: bool,
        block_size: int,
        stops: tuple[int | None, ...],
    ) -> bool:
        if reaches_prompt_end:
            return True
        if block_size > 0 and end_tokens % block_size == 0:
            return True
        return end_tokens in stops

    def _plan_prefill_chunk(
        self,
        state: _PrefillState,
        *,
        limit: int | None = None,
        guarded: bool = True,
    ) -> _PrefillChunkPlan:
        """Size the next chunk of *state* and reserve its caches.

        ``guarded=False`` skips the per-chunk throttle and guard; a packed
        forward checks its combined size instead.
        """
        started = time.perf_counter()
        remaining = state.tokens_remaining.shape[1]
        prefill_step_size = self._prefill_step_size_for_progress(
            state.tokens_processed, remaining
        )
        n = min(prefill_step_size, remaining)
        if limit is not None:
            n = min(n, limit)

        if state.tokens_processed == 0:
            # A packed row rides the head's forward, its flush and prefetch.
            if guarded:
                Scheduler._clear_cache(self)
                if state.helper is None:
                    Scheduler._announce_first_prefill_chunk(self, state.tokens_remaining, state.base_size, state.boundary_enabled, state.block_size, None, state.cache, (state.system_at, state.tail_at))
            # Known horizon: size the QSA indexer once instead of doubling
            # mid-prefill (see _reserve_qsa_index_capacity).
            self._reserve_qsa_index_capacity(
                state.cache,
                _cache_base_sizes(state.cache)
                + int(state.tokens_remaining.shape[1])
                + len(state.last_token),
            )
        # No-op until a chunk has shaped the caches, then sizes them once.
        Scheduler._reserve_prefill_capacity(
            self,
            state.cache,
            _cache_base_sizes(state.cache) + remaining + len(state.last_token),
            state.request,
        )
        if state.helper is not None:
            plan = Scheduler._plan_helper_chunk(self, state, started, guarded)
            if plan is not None:
                return plan
            # The helper left; this chunk is planned locally below.

        # Clamp to the next block boundary so boundary snapshots fire exactly.
        if state.boundary_enabled and state.block_size > 0:
            n = clamp_prefill_chunk_to_boundary(
                n,
                cache_tokens=state.base_size + state.tokens_processed,
                block_size=state.block_size,
            )
        # Stop once more at each tail position so its state is captured.
        cache_tokens = state.base_size + state.tokens_processed
        for stop_at in (state.system_at, state.tail_at):
            if stop_at is not None and cache_tokens < stop_at:
                n = min(n, stop_at - cache_tokens)

        # Adaptive throttle — see _adaptive_chunk_size docstring. Raises
        # if even prefill_min_chunk_tokens would exceed the cap; #1405
        # cleanup paths in _schedule_waiting / _advance_chunked_prefills
        # convert that into a finish_reason="error" output for the client.
        # Chunked prefill is text-only (VLM never builds _PrefillState).
        qwen4_accounting = Scheduler._qwen4_prefill_accounting_enabled(self)
        cache_tokens = state.base_size + state.tokens_processed

        def qwen4_route(query_tokens: int) -> bool:
            return qwen4_accounting and self._qwen4_text_gathered_pricing(
                query_tokens=query_tokens,
                cache_tokens=cache_tokens,
                prompt_cache=state.cache,
            )

        gathered_core = qwen4_route(n)
        unthrottled = n
        if guarded:
            if (
                getattr(self.model, "bounds_prefill_pool", False) is True
                and not Scheduler._next_chunk_fits_beside_pool(self, n, cache_tokens)
            ):
                Scheduler._clear_cache(self)
            n = self._adaptive_chunk_size(
                n,
                request_id=state.request.request_id,
                loop_label="chunked_step",
                kv_len=cache_tokens,
                gathered_core=gathered_core,
            )
            if Scheduler._prefill_span_ends_at_stop(
                cache_tokens + unthrottled,
                unthrottled >= remaining,
                state.block_size if state.boundary_enabled else 0,
                (state.system_at, state.tail_at),
            ):
                n = spread_throttled_chunk(
                    n, unthrottled, self._prefill_min_chunk_tokens
                )

            # Pre-chunk safety guard (mirrors the external loop): never submit a
            # chunk whose predicted peak would trip the uncatchable async Metal OOM.
            n, gathered_core = Scheduler._guard_prefill_chunk_route(
                self,
                n,
                qwen4_route,
                kv_len=cache_tokens,
                progress=state.tokens_processed,
                loop_label="chunked_step",
                request_id=state.request.request_id,
            )
        # Count only tokens actually passed to the model.
        n = min(n, remaining)
        return _PrefillChunkPlan(
            state=state,
            tokens=n,
            requested_step=prefill_step_size,
            gathered_core=gathered_core,
            qwen4_accounting=qwen4_accounting,
            throttled=n < min(unthrottled, remaining),
            started=started,
        )

    def _run_prefill_chunks(self, plans: list[_PrefillChunkPlan]) -> list[bool]:
        """Run one forward over planned chunks and finish every row.

        A single plan takes the single-request path. Several plans share one
        packed forward; each row keeps its own cache, snapshots and progress.
        A row that stops at its generation-prompt tail also runs the rest.
        Returns, per plan, whether that request's prefill is complete.
        """
        interrupt_batch_timing(getattr(self, "batch_generator", None))
        self._prefill_forwards = getattr(self, "_prefill_forwards", 0) + 1
        head = plans[0]
        processed_before = [plan.state.tokens_processed for plan in plans]
        kv_len = max(
            plan.state.base_size + plan.state.tokens_processed for plan in plans
        )
        total_tokens = sum(plan.tokens for plan in plans)
        self._chunk_prefilled_tokens += total_tokens
        for plan in plans:
            if getattr(plan.state.request, "benchmark_trace", False):
                plan.state.request.benchmark_prefill_chunks.append(int(plan.tokens))
                plan.state.request.benchmark_requested_steps.append(
                    int(plan.requested_step)
                )

        _pre_active, _pre_total, _pre_cpu = Scheduler._chunk_memory_sample()
        # Chunked prefill also bypasses BatchGenerator and must establish the
        # same per-engine stream context as the regular external prefill path.
        # The chunk views stay inside it for the same reason (single-stream
        # chunk eval graph, #2197/#2183).
        _trace_model_start = time.perf_counter()
        with (
            Scheduler._chunk_backpressure(self),
            chunk_peak(_pre_active) as peak,
            mx.stream(self._stream),
        ):
            if len(plans) == 1:
                Scheduler._forward_prefill_chunk(self, head)
            else:
                Scheduler._forward_packed_prefill(self, plans)
        _trace_model_ms = (time.perf_counter() - _trace_model_start) * 1000.0
        Scheduler._note_prefill_speed(self, total_tokens, _trace_model_ms)
        _post_active, _post_total, _post_cpu = Scheduler._chunk_memory_sample()
        _throttle_pre = _pre_active + _pre_cpu
        _throttle_post = _post_total + max(_pre_cpu, _post_cpu)
        _unowned_pool = Scheduler._unowned_pool_bytes(
            self, total_tokens, _pre_total - _pre_active, _post_total - _post_active
        )
        for plan, before in zip(plans, processed_before):
            if not plan.qwen4_accounting:
                continue
            state = plan.state
            actual = Scheduler._qwen4_actual_gathered_pricing(
                state.cache, plan.gathered_core
            )
            if actual != plan.gathered_core:
                logger.info(
                    "Qwen4 prefill pricing route corrected after execution: "
                    "rid=%s predicted=%s actual=%s query=%d kv_len=%d",
                    state.request.request_id,
                    "gathered" if plan.gathered_core else "mask_dense",
                    "gathered" if actual else "mask_dense",
                    plan.tokens,
                    state.base_size + before,
                )
                plan.gathered_core = actual
        # A packed forward is recorded as one chunk of all its tokens at the
        # longest row context, which bounds the per-row attention transients.
        self._record_chunk_transient(
            total_tokens,
            _throttle_pre,
            _throttle_post,
            request_id=head.state.request.request_id,
            loop_label="chunked_step",
            kv_len=kv_len,
            requested_step=head.requested_step,
            throttled=head.throttled,
            gathered_core=all(plan.gathered_core for plan in plans),
            peak_growth_bytes=peak.growth_bytes,
            unowned_pool_bytes=_unowned_pool,
        )
        for plan in plans:
            if len(plans) > 1:
                # Tail snapshots attach MTP history from the active request.
                _mtp_priming.activate_request(self.model, plan.state.request.request_id)
            Scheduler._finish_prefill_row(self, plan)

        Scheduler._check_post_prefill_memory(
            self,
            request_id=",".join(plan.state.request.request_id for plan in plans),
            chunk_tokens=total_tokens,
            processed_tokens=head.state.tokens_processed,
            total_tokens=head.state.total_length - 1,
            loop_label="chunked_step" if len(plans) == 1 else "packed_step",
        )

        state = head.state
        next_tokens = (
            Scheduler._next_prefill_chunk_len(self, state, 0)
            if len(plans) == 1 and state.tokens_remaining.shape[1] > 0
            else 0
        )
        if self._should_clear_after_chunk(
            next_tokens, state.base_size + state.tokens_processed
        ):
            Scheduler._clear_cache(self)
        chunk_dt = time.perf_counter() - head.started
        for plan, before in zip(plans, processed_before):
            state = plan.state
            if not getattr(state.request, "benchmark_trace", False):
                continue
            n = plan.tokens
            _ane_sequence = int(
                getattr(state.request, "benchmark_ane_sequence_length", 0) or 0
            )
            _ane_full_tiles, _ane_tail_tokens = (0, n)
            if _ane_sequence > 0:
                _ane_full_tiles, _ane_tail_tokens = divmod(n, _ane_sequence)
            logger.info(
                "[benchmark-prefill] rid=%s path=chunked_step chunk_tokens=%d "
                "processed=%d->%d kv_before=%d requested_step=%d "
                "boundary_enabled=%s cache_block_size=%d ane_tile=%d "
                "ane_full_tiles=%d ane_tail_tokens=%d model_cache_ms=%.3f "
                "total_ms=%.3f overhead_ms=%.3f packed_rows=%d",
                state.request.request_id,
                n,
                before,
                state.tokens_processed,
                state.base_size + before,
                plan.requested_step,
                state.boundary_enabled,
                state.block_size if state.boundary_enabled else 0,
                _ane_sequence,
                _ane_full_tiles,
                _ane_tail_tokens,
                _trace_model_ms,
                chunk_dt * 1000.0,
                max(0.0, chunk_dt * 1000.0 - _trace_model_ms),
                len(plans),
            )
        if len(plans) > 1:
            stats = self._packed_prefill_stats
            stats["forwards"] += 1
            stats["rows"] += len(plans)
            stats["tokens"] += total_tokens
            stats["max_rows"] = max(stats["max_rows"], len(plans))
            logger.info(
                "Packed prefill forward: rows=%d total=%d chunks=%s ms=%.1f",
                len(plans),
                total_tokens,
                [plan.tokens for plan in plans],
                _trace_model_ms,
            )
        # Full-size single-row chunks only: boundary/tail slivers
        # under-measure, and packed forwards run faster per token than the
        # single chunks the contended cap must bound.
        if (
            len(plans) == 1
            and not head.helper
            and chunk_dt > 0.0
            and total_tokens >= _CONTENDED_CHUNK_FLOOR
        ):
            rate = total_tokens / chunk_dt
            if self._prefill_tps_best is None or rate > self._prefill_tps_best:
                self._prefill_tps_best = rate
        self._accrue_decode_debt(chunk_dt)
        done = [plan.state.tokens_remaining.shape[1] == 0 for plan in plans]
        for index, plan in enumerate(plans):
            state = plan.state
            if done[index] or state.tail_at != state.base_size + state.tokens_processed:
                continue
            if state.helper is not None and not state.helper.job.ready():
                # Its next step takes the tail once the helper sends it.
                continue
            # The rest is the generation prompt, a few tokens. As a step of its
            # own it would first wait for decode to repay this chunk.
            _mtp_priming.activate_request(self.model, state.request.request_id)
            try:
                tail = Scheduler._plan_prefill_chunk(self, state)
            except (_PrefillEvictionNeeded, PrefillMemoryExceededError):
                # Its own step handles the guard outcome, outside any pack.
                continue
            done[index] = Scheduler._run_prefill_chunks(self, [tail])[0]
        return done

    def _forward_prefill_chunk(self, plan: _PrefillChunkPlan) -> None:
        state = plan.state
        n = plan.tokens
        chunk = state.tokens_remaining[:, :n]
        state.tokens_remaining = state.tokens_remaining[:, n:]
        # Tell gather-ahead models which tokens come next; the final chunk gets
        # an empty successor so an Engram carry can still activate.
        prefetch = getattr(self.model, "prefetch_ple", None)
        engram_prefetch = getattr(self.model, "prefetch_engram", None)
        remaining = state.tokens_remaining.shape[1]
        next_n = (
            Scheduler._next_prefill_chunk_len(self, state, n) if remaining > 0 else 0
        )
        helper_chunk = state.helper is not None and state.helper.chunk is not None
        if engram_prefetch is not None and not helper_chunk:
            engram_prefetch(
                state.tokens_remaining[:, :next_n], chunk, cache=state.cache
            )
        if prefetch is not None and remaining > 0 and not helper_chunk:
            prefetch(state.tokens_remaining[:, :next_n], chunk)
        # A chunked text prefill can yield to active decode between
        # forwards. Completion cleanup or the intervening decode batch may
        # replace the VLM adapter's process-local mRoPE state. Rebind this
        # request at the model-call boundary so the next scalar-cache chunk
        # continues from its absolute cache offset instead of restarting at
        # local position zero. A helper chunk does not call the adapter.
        if not helper_chunk:
            _bind_text_prefill_rope_delta(
                self.model,
                getattr(state.request, "rope_deltas", 0.0),
            )
        state.request.text_positions_proven = True
        prefill_model = getattr(self.model, "_omlx_prefill", self.model)
        chunk_kwargs = Scheduler._prefill_forward_kwargs(self, n)
        if _takes_next_prefill_tokens(prefill_model):
            chunk_kwargs["next_prefill_tokens"] = (
                Scheduler._next_prefill_chunk_len(self, state, n)
                if state.tokens_remaining.shape[1] > 0
                else 0
            )
        # Prompt position of the chunk. Only boundary prefill corrects
        # base_size to cached_tokens.
        chunk_start = state.tokens_processed + (
            state.base_size
            if state.boundary_enabled
            else max(int(getattr(state.request, "cached_tokens", 0) or 0), 0)
        )
        if helper_chunk:
            _bind_prefill_prompt_ids(self.model, state.request)
            Scheduler._forward_helper_chunk(
                self, state, chunk, prefill_model, chunk_kwargs
            )
            return
        capture_from = self._dflash_prefill_capture(
            state.request,
            prefill_model,
            chunk_start,
            n,
            chunk_kwargs,
            first_chunk=state.tokens_processed == 0,
        )
        _bind_prefill_prompt_ids(self.model, state.request)
        prefill_out = prefill_model(chunk, cache=state.cache, **chunk_kwargs)
        if capture_from is not None:
            self._dflash_seed_prefill(
                state.request, prefill_out, capture_from, chunk_start + capture_from
            )
        mx.eval([c.state for c in state.cache])

    def _forward_packed_prefill(self, plans: list[_PrefillChunkPlan]) -> None:
        rows = []
        for plan in plans:
            state = plan.state
            chunk = state.tokens_remaining[:, : plan.tokens]
            state.tokens_remaining = state.tokens_remaining[:, plan.tokens :]
            remaining = state.tokens_remaining.shape[1]
            next_n = (
                Scheduler._next_prefill_chunk_len(self, state, plan.tokens)
                if remaining > 0
                else 0
            )
            state.request.text_positions_proven = True
            rows.append(
                PackedRow(
                    request_id=state.request.request_id,
                    tokens=chunk,
                    cache=state.cache,
                    rope_delta=getattr(state.request, "rope_deltas", 0.0) or 0.0,
                    next_prefill_tokens=next_n,
                )
            )
        run_packed_prefill(self.model, rows)
        mx.eval([c.state for plan in plans for c in plan.state.cache])

    def _finish_prefill_row(self, plan: _PrefillChunkPlan) -> None:
        """Advance one row's progress and emit its due boundary snapshot."""
        state = plan.state
        self._maybe_record_fixed_state_bytes(state.cache)
        state.tokens_processed += plan.tokens
        self._note_memory_admission_progress()

        # Boundary snapshot
        if state.boundary_enabled:
            total_tokens = state.base_size + state.tokens_processed
            rid = state.request.request_id
            if should_emit_prefill_boundary(
                total_tokens=total_tokens,
                block_size=state.block_size,
                last_emitted_tokens=state.emitted_boundaries.get(rid, -1),
            ):
                self._emit_prefill_boundary_snapshot(
                    state.request, state.cache, total_tokens
                )
                state.emitted_boundaries[rid] = total_tokens
            elif total_tokens in (state.tail_at, state.system_at):
                self._emit_prefill_tail_snapshot(
                    state.request, state.cache, total_tokens
                )

        # Progress callback so the admin UI prefilling list advances during
        # chunked prefill. _do_external_prefill calls _on_prompt_progress
        # via the temp_uid mapping; the chunked path has no temp uid so we
        # talk to the tracker directly with the request_id.
        helper_name = state.helper.session.name if state.helper is not None else None
        get_prefill_tracker().update(
            state.request.request_id,
            state.tokens_processed,
            state.total_length - 1,
            (
                self.config.model_name
                if self.config.model_name
                else ""
            ),
            detail=f"via {helper_name}" if helper_name else None,
            extra={
                "prompt_tokens": getattr(state.request, "num_prompt_tokens", 0),
                "cached_tokens": getattr(state.request, "cached_tokens", 0),
                "prefill_started_at": getattr(
                    state.request, "prefill_started_at", None
                ),
            },
        )

    def _emit_final_boundary_if_needed(self, state: _PrefillState) -> None:
        """Emit a final boundary snapshot, or a tail snapshot off the grid."""
        if not state.boundary_enabled:
            return
        total_tokens = state.base_size + state.tokens_processed
        rid = state.request.request_id
        if should_emit_prefill_boundary(
            total_tokens=total_tokens,
            block_size=state.block_size,
            last_emitted_tokens=state.emitted_boundaries.get(rid, -1),
        ):
            self._emit_prefill_boundary_snapshot(
                state.request, state.cache, total_tokens
            )
        elif (
            state.end_tail
            and state.tokens_processed > 0
            and total_tokens % state.block_size != 0
        ):
            self._emit_prefill_tail_snapshot(state.request, state.cache, total_tokens)

    def _finalize_chunked_prefill_cache_for_insert(
        self, request: "Request", prompt_cache: list[Any] | None
    ) -> None:
        """Mirror external prefill's post-prefill cache epilogue."""
        if not prompt_cache or self._turboquant_kv_bits is None:
            return
        if not self._turboquant_eligible(prompt_cache):
            return

        self._apply_turboquant_kv_convert(prompt_cache)
        if getattr(request, "cached_tokens", 0) > 0:
            with mx.stream(self._stream):
                _materialize_cache_storage(prompt_cache)
        Scheduler._clear_cache(self)

    def _insert_prefilled_request(
        self,
        request: "Request",
        state: _PrefillState,
        scheduled: "list[Request]",
    ) -> None:
        """Insert a fully-prefilled request into BatchGenerator.

        Handles the batch_generator.insert() call, uid bookkeeping, and moving
        the request to self.running. Called from both the inline chunked path
        (first chunk completed immediately) and _advance_chunked_prefills()
        (last chunk completed across steps).

        Precondition: state.sampler, state.sm, state.per_row_lps are set.
        """
        _start_request_stream(request, self.requests)

        # #2219: both chunked-completion paths (inline first chunk and
        # _advance_chunked_prefills) funnel through here, but external VLM MTP
        # routing only existed on the non-chunked prefill exit -- so any prompt
        # long enough to be chunk-prefilled silently bypassed VLM MTP. Re-apply
        # the decision at this shared choke point, BEFORE the TurboQuant convert
        # below, so the drafter's final forward sees the un-quantized cache. A
        # declined route (e.g. the single-in-flight drafter is busy) falls
        # through to BatchGenerator, matching short-prompt behaviour.
        if self._vlm_mtp_drafter is not None and state.cache is not None:
            vlm_mtp_uid = self._route_to_vlm_mtp(
                request,
                state.cache,
                state.last_token,
                state.sampler,
                state.sm,
                logits_processors=state.per_row_lps,
            )
            if vlm_mtp_uid is not None:
                self.request_id_to_uid[request.request_id] = vlm_mtp_uid
                self.uid_to_request_id[vlm_mtp_uid] = request.request_id
                _mark_text_positions(self.model, request, vlm_mtp_uid)
                now = time.monotonic()
                request.batch_uid = vlm_mtp_uid
                request.status = RequestStatus.RUNNING
                request.generation_started_at = now
                request.last_activity_at = now
                self.running[request.request_id] = request
                scheduled.append(request)
                self.total_prompt_tokens += request.num_prompt_tokens
                logger.debug(
                    "Scheduled chunked-prefill request %s via vlm_mtp (uid=%d)",
                    request.request_id,
                    vlm_mtp_uid,
                )
                return

        self._finalize_chunked_prefill_cache_for_insert(request, state.cache)

        per_row_lps = state.per_row_lps if state.per_row_lps is not None else []
        # insert() merges the prompt cache into the batch KV caches with lazy
        # ops; keep them on the engine stream so the next decode step's eval
        # graph stays single-stream (#2235, see _remove_uid_from_active_batch).
        with mx.stream(self._stream):
            uids = self.batch_generator.insert(
                [state.last_token],
                max_tokens=[_insert_max_tokens(request)],
                caches=[state.cache] if state.cache else None,
                all_tokens=[_batch_generator_all_tokens(request)],
                samplers=[state.sampler],
                logits_processors=[per_row_lps],
                stop_sequences=[state.sm],
            )
        if uids:
            # The generator owns the restored cache now. Keeping the request's
            # alias pins its old full-window banks after batching copies them.
            request.prompt_cache = None
            uid = uids[0]
            try:
                _register_uid_rows(self.model, uids, [state.sampler], [per_row_lps])
                _mtp_priming.bind_uid(self.model, request.request_id, uid)
                self._dflash_bind_uid(request.request_id, uid)
                if hasattr(self.model, "register_rope_delta"):
                    self.model.register_rope_delta(uid, request.rope_deltas)
                _mark_text_positions(self.model, request, uid)
                now = time.monotonic()
                self.request_id_to_uid[request.request_id] = uid
                self.uid_to_request_id[uid] = request.request_id
                self.running[request.request_id] = request
                scheduled.append(request)
            except Exception:
                _mtp_priming.release_uids(self.model, uids)
                drafter = _block_drafter_for(self.model)
                if drafter is not None:
                    drafter.release(uids)
                for inserted_uid in uids:
                    self._remove_uid_from_active_batch(inserted_uid)
                    _unregister_uid_row(self.model, inserted_uid)
                    self.uid_to_request_id.pop(inserted_uid, None)
                    if hasattr(self.model, "unregister_rope_delta"):
                        self.model.unregister_rope_delta(inserted_uid)
                self.request_id_to_uid.pop(request.request_id, None)
                self.running.pop(request.request_id, None)
                if request in scheduled:
                    scheduled.remove(request)
                raise
            request.batch_uid = uid
            request.status = RequestStatus.RUNNING
            _mark_generation_resumed(request, now)
            request.last_activity_at = now

            self.total_prompt_tokens += request.num_prompt_tokens
            cache_info = (
                f", {request.cached_tokens} cached" if request.cached_tokens > 0 else ""
            )
            logger.debug(
                "Scheduled chunked-prefill request %s (uid=%d) "
                "with %d tokens (%d total)%s",
                request.request_id,
                uid,
                len(state.last_token),
                request.num_prompt_tokens,
                cache_info,
            )

    def _packed_prefill_ready(self) -> bool:
        """Whether in-flight prefills of this model may share one forward."""
        if self._packed_prefill_disabled is not None:
            return False
        model = self.model
        # Block drafters capture one request's hidden states per forward, and
        # expert offload and ANE prefill size their work for one request.
        if _block_drafter_for(model) is not None or getattr(
            self.config, "moe_offload_active", False
        ):
            return False
        parts = (
            model,
            getattr(model, "_language_model", None),
            getattr(model, "_vlm_model", None),
        )
        if any(
            getattr(part, flag, 0)
            for part in parts
            for flag in (
                "_omlx_ane_mlp_prefill_count",
                "_omlx_ane_gdn_prefill_count",
                "_omlx_ane_down_prefill_count",
                "_omlx_ane_dual_prefill_count",
            )
        ):
            return False
        if any(
            getattr(part, "pipeline_size", 1) != 1
            or getattr(part, "sharding_group", None) is not None
            for part in parts
        ):
            return False
        if self._packed_prefill_family is None:
            self._packed_prefill_family = packed_prefill_family(model) or ""
        if not self._packed_prefill_family:
            return False
        if self._packed_min_row_tokens is None:
            self._packed_min_row_tokens = packed_min_row_tokens(model)
        # Re-check each time: a later patch may replace a wrapped __call__.
        return install_packed_prefill(model)

    def _packing_fits_contended_cap(self) -> bool:
        """Whether a contended chunk can hold the head and one more packable row."""
        cap = Scheduler._contended_prefill_cap(self)
        if not cap:
            return True
        row_min = self._packed_min_row_tokens or 1
        return cap >= _ceil_to_contended_grid(row_min) + row_min

    def _packed_prefill_fits(self, plans: list[_PrefillChunkPlan]) -> bool:
        """Price a packed forward as one chunk at its longest row context."""
        total_tokens = sum(plan.tokens for plan in plans)
        kv_len = max(
            plan.state.base_size + plan.state.tokens_processed for plan in plans
        )
        # Each row's mixer runs its own route, so one dense row prices it dense.
        gathered_core = all(plan.gathered_core for plan in plans)
        allowed = self._adaptive_chunk_size(
            total_tokens,
            request_id=plans[0].state.request.request_id,
            loop_label="packed_step",
            kv_len=kv_len,
            gathered_core=gathered_core,
            probe=True,
        )
        if allowed < total_tokens:
            return False
        _, cap, _ = self._prefill_abort_description()
        return (
            cap <= 0
            or self._current_usage_bytes()
            + self._admission_transient_bound(
                total_tokens, kv_len, gathered_core=gathered_core
            )
            <= cap
        )

    def _plan_prefill_rows(
        self, state: _PrefillState, candidates: list[Request]
    ) -> list[_PrefillChunkPlan]:
        """Plan *state*'s next chunk and the later prefills sharing its forward.

        Without decode contention every row runs the chunk it would run alone,
        and later prefills (FCFS) join only while their whole chunk fits in the
        head's step, so chunk boundaries never move.
        While decode waits, the rows share one contended chunk budget, shortest
        remainder first. The head keeps one packable grid step, and rows that
        finish do not wait for a longer head chunk.
        Chunks shorter than the packable minimum run alone.
        """
        _mtp_priming.activate_request(self.model, state.request.request_id)
        if state.tokens_remaining.shape[1] == 0:
            return []
        if state.request.packed_prefill_excluded:
            candidates = []
        companions = []
        for request in candidates:
            if len(companions) + 1 >= _PACKED_PREFILL_MAX_ROWS:
                break
            companion = self._prefill_states.get(request.request_id)
            if (
                companion is not None
                and companion.helper is None
                and companion.tokens_remaining.shape[1] > 0
                and not request.packed_prefill_excluded
                and request.request_id not in self._pending_abort_ids
            ):
                companions.append(companion)
        cap = Scheduler._contended_prefill_cap(self) if companions else 0
        row_min = self._packed_min_row_tokens or 1
        finish_only = packed_contended_finish_only(self._packed_prefill_family)
        limits: dict[int, int] = {}
        if cap:
            rows = [state, *companions]
            grid = _CONTENDED_CHUNK_GRID
            head_rem = int(state.tokens_remaining.shape[1])
            floor = (
                head_rem
                if finish_only and head_rem <= cap
                else min(head_rem, _ceil_to_contended_grid(row_min))
            )
            budget = cap - floor
            for index in sorted(
                range(len(rows)), key=lambda i: rows[i].tokens_remaining.shape[1]
            ):
                want = int(rows[index].tokens_remaining.shape[1]) - (
                    floor if index == 0 else 0
                )
                if index and finish_only and want > max(budget, 0):
                    limits[index] = 0
                    continue
                share = min(want, max(budget, 0))
                if share < want:
                    # A partial chunk ends on the grid; whole remainders finish.
                    share = share // grid * grid
                if index and share < row_min:
                    share = 0
                budget -= share
                limits[index] = share + (floor if index == 0 else 0)
            finishing_tokens = sum(
                limits[index]
                for index in range(1, len(rows))
                if limits[index] == rows[index].tokens_remaining.shape[1]
            )
            if finishing_tokens and limits[0] - floor > finishing_tokens:
                # Rows that finish here do not wait for a longer head chunk.
                limits[0] = floor
        head = self._plan_prefill_chunk(state, limit=limits.get(0))
        plans = [head]
        if head.throttled or not companions or head.tokens < row_min:
            return plans
        budget = (cap or head.requested_step) - head.tokens
        for index, companion in enumerate(companions, start=1):
            limit = min(budget, limits[index]) if cap else None
            if budget <= 0 or limit == 0:
                continue
            try:
                plan = self._plan_prefill_chunk(companion, limit=limit, guarded=False)
            except Exception:
                # It raises again on its own turn, under its own request.
                continue
            if plan.tokens < row_min or plan.tokens > budget:
                continue
            plans.append(plan)
            budget -= plan.tokens
        while len(plans) > 1 and not self._packed_prefill_fits(plans):
            plans.pop()
        if len(plans) == 1 and limits:
            # Without companions the head runs its whole chunk.
            plans[0] = self._plan_prefill_chunk(state)
        return plans

    def _teardown_prefill_request(self, rid: str) -> None:
        """Release every scheduler resource of an in-flight prefill."""
        self._prefill_states.pop(rid, None)
        self._release_paged_cache_for_request(rid)
        self._drop_boundary_snapshots_for_request(rid)
        self.requests.pop(rid, None)
        self._clear_request_admission_bookkeeping(rid)
        get_prefill_tracker().remove(rid)

    def _fail_packed_prefill(
        self,
        plans: list[_PrefillChunkPlan],
        error: Exception,
        rejected: "list[RequestOutput]",
    ) -> None:
        """Tear down every row of a failed packed forward and retry each alone.

        A failure after the graph started may leave any row's cache partially
        advanced, so no row resumes from its cache.
        """
        memory_pressure = isinstance(
            error, (MemoryError, PrefillMemoryExceededError)
        ) or "Memory limit exceeded" in str(error)
        self._packed_prefill_stats["failures"] += 1
        if not memory_pressure:
            self._packed_prefill_disabled = repr(error)
            logger.warning(
                "Packed prefill disabled for %s after a failed forward: %r",
                self.config.model_name or "model",
                error,
            )
        Scheduler._clear_cache(self)
        # Requeueing prepends, so walk backwards to keep FCFS order.
        for plan in reversed(plans):
            request = plan.state.request
            request.packed_prefill_excluded = True
            self._teardown_prefill_request(request.request_id)
            if not memory_pressure:
                # Packing is off for this model now; no retry budget is spent.
                self._requeue_prefill_retry(request)
                continue
            if self._requeue_or_fail_prefill(request, error, memory_pressure=True):
                continue
            rejected.append(
                RequestOutput(
                    request_id=request.request_id,
                    finished=True,
                    finish_reason="error",
                    error=str(error),
                )
            )

    def _complete_chunked_prefill(
        self,
        request: Request,
        state: _PrefillState,
        scheduled: "list[Request]",
        still_prefilling: "deque[Request] | None",
    ) -> None:
        """Insert a fully prefilled request into BatchGenerator."""
        rid = request.request_id
        # Prefill complete - emit final boundary snapshot and insert.
        self._prefill_states.pop(rid, None)
        seconds = time.monotonic() - (request.prefill_started_at or time.monotonic())
        if state.helper is not None:
            state.helper.session.finish(rid, state.tokens_processed, seconds)
            # A requeued insert must not wait on the finished job.
            state.helper = None
        elif state.alone is not None:
            state.alone.observe_alone(state.tokens_processed, seconds)
            state.alone = None
        self._emit_final_boundary_if_needed(state)
        Scheduler._clear_cache(self)

        # Ensure a BatchGenerator exists (may not if all requests were
        # previously in chunked prefill with no running decode).
        self._ensure_batch_generator(request.sampling_params)
        if self.batch_generator is None:
            # Unlikely, but if BG creation fails put request back.
            logger.error(
                "BatchGenerator unavailable at chunked-prefill completion "
                "for %s; requeueing.",
                rid,
            )
            self._prefill_states[rid] = state
            if still_prefilling is not None:
                still_prefilling.append(request)
            return

        # Clean up the prefill-progress tracker entry.
        get_prefill_tracker().remove(rid)

        self._insert_prefilled_request(request, state, scheduled)

    def _advance_chunked_prefills(
        self,
        scheduled: "list[Request]",
        rejected: "list[RequestOutput]",
        first: "set[str] | frozenset[str]" = frozenset(),
    ) -> None:
        """Advance in-flight prefills until decode fairness requires a yield.

        With packed prefill, later requests can ride in an earlier request's
        forward (see _plan_prefill_rows).
        Completed prefills are inserted into BatchGenerator and moved to self.running.

        Args:
            scheduled: The step's running list of newly-scheduled requests;
                completed chunked-prefill requests are appended here.
            rejected: Per-step rejected outputs. A chunked prefill that hits
                the memory hard limit emits a finish_reason="error" entry
                here so the engine can surface the failure to the client.
            first: Short requests admitted ahead of the in-flight chunk. They
                run first so a full-width head chunk does not delay them.
        """
        if not self.prefilling:
            return

        pending_prefills = list(self.prefilling)
        still_prefilling: deque[Request] = deque()
        if Scheduler._packed_prefill_ready(
            self
        ) and Scheduler._packing_fits_contended_cap(self):
            row_min = self._packed_min_row_tokens or 1

            def too_short_to_pack(request: Request) -> bool:
                state = self._prefill_states.get(request.request_id)
                return (
                    state is not None and 0 < state.tokens_remaining.shape[1] < row_min
                )

            # These chunks finish their requests; behind a longer head they
            # would wait for its whole prefill, so they run first.
            pending_prefills.sort(key=lambda request: not too_short_to_pack(request))
        else:
            pending_prefills.sort(key=lambda request: request.prefill_due)
        if first:
            pending_prefills.sort(key=lambda request: request.request_id not in first)

        for index, request in enumerate(pending_prefills):
            rid = request.request_id
            state = self._prefill_states.get(rid)

            # State missing means the request was aborted and cleaned up by
            # _do_abort_request() between steps — just skip it.
            if state is None:
                continue
            if not self._prefill_gate_open():
                still_prefilling.extendleft(reversed(pending_prefills[index:]))
                break
            if state.helper is not None and not state.helper.job.ready():
                # The helper is still on this chunk or an earlier request's.
                still_prefilling.append(request)
                continue
            # Without room for two packable rows, prefills run unpacked.
            packing = Scheduler._packed_prefill_ready(
                self
            ) and Scheduler._packing_fits_contended_cap(self)
            contended = packing and bool(Scheduler._contended_prefill_cap(self))

            plans: list[_PrefillChunkPlan] = []
            try:
                if not packing or state.helper is not None:
                    done = [self._step_prefill_chunk(state)]
                else:
                    plans = self._plan_prefill_rows(
                        state, pending_prefills[index + 1 :]
                    )
                    if len(plans) > 1:
                        try:
                            done = self._run_prefill_chunks(plans)
                        except Exception as error:
                            raise _PackedPrefillError(error) from error
                    else:
                        done = self._run_prefill_chunks(plans) if plans else [True]
            except _PackedPrefillError as e:
                logger.error(
                    "Packed prefill failed for %s: %s",
                    ",".join(plan.state.request.request_id for plan in plans),
                    e.error,
                )
                self._fail_packed_prefill(plans, e.error, rejected)
                continue
            except _PrefillAbortedError:
                # Request aborted mid-chunk. Discard state; the abort will
                # be fully processed by _process_pending_aborts() next step.
                self._prefill_states.pop(rid, None)
                Scheduler._clear_cache(self)
                continue
            except _PrefillEvictionNeeded as e:
                self._pending_prefill_eviction_request = e.request
                still_prefilling.append(request)
                still_prefilling.extend(pending_prefills[index + 1 :])
                logger.info(
                    "Paused chunked prefill request %s for LRU eviction " "(reason=%s)",
                    rid,
                    e.request.reason,
                )
                break
            except PrefillMemoryExceededError as e:
                logger.error("Chunked prefill capacity rejected for %s: %s", rid, e)
                self._teardown_prefill_request(rid)
                Scheduler._clear_cache(self)
                rejected.append(_prefill_memory_exception_output(rid, e))
                continue
            except RuntimeError as e:
                logger.error("Chunked prefill failed for %s: %s", rid, e)
                self._teardown_prefill_request(rid)
                # Drop Metal cache pool buffers held by the aborted chunk's
                # forward / mx.eval transients. Without this, enforcer keeps
                # seeing the burst footprint until the next mx.clear_cache().
                Scheduler._clear_cache(self)
                # Try a bounded requeue before surfacing the failure: a
                # memory-pressure prefill gets a fresh, better-throttled
                # attempt. Only after the retry budget is exhausted (or for
                # non-memory errors) do we emit the client-facing error.
                if self._requeue_or_fail_prefill(request, e):
                    continue
                # Surface the failure to the engine. Without this, the
                # request is silently dropped and the client hangs.
                rejected.append(
                    RequestOutput(
                        request_id=rid,
                        finished=True,
                        finish_reason="error",
                        error=str(e),
                    )
                )
                continue

            packed = len(plans) > 1
            if not done[0]:
                still_prefilling.append(request)
            else:
                if packed:
                    # The final tail snapshot reads the active priming slot.
                    _mtp_priming.activate_request(self.model, rid)
                self._complete_chunked_prefill(
                    request, state, scheduled, still_prefilling
                )
            # Companions stay queued in their own FCFS position; finished
            # ones are inserted now so their slot is skipped later.
            for plan, finished in zip(plans[1:], done[1:]):
                if finished:
                    companion = plan.state.request
                    _mtp_priming.activate_request(self.model, companion.request_id)
                    self._complete_chunked_prefill(
                        companion, plan.state, scheduled, None
                    )
            if (
                packed
                or contended
                or not (packing or done[0] or self._prefill_helper)
            ):
                deferred = pending_prefills[index + 1 :]
                if not (packed or contended) or self._prefill_gate_open():
                    still_prefilling.extend(deferred)
                else:
                    still_prefilling.extendleft(reversed(deferred))
                break

        self.prefilling = deque(
            request
            for request in still_prefilling
            if request.request_id in self._prefill_states
        )

    def _stop_sequences_for_insert(self, request: "Request") -> Any:
        """Stop sequences for an insert; a requeued row keeps its matcher."""
        row_state = _requeue_row_state(request)
        if row_state is not None:
            return _ResumedStopSequences(row_state[2])
        return self._build_state_machine(request)

    def _build_state_machine(self, request: "Request") -> StopSequences:
        """Build a StopSequences for per-request stop tokens.

        Combines base stop tokens (EOS, Harmony) with request-specific
        stop_token_ids and tokenized stop strings into a single state
        machine that tells BatchGenerator when to stop generating for
        this request.
        """
        stop_tokens_set = (
            set() if getattr(request.sampling_params, "ignore_eos", False)
            else self._get_stop_tokens()
        )
        if request.sampling_params.stop_token_ids:
            stop_tokens_set.update(request.sampling_params.stop_token_ids)

        sequences = [[t] for t in stop_tokens_set]
        stop_sequence_strings: dict[tuple[int, ...], str] = {}
        string_sequences: list[list[int]] = []

        # Tokenize stop strings into token sequences. mlx-lm's
        # StopSequences uses Aho-Corasick, so per-token match
        # cost stays O(1) regardless of how many sequences are added.
        # Text matching below also covers context-dependent BPE boundaries.
        for stop_str in request.sampling_params.stop or []:
            if not isinstance(stop_str, str) or not stop_str:
                continue
            try:
                seq = self.tokenizer.encode(stop_str, add_special_tokens=False)
            except TypeError:
                seq = self.tokenizer.encode(stop_str)
            if seq:
                token_sequence = tuple(int(token) for token in seq)
                string_sequences.append(list(token_sequence))
                stop_sequence_strings[token_sequence] = stop_str

        # Stop strings skip the leading think block (#3943) on APIs that
        # return reasoning separately. Other requests match as before.
        think = None
        if string_sequences and request.sampling_params.stop_skips_reasoning:
            think = self._stop_think_tracker(request)

        # Response-side buffering is request-local so normal completion,
        # retry, and cleanup paths do not need any new scheduler lifecycle.
        request._stop_output_state = _StopOutputState(  # type: ignore[attr-defined]
            strings=stop_sequence_strings,
            think=copy.copy(think) if think is not None else None,
        )

        if think is not None:
            return _ReasoningAwareStopSequences(sequences, string_sequences, think)
        return StopSequences(sequences + string_sequences)

    def _stop_think_tracker(self, request: "Request") -> _ThinkTracker | None:
        """Return a tracker for the request's leading think block, if any."""
        opened = bool(getattr(request, "needs_think_prefix", False))
        start = tuple(self._resolve_think_start_token_ids() or ())
        if not (opened or start):
            return None
        end_id = getattr(request, "think_end_token_id", None)
        if end_id is not None:
            end = (int(end_id),)
        else:
            end = tuple(self._resolve_think_end_token_ids() or ())
        if not end:
            return None
        return _ThinkTracker(start, end, opened)

    def _resolve_think_start_token_ids(self) -> list[int] | None:
        """Resolve token ID(s) for the open-think tag, parser marker first."""
        parser_think_start = self._get_output_parser_thinking_start_text()
        if parser_think_start is not None:
            return self._encode_thinking_marker(parser_think_start)
        tokens = self._get_think_token_id("think_start_tokens")
        if tokens:
            return [int(token) for token in tokens]
        think_start_id = self._get_think_token_id("think_start_id")
        if think_start_id is not None:
            return [think_start_id]
        return None

    def _buffer_stop_sequence_output(
        self,
        request: "Request",
        response: Any,
        output: RequestOutput,
        stop_prefix_chars: int | None = None,
    ) -> list[RequestOutput]:
        """Suppress every output chunk belonging to a matched stop sequence.

        mlx-lm marks only the final stop token as ``finish_reason=stop``.
        Keep token and text prefixes pending
        until they either match or diverge, including context-dependent BPE
        tokens that differ from the standalone stop encoding.
        """
        state = getattr(request, "_stop_output_state", None)
        if state is None or not state.strings:
            return [output]

        pending = state.pending
        if state.think is not None and state.think.in_thinking:
            # Reasoning streams as it comes: nothing in it can match a stop
            # string, so no prefix is held back and a held one is released.
            ready = [pending_output for _, pending_output in pending]
            pending.clear()
            ready.append(output)
            return ready
        if stop_prefix_chars is not None:
            # The text matcher already clipped this chunk and the final text.
            # Remove only the matched characters from earlier pending chunks.
            prefix = "".join(chunk.new_text for _, chunk in pending)
            if stop_prefix_chars:
                prefix = prefix[:-stop_prefix_chars]
            output.new_text = prefix + output.new_text
            output.new_token_ids = []
            if prefix and pending:
                output.generated_at = pending[0][1].generated_at
            pending.clear()
            return [output]

        pending.append((int(response.token), output))

        pending_tokens = tuple(token for token, _ in pending)
        matched_sequence = None
        if output.finish_reason == "stop":
            matched_sequence = max(
                (seq for seq in state.strings if pending_tokens[-len(seq) :] == seq),
                key=len,
                default=None,
            )
        if matched_sequence is not None:
            terminal_output = output
            matched_outputs = []
            for _ in matched_sequence:
                _, matched_output = pending.pop()
                matched_outputs.append(matched_output)
            matched_outputs.reverse()

            stop_string = state.strings[matched_sequence]

            def strip_matched_prefix(text: str) -> str:
                for prefix_len in range(len(stop_string), 0, -1):
                    if text.endswith(stop_string[:prefix_len]):
                        return text[:-prefix_len]
                return text

            matched_stream_text = "".join(
                matched_output.new_text for matched_output in matched_outputs
            )
            safe_stream_text = strip_matched_prefix(matched_stream_text)
            suppressed_stream_text = matched_stream_text[len(safe_stream_text) :]
            if suppressed_stream_text and terminal_output.output_text.endswith(
                suppressed_stream_text
            ):
                terminal_output.output_text = terminal_output.output_text[
                    :-len(suppressed_stream_text)
                ]
            else:
                matched_prefix_tokens = matched_sequence[:-1]
                output_token_ids = terminal_output.output_token_ids
                if (
                    matched_prefix_tokens
                    and len(output_token_ids) >= len(matched_prefix_tokens)
                    and tuple(output_token_ids[-len(matched_prefix_tokens) :])
                    == matched_prefix_tokens
                    and request.request_id not in self._output_parser_sessions
                ):
                    terminal_output.output_text = self.tokenizer.decode(
                        output_token_ids[:-len(matched_prefix_tokens)]
                    )
            request.output_text = terminal_output.output_text

            terminal_output.new_text = safe_stream_text
            terminal_output.new_token_ids = []
            if safe_stream_text and matched_outputs:
                terminal_output.generated_at = matched_outputs[0].generated_at
            pending.append((int(response.token), terminal_output))
            ready = [pending_output for _, pending_output in pending]
            pending.clear()
            return ready

        if output.finished:
            ready = [pending_output for _, pending_output in pending]
            pending.clear()
            return ready

        keep = 0
        for sequence in state.strings:
            max_prefix = min(len(sequence), len(pending_tokens))
            for prefix_len in range(max_prefix, keep, -1):
                if pending_tokens[-prefix_len:] == sequence[:prefix_len]:
                    keep = prefix_len
                    break

        pending_text = "".join(chunk.new_text for _, chunk in pending)
        keep_chars = 0
        for stop_string in state.strings.values():
            for size in range(min(len(stop_string), len(pending_text)), keep_chars, -1):
                if pending_text.endswith(stop_string[:size]):
                    keep_chars = size
                    break
        if keep_chars:
            suffix_chars = 0
            for count, (_, chunk) in enumerate(reversed(pending), 1):
                suffix_chars += len(chunk.new_text)
                if suffix_chars >= keep_chars:
                    keep = max(keep, count)
                    break

        ready = []
        while len(pending) > keep:
            _, pending_output = pending.popleft()
            ready.append(pending_output)
        return ready

    def _boundary_snapshot_block_size(self, request: "Request", token_count: int) -> int:
        block_size = self.config.paged_cache_block_size
        prefix_hook = getattr(self.model, "minimum_prefill_prefix", None)
        minimum_prefix = (
            prefix_hook(request.prompt_token_ids) if callable(prefix_hook) else 0
        )
        if (
            isinstance(minimum_prefix, int)
            and minimum_prefix > block_size > 0
            and token_count
            == ((minimum_prefix + block_size - 1) // block_size) * block_size
        ):
            # No earlier boundary exists inside the indivisible image prefix.
            return token_count
        return block_size

    def _emit_prefill_boundary_snapshot(
        self,
        request: "Request",
        prompt_cache: list[Any],
        total_tokens: int,
    ) -> None:
        """Capture boundary snapshot from individual (non-batch) cache.

        During external prefill we have direct access to per-layer cache
        objects (not BatchKVCache). Extract non-sliceable layers for
        boundary snapshot storage.

        Pass ``request_id`` directly. The request is mid-prefill and has
        not been inserted into ``BatchGenerator`` yet, so
        ``request_id_to_uid`` has no entry for it. The earlier shape
        routed through ``self.request_id_to_uid.get(request_id, -1)`` →
        ``uid_to_request_id.get(-1)`` → ``None`` → silent return,
        dropping every snapshot. For ArraysCache / GDN / hybrid models
        that made every non-last block store a placeholder, and the
        next identical-prompt request rejected the cache and re-
        prefilled from scratch.
        """
        snapshot_cache = [
            c if type(c).__name__ not in _KNOWN_SLICEABLE_CACHE_TYPES else None
            for c in prompt_cache
        ]
        snapshot_block_size = self._boundary_snapshot_block_size(request, total_tokens)
        self._on_prefill_boundary_snapshot(
            request.request_id,
            snapshot_cache,
            total_tokens,
            **(
                {"snapshot_block_size": snapshot_block_size}
                if snapshot_block_size != self.config.paged_cache_block_size
                else {}
            ),
        )

    def _resolve_generation_prompt_start(self, request: "Request") -> None:
        """Locate the generation prompt; accept it only if its tokens end the prompt."""
        suffix = getattr(request, "generation_prompt_text", None)
        token_ids = getattr(request, "prompt_token_ids", None)
        if not suffix or not token_ids:
            return
        try:
            suffix_ids = self.tokenizer.encode(suffix, add_special_tokens=False)
        except TypeError:
            suffix_ids = self.tokenizer.encode(suffix)
        n = len(suffix_ids)
        if 0 < n < len(token_ids) and list(token_ids[-n:]) == list(suffix_ids):
            request.generation_prompt_start = len(token_ids) - n

    def _resolve_system_prefix_end(self, request: "Request") -> None:
        """Locate where the shared system prefix ends; keep it only off the grid."""
        end = system_prefix_end(request, self.config.paged_cache_block_size)
        if end:
            request.system_prefix_end = end

    # Fewest re-prefill tokens a branch point must save to get a shared tail:
    # below it the re-prefill costs less than the snapshot and its two SSD files.
    _JUNCTION_MIN_TOKENS = 512
    _JUNCTION_MIN_MS = 150.0
    _JUNCTION_FLOOR_TOKENS = 64
    _prefill_ms_per_token = 0.0

    def _note_prefill_speed(self, tokens: int, milliseconds: float) -> None:
        if tokens >= Scheduler._JUNCTION_FLOOR_TOKENS:
            self._prefill_ms_per_token = milliseconds / tokens

    def _junction_min_tokens(self, request: "Request") -> int:
        # Invariant: only a head of keys alone writes no more than the tokens it saves.
        if (
            not self._prefill_ms_per_token
            or request.cached_tokens
            or not all(
                type(layer).__name__ in ("KVCache", "RotatingKVCache")
                for layer in self.model.make_cache()
            )
        ):
            return self._JUNCTION_MIN_TOKENS
        tokens = int(self._JUNCTION_MIN_MS / self._prefill_ms_per_token)
        return min(self._JUNCTION_MIN_TOKENS, max(self._JUNCTION_FLOOR_TOKENS, tokens))

    def _resolve_junction_end(self, request: "Request") -> None:
        """Plan a shared tail where this prompt leaves a recently stored sequence.

        Hybrid models resume only at a block boundary or a stored tail, so later
        prompts that branch at the same place resume at this one.
        """
        block_size = self.config.paged_cache_block_size
        lookup = getattr(self, "_last_prefix_cache_lookup", None)
        if (
            block_size <= 0
            or not lookup
            or lookup.get("request_id") != request.request_id
            or getattr(request, "skip_cache_store", False)
            or not self._detect_boundary_snapshot_need()
        ):
            return
        branch = junction_end(
            request,
            lookup.get("common_prefix_tokens", 0),
            block_size,
            self._junction_min_tokens(request),
        )
        if not branch:
            return
        request.junction_end = branch
        logger.info(
            "prefix cache: request %s leaves a stored prompt at token %d "
            "(reused %d); its prefill stops there to keep a shared tail",
            request.request_id,
            branch,
            request.cached_tokens or 0,
        )

    def _minimum_prefill_prefix(self, request: "Request") -> int:
        prompt_token_ids = getattr(request, "prompt_token_ids", None)
        prefix_hook = getattr(self.model, "minimum_prefill_prefix", None)
        minimum_prefix = (
            prefix_hook(prompt_token_ids)
            if callable(prefix_hook) and prompt_token_ids is not None
            else 0
        )
        return minimum_prefix if isinstance(minimum_prefix, int) else 0

    def _prefill_tail_plan(
        self,
        request: "Request",
        base_size: int,
        n_tokens: int,
        boundary_enabled: bool,
    ) -> tuple[int | None, bool]:
        """Return ``(stop_at, end_tail)`` for this prefill's tail snapshot.

        The tail ends at the generation prompt when it lies inside the prefill,
        at the prefill end for raw prompts, and nowhere once the marker is cached.
        """
        if not boundary_enabled:
            return None, False
        gen_start = getattr(request, "generation_prompt_start", 0) or 0
        prefill_end = base_size + n_tokens - 1
        if gen_start <= 0 or gen_start == prefill_end:
            return None, True
        if base_size < gen_start < prefill_end:
            if gen_start < self._minimum_prefill_prefix(request):
                return None, False
            return gen_start, False
        return None, False

    def _prefill_system_stop(
        self,
        request: "Request",
        base_size: int,
        n_tokens: int,
        boundary_enabled: bool,
    ) -> int | None:
        """Return the shared-tail stop this prefill crosses; the system prefix wins."""
        if not boundary_enabled:
            return None
        prefill_end = base_size + n_tokens - 1
        for end in (
            getattr(request, "system_prefix_end", 0) or 0,
            getattr(request, "junction_end", 0) or 0,
        ):
            if base_size < end < prefill_end and end >= self._minimum_prefill_prefix(
                request
            ):
                return end
        return None

    def _emit_prefill_tail_snapshot(
        self,
        request: "Request",
        prompt_cache: list[Any],
        total_tokens: int,
    ) -> None:
        """Capture the prefill state off the block grid as a tail snapshot."""
        block_size = self.config.paged_cache_block_size
        if block_size <= 0 or total_tokens <= 0 or total_tokens % block_size == 0:
            return
        if total_tokens < self._minimum_prefill_prefix(request):
            return
        snapshot_cache = [
            c if type(c).__name__ not in _KNOWN_SLICEABLE_CACHE_TYPES else None
            for c in prompt_cache
        ]
        self._on_prefill_boundary_snapshot(
            request.request_id, snapshot_cache, total_tokens, source="prefill_tail"
        )
        _mtp_priming.capture_tail_boundary(self.model, request.request_id, total_tokens)

    def _build_sampler_and_processors(
        self, sampling_params: SamplingParams, request: Any = None
    ) -> tuple[Callable[[mx.array], mx.array], list[Callable]]:
        """Build per-request sampler and logits processors."""
        # omlx.utils.sampling.make_sampler carries the fused top-p/top-k and
        # MTP acceptance metadata that mlx_lm.sample_utils does not.
        sampler = omlx_make_shared_sampler(
            temp=sampling_params.temperature,
            top_p=sampling_params.top_p,
            min_p=sampling_params.min_p,
            top_k=sampling_params.top_k,
            xtc_probability=sampling_params.xtc_probability,
            xtc_threshold=sampling_params.xtc_threshold,
            xtc_special_tokens=self._xtc_special_tokens,
        )
        logits_processors = make_logits_processors(
            repetition_penalty=(
                sampling_params.repetition_penalty
                if sampling_params.repetition_penalty != 1.0
                else None
            ),
            frequency_penalty=(
                sampling_params.frequency_penalty
                if sampling_params.frequency_penalty != 0.0
                else None
            ),
            **(
                {"repetition_context_size": sampling_params.repetition_context_size}
                if sampling_params.repetition_context_size is not None
                else {}
            ),
        )
        if sampling_params.presence_penalty:
            logits_processors.append(
                make_presence_penalty_processor(
                    sampling_params.presence_penalty,
                    len(getattr(request, "prompt_token_ids", None) or ()),
                )
            )
        if sampling_params.no_repeat_ngram_size:
            logits_processors.append(
                make_no_repeat_ngram_processor(
                    sampling_params.no_repeat_ngram_size,
                    sampling_params.ngram_window,
                )
            )

        if sampling_params.logit_bias:
            logits_processors.append(
                make_logit_bias_processor(sampling_params.logit_bias)
            )

        suppress_processor = _make_suppress_logits_processor(
            self._model_suppress_tokens
        )
        if suppress_processor is not None and not _masks_suppress_tokens(self.model):
            logits_processors.append(suppress_processor)

        # Bare grammars constrain the answer from its first token. Forcing a
        # thinking close into them can leave every logit masked to -inf. Only
        # grammars compiled with a separate reasoning phase can use a budget.
        grammar_allows_thinking = sampling_params.compiled_grammar is None or (
            getattr(sampling_params.compiled_grammar, "_omlx_has_thinking_phase", False)
            is True
        )
        if (
            grammar_allows_thinking
            and sampling_params.thinking_budget is not None
            and request is not None
            and (
                getattr(request, "needs_think_prefix", False)
                or self._get_output_parser_thinking_end_text() is not None
            )
        ):
            request_think_end_id = getattr(request, "think_end_token_id", None)
            if request_think_end_id is not None:
                think_end_ids = [request_think_end_id]
            else:
                think_end_ids = self._resolve_think_end_token_ids()
            if think_end_ids:
                from .api.thinking import BudgetTokenPieces, ThinkingBudgetProcessor

                think_start_id = self._get_think_token_id("think_start_id")
                think_start_ids = [think_start_id] if think_start_id is not None else []
                parser_factory = getattr(self, "_output_parser_factory", None)
                # An optional reasoning phase is opened by the model with the
                # parser's marker, which can differ from the tokenizer's.
                optional_thinking = (
                    getattr(
                        sampling_params.compiled_grammar,
                        "_omlx_thinking_phase_optional",
                        False,
                    )
                    is True
                ) or (
                    parser_factory is not None
                    and parser_factory.thinking_optional
                    and not request.needs_think_prefix
                )
                if optional_thinking or not think_start_ids:
                    parser_start = self._get_output_parser_thinking_start_text()
                    start_ids = (
                        self._encode_thinking_marker(parser_start)
                        if parser_start
                        else None
                    )
                    if start_ids and (optional_thinking or len(start_ids) == 1):
                        think_start_ids = start_ids
                leading_ids, trailing_ids = self._resolve_think_close_pattern(
                    self._get_output_parser_thinking_end_text()
                )
                parser_trailing_ids = (
                    self._resolve_output_parser_thinking_trailing_ids()
                )
                if parser_trailing_ids is not None:
                    trailing_ids = parser_trailing_ids
                processor = ThinkingBudgetProcessor(
                    think_end_token_ids=think_end_ids,
                    budget=sampling_params.thinking_budget,
                    think_start_token_ids=think_start_ids,
                    leading_token_ids=leading_ids,
                    trailing_token_ids=trailing_ids,
                    token_to_piece=BudgetTokenPieces(self.tokenizer),
                    start_in_thinking=not optional_thinking,
                )
                logits_processors.append(processor)

        # Add grammar constraint processor for structured output.
        # Reasoning-aware grammars handle thinking/output phases through
        # structural tags; bare grammars constrain output immediately.
        if sampling_params.compiled_grammar is not None:
            try:
                from .api.grammar import GrammarConstraintProcessor

                vocab_size = self._get_model_vocab_size()
                if vocab_size is not None:
                    processor = GrammarConstraintProcessor(
                        compiled_grammar=sampling_params.compiled_grammar,
                        vocab_size=vocab_size,
                    )
                    logits_processors.append(processor)
                else:
                    logger.warning(
                        "Cannot determine vocab_size; skipping grammar constraint"
                    )
            except ImportError:
                logger.warning("xgrammar not installed; skipping grammar constraint")

        if sampling_params.logits_observer is not None:
            logits_processors.append(sampling_params.logits_observer)

        return sampler, logits_processors

    def _get_model_vocab_size(self) -> int | None:
        """Return vocab_size from model config, or None if unavailable."""
        from .utils.tokenizer import resolve_vocab_size

        return resolve_vocab_size(self.model)

    def _get_think_token_id(self, attr: str) -> int | None:
        """Safely read a think token id from the tokenizer.

        mlx-lm tokenizers expose ``think_start_id`` / ``think_end_id`` as
        properties that may raise ``ValueError`` (multi-token sequence) or
        ``TypeError`` (``_think_start_tokens`` is ``None`` for models without
        thinking support, e.g. context-1 / harmony parser).

        Returns the token id, or ``None`` when unavailable.
        """
        try:
            return getattr(self.tokenizer, attr, None)
        except (ValueError, TypeError):
            return None

    def _get_output_parser_thinking_end_text(self) -> str | None:
        """Return parser-provided thinking close text, if the parser has one."""
        factory = getattr(self, "_output_parser_factory", None)
        if factory is None:
            return None
        return getattr(factory, "thinking_end_text", None)

    def _get_output_parser_thinking_start_text(self) -> str | None:
        """Return parser-provided thinking open text, if the parser has one."""
        factory = getattr(self, "_output_parser_factory", None)
        if factory is None:
            return None
        return getattr(factory, "thinking_start_text", None)

    def _get_output_parser_thinking_start_output_text(self) -> str | None:
        """Return normalized text to prepend when parser thinking starts in prompt."""
        factory = getattr(self, "_output_parser_factory", None)
        if factory is None:
            return None
        return getattr(factory, "thinking_start_output_text", None)

    def _encode_thinking_marker(self, text: str) -> list[int] | None:
        """Encode a parser/tokenizer thinking marker into token IDs."""
        try:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            try:
                ids = self.tokenizer.encode(text)
            except Exception:
                return None
        except Exception:
            return None

        if ids:
            return list(ids)
        return None

    def _resolve_output_parser_thinking_trailing_ids(self) -> list[int] | None:
        """Resolve parser-provided tokens that should follow a forced close."""
        factory = getattr(self, "_output_parser_factory", None)
        if factory is None:
            return None

        trailing_text = getattr(factory, "thinking_end_trailing_text", None)
        if not trailing_text:
            return None

        return self._encode_thinking_marker(trailing_text)

    def _resolve_think_end_token_ids(self) -> list[int] | None:
        """Resolve token ID(s) for the close-think tag.

        Uses mlx-lm's built-in think_end_id which supports both
        </think> and </longcat_think> automatically.
        """
        parser_think_end = self._get_output_parser_thinking_end_text()
        if parser_think_end is not None:
            return self._encode_thinking_marker(parser_think_end)

        # Tier 1: mlx-lm tokenizer attribute (covers all known think variants)
        think_end_id = self._get_think_token_id("think_end_id")
        if think_end_id is not None:
            return [think_end_id]

        # Tier 2: encode the think_end string
        think_end_str = getattr(self.tokenizer, "think_end", "</think>")
        try:
            ids = self.tokenizer.encode(think_end_str, add_special_tokens=False)
            if ids:
                return list(ids)
        except Exception:
            pass

        # Tier 3: direct token lookup
        try:
            tid = self.tokenizer.convert_tokens_to_ids("</think>")
            if tid != getattr(self.tokenizer, "unk_token_id", None):
                return [tid]
        except (AttributeError, KeyError, TypeError):
            pass

        return None

    def _resolve_think_close_pattern(
        self, think_end_str: str | None = None
    ) -> tuple[list[int] | None, list[int] | None]:
        """Detect leading/trailing tokens around </think> from the chat template.

        Different models use different patterns:
        - Qwen3/3.5, MiniMax: ``\\n</think>\\n\\n``
        - DeepSeek V3.2, GLM-5: ``</think>`` (no newlines)
        - GLM-4.6V: ``</think>\\n``
        - Step-3.5-Flash: ``\\n</think>\\n``

        Returns (leading_token_ids, trailing_token_ids) or (None, None).
        """
        import re

        if think_end_str is None:
            think_end_str = getattr(self.tokenizer, "think_end", None) or "</think>"

        # Try to get the chat template text
        template_text = self._get_chat_template_text()
        if not template_text:
            return None, None

        # Find the close pattern in the template, e.g. \n</think>\n\n
        # Look for the think_end_str surrounded by whitespace/newlines in string literals
        escaped = re.escape(think_end_str)
        # Match patterns like: \n</think>\n\n or </think> in template strings
        pattern = re.compile(r"(\\n|\\r|[\n\r])*" + escaped + r"((?:\\n|\\r|[\n\r])*)")
        # Templates can mention the bare tag first while parsing history.
        # Prefer the first wrapped occurrence, which is the rendered close.
        matches = list(pattern.finditer(template_text))
        if not matches:
            return None, None
        match = next((m for m in matches if m.group(0) != think_end_str), matches[0])

        # Extract raw leading/trailing whitespace, converting \n escapes to actual newlines
        raw_leading = (
            match.group(0)
            .split(think_end_str)[0]
            .replace("\\n", "\n")
            .replace("\\r", "\r")
        )
        raw_trailing = (
            match.group(0)
            .split(think_end_str)[1]
            .replace("\\n", "\n")
            .replace("\\r", "\r")
        )

        # Encode to token IDs
        leading_ids = None
        trailing_ids = None
        if raw_leading:
            try:
                ids = self.tokenizer.encode(raw_leading, add_special_tokens=False)
                if ids:
                    leading_ids = list(ids)
            except Exception:
                pass
        if raw_trailing:
            try:
                ids = self.tokenizer.encode(raw_trailing, add_special_tokens=False)
                if ids:
                    trailing_ids = list(ids)
            except Exception:
                pass

        return leading_ids, trailing_ids

    def _get_chat_template_text(self) -> str | None:
        """Get chat template text from the tokenizer or model directory."""
        # Try tokenizer's chat_template attribute (Jinja string)
        ct = getattr(self.tokenizer, "_chat_template", None)
        if ct:
            return ct if isinstance(ct, str) else str(ct)
        ct = getattr(self.tokenizer, "chat_template", None)
        if ct:
            return ct if isinstance(ct, str) else str(ct)

        # Try reading the .jinja file from model directory
        import os

        model_path = getattr(self.config, "model_path", None) or ""
        jinja_path = os.path.join(model_path, "chat_template.jinja")
        if os.path.isfile(jinja_path):
            try:
                with open(jinja_path, encoding="utf-8") as f:
                    return f.read()
            except Exception:
                pass

        return None

    def _detect_needs_think_prefix(self, request: "Request") -> bool:
        """Detect if prompt ends with an open <think> tag (thinking enabled).

        Returns False for disabled-thinking patterns like <think></think>
        where </think> immediately follows <think> in the prompt tail.
        """
        factory = getattr(self, "_output_parser_factory", None)
        if factory is not None and factory.kind == "k2_horizon":
            pairs = {
                self.tokenizer.convert_tokens_to_ids(start): (
                    self.tokenizer.convert_tokens_to_ids(end)
                )
                for start, end in factory.thinking_marker_pairs
            }
            end = opened_think_end(request.prompt_token_ids or [], (), (), pairs)
            request.think_end_token_id = end[0] if end else None
            return end is not None

        think_start_ids = None
        think_start_id = self._get_think_token_id("think_start_id")
        if think_start_id is not None:
            think_start_ids = [think_start_id]
        else:
            think_start_text = (
                self._get_output_parser_thinking_start_text() or "<think>"
            )
            try:
                token_id = self.tokenizer.convert_tokens_to_ids(think_start_text)
                if isinstance(token_id, int) and token_id != getattr(
                    self.tokenizer, "unk_token_id", None
                ):
                    think_start_ids = [token_id]
            except (AttributeError, KeyError, TypeError):
                think_start_ids = None

            if think_start_ids is None:
                think_start_ids = self._encode_thinking_marker(think_start_text)

        if not think_start_ids or not request.prompt_token_ids:
            return False
        end_ids = self._resolve_think_end_token_ids() or ()
        return (
            opened_think_end(
                request.prompt_token_ids,
                think_start_ids,
                end_ids,
                turn_start=final_turn_start(self.tokenizer, request.prompt_token_ids),
            )
            is not None
        )

    def _ensure_batch_generator(self, sampling_params: SamplingParams) -> None:
        """Ensure BatchGenerator exists with compatible settings."""
        # Only create once; per-request samplers are passed at insert time.
        if self.batch_generator is None:
            self.batch_generator = self._create_batch_generator(sampling_params)
            # A new generator numbers rows from 0 again.
            drafter = _block_drafter_for(self.model)
            if drafter is not None:
                drafter.reset_rows()

        # Track latest params for debugging/metrics.
        self._current_sampler_params = (
            sampling_params.temperature,
            sampling_params.top_p,
            sampling_params.min_p,
            sampling_params.top_k,
            sampling_params.repetition_penalty,
        )

    def _cache_tree_has_stateful_non_sliceable(self, cache_obj: Any) -> bool:
        """Detect non-sliceable recurrent cache layers requiring snapshots."""
        # None placeholders from boundary snapshots (sliceable layers replaced).
        if cache_obj is None:
            return False

        # CacheList nests multiple cache objects.
        sub_caches = getattr(cache_obj, "caches", None)
        if isinstance(sub_caches, (list, tuple)):
            return any(
                self._cache_tree_has_stateful_non_sliceable(sub_cache)
                for sub_cache in sub_caches
            )

        class_name = type(cache_obj).__name__

        # Known sliceable cache types — no boundary snapshots needed.
        if class_name in (
            "KVCache",
            "BatchKVCache",
            "QuantizedKVCache",
        ):
            return False

        # Stateful non-sliceable caches require boundary-safe snapshots.
        is_rotating_cache = class_name in (
            "RotatingKVCache",
            "BatchRotatingKVCache",
        )
        if HAS_CACHE_TYPE_HANDLERS and CacheTypeRegistry is not None:
            is_rotating_cache = (
                is_rotating_cache or CacheTypeRegistry.is_rotating_family(class_name)
            )

        if is_rotating_cache or class_name in ("ArraysCache", "SizedArraysCache"):
            return True

        if HAS_CACHE_TYPE_HANDLERS and CacheTypeRegistry is not None:
            handler = CacheTypeRegistry.get_handler_by_class_name(class_name)
            if not handler.supports_block_slicing:
                return True

        # Best-effort fallback for unknown recurrent cache structures.
        state_list = getattr(cache_obj, "cache", None)
        if isinstance(state_list, list):
            return True

        return False

    def _cache_list_needs_boundary_snapshot(self, cache_list: list[Any]) -> bool:
        """Return True if any layer cache requires boundary snapshots."""
        if not cache_list:
            return False
        return any(
            self._cache_tree_has_stateful_non_sliceable(layer_cache)
            for layer_cache in cache_list
        )

    def _gdn_split_active(self) -> bool:
        """Return whether the current cache layout can use GDN sidecars."""
        if not getattr(self.config, "gdn_ssd_split_enabled", False):
            return False
        if (
            self.block_aware_cache is None
            or self.paged_ssd_cache_manager is None
            or self._boundary_snapshot_store is None
        ):
            return False
        layer_types = getattr(
            self.paged_ssd_cache_manager,
            "_expected_layer_cache_types",
            None,
        )
        supported = getattr(
            self.block_aware_cache, "_gdn_split_layout_supported", None
        )
        return bool(callable(supported) and supported(layer_types))

    def _eval_snapshot_cache(self, snapshot_cache: list[Any]) -> None:
        """Force the leaf KV tensors of an in-memory boundary snapshot concrete.

        Runs on the capturing (owner/inference) thread. The store-cache worker
        later re-extracts and slices these via _BoundarySnapshotProvider; MLX
        streams are thread-local, so any leaf op still lazy at that point would
        re-dispatch to this thread's stream index, which does not exist on the
        worker -> SIGABRT. Extracting + eval'ing the leaves here (under this
        thread's stream, where that stream lives) makes the worker's slicing
        operate exclusively on already-materialized buffers, which bind their
        new ops to the always-present default stream (gpu,0).
        """
        if not snapshot_cache:
            return
        extracted, _ = self._extract_snapshot_cache_states(snapshot_cache)
        leaves = self._collect_arrays_from_extracted_cache(extracted)
        if leaves:
            with mx.stream(self._stream):
                mx.eval(*leaves)

    def _on_prefill_boundary_snapshot(
        self,
        request_id: str,
        snapshot_cache: list[Any],
        token_count: int,
        *,
        source: str = "prefill",
        snapshot_block_size: int | None = None,
    ) -> None:
        """Record a prefill boundary or a verified terminal response snapshot."""
        if self._model_has_unreconstructible_cache():
            return

        block_size = self.config.paged_cache_block_size
        self._boundary_snapshot_diagnostics.record(
            "capture_attempt",
            request_id=request_id,
            token_count=token_count,
            block_size=block_size,
            source=source,
        )
        if self.block_aware_cache is None:
            self._boundary_snapshot_diagnostics.record(
                "capture_skipped",
                reason="prefix_cache_disabled",
                request_id=request_id,
                token_count=token_count,
                block_size=block_size,
                source=source,
            )
            return

        if (
            block_size <= 0
            or token_count <= 0
            or (token_count % block_size != 0 and source not in _TAIL_SNAPSHOT_SOURCES)
        ):
            self._boundary_snapshot_diagnostics.record(
                "capture_skipped",
                reason="unaligned_token_count",
                request_id=request_id,
                token_count=token_count,
                block_size=block_size,
                source=source,
            )
            return

        if not self._cache_list_needs_boundary_snapshot(snapshot_cache):
            self._boundary_snapshot_diagnostics.record(
                "capture_skipped",
                reason="no_stateful_cache",
                request_id=request_id,
                token_count=token_count,
                block_size=block_size,
                source=source,
            )
            return

        if request_id not in self._boundary_cache_snapshots:
            self._boundary_cache_snapshots[request_id] = {}

        # Skip if we already have a snapshot at this token count
        if token_count in self._boundary_cache_snapshots[request_id]:
            self._boundary_snapshot_diagnostics.record(
                "capture_skipped",
                reason="duplicate_boundary",
                request_id=request_id,
                token_count=token_count,
                block_size=block_size,
                source=source,
            )
            return

        snapshot_block_size = snapshot_block_size or block_size

        # Offload snapshot to SSD if store is available, keeping only a
        # None marker in the dict.  Falls back to in-memory storage when
        # the SSD store is unavailable or the write fails.
        if self._boundary_snapshot_store is not None:
            # Keep the extraction + serialization eval on the per-engine
            # stream, mirroring _eval_snapshot_cache on the in-memory path
            # below. save() slices the live cache state and mx.eval's it on
            # this (owner) thread; unwrapped, those ops bind to gpu,0 and
            # split the prefill graph across streams (#2330 hardening).
            with mx.stream(self._stream):
                saved = self._boundary_snapshot_store.save(
                    request_id,
                    token_count,
                    snapshot_cache,
                    self._extract_snapshot_cache_states,
                    block_size=snapshot_block_size,
                )
            if saved:
                self._boundary_cache_snapshots[request_id][token_count] = None
                storage = "ssd"
            else:
                self._boundary_snapshot_diagnostics.record(
                    "ssd_fallback",
                    reason="ssd_save_failed",
                    request_id=request_id,
                    token_count=token_count,
                    block_size=block_size,
                    source=source,
                    storage="memory",
                )
                self._boundary_cache_snapshots[request_id][token_count] = (
                    _compact_boundary_snapshot_value(
                        self._prefill_snapshot_value(snapshot_cache),
                        token_count,
                        snapshot_block_size,
                        self._stream,
                    )
                )
                storage = "memory"
        else:
            self._boundary_cache_snapshots[request_id][token_count] = (
                _compact_boundary_snapshot_value(
                    self._prefill_snapshot_value(snapshot_cache),
                    token_count,
                    snapshot_block_size,
                    self._stream,
                )
            )
            storage = "memory"

        self._boundary_snapshot_required = True
        self._enable_mtp_boundary_alignment()
        self._boundary_snapshot_diagnostics.record(
            "capture_success",
            request_id=request_id,
            token_count=token_count,
            block_size=block_size,
            source=source,
            storage=storage,
        )
        logger.debug(
            "Captured %s boundary cache snapshot for %s at %s tokens (%s)",
            source,
            request_id,
            token_count,
            storage,
        )

    _PREFILL_SNAPSHOT_MARKER = "__prefill_extracted__"

    def _prefill_snapshot_value(self, snapshot_cache: list[Any]) -> Any:
        """In-memory snapshot value: pre-extracted states when possible.

        Falls back to the raw cache objects when extraction fails (stub or
        unknown cache classes). The raw fallback cannot alias-corrupt: the
        consumer runs the same extraction and skips the snapshot on the
        same failure, while every extractable cache is decoupled here.
        """
        extracted = self._extract_prefill_snapshot_states(snapshot_cache)
        if extracted is not None:
            return extracted
        self._eval_snapshot_cache(snapshot_cache)
        return snapshot_cache

    def _extract_snapshot_cache_states(
        self, snapshot_cache: list[Any]
    ) -> tuple[list[dict[str, Any]], Any]:
        """Extract snapshot states without independently stored sliceable KV.

        Boundary snapshots exist for non-sliceable state; for mixed
        CacheList layers eligible for per-member block storage the KV
        member is sliced from the live cache at store time and never read
        from the snapshot. Persisting it anyway made every boundary
        snapshot carry the full KV prefix — quadratic in context length
        across a request's snapshots (RAM transients and the boundary
        SSD store). Blank those members to ``()``;
        ``_merge_boundary_with_full_cache`` refills them member-wise when
        a snapshot is promoted to a store source.
        """
        extracted, tokens = self._extract_cache_states(snapshot_cache)
        for index, layer in enumerate(extracted or []):
            if not isinstance(layer, dict):
                continue
            class_name = str(layer.get("class_name") or "")
            if class_name == "DeepseekV41Cache":
                layer["replay_span"] = snapshot_cache[index].replay_span
                continue
            if class_name in _KNOWN_SLICEABLE_CACHE_TYPES or (
                Scheduler._is_kv_cachelist(layer)
            ):
                # Completion supplies a full cache. KV comes from paged
                # blocks; serializing it here duplicates the entire prefix.
                layer["state"] = ()
                continue
            if class_name != "CacheList":
                continue
            state = layer.get("state")
            meta = layer.get("meta_state")
            if not (
                isinstance(state, list)
                and isinstance(meta, (list, tuple))
                and len(meta) >= 1
                and isinstance(meta[0], (list, tuple))
            ):
                continue
            plan = cachelist_pm_member_plan([str(n) for n in meta[0]], state)
            if plan is None:
                continue
            layer["state"] = [
                () if mode == "slice" else sub_state
                for mode, sub_state in zip(plan, state)
            ]
        return extracted, tokens

    def _decode_boundary_snapshot_value(
        self, snapshot_cache: list[Any], token_count: int, block_size: int
    ) -> Any:
        """Materialize a decode snapshot, compacting only PoolingCache layers.

        Decode snapshots returned by ``BatchGenerator.extract_cache`` are
        already independent cache objects. Preserve the established raw-cache
        representation for every other cache type, while pre-extracting the
        PoolingCache case so its cumulative ``pooled`` tensor can be stored as
        a single-block delta.
        """
        # Extract eagerly instead of retaining raw cache objects: a raw
        # CacheList keeps its full KV member alive for every recorded
        # boundary, which reintroduces the quadratic RAM cost in the
        # SSD-store-unavailable fallback (#2551). The extraction path runs
        # the per-member snapshot filter (_extract_snapshot_cache_states),
        # so pm-eligible layers hold only their small non-sliceable state.
        value = self._prefill_snapshot_value(snapshot_cache)
        if not _contains_pooling_cache(snapshot_cache):
            return value

        return _compact_boundary_snapshot_value(
            value,
            token_count,
            block_size,
            self._stream,
        )

    def _extract_prefill_snapshot_states(
        self, snapshot_cache: list[Any]
    ) -> tuple[str, list[dict[str, Any]]] | None:
        """Extract-and-eval boundary states captured mid-prefill.

        The prefill path snapshots the request's LIVE per-layer cache
        objects (the request has no BatchGenerator uid yet, so there is no
        ``extract_cache`` copy to take). Storing those objects aliases
        every boundary to the prefill's final state — KVCache mutates its
        preallocated buffer in place, so a later ``.state`` read returns
        the newest content for every recorded boundary. Extract the state
        eagerly on the capturing thread instead, and evaluate the leaves
        so the async store-cache worker never re-dispatches a lazy op to
        this thread's stream (#1568). Consumers accept the resulting
        pre-extracted marker alongside raw decode-path snapshots (those
        are already decoupled copies from ``extract_cache``).
        """
        def _copy_containers(value: Any) -> Any:
            # ArraysCache.state returns its live slot LIST (not a copy);
            # the model rebinds slots in place, so container structure
            # must be copied at the boundary. The arrays themselves are
            # safe to share: slot updates rebind, and buffer setitem
            # copies on write once a second reference exists.
            if isinstance(value, list):
                return [_copy_containers(v) for v in value]
            if isinstance(value, tuple):
                return tuple(_copy_containers(v) for v in value)
            return value

        try:
            stream = getattr(self, "_stream", None) or mx.default_stream(
                mx.default_device()
            )
            with mx.stream(stream):
                extracted, _ = self._extract_snapshot_cache_states(snapshot_cache)
                if not extracted:
                    return None
                for layer_cache, layer_state in zip(snapshot_cache, extracted):
                    snapshot_state = getattr(layer_cache, "snapshot_state", None)
                    layer_state["state"] = (
                        snapshot_state()
                        if snapshot_state
                        else _copy_containers(layer_state.get("state"))
                    )
                    layer_state["meta_state"] = _copy_containers(
                        layer_state.get("meta_state")
                    )
                # Walk with an explicit stack rather than a recursive nested
                # function. A recursive closure holds itself through its own
                # cell, so the closure — and everything else it captured —
                # becomes cyclic garbage that only the generational collector
                # can reclaim. The captured leaf list names every array in the
                # boundary state, and mx.array is tiny on the Python heap while
                # backing GBs of Metal memory, so the collector has no reason to
                # run and the whole chain stays resident. Caches that grow in
                # place (KVCache) hide this because the stranded references
                # alias the live buffers; caches that reallocate on growth
                # (TurboQuant) strand a full extra chain per snapshot — measured
                # at 0.74 GiB per turn on a 32k Qwen3.8-27B conversation.
                leaves: list[Any] = []
                pending: list[Any] = [
                    layer_state.get("state") for layer_state in extracted
                ]
                while pending:
                    value = pending.pop()
                    if isinstance(value, mx.array):
                        leaves.append(value)
                    elif isinstance(value, (list, tuple)):
                        pending.extend(value)
                    elif isinstance(value, dict):
                        pending.extend(value.values())
                if leaves:
                    mx.eval(leaves)
            return (self._PREFILL_SNAPSHOT_MARKER, extracted)
        except Exception as e:
            if is_command_buffer_error(e):
                raise
            logger.debug("Failed to extract prefill boundary snapshot: %s", e)
            return None

    def _detect_boundary_snapshot_need(self) -> bool:
        """
        Determine whether boundary snapshots are needed for the current model.

        Evaluated lazily by inspecting model.make_cache() output instead of
        the active batch (which no longer exists in the new API).
        """
        if self._boundary_snapshot_required is not None:
            return self._boundary_snapshot_required

        if not hasattr(self.model, "make_cache"):
            self._boundary_snapshot_required = False
            return False

        try:
            cache_list = self.model.make_cache()
        except Exception:
            self._boundary_snapshot_required = False
            return False

        if not cache_list:
            self._boundary_snapshot_required = False
            return False

        try:
            self._boundary_snapshot_required = any(
                self._cache_tree_has_stateful_non_sliceable(layer_cache)
                for layer_cache in cache_list
            )
        except TypeError:
            # make_cache() returned something non-iterable (stub models in
            # tests); treat as not snapshot-needing.
            self._boundary_snapshot_required = False
            return False

        if self._boundary_snapshot_required:
            logger.info(
                "Enabled boundary cache snapshots for stateful non-sliceable "
                "cache layers"
            )
            # Ask the speculative (MTP) decode path to land its commits on
            # block boundaries: its emit queue otherwise leaves the cache a
            # few tokens ahead of the emitted count when a boundary token
            # surfaces, which forces the consistency guard in
            # _extract_boundary_snapshot to skip most captures.
            self._enable_mtp_boundary_alignment()
        else:
            logger.debug(
                "Boundary cache snapshots disabled (no stateful non-sliceable "
                "cache layers detected)"
            )

        return self._boundary_snapshot_required

    def _enable_mtp_boundary_alignment(self) -> None:
        """Tell MTP decode to expose exact cache state at paged boundaries."""
        block = int(self.config.paged_cache_block_size or 0)
        if block <= 0:
            return
        try:
            self.model._omlx_mtp_commit_align = block
        except Exception:
            pass

    def _extract_boundary_snapshot(
        self,
        uid: int,
        expected_tokens: int | None = None,
        request_id: str | None = None,
    ) -> list[Any] | None:
        """Extract a per-request prompt cache snapshot via extract_cache().

        Uses BatchGenerator.extract_cache() which returns
        Dict[uid, (cache_list, tokens_list)].

        ``expected_tokens`` guards positional consistency: a snapshot labeled
        "state at N tokens" must be extracted while the cache holds exactly N
        forwarded tokens. The standard decode step always satisfies this at
        emit time, but speculative (MTP) decode advances the cache in bursts
        and emits from a queue, so the cache can be a few tokens ahead of —
        or one behind — the emitted count when the boundary token surfaces.
        A skewed snapshot would pair block-aligned KV with recurrent (SSM)
        state from a different position and corrupt later prefix-cache hits
        on hybrid models; skipping the capture merely costs a reuse
        opportunity.
        """
        block_size = self.config.paged_cache_block_size

        def record_skip(reason: str) -> None:
            self._boundary_snapshot_diagnostics.record(
                "capture_skipped",
                reason=reason,
                request_id=request_id,
                token_count=expected_tokens,
                block_size=block_size,
                source="decode",
            )

        if self.batch_generator is None:
            record_skip("batch_generator_unavailable")
            return None

        try:
            # Synchronize pending engine stream operations before
            # accessing batch cache tensors.
            with self._phase_timer("boundary_capture_sync"):
                _safe_sync_stream(self._stream)
            with self._phase_timer("boundary_capture_extract"):
                with mx.stream(self._stream):
                    result = self.batch_generator.extract_cache([uid])
                    if uid not in result:
                        record_skip("uid_not_found")
                        return None
                    cache_list, _tokens = result[uid]
                    if expected_tokens is not None:
                        # Walk into CacheList wrappers: DeepSeek-V4/GLM layer
                        # caches carry their token offset on a sub-cache, and
                        # checking only the wrapper would silently pass a
                        # skewed capture through.
                        for c in cache_list:
                            offset = _first_leaf_cache_offset(c)
                            if offset is None:
                                continue
                            if offset != expected_tokens:
                                logger.debug(
                                    "Skipping boundary snapshot for uid=%s: "
                                    "cache offset %d != boundary %d "
                                    "(speculative decode skew)",
                                    uid,
                                    offset,
                                    expected_tokens,
                                )
                                record_skip("cache_offset_mismatch")
                                return None
                            break
                    # Only extract non-sliceable layers to avoid costly
                    # deep-copy accumulation (same rationale as prefill path).
                    snapshot = [
                        (
                            c
                            if type(c).__name__ not in _KNOWN_SLICEABLE_CACHE_TYPES
                            else None
                        )
                        for c in cache_list
                    ]
                    if not snapshot:
                        record_skip("empty_snapshot")
                        return None
                    return snapshot
        except Exception as e:
            if is_command_buffer_error(e):
                raise
            logger.debug(
                f"Failed to extract boundary cache snapshot for uid={uid}: {e}"
            )
            record_skip("extract_error")
            return None

    def _maybe_capture_boundary_snapshot(self, request: Request, uid: int) -> None:
        """Capture cache snapshot exactly at block boundaries for safe reuse."""
        if self._model_has_unreconstructible_cache():
            return

        if getattr(request, "skip_cache_store", False):
            return

        if self.block_aware_cache is None:
            return

        block_size = self.config.paged_cache_block_size
        if block_size <= 0:
            return

        total_tokens = request.num_tokens
        if total_tokens <= 0 or total_tokens % block_size != 0:
            return

        if not self._detect_boundary_snapshot_need():
            return

        self._boundary_snapshot_diagnostics.record(
            "capture_attempt",
            request_id=request.request_id,
            token_count=total_tokens,
            block_size=block_size,
            source="decode",
        )
        snapshot_cache = self._extract_boundary_snapshot(
            uid,
            expected_tokens=total_tokens,
            request_id=request.request_id,
        )
        if not snapshot_cache:
            return

        if request.request_id not in self._boundary_cache_snapshots:
            self._boundary_cache_snapshots[request.request_id] = {}

        snapshot_block_size = self._boundary_snapshot_block_size(request, total_tokens)

        # Offload to SSD with in-memory fallback.
        if self._boundary_snapshot_store is not None:
            with self._phase_timer("boundary_snapshot_save"):
                saved = self._boundary_snapshot_store.save(
                    request.request_id,
                    total_tokens,
                    snapshot_cache,
                    self._extract_snapshot_cache_states,
                    block_size=snapshot_block_size,
                )
            if saved:
                self._boundary_cache_snapshots[request.request_id][total_tokens] = None
                storage = "ssd"
            else:
                self._boundary_snapshot_diagnostics.record(
                    "ssd_fallback",
                    reason="ssd_save_failed",
                    request_id=request.request_id,
                    token_count=total_tokens,
                    block_size=block_size,
                    source="decode",
                    storage="memory",
                )
                # In-memory fallback: the store-cache worker slices this snapshot
                # off-thread (via _BoundarySnapshotProvider -> _extract_cache_states).
                # MLX streams are thread-local, so force the leaves concrete now on
                # the capturing thread; otherwise the worker re-dispatches a lazy op
                # to this thread's stream index -> "no Stream(gpu, N)" -> SIGABRT.
                # Mirrors _on_prefill_boundary_snapshot's in-memory fallback.
                self._boundary_cache_snapshots[request.request_id][total_tokens] = (
                    self._decode_boundary_snapshot_value(
                        snapshot_cache, total_tokens, snapshot_block_size
                    )
                )
                storage = "memory"
        else:
            self._boundary_cache_snapshots[request.request_id][total_tokens] = (
                self._decode_boundary_snapshot_value(
                    snapshot_cache, total_tokens, snapshot_block_size
                )
            )
            storage = "memory"

        self._boundary_snapshot_diagnostics.record(
            "capture_success",
            request_id=request.request_id,
            token_count=total_tokens,
            block_size=block_size,
            source="decode",
            storage=storage,
        )
        logger.debug(
            f"Captured boundary cache snapshot for {request.request_id} at "
            f"{total_tokens} tokens ({storage})"
        )

    def _get_boundary_store_override(
        self,
        request_id: str,
        full_token_sequence: list[int],
        stop_at_generation_prompt: bool = True,
        system_tail: bool = False,
    ) -> (
        tuple[
            list[int],
            list[dict[str, Any]],
            Optional["ModelCacheConfig"],
            dict[int, list[dict[str, Any]]],
        ]
        | None
    ):
        """
        Return boundary-aligned cache payload when final request ends on partial block.

        A shared tail (system prefix or branch point) is a terminal only with
        ``system_tail``; it carries no intermediate snapshots because its store
        reuses the cached full blocks.

        Returns:
            Tuple of (truncated_tokens, extracted_cache, model_cache_config,
            intermediate_snapshots) where intermediate_snapshots maps
            token_count -> extracted cache states for per-block storage.
        """
        total_tokens = len(full_token_sequence)
        block_size = self.config.paged_cache_block_size
        self._boundary_snapshot_diagnostics.record(
            "override_attempt",
            request_id=request_id,
            token_count=total_tokens,
            block_size=block_size,
        )

        def miss(reason: str, available_boundaries: int = 0) -> None:
            self._boundary_snapshot_diagnostics.record(
                "override_miss",
                reason=reason,
                request_id=request_id,
                token_count=total_tokens,
                block_size=block_size,
                available_boundaries=available_boundaries,
            )

        snapshots = self._boundary_cache_snapshots.get(request_id)
        if not snapshots:
            miss("no_snapshots")
            return None

        if block_size <= 0:
            miss("invalid_block_size", len(snapshots))
            return None

        request = self.requests.get(request_id)
        marker = getattr(request, "generation_prompt_start", 0) or 0
        terminal = select_boundary_terminal(
            snapshots,
            total_tokens,
            block_size,
            stop_at=(
                marker
                if stop_at_generation_prompt
                and not getattr(request, "generation_prompt_persists", False)
                else 0
            ),
            shared_ends={
                getattr(request, "system_prefix_end", 0) or 0,
                getattr(request, "junction_end", 0) or 0,
            },
            system_tail=system_tail,
        )
        if terminal is None:
            miss("no_aligned_snapshots", len(snapshots))
            return None
        latest_tc, tail_terminal, valid_counts = terminal

        # Load latest snapshot — may be on SSD (None marker) or in memory.
        #
        # In-memory snapshots are raw mlx-lm cache objects. They must be
        # converted to the extracted dict format here on the engine MLX thread.
        # The async store-cache worker does not own the generation stream; if it
        # touches raw Rotating/Arrays cache state, MLX can abort with
        # "There is no Stream(gpu, X) in current thread" (#1568).
        latest_snapshot = snapshots[latest_tc]
        if latest_snapshot is None and self._boundary_snapshot_store is not None:
            # Offloaded to SSD — load back.
            extracted_cache = self._boundary_snapshot_store.load(request_id, latest_tc)
            if not extracted_cache:
                miss("ssd_load_failed", len(valid_counts))
                return None
            # Build model_cache_config from the main request cache config
            # since the SSD snapshot doesn't carry it.
            model_cache_config = getattr(
                self.requests.get(request_id), "_model_cache_config", None
            )
        elif latest_snapshot is not None:
            if (
                isinstance(latest_snapshot, tuple)
                and len(latest_snapshot) == 2
                and latest_snapshot[0] == self._PREFILL_SNAPSHOT_MARKER
            ):
                # Pre-extracted prefill snapshot (states were captured and
                # evaluated at the boundary; the live caches have moved on).
                extracted_cache = latest_snapshot[1]
                model_cache_config = getattr(
                    self.requests.get(request_id), "_model_cache_config", None
                )
            else:
                extracted_cache, model_cache_config = self._extract_cache_states(
                    latest_snapshot
                )
            if not extracted_cache:
                miss("snapshot_extract_failed", len(valid_counts))
                return None
        else:
            miss("snapshot_value_unavailable", len(valid_counts))
            return None

        # Build provider for intermediate snapshots. SSD-backed snapshots remain
        # lazy-loaded, but in-memory snapshots are extracted eagerly on this
        # engine thread before the provider is handed to the async worker.
        intermediate_tcs = (
            [] if system_tail else [tc for tc in valid_counts if tc != latest_tc]
        )
        provider_tcs: list[int] = []
        extracted_in_memory: dict[int, list[dict[str, Any]]] = {}
        for tc in intermediate_tcs:
            snap = snapshots.get(tc)
            if snap is None:
                if self._boundary_snapshot_store is not None:
                    provider_tcs.append(tc)
                continue

            if (
                isinstance(snap, tuple)
                and len(snap) == 2
                and snap[0] == self._PREFILL_SNAPSHOT_MARKER
            ):
                extracted_in_memory[tc] = snap[1]
                provider_tcs.append(tc)
                continue

            extracted_snapshot, _ = self._extract_snapshot_cache_states(snap)
            if extracted_snapshot:
                extracted_in_memory[tc] = extracted_snapshot
                provider_tcs.append(tc)

        # A completion tail deeper than the generation prompt keeps the prompt
        # tail too: a next turn that strips reasoning still resumes at the
        # marker instead of walking back to the block grid.
        extra_tail_tc = None
        extra_tail_snapshot = None
        if (
            0 < marker < latest_tc
            and marker % block_size
            and marker in snapshots
        ):
            snap = snapshots[marker]
            if snap is None:
                if self._boundary_snapshot_store is not None:
                    extra_tail_tc = marker
            elif (
                isinstance(snap, tuple)
                and len(snap) == 2
                and snap[0] == self._PREFILL_SNAPSHOT_MARKER
            ):
                extra_tail_tc = marker
                extra_tail_snapshot = snap[1]
            else:
                extracted_tail, _ = self._extract_snapshot_cache_states(snap)
                if extracted_tail:
                    extra_tail_tc = marker
                    extra_tail_snapshot = extracted_tail

        intermediate_snapshots = _BoundarySnapshotProvider(
            store=self._boundary_snapshot_store,
            request_id=request_id,
            valid_tcs=provider_tcs,
            in_memory_snapshots=extracted_in_memory,
            paged_ssd_manager=self.paged_ssd_cache_manager,
            tail_terminal_token_count=latest_tc if tail_terminal else None,
            extra_tail_token_count=extra_tail_tc,
            extra_tail_snapshot=extra_tail_snapshot,
        )

        token_sequence = (
            full_token_sequence[:latest_tc]
            if latest_tc < total_tokens
            else full_token_sequence
        )

        self._boundary_snapshot_diagnostics.record(
            "override_hit",
            request_id=request_id,
            token_count=latest_tc,
            block_size=block_size,
            available_boundaries=len(valid_counts),
        )
        return (
            token_sequence,
            extracted_cache,
            model_cache_config,
            intermediate_snapshots,
        )

    @staticmethod
    def _merge_boundary_with_full_cache(
        boundary_cache: list[dict[str, Any]],
        full_cache: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Fill placeholder layers in boundary cache from full extracted cache.

        Boundary snapshots skip sliceable (KVCache) layers to save memory,
        leaving them as ``{'state': (), ...}`` placeholders.  For block
        storage the KV tensors are needed, so we copy them from the full
        extracted cache (which contains the complete sequence).
        """
        if not full_cache or len(boundary_cache) != len(full_cache):
            return boundary_cache

        merged = []
        for bc, fc in zip(boundary_cache, full_cache):
            state = bc.get("state", ())
            # Placeholder layers have state == () (empty tuple).
            if isinstance(state, tuple) and len(state) == 0:
                # Take full cache layer instead.
                merged.append(fc)
                continue
            # Member-filtered CacheList snapshots
            # (_extract_snapshot_cache_states) blank sliceable members to
            # ``()``. Refill those member-wise from the full extracted
            # layer so the store path sees real KV tensors to slice; the
            # snapshot's non-sliceable members stay authoritative.
            full_state = fc.get("state") if isinstance(fc, dict) else None
            if (
                isinstance(state, list)
                and isinstance(full_state, list)
                and len(state) == len(full_state)
                and any(
                    isinstance(s, (list, tuple)) and len(s) == 0 for s in state
                )
            ):
                refilled = dict(bc)
                refilled["state"] = [
                    (
                        full_sub
                        if isinstance(sub, (list, tuple)) and len(sub) == 0
                        else sub
                    )
                    for sub, full_sub in zip(state, full_state)
                ]
                merged.append(refilled)
            else:
                merged.append(bc)
        return merged

    @staticmethod
    def _is_empty_boundary_placeholder(layer_state: Any) -> bool:
        if not isinstance(layer_state, dict):
            return False
        state = layer_state.get("state", ())
        return isinstance(state, tuple) and len(state) == 0

    @staticmethod
    def _has_blanked_cachelist_members(layer_state: Any) -> bool:
        """True for a member-filtered CacheList layer (some sub states ``()``).

        ``_extract_snapshot_cache_states`` blanks the sliceable members of
        pm-eligible CacheList layers; such a layer is not a whole-layer
        placeholder (``state`` is a list), so ``_is_empty_boundary_placeholder``
        does not see it.
        """
        if not isinstance(layer_state, dict):
            return False
        state = layer_state.get("state")
        if not isinstance(state, list):
            return False
        return any(
            isinstance(sub, (list, tuple)) and len(sub) == 0 for sub in state
        )

    @staticmethod
    def _refill_blanked_cachelist_members(
        boundary_cache: list[dict[str, Any]],
        live_cache: list[dict[str, Any]],
    ) -> list[dict[str, Any]] | None:
        """Refill member-blanked CacheList layers from the live extracted cache.

        A store source assembled from a member-filtered snapshot needs its
        blanked sliceable subs refilled before storing — the store path
        slices KV positionally, so the longer live sequence is a valid
        source. Only member-blanked CacheList layers are touched;
        whole-layer placeholders keep going through
        ``_fill_boundary_placeholders_from_live_cache`` and its
        sliceable-proof guard. Returns None when the live cache cannot
        supply a blanked member, so the caller skips the store instead of
        persisting a partial composite.
        """
        if len(boundary_cache) != len(live_cache):
            return None
        merged: list[dict[str, Any]] = []
        for boundary_layer, live_layer in zip(boundary_cache, live_cache):
            if not Scheduler._has_blanked_cachelist_members(boundary_layer):
                merged.append(boundary_layer)
                continue
            state = boundary_layer.get("state")
            live_state = (
                live_layer.get("state") if isinstance(live_layer, dict) else None
            )
            if not isinstance(live_state, list) or len(live_state) != len(state):
                return None
            refilled = dict(boundary_layer)
            refilled["state"] = [
                (
                    live_sub
                    if isinstance(sub, (list, tuple)) and len(sub) == 0
                    else sub
                )
                for sub, live_sub in zip(state, live_state)
            ]
            if Scheduler._has_blanked_cachelist_members(refilled):
                return None
            merged.append(refilled)
        return merged

    @staticmethod
    def _extracted_layer_type_name(layer_state: dict[str, Any]) -> str:
        class_name = str(layer_state.get("class_name") or "")
        if class_name:
            return class_name
        return str(layer_state.get("cache_type") or "")

    @staticmethod
    def _is_kv_cachelist(layer_state: dict[str, Any]) -> bool:
        if layer_state.get("class_name") != "CacheList":
            return False
        meta = layer_state.get("meta_state")
        names = meta[0] if isinstance(meta, (list, tuple)) and meta else None
        return (
            isinstance(names, (list, tuple))
            and bool(names)
            and all(name in ("KVCache", "BatchKVCache") for name in names)
        )

    @staticmethod
    def _is_sliceable_extracted_layer(layer_state: dict[str, Any]) -> bool:
        type_name = Scheduler._extracted_layer_type_name(layer_state)
        if type_name in _KNOWN_SLICEABLE_CACHE_TYPES:
            return True
        if Scheduler._is_kv_cachelist(layer_state):
            return True

        if HAS_CACHE_TYPE_HANDLERS and CacheTypeRegistry is not None and type_name:
            try:
                if type_name not in CacheTypeRegistry.list_known_class_names():
                    return False
                handler = CacheTypeRegistry.get_handler_by_class_name(type_name)
                return bool(handler.supports_block_slicing)
            except Exception:
                return False

        return False

    def _fill_boundary_placeholders_from_live_cache(
        self,
        boundary_cache: list[dict[str, Any]],
        live_cache: list[dict[str, Any]],
    ) -> list[dict[str, Any]] | None:
        """Fill boundary placeholders only with proven sliceable live layers."""
        if (
            not boundary_cache
            or not live_cache
            or len(boundary_cache) != len(live_cache)
        ):
            return None

        merged: list[dict[str, Any]] = []
        for layer_idx, (boundary_layer, live_layer) in enumerate(
            zip(boundary_cache, live_cache)
        ):
            if not self._is_empty_boundary_placeholder(boundary_layer):
                merged.append(boundary_layer)
                continue

            if not isinstance(
                live_layer, dict
            ) or not self._is_sliceable_extracted_layer(live_layer):
                logger.debug(
                    "Cannot fill boundary placeholder for layer %s from non-sliceable "
                    "live cache type %s",
                    layer_idx,
                    (
                        self._extracted_layer_type_name(live_layer)
                        if isinstance(live_layer, dict)
                        else type(live_layer).__name__
                    ),
                )
                return None

            merged.append(live_layer)

        if any(self._is_empty_boundary_placeholder(layer) for layer in merged):
            return None
        return merged

    def _extract_live_request_cache_for_store(
        self,
        request_id: str,
        uid: int,
        expected_tokens: list[int],
    ) -> tuple[list[dict[str, Any]], Optional["ModelCacheConfig"]] | None:
        """Extract live cache only when its token prefix matches exactly."""
        if self.batch_generator is None or uid is None or uid < 0:
            return None

        try:
            _safe_sync_stream(self._stream)
            with mx.stream(self._stream):
                result = self.batch_generator.extract_cache([uid])
            if uid not in result:
                logger.debug(
                    "Cannot extract live cache for %s: uid %s not present",
                    request_id,
                    uid,
                )
                return None

            live_cache, live_tokens = result[uid]
            live_tokens_list = list(live_tokens) if live_tokens is not None else []
            if len(live_tokens_list) < len(expected_tokens) or (
                live_tokens_list[: len(expected_tokens)] != expected_tokens
            ):
                logger.debug(
                    "Skipping parser-stop cache store for %s: live cache tokens do "
                    "not match prompt boundary prefix (%s/%s tokens)",
                    request_id,
                    min(len(live_tokens_list), len(expected_tokens)),
                    len(expected_tokens),
                )
                return None

            extracted_cache, model_cache_config = self._extract_cache_states(live_cache)
            if not extracted_cache:
                return None
            return extracted_cache, model_cache_config
        except Exception as e:
            if is_command_buffer_error(e):
                raise
            logger.debug(
                "Failed to extract live cache for parser-stop cache store %s: %s",
                request_id,
                e,
            )
            return None

    def _completion_tail_marker(self, request: "Request") -> int:
        """Generation-prompt marker when a completion tail past it is cacheable."""
        marker = getattr(request, "generation_prompt_start", 0) or 0
        if (
            marker <= 0
            or not getattr(request, "generation_prompt_persists", False)
            or not _output_tokens_cacheable(request)
            or self.config.paged_cache_block_size <= 0
            or not self._detect_boundary_snapshot_need()
        ):
            return 0
        return marker

    def _capture_completion_tail(self, request: "Request", cache: list[Any]) -> None:
        """Snapshot the decode cache at its own offset when that extends past the marker.

        Speculative decode can leave the cache a token below the emitted
        sequence, and a parser stop can leave it at or past the scheduler's
        stop; the cache offset is the deepest prefix the next turn shares.
        """
        marker = self._completion_tail_marker(request)
        if marker <= 0:
            return
        offsets = [
            offset
            for layer in cache
            if (offset := _first_leaf_cache_offset(layer)) is not None
        ]
        if not offsets or any(offset != offsets[0] for offset in offsets):
            return
        token_count = offsets[0]
        folded = _request_count(request, "requeued_output_tokens")
        sequence_len = len(request.prompt_token_ids) + len(
            request.output_token_ids[folded:]
        )
        if (
            token_count <= marker
            or token_count > sequence_len
            or token_count < self._minimum_prefill_prefix(request)
        ):
            return
        existing = self._boundary_cache_snapshots.get(request.request_id)
        if existing and max(existing) >= token_count:
            return
        snapshot = [
            c if type(c).__name__ not in _KNOWN_SLICEABLE_CACHE_TYPES else None
            for c in cache
        ]
        aligned = token_count % self.config.paged_cache_block_size == 0
        self._on_prefill_boundary_snapshot(
            request.request_id,
            snapshot,
            token_count,
            source="completion" if aligned else _COMPLETION_TAIL_SOURCE,
            snapshot_block_size=self._boundary_snapshot_block_size(
                request, token_count
            ),
        )

    def _extract_live_decode_cache(self, request_id: str, uid: int) -> list[Any] | None:
        """Extract a decoding row's cache for a completion tail snapshot."""
        if self.batch_generator is None or uid is None or uid < 0:
            return None
        try:
            _safe_sync_stream(self._stream)
            with mx.stream(self._stream):
                result = self.batch_generator.extract_cache([uid])
        except Exception as e:
            if is_command_buffer_error(e):
                raise
            logger.debug(
                "Failed to extract live cache for completion tail %s: %s",
                request_id,
                e,
            )
            return None
        entry = result.get(uid) if result else None
        if not entry or not isinstance(entry[0], list):
            return None
        return entry[0]

    def _capture_finished_boundary_snapshot(
        self, request: Request, cache: list[Any]
    ) -> None:
        """Preserve a verified terminal boundary after the generator drops its UID.

        An aligned end is captured as a boundary; any other end can still be a
        completion tail past the generation prompt. A prefill tail below the
        end blocks neither.
        """
        if getattr(request, "skip_cache_store", False):
            return
        token_count = (
            request.num_tokens
            if _output_tokens_cacheable(request)
            else len(request.prompt_token_ids)
        )
        block_size = self.config.paged_cache_block_size
        if (
            block_size <= 0
            or token_count <= 0
            or not self._detect_boundary_snapshot_need()
        ):
            return
        existing = self._boundary_cache_snapshots.get(request.request_id)
        if existing and max(existing) >= token_count:
            return

        # Composite caches use their leading token-position leaf; later
        # members may count pooled windows instead. Unknown positions cannot
        # establish that recurrent state matches the emitted token sequence.
        offsets = [
            offset
            for layer in cache
            if (offset := _first_leaf_cache_offset(layer)) is not None
        ]
        if (
            not offsets
            or any(offset != token_count for offset in offsets)
            or token_count % block_size
        ):
            self._capture_completion_tail(request, cache)
            return
        self._on_prefill_boundary_snapshot(
            request.request_id,
            cache,
            token_count,
            source="completion",
            snapshot_block_size=self._boundary_snapshot_block_size(request, token_count),
        )

    def _prepare_prompt_boundary_cache_store(
        self,
        request_id: str,
        request: Request,
        uid: int,
    ) -> (
        tuple[
            list[int],
            list[dict[str, Any]],
            Optional["ModelCacheConfig"],
            Any | None,
        ]
        | None
    ):
        """Prepare a prompt-only cache payload when a scheduler stop skipped it.

        Parser-side stops (for example tool-call end markers) can finish a request
        after a normal streaming token response. That response has no
        ``prompt_cache``, so the usual final-response cache extraction never runs.
        This fallback stores the prompt, plus the output when the next turn
        keeps it (``_output_tokens_cacheable``), up to a block boundary.
        """
        if self.block_aware_cache is None:
            return None
        if request.specprefill_indices is not None:
            return None

        block_size = self.config.paged_cache_block_size
        if block_size <= 0:
            return None

        prompt_tokens = list(request.prompt_token_ids or [])
        folded_output_tokens = _request_count(request, "requeued_output_tokens")
        if _output_tokens_cacheable(request):
            prompt_tokens += list(getattr(request, "output_token_ids", None) or [])[
                folded_output_tokens:
            ]
        elif folded_output_tokens:
            prompt_tokens = prompt_tokens[:-folded_output_tokens]
        if self._completion_tail_marker(request) > 0:
            # The parser stop skipped the generator's terminal response; take
            # the tail from that response's cache or from the live row.
            tail_cache = getattr(request, "_late_prompt_cache", None)
            if tail_cache is None:
                tail_cache = self._extract_live_decode_cache(request_id, uid)
            if tail_cache is not None:
                self._capture_completion_tail(request, tail_cache)
        boundary_override = self._get_boundary_store_override(request_id, prompt_tokens)
        if boundary_override is not None:
            (
                token_sequence,
                boundary_cache,
                boundary_model_config,
                intermediate_snapshots,
            ) = boundary_override

            needs_placeholder_fill = any(
                self._is_empty_boundary_placeholder(layer) for layer in boundary_cache
            )
            # Member-filtered snapshots blank the sliceable subs of
            # pm-eligible CacheList layers to ``()``. Storing them unfilled
            # drops the KV member from the block payload, and the resulting
            # short-payload blocks stay a permanent miss for that prefix
            # through token-hash dedup until restart.
            needs_member_refill = any(
                self._has_blanked_cachelist_members(layer) for layer in boundary_cache
            )
            if (
                needs_placeholder_fill
                or needs_member_refill
                or _request_count(request, "memory_requeues")
            ):
                live_payload = self._extract_live_request_cache_for_store(
                    request_id,
                    uid,
                    token_sequence,
                )
                if live_payload is None:
                    return None
                live_cache, live_model_config = live_payload
                cache_to_store = boundary_cache
                if needs_member_refill:
                    cache_to_store = self._refill_blanked_cachelist_members(
                        cache_to_store,
                        live_cache,
                    )
                    if cache_to_store is None:
                        return None
                if needs_placeholder_fill:
                    cache_to_store = self._fill_boundary_placeholders_from_live_cache(
                        cache_to_store,
                        live_cache,
                    )
                    if cache_to_store is None:
                        return None
                model_cache_config = boundary_model_config or live_model_config
            else:
                cache_to_store = boundary_cache
                model_cache_config = boundary_model_config

            logger.info(
                "Using prompt boundary cache snapshot for %s: storing %s/%s "
                "tokens after scheduler-side stop (%s, %s intermediate snapshots)",
                request_id,
                len(token_sequence),
                len(prompt_tokens),
                "prompt + output" if _output_tokens_cacheable(request) else "prompt only",
                len(intermediate_snapshots) if intermediate_snapshots else 0,
            )
            return (
                token_sequence,
                cache_to_store,
                model_cache_config,
                intermediate_snapshots,
            )

        # Pure sliceable cache models do not need boundary snapshots. For models
        # that do need snapshots, a missing snapshot means the non-sliceable state
        # at this boundary is unavailable, so skip rather than storing an unsafe
        # live decode tail.
        if self._detect_boundary_snapshot_need():
            return None

        boundary_len = (len(prompt_tokens) // block_size) * block_size
        if boundary_len <= 0:
            return None

        token_sequence = prompt_tokens[:boundary_len]
        live_payload = self._extract_live_request_cache_for_store(
            request_id,
            uid,
            token_sequence,
        )
        if live_payload is None:
            return None

        live_cache, live_model_config = live_payload
        if not all(self._is_sliceable_extracted_layer(layer) for layer in live_cache):
            logger.debug(
                "Skipping parser-stop cache store for %s: live cache has "
                "non-sliceable layers but no boundary snapshot",
                request_id,
            )
            return None

        logger.info(
            "Using live prompt cache for %s: storing %s/%s prompt tokens after "
            "scheduler-side stop (skipping output tokens)",
            request_id,
            len(token_sequence),
            len(prompt_tokens),
        )
        return token_sequence, live_cache, live_model_config, None

    def _validate_cache(self, cache: Any) -> bool:
        """
        Validate that a cache object is usable.

        This prevents NoneType errors when mlx-lm's BatchKVCache
        contains invalid/stale references.

        Args:
            cache: The cache object to validate

        Returns:
            True if cache is valid and usable
        """
        if cache is None:
            return False

        # Check if it's a list of cache layers
        if isinstance(cache, list):
            if len(cache) == 0:
                return False

            # Variable-state caches must keep the arity declared by the live
            # model. Older model implementations can persist an ArraysCache
            # with fewer (or zero) slots under the same class name; accepting
            # it reaches the model with missing recurrent state and either
            # crashes or silently corrupts a cached continuation.
            try:
                expected_cache = make_prompt_cache(self.model)
            except Exception:
                expected_cache = None
            if isinstance(expected_cache, (list, tuple)) and len(
                expected_cache
            ) == len(cache):
                arrays_names = {"ArraysCache", "SizedArraysCache"}
                for layer_cache, expected_layer in zip(cache, expected_cache):
                    if (
                        type(expected_layer).__name__ == "ArraysCache"
                        and type(layer_cache).__name__ in arrays_names
                        and len(getattr(layer_cache, "cache", ()))
                        != len(getattr(expected_layer, "cache", ()))
                    ):
                        return False

            # Check each layer
            for layer_cache in cache:
                if layer_cache is None:
                    return False
                # Check if layer has expected structure
                # RotatingKVCache may have keys=None (legacy) or zero-length
                # keys (hybrid window padding). Both are valid empty states
                # that will be filled during padding reprocessing.
                if hasattr(layer_cache, "keys") and layer_cache.keys is None:
                    if hasattr(layer_cache, "max_size"):
                        continue  # Valid empty RotatingKVCache (keys=None)
                    return False
                if hasattr(layer_cache, "values") and layer_cache.values is None:
                    if hasattr(layer_cache, "max_size"):
                        continue  # Valid empty RotatingKVCache (values=None)
                    return False

        # Check BatchKVCache structure
        if hasattr(cache, "caches"):
            if cache.caches is None:
                return False
            for c in cache.caches:
                if c is None:
                    return False

        return True

    def _normalize_rotating_snapshot_state(
        self,
        layer_cache: Any,
        state: tuple[Any, Any],
        meta_state: Any,
        layer_idx: int | None = None,
    ) -> tuple[tuple[Any, Any], tuple[str, str, str, str]]:
        """
        Normalize RotatingKVCache state into merge-safe canonical form.

        Boundary snapshots captured mid-prefill can expose oversized rotating
        buffers (e.g., max_size + chunk_size - 1). Those states are valid for
        in-flight prefill but break BatchRotatingKVCache.merge() after SSD
        restore because merge expects per-request rotating buffers capped to
        max_size. This method canonicalizes to the latest max_size tokens.
        """
        if not isinstance(state, (list, tuple)) or len(state) < 2:
            return state, (
                tuple(meta_state) if isinstance(meta_state, (list, tuple)) else ()
            )

        keys = state[0]
        values = state[1]
        if keys is None or values is None or not hasattr(keys, "shape"):
            return state, (
                tuple(meta_state) if isinstance(meta_state, (list, tuple)) else ()
            )

        try:
            keep = (
                int(meta_state[0])
                if meta_state and len(meta_state) >= 1
                else int(getattr(layer_cache, "keep", 0))
            )
            max_size = (
                int(meta_state[1])
                if meta_state and len(meta_state) >= 2
                else int(getattr(layer_cache, "max_size", keys.shape[2]))
            )
            offset = (
                int(meta_state[2])
                if meta_state and len(meta_state) >= 3
                else int(getattr(layer_cache, "offset", keys.shape[2]))
            )
            idx = (
                int(meta_state[3])
                if meta_state and len(meta_state) >= 4
                else int(getattr(layer_cache, "_idx", keys.shape[2]))
            )
        except Exception:
            return state, (
                tuple(meta_state) if isinstance(meta_state, (list, tuple)) else ()
            )

        ordered_keys = keys
        ordered_values = values
        temporal_order = getattr(layer_cache, "_temporal_order", None)
        if callable(temporal_order):
            try:
                ordered_keys = temporal_order(keys)
                ordered_values = temporal_order(values)
            except Exception:
                ordered_keys = keys
                ordered_values = values

        original_len = int(ordered_keys.shape[2]) if len(ordered_keys.shape) >= 3 else 0
        normalized_keys = ordered_keys
        normalized_values = ordered_values

        if max_size > 0 and original_len > max_size:
            if keep > 0 and keep < max_size:
                tail_len = max_size - keep
                normalized_keys = mx.concatenate(
                    [
                        ordered_keys[..., :keep, :],
                        ordered_keys[..., -tail_len:, :],
                    ],
                    axis=2,
                )
                normalized_values = mx.concatenate(
                    [
                        ordered_values[..., :keep, :],
                        ordered_values[..., -tail_len:, :],
                    ],
                    axis=2,
                )
            else:
                normalized_keys = ordered_keys[..., -max_size:, :]
                normalized_values = ordered_values[..., -max_size:, :]

            try:
                normalized_keys = mx.contiguous(normalized_keys)
                normalized_values = mx.contiguous(normalized_values)
            except Exception:
                pass

        normalized_len = (
            int(normalized_keys.shape[2]) if len(normalized_keys.shape) >= 3 else 0
        )
        # Force case 1 of _temporal_order: _idx == keys.shape[2] means the
        # buffer is already in temporal order (which is exactly what the
        # oversized trim above produces — the contiguous tail of the most
        # recent tokens). Anything else lets _temporal_order re-slice the
        # buffer in the rotated branch (case 2), which is wasted work and
        # obscures the merge contract. See cache.py:431-447 for the branches.
        normalized_idx = normalized_len

        normalized_meta = (
            str(keep),
            str(max_size),
            str(offset),
            str(normalized_idx),
        )

        if original_len != normalized_len or idx != normalized_idx:
            layer_tag = f"layer {layer_idx}: " if layer_idx is not None else ""
            logger.debug(
                "%sNormalized RotatingKVCache snapshot: len %s->%s, idx %s->%s, "
                "offset=%s, max_size=%s",
                layer_tag,
                original_len,
                normalized_len,
                idx,
                normalized_idx,
                offset,
                max_size,
            )

        return (normalized_keys, normalized_values), normalized_meta

    def _extract_cache_states(
        self,
        raw_cache: list[Any],
    ) -> tuple[list[dict[str, Any]], Optional["ModelCacheConfig"]]:
        """
        Extract actual tensor state from each layer cache.

        This extracts the real KV data using mlx-lm's cache.state property,
        allowing the data to be stored and reconstructed later even after
        the BatchGenerator is recreated.

        Also creates a ModelCacheConfig with per-layer type information to
        support hybrid cache models (e.g., KVCache + ArraysCache).

        Args:
            raw_cache: List of cache objects from mlx-lm (KVCache, ArraysCache, etc.)

        Returns:
            Tuple of:
            - List of dicts with {state, meta_state, class_name, cache_type}
            - ModelCacheConfig with per-layer type information (or None)
        """
        if not raw_cache:
            return [], None

        # Build ModelCacheConfig for type information.
        # Skip if raw_cache contains None entries (boundary snapshots with
        # sliceable layers replaced by None) — from_cache_list expects real
        # cache objects and would log noisy NoneType warnings.
        model_cache_config = getattr(raw_cache, "cache_config", None)
        has_none_layers = any(c is None for c in raw_cache)
        if (
            HAS_CACHE_TYPE_HANDLERS
            and ModelCacheConfig is not None
            and not has_none_layers
        ):
            try:
                model_cache_config = ModelCacheConfig.from_cache_list(
                    raw_cache,
                    model_name=self.model_name if hasattr(self, "model_name") else "",
                )
            except Exception as e:
                logger.debug(f"Failed to build ModelCacheConfig: {e}")

        extracted = []
        for layer_idx, layer_cache in enumerate(raw_cache):
            # Boundary snapshots may contain None for sliceable layers
            # (KVCache) that were skipped during capture to save memory.
            # Insert a placeholder to preserve layer index alignment.
            if layer_cache is None:
                extracted.append(
                    {
                        "state": (),
                        "meta_state": (),
                        "class_name": "KVCache",
                        "cache_type": "KVCache",
                    }
                )
                continue
            try:
                class_name = type(layer_cache).__name__

                # Determine cache type using registry if available
                cache_type_name = class_name
                handler = None
                if HAS_CACHE_TYPE_HANDLERS and CacheTypeRegistry is not None:
                    try:
                        cache_type = CacheTypeRegistry.detect_cache_type(layer_cache)
                        cache_type_name = cache_type.value
                        handler = CacheTypeRegistry.get_handler(cache_type)
                    except Exception:
                        pass

                # CacheList: composite cache with multiple sub-caches
                if cache_type_name == "CacheList" or class_name == "CacheList":
                    if HAS_CACHE_TYPE_HANDLERS and CacheTypeRegistry is not None:
                        try:
                            handler = CacheTypeRegistry.get_handler_by_class_name(
                                "CacheList"
                            )
                            state_dict = handler.extract_state(layer_cache)
                            sub_states = list(state_dict.get("sub_states", []))
                            sub_class_names = list(
                                state_dict.get("sub_class_names", [])
                            )
                            sub_meta_states = list(
                                state_dict.get("sub_meta_states", [])
                            )

                            sub_caches = getattr(layer_cache, "caches", ())
                            for sub_idx, sub_cache in enumerate(sub_caches):
                                if sub_idx >= len(sub_states):
                                    break

                                sub_class_name = type(sub_cache).__name__
                                if sub_class_name in (
                                    "RotatingKVCache",
                                    "BatchRotatingKVCache",
                                    "PrefillReadyRotatingKVCache",
                                ):
                                    normalized_state, normalized_meta = (
                                        self._normalize_rotating_snapshot_state(
                                            sub_cache,
                                            sub_states[sub_idx],
                                            (
                                                sub_meta_states[sub_idx]
                                                if sub_idx < len(sub_meta_states)
                                                else getattr(
                                                    sub_cache, "meta_state", ()
                                                )
                                            ),
                                            layer_idx=layer_idx,
                                        )
                                    )
                                    sub_states[sub_idx] = normalized_state
                                    if sub_idx < len(sub_meta_states):
                                        sub_meta_states[sub_idx] = normalized_meta

                            extracted.append(
                                {
                                    "state": sub_states,
                                    "meta_state": (
                                        sub_class_names,
                                        sub_meta_states,
                                    ),
                                    # prefix_cache's store path reads this to
                                    # tag __nstate__ markers and to record
                                    # per-sub class names in SSD metadata;
                                    # without it both stay unnamed.
                                    "sub_class_names": sub_class_names,
                                    "class_name": "CacheList",
                                    "cache_type": "CacheList",
                                }
                            )
                        except Exception as e:
                            logger.debug(f"CacheList handler extraction failed: {e}")
                            extracted.append(
                                {
                                    "state": [],
                                    "meta_state": ([], []),
                                    "class_name": "CacheList",
                                    "cache_type": "CacheList",
                                }
                            )
                    else:
                        # Fallback: extract sub-cache state/meta without handlers
                        # MUST append to extracted to prevent layer count mismatch (Issue #1)
                        sub_caches = getattr(layer_cache, "caches", ())
                        sub_states = []
                        sub_class_names = []
                        sub_meta_states = []
                        for sc in sub_caches:
                            sub_states.append(sc.state if hasattr(sc, "state") else ())
                            sub_class_names.append(type(sc).__name__)
                            sub_meta_states.append(getattr(sc, "meta_state", ()))
                        extracted.append(
                            {
                                "state": sub_states,
                                "meta_state": (sub_class_names, sub_meta_states),
                                "sub_class_names": sub_class_names,
                                "class_name": "CacheList",
                                "cache_type": "CacheList",
                            }
                        )
                    continue

                if hasattr(layer_cache, "state"):
                    if handler is not None:
                        state = handler.serialize_state(layer_cache)
                        meta = handler.serialize_meta_state(layer_cache)
                    else:
                        state = layer_cache.state
                        meta = getattr(layer_cache, "meta_state", ())

                    is_rotating_cache = class_name in (
                        "RotatingKVCache",
                        "BatchRotatingKVCache",
                        "PrefillReadyRotatingKVCache",
                        "BufferedRotatingKVCache",
                    )
                    if HAS_CACHE_TYPE_HANDLERS and CacheTypeRegistry is not None:
                        is_rotating_cache = (
                            is_rotating_cache
                            or CacheTypeRegistry.is_rotating_family(class_name)
                        )
                    if is_rotating_cache:
                        state, meta = self._normalize_rotating_snapshot_state(
                            layer_cache,
                            state,
                            meta,
                            layer_idx=layer_idx,
                        )

                    # Preserve the full state tuple regardless of length.
                    # Legacy 2-tuple caches (KVCache, RotatingKVCache, ...)
                    # surface as (keys, values); 3-tuple caches like
                    # PoolingCache surface as (buf_kv, buf_gate, pooled);
                    # 4-tuple caches like BatchKVCache surface with the
                    # extra offset/padding metadata. Downstream
                    # serialization (paged_ssd_cache, boundary_snapshot)
                    # is N-tuple aware after the cache architecture
                    # refactor — see Section 6 of the implementation
                    # plan.
                    if isinstance(state, (list, tuple)) and len(state) >= 1:
                        # Validate non-None for legacy KV-style caches only.
                        # PoolingCache's buf_kv may legitimately be None
                        # (fresh cache before any update), so skip the
                        # null guard for non-KV cache classes.
                        if (
                            class_name in ("KVCache", "RotatingKVCache", "BatchKVCache")
                            or (
                                HAS_CACHE_TYPE_HANDLERS
                                and CacheTypeRegistry is not None
                                and CacheTypeRegistry.is_rotating_family(class_name)
                            )
                        ) and len(state) >= 2:
                            if state[0] is None or state[1] is None:
                                logger.debug(
                                    f"Layer {layer_idx} ({class_name}) has None keys/values, "
                                    f"skipping cache extraction"
                                )
                                return [], None  # Return empty - cache is corrupted

                        extracted.append(
                            {
                                "state": tuple(state),
                                "meta_state": meta,
                                "class_name": class_name,
                                "cache_type": cache_type_name,
                            }
                        )
                    else:
                        # Unexpected state format (e.g. a non-tuple scalar).
                        logger.debug(
                            f"Layer {layer_idx} ({class_name}) has unexpected state format"
                        )
                        meta = getattr(layer_cache, "meta_state", ())
                        # Wrap the scalar so downstream code still gets a
                        # tuple-shaped state. This path is essentially dead
                        # in practice — kept defensive only.
                        extracted.append(
                            {
                                "state": (state,),
                                "meta_state": meta,
                                "class_name": class_name,
                                "cache_type": cache_type_name,
                            }
                        )
                elif hasattr(layer_cache, "cache"):
                    # ArraysCache style: state stored in .cache list
                    cache_list = layer_cache.cache
                    if isinstance(cache_list, list) and len(cache_list) >= 2:
                        state = (cache_list[0], cache_list[1])
                        meta = getattr(layer_cache, "meta_state", ())
                        extracted.append(
                            {
                                "state": state,
                                "meta_state": meta,
                                "class_name": class_name,
                                "cache_type": cache_type_name,
                            }
                        )
                    else:
                        logger.debug(
                            f"Layer {layer_idx} ({class_name}) has invalid cache list"
                        )
                        continue
                else:
                    logger.debug(
                        f"Layer {layer_idx} ({class_name}) has no state or cache attribute"
                    )
                    continue

            except Exception as e:
                logger.debug(
                    f"Failed to extract state from cache layer {layer_idx}: {e}"
                )
                continue

        if len(extracted) != len(raw_cache):
            logger.debug(
                f"Incomplete cache extraction: {len(extracted)}/{len(raw_cache)} layers"
            )
            return [], None

        return extracted, model_cache_config

    @staticmethod
    def _common_prefix_len(a: list[int], b: list[int]) -> int:
        n = min(len(a), len(b))
        for i in range(n):
            if a[i] != b[i]:
                return i
        return n

    @staticmethod
    def _common_key_prefix_len(n: int, a: _CacheKeys, b: _CacheKeys) -> int:
        starts: set[int] = set()
        for extra_keys, key_start, key_ranges in (a, b):
            if key_ranges:
                starts.update(start for start, _ in key_ranges)
            elif extra_keys is not None:
                starts.add(key_start or 0)
        for start in sorted(starts):
            if start >= n:
                break
            if resolve_block_extra_keys(start + 1, *a) != resolve_block_extra_keys(
                start + 1, *b
            ):
                return start
        return n

    # A re-prefill this large is a seconds-long event worth one INFO line
    # when a recently stored sequence shared at least a full block with the
    # prompt (i.e. the cache was relevant but could not cover the request).
    _REPREFILL_INFO_MIN_TOKENS = 4096

    def _log_prefix_divergence(self, request: Request) -> None:
        """Prefix-cache miss diagnostics (issues #1003, #2333, #2349).

        Compares the new prompt against recently stored cache sequences.
        Large re-prefills where a stored sequence shared at least one full
        block get a single INFO line naming the divergence position and the
        reused span — the one-line answer to "why did this turn re-prefill"
        (client prompt drift such as tool-schema changes or transcript
        edits, vs cache loss where the shared prefix exceeds what was
        served). Numbers only at INFO; the decoded token context around the
        divergence stays at DEBUG to keep prompt content out of standard
        logs.
        """
        prompt = request.prompt_token_ids or []
        cached = request.cached_tokens or 0
        block = max(1, self.config.paged_cache_block_size)
        base_observation: dict[str, Any] = {
            "request_id": request.request_id,
            "prompt_tokens": len(prompt),
            "reused_kv_tokens": cached,
            "reprefill_tokens": max(0, len(prompt) - cached),
            "block_size": block,
            "matched_blocks": cached // block,
        }
        if not prompt:
            self._last_prefix_cache_lookup = {
                **base_observation,
                "reason": "empty_prompt",
                "closest_request_id": None,
                "common_prefix_tokens": 0,
                "comparable_tokens": 0,
                "unreused_common_prefix_tokens": 0,
            }
            return
        if not self._cache_probe_seqs:
            self._last_prefix_cache_lookup = {
                **base_observation,
                "reason": "no_recent_store_probe",
                "closest_request_id": None,
                "common_prefix_tokens": 0,
                "comparable_tokens": 0,
                "unreused_common_prefix_tokens": 0,
            }
            return
        keys = _cache_keys(request)
        best_id, best_seq, best_p = None, None, -1
        for ref_id, seq, seq_keys in list(self._cache_probe_seqs):
            p = self._common_key_prefix_len(
                self._common_prefix_len(prompt, seq), keys, seq_keys
            )
            if p > best_p:
                best_id, best_seq, best_p = ref_id, seq, p
        if best_seq is None:
            return
        reusable = min(len(prompt), len(best_seq))
        reprefill = len(prompt) - cached
        self._last_prefix_cache_lookup = {
            **base_observation,
            "reason": "closest_recent_store",
            "closest_request_id": best_id,
            "common_prefix_tokens": best_p,
            "comparable_tokens": reusable,
            "unreused_common_prefix_tokens": max(0, best_p - cached),
        }
        if reprefill >= self._REPREFILL_INFO_MIN_TOKENS and best_p >= block:
            logger.info(
                "prefix cache: request %s re-prefills %d of %d tokens "
                "(reused %d); closest stored sequence %s shares the first "
                "%d of %d comparable tokens before diverging",
                request.request_id,
                reprefill,
                len(prompt),
                cached,
                best_id,
                best_p,
                reusable,
            )
        if not logger.isEnabledFor(logging.DEBUG):
            return
        logger.debug(
            f"Request {request.request_id}: prefix probe vs stored {best_id}: "
            f"common_prefix={best_p}/{reusable} tokens "
            f"(~{best_p // block} blocks of {block}), "
            f"served cached_tokens={cached}, prompt={len(prompt)}"
        )
        if best_p < reusable:
            lo = max(0, best_p - 12)
            hi = best_p + 12
            try:
                stored_ctx = self.tokenizer.decode(list(best_seq[lo:hi]))
                prompt_ctx = self.tokenizer.decode(list(prompt[lo:hi]))
            except Exception:
                stored_ctx = prompt_ctx = "<decode failed>"
            logger.debug(
                f"Request {request.request_id}: first divergence at token "
                f"{best_p}: stored=...{stored_ctx!r} vs prompt=...{prompt_ctx!r}"
            )

    # Wait only for reusable blocks. The store/overlap ratio is a heuristic
    # limiting waits on large stores that share a small prefix; the timeout
    # below still bounds slow storage independently of token counts.
    _CACHE_FRESHNESS_WAIT_MAX_STORE_TO_OVERLAP = 16
    _CACHE_FRESHNESS_WAIT_MIN_COMMON_TOKENS = 8192
    _CACHE_FRESHNESS_WAIT_MIN_PROMPT_RATIO = 0.30
    _CACHE_FRESHNESS_WAIT_TIMEOUT_S = 4.0
    _SSD_PREFETCH_MIN_BYTES = 256 * 1024**2

    def _restorable_prefix_len(
        self,
        prompt_len: int,
        common: int,
        stored_len: int,
        shared_prefix_len: int,
        extra_tail_len: int = 0,
    ) -> int:
        block = max(1, self.config.paged_cache_block_size)
        restorable = (common // block) * block
        if restorable < extra_tail_len <= common:
            restorable = extra_tail_len
        exact_hit = restorable == prompt_len
        if exact_hit:
            if self._gdn_split_active():
                restorable = max(0, restorable - block)
            elif self._detect_boundary_snapshot_need():
                restorable = 0
        ends_on_stored_tail = (
            not exact_hit
            and restorable < common
            and common == stored_len
            and self._detect_boundary_snapshot_need()
        )
        if ends_on_stored_tail:
            return common
        if restorable < shared_prefix_len <= common:
            return shared_prefix_len
        return restorable

    def _find_relevant_inflight_store(
        self,
        request: Request,
    ) -> tuple[str, concurrent.futures.Future, int] | None:
        if not self._inflight_store_futures:
            return None

        prompt = request.prompt_token_ids or []
        keys = _cache_keys(request)

        best_rid: str | None = None
        best_future: concurrent.futures.Future | None = None
        best_common = 0
        for rid, future in list(self._inflight_store_futures.items()):
            if future.done():
                continue
            info = self._inflight_store_info.get(rid)
            if info is None:
                continue

            common = self._common_key_prefix_len(
                self._common_prefix_len(prompt, info.tokens),
                keys,
                _CacheKeys(
                    info.extra_keys, info.extra_key_token_start, info.extra_key_ranges
                ),
            )
            restorable = self._restorable_prefix_len(
                len(prompt),
                common,
                len(info.tokens),
                info.shared_prefix_len,
                info.extra_tail_len,
            )
            if not restorable:
                continue
            if (
                len(info.tokens)
                > self._CACHE_FRESHNESS_WAIT_MAX_STORE_TO_OVERLAP * restorable
            ):
                continue
            if common > best_common:
                best_rid = rid
                best_future = future
                best_common = common

        if best_future is None or best_rid is None:
            return None
        if not (
            best_common >= self._CACHE_FRESHNESS_WAIT_MIN_COMMON_TOKENS
            or best_common / len(prompt) >= self._CACHE_FRESHNESS_WAIT_MIN_PROMPT_RATIO
        ):
            return None

        return best_rid, best_future, best_common

    def _prefix_cache_for(self, request: Request) -> BlockAwarePrefixCache | None:
        return None if request.bypass_prefix_cache else self.block_aware_cache

    def _keep_turn_cache(
        self,
        finished_ids: set[str],
        request: Request,
        tokens: list[int],
        stored_end: list[dict[str, Any]],
        live: list[Any] | None,
    ) -> None:
        self._kept_turn_cache = None
        if (
            live is None
            or len(live) != len(stored_end)
            or self.waiting
            or self.prefilling
            or any(rid not in finished_ids for rid in self.running)
        ):
            return
        end = len(tokens)
        layers: list[tuple[Any, dict[str, Any] | None]] = []
        arrays: list[mx.array] = []
        for cache, state in zip(live, stored_end):
            leaves = list(_iter_leaf_caches([cache]))
            if all(type(c) in _STEP_GROWN_KV_CACHE_TYPES for c in leaves):
                if any(c.keys is None or c.offset < end for c in leaves):
                    return
                layers.append((cache, None))
                arrays.extend(a for c in leaves for a in (c.keys, c.values))
            elif state.get("class_name") in (
                "ArraysCache",
                "SizedArraysCache",
            ) and all(isinstance(a, mx.array) for a in state.get("state") or [None]):
                layers.append((None, state))
                arrays.extend(state["state"])
            else:
                return
        self._kept_turn_cache = _KeptTurnCache(
            request_id=request.request_id,
            tokens=list(tokens),
            keys=_cache_keys(request),
            layers=layers,
            nbytes=sum(a.nbytes for a in arrays),
            expires_at=time.monotonic() + _KEPT_TURN_CACHE_S,
        )

    @property
    def holds_kept_turn_cache(self) -> bool:
        """Return whether a finished turn's cache is held for its next turn."""
        return self._kept_turn_cache is not None

    def _kept_turn_cache_expired(self) -> bool:
        kept = self._kept_turn_cache
        return kept is not None and time.monotonic() >= kept.expires_at

    def _kept_turn_cache_serves(self, request: Request) -> bool:
        kept = self._kept_turn_cache
        if kept is None or request.bypass_prefix_cache:
            return False
        end = len(kept.tokens)
        prompt = request.prompt_token_ids
        return (
            len(prompt) > end
            and list(prompt[:end]) == kept.tokens
            and self._common_key_prefix_len(end, _cache_keys(request), kept.keys) == end
        )

    def _take_kept_turn_cache(self, cached_tokens: int) -> list[Any] | None:
        kept = self._kept_turn_cache
        self._kept_turn_cache = None
        if kept is None or cached_tokens != len(kept.tokens):
            return None
        handler = CacheTypeRegistry.get_handler_by_class_name("ArraysCache")
        restored = []
        for cache, state in kept.layers:
            if state is None:
                for leaf in _iter_leaf_caches([cache]):
                    leaf.trim(leaf.offset - cached_tokens)
                restored.append(cache)
            else:
                restored.append(
                    handler.reconstruct_cache(
                        {"states": list(state["state"])},
                        state.get("meta_state"),
                        token_count=cached_tokens,
                    )
                )
        return restored

    def _should_defer_for_ssd_prefetch(self, request: Request) -> bool:
        # mlx: mx.load() is lazy, so a cold block is read inside the restore's eval.
        prefix_cache = self._prefix_cache_for(request)
        if prefix_cache is None or self.paged_ssd_cache_manager is None:
            return False
        rid = request.request_id
        if rid in self._prefix_cache_prepared:
            return False
        if self._kept_turn_cache_serves(request):
            return False
        if rid in self._ssd_prefetches:
            prefetch = self._ssd_prefetches[rid]
            if prefetch is None:
                return False
            if not prefetch.future.done():
                return True
            self._ssd_prefetches[rid] = None
            read_files, read_bytes = prefetch.future.result()
            elapsed = max(1e-6, time.monotonic() - prefetch.started_s)
            logger.info(
                "SSD prefetch for %s done: %d/%d blocks, %.2f GB in %.1fs "
                "(%.0f MB/s)",
                rid,
                read_files,
                prefetch.blocks,
                read_bytes / 1024**3,
                elapsed,
                read_bytes / 1024**2 / elapsed,
            )
            return False
        self._ssd_prefetches[rid] = None
        if self._model_has_unreconstructible_cache():
            return False
        files = prefix_cache.ssd_prefetch_candidates(
            request.prompt_token_ids,
            extra_keys=request.vlm_extra_keys_for_cache,
            extra_key_token_start=request.vlm_extra_key_token_start_for_cache,
            extra_key_ranges=request.vlm_extra_key_ranges_for_cache,
        )
        n_bytes = sum(size for _path, size in files)
        if n_bytes < self._SSD_PREFETCH_MIN_BYTES:
            return False
        if self._ssd_prefetch_executor is None:
            self._ssd_prefetch_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="omlx-ssd-prefetch"
            )
        self._ssd_prefetches[rid] = _SsdPrefetch(
            future=self._ssd_prefetch_executor.submit(
                PagedSSDCacheManager.warm_files,
                files,
                self._ssd_prefetch_stop,
                not self.config.hot_cache_max_size,
            ),
            started_s=time.monotonic(),
            blocks=len(files),
        )
        logger.info(
            "SSD prefetch for %s started: %d blocks, %.2f GB",
            rid,
            len(files),
            n_bytes / 1024**3,
        )
        return True

    def _promote_past_deferred_head(
        self,
        pinned: Request | None,
        *,
        max_prompt_tokens: int | None = None,
        text_only: bool = False,
    ) -> bool:
        for index in range(1, len(self.waiting)):
            request = self.waiting[index]
            if pinned is not None and request.adapter != pinned.adapter:
                return False
            if text_only and request.vlm_inputs_embeds is not None:
                continue
            if (
                max_prompt_tokens is not None
                and len(request.prompt_token_ids) > max_prompt_tokens
            ):
                continue
            if self._should_defer_for_cache_freshness(request):
                continue
            if self._should_defer_for_live_prefix(request):
                continue
            if self._should_defer_for_ssd_prefetch(request):
                continue
            del self.waiting[index]
            self.waiting.appendleft(request)
            return True
        return False

    def _live_prefix_len(self, waiter: Request, producer: Request) -> int:
        if (
            self._prefix_cache_for(waiter) is None
            or waiter.request_id in self._prefix_cache_prepared
            or not self._abort_keeps_cache(producer)
        ):
            return 0
        block = max(1, self.config.paged_cache_block_size)
        prompt = waiter.prompt_token_ids
        source = producer.prompt_token_ids
        reusable = max(producer.prefix_published_tokens, producer.cached_tokens)
        checked = reusable + block
        if (
            min(len(prompt), len(source) - 1) < checked
            or prompt[:checked] != source[:checked]
        ):
            return 0
        common = self._common_key_prefix_len(
            self._common_prefix_len(prompt, source),
            _cache_keys(waiter),
            _cache_keys(producer),
        )
        target = min(common, len(source) - 1)
        restorable = self._restorable_prefix_len(len(prompt), target, len(source), 0)
        return restorable if restorable - reusable >= block else 0

    def _prefill_tokens_before_publish(self, state: _PrefillState, length: int) -> int:
        progress = state.base_size + state.tokens_processed
        if self._turboquant_kv_bits is not None and self._turboquant_eligible(
            state.cache
        ):
            return len(state.request.prompt_token_ids) - progress
        return length - progress

    def _should_defer_for_live_prefix(self, request: Request) -> bool:
        if self._pending_prefill_eviction_request is not None:
            return False
        packed = Scheduler._packed_prefill_ready(
            self
        ) and Scheduler._packing_fits_contended_cap(self)
        for state in self._prefill_states.values():
            length = self._live_prefix_len(request, state.request)
            due = self._chunk_prefilled_tokens + len(request.prompt_token_ids)
            overtaken = sum(
                other.tokens_remaining.shape[1]
                for other in self._prefill_states.values()
                if not packed
                and due < other.request.prefill_due < state.request.prefill_due
            )
            if length and (
                0
                < self._prefill_tokens_before_publish(state, length)
                < length + len(request.prompt_token_ids) - overtaken
            ):
                return True
        return False

    def _live_prefix_cache(self, producer: Request, length: int) -> list[Any] | None:
        state = self._prefill_states.get(producer.request_id)
        if state is not None:
            ready = self._prefill_tokens_before_publish(state, length) <= 0
            return state.cache if ready else None
        uid = self.request_id_to_uid[producer.request_id]
        cache, tokens = self.batch_generator.extract_cache([uid]).get(uid, (None, None))
        if cache is None or _cache_base_sizes(cache) < length:
            return None
        live = list(tokens or ())
        if live and live[:length] != producer.prompt_token_ids[:length]:
            return None
        return cache

    def _publish_live_prefix(self, waiter: Request) -> None:
        producers = [
            *self.running.values(),
            *(state.request for state in self._prefill_states.values()),
        ]
        candidates = [
            (length, p)
            for p in producers
            if (length := self._live_prefix_len(waiter, p))
        ]
        if not candidates:
            return
        candidates.sort(key=lambda pair: pair[0], reverse=True)
        started = time.perf_counter()
        try:
            for length, producer in candidates:
                cache = self._live_prefix_cache(producer, length)
                if cache is None:
                    continue
                prepared = self._prepare_live_cache_store(
                    producer.request_id, cache, producer.prompt_token_ids[:length]
                )
                if prepared is not None:
                    break
            else:
                return
            stored = self._store_live_cache(
                producer,
                f"{producer.request_id}#prefix",
                prepared,
                hot_cache_write_back=not self._bypass_hot_cache_under_pressure(),
                keep_staged_files=True,
            )
        except Exception as e:
            if is_command_buffer_error(e):
                raise
            logger.warning("Live prefix store of %s failed: %s", producer.request_id, e)
            return
        if not stored:
            return
        producer.prefix_published_tokens = max(producer.prefix_published_tokens, stored)
        logger.info(
            "Published %d prompt tokens of live request %s for %s in %.3fs",
            stored,
            producer.request_id,
            waiter.request_id,
            time.perf_counter() - started,
        )

    def _should_defer_for_cache_freshness(self, request: Request) -> bool:
        """Defer only this waiting request until a relevant store is visible.

        This intentionally does not call Future.result(). The scheduler step can
        return immediately, so running decode rows and chunked prefills continue
        on subsequent steps while the waiting head holds admission order.
        """
        if self._prefix_cache_for(request) is None:
            return False

        now = time.monotonic()
        wait = self._cache_freshness_waits.get(request.request_id)
        if wait is not None:
            if wait.future.done():
                self._cache_freshness_waits.pop(request.request_id, None)
                try:
                    exc = wait.future.exception()
                except concurrent.futures.CancelledError:
                    logger.debug(
                        "Cache freshness deferral saw cancelled store_cache %s "
                        "before prefix lookup for %s",
                        wait.store_request_id,
                        request.request_id,
                    )
                else:
                    if exc is None:
                        logger.debug(
                            "Completed cache freshness deferral for store_cache %s "
                            "before prefix lookup for %s",
                            wait.store_request_id,
                            request.request_id,
                        )
                    else:
                        logger.debug(
                            "Cache freshness deferral saw failed store_cache %s "
                            "before prefix lookup for %s: %s",
                            wait.store_request_id,
                            request.request_id,
                            exc,
                        )
                return False
            if now >= wait.deadline_s:
                self._cache_freshness_waits.pop(request.request_id, None)
                logger.debug(
                    "Timed out cache freshness deferral for store_cache %s before "
                    "prefix lookup for %s (common_prefix=%d/%d)",
                    wait.store_request_id,
                    request.request_id,
                    wait.common_prefix,
                    wait.prompt_len,
                )
                return False
            return True

        match = self._find_relevant_inflight_store(request)
        if match is None:
            return False

        store_request_id, future, common_prefix = match
        prompt_len = len(request.prompt_token_ids or [])
        timeout = self._CACHE_FRESHNESS_WAIT_TIMEOUT_S
        self._cache_freshness_waits[request.request_id] = _CacheFreshnessWait(
            store_request_id=store_request_id,
            future=future,
            common_prefix=common_prefix,
            prompt_len=prompt_len,
            deadline_s=now + timeout,
        )

        logger.debug(
            "Deferring admission up to %.1fs for in-flight store_cache %s before "
            "prefix lookup for %s (common_prefix=%d/%d running=%d prefilling=%d)",
            timeout,
            store_request_id,
            request.request_id,
            common_prefix,
            prompt_len,
            len(self.running),
            len(self.prefilling),
        )
        return True

    # Legacy class-name aliases explicitly supported by reconstruction.
    _EXTRA_RECONSTRUCTIBLE_CACHE_TYPES = frozenset({"SizedArraysCache"})

    def _prefix_reuse_supports_cache_class(self, class_name: str) -> bool:
        """Check explicit reconstruction support; structural KV detection is lossy."""
        if class_name in _KNOWN_SLICEABLE_CACHE_TYPES:
            return True
        if class_name in self._EXTRA_RECONSTRUCTIBLE_CACHE_TYPES:
            return True
        if HAS_CACHE_TYPE_HANDLERS and CacheTypeRegistry is not None:
            return class_name in CacheTypeRegistry.list_known_class_names()
        # Without the registry nothing beyond the plainly sliceable set can be
        # rebuilt, so treat everything else as unsupported.
        return False

    def _cache_layer_is_reconstructible(self, layer: Any) -> bool:
        """Recursive per-layer form of :meth:`_prefix_reuse_supports_cache_class`."""
        if layer is None:
            return True
        sub_caches = getattr(layer, "caches", None)
        if isinstance(sub_caches, (list, tuple)):
            # CacheList itself round-trips, but only if every sub-cache does:
            # its handler stores sub-class names and re-dispatches per name.
            if not self._prefix_reuse_supports_cache_class(type(layer).__name__):
                return False
            return all(self._cache_layer_is_reconstructible(sub) for sub in sub_caches)
        return self._prefix_reuse_supports_cache_class(type(layer).__name__)

    def _model_has_unreconstructible_cache(self) -> bool:
        """Refuse paged storage and reuse for unsupported cache layouts.

        Memoize successful probes only; retry cache-construction failures.
        """
        cached = getattr(self, "_unreconstructible_cache_model", None)
        if cached is not None:
            return cached

        try:
            layers = make_prompt_cache(self.model) or []
        except Exception as e:
            logger.warning(
                "Could not probe model cache classes (%s: %s); refusing prefix cache "
                "storage and reuse for this request",
                type(e).__name__,
                e,
            )
            logger.debug("Cache probe failure traceback:", exc_info=True)
            return True

        result = False
        for layer in layers:
            if type(layer).__name__ == V41_CACHE_CLASS:
                self._v41_cache = True
            if not self._cache_layer_is_reconstructible(layer):
                logger.info(
                    "Prefix cache storage and reuse disabled: unsupported %s layers",
                    type(layer).__name__,
                )
                result = True
                break

        self._unreconstructible_cache_model = result
        return result

    def _guard_v41_replay(self, request_id: str, step: int, offset: int) -> None:
        if request_id in self._pending_abort_ids:
            uid = self.request_id_to_uid.get(request_id)
            raise _PrefillAbortedError([uid] if uid is not None else [], 0)
        self._guard_prefill_chunk(
            step,
            minimum_tokens=step,
            kv_len=offset,
            progress=offset,
            loop_label="v41_replay",
            request_id=request_id,
        )

    def _prepare_prefix_cache_for_request(
        self, request: Request, admitted: int = 0
    ) -> "_PreflightRejection | None":
        if request.request_id in self._prefix_cache_prepared:
            return
        if not self._kept_turn_cache_serves(request):
            self._kept_turn_cache = None

        prefix_hook = getattr(self.model, "minimum_prefill_prefix", None)
        minimum_prefix = (
            prefix_hook(request.prompt_token_ids) if callable(prefix_hook) else 0
        )
        if not isinstance(minimum_prefix, int):
            minimum_prefix = 0

        prefix_cache = self._prefix_cache_for(request)
        if prefix_cache is not None and not self._model_has_unreconstructible_cache():
            if request.block_table is not None:
                prefix_cache.release_cache(request.request_id)
                request.block_table = None
            fetch_started = time.perf_counter()
            with self._phase_timer("prefix_cache_lookup"):
                # V4.1 cannot rewind an exact hit for the first decode logit.
                tokens = request.prompt_token_ids
                block_table, remaining = prefix_cache.fetch_cache(
                    request.request_id,
                    tokens[:-1] if self._v41_cache else tokens,
                    extra_keys=request.vlm_extra_keys_for_cache,
                    extra_key_token_start=(request.vlm_extra_key_token_start_for_cache),
                    extra_key_ranges=request.vlm_extra_key_ranges_for_cache,
                    record_stats=False,
                )
            fetch_ms = (time.perf_counter() - fetch_started) * 1000.0
            # A split GDN sidecar represents state at a full block boundary.
            # Exact-hit generation needs N-1 state, which Arrays/GDN cannot
            # produce by trimming one token. Re-prefill only the final block.
            if (
                self._gdn_split_active()
                and block_table is not None
                and block_table.block_ids
                and block_table.num_tokens >= len(request.prompt_token_ids)
                and self.paged_cache_manager is not None
            ):
                last_block_id = block_table.block_ids.pop()
                last_block = self.paged_cache_manager.allocated_blocks.get(
                    last_block_id
                )
                last_token_count = (
                    last_block.token_count
                    if last_block is not None and last_block.token_count > 0
                    else self.config.paged_cache_block_size
                )
                block_table.num_tokens = max(
                    0, block_table.num_tokens - last_token_count
                )
                self.paged_cache_manager.free_block(last_block_id)
            if block_table and 0 < block_table.num_tokens < minimum_prefix:
                logger.info(
                    "Request %s: cached prefix %d precedes complete image prefix %d",
                    request.request_id,
                    block_table.num_tokens,
                    minimum_prefix,
                )
                if self.paged_cache_manager is not None:
                    self.paged_cache_manager.delete_block_table(request.request_id)
                block_table = None
            if block_table and block_table.num_tokens > 0:
                if admitted:
                    try:
                        rejection = self._preflight_memory_check(request)
                    except _PrefillEvictionNeeded:
                        request.block_table = block_table
                        raise
                    if rejection is _JOIN_WAIT:
                        request.block_table = block_table
                        return rejection
                    if rejection is not None:
                        raise PrefillMemoryExceededError(
                            message=rejection.message,
                            request_id=request.request_id,
                            estimated_bytes=rejection.estimated_bytes,
                            limit_bytes=rejection.limit_bytes,
                        )
                bypass_hot_cache = self._bypass_hot_cache_under_pressure()
                if bypass_hot_cache:
                    logger.info(
                        "Skipping hot-cache promotion for %s under memory pressure",
                        request.request_id,
                    )
                # ``preload_blocks`` used to load blocks in parallel.  It is
                # now intentionally serialized on the inference thread for
                # Metal safety, so calling it immediately before
                # reconstruct_cache loads and deserializes the same chain
                # twice.  Direct reconstruction already promotes each SSD
                # block as it is consumed.
                # Reconstruct actual KVCache objects from stored tensor data
                # Note: reconstruct_cache may modify block_table in-place if
                # partial reconstruction occurs (some blocks invalid)
                original_tokens = block_table.num_tokens
                reconstruct_started = time.perf_counter()
                with self._phase_timer("prefix_cache_reconstruct"):
                    restore_args = {}
                    if getattr(self.model, "model_type", None) == "deepseek_v41":
                        restore_args = {
                            "prompt_tokens": request.prompt_token_ids,
                            "replay_guard": partial(
                                self._guard_v41_replay, request.request_id
                            ),
                        }
                    reconstructed = self._take_kept_turn_cache(block_table.num_tokens)
                    kept_turn = reconstructed is not None
                    if not kept_turn:
                        reconstructed = prefix_cache.reconstruct_cache(
                            block_table,
                            promote_to_hot_cache=not bypass_hot_cache,
                            **restore_args,
                        )
                    if reconstructed is None and self._gdn_split_active():
                        retry = self._restore_shared_system_prefix(
                            request, original_tokens, bypass_hot_cache
                        )
                        if retry is not None:
                            block_table, reconstructed = retry
                reconstruct_ms = (time.perf_counter() - reconstruct_started) * 1000.0
                if block_table.num_tokens < minimum_prefix:
                    reconstructed = None
                if reconstructed:
                    restore_cache = getattr(self.model, "restore_cache", None)
                    if restore_cache is not None:
                        reconstructed = restore_cache(reconstructed)
                    request.prompt_cache = reconstructed
                    request.block_table = block_table
                    request.cached_tokens = block_table.num_tokens
                    request.shared_prefix_blocks = len(block_table.block_ids)
                    # Recalculate remaining_tokens in case block_table was truncated
                    request.remaining_tokens = request.prompt_token_ids[
                        block_table.num_tokens :
                    ]
                    if self._align_minimax_m3_partial_cache_to_prefill_step(request):
                        request.cached_tokens = block_table.num_tokens
                        request.shared_prefix_blocks = len(block_table.block_ids)
                        request.remaining_tokens = request.prompt_token_ids[
                            block_table.num_tokens :
                        ]
                    # For exact prefix hits we need cache state at (N-1) and the
                    # last prompt token as input to produce the first decode logit.
                    # Reusing cache state at N and feeding the last token again
                    # shifts the model state and can change greedy output.
                    if len(request.remaining_tokens) == 0 and request.cached_tokens > 0:
                        if self._cache_list_needs_boundary_snapshot(
                            request.prompt_cache
                        ):
                            # Stateful non-sliceable caches (Rotating/Arrays)
                            # cannot be safely converted from N to N-1 state
                            # without cache-type-specific logic.
                            if self.paged_cache_manager is not None:
                                self.paged_cache_manager.delete_block_table(
                                    request.request_id
                                )
                            request.prompt_cache = None
                            request.block_table = None
                            request.cached_tokens = 0
                            request.prefill_resumed_tokens = 0
                            request.shared_prefix_blocks = 0
                            request.remaining_tokens = request.prompt_token_ids
                            logger.debug(
                                f"Request {request.request_id}: exact cache hit with "
                                f"stateful cache type, falling back to full prefill "
                                f"for deterministic kickoff"
                            )
                        elif self._trim_prompt_cache_for_generation(
                            request.prompt_cache
                        ):
                            request.cached_tokens = max(0, request.cached_tokens - 1)
                            request.remaining_tokens = request.prompt_token_ids[-1:]
                            logger.debug(
                                f"Request {request.request_id}: exact cache hit adjusted "
                                f"to N-1 state for generation kickoff "
                                f"(cached_tokens={request.cached_tokens}, "
                                f"remaining={len(request.remaining_tokens)})"
                            )
                        else:
                            # Fallback to full recompute when cache layers cannot
                            # be safely trimmed by one token (e.g., non-trimmable
                            # recurrent state caches).
                            if self.paged_cache_manager is not None:
                                self.paged_cache_manager.delete_block_table(
                                    request.request_id
                                )
                            request.prompt_cache = None
                            request.block_table = None
                            request.cached_tokens = 0
                            request.prefill_resumed_tokens = 0
                            request.shared_prefix_blocks = 0
                            request.remaining_tokens = request.prompt_token_ids
                            logger.debug(
                                f"Request {request.request_id}: exact cache hit could "
                                f"not be trimmed safely, falling back to full prefill"
                            )
                    if block_table.num_tokens < original_tokens:
                        logger.debug(
                            f"Request {request.request_id}: partial cache hit, "
                            f"{request.cached_tokens} tokens in {request.shared_prefix_blocks} blocks "
                            f"(originally {original_tokens} tokens), "
                            f"{len(request.remaining_tokens)} tokens remaining"
                        )
                    else:
                        logger.debug(
                            f"Request {request.request_id}: paged cache hit, "
                            f"{request.cached_tokens} tokens in {request.shared_prefix_blocks} blocks, "
                            f"{len(request.remaining_tokens)} tokens remaining, cache reconstructed"
                        )
                    logger.info(
                        "Prefix cache restore for %s: source=%s cached=%d "
                        "suffix=%d blocks=%d lookup=%.3fms reconstruct=%.3fms "
                        "promote=%s",
                        request.request_id,
                        "kept" if kept_turn else "paged",
                        request.cached_tokens,
                        len(request.remaining_tokens),
                        request.shared_prefix_blocks,
                        fetch_ms,
                        reconstruct_ms,
                        not bypass_hot_cache,
                    )
                else:
                    # Reconstruction failed, treat as cache miss
                    if self.paged_cache_manager is not None:
                        self.paged_cache_manager.delete_block_table(request.request_id)
                    request.remaining_tokens = request.prompt_token_ids
                    logger.debug(
                        f"Request {request.request_id}: paged cache reconstruction failed, "
                        "released shared blocks"
                    )
            else:
                request.remaining_tokens = request.prompt_token_ids
            # Index matches can outlive their tensor payloads, and successful
            # reconstruction can still be rejected during scheduling. Keep
            # ordinary reuse separate from SpecPrefill's exact static-prefix
            # restores, and skip requeues of this request's own progress.
            if not _request_count(request, "memory_requeues"):
                request.pending_prefix_cache_tokens = request.cached_tokens
        else:
            request.remaining_tokens = request.prompt_token_ids

        # Lightning-MTP has a small prompt-history cache separate from the
        # backbone KV restored above.  Bind an exact cache-boundary sidecar (when
        # one exists) to this singleton timeline before any uncached suffix is
        # forwarded.  The hook is intentionally best-effort/fail-closed:
        # ordinary inference and prefix reuse stay valid if MTP is disabled,
        # the sidecar was evicted, or this model family does not support it.
        try:
            from .patches.mlx_lm_mtp import prompt_priming

            prompt_priming.prepare_prefix_context(
                self.model,
                request_id=request.request_id,
                prompt_tokens=request.prompt_token_ids,
                cached_tokens=request.cached_tokens,
                prefix_cache=prefix_cache,
                extra_keys=request.vlm_extra_keys_for_cache,
                extra_key_token_start=request.vlm_extra_key_token_start_for_cache,
                extra_key_ranges=request.vlm_extra_key_ranges_for_cache,
            )
        except Exception as exc:
            logger.debug(
                "MTP prefix-history preparation failed closed for %s: %s",
                request.request_id,
                exc,
            )

        if not request.bypass_prefix_cache:
            self._log_prefix_divergence(request)
            self._resolve_junction_end(request)

        # SpecPrefill: score remaining tokens with draft model if applicable.
        # Must run AFTER prefix cache check (scoring applies only to uncached suffix).
        self._try_specprefill_scoring(request)
        if _request_count(request, "memory_requeues"):
            # The requeue store holds the request's own progress, not a cache hit.
            request.prefill_resumed_tokens = max(
                0, request.cached_tokens - request.requeue_reported_cached_tokens
            )
        self._kept_turn_cache = None
        self._prefix_cache_prepared.add(request.request_id)

    def _restore_shared_system_prefix(
        self,
        request: Request,
        matched_tokens: int,
        bypass_hot_cache: bool,
    ) -> tuple[Any, list[Any]] | None:
        system_end = request.system_prefix_end
        if not 0 < system_end < matched_tokens:
            return None
        self.paged_cache_manager.delete_block_table(request.request_id)
        block_table, _ = self.block_aware_cache.fetch_cache(
            request.request_id,
            request.prompt_token_ids[:system_end],
            extra_keys=request.vlm_extra_keys_for_cache,
            extra_key_token_start=request.vlm_extra_key_token_start_for_cache,
            extra_key_ranges=request.vlm_extra_key_ranges_for_cache,
            record_stats=False,
        )
        if block_table is None:
            return None
        reconstructed = self.block_aware_cache.reconstruct_cache(
            block_table,
            promote_to_hot_cache=not bypass_hot_cache,
        )
        if reconstructed is None:
            return None
        logger.info(
            "Split GDN restore for %s: no recurrent checkpoint on the %d-token "
            "match; restored the shared system prefix (%d tokens) instead",
            request.request_id,
            matched_tokens,
            block_table.num_tokens,
        )
        return block_table, reconstructed

    def _record_prefix_cache_result(self, request: Request) -> None:
        """Finalize ordinary prefix metrics after scheduling's fallback guards."""
        pending_tokens = request.pending_prefix_cache_tokens
        if pending_tokens is None:
            return
        if self.block_aware_cache is not None:
            self.block_aware_cache.record_cache_result(
                len(request.prompt_token_ids),
                min(pending_tokens, request.cached_tokens),
            )
        request.pending_prefix_cache_tokens = None

    def add_request(self, request: Request) -> None:
        """
        Add a new request to the scheduler.

        Raises SchedulerQueueFullError when the waiting queue is at or above
        the configured cap (max(max_num_seqs * 4, 32)). Server layer maps
        this to HTTP 503 + Retry-After.

        Args:
            request: The request to add
        """
        if request.request_id in self.requests:
            raise ValueError(f"Request {request.request_id} already exists")

        # Cap the waiting queue so client-side polling can't accumulate
        # unbounded work and the scheduler can apply backpressure via 503.
        # Agent clients give up on a 503 but wait through a queue.
        max_waiting = max(self.config.max_num_seqs * 4, 128)
        if len(self.waiting) >= max_waiting:
            from .exceptions import SchedulerQueueFullError

            raise SchedulerQueueFullError(
                current_depth=len(self.waiting),
                max_depth=max_waiting,
            )

        # Tokenize if needed
        if request.prompt_token_ids is None:
            if isinstance(request.prompt, str):
                request.prompt_token_ids = self.tokenizer.encode(request.prompt)
            else:
                request.prompt_token_ids = list(request.prompt)
            request.num_prompt_tokens = len(request.prompt_token_ids)
        # BatchGenerator.insert refuses an empty prompt inside step(), which
        # fails every request on the engine.
        if not request.prompt_token_ids:
            raise InvalidRequestError(
                "prompt must contain at least one token", field="prompt"
            )
        self._resolve_generation_prompt_start(request)
        self._resolve_system_prefix_end(request)
        if self.moe_offload_stats is not None:
            request.moe_offload_start = self.moe_offload_stats()

        if self.block_aware_cache is not None:
            # Arm MTP boundary alignment now: a prompt shorter than a block meets
            # its first boundary mid-decode, before any capture would arm it.
            self._detect_boundary_snapshot_need()
        # Prefix-cache lookup is intentionally delayed until admission. That
        # lets a same-prefix request wait for a relevant in-flight store_cache
        # without blocking the scheduler lane that continues decode/prefill.
        #
        # Keep the immediate preflight only when no prefix cache lookup can
        # change cached_tokens. With a block-aware cache, the in-stream
        # _preflight_memory_check runs after lookup with the final cache state.
        if self.block_aware_cache is None:
            request.remaining_tokens = request.prompt_token_ids
            try:
                self.preflight_or_raise(
                    num_prompt_tokens=request.num_prompt_tokens,
                    cached_tokens=request.cached_tokens or 0,
                    request_id=request.request_id,
                )
            except Exception:
                self._release_paged_cache_for_request(request.request_id)
                raise

        # Add to tracking
        self.requests[request.request_id] = request
        self.waiting.append(request)

        logger.debug(
            f"Added request {request.request_id} with {request.num_prompt_tokens} prompt tokens"
        )

    def set_specprefill_draft_model(
        self,
        draft_model: Any,
        draft_model_name: str | None = None,
        keep_pct: float | None = None,
        threshold: int | None = None,
        default_enabled: bool = True,
    ) -> None:
        """Set the draft model for SpecPrefill scoring.

        Creates separate block and SSD cache managers for the draft model so
        target TurboQuant signatures cannot invalidate draft cache blocks.
        """
        if not self._close_specprefill_draft_cache_manager():
            raise RuntimeError(
                "Could not close the previous SpecPrefill draft SSD cache manager"
            )
        self._specprefill_draft_model = draft_model
        self._specprefill_default_keep_pct = keep_pct
        self._specprefill_default_threshold = threshold
        self._specprefill_default_enabled = default_enabled
        self._draft_prefix_cache = None
        if not draft_model_name:
            logger.info(
                "SpecPrefill: draft model set without a stable model name "
                "(no SSD cache)"
            )
            return

        if (
            self.paged_cache_manager is not None
            and self.paged_ssd_cache_manager is not None
        ):
            try:
                from .cache.paged_cache import PagedCacheManager
                from .cache.prefix_cache import BlockAwarePrefixCache

                name = draft_model_name
                draft_cache_list = make_prompt_cache(draft_model)
                draft_layer_cache_types = None
                if HAS_CACHE_TYPE_HANDLERS and ModelCacheConfig is not None:
                    try:
                        draft_model_cache_config = ModelCacheConfig.from_cache_list(
                            draft_cache_list,
                            model_name=name,
                        )
                        draft_layer_cache_types = draft_model_cache_config.get_type_names()
                    except Exception as e:
                        logger.debug(
                            "Could not infer SpecPrefill draft cache layout: %s", e
                        )
                draft_paged = PagedCacheManager(
                    block_size=self.config.paged_cache_block_size,
                    max_blocks=self.paged_cache_manager.max_blocks,
                    model_name=name,
                )
                draft_ssd = PagedSSDCacheManager(
                    cache_dir=Path(self.config.paged_ssd_cache_dir),
                    max_size_bytes=self.config.paged_ssd_cache_max_size,
                    auto_size=self.config.paged_ssd_cache_auto_size,
                    hot_cache_max_bytes=self.config.hot_cache_max_size,
                    hot_cache_only=self.config.hot_cache_only,
                    compression=self.config.cache_compression,
                    hot_cache_write_through=self.config.hot_cache_write_through,
                    hot_cache_budget=self.config.hot_cache_budget,
                    expected_model_name=name,
                    expected_num_layers=len(draft_cache_list),
                    expected_block_size=self.config.paged_cache_block_size,
                    expected_block_size_tokens=self.config.paged_cache_block_size,
                    expected_kv_bytes_per_token=getattr(
                        self.paged_ssd_cache_manager,
                        "_expected_kv_bytes_per_token",
                        200_000,
                    ),
                    expected_layer_cache_types=draft_layer_cache_types,
                )
                self._draft_paged_ssd_cache_manager = draft_ssd
                draft_paged.set_paged_ssd_cache_manager(draft_ssd)
                self._draft_prefix_cache = BlockAwarePrefixCache(
                    model=draft_model,
                    paged_cache_manager=draft_paged,
                    paged_ssd_cache_manager=draft_ssd,
                )
                self._draft_prefix_cache.set_cold_restore_callback(
                    self._restore_block_from_cold
                )
                logger.info(
                    f"SpecPrefill: draft model set with SSD cache (model_name={name})"
                )
            except Exception as e:
                self._draft_prefix_cache = None
                self._close_specprefill_draft_cache_manager()
                logger.warning(f"SpecPrefill: draft SSD cache setup failed: {e}")
                logger.info("SpecPrefill: draft model set (no SSD cache)")
        else:
            logger.info("SpecPrefill: draft model set (no SSD cache)")

    def _close_specprefill_draft_cache_manager(self) -> bool:
        manager = self._draft_paged_ssd_cache_manager
        if manager is None:
            return True
        try:
            teardown = getattr(self, "_engine_teardown", None)
            if teardown is not None:
                teardown.set_phase("draft_ssd", manager.persistence_progress)
                manager.close(teardown=teardown)
                teardown.set_phase("scheduler_cleanup")
            else:
                manager.close()
        except Exception as e:
            if getattr(self, "_engine_teardown", None) is not None:
                fatal_exit(f"SpecPrefill draft SSD cache shutdown failed: {e}")
            logger.warning("SpecPrefill draft SSD cache shutdown error: %s", e)
            return False
        writer_thread = getattr(manager, "_writer_thread", None)
        if writer_thread is not None and writer_thread.is_alive():
            if getattr(self, "_engine_teardown", None) is not None:
                fatal_exit("SpecPrefill draft SSD cache writer survived teardown")
            logger.warning(
                "SpecPrefill draft SSD cache writer remains active after shutdown"
            )
            return False

        self._draft_paged_ssd_cache_manager = None
        return True

    def set_vlm_mtp_drafter(
        self,
        drafter: VLMMTPDrafter | None,
        draft_block_size: int | None = None,
    ) -> None:
        """Attach an MTP drafter for VLM MTP speculative decode.

        Called by ``VLMBatchedEngine.set_vlm_mtp_drafter`` once the drafter
        artifact is loaded.  Supports any drafter that mlx-vlm's
        ``load_drafter()`` resolves to ``kind="mtp"`` (gemma4_assistant,
        qwen3_5_mtp, etc.).  ``None`` clears the toggle.
        """
        self._vlm_mtp_drafter = drafter
        self._vlm_mtp_draft_block_size = draft_block_size
        if drafter is not None:
            logger.info(
                "VLM MTP drafter attached to scheduler (block_size=%s)",
                draft_block_size,
            )

    def _route_to_vlm_mtp(
        self,
        request: Request,
        prefilled_cache: list[Any],
        last_tokens: list[int],
        sampler: Callable[[Any], Any],
        state_machine: Any,
        logits_processors: list[Any] | None = None,
    ) -> int | None:
        """Bypass BatchGenerator and stand up a vlm_mtp generator instead.

        Runs the final forward on ``last_tokens`` with ``return_hidden=True``
        and ``return_shared_kv=True`` so the drafter has the targets it
        needs, samples the first bonus token from the resulting logits, and
        returns a synthesized uid that ``step()`` will drive.

        Returns ``None`` if the eligibility check fails at the last second
        (drafter missing, language model lacks rollback hook, etc.) so the
        caller can fall back to the normal BatchGenerator path.
        """
        drafter = self._vlm_mtp_drafter
        # The vlm_mtp loop emits no logprobs.
        if drafter is None or request.sampling_params.logprobs:
            return None

        # Per-request logits processors that implement the snapshot/restore
        # protocol (today: ThinkingBudgetProcessor) ARE applied on this
        # path: MTPProcessingSampler threads them into mlx-vlm's verify
        # walk through the positioned ``sample_target`` hook, with
        # position-keyed state checkpoints so draft rejections rewind them
        # correctly (see omlx/speculative/processing_sampler.py). Model
        # level suppress tokens are reproduced via _make_suppressing_sampler.
        # Everything else (grammar constraints, repetition/presence/
        # frequency penalties) still has no application point here — same
        # convention as Lightning MTP: fall back to BatchGenerator so every
        # processor stays enforced (#2399).
        mtp_processors: list[Any] = []
        unsupported_processors: list[Any] = []
        for proc in logits_processors or []:
            if getattr(proc, "_omlx_suppress_processor", False):
                continue
            if supports_vlm_mtp_processing(proc):
                mtp_processors.append(proc)
            else:
                unsupported_processors.append(proc)
        if unsupported_processors:
            logger.info(
                "vlm_mtp routing skipped for %s: request carries per-request "
                "logits processors without vlm_mtp support (%s); falling "
                "back to BatchGenerator",
                request.request_id,
                ", ".join(
                    type(proc).__name__ for proc in unsupported_processors
                ),
            )
            return None

        # The drafter stores request-specific state on the module instance, so
        # only one vlm_mtp generator can own it at a time. A request that
        # arrives after MTP has started cannot be migrated here; retain the
        # existing safe BatchGenerator fallback for that late-arrival case.
        if self._vlm_mtp_active:
            logger.info(
                "vlm_mtp routing skipped for %s: drafter is busy with %d "
                "request(s); falling back to BatchGenerator",
                request.request_id,
                len(self._vlm_mtp_active),
            )
            return None

        # Prefer ordinary batching when a peer is already ready or admitted.
        # Starting MTP for the first request and falling its peers back creates
        # a slower mixed decode group, while also paying this path's extra
        # final target forward. A chunked-prefill request still appears in
        # ``prefilling`` while it is finalized, so exclude the request itself.
        waiting_count = len(getattr(self, "waiting", ()))
        running_count = len(getattr(self, "running", ()))
        prefilling_count = sum(
            getattr(prefill, "request_id", None) != request.request_id
            for prefill in getattr(self, "prefilling", ())
        )
        if waiting_count or running_count or prefilling_count:
            logger.info(
                "vlm_mtp routing skipped for %s: scheduler contention "
                "(running=%d waiting=%d prefilling=%d); falling back to "
                "BatchGenerator",
                request.request_id,
                running_count,
                waiting_count,
                prefilling_count,
            )
            return None

        lm = getattr(self.model, "_language_model", None)
        if lm is None or not hasattr(lm, "rollback_speculative_cache"):
            logger.warning(
                "vlm_mtp toggle on but model lacks _language_model with "
                "rollback_speculative_cache (model=%s); falling back to "
                "standard decode for request %s",
                type(self.model).__name__,
                request.request_id,
            )
            return None

        if mtp_processors and not vlm_mtp_positioned_sampling_available(self.model):
            # Without speculative_logits_from_hidden visible to the round
            # loop, mlx-vlm's verify step samples target tokens from raw
            # logits in one vectorized call and never consults the
            # positioned ``sample_target`` hook — processors would be
            # silently dropped again (#2399). The check must look at what
            # the round loop will actually see: for mRoPE adapters (Qwen
            # VLMs) _VLMAdapterMTPProxy hides the inner model's
            # speculative_* fast paths, so probing the inner model
            # directly would pass the gate and then silently skip the
            # budget. Decline instead.
            logger.info(
                "vlm_mtp routing skipped for %s: request carries logits "
                "processors but positioned verify sampling is unavailable "
                "on %s (speculative_logits_from_hidden hidden or missing "
                "on the round-loop view, e.g. mRoPE adapters); falling "
                "back to BatchGenerator",
                request.request_id,
                type(self.model).__name__,
            )
            return None
        target_model = self.model

        if not last_tokens:
            logger.warning(
                "vlm_mtp routing skipped: last_tokens empty for request %s",
                request.request_id,
            )
            return None

        mtp_sampler = _make_suppressing_sampler(sampler, self._model_suppress_tokens)
        proc_sampler: MTPProcessingSampler | None = None
        if mtp_processors:
            proc_sampler = MTPProcessingSampler(
                mtp_sampler,
                mtp_processors,
                request.prompt_token_ids or [],
            )
            mtp_sampler = proc_sampler
        last_arr = mx.array(last_tokens)[None]  # (1, len_last)
        try:
            with mx.stream(self._stream):
                set_batch_rope = getattr(target_model, "set_batch_rope_deltas", None)
                if callable(set_batch_rope):
                    set_batch_rope(mx.array([request.rope_deltas]))
                out = target_model(
                    last_arr,
                    cache=prefilled_cache,
                    return_hidden=True,
                    return_shared_kv=True,
                )
                mx.eval([c.state for c in prefilled_cache])
        except Exception as e:
            logger.warning(
                "vlm_mtp final-prefill forward failed (%s); falling back "
                "to standard decode for request %s",
                e,
                request.request_id,
            )
            return None

        # Handle current LanguageModelOutput and legacy tuple
        # (logits, hidden, gdn_states) MTP runtime patch returns.
        if isinstance(out, tuple):
            logits = out[0][:, -1, :]
            hidden_raw = out[1]
        else:
            logits = out.logits[:, -1, :]
            hidden_raw = out.hidden_states

        if proc_sampler is not None:
            # Apply processors to the post-prefill logits (history=prompt)
            # so the first bonus honours them too, then checkpoint the
            # round loop's starting position (mlx-vlm bakes in emitted=1).
            logits = proc_sampler.process_first_logits(logits)
        first_bonus_arr = mtp_sampler(logits)  # mx.array shape [1]
        mx.eval(first_bonus_arr)
        if proc_sampler is not None:
            proc_sampler.note_first_bonus(int(first_bonus_arr.item()))

        if isinstance(hidden_raw, list):
            hidden = hidden_raw[-1]
        else:
            hidden = hidden_raw
        # Slice to last position so the drafter sees a [B, 1, H] tensor
        # regardless of how many tokens this forward processed.
        if hidden.shape[1] > 1:
            hidden = hidden[:, -1:, :]

        # Combine base stop tokens (EOS, Harmony, generation_config) with
        # request-specific stop_token_ids — same shape as _build_state_machine.
        eos_ids: set[int] = (
            set() if getattr(request.sampling_params, "ignore_eos", False)
            else self._get_stop_tokens()
        )
        if request.sampling_params.stop_token_ids:
            eos_ids.update(request.sampling_params.stop_token_ids)

        try:
            generator = run_vlm_mtp_decode(
                target_language_model=target_model,
                drafter=drafter,
                prompt_cache=prefilled_cache,
                hidden=hidden,
                shared_kv_states=(
                    getattr(out, "shared_kv_states", {})
                    if not isinstance(out, tuple)
                    else {}
                ),
                first_bonus=int(first_bonus_arr.item()),
                max_tokens=request.sampling_params.max_tokens,
                sampler=mtp_sampler,
                draft_block_size=self._vlm_mtp_draft_block_size,
                token_dtype=mx.int32,
                eos_token_ids=eos_ids or None,
            )
        except Exception as e:
            logger.warning(
                "vlm_mtp generator setup failed (%s); falling back for %s",
                e,
                request.request_id,
            )
            if proc_sampler is not None:
                # The BatchGenerator fallback reuses these processors —
                # rewind the state mutated by process_first_logits above.
                proc_sampler.reset_processors()
            return None

        uid = self._vlm_mtp_next_uid
        self._vlm_mtp_next_uid -= 1
        self._vlm_mtp_active[uid] = _VLMMTPDecodeState(
            generator=generator,
            request=request,
            prompt_cache=prefilled_cache,
            sampler=mtp_sampler,
            state_machine=state_machine,
            max_tokens=request.sampling_params.max_tokens,
            stop_token_ids=set(eos_ids),
        )
        request.prompt_cache = None
        logger.info(
            "vlm_mtp decode started: request=%s uid=%d block_size=%s",
            request.request_id,
            uid,
            self._vlm_mtp_draft_block_size,
        )
        return uid

    def _log_moe_offload_stats(self, request: Request) -> None:
        """Log the expert cache counters accrued while ``request`` ran.

        The counters are per engine, so concurrent requests share them."""
        start, now = request.moe_offload_start, self.moe_offload_stats()
        hits = now["hits"] - start["hits"]
        misses = now["misses"] - start["misses"]
        total = hits + misses
        logger.info(
            "MoE offload: request=%s hit_rate=%s hits=%d misses=%d "
            "fetched=%.1f MB prompt=%d output=%d",
            request.request_id,
            f"{100 * hits / total:.1f}%" if total else "n/a",
            hits,
            misses,
            (now["fetched_bytes"] - start["fetched_bytes"]) / 1e6,
            request.num_prompt_tokens,
            request.num_output_tokens,
        )

    def _log_vlm_mtp_stats(
        self, state: "_VLMMTPDecodeState", finish_reason: str
    ) -> None:
        """Emit one INFO line per finished vlm_mtp request with the drafter
        acceptance rate measured for that request.

        Reads ``Gemma4AssistantDraftModel.accept_lens`` — a list of accepted
        draft counts per round, populated inside mlx-vlm's ``_mtp_rounds``.
        The drafter mutates this in place and ``reset()`` (called at the
        start of every new round-loop entry) clears it, so we have to read
        before the next eligible request lands. The serialized routing in
        ``_route_to_vlm_mtp`` guarantees one in-flight vlm_mtp generator
        at a time, so the value we read here belongs to ``state.request``.
        """
        drafter = self._vlm_mtp_drafter
        if drafter is None:
            return
        accept_lens = getattr(drafter.model, "accept_lens", None)
        if not accept_lens:
            return
        try:
            lens = [int(x) for x in accept_lens]
        except Exception:
            return
        rounds = len(lens)
        if rounds == 0:
            return
        total_accepted = sum(lens)
        block_size = self._vlm_mtp_draft_block_size or int(
            getattr(drafter.model.config, "block_size", 4)
        )
        max_per_round = max(1, block_size - 1)
        acceptance_rate = total_accepted / (rounds * max_per_round)
        avg_tokens_per_round = (total_accepted + rounds) / rounds
        logger.info(
            "vlm_mtp stats: request=%s finish=%s rounds=%d "
            "accepted=%d/%d (%.1f%%) tokens_per_round=%.2f "
            "emitted=%d block_size=%d",
            state.request.request_id,
            finish_reason,
            rounds,
            total_accepted,
            rounds * max_per_round,
            acceptance_rate * 100,
            avg_tokens_per_round,
            state.emitted,
            block_size,
        )

    def _step_vlm_mtp(self) -> list[_VLMMTPResponse]:
        """Advance every active vlm_mtp generator by one yield.

        Returns the synthesized responses for ``_process_batch_responses``.
        Mirrors mlx-lm BatchGenerator's per-step contract: one
        ``GenerationBatch.Response``-shaped object per active uid.
        """
        if not self._vlm_mtp_active:
            return []

        responses: list[_VLMMTPResponse] = []
        for uid, state in list(self._vlm_mtp_active.items()):
            try:
                with mx.stream(self._stream):
                    token_val = next(state.generator)
            except MTPProcessorContractError as exc:
                # Keep the entry until response processing runs abort cleanup.
                # Failed verify caches must never enter the prefix cache.
                responses.append(
                    _VLMMTPResponse(
                        uid=uid, token=0, finish_reason="error", error=str(exc)
                    )
                )
                continue
            except StopIteration:
                # Round loop exited naturally — terminate with prompt cache
                # so the prefix-cache layer can keep using it.
                self._log_vlm_mtp_stats(state, "length")
                responses.append(
                    _VLMMTPResponse(
                        uid=uid,
                        token=0,
                        finish_reason="length",
                        prompt_cache=state.prompt_cache,
                    )
                )
                state.finished = True
                continue

            # Single-request mode yields ints; batch mode (not yet routed
            # by omlx) would yield a list. Guard so the path stays robust
            # if we widen routing later.
            if isinstance(token_val, list):
                # Take the first row (we only route singles for now).
                tok = next((t for t in token_val if t is not None), None)
                if tok is None:
                    responses.append(
                        _VLMMTPResponse(
                            uid=uid,
                            token=0,
                            finish_reason="length",
                            prompt_cache=state.prompt_cache,
                        )
                    )
                    state.finished = True
                    continue
                token = int(tok)
            else:
                token = int(token_val)

            state.emitted += 1
            finish_reason: str | None = None
            if state.stop_token_ids and token in state.stop_token_ids:
                finish_reason = "stop"
            elif state.emitted >= state.max_tokens:
                finish_reason = "length"

            if finish_reason is not None:
                self._log_vlm_mtp_stats(state, finish_reason)

            responses.append(
                _VLMMTPResponse(
                    uid=uid,
                    token=token,
                    finish_reason=finish_reason,
                    prompt_cache=(
                        state.prompt_cache if finish_reason is not None else None
                    ),
                )
            )
            if finish_reason is not None:
                state.finished = True

        # Drop finished entries.
        for uid in [u for u, s in self._vlm_mtp_active.items() if s.finished]:
            del self._vlm_mtp_active[uid]

        return responses

    def _try_specprefill_scoring(self, request: Request) -> None:
        """Score tokens with draft model if SpecPrefill is applicable.

        Uses paged SSD cache for the draft model: if the prompt prefix
        was already scored in a previous turn, the draft cache is restored
        and only the new suffix is prefilled through the draft model.
        """
        if self._specprefill_draft_model is None:
            return

        specprefill_enabled = getattr(request, "_specprefill_enabled", False)
        if not specprefill_enabled:
            return

        if request.vlm_inputs_embeds is not None:
            return

        remaining = request.remaining_tokens or request.prompt_token_ids
        if remaining is None:
            return

        from .patches.specprefill import DEFAULT_KEEP_RATE, DEFAULT_THRESHOLD
        from .specprefill.policy import plan_specprefill_scoring

        # Apply deterministic admission before the draft workflow.
        plan = plan_specprefill_scoring(
            remaining_tokens=remaining,
            system_prompt_end=request.specprefill_system_end,
            cached_tokens=request.cached_tokens,
            requested_threshold=getattr(request, "_specprefill_threshold", None),
            requested_keep_pct=getattr(request, "_specprefill_keep_pct", None),
            default_threshold=self._specprefill_default_threshold or DEFAULT_THRESHOLD,
            default_keep_pct=self._specprefill_default_keep_pct or DEFAULT_KEEP_RATE,
        )
        if plan is None:
            return

        from .specprefill.draft import run_specprefill_draft_scoring

        run_specprefill_draft_scoring(
            request=request,
            plan=plan,
            draft_model=self._specprefill_draft_model,
            draft_prefix_cache=(
                None if request.bypass_prefix_cache else self._draft_prefix_cache
            ),
            model_id=self.config.model_name,
            prefill_step_size=self.config.prefill_step_size,
            stream=self._stream,
            extract_cache_states=self._extract_cache_states,
            sync_and_clear_cache=lambda: Scheduler._clear_cache(self),
            log=logger,
            use_hot_cache=not self._bypass_hot_cache_under_pressure(),
        )

    def _cleanup_specprefill(self, request_id: str) -> None:
        """Clean up SpecPrefill RoPE patches when a request finishes."""
        if self._specprefill_active_request_id == request_id:
            from .patches.specprefill import cleanup_rope

            cleanup_rope(self.model)
            self._specprefill_active_request_id = None
            logger.debug(
                f"SpecPrefill: RoPE restored for finished request {request_id}"
            )

    def _trim_prompt_cache_for_generation(self, cache_list: list[Any]) -> bool:
        """Trim each cache layer by one token for exact-hit generation kickoff."""
        return self._trim_prompt_cache_by_tokens(cache_list, 1)

    def _trim_prompt_cache_by_tokens(self, cache_list: list[Any], n: int) -> bool:
        """Trim each cache layer by n tokens."""
        if not cache_list:
            return False
        if n <= 0:
            return True

        for cache_obj in cache_list:
            if not self._trim_cache_tree_by_tokens(cache_obj, n):
                return False
        return True

    def _trim_cache_tree_by_one(self, cache_obj: Any) -> bool:
        """Trim one token from cache object (recursively for CacheList)."""
        return self._trim_cache_tree_by_tokens(cache_obj, 1)

    def _trim_cache_tree_by_tokens(self, cache_obj: Any, n: int) -> bool:
        """Trim n tokens from cache object (recursively for CacheList)."""
        sub_caches = getattr(cache_obj, "caches", None)
        if isinstance(sub_caches, (list, tuple)):
            return all(
                self._trim_cache_tree_by_tokens(sub_cache, n)
                for sub_cache in sub_caches
            )

        trim_fn = getattr(cache_obj, "trim", None)
        if not callable(trim_fn):
            return False

        try:
            trimmed = trim_fn(n)
            if trimmed is None:
                return True
            return int(trimmed) >= n
        except Exception:
            return False

    def _cache_tree_has_class_name(
        self,
        cache_obj: Any,
        class_names: frozenset[str],
    ) -> bool:
        """Return True when a cache tree contains one of the named cache classes."""
        if type(cache_obj).__name__ in class_names:
            return True
        sub_caches = getattr(cache_obj, "caches", None)
        if isinstance(sub_caches, (list, tuple)):
            return any(
                self._cache_tree_has_class_name(sub_cache, class_names)
                for sub_cache in sub_caches
            )
        return False

    def _align_minimax_m3_partial_cache_to_prefill_step(
        self,
        request: "Request",
    ) -> bool:
        """Align MiniMax M3 partial hits to external prefill chunk boundaries."""
        cache_list = request.prompt_cache
        block_table = request.block_table
        prompt_tokens = request.prompt_token_ids or []
        if not cache_list or block_table is None or not block_table.block_ids:
            return False
        if block_table.num_tokens <= 0 or block_table.num_tokens >= len(prompt_tokens):
            return False

        minimax_m3_names = frozenset({"MiniMaxM3KVCache"})
        has_minimax_m3 = any(
            self._cache_tree_has_class_name(cache_obj, minimax_m3_names)
            for cache_obj in cache_list
        )
        if not has_minimax_m3:
            return False

        block_size = int(getattr(self.config, "paged_cache_block_size", 0) or 0)
        prefill_step = int(getattr(self.config, "prefill_step_size", 0) or 0)
        if block_size <= 0 or prefill_step <= block_size:
            return False

        aligned_tokens = (block_table.num_tokens // prefill_step) * prefill_step
        aligned_tokens = (aligned_tokens // block_size) * block_size
        if aligned_tokens <= 0 or aligned_tokens >= block_table.num_tokens:
            return False

        target_block_count = 0
        target_tokens = 0
        for block_id in block_table.block_ids:
            block = (
                self.paged_cache_manager.allocated_blocks.get(block_id)
                if self.paged_cache_manager is not None
                else None
            )
            token_count = int(getattr(block, "token_count", block_size) or block_size)
            if target_tokens + token_count > aligned_tokens:
                break
            target_tokens += token_count
            target_block_count += 1

        if target_tokens != aligned_tokens:
            logger.debug(
                "MiniMax M3 partial cache alignment skipped for %s: cannot align "
                "block table from %d to %d tokens",
                request.request_id,
                block_table.num_tokens,
                aligned_tokens,
            )
            return False

        trim_tokens = block_table.num_tokens - aligned_tokens
        if not self._trim_prompt_cache_by_tokens(cache_list, trim_tokens):
            logger.debug(
                "MiniMax M3 partial cache alignment skipped for %s: cache trim "
                "by %d tokens failed",
                request.request_id,
                trim_tokens,
            )
            return False

        dropped_block_ids = block_table.block_ids[target_block_count:]
        if self.paged_cache_manager is not None:
            for block_id in dropped_block_ids:
                self.paged_cache_manager.free_block(block_id)
        block_table.block_ids = block_table.block_ids[:target_block_count]
        block_table.num_tokens = aligned_tokens

        logger.info(
            "MiniMax M3 partial cache aligned to prefill step for %s: "
            "%d -> %d tokens, dropped %d block(s)",
            request.request_id,
            aligned_tokens + trim_tokens,
            aligned_tokens,
            len(dropped_block_ids),
        )
        return True

    def _remove_uid_from_active_batch(self, uid: int) -> None:
        """Remove UID from BatchGenerator safely.

        vlm_mtp uses negative uids that BatchGenerator never sees; the
        per-uid generator state is owned by ``_vlm_mtp_active`` and gets
        dropped when ``_step_vlm_mtp`` marks the entry finished.
        """
        if uid < 0:
            return
        if self.batch_generator is None:
            return

        # remove() filters the batch KV caches with lazy views; keep those
        # views on the engine stream. A worker-default-stream view inside the
        # next decode step's eval graph adds a cross-stream fence that can
        # wait forever on macOS 26 and wedge the engine (#2235, same class as
        # the prefill chunk fix for #2183/#2197).
        with mx.stream(self._stream):
            self.batch_generator.remove([uid])

    def _check_pending_aborts_for_uids(self, uids: list[int]) -> list[int]:
        """Return UIDs that have pending aborts.

        Called during prefill to detect aborted
        requests between chunks. GIL guarantees thread-safe reads of
        _pending_abort_ids from the executor thread.
        """
        if not self._pending_abort_ids:
            return []
        aborted = []
        for uid in uids:
            request_id = self.uid_to_request_id.get(uid)
            if request_id and request_id in self._pending_abort_ids:
                aborted.append(uid)
        return aborted

    def abort_request(self, request_id: str, keep_cache: bool = False) -> bool:
        """
        Enqueue a request for deferred abort.

        The actual abort is processed at the start of the next step() call,
        ensuring thread safety with the hybrid executor pattern. CPython GIL
        guarantees set.add() is atomic.

        Args:
            request_id: The request ID to abort
            keep_cache: Store the computed prefix first, so a client that
                cancels and resends the prompt resumes from it.

        Returns:
            True (abort is always enqueued)
        """
        if keep_cache:
            self._abort_keep_cache_ids.add(request_id)
        self._pending_abort_ids.add(request_id)
        logger.debug(f"Enqueued deferred abort for request {request_id}")
        return True

    def _process_pending_aborts(self) -> None:
        """Drain and process pending abort requests.

        Called from step() to ensure aborts are processed in the same
        execution context as generation (thread-safe).
        """
        while self._pending_abort_ids:
            request_id = self._pending_abort_ids.pop()
            self._do_abort_request(request_id)

    def _cleanup_prefill_abort_request(
        self, request: "Request", temp_uid: int | None = None
    ) -> None:
        """Finish cleanup for a request aborted while it was being prefetched.

        External prefill removes the request from ``waiting`` before it has a
        real BatchGenerator UID. If a client abort arrives at that point, the
        normal next-step deferred abort can be stranded because ``has_requests``
        no longer sees queued work. Finish it synchronously on the scheduler
        thread instead.
        """
        if temp_uid is not None:
            self.uid_to_request_id.pop(temp_uid, None)
            self.request_id_to_uid.pop(request.request_id, None)

        self._pending_abort_ids.discard(request.request_id)
        self._do_abort_request(request.request_id)

    def request_idle_reclaim(self) -> None:
        """Enqueue a between-turn Metal reclaim (thread-safe, no Metal touch).

        Called by ProcessMemoryEnforcer (asyncio thread) when memory pressure
        is hard but every loaded model is pinned and no load is in progress —
        the case where there is nothing to evict. Setting the flag is
        GIL-atomic; the actual ``_sync_and_clear_cache`` runs on the inference
        thread when step() drains it, and only when the scheduler is idle.
        The request stays pending across busy steps and counts as work for
        ``has_requests()``, so an otherwise-idle engine loop keeps stepping
        until the reclaim runs.
        """
        self._pending_reclaim_request = True

    def request_pressure_reclaim(self) -> None:
        """Enqueue a hard-pressure Metal cache clear (thread-safe, no Metal touch).

        Called by ProcessMemoryEnforcer on the asyncio thread when memory
        pressure is hard. Setting the flag is GIL-atomic; the actual
        ``_sync_and_clear_cache`` runs on the inference thread at the next
        step() boundary (see the periodic-cleanup block), which synchronizes
        in-flight GPU work before clearing — so it is safe even while requests
        are decoding, unlike the idle-gated ``request_idle_reclaim``.
        ``has_work`` reports True while this is pending so an otherwise-idle
        engine keeps stepping until the clear fires.
        """
        self._pending_pressure_clear = True

    def request_memory_requeue(self) -> int:
        """Ask the inference thread to store and requeue every live request.

        Called by ProcessMemoryEnforcer on the asyncio thread in place of an
        abort-all at hard pressure. Returns how many requests are kept: the
        live ones it will requeue, or the waiting ones when none has left the
        queue. 0 means they cannot all be kept and the caller aborts as
        before. Only flags and GIL-atomic reads happen here.
        """
        if self._pending_memory_requeue:
            return len(self.running) + len(self.prefilling)
        try:
            live = [*self.running.values(), *self.prefilling]
            unfinished = [r for r in self.requests.values() if not r.is_finished()]
            queued = {r.request_id for r in self.waiting}
        except RuntimeError:  # The inference thread changed a queue mid-read.
            return 0
        if queued and all(r.request_id in queued for r in unfinished):
            return len(queued)
        if not self._memory_requeue_storage_ready():
            return 0
        # A lone request is re-admitted at once and needs the same memory.
        if len(live) < 2 or any(self._memory_requeue_blocker(r) for r in live):
            return 0
        self._pending_memory_requeue = True
        return len(live)

    def _row_local_decode_needs_clear(self) -> bool:
        if not self._prefill_memory_guard or self._memory_limit_bytes <= 0:
            return False
        if self._deferred_clear_at is not None:
            return False
        batch = getattr(self.batch_generator, "_generation_batch", None)
        if batch is None or len(batch.uids) < 2:
            return False
        pool = mx.get_cache_memory()
        if pool < self._CHUNK_BACKPRESSURE_FLOOR_BYTES:
            return False
        if mx.get_active_memory() + pool < self._memory_limit_bytes:
            return False
        return any(
            getattr(layer, "_omlx_row_local_kv", False) is True
            for layer in batch.prompt_cache
        )

    def _consume_pressure_clear(self) -> bool:
        """Retire a pending hard-pressure clear (inference-thread side).

        Unlike ``_process_pending_reclaim`` this is deliberately NOT
        idle-gated: it feeds the step-boundary ``_sync_and_clear_cache``,
        which synchronizes in-flight work before clearing — the same ordering
        the shipped periodic clear relies on — so draining while requests are
        running is safe. One-shot: consuming clears the flag.
        """
        if not self._pending_pressure_clear:
            return False
        self._pending_pressure_clear = False
        self._kept_turn_cache = None
        return True

    def _process_pending_reclaim(self) -> None:
        """Drain a deferred idle reclaim request (inference-thread side).

        Only reclaims when truly idle (no running / prefilling / waiting work)
        so we never clear Metal buffers an in-flight decode or prefill still
        references. A request that lands while the scheduler is busy stays
        pending for a later step instead of being consumed: the enforcer only
        re-issues it at hard pressure, so a dropped request can strand the
        server wedged, with a footprint above the prefill admission cap but
        below the hard line (issue #2179). The flag is cleared before the
        reclaim runs so a failing reclaim cannot re-fire forever.
        """
        if not self._pending_reclaim_request and not self._kept_turn_cache_expired():
            return
        if self.running or self.prefilling or self.waiting:
            return
        self._pending_reclaim_request = False
        before = self._current_usage_bytes()
        # Wrapped in try-except because this can be the first step after an
        # engine-loop error recovery, when Metal may already be in an error
        # state -- mx.synchronize() / mx.clear_cache() can throw a C++
        # exception that causes SIGABRT if uncaught (#435). The flag is
        # already cleared, so a failing reclaim cannot re-fire.
        try:
            after = self._reclaim_prefill_headroom()
        except Exception as e:
            logger.warning(f"Idle reclaim failed: {e}")
            return
        logger.info(
            "Idle reclaim: trimmed Metal transients between turns "
            "(%.1fGB -> %.1fGB)",
            before / 1024**3,
            after / 1024**3,
        )

    def _do_abort_request(
        self, request_id: str, *, allow_cache_store: bool = True
    ) -> bool:
        """
        Actually abort a request. Must be called from the step() context.

        Args:
            request_id: The request ID to abort
            allow_cache_store: False during reset, after the store-worker barrier.

        Returns:
            True if request was found and aborted, False otherwise
        """
        keep_cache = allow_cache_store and request_id in self._abort_keep_cache_ids
        self._abort_keep_cache_ids.discard(request_id)
        request = self.requests.get(request_id)
        if request is None:
            return False

        # A finished request remains in self.requests while its async
        # store_cache worker owns boundary snapshots and cache buffers. Do not
        # run abort cleanup concurrently with that worker: the normal deferred
        # drain will release the batch row, snapshots, and Request once the
        # future completes. If it completed between steps, drain it now before
        # deciding whether there is anything left to abort.
        store_future = self._inflight_store_futures.get(request_id)
        if store_future is not None:
            if not store_future.done():
                logger.debug(
                    "Deferring abort cleanup for %s until async store_cache completes",
                    request_id,
                )
                return False
            self._drain_pending_async_removes()
            request = self.requests.get(request_id)
            if request is None:
                return False

        keep_cache = keep_cache and self._abort_keeps_cache(request)
        if (
            keep_cache
            and request_id in self.running
            and self.request_id_to_uid.get(request_id, -1) >= 0
        ):
            # Store the prompt as a finished request does; the row leaves the
            # batch once that store completes.
            request.set_finished(RequestStatus.FINISHED_ABORTED)
            self._cleanup_finished({request_id})
            return True

        self._clear_request_admission_bookkeeping(request_id)

        # Remove from waiting queue
        if request.status == RequestStatus.WAITING:
            try:
                self.waiting.remove(request)
            except ValueError:
                pass

        # Remove from chunked-prefill queue (if mid-prefill)
        store_future = None
        # An external prefill extracts its progress at the abort point, before
        # it drops the cache; see _do_external_prefill.
        prepared = getattr(request, "_abort_store_prepared", None)
        request._abort_store_prepared = None
        if request_id in self._prefill_states:
            state = self._prefill_states.pop(request_id, None)
            if keep_cache and state is not None:
                prepared = self._prepare_abort_prefill_store(request, state.cache)
            self.prefilling = deque(
                r for r in self.prefilling if r.request_id != request_id
            )
        elif keep_cache and prepared is None and request.prompt_cache is not None:
            prepared = self._prepare_abort_prefill_store(request, request.prompt_cache)
        if keep_cache and prepared is not None:
            store_future = self._submit_abort_store(request, prepared)

        # Remove from running (BatchGenerator)
        if request.request_id in self.request_id_to_uid:
            uid = self.request_id_to_uid[request.request_id]
            # Synchronize in-flight GPU work before modifying batch state.
            # batch_generator.remove() triggers lazy KV cache array slicing
            # that replaces references to arrays still used by in-flight
            # Metal command buffers.  Without this barrier the Metal driver
            # can hit 'completeMemory() prepare count underflow'.
            _safe_sync_stream(self._stream)
            self._remove_uid_from_active_batch(uid)
            if hasattr(self.model, "unregister_rope_delta"):
                self.model.unregister_rope_delta(uid)
            if uid < 0:
                mtp_state = self._vlm_mtp_active.pop(uid, None)
                if mtp_state is not None:
                    close = getattr(mtp_state.generator, "close", None)
                    if callable(close):
                        close()
            _unregister_uid_row(self.model, uid)
            del self.uid_to_request_id[uid]
            del self.request_id_to_uid[request.request_id]

        if request_id in self.running:
            del self.running[request_id]

        # Restore RoPE if this was the active specprefill request. Aborted
        # requests never flow through _cleanup_finished, so without this the
        # wrapper leaks and the specprefill guard defers all other requests
        # forever (#766).
        self._cleanup_specprefill(request_id)

        # Release blocks for eviction (same as _cleanup_finished). A prefill
        # store in flight releases them itself when it completes.
        if self.paged_cache_manager is not None and store_future is None:
            block_table = (
                self.paged_cache_manager.detach_block_table(request_id)
                or request.block_table
            )
            if block_table:
                released = self.paged_cache_manager.release_for_eviction(
                    block_table.block_ids
                )
                if released > 0:
                    logger.debug(
                        f"Released {released} blocks for eviction on abort "
                        f"(request {request_id})"
                    )

        # Clear request entry from block_aware_cache
        if self.block_aware_cache is not None and store_future is None:
            self.block_aware_cache.clear_request_entry(request_id)

        # Clean up streaming detokenizer to prevent state contamination
        self._cleanup_detokenizer(request_id)

        # Clean up protocol-specific output parser session
        self._cleanup_output_parser_session(request_id)

        # Clean up VLM adapter state to prevent contamination
        if hasattr(self.model, "clear_vlm_position_state"):
            self.model.clear_vlm_position_state()
        if hasattr(self.model, "clear_pending_embeddings"):
            self.model.clear_pending_embeddings()

        # Drop any boundary snapshot for this request. A store in flight may
        # still read the on-disk snapshots; the async drain removes them.
        self._boundary_cache_snapshots.pop(request_id, None)
        if self._boundary_snapshot_store is not None and store_future is None:
            self._boundary_snapshot_store.cleanup_request(request_id)

        # Remove from prefill progress tracker.
        get_prefill_tracker().remove(request_id)

        # Mark as aborted
        request.set_finished(RequestStatus.FINISHED_ABORTED)
        self.finished_req_ids.add(request_id)

        # Remove from requests dict and clear cache references to release
        # MLX arrays promptly (mirrors _cleanup_finished behavior).
        # _cleanup_request (engine_core) no longer calls remove_finished_request,
        # so this is the single cleanup point for aborted requests. With a store
        # in flight the async drain pops it instead.
        if store_future is None:
            req_to_remove = self.requests.pop(request_id, None)
            if req_to_remove is not None:
                req_to_remove._extracted_cache = None
                req_to_remove.prompt_cache = None

        # Schedule the deferred Metal clear that _cleanup_finished would have
        # scheduled: aborts free KV/activation arrays into MLX's buffer pool
        # just like normal finishes, and without a clear an abort burst
        # followed by idle leaves the pooled bytes resident until the next
        # admission-time or enforcer reclaim (#2179 residue). has_requests()
        # counts the pending clear, so an idle engine loop keeps stepping
        # until it fires.
        self._schedule_deferred_metal_clear()

        logger.debug(f"Aborted request {request_id}")
        return True

    def _abort_keeps_cache(self, request: "Request") -> bool:
        """Whether a client cancel stores the request's computed prefix."""
        return (
            self.block_aware_cache is not None
            and not self._admission_paused
            and not getattr(request, "skip_cache_store", False)
            and request.specprefill_indices is None
            and not self._model_has_unreconstructible_cache()
        )

    def _convert_dropped_prefill_cache(self, prompt_cache: list[Any]) -> None:
        """Give a partial prefill cache the TurboQuant layout of stored blocks.

        Converts in place, the same way a finished prefill is converted, so
        only use it on a cache that is dropped after the store.
        """
        if self._turboquant_kv_bits is not None and self._turboquant_eligible(
            prompt_cache
        ):
            self._apply_turboquant_kv_convert(prompt_cache)

    def _prepare_abort_prefill_store(
        self, request: "Request", prompt_cache: list[Any]
    ) -> tuple[list[int], list[Any], Any, Any] | None:
        """Extract a cancelled prefill's progress for an off-thread store."""
        if self._store_cache_executor is None:
            return None
        request_id = request.request_id
        tokens = list(request.prompt_token_ids[: _cache_base_sizes(prompt_cache)])
        try:
            _safe_sync_stream(self._stream)
            self._convert_dropped_prefill_cache(prompt_cache)
            return self._prepare_live_cache_store(request_id, prompt_cache, tokens)
        except Exception as e:
            if is_command_buffer_error(e):
                raise
            logger.debug("Cancelled prefill store skipped for %s: %s", request_id, e)
            return None

    def _submit_abort_store(
        self, request: "Request", prepared: tuple[list[int], list[Any], Any, Any]
    ) -> Any:
        """Store a cancelled request's extracted progress off-thread."""
        request_id = request.request_id
        tokens, cache_to_store, model_cache_config, snapshots = prepared
        gate = self._store_cache_gate
        if gate is not None:
            gate.note_submitted()
        try:
            future = self._store_cache_executor.submit(
                self._async_store_cache_worker,
                request_id,
                tokens,
                cache_to_store,
                model_cache_config,
                snapshots,
                request.vlm_extra_keys_for_cache,
                request.vlm_extra_key_token_start_for_cache,
                request.vlm_extra_key_ranges_for_cache,
                not self._bypass_hot_cache_under_pressure(),
            )
        except BaseException:
            if gate is not None:
                gate.note_done()
            raise
        self._inflight_store_futures[request_id] = future
        self._inflight_store_info[request_id] = _InflightStoreInfo(
            tokens=list(tokens),
            extra_keys=request.vlm_extra_keys_for_cache,
            extra_key_token_start=request.vlm_extra_key_token_start_for_cache,
            extra_key_ranges=request.vlm_extra_key_ranges_for_cache,
            extra_tail_len=(
                getattr(snapshots, "extra_tail_token_count", None) or 0
            ),
        )
        # No batch row: the drain only waits for the store, then cleans up.
        self._pending_async_removes.append((None, request_id, future))
        return future

    def has_requests(self) -> bool:
        """Check if there are any pending or running requests.

        Also returns True when a deferred Metal cache clear or an
        enforcer-requested idle reclaim is pending, or a kept turn cache has
        expired, so that the engine loop keeps calling step() until they fire.
        Without this, an idle server would never reach the target step and
        stale buffers would accumulate indefinitely.
        """
        return bool(
            self.waiting
            or self.prefilling
            or self.running
            or self._pending_async_removes
            or self._deferred_clear_at is not None
            or self._pending_reclaim_request
            or self._pending_pressure_clear
            or self._kept_turn_cache_expired()
        )

    def has_pending_route_preflight_cleanup(self) -> bool:
        """Return whether finished-request memory is still being reclaimed.

        Route-level preflight uses this read-only signal to avoid turning a
        temporary footprint into a final HTTP 400. The engine loop remains the
        sole owner of async-remove draining and deferred Metal cache clearing.
        Active requests are intentionally not included: their memory is live
        and must remain charged to a concurrent admission.
        """
        return bool(
            self._pending_async_removes or self._deferred_clear_at is not None
        )

    def route_preflight_store_timeout_s(self) -> float:
        """Use the scheduler's store admission budget only during an async store."""
        return (
            self._STORE_CACHE_ADMISSION_STALL_TIMEOUT_S
            if self._pending_async_removes
            else 0.0
        )

    def route_preflight_usage_is_stale(self) -> bool:
        """Return whether the cached MLX sample predates this preflight.

        A fully idle scheduler has no step boundary at which to refresh the
        executor-owned sample. The timestamp lets route preflight distinguish
        that case from genuinely resident memory before evicting or rejecting.
        """
        return (
            time.monotonic() - self._last_mlx_active_memory_at
            >= _MLX_ACTIVE_MEMORY_SAMPLE_STALE_S
        )

    def refresh_route_preflight_usage(self) -> int:
        """Publish a fresh MLX memory sample for route-level retry.

        The engine wrapper dispatches this method to the owning MLX executor;
        it must not be called directly from the asyncio event-loop thread.
        """
        return self._current_usage_bytes()

    def _refresh_generation_overflow_recovery_ids(self) -> None:
        """Drop serial-retry markers once the affected requests leave the scheduler."""
        if not (self._generation_overflow_recovery_ids or self._memory_requeue_ids):
            return
        active_ids = set(self.running)
        active_ids.update(request.request_id for request in self.waiting)
        active_ids.update(request.request_id for request in self.prefilling)
        self._generation_overflow_recovery_ids.intersection_update(active_ids)
        self._memory_requeue_ids.intersection_update(active_ids)

    def _effective_max_num_seqs(self) -> int:
        """Current admission cap, narrowed for models that require serial decode."""
        self._refresh_generation_overflow_recovery_ids()
        if (
            self._serialize_requests
            or self._generation_overflow_recovery_ids
            or self._memory_requeue_ids
        ):
            return 1
        return max(1, self.config.max_num_seqs)

    def _drop_boundary_snapshots_for_request(self, request_id: str) -> None:
        """Release a failed request's boundary snapshots (RAM and SSD).

        The in-memory dict values can hold live mx.arrays (the SSD-store
        fallback path), and the store keeps a per-request snapshot dir on
        disk. Both are normally released in _cleanup_finished; error paths
        must do the same or every failure strands a snapshot set until
        process exit (#3226).
        """
        self._boundary_cache_snapshots.pop(request_id, None)
        if self._boundary_snapshot_store is not None:
            try:
                self._boundary_snapshot_store.cleanup_request(request_id)
            except Exception as e:
                logger.debug(
                    "Boundary snapshot store cleanup failed for %s: %s",
                    request_id,
                    e,
                )

    def fail_all_requests(self, keep_waiting: bool = False) -> list[str]:
        """Remove running and waiting requests after unrecoverable error.

        Used as a safety net by engine_core when step() raises an
        unexpected exception, to prevent infinite loops.

        Only resets batch_generator (not full cache) because this method
        is called for non-corruption errors — corruption is already
        handled inside step().

        Args:
            keep_waiting: Leave queued requests that never started a prefill
                or decode. At least one request is removed either way.

        Returns:
            List of failed request IDs.
        """
        kept: list[Request] = []
        if keep_waiting:
            kept = [
                request
                for request in self.waiting
                if request.prefill_started_at is None
                and request.generation_started_at is None
            ]
            unfinished = self.requests.keys() - self._inflight_store_futures.keys()
            if unfinished.issubset(request.request_id for request in kept):
                del kept[:1]
        kept_ids = {request.request_id for request in kept}
        failed_ids: list[str] = []
        for request_id in list(self.running):
            failed_ids.append(request_id)
            req = self.requests.pop(request_id, None)
            self._clear_request_admission_bookkeeping(request_id)
            if req is not None:
                req._extracted_cache = None
                req.prompt_cache = None
        self.running.clear()
        for request in list(self.prefilling):
            failed_ids.append(request.request_id)
            req = self.requests.pop(request.request_id, None)
            self._clear_request_admission_bookkeeping(request.request_id)
            if req is not None:
                req._extracted_cache = None
                req.prompt_cache = None
        self.prefilling.clear()
        self._prefill_states.clear()
        for request in list(self.waiting):
            if request.request_id in kept_ids:
                continue
            failed_ids.append(request.request_id)
            req = self.requests.pop(request.request_id, None)
            self._clear_request_admission_bookkeeping(request.request_id)
            if req is not None:
                req._extracted_cache = None
                req.prompt_cache = None
        self.waiting.clear()
        self.waiting.extend(kept)
        # Catch in-flight orphans: a request popped from self.waiting but
        # not yet added to self.running (or self.prefilling) sits as a
        # local in _schedule_waiting. If _do_external_prefill raises, the
        # request is unreachable through the three queues but still lives
        # in self.requests (and the engine_core collector / finished_event
        # for its id is still waiting). Without this pass, fail_all_requests
        # returns an incomplete list and the HTTP request hangs forever.
        #
        # Exclude finished requests still awaiting async cache-store cleanup
        # (those have an entry in ``_inflight_store_futures`` — see
        # ``_cleanup_finished`` line ~5267). They have already emitted a
        # ``finished=True`` output to their collector; ``_drain_pending_async_removes``
        # pops them from ``self.requests`` after the store future completes.
        # Failing them here would append an error output that wins over the
        # success for non-streaming ``generate()`` callers (engine_core
        # returns the last queued output).
        for request_id in list(self.requests):
            if request_id in self._inflight_store_futures or request_id in kept_ids:
                continue
            failed_ids.append(request_id)
            req = self.requests.pop(request_id, None)
            self._clear_request_admission_bookkeeping(request_id)
            if req is not None:
                req._extracted_cache = None
                req.prompt_cache = None
        # Clear stale uid mappings for every failed id. Running requests hold
        # real uids; the in-flight orphan above holds the temp_uid assigned at
        # _schedule_waiting (id(request)) that its success-path cleanup never
        # reached. batch_generator is reset below, so these mappings are dead
        # either way. failed_ids excludes _inflight_store_futures ids, so the
        # async-cleanup uids that _drain_pending_async_removes still needs are
        # left intact.
        for rid in failed_ids:
            uid = self.request_id_to_uid.pop(rid, None)
            if uid is not None:
                self.uid_to_request_id.pop(uid, None)
        self._generation_overflow_recovery_ids.difference_update(failed_ids)
        # Drop boundary snapshots and paged-cache reservations for every
        # failed request. Without this, each engine-loop failure strands a
        # full per-request snapshot set (live mx.arrays for the in-memory
        # fallback, orphaned snapshot dirs on SSD) and its block refs until
        # process exit — a Metal buffer/byte ratchet across failures (#3226).
        # failed_ids excludes _inflight_store_futures ids, so snapshots the
        # async store worker still reads are left intact.
        for rid in failed_ids:
            self._cleanup_specprefill(rid)
            self._drop_boundary_snapshots_for_request(rid)
            self._release_paged_cache_for_request(rid)
        # Reset batch generator only (cache is not corrupted). Every row dies
        # with it; survivors re-register at re-insert.
        _unregister_uid_rows_for_model(self.model)
        self.batch_generator = None
        self._current_sampler_params = None
        # Reclaim fragmented Metal buffers after generation failure.
        # Without this, subsequent requests may hit the same resource
        # limit even though Python references have been cleared.
        # Wrapped in try-except because Metal may already be in an error
        # state — mx.synchronize() or mx.clear_cache() can throw a C++
        # exception that causes SIGABRT if uncaught (#435).
        try:
            Scheduler._clear_cache(self)
        except Exception as e:
            logger.warning(f"Metal cache clear failed during error recovery: {e}")
        # Requests failed mid-prefill leave PrefillProgressTracker entries
        # behind (auto-removal only fires at processed >= total). The local
        # RuntimeError handlers in the prefill paths cover the common memory
        # errors (#1405), but any other exception type bubbles up here and
        # would leak a phantom "PP" row on the dashboard.
        tracker = get_prefill_tracker()
        for rid in failed_ids:
            tracker.remove(rid)
        self._publish_admin_snapshot()
        return failed_ids

    def get_num_waiting(self) -> int:
        """Get number of waiting requests."""
        return len(self.waiting)

    def get_num_running(self) -> int:
        """Get number of running requests."""
        return len(self.running)

    def _num_admitted_requests(self) -> int:
        """Return requests already occupying scheduler capacity."""
        return len(self.running) + len(self.prefilling)

    def _preflight_memory_check(
        self, request: "Request"
    ) -> "_PreflightRejection | None":
        """
        Estimate whether prefill would exceed memory limits.

        Computes worst-case peak memory for the last prefill chunk
        (model weights + KV cache + SDPA activation/scratch) and rejects
        if it would exceed the hard limit.

        Mirrors MLX SDPA dispatch closely enough that unsupported prefill
        head dimensions are charged for the unfused fp32 score matrix.

        Returns:
            ``_PreflightRejection`` carrying the message + numeric
            estimated / limit bytes if the request should be rejected,
            otherwise ``None``. The structured return lets the server
            layer populate ``PrefillMemoryExceededError.estimated_bytes``
            / ``limit_bytes`` without parsing the human string.
        """
        if not self._prefill_memory_guard:
            return None
        if self._memory_hard_limit_bytes <= 0:
            return None
        if self.memory_monitor is None:
            return None

        # A requeued request prefills its folded output as part of the prompt.
        prompt_tokens = request.num_prompt_tokens + _request_count(
            request, "requeued_output_tokens"
        )
        cached_tokens = request.cached_tokens or 0

        # A request paused mid-prefill for an eviction attempt resumes its own
        # prefill. Usage now includes that progress, so re-admitting it against
        # the full prompt rejects prompts that fit. The chunk guard, sizer and
        # enforcer still protect the rest of the prefill.
        if getattr(request, "_prefill_resumed", False) is True:
            request._prefill_resumed = False
            if request.prompt_cache is not None:
                return None

        # A request resumed after an eviction pause keeps its prompt cache.
        # Capacity reserved there already holds part of the KV priced below.
        current = max(
            0,
            self._current_usage_bytes()
            - _reserved_spare_bytes(
                getattr(request, "prompt_cache", None), prompt_tokens
            ),
        )
        est = self._admission_estimate(
            num_prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            current=current,
        )
        if est is None:
            return self._join_wait(request, prompt_tokens, current, current)

        hard_limit = self._admission_limit_bytes()
        peak = est.kv_exact + est.transient
        outlasts_rows = request.join_waited and (
            self.running or self.prefilling or self._pending_async_removes
        )

        if est.estimated > hard_limit:
            if outlasts_rows:
                return _JOIN_WAIT
            # Try LRU eviction first (upstream's predictive-throttle
            # path): if eviction can free enough headroom this raises
            # ``_PrefillEvictionNeeded`` and the request is paused for
            # retry. If eviction can't help (already retried, no idle
            # models), the call is a no-op and we fall through to the
            # typed rejection.
            self._raise_prefill_eviction_if_available(
                request_id=request.request_id,
                current=current,
                target_cap=hard_limit,
                predicted_transient=peak,
                requested_tokens=est.floor_chunk,
                reason="prefill_preflight",
            )

            message = self._format_rejection_message(
                estimated=est.estimated,
                current=current,
                peak=peak,
                hard_limit=hard_limit,
            )
            return _PreflightRejection(
                message=message,
                estimated_bytes=int(est.estimated),
                limit_bytes=int(hard_limit),
            )
        safety_rejection = self._preflight_safety_rejection(
            est=est,
            current_usage_bytes=current,
        )
        if safety_rejection is not None:
            if outlasts_rows:
                return _JOIN_WAIT
            self._raise_prefill_eviction_if_available(
                request_id=request.request_id,
                current=current,
                target_cap=safety_rejection.limit_bytes,
                predicted_transient=max(
                    0, int(safety_rejection.estimated_bytes) - int(current)
                ),
                requested_tokens=est.floor_chunk,
                reason="prefill_safety_cap",
            )
            return safety_rejection
        return self._join_wait(request, prompt_tokens, current, est.estimated)

    def _join_wait(
        self, request: Request, prompt_tokens: int, current: int, estimated: int
    ) -> _PreflightRejection | None:
        join_bytes = self._join_growth_bytes(prompt_tokens)
        limit = min(self._admission_limit_bytes(), self._prefill_abort_cap())
        if not join_bytes or estimated + join_bytes <= limit:
            return None
        if not request.join_waited:
            request.join_waited = True
            self._raise_prefill_eviction_if_available(
                request_id=request.request_id,
                current=current,
                target_cap=limit,
                predicted_transient=estimated + join_bytes - current,
                requested_tokens=prompt_tokens,
                reason="batch_kv_join",
            )
        return _JOIN_WAIT

    def _join_growth_bytes(self, prompt_tokens: int) -> int:
        running = [
            r
            for r in self.running.values()
            if r.batch_uid not in self._vlm_mtp_active
        ]
        lengths = [r.num_tokens for r in (*running, *self.prefilling)]
        if not lengths:
            return 0
        rows, width = len(lengths) + 1, max(prompt_tokens, *lengths)
        if any(
            hasattr(c, "unpadded_rows") and c.unpadded_rows(rows, width)
            for c in _iter_leaf_caches(make_prompt_cache(self.model))
        ):
            return 0
        generation = self.batch_generator._generation_batch
        banked = sum(r.num_tokens for r in running if r.batch_uid in generation.uids)
        pending = [
            (r.num_tokens, r.num_tokens - 1)
            for r in running
            if r.batch_uid not in generation.uids
        ]
        pending.extend(
            (r.num_tokens, _prefill_cache_cells(self._prefill_states[r.request_id]))
            for r in self.prefilling
        )
        cells = join_growth_cells(
            _iter_leaf_caches(generation.prompt_cache),
            lengths,
            prompt_tokens,
            banked_cells=banked,
            pending_rows=pending,
        )
        return int(self.memory_monitor.estimate_prompt_kv_bytes(cells, chunk_tokens=1))

    def _admission_estimate(
        self,
        *,
        num_prompt_tokens: int,
        cached_tokens: int,
        current: int,
    ) -> _AdmissionEstimate | None:
        """Deterministic admission estimate shared by every preflight path.

        One formula: ``current + kv_exact + transient`` where

        - ``kv_exact`` is the exact-shape resident KV this prefill will
          allocate (full-attention layers linear in new tokens, sliding
          window layers capped at window + floor_chunk - 1, MLA override,
          measured GDN/Mamba fixed state) — the part chunking cannot reduce,
        - ``transient`` is the floor-chunk charge at the full prompt kv_len,
          floored by the session's observed max chunk transient (chunk
          transients are size-invariant, so the throttle cannot get under
          it by shrinking).

        Charging the floor chunk instead of ``prefill_step_size`` is
        deliberate: when memory is tight the adaptive throttle runs the same
        prefill at ``prefill_min_chunk_tokens``, so admission must price the
        peak a throttled prefill actually produces — measured on gemma-4 at
        a 31.56GB ceiling, charging the full step rejected 80k tokens while
        60k ran to completion at 32-token chunks.

        Under speed priority the throttle never shrinks, so the charge
        chunk IS the widest step the prompt's schedule runs (see
        _admission_charge_tokens) — admission then only admits what
        completes at full-speed chunks, matching the regime the prefill
        will actually run in.

        Returns None when nothing can be estimated (no model info and no
        measurements yet); callers skip the check, as before.
        """
        monitor = self.memory_monitor
        if monitor is None:
            return None
        new_tokens = max(int(num_prompt_tokens) - max(int(cached_tokens), 0), 0)
        if new_tokens == 0:
            return None
        # External prefill evaluates prompt[0:N-1]; the final token is left
        # for BatchGenerator.insert(). Price the final real prefill chunk and
        # pass its *pre-chunk* context to _predicted_chunk_transient, which
        # adds the query width exactly once. Passing N-1 here used to add the
        # floor chunk twice (issue #2521).
        prefill_tokens = max(new_tokens - 1, 0)
        if prefill_tokens == 0:
            return None
        charge_tokens = Scheduler._admission_charge_tokens(self, prefill_tokens)
        floor_chunk = min(charge_tokens, prefill_tokens)
        kv_len = max(int(num_prompt_tokens) - 1 - floor_chunk, 0)
        kv_exact = int(
            monitor.estimate_resident_kv_bytes(new_tokens, chunk_tokens=floor_chunk)
        )
        gathered_core = self._qwen4_text_gathered_pricing(
            query_tokens=floor_chunk, cache_tokens=kv_len
        )
        transient = int(
            self._admission_transient_bound(
                floor_chunk, kv_len, gathered_core=gathered_core
            )
        )
        if kv_exact <= 0 and transient <= 0:
            return None
        return _AdmissionEstimate(
            kv_exact=kv_exact,
            transient=transient,
            floor_chunk=floor_chunk,
            kv_len=kv_len,
            estimated=int(current) + kv_exact + transient,
        )

    def _format_rejection_message(
        self,
        *,
        estimated: int,
        current: int,
        peak: int,
        hard_limit: int,
    ) -> str:
        """Build the prefill-rejection diagnostic.

        Identifies which of static / dynamic / metal_cap is binding so the
        message can steer the user to the right remedy (close apps for
        dynamic, raise sysctl for metal_cap, raise tier or reduce context
        for static). Component ceilings are propagated by
        ``ProcessMemoryEnforcer._propagate_memory_limit``; if a caller
        wired this scheduler outside that path the components stay 0 and
        we fall back to a generic message.

        The ladder itself lives in ``exceptions.describe_ceiling_binding``
        so engine-pool load refusals and DFlash's guard name the same
        binding ceiling and the same knob. ``hard_limit`` is the admission
        line: the binding ceiling minus the hot-cache reservation and the
        safety margin. The message names each part, because ``current``
        excludes the hot cache while the components include it.
        """
        hot_cache = getattr(self, "_memory_hot_cache_reserved_bytes", 0)
        binding_str, advice = describe_ceiling_binding(
            static=self._memory_static_ceiling_bytes,
            dynamic=self._memory_dynamic_ceiling_bytes,
            metal_cap=self._memory_metal_cap_bytes,
            metal_cap_raw=getattr(self, "_memory_metal_cap_raw_bytes", 0),
            tier=self._memory_guard_tier,
            current=current,
            fmt=format_bytes,
            tail=(
                ["lower hot_cache_max_size", "reduce context length"]
                if hot_cache > 0
                else "reduce context length"
            ),
            hot_cache=hot_cache,
        )
        scheduler_ceiling = self._memory_hard_limit_bytes
        parts = [f"{binding_str} ceiling {format_bytes(scheduler_ceiling + hot_cache)}"]
        if hot_cache > 0:
            parts.append(f"hot cache {format_bytes(hot_cache)}")
        if scheduler_ceiling > hard_limit:
            parts.append(
                f"safety margin {format_bytes(scheduler_ceiling - hard_limit)}"
            )

        return (
            f"Prefill would require ~{format_bytes(estimated)} peak "
            f"(current {format_bytes(current)} + KV+SDPA {format_bytes(peak)}) "
            f"but the prefill limit is {format_bytes(hard_limit)} "
            f"({' - '.join(parts)}). {advice}."
        )

    def preflight_or_raise(
        self,
        *,
        num_prompt_tokens: int,
        cached_tokens: int = 0,
        request_id: str | None = None,
    ) -> None:
        """Pre-StreamingResponse prefill memory check.

        Called from the engine's ``preflight_chat`` / ``preflight_completion``
        before the FastAPI route wraps the body in a ``StreamingResponse``,
        so the typed exception can be mapped to HTTP 400 by the registered
        handler. A no-op when the guard is disabled or the request fits.

        Mirrors the ``_preflight_memory_check`` math but takes token counts
        directly (no Request object) and raises instead of returning a
        message — the in-stream re-check inside ``_schedule_waiting``
        remains as defense-in-depth.
        """
        if not self._prefill_memory_guard:
            return
        if self._memory_hard_limit_bytes <= 0:
            return
        if self.memory_monitor is None:
            return

        current = self._current_usage_bytes(refresh_mlx_active=False)
        est = self._admission_estimate(
            num_prompt_tokens=num_prompt_tokens,
            cached_tokens=cached_tokens,
            current=current,
        )
        if est is None:
            return

        if not request_id:
            import uuid as _uuid

            request_id = f"preflight-{_uuid.uuid4().hex[:8]}"

        # Invariant: slots return at the next decode step, so they lend no room to KV.
        credit = min(self._releasable_offload_bytes(), est.transient)
        credit += self._releasable_hot_cache_credit(
            self._cached_prefix_bytes(cached_tokens)
        )
        admission_limit = self._admission_limit_bytes()
        if est.estimated - credit > admission_limit:
            message = self._format_rejection_message(
                estimated=est.estimated,
                current=current,
                peak=est.kv_exact + est.transient,
                hard_limit=admission_limit,
            )

            logger.warning(
                "Preflight rejected (%d tokens, cached=%d, request_id=%s): %s",
                num_prompt_tokens,
                cached_tokens,
                request_id,
                message,
            )
            raise PrefillMemoryExceededError(
                message=message,
                request_id=request_id,
                estimated_bytes=int(est.estimated),
                limit_bytes=int(admission_limit),
            )

        safety_rejection = self._preflight_safety_rejection(
            est=est,
            current_usage_bytes=current,
            hot_cache_credit=credit,
        )
        if safety_rejection is None:
            return

        logger.warning(
            "Preflight safety-cap rejected (%d tokens, cached=%d, "
            "request_id=%s): %s",
            num_prompt_tokens,
            cached_tokens,
            request_id,
            safety_rejection.message,
        )
        raise PrefillMemoryExceededError(
            message=safety_rejection.message,
            request_id=request_id,
            estimated_bytes=safety_rejection.estimated_bytes,
            limit_bytes=safety_rejection.limit_bytes,
        )

    def preflight_eviction_request(
        self,
        *,
        num_prompt_tokens: int,
        cached_tokens: int = 0,
        request_id: str | None = None,
    ) -> PrefillEvictionRequest | None:
        """Return an idle-model eviction request for route-level preflight.

        ``preflight_or_raise`` runs before a ``Request`` is admitted, so it
        cannot use the request-bound ``_raise_prefill_eviction_if_available``.
        The API-facing engines call this first, run the async pool callback if
        needed, then call ``preflight_or_raise`` to re-measure and reject only
        if eviction did not create enough headroom.
        """
        if not self._prefill_memory_guard:
            return None
        if self._memory_hard_limit_bytes <= 0:
            return None
        if self.memory_monitor is None:
            return None

        current = self._current_usage_bytes(refresh_mlx_active=False)
        request_id = request_id or "preflight"
        stale_usage = self.route_preflight_usage_is_stale()

        est = self._admission_estimate(
            num_prompt_tokens=num_prompt_tokens,
            cached_tokens=cached_tokens,
            current=current,
        )
        if est is None:
            return None

        # Evict models only for what the hot cache cannot give back.
        hot_cache_credit = self._releasable_hot_cache_credit(
            self._cached_prefix_bytes(cached_tokens)
        )
        admission_limit = self._admission_limit_bytes()
        if est.estimated - hot_cache_credit > admission_limit:
            return PrefillEvictionRequest(
                request_id=request_id,
                model_id=getattr(self.config, "model_name", ""),
                current_bytes=int(current),
                target_cap_bytes=int(admission_limit + hot_cache_credit),
                predicted_transient_bytes=int(est.kv_exact + est.transient),
                requested_tokens=est.floor_chunk,
                reason="prefill_preflight",
                stale_usage=stale_usage,
            )

        safety_rejection = self._preflight_safety_rejection(
            est=est,
            current_usage_bytes=current,
            hot_cache_credit=hot_cache_credit,
        )
        if safety_rejection is None:
            return None

        return PrefillEvictionRequest(
            request_id=request_id,
            model_id=getattr(self.config, "model_name", ""),
            current_bytes=int(current),
            target_cap_bytes=int(safety_rejection.limit_bytes + hot_cache_credit),
            predicted_transient_bytes=max(
                0, int(safety_rejection.estimated_bytes) - int(current)
            ),
            requested_tokens=est.floor_chunk,
            reason="prefill_safety_cap",
            stale_usage=stale_usage,
        )

    def _preflight_safety_rejection(
        self,
        *,
        est: _AdmissionEstimate,
        current_usage_bytes: int,
        hot_cache_credit: int = 0,
    ) -> _PreflightRejection | None:
        """Predict whether even the safety floor chunk cannot fit.

        This mirrors the mid-prefill ``_guard_prefill_chunk`` rejection, but
        runs before the route returns a ``StreamingResponse``. Consumes the
        shared ``_AdmissionEstimate`` so the guard and every preflight path
        price the same formula: exact resident KV plus the floor-chunk
        transient bound at the full prompt context length.
        """
        base_cap, cap, margin = self._prefill_abort_description()
        if cap <= 0:
            return None

        kv_growth = est.kv_exact
        min_transient = est.transient
        estimated = int(current_usage_bytes) + kv_growth + min_transient
        if estimated - hot_cache_credit <= cap:
            return None

        binding_str, advice = describe_ceiling_binding(
            static=self._memory_static_ceiling_bytes,
            # The abort limit is min(static, metal_cap) by design — it must
            # not jitter with other-app pressure — so the dynamic ceiling
            # never shaped this cap and naming it would point at a knob that
            # cannot move it.
            dynamic=(
                0
                if self._memory_abort_limit_bytes
                else self._memory_dynamic_ceiling_bytes
            ),
            metal_cap=self._memory_metal_cap_bytes,
            metal_cap_raw=getattr(self, "_memory_metal_cap_raw_bytes", 0),
            tier=self._memory_guard_tier,
            current=current_usage_bytes,
            fmt=format_bytes,
            tail="reduce context length",
            hot_cache=getattr(self, "_memory_hot_cache_reserved_bytes", 0),
        )
        message = (
            "Prefill context too large for available memory "
            f"(preflight safety guard, kv_len={est.kv_len}, "
            f"min_chunk={est.floor_chunk}): predicted peak would require "
            f"~{format_bytes(estimated)} "
            f"(current {format_bytes(current_usage_bytes)} + "
            f"KV {format_bytes(kv_growth)} + "
            f"min-chunk transient {format_bytes(min_transient)}) "
            f"but prefill safety cap is {format_bytes(cap)} "
            f"({round(margin * 100)}% of {binding_str} ceiling "
            f"{format_bytes(base_cap)}). {advice}."
        )
        return _PreflightRejection(
            message=message,
            estimated_bytes=estimated,
            limit_bytes=int(cap),
        )

    def _schedule_waiting(
        self,
    ) -> tuple[list["Request"], list[RequestOutput]]:
        """
        Move requests from waiting queue to running.

        Each request is prefilled externally before being inserted into
        BatchGenerator, so prefill_batch_size=1 is always used. Cache
        status homogeneity tracking is kept for safety since it affects
        how we handle the existing_cache argument.

        Returns:
            Tuple of (scheduled requests, rejected error outputs)
        """
        scheduled = []
        rejected_outputs: list[RequestOutput] = []

        # Track cache status of first scheduled request to ensure homogeneity
        # None = not determined yet, True = has cache, False = no cache
        batch_cache_status: bool | None = None
        # Track VLM status: VLM and text-only requests cannot be in the same prefill batch
        # None = not determined yet, True = VLM request, False = text-only request
        batch_vlm_status: bool | None = None
        # Track SpecPrefill: these requests must be alone (RoPE patching affects whole model)
        batch_specprefill_status: bool | None = None
        pinned = next(iter(self.running.values()), None) or (
            self.prefilling[0] if self.prefilling else None
        )

        while (
            self.waiting
            and self._num_admitted_requests() < self._effective_max_num_seqs()
        ):
            # Admission pause: set by ProcessMemoryEnforcer when phys
            # crosses soft_threshold. New prefills wait; in-flight requests
            # continue. First request always passes (no admitted work yet)
            # so admission can recover by completing the current generation.
            admitted = self._num_admitted_requests()
            if self._admission_paused and admitted:
                logger.debug(
                    "Admission paused by memory pressure, %d admitted",
                    admitted,
                )
                stalled = self._memory_admission_stall_output("admission_paused")
                if stalled is not None:
                    rejected_outputs.append(stalled)
                break

            # Decode fairness: while decodes (own or another engine's) still
            # owe repayment for the previous prefill chunk, defer new
            # admissions. This is also the per-step admission budget —
            # prefills can no longer chain back-to-back inside one step
            # while decodes wait.
            if not self._prefill_gate_open():
                break

            # Store-cache backpressure: when the post-completion pipeline is
            # at its cleanup cap, defer admitting new prefills instead of
            # blocking the generation step on the store-cache write (#1496).
            # The cap bounds concurrent extracted-KV copies (the #1383 OOM
            # guard) and shrinks under memory pressure via
            # adjust_store_cache_cap. This also applies between sequential
            # turns: a new prefill must not start while async store-cache
            # cleanup still owns too many large cache payloads (#1684).
            gate = self._store_cache_gate
            pending_store_cleanups = len(self._pending_async_removes)
            if gate is not None and (
                not gate.has_capacity or pending_store_cleanups >= gate.cap
            ):
                logger.debug(
                    "Admission deferred: store-cache pipeline full "
                    "(in_flight=%d pending_cleanups=%d cap=%d), %d running",
                    gate.in_flight,
                    pending_store_cleanups,
                    gate.cap,
                    len(self.running),
                )
                memory_related_gate = self._admission_paused
                if (
                    not memory_related_gate
                    and self._prefill_memory_guard
                    and self._memory_limit_bytes > 0
                ):
                    try:
                        memory_related_gate = (
                            self._current_usage_bytes() >= self._memory_limit_bytes
                        )
                    except Exception:
                        memory_related_gate = False
                if memory_related_gate:
                    if self.waiting:
                        self._clear_store_cache_admission_blocker(
                            self.waiting[0].request_id
                        )
                    stalled = self._memory_admission_stall_output(
                        "store_cache_backpressure"
                    )
                    if stalled is not None:
                        rejected_outputs.append(stalled)
                else:
                    if self.waiting:
                        self._clear_memory_admission_blocker(self.waiting[0].request_id)
                    stalled = self._store_cache_admission_stall_output(
                        "store_cache_backpressure",
                        gate_in_flight=gate.in_flight,
                        gate_cap=gate.cap,
                        pending_cleanups=pending_store_cleanups,
                    )
                    if stalled is not None:
                        rejected_outputs.append(stalled)
                break

            # Generation memory guard: when requests are already admitted,
            # defer scheduling if memory pressure is high to prevent
            # Metal allocation failures during batch_generator.next().
            # First request always passes (no admitted work yet).
            if self._prefill_memory_guard and self._memory_limit_bytes > 0 and admitted:
                current = self._current_usage_bytes()
                if current > self._memory_limit_bytes:
                    logger.debug(
                        "Generation memory guard: deferring scheduling "
                        "(%s > %s), %d admitted",
                        current,
                        self._memory_limit_bytes,
                        admitted,
                    )
                    stalled = self._memory_admission_stall_output(
                        "generation_memory_guard"
                    )
                    if stalled is not None:
                        rejected_outputs.append(stalled)
                    break

            request = self.waiting[0]
            if pinned is not None and request.adapter != pinned.adapter:
                break
            self._clear_memory_admission_blocker(request.request_id)
            self._clear_store_cache_admission_blocker(request.request_id)
            if self._waits_for_offload_slots(request):
                break
            if self._should_defer_for_cache_freshness(request):
                break
            if (
                self._should_defer_for_live_prefix(request)
                or self._should_defer_for_ssd_prefetch(request)
            ) and not self._promote_past_deferred_head(pinned):
                break

            request = self.waiting.popleft()
            try:
                if self._lora_switch is not None:
                    self._lora_switch.select(request.adapter)
            except AdapterError as exc:
                self.requests.pop(request.request_id, None)
                self._clear_request_admission_bookkeeping(request.request_id)
                rejected_outputs.append(
                    RequestOutput(
                        request_id=request.request_id,
                        finished=True,
                        finish_reason="error",
                        error=str(exc),
                    )
                )
                continue
            pinned = request
            request.prompt_logits = None
            self._cache_freshness_waits.pop(request.request_id, None)
            self._clear_memory_admission_blocker(request.request_id)
            self._clear_store_cache_admission_blocker(request.request_id)

            # Ensure we have a batch generator
            self._ensure_batch_generator(request.sampling_params)

            if self.batch_generator is None:
                # Put back and try again later
                self.waiting.appendleft(request)
                break

            # Prefix cache reconstruction must run on the per-engine stream.
            # The reconstruct chain (mx.concatenate in prefix_cache /
            # type_handlers, exact-hit trim) otherwise binds its lazy ops to
            # this thread's default stream (gpu,0); the prefill forward then
            # consumes them inside mx.stream(self._stream), inserting a
            # cross-stream fence that can wedge permanently under
            # MLX_METAL_FAST_SYNCH=1 while the async store-cache worker keeps
            # gpu,0 busy — the #2330 twin-prefill hang. Same class as the
            # #2183/#2197 chunk-view and #2235 batch-KV-mutation fixes.
            try:
                with mx.stream(self._stream):
                    self._publish_live_prefix(request)
                    restore_rejection = self._prepare_prefix_cache_for_request(
                        request, admitted
                    )
            except _PrefillEvictionNeeded as e:
                self._pause_for_prefill_eviction(request, e.request)
                break
            except PrefillMemoryExceededError as e:
                logger.warning(
                    "Request %s rejected by prefill memory guard before its "
                    "cached prefix was restored: %s",
                    request.request_id,
                    e,
                )
                self._release_paged_cache_for_request(request.request_id)
                self.requests.pop(request.request_id, None)
                self._clear_request_admission_bookkeeping(request.request_id)
                rejected_outputs.append(
                    _prefill_memory_exception_output(request.request_id, e)
                )
                continue

            if restore_rejection is _JOIN_WAIT:
                self.waiting.appendleft(request)
                break

            # Determine tokens to process and cache to use
            # Note: Don't use `remaining_tokens or prompt_token_ids` because empty list
            # is falsy in Python. For exact cache match, remaining_tokens=[] but we should
            # pass just the last token so BatchGenerator can start generation.
            if (
                request.remaining_tokens is not None
                and len(request.remaining_tokens) == 0
            ):
                # Exact cache match - pass only last token for generation kickoff
                tokens_to_process = request.prompt_token_ids[-1:]
            elif request.remaining_tokens:
                tokens_to_process = request.remaining_tokens
            else:
                tokens_to_process = request.prompt_token_ids
            cache_to_use = request.prompt_cache  # May be None

            # Validate cache before using it
            if cache_to_use is not None and not self._validate_cache(cache_to_use):
                logger.debug(
                    f"Request {request.request_id}: invalid cache detected, "
                    f"proceeding without cache"
                )
                cache_to_use = None
                request.prompt_cache = None
                request.cached_tokens = 0
                request.prefill_resumed_tokens = 0
                request.remaining_tokens = request.prompt_token_ids
                tokens_to_process = request.prompt_token_ids
                # Indices were scored against the rejected cache's cached_tokens.
                request.specprefill_indices = None

            # SpecPrefill requests must be alone in the batch (RoPE patching
            # affects the entire model). Also block scheduling if another
            # specprefill request is already running (offset RoPE active).
            request_is_specprefill = request.specprefill_indices is not None
            if self._specprefill_active_request_id is not None:
                # A specprefill request is decoding with its offset RoPE
                # installed on the shared model. Defer everything, including
                # other specprefill requests: admitting a second one here
                # would replace the live wrapper and corrupt the remaining
                # decode of the active request (#766).
                self.waiting.appendleft(request)
                break
            if batch_specprefill_status is None:
                batch_specprefill_status = request_is_specprefill
            elif batch_specprefill_status != request_is_specprefill:
                self.waiting.appendleft(request)
                break
            if request_is_specprefill and (
                len(scheduled) > 0 or self.running or self.prefilling
            ):
                # The offset RoPE would also shift running and prefilling rows.
                self.waiting.appendleft(request)
                break

            # Check VLM status homogeneity: VLM and text-only requests use
            # different prefill paths (embeddings vs token IDs)
            request_is_vlm = request.vlm_inputs_embeds is not None
            if batch_vlm_status is None:
                batch_vlm_status = request_is_vlm
            elif batch_vlm_status != request_is_vlm:
                # VLM status mismatch - defer this request to next batch
                self.waiting.appendleft(request)
                logger.debug(
                    f"Deferring request {request.request_id} to next batch "
                    f"(VLM status mismatch: batch={batch_vlm_status}, request={request_is_vlm})"
                )
                break

            # Check cache status homogeneity (kept for consistent prefill behavior)
            request_has_cache = cache_to_use is not None
            if batch_cache_status is None:
                batch_cache_status = request_has_cache
            elif batch_cache_status != request_has_cache:
                # Cache status mismatch - defer this request to next batch
                self.waiting.appendleft(request)
                logger.debug(
                    f"Deferring request {request.request_id} to next batch "
                    f"(cache status mismatch: batch={batch_cache_status}, request={request_has_cache})"
                )
                break

            # Mark as Harmony model if applicable (before think detection)
            if self._is_harmony_model:
                request.is_harmony_model = True

            row_state = _requeue_row_state(request)
            if row_state is not None:
                # A requeued row continues with its own sampler and processor
                # state; its prompt now ends inside the generated output.
                sampler, logits_processors = row_state[0], list(row_state[1])
            else:
                # Check if prompt ends with <think> token for reasoning models.
                # Must happen before _build_sampler_and_processors so the
                # thinking budget processor can check needs_think_prefix.
                if self._detect_needs_think_prefix(request):
                    request.needs_think_prefix = True

                # Per-request sampler/logits processors to avoid BatchGenerator recreation.
                sampler, logits_processors = self._build_sampler_and_processors(
                    request.sampling_params, request
                )

            if _request_count(request, "requeue_media_end") > request.cached_tokens:
                # Media embeddings are released at the first decode token, so a
                # requeued suffix that still holds placeholders cannot run again.
                message = (
                    "Request was paused under memory pressure and its cached "
                    "image context was evicted before it could resume"
                )
                logger.warning(
                    "Requeued request %s lost its media prefix (%d cached < %d)",
                    request.request_id,
                    request.cached_tokens,
                    request.requeue_media_end,
                )
                self._release_paged_cache_for_request(request.request_id)
                self.requests.pop(request.request_id, None)
                self._clear_request_admission_bookkeeping(request.request_id)
                self._cleanup_detokenizer(request.request_id)
                self._cleanup_output_parser_session(request.request_id)
                rejected_outputs.append(
                    RequestOutput(
                        request_id=request.request_id,
                        finished=True,
                        finish_reason="error",
                        error=message,
                        error_code="memory_requeue_lost",
                    )
                )
                continue

            # Pre-flight memory guard: estimate peak memory for this request
            # and reject if it would exceed the hard limit. The check
            # may raise ``_PrefillEvictionNeeded`` (upstream's
            # predictive-throttle path) to pause and retry under
            # eviction headroom; only if eviction can't help does the
            # typed rejection propagate.
            try:
                preflight_rejection = self._preflight_memory_check(request)
            except _PrefillEvictionNeeded as e:
                self._pause_for_prefill_eviction(request, e.request)
                break
            if preflight_rejection is _JOIN_WAIT:
                self.waiting.appendleft(request)
                break
            if preflight_rejection is not None:
                logger.warning(
                    f"Request {request.request_id} rejected by prefill "
                    f"memory guard: {preflight_rejection.message}"
                )
                self._release_paged_cache_for_request(request.request_id)
                self.requests.pop(request.request_id, None)
                self._clear_request_admission_bookkeeping(request.request_id)
                rejected_outputs.append(
                    _prefill_memory_error_output(
                        request.request_id,
                        preflight_rejection.message,
                        estimated_bytes=preflight_rejection.estimated_bytes,
                        limit_bytes=preflight_rejection.limit_bytes,
                    )
                )
                continue

            # SpecPrefill: replace tokens with selected subset and pre-fill
            # cache via sparse_prefill before inserting into BatchGenerator.
            #
            # Key design: sparse_prefill processes selected tokens (excluding
            # the last prompt token). BatchGenerator then processes the last
            # prompt token to produce generation logits. This avoids:
            #   - Double-processing the last token (Bug #2)
            #   - Off-by-one RoPE positions (Bug #1)
            #
            # Position math:
            #   sparse_prefill: N' tokens, adjustment = M - N'
            #   We subtract 1: adjustment = M - N' - 1
            #   BatchGenerator last token: pos = N' + (M - N' - 1) = M - 1
            #   First gen token: pos = (N'+1) + (M - N' - 1) = M
            if request.specprefill_indices is not None:
                tracker = get_prefill_tracker()
                model_id = self.config.model_name
                total_pp = 0
                try:
                    sys_count = getattr(request, "_specprefill_system_tokens", 0)
                    all_tokens = tokens_to_process

                    from .specprefill.planning import plan_specprefill_target

                    target_plan = plan_specprefill_target(
                        all_tokens=all_tokens,
                        system_token_count=sys_count,
                        selected_indices=request.specprefill_indices.tolist(),
                        position_offset=request.specprefill_position_offset,
                    )
                    m_pre = target_plan.conversation_token_count
                    n_eff = target_plan.sparse_selected_token_count
                    total_pp = target_plan.total_tracker_prefill_count
                    tracker.update(request.request_id, 0, total_pp, model_id)

                    spec_sparse_extra = {
                        "prompt_tokens": request.num_prompt_tokens,
                        "system_tokens": request.specprefill_system_end,
                        "conversation_tokens": request.num_prompt_tokens
                        - request.specprefill_system_end,
                        "cached_tokens": request.cached_tokens,
                        "scored_tokens": m_pre,
                        "selected_tokens": n_eff,
                        "keep_percent": (
                            round(n_eff / m_pre * 100) if m_pre > 0 else 0
                        ),
                    }

                    def _check_specprefill_abort(processed: int) -> None:
                        if request.request_id in self._pending_abort_ids:
                            logger.info(
                                f"SpecPrefill interrupted at {processed}/{total_pp} "
                                f"tokens: request aborted"
                            )
                            tracker.remove(request.request_id)
                            self.waiting.appendleft(request)
                            raise _PrefillAbortedError([], processed)

                    def _report_system_progress(processed: int, total: int) -> None:
                        tracker.update(
                            request.request_id,
                            min(processed, total_pp - 1),
                            total_pp,
                            model_id,
                            phase="specprefill_system",
                            detail="system prompt prefill",
                            extra=spec_sparse_extra,
                        )

                    def _report_sparse_progress(processed: int, total: int) -> None:
                        _check_specprefill_abort(sys_count + processed)
                        tracker.update(
                            request.request_id,
                            min(sys_count + processed, total_pp - 1),
                            total_pp,
                            model_id,
                            phase="specprefill_sparse",
                            detail="sparse target prefill",
                            extra={
                                "scored_tokens": m_pre,
                                "selected_tokens": n_eff,
                                "keep_percent": (
                                    round(n_eff / m_pre * 100) if m_pre > 0 else 0
                                ),
                                "prompt_tokens": request.num_prompt_tokens,
                                "system_tokens": request.specprefill_system_end,
                                "conversation_tokens": request.num_prompt_tokens
                                - request.specprefill_system_end,
                                "cached_tokens": request.cached_tokens,
                            },
                        )

                    from .specprefill.target import run_specprefill_target_prefill

                    # all_tokens may start after an ordinary cache hit; exact
                    # matching needs the complete static prefix from the prompt.
                    prompt_token_ids = request.prompt_token_ids or []
                    static_prefix_tokens = list(
                        prompt_token_ids[: request.specprefill_system_end]
                    )

                    target_result = run_specprefill_target_prefill(
                        target_model=self.model,
                        request=request,
                        plan=target_plan,
                        all_tokens=all_tokens,
                        selected_indices=request.specprefill_indices,
                        prefill_step_size=self.config.prefill_step_size,
                        stream=self._stream,
                        check_abort=_check_specprefill_abort,
                        report_system_progress=_report_system_progress,
                        report_sparse_progress=_report_sparse_progress,
                        sync_and_clear_cache=lambda: Scheduler._clear_cache(self),
                        log=logger,
                        extract_cache_states=self._extract_cache_states,
                        # Preserve an ordinary cache hit that already extends
                        # beyond the static boundary; exact restoration is only
                        # useful while some system/tool tokens remain.
                        exact_prefix_cache=(
                            self._prefix_cache_for(request)
                            if target_plan.system_token_count > 0
                            else None
                        ),
                        static_prefix_tokens=static_prefix_tokens,
                        promote_static_prefix_to_hot_cache=(
                            not self._bypass_hot_cache_under_pressure()
                        ),
                        prepare_prompt_cache=self._prepare_affine_prefill_cache,
                    )

                    # An exact static-prefix restore can supersede a shorter
                    # ordinary prefix cache. Transfer the successful target
                    # result to the request so the old target KV is released
                    # before decode.
                    request.prompt_cache = target_result.prompt_cache
                    cache_to_use = request.prompt_cache
                    tokens_to_process = target_result.tokens_to_process
                    self._specprefill_active_request_id = request.request_id

                    # Mark spec-prefill complete (auto-removes tracker entry).
                    tracker.update(request.request_id, total_pp, total_pp, model_id)

                except _PrefillAbortedError:
                    from .patches.specprefill import cleanup_rope

                    cleanup_rope(self.model)
                    request.specprefill_indices = None
                    tracker.remove(request.request_id)
                    Scheduler._clear_cache(self)
                    self._cleanup_prefill_abort_request(request)
                    continue
                except Exception as e:
                    from .patches.specprefill import cleanup_rope

                    cleanup_rope(self.model)
                    if is_command_buffer_error(e):
                        raise

                    logger.error(f"SpecPrefill sparse prefill failed: {e}")
                    request.specprefill_indices = None
                    tracker.remove(request.request_id)
                    if cache_to_use is not None:
                        # run_specprefill_target_prefill bases its prefill on
                        # the restored prefix cache when the request had a
                        # cache hit (#2443), and may have appended partial KV
                        # to it in place before failing. Re-prefilling the
                        # post-hit remainder on top would double-write those
                        # positions, so drop the hit and prefill the full
                        # prompt from scratch.
                        logger.info(
                            f"Request {request.request_id}: dropping "
                            f"{request.cached_tokens}-token prefix-cache hit "
                            "after sparse-prefill failure, re-prefilling the "
                            "full prompt"
                        )
                        cache_to_use = None
                        request.prompt_cache = None
                        request.cached_tokens = 0
                        request.prefill_resumed_tokens = 0
                        request.remaining_tokens = request.prompt_token_ids
                        tokens_to_process = request.prompt_token_ids
                    # Fall through to normal prefill
            # Cache validation and sparse-prefill failure can discard all
            # restored KV. Commit metrics only after both guards have run.
            self._record_prefix_cache_result(request)

            if request.specprefill_indices is None and len(tokens_to_process) == 1:
                # External prefill restores the drafter context of cached
                # tokens, and a hit that leaves one prompt token skips it.
                Scheduler._dflash_prepare_request(
                    self, request, len(request.prompt_token_ids) - 1
                )

            # External prefill: process tokens[0:N-1] outside BatchGenerator.
            # Only the last token goes to insert() for the first decode step.
            # SpecPrefill already handled its own prefill above, so skip for those.
            if request.specprefill_indices is None and len(tokens_to_process) > 1:
                vlm_embeds = None
                if request.vlm_inputs_embeds is not None:
                    vlm_embeds = (
                        request.vlm_inputs_embeds,
                        request.vlm_extra_kwargs or {},
                        request.cached_tokens,
                    )

                if vlm_embeds is None and Scheduler._start_helper_prefill(
                    self, request, tokens_to_process, cache_to_use, sampler,
                    logits_processors,
                ):
                    continue

                # Chunked prefill: non-VLM prompts longer than one step are
                # spread across multiple step() calls. The first chunk is run
                # here; subsequent chunks run in _advance_chunked_prefills().
                # Decode fairness forces the chunked path whenever the prompt
                # would otherwise monopolize the GPU against a running decode
                # (own or another engine's) or an in-flight chunked prefill;
                # the entry threshold then uses the contended cap so shorter
                # prompts still interleave.
                force_chunk = (
                    self._decode_fairness
                    and vlm_embeds is None
                    and (self._decode_contention() or bool(self.prefilling))
                )
                chunk_threshold = (
                    self._prefill_step_size_for_progress(
                        0, len(tokens_to_process)
                    )
                    if force_chunk
                    else self.config.prefill_step_size
                )
                # Short prompts go resumable to join other requests' forwards.
                # Without chunked prefill, a lone one stays on the one-call path.
                packed = (
                    vlm_embeds is None
                    and not request.packed_prefill_excluded
                    and (self.config.chunked_prefill or force_chunk)
                    and Scheduler._packed_prefill_ready(self)
                    # The resumable path holds the last prompt token back.
                    and len(tokens_to_process) > self._packed_min_row_tokens
                    and Scheduler._packing_fits_contended_cap(self)
                    and (
                        self.config.chunked_prefill
                        or len(tokens_to_process) > chunk_threshold + 1
                        or bool(self.prefilling)
                        or bool(self.waiting)
                    )
                )
                if packed or (
                    (self.config.chunked_prefill or force_chunk)
                    and vlm_embeds is None
                    and len(tokens_to_process) > chunk_threshold + 1
                ):
                    sm = self._stop_sequences_for_insert(request)
                    per_row_lps = list(logits_processors) if logits_processors else []
                    state = self._begin_prefill(
                        request, tokens_to_process, cache_to_use
                    )
                    state.sampler = sampler
                    state.sm = sm
                    state.per_row_lps = per_row_lps
                    if packed:
                        # The first chunk runs in _advance_chunked_prefills.
                        self.prefilling.append(request)
                        self._prefill_states[request.request_id] = state
                        continue

                    try:
                        done = self._step_prefill_chunk(state)
                    except _PrefillAbortedError:
                        Scheduler._clear_cache(self)
                        self._cleanup_prefill_abort_request(request)
                        continue
                    except _PrefillEvictionNeeded as e:
                        # Raised by the adaptive throttle before the first
                        # chunk's forward pass, so a reconstructed prefix
                        # (prompt_cache / block_table / cached_tokens) is
                        # still valid. Keep it attached across the pause:
                        # if no idle model gets evicted, the retry prefills
                        # only the uncached suffix under the adaptive
                        # throttle instead of recomputing the whole prompt
                        # cold (#2180). Mirrors the in-flight pause in
                        # _advance_chunked_prefills, which also keeps state.
                        self._pause_for_prefill_eviction(request, e.request)
                        break
                    except PrefillMemoryExceededError as e:
                        logger.error(
                            "Chunked prefill (first chunk) capacity rejected "
                            "for %s: %s",
                            request.request_id,
                            e,
                        )
                        self._release_paged_cache_for_request(request.request_id)
                        self.requests.pop(request.request_id, None)
                        self._clear_request_admission_bookkeeping(request.request_id)
                        get_prefill_tracker().remove(request.request_id)
                        Scheduler._clear_cache(self)
                        rejected_outputs.append(
                            _prefill_memory_exception_output(request.request_id, e)
                        )
                        continue
                    except RuntimeError as e:
                        # Hard memory limit hit on the first chunk.
                        # _step_prefill_chunk updates the PrefillProgressTracker
                        # before the limit check, so without this catch the
                        # tracker entry leaks and stays in the dashboard
                        # forever (#1405). Mirrors the cleanup in
                        # _advance_chunked_prefills (d736bfd).
                        logger.error(
                            "Chunked prefill (first chunk) failed for %s: %s",
                            request.request_id,
                            e,
                        )
                        self._release_paged_cache_for_request(request.request_id)
                        self.requests.pop(request.request_id, None)
                        self._clear_request_admission_bookkeeping(request.request_id)
                        get_prefill_tracker().remove(request.request_id)
                        # Drop Metal cache pool buffers held by the aborted
                        # first chunk's forward / mx.eval transients.
                        Scheduler._clear_cache(self)
                        if self._requeue_or_fail_prefill(request, e):
                            continue
                        rejected_outputs.append(
                            RequestOutput(
                                request_id=request.request_id,
                                finished=True,
                                finish_reason="error",
                                error=str(e),
                            )
                        )
                        continue

                    if done:
                        self._emit_final_boundary_if_needed(state)
                        Scheduler._clear_cache(self)
                        get_prefill_tracker().remove(request.request_id)
                        self._insert_prefilled_request(request, state, scheduled)
                    else:
                        self.prefilling.append(request)
                        self._prefill_states[request.request_id] = state
                    continue  # Skip normal prefill + insert path

                # Normal (non-chunked) full prefill path.
                # Assign a temporary UID so progress callbacks can map
                # uid→request_id during external prefill. Replaced by the
                # real UID returned from insert().
                temp_uid = id(request)  # unique, won't collide with BatchGenerator UIDs
                self.request_id_to_uid[request.request_id] = temp_uid
                self.uid_to_request_id[temp_uid] = request.request_id

                try:
                    prefilled_cache, last_token = self._do_external_prefill(
                        request,
                        tokens_to_process,
                        cache_to_use,
                        vlm_embeds=vlm_embeds,
                    )
                except _PrefillAbortedError:
                    self._cleanup_prefill_abort_request(request, temp_uid=temp_uid)
                    continue
                except _PrefillEvictionNeeded as e:
                    # The paused request keeps its prefix blocks (#2180).
                    self.uid_to_request_id.pop(temp_uid, None)
                    self.request_id_to_uid.pop(request.request_id, None)
                    get_prefill_tracker().remove(request.request_id)
                    self._pause_for_prefill_eviction(request, e.request)
                    break
                except _PrefillYieldNeeded:
                    # Paused so running decodes can repay its chunks (#6307).
                    self.uid_to_request_id.pop(temp_uid, None)
                    self.request_id_to_uid.pop(request.request_id, None)
                    get_prefill_tracker().remove(request.request_id)
                    self._pause_for_decode_yield(request)
                    break
                except PrefillMemoryExceededError as e:
                    logger.error(
                        "Prefill capacity rejected for %s: %s",
                        request.request_id,
                        e,
                    )
                    self.uid_to_request_id.pop(temp_uid, None)
                    self.request_id_to_uid.pop(request.request_id, None)
                    self._release_paged_cache_for_request(request.request_id)
                    self.requests.pop(request.request_id, None)
                    self._clear_request_admission_bookkeeping(request.request_id)
                    get_prefill_tracker().remove(request.request_id)
                    Scheduler._clear_cache(self)
                    rejected_outputs.append(
                        _prefill_memory_exception_output(request.request_id, e)
                    )
                    continue
                except RuntimeError as e:
                    # Hard memory limit hit during external prefill. Without
                    # this catch, the exception bubbles up to step() and then
                    # engine_core's fail_all_requests(), which pops
                    # self.requests but cannot reach the PrefillProgressTracker
                    # singleton, so the dashboard entry leaks across model
                    # reload (#1405). Mirrors the cleanup in
                    # _advance_chunked_prefills (d736bfd).
                    logger.error("Prefill failed for %s: %s", request.request_id, e)
                    self.uid_to_request_id.pop(temp_uid, None)
                    self.request_id_to_uid.pop(request.request_id, None)
                    self._release_paged_cache_for_request(request.request_id)
                    self.requests.pop(request.request_id, None)
                    self._clear_request_admission_bookkeeping(request.request_id)
                    get_prefill_tracker().remove(request.request_id)
                    # Drop Metal cache pool buffers held by the aborted
                    # chunk's forward / mx.eval transients.
                    Scheduler._clear_cache(self)
                    if self._requeue_or_fail_prefill(request, e):
                        continue
                    rejected_outputs.append(
                        RequestOutput(
                            request_id=request.request_id,
                            finished=True,
                            finish_reason="error",
                            error=str(e),
                        )
                    )
                    continue

                # Clean up temp UID mapping
                del self.uid_to_request_id[temp_uid]
                del self.request_id_to_uid[request.request_id]

                # Prefill complete: remove from progress tracker so dashboard
                # shows "generating" instead of "PP" during decode.
                get_prefill_tracker().remove(request.request_id)

                cache_to_use = prefilled_cache
                tokens_to_process = last_token

            # Capture per-request mRoPE rope_deltas for decode.
            # Prefer _captured_rope_deltas from per-request extra_kwargs
            # (set during get_input_embeddings), since the global
            # _rope_deltas may be stale when explicit position_ids are used.
            if request.vlm_inputs_embeds is not None:
                extra = request.vlm_extra_kwargs or {}
                captured = extra.get("_captured_rope_deltas")
                if captured is not None:
                    if isinstance(captured, mx.array):
                        request.rope_deltas = float(
                            captured.reshape(-1)[0].item()
                        )
                    elif hasattr(captured, "item"):
                        request.rope_deltas = float(captured.item())
                    else:
                        request.rope_deltas = float(captured)
                elif hasattr(self.model, "get_last_rope_deltas"):
                    request.rope_deltas = self.model.get_last_rope_deltas()

            # Build per-request state machine for stop tokens
            sm = self._stop_sequences_for_insert(request)

            _start_request_stream(request, self.requests)

            # TurboQuant KV is quantized at the end of _do_external_prefill
            # (fp16 prefill → quantize once); _merge_caches() turns the per
            # request TQ cache into a BatchTurboQuantKVCache on insert.

            # VLM MTP routing: if a gemma4_assistant drafter is attached, run
            # an extra last-token forward to capture hidden + shared_kv_states,
            # sample the first bonus, and hand the request to a vlm_mtp
            # generator instead of BatchGenerator. Falls through on any
            # eligibility issue so other speculative paths stay intact.
            if self._vlm_mtp_drafter is not None and cache_to_use is not None:
                vlm_mtp_uid = self._route_to_vlm_mtp(
                    request,
                    cache_to_use,
                    tokens_to_process,
                    sampler,
                    sm,
                    logits_processors=logits_processors,
                )
                if vlm_mtp_uid is not None:
                    self.request_id_to_uid[request.request_id] = vlm_mtp_uid
                    self.uid_to_request_id[vlm_mtp_uid] = request.request_id
                    now = time.monotonic()
                    request.batch_uid = vlm_mtp_uid
                    request.status = RequestStatus.RUNNING
                    request.generation_started_at = now
                    request.last_activity_at = now
                    self.running[request.request_id] = request
                    scheduled.append(request)
                    self.total_prompt_tokens += request.num_prompt_tokens
                    logger.debug(
                        f"Scheduled request {request.request_id} via vlm_mtp "
                        f"(uid={vlm_mtp_uid}, {request.num_prompt_tokens} prompt tokens)"
                    )
                    continue

            # Insert into BatchGenerator with pre-filled cache + last token.
            # BatchGenerator only handles decode from here.
            #
            per_row_lps = list(logits_processors) if logits_processors else []
            # insert() merges the prompt cache into the batch KV caches with
            # lazy ops; keep them on the engine stream so the next decode
            # step's eval graph stays single-stream (#2235, see
            # _remove_uid_from_active_batch).
            with mx.stream(self._stream):
                uids = self.batch_generator.insert(
                    [tokens_to_process],
                    max_tokens=[_insert_max_tokens(request)],
                    caches=[cache_to_use] if cache_to_use else None,
                    all_tokens=[_batch_generator_all_tokens(request)],
                    samplers=[sampler],
                    logits_processors=[per_row_lps],
                    stop_sequences=[sm],
                )
            if uids:
                # As in the chunked path, transfer ownership after insertion.
                request.prompt_cache = None
                scores, request.prompt_logits = request.prompt_logits, None
                _register_uid_rows(self.model, uids, [sampler], [per_row_lps], scores)
                uid = uids[0]
                _mtp_priming.bind_uid(self.model, request.request_id, uid)
                self._dflash_bind_uid(request.request_id, uid)
                self.request_id_to_uid[request.request_id] = uid
                self.uid_to_request_id[uid] = request.request_id
                now = time.monotonic()
                request.batch_uid = uid
                request.status = RequestStatus.RUNNING
                _mark_generation_resumed(request, now)
                request.last_activity_at = now
                self.running[request.request_id] = request
                scheduled.append(request)

                # Register per-UID rope_delta for mRoPE decode.
                if hasattr(self.model, "register_rope_delta"):
                    self.model.register_rope_delta(uid, request.rope_deltas)
                _mark_text_positions(self.model, request, uid)

                self.total_prompt_tokens += request.num_prompt_tokens
                cache_info = (
                    f", {request.cached_tokens} cached"
                    if request.cached_tokens > 0
                    else ""
                )
                cache_used = "with cache" if cache_to_use else "no cache"
                logger.debug(
                    f"Scheduled request {request.request_id} (uid={uid}) "
                    f"with {len(tokens_to_process)} tokens to process "
                    f"({request.num_prompt_tokens} total){cache_info}, {cache_used}"
                )

        return scheduled, rejected_outputs

    def _process_batch_responses(
        self, responses: list[Any]
    ) -> tuple[list[RequestOutput], set[str]]:
        """
        Process responses from BatchGenerator.

        Args:
            responses: List of BatchGenerator.Response objects

        Returns:
            Tuple of (outputs, finished_request_ids)
        """
        outputs = []
        finished_ids = set()

        step_now = time.monotonic()
        generated_at = time.perf_counter()
        for response in responses:
            request_id = self.uid_to_request_id.get(response.uid)
            if request_id is None:
                continue

            if request_id in finished_ids:
                # A parser stop finishes the request before the generator's
                # own terminal response for the same burst; keep its cache
                # for the completion tail snapshot.
                late_cache = getattr(response, "prompt_cache", None)
                if late_cache is not None:
                    finished_request = self.running.get(request_id)
                    if (
                        finished_request is not None
                        and getattr(finished_request, "_extracted_cache", None) is None
                    ):
                        if len(self.uid_to_request_id) > 1:
                            with mx.stream(self._stream):
                                late_cache = _detach_finished_row(late_cache)
                        finished_request._late_prompt_cache = late_cache
                continue

            request = self.running.get(request_id)
            if request is None:
                continue

            if isinstance(response, _VLMMTPResponse) and response.error is not None:
                self._do_abort_request(request_id)
                outputs.append(
                    RequestOutput(
                        request_id=request_id,
                        finished=True,
                        finish_reason="error",
                        error=response.error,
                    )
                )
                finished_ids.add(request_id)
                continue

            request.mark_decode_progress(step_now)
            request.last_activity_at = step_now
            self._note_memory_admission_progress(step_now)
            completion_tokens_before = request.num_output_tokens

            # Release VLM embeddings after first decode token (prefill is done)
            if request.vlm_inputs_embeds is not None:
                request.vlm_inputs_embeds = None
                request.vlm_extra_kwargs = None

            # Check finish reason first - don't include EOS token in output
            # (following mlx-lm's batch_generate behavior)
            is_stop = response.finish_reason == "stop"
            is_length = response.finish_reason == "length"
            is_finished = response.finish_reason is not None

            # Only append token if not stopping due to EOS token
            new_text = ""
            stop_prefix_chars = None

            # Check if this request uses a protocol-specific output parser
            parser_session = self._get_output_parser_session(request_id)

            if parser_session is not None and not is_stop:
                parser_result = parser_session.process_token(response.token)
                new_text = parser_result.stream_text
                if parser_result.visible_text:
                    request.output_text += parser_result.visible_text

                # Parser-defined stop token can override finish reason.
                # ignore_eos decodes through it, so count the tokens a latched
                # parser stops recording.
                ignore_parser_stop = (
                    parser_result.is_stop and request.sampling_params.ignore_eos
                )
                if parser_result.is_stop and not ignore_parser_stop:
                    is_finished = True
                    is_stop = True
                    response.finish_reason = "stop"

                should_record_token = (
                    parser_result.record_token
                    if parser_result.record_token is not None
                    else not is_stop
                )
                if should_record_token or ignore_parser_stop:
                    request.append_output_token(response.token)

            elif not is_stop:
                # Standard processing without a protocol parser
                request.append_output_token(response.token)

                # Decode the new token using streaming detokenizer for proper UTF-8 handling
                detokenizer = self._get_detokenizer(request_id)
                if detokenizer is not None:
                    try:
                        detokenizer.add_token(response.token)
                        new_text = detokenizer.last_segment
                    except IndexError:
                        # mlx-lm: SPMStreamingDetokenizer.add_token has no bounds check
                        new_text = ""
                else:
                    # Fallback to single-token decode
                    new_text = self.tokenizer.decode([response.token])

            # Match the emitted text for parser and ordinary decode paths.
            # Pending chunks retain prefixes even when contextual BPE tokens
            # differ from the standalone stop encoding.
            stop_strs = request.sampling_params.stop or []
            stop_state = getattr(request, "_stop_output_state", None)
            think = stop_state.think if stop_state is not None else None
            # Stop strings skip the leading think block, including the token
            # that closes it (#3943).
            in_reasoning = False
            if think is not None:
                if not is_stop and think.advance(response.token):
                    in_reasoning = True
                    stop_state.answer_token_start = len(request.output_token_ids)
                    stop_state.visible_start = len(request.output_text)
                    if parser_session is None and detokenizer is not None:
                        stop_state.search_start = len(detokenizer.text)
                else:
                    in_reasoning = think.in_thinking
            if stop_strs and not in_reasoning and (not is_stop or new_text):
                if parser_session is not None:
                    state = getattr(request, "_stop_output_state", None)
                    pending_text = (
                        "".join(chunk.new_text for _, chunk in state.pending)
                        if state is not None
                        else ""
                    )
                    full_text = pending_text + new_text
                    floor = 0
                else:
                    full_text = (
                        detokenizer.text if detokenizer is not None else new_text
                    )
                    floor = stop_state.search_start if stop_state is not None else 0
                prev_len = len(full_text) - len(new_text)
                matches = [
                    full_text.find(ss, max(floor, prev_len - len(ss) + 1))
                    for ss in stop_strs
                    if ss
                ]
                match = min((pos for pos in matches if pos >= 0), default=None)
                if match is not None:
                    is_finished = True
                    is_stop = True
                    response.finish_reason = "stop"
                    stop_prefix_chars = max(0, prev_len - match)
                    new_text = new_text[: max(0, match - prev_len)]

            # Prepend <think> tag for first chunk if this is a reasoning model.
            # Protocol parsers may expose a normalized prefix when their prompt
            # uses a model-specific open-think marker (e.g. MiniMax <mm:think>).
            if getattr(request, "needs_think_prefix", False):
                if not getattr(request, "think_prefix_sent", False):
                    if parser_session is None:
                        think_tag = getattr(self.tokenizer, "think_start", "<think>")
                        prefix_text = think_tag
                    else:
                        prefix_text = (
                            self._get_output_parser_thinking_start_output_text() or ""
                        )
                    if prefix_text:
                        new_text = prefix_text + new_text
                        if parser_session is not None:
                            request.output_text = prefix_text + request.output_text
                    request.think_prefix_sent = True

            # Reduce the vocab-sized row to what the request asked for, then
            # drop it so large MLX arrays do not pile up during streaming.
            token_logprobs = None
            if getattr(response, "logprobs", None) is not None:
                if request.sampling_params.logprobs and not is_stop:
                    token_logprobs = [
                        self._token_logprob(
                            response, request.sampling_params.top_logprobs or 0
                        )
                    ]
                response.logprobs = None

            # Create output
            output_generated_at = (
                generated_at
                if request.num_output_tokens > completion_tokens_before
                else None
            )
            output = RequestOutput(
                request_id=request_id,
                new_token_ids=[response.token] if not is_stop else [],
                new_text=new_text,
                logprobs=token_logprobs,
                # Only the terminal chunk's cumulative ids are read.
                output_token_ids=list(request.output_token_ids) if is_finished else [],
                prompt_tokens=request.num_prompt_tokens,
                completion_tokens=request.num_output_tokens,
                generated_at=output_generated_at,
                generated_until=output_generated_at,
                cached_tokens=max(
                    0, request.cached_tokens - request.prefill_resumed_tokens
                ),
                benchmark_prefill_chunks=(
                    list(getattr(request, "benchmark_prefill_chunks", []))
                    if getattr(request, "benchmark_trace", False)
                    else []
                ),
                benchmark_requested_steps=(
                    list(getattr(request, "benchmark_requested_steps", []))
                    if getattr(request, "benchmark_trace", False)
                    else []
                ),
                benchmark_boundary_enabled=bool(
                    getattr(request, "benchmark_boundary_enabled", False)
                ),
                benchmark_cache_block_size=int(
                    getattr(request, "benchmark_cache_block_size", 0) or 0
                ),
            )

            if not is_finished:
                self._maybe_capture_boundary_snapshot(request, response.uid)

            # Handle finished requests
            if is_finished:
                if is_stop:
                    request.set_finished(RequestStatus.FINISHED_STOPPED)
                elif is_length:
                    request.set_finished(RequestStatus.FINISHED_LENGTH_CAPPED)

                output.finished = True
                output.finish_reason = response.finish_reason
                finished_ids.add(request_id)

                if parser_session is not None:
                    notify = getattr(parser_session, "notify_finish_reason", None)
                    if callable(notify):
                        notify(response.finish_reason)
                    final_result = parser_session.finalize()
                    if stop_prefix_chars is not None:
                        final_result.stream_text = ""
                        final_result.visible_text = ""
                        final_result.tool_calls = []
                        final_result.finish_reason = None
                    if final_result.stream_text:
                        output.new_text += final_result.stream_text
                    if final_result.visible_text:
                        request.output_text += final_result.visible_text
                    if final_result.output_text_prefix:
                        request.output_text = (
                            final_result.output_text_prefix + request.output_text
                        )
                        if stop_state is not None:
                            stop_state.visible_start += len(
                                final_result.output_text_prefix
                            )
                    if final_result.tool_calls:
                        output.tool_calls = final_result.tool_calls
                    if final_result.finish_reason and output.finish_reason != "length":
                        output.finish_reason = final_result.finish_reason
                    elif (
                        final_result.tool_call_failed
                        and is_stop
                        and stop_prefix_chars is None
                        and request.tools
                    ):
                        output.finish_reason = "tool_calls"
                    output.output_text = request.output_text
                else:
                    # Standard finalization without a protocol parser
                    # Finalize detokenizer to flush any remaining bytes
                    detokenizer = self._get_detokenizer(request_id)
                    if detokenizer is not None:
                        detokenizer.finalize()
                        final_segment = detokenizer.last_segment
                        if final_segment and stop_prefix_chars is None:
                            output.new_text += final_segment

                    # Decode full output
                    output.output_text = self.tokenizer.decode(request.output_token_ids)
                    request.output_text = output.output_text

                # Finalization may release a parser marker or incomplete UTF-8
                # text. Apply the same stop boundary before flushing that text,
                # unless the output ended inside its think block.
                if (
                    stop_strs
                    and stop_prefix_chars is None
                    and not (think is not None and think.in_thinking)
                ):
                    state = getattr(request, "_stop_output_state", None)
                    pending_text = (
                        "".join(chunk.new_text for _, chunk in state.pending)
                        if state is not None
                        else ""
                    )
                    final_text = pending_text + output.new_text
                    matches = [final_text.find(ss) for ss in stop_strs if ss]
                    cut = min((pos for pos in matches if pos >= 0), default=None)
                    if cut is not None:
                        is_stop = True
                        request.set_finished(RequestStatus.FINISHED_STOPPED)
                        response.finish_reason = output.finish_reason = "stop"
                        stop_prefix_chars = max(0, len(pending_text) - cut)
                        output.new_text = output.new_text[
                            : max(0, cut - len(pending_text))
                        ]
                        output.new_token_ids = []
                        output.logprobs = None
                        output.tool_calls = []

                # Both parser and ordinary text omit the first matched stop,
                # searched from where the answer starts on a reasoning request.
                if is_stop:
                    answer_start = 0
                    if think is not None:
                        if think.in_thinking:
                            answer_start = len(output.output_text)
                        elif parser_session is not None:
                            answer_start = stop_state.visible_start
                        elif stop_state.answer_token_start:
                            answer_start = len(
                                self.tokenizer.decode(
                                    request.output_token_ids[
                                        : stop_state.answer_token_start
                                    ]
                                )
                            )
                    matches = [
                        output.output_text.find(ss, answer_start)
                        for ss in request.sampling_params.stop or []
                        if ss
                    ]
                    cut = min((pos for pos in matches if pos >= 0), default=None)
                    if cut is not None:
                        output.output_text = output.output_text[:cut]
                        request.output_text = output.output_text

                # Extract cache for future reuse.
                # In the new API, prompt_cache is a direct value (not callable).
                raw_cache = getattr(response, "prompt_cache", None)
                if raw_cache is not None:
                    try:
                        # Sparse or unsupported layouts cannot round-trip through
                        # paged storage. Skip tensor extraction as well as writing.
                        if (
                            request.specprefill_indices is not None
                            or (
                                self.block_aware_cache is not None
                                and self._model_has_unreconstructible_cache()
                            )
                        ):
                            raw_cache = None

                        # For paged cache, extract actual tensor states
                        # This allows cache to survive BatchGenerator recreation
                        elif self.block_aware_cache is not None:
                            extracted_cache, model_cache_config = (
                                self._extract_cache_states(raw_cache)
                            )
                            if extracted_cache:
                                request._live_cache = raw_cache
                                request._extracted_cache = extracted_cache
                                request._extracted_cache_start = getattr(
                                    raw_cache, "token_start", None
                                )
                                request._model_cache_config = model_cache_config
                                self._capture_finished_boundary_snapshot(
                                    request, raw_cache
                                )
                                logger.debug(
                                    f"Extracted {len(extracted_cache)} layer states "
                                    f"for request {request_id}"
                                )
                    except Exception as e:
                        if is_command_buffer_error(e):
                            raise
                        logger.debug(f"Failed to extract cache for {request_id}: {e}")

                self.total_completion_tokens += request.num_output_tokens
                self.num_requests_processed += 1

                logger.debug(
                    f"Request {request_id} finished: {response.finish_reason}, "
                    f"{request.num_output_tokens} tokens"
                )
                if request.moe_offload_start is not None:
                    self._log_moe_offload_stats(request)
                logger.log(
                    5, "Request %s generated text:\n%s", request_id, output.output_text
                )

            outputs.extend(
                self._buffer_stop_sequence_output(
                    request, response, output, stop_prefix_chars
                )
            )

        return outputs, finished_ids

    def _release_paged_cache_for_request(self, request_id: str) -> None:
        """Drop a request's paged-cache footprint on rejection paths.

        ``add_request`` routes through ``block_aware_cache.fetch_cache``
        which records a block table in the paged cache manager and
        increments ref counts on every prefix-matched block. The normal
        completion path releases that state in ``_cleanup_finished``;
        the prefill-rejection paths in ``_advance_chunked_prefills`` /
        ``_schedule_waiting`` must do the same or rejected requests
        leak block refs (pinning the paged cache and compounding the
        very memory pressure that triggered the rejection) and orphan
        ``_request_tables`` entries.
        """
        if self.block_aware_cache is not None:
            self.block_aware_cache.release_cache(request_id)
        elif self.paged_cache_manager is not None:
            self.paged_cache_manager.delete_block_table(request_id)

        # SpecPrefill primes an independent ``_draft_prefix_cache`` in
        # ``_try_specprefill_scoring`` whose block refs are tracked
        # separately from the target ``block_aware_cache``. Without
        # releasing it on the rejection path a rejected SpecPrefill
        # request leaks every draft-block ref symmetric to the
        # target-cache leak the main branch above guards against.
        draft_cache = getattr(self, "_draft_prefix_cache", None)
        if draft_cache is not None:
            try:
                draft_cache.release_cache(request_id)
            except Exception:  # noqa: BLE001
                logger.debug(
                    "Draft prefix cache release_cache(%s) raised; ignoring",
                    request_id,
                    exc_info=True,
                )

    def _cleanup_finished(self, finished_ids: set[str]) -> None:
        """Clean up finished requests and store caches for reuse."""
        # Synchronize pending engine stream operations before cache storage.
        # store_cache -> mx.save_safetensors triggers implicit mx.eval() which
        # can conflict with async Metal operations on the generation stream.
        if finished_ids:
            with self._phase_timer("cleanup_finished_sync"):
                _safe_sync_stream(self._stream)

        # SpecPrefill: restore original RoPE if active request finished
        for rid in finished_ids:
            self._cleanup_specprefill(rid)

        # Remove finished requests from prefill progress tracker.
        tracker = get_prefill_tracker()
        for rid in finished_ids:
            tracker.remove(rid)
            # _clear_request_admission_bookkeeping only runs on abort/failure
            # paths, so a request that was throttled and then completed
            # normally would keep its id here forever.
            self._throttle_notified_requests.discard(rid)

        for request_id in finished_ids:
            _mtp_priming.release_request(self.model, request_id)
            request = self.running.get(request_id)
            live_cache = getattr(request, "_live_cache", None)
            if live_cache is not None:
                request._live_cache = None
            finished_drafter = _block_drafter_for(self.model)
            if finished_drafter is not None:
                if request is None or request.bypass_prefix_cache:
                    finished_drafter.release_request(request_id)
                else:
                    finished_drafter.release_request(
                        request_id,
                        list(request.prompt_token_ids) + list(request.output_token_ids),
                        _cache_keys(request),
                    )

            # Store cache for future reuse (G2-async): submit to background
            # executor so the post-finish 28GB+ memcpy doesn't block response
            # streaming. The inference thread does mx.synchronize +
            # boundary merge + a single batched mx.eval here; the worker
            # handles _extract_tensor_bytes (CPU memcpy) + index/queue
            # registration. batch_generator.remove(uid) is deferred and
            # picked up at the next step's _drain_pending_async_removes.
            store_future = None
            if request is not None and request.prompt_token_ids:
                if self.block_aware_cache is not None:
                    # Internal probes (context benchmark) opt out of the
                    # completion-time store entirely — no boundary snapshot
                    # prep, no host memcpy, no SSD write. They still take
                    # the block leak-guard branch below so their paged
                    # blocks are released for eviction.
                    skip_store = (
                        getattr(request, "skip_cache_store", False)
                        or self._model_has_unreconstructible_cache()
                    )
                    if skip_store or (
                        hasattr(request, "_extracted_cache")
                        and request._extracted_cache is not None
                    ):
                        prompt_boundary_store = None
                    else:
                        uid_for_store = self.request_id_to_uid.get(request_id, -1)
                        prompt_boundary_store = (
                            self._prepare_prompt_boundary_cache_store(
                                request_id,
                                request,
                                uid_for_store,
                            )
                        )

                    if not skip_store and (
                        (
                            hasattr(request, "_extracted_cache")
                            and request._extracted_cache is not None
                        )
                        or prompt_boundary_store is not None
                    ):
                        try:
                            # Requeue folds the first outputs into the prompt.
                            folded = _request_count(request, "requeued_output_tokens")
                            full_token_sequence = list(request.prompt_token_ids) + list(
                                request.output_token_ids[folded:]
                            )

                            cache_token_start = None
                            if prompt_boundary_store is not None:
                                (
                                    token_sequence_to_store,
                                    cache_to_store,
                                    model_cache_config,
                                    intermediate_snapshots,
                                ) = prompt_boundary_store
                                cacheable_sequence = list(token_sequence_to_store)
                            else:
                                if _output_tokens_cacheable(request):
                                    cacheable_sequence = full_token_sequence
                                else:
                                    # <think> output is stripped before the next
                                    # turn, so it can never prefix-match.
                                    cacheable_sequence = list(
                                        request.prompt_token_ids[
                                            : len(request.prompt_token_ids) - folded
                                        ]
                                    )
                                token_sequence_to_store = cacheable_sequence
                                cache_to_store = request._extracted_cache
                                cache_token_start = getattr(
                                    request, "_extracted_cache_start", None
                                )
                                model_cache_config = getattr(
                                    request, "_model_cache_config", None
                                )
                                intermediate_snapshots = None

                            # Inference-thread store_cache prep, timed as
                            # three sub-phases (boundary / collect / dispatch)
                            # mirroring boundary_capture_* granularity.
                            # The dispatch phase does a FULL mx.eval (not
                            # async_eval) so the KV arrays are concrete on THIS
                            # thread before the store-cache worker slices/views
                            # them. MLX streams are thread-local; a lazy op left
                            # for the worker to materialize re-dispatches to this
                            # thread's stream index, which is absent on the worker
                            # -> SIGABRT. See the dispatch-phase comment below.
                            with mx.stream(self._stream):
                                with self._phase_timer("store_cache_main_boundary"):
                                    if prompt_boundary_store is None:
                                        boundary_override = (
                                            self._get_boundary_store_override(
                                                request_id,
                                                cacheable_sequence,
                                            )
                                        )
                                        if (
                                            boundary_override is None
                                            and self._detect_boundary_snapshot_need()
                                        ):
                                            # Non-sliceable cache state is only
                                            # storable from boundary-aligned
                                            # snapshots; the live state sits at
                                            # the current decode offset (which
                                            # speculative decode can leave off
                                            # the emitted count entirely).
                                            raise _BoundaryStoreUnavailable()
                                        if boundary_override is not None:
                                            (
                                                token_sequence_to_store,
                                                boundary_cache,
                                                boundary_model_config,
                                                intermediate_snapshots,
                                            ) = boundary_override
                                            self._keep_turn_cache(
                                                finished_ids,
                                                request,
                                                token_sequence_to_store,
                                                boundary_cache,
                                                live_cache,
                                            )
                                            cache_to_store = (
                                                self._merge_boundary_with_full_cache(
                                                    boundary_cache,
                                                    request._extracted_cache,
                                                )
                                            )
                                            if boundary_model_config is not None:
                                                model_cache_config = (
                                                    boundary_model_config
                                                )
                                            tail_tc = getattr(
                                                intermediate_snapshots,
                                                "tail_terminal_token_count",
                                                None,
                                            )
                                            terminal_kind = (
                                                "tail terminal"
                                                if tail_tc
                                                else "block aligned"
                                            )
                                            logger.info(
                                                f"Using boundary cache snapshot for {request_id}: "
                                                f"storing {len(token_sequence_to_store)}/"
                                                f"{len(full_token_sequence)} tokens "
                                                f"({terminal_kind}, "
                                                f"{len(intermediate_snapshots) if intermediate_snapshots else 0} "
                                                f"intermediate snapshots)"
                                            )
                                    system_store = self._prepare_system_prefix_store(
                                        request, cache_to_store
                                    )
                                # Divergence probe (issues #1003, #2333):
                                # record the exact token sequence submitted to
                                # store_cache, including boundary truncation.
                                # Always maintained so the large-re-prefill
                                # INFO line can name the divergence point;
                                # int32 array keeps the deque(maxlen=4) at
                                # ~400KB per 100k-token sequence.
                                self._cache_probe_seqs.append(
                                    (
                                        request.request_id,
                                        array("i", token_sequence_to_store),
                                        _cache_keys(request),
                                    )
                                )
                                with self._phase_timer("store_cache_main_collect"):
                                    pre_eval_arrays = (
                                        self._collect_arrays_from_extracted_cache(
                                            cache_to_store
                                        )
                                    )
                                    if intermediate_snapshots is not None:
                                        for (
                                            snapshot_cache
                                        ) in (
                                            intermediate_snapshots.iter_in_memory_extracted()
                                        ):
                                            pre_eval_arrays.extend(
                                                self._collect_arrays_from_extracted_cache(
                                                    snapshot_cache
                                                )
                                            )
                                    if system_store is not None:
                                        pre_eval_arrays.extend(
                                            self._collect_arrays_from_extracted_cache(
                                                system_store[1]
                                            )
                                        )
                                with self._phase_timer("store_cache_main_dispatch"):
                                    if pre_eval_arrays:
                                        # FULL eval (not async_eval) on the owner
                                        # thread. MLX streams are thread-local:
                                        # these KV arrays carry self._stream
                                        # (a per-engine ThreadLocalStream created
                                        # on THIS thread). The store-cache worker
                                        # later slices them (_extract_block_tensor_slice)
                                        # and views bf16->uint16 (_extract_tensor_bytes);
                                        # if the source op is still LAZY at that
                                        # point, materializing it on the worker
                                        # re-dispatches to self._stream's index,
                                        # which does not exist on the worker thread
                                        # -> "There is no Stream(gpu, N) in current
                                        # thread" -> std::terminate -> SIGABRT.
                                        # Forcing concrete materialization here
                                        # means every downstream worker op consumes
                                        # an already-evaluated buffer and binds its
                                        # own new ops to the always-present default
                                        # stream (gpu,0). The big host memcpy
                                        # (bytes(memoryview(...))) and the disk
                                        # write stay on the worker — only the GPU
                                        # completion fence moves onto this thread.
                                        mx.eval(*pre_eval_arrays)

                            hot_cache_write_back = (
                                not self._bypass_hot_cache_under_pressure()
                            )
                            if not hot_cache_write_back:
                                logger.info(
                                    "Using SSD write-through for %s "
                                    "under memory pressure",
                                    request_id,
                                )

                            self._clear_pool_before_store()
                            if self._store_cache_executor is not None:
                                # Hand host memcpy and disk write to the
                                # background executor after the owner thread
                                # has materialized KV arrays. The gate counts
                                # cleanup slots that still own extracted cache
                                # references; backpressure is applied at
                                # admission in _schedule_waiting so cache
                                # persistence does not wait in the token loop
                                # after submission (#1496). note_submitted is
                                # called before submit, and note_done happens in
                                # _drain_pending_async_removes after the request
                                # cache references are released.
                                gate = self._store_cache_gate
                                if gate is not None:
                                    gate.note_submitted()
                                try:
                                    store_future = self._store_cache_executor.submit(
                                        self._async_store_cache_worker,
                                        request_id,
                                        token_sequence_to_store,
                                        cache_to_store,
                                        model_cache_config,
                                        intermediate_snapshots,
                                        request.vlm_extra_keys_for_cache,
                                        request.vlm_extra_key_token_start_for_cache,
                                        request.vlm_extra_key_ranges_for_cache,
                                        hot_cache_write_back,
                                        system_store,
                                        cache_token_start,
                                    )
                                except BaseException:
                                    if gate is not None:
                                        gate.note_done()
                                    raise
                                self._inflight_store_futures[request_id] = store_future
                                self._inflight_store_info[request_id] = (
                                    _InflightStoreInfo(
                                        tokens=list(token_sequence_to_store),
                                        extra_keys=request.vlm_extra_keys_for_cache,
                                        extra_key_token_start=(
                                            request.vlm_extra_key_token_start_for_cache
                                        ),
                                        extra_key_ranges=(
                                            request.vlm_extra_key_ranges_for_cache
                                        ),
                                        shared_prefix_len=(
                                            len(system_store[0]) if system_store else 0
                                        ),
                                        extra_tail_len=(
                                            getattr(
                                                intermediate_snapshots,
                                                "extra_tail_token_count",
                                                None,
                                            )
                                            or 0
                                        ),
                                    )
                                )
                            else:
                                # Executor unavailable — synchronous fallback.
                                self._async_store_cache_worker(
                                    request_id,
                                    token_sequence_to_store,
                                    cache_to_store,
                                    model_cache_config,
                                    intermediate_snapshots,
                                    request.vlm_extra_keys_for_cache,
                                    request.vlm_extra_key_token_start_for_cache,
                                    request.vlm_extra_key_ranges_for_cache,
                                    hot_cache_write_back,
                                    system_store,
                                    cache_token_start,
                                )
                            logger.debug(
                                f"Submitted async store_cache for {request_id} "
                                f"({len(token_sequence_to_store)} tokens, "
                                f"{len(full_token_sequence)} total: "
                                f"{len(request.prompt_token_ids)} prompt + "
                                f"{len(request.output_token_ids)} output)"
                            )
                        except _BoundaryStoreUnavailable:
                            available_boundaries = len(
                                self._boundary_cache_snapshots.get(request_id, {})
                            )
                            block_size = self.config.paged_cache_block_size
                            prompt_tokens = len(request.prompt_token_ids)
                            cached_tokens = request.cached_tokens
                            uncached_prompt_tokens = max(
                                0, prompt_tokens - cached_tokens
                            )
                            reason = "boundary_snapshot_unavailable"
                            # Prefill retries can advance cached_tokens beyond the restored blocks.
                            if (
                                available_boundaries == 0
                                and block_size > 0
                                and len(cacheable_sequence) // block_size
                                <= min(
                                    cached_tokens // block_size,
                                    request.shared_prefix_blocks,
                                )
                            ):
                                reason = "no_new_boundary"
                            self._boundary_snapshot_diagnostics.record(
                                "store_skip",
                                reason=reason,
                                request_id=request_id,
                                token_count=len(cacheable_sequence),
                                block_size=block_size,
                                available_boundaries=available_boundaries,
                                prompt_tokens=prompt_tokens,
                                cached_tokens=cached_tokens,
                                uncached_prompt_tokens=uncached_prompt_tokens,
                            )
                            logger.log(
                                (
                                    logging.DEBUG
                                    if reason == "no_new_boundary"
                                    else logging.INFO
                                ),
                                "Skipping cache store for %s: reason=%s "
                                "tokens=%d prompt_tokens=%d cached_tokens=%d "
                                "uncached_prompt_tokens=%d block_size=%d "
                                "available_boundaries=%d",
                                request_id,
                                reason,
                                len(cacheable_sequence),
                                prompt_tokens,
                                cached_tokens,
                                uncached_prompt_tokens,
                                block_size,
                                available_boundaries,
                            )
                            block_table = None
                            if self.paged_cache_manager:
                                block_table = (
                                    self.paged_cache_manager.detach_block_table(
                                        request_id
                                    )
                                )
                            if block_table and self.paged_cache_manager:
                                self.paged_cache_manager.release_for_eviction(
                                    block_table.block_ids
                                )
                            self.block_aware_cache.clear_request_entry(request_id)
                        except Exception as e:
                            if is_command_buffer_error(e):
                                raise
                            logger.debug(
                                f"Failed to submit async store for {request_id}: {e}"
                            )
                    else:
                        # No extracted_cache to store, but ensure block leak guard.
                        block_table = None
                        if self.paged_cache_manager:
                            block_table = (
                                self.paged_cache_manager.detach_block_table(request_id)
                                or request.block_table
                            )
                        if block_table and self.paged_cache_manager:
                            self.paged_cache_manager.release_for_eviction(
                                block_table.block_ids
                            )
                        self.block_aware_cache.clear_request_entry(request_id)

            # Remove from running
            if request_id in self.running:
                del self.running[request_id]

            # batch_generator.remove(uid): defer until the async store_cache
            # worker finishes so the BatchKVCache slot isn't reused while the
            # worker is still reading buffer references via cache_to_store.
            # _drain_pending_async_removes (next step) handles the actual
            # mx.synchronize + remove + uid_maps cleanup. If we have no async
            # store (no extracted_cache, executor missing, fallback fail),
            # fall back to immediate remove for back-compat behavior.
            if request_id in self.request_id_to_uid:
                uid = self.request_id_to_uid[request_id]
                if store_future is not None:
                    self._pending_async_removes.append((uid, request_id, store_future))
                else:
                    # Synchronize in-flight GPU work before modifying batch state.
                    # batch_generator.remove() triggers lazy KV cache array slicing
                    # (BatchKVCache.filter) that replaces references to arrays still
                    # used by in-flight Metal command buffers from the previous
                    # batch_generator.next() call.  Without this barrier the Metal
                    # driver can hit 'completeMemory() prepare count underflow'.
                    _safe_sync_stream(self._stream)
                    self._remove_uid_from_active_batch(uid)
                    if hasattr(self.model, "unregister_rope_delta"):
                        self.model.unregister_rope_delta(uid)
                    _unregister_uid_row(self.model, uid)
                    if uid in self.uid_to_request_id:
                        del self.uid_to_request_id[uid]
                    del self.request_id_to_uid[request_id]

            # Clean up streaming detokenizer
            self._cleanup_detokenizer(request_id)

            # Clean up protocol-specific output parser session
            self._cleanup_output_parser_session(request_id)

            # Clean up VLM adapter state (position_ids, rope_deltas, pending embeddings)
            if hasattr(self.model, "clear_vlm_position_state"):
                self.model.clear_vlm_position_state()
            if hasattr(self.model, "clear_pending_embeddings"):
                self.model.clear_pending_embeddings()

            # Drop any boundary snapshot for this request. The in-memory
            # dict pop is safe — the async store worker holds its own
            # reference to the snapshot dict via _BoundarySnapshotProvider.
            self._boundary_cache_snapshots.pop(request_id, None)
            # cleanup_request rmtree's the on-disk snapshot directory and
            # races the worker's boundary_snapshot_store.load() calls. If
            # an async store_future is in flight, defer cleanup until the
            # worker finishes (handled in _drain_pending_async_removes).
            if self._boundary_snapshot_store is not None and store_future is None:
                self._boundary_snapshot_store.cleanup_request(request_id)

            # Track as finished
            self.finished_req_ids.add(request_id)

            # Remove from requests dict to prevent memory leak.
            # When async store_cache is in flight, keep _extracted_cache alive
            # until the worker finishes — the worker holds a reference via
            # cache_to_store argument, but request._extracted_cache pointing
            # to the same data is the canonical owner. We pop here only when
            # no future is pending; the future's done callback (or
            # _drain_pending_async_removes) clears the request later.
            if store_future is None:
                req_to_remove = self.requests.pop(request_id, None)
                self._clear_request_admission_bookkeeping(request_id)
                if req_to_remove is not None:
                    req_to_remove._extracted_cache = None
                    req_to_remove.prompt_cache = None
            else:
                # Drop request from running but keep in self.requests so the
                # async worker keeps the cache buffers alive via reachability.
                # Cleanup happens in _drain_pending_async_removes.
                pass

        # Emit phase timing diagnostics when accumulated counts are meaningful.
        # Helps diagnose cache-on overhead (boundary capture / store_cache /
        # hot cache eviction). Logged at info level so operators can see it
        # without enabling debug.
        if finished_ids and self._phase_total_ms:
            stats_parts = []
            for phase, total_ms in sorted(self._phase_total_ms.items()):
                count = self._phase_count.get(phase, 0)
                if count == 0:
                    continue
                stats_parts.append(f"{phase}={total_ms:.1f}ms/{count}")
            if stats_parts:
                logger.info("Cache phase timings: %s", ", ".join(stats_parts))

        # Schedule deferred Metal cache cleanup after request completion.
        if finished_ids:
            self._schedule_deferred_metal_clear()

    def _schedule_deferred_metal_clear(self) -> None:
        """Schedule the deferred Metal cache clear for a just-ended request.

        Deferred instead of clearing immediately: mx.clear_cache() right after
        completion races with IOKit's asynchronous completeMemory() callbacks —
        the kernel-level GPU memory reference counting can still be in-flight
        even after mx.synchronize() returns, causing 'prepare count underflow'
        kernel panics (#435). Deferring by _DEFERRED_CLEAR_DELAY generation
        steps (~10-40 ms) gives IOKit time to process callbacks while still
        reclaiming buffers fast enough to prevent TTFT spikes from pool bloat
        (#411).

        Use max() so that concurrent completions (max_num_seqs > 1) each get
        a full _DEFERRED_CLEAR_DELAY window counted from *their own* finish
        step.  The old "only set if None" guard meant the second request's
        window was anchored to the first request's finish step, allowing the
        second request's KV cache blocks to be re-allocated before IOKit
        finished their completeMemory() callbacks (#557).
        """
        target = self._step_counter + self._DEFERRED_CLEAR_DELAY
        if self._deferred_clear_at is None or target > self._deferred_clear_at:
            self._deferred_clear_at = target

    def _pace_early_kv_growth(self) -> None:
        """Clear each early-grown KV bank before the next one grows.

        The deferred clear keeps the #435 delay, and the pool holds one old bank at a time.
        """
        if take_early_kv_growth():
            self._schedule_deferred_metal_clear()
        allow_early_kv_growth(self._deferred_clear_at is None)

    def _is_cache_corruption_error(self, error: Exception) -> bool:
        """Check if an error indicates cache corruption."""
        return is_cache_corruption_error(error)

    def _is_generation_overflow_error(self, error: Exception) -> bool:
        """Check for MLX/libc++ unordered-container overflow during decode."""
        return isinstance(
            error, OverflowError
        ) and self._GENERATION_OVERFLOW_PATTERN in str(error)

    def _recover_from_cache_error(self) -> None:
        """Recover from cache corruption error."""
        # Clear batch generator (this is the source of the corruption)
        self.batch_generator = None
        self._current_sampler_params = None
        self._boundary_cache_snapshots.clear()
        if self._boundary_snapshot_store is not None:
            self._boundary_snapshot_store.cleanup_all()
        self._boundary_snapshot_required = None

        active_specprefill = self._specprefill_active_request_id
        if active_specprefill is not None:
            self._cleanup_specprefill(active_specprefill)

        # Clear stale VLM position state to prevent re-corruption on retry
        if hasattr(self.model, "clear_vlm_position_state"):
            self.model.clear_vlm_position_state()

        # Clear pending VLM embeddings
        if hasattr(self.model, "clear_pending_embeddings"):
            self.model.clear_pending_embeddings()

        # Clear caches
        if self.block_aware_cache is not None:
            self.block_aware_cache.clear()
        self._cache_rate_tracker.clear()
        self._boundary_snapshot_diagnostics.clear()
        self._last_prefix_cache_lookup = None

        # Clear UID mappings
        _unregister_uid_rows_for_model(self.model)
        self.request_id_to_uid.clear()
        self.uid_to_request_id.clear()

        # Cancel any pending deferred Metal cache clear
        self._deferred_clear_at = None

        # Clear detokenizer state to prevent contamination after recovery
        self._request_detokenizers.clear()

        # Clear protocol-specific output parser sessions
        self._output_parser_sessions.clear()

        logger.info("Cache recovery completed")

    def _recover_from_generation_overflow_error(self) -> None:
        """Reset decode state after MLX __next_prime overflow."""
        self.batch_generator = None
        self._current_sampler_params = None
        self._boundary_snapshot_required = None

        active_specprefill = self._specprefill_active_request_id
        if active_specprefill is not None:
            self._cleanup_specprefill(active_specprefill)

        if hasattr(self.model, "clear_vlm_position_state"):
            self.model.clear_vlm_position_state()
        if hasattr(self.model, "clear_pending_embeddings"):
            self.model.clear_pending_embeddings()

        _unregister_uid_rows_for_model(self.model)
        self.request_id_to_uid.clear()
        self.uid_to_request_id.clear()
        self._deferred_clear_at = None
        self._request_detokenizers.clear()
        self._output_parser_sessions.clear()

        try:
            Scheduler._clear_cache(self)
        except Exception as e:
            logger.warning(
                "Metal cache clear failed during generation overflow recovery: %s",
                e,
            )

        logger.info("Generation overflow recovery completed")

    def _reset_request_for_reprefill(self, request: Request) -> None:
        """Reset request-owned decode state so it can be prefilled again."""
        drafter = _block_drafter_for(self.model)
        if drafter is not None:
            drafter.release_request(request.request_id)
        request.status = RequestStatus.WAITING
        request.batch_uid = None
        request.prompt_cache = None
        request.cached_tokens = 0
        request.prefill_resumed_tokens = 0
        request.remaining_tokens = request.prompt_token_ids
        request.block_table = None
        request.shared_prefix_blocks = 0
        request.output_token_ids = []
        request.output_text = ""
        request.num_computed_tokens = 0
        request._extracted_cache = None
        request._model_cache_config = None
        request.think_prefix_sent = False
        # Indices were scored against the pre-reset cached_tokens.
        request.specprefill_indices = None

    def _collect_corruption_retry_requests(self) -> list[Request]:
        """Every live request that must be re-prefilled after a cache reset.

        _recover_from_cache_error() drops the batch generator and clears the
        block-aware cache, so anything holding cache state is stranded, not just
        the decoding requests in self.running. Two other groups exist:

        - self.prefilling: chunked prefills mid-flight.
        - self.requests only: a request popped off self.waiting that is being
          prefilled inside _schedule_waiting right now. It is in no queue at
          all, which is exactly where the corruption tends to fire (issue
          #2372). Such a request was never requeued, never failed, and never
          logged, so the client hung until it timed out on its own.

        Mirrors _reschedule_generation_overflow_requests. Requests still in
        self.waiting are left alone (they hold no cache state), as are finished
        ones and those with an in-flight store_cache future.
        """
        collected: list[Request] = []
        seen: set[str] = set()
        prefilling_ids = {request.request_id for request in self.prefilling}
        waiting_ids = {request.request_id for request in self.waiting}

        def collect(request: Request | None) -> None:
            if request is None:
                return
            request_id = request.request_id
            if request_id in seen or request_id in self._inflight_store_futures:
                return
            if request.is_finished():
                return
            seen.add(request_id)
            collected.append(request)

        for request in self.running.values():
            collect(request)
        for request in self.prefilling:
            collect(request)
        for request_id, request in self.requests.items():
            if request_id in self.running or request_id in prefilling_ids:
                continue
            if request_id in waiting_ids:
                continue
            collect(request)

        return collected

    def _drop_from_prefill_queues(self, request_id: str) -> None:
        """Remove a request from the chunked-prefill queue and its state."""
        self._prefill_states.pop(request_id, None)
        get_prefill_tracker().remove(request_id)
        if any(request.request_id == request_id for request in self.prefilling):
            self.prefilling = deque(
                request
                for request in self.prefilling
                if request.request_id != request_id
            )

    def _reschedule_running_requests(
        self, is_corruption: bool = False, max_corruption_retries: int = 3
    ) -> list[str]:
        """Move active requests back to waiting queue for retry.

        Args:
            is_corruption: If True, increment corruption retry counter and
                fail requests that exceed max_corruption_retries. Also drains
                prefilling and in-flight requests, not just self.running,
                because a cache reset strands those too.
            max_corruption_retries: Max corruption retries before failing a request.

        Returns:
            List of request IDs that exceeded max retries (corruption only).
        """
        failed_ids: list[str] = []
        count = 0
        if is_corruption:
            candidates = [
                (request.request_id, request)
                for request in self._collect_corruption_retry_requests()
            ]
        else:
            candidates = list(self.running.items())
        for request_id, request in candidates:
            if is_corruption:
                request.cache_corruption_retries += 1
                if request.cache_corruption_retries > max_corruption_retries:
                    failed_ids.append(request_id)
                    self.running.pop(request_id, None)
                    self._drop_from_prefill_queues(request_id)
                    # Clean up from requests dict (prevent memory leak)
                    req = self.requests.pop(request_id, None)
                    self._clear_request_admission_bookkeeping(request_id)
                    if req is not None:
                        req._extracted_cache = None
                        req.prompt_cache = None
                    continue
                self._drop_from_prefill_queues(request_id)

            self._reset_request_for_reprefill(request)

            # Move to waiting queue (at front for priority)
            self.waiting.appendleft(request)
            self.running.pop(request_id, None)
            count += 1

        if count > 0:
            logger.info(f"Rescheduled {count} requests for re-prefill")
        return failed_ids

    def _reschedule_generation_overflow_requests(
        self,
        max_generation_overflow_retries: int = _MAX_GENERATION_OVERFLOW_RETRIES,
    ) -> list[str]:
        """Retry active requests serially after MLX generation overflow."""
        retry_candidates: list[Request] = []
        seen: set[str] = set()
        prefilling_ids = {request.request_id for request in self.prefilling}
        waiting_ids = {request.request_id for request in self.waiting}

        def collect(request: Request | None) -> None:
            if request is None:
                return
            request_id = request.request_id
            if request_id in seen or request_id in self._inflight_store_futures:
                return
            if request.is_finished():
                return
            seen.add(request_id)
            retry_candidates.append(request)

        for request in self.running.values():
            collect(request)
        for request in self.prefilling:
            collect(request)
        for request_id, request in self.requests.items():
            if request_id in self.running or request_id in prefilling_ids:
                continue
            if request_id in waiting_ids:
                continue
            collect(request)

        collected_ids = {request.request_id for request in retry_candidates}
        for request_id in collected_ids:
            self.running.pop(request_id, None)
            self._prefill_states.pop(request_id, None)
        if collected_ids:
            self.prefilling = deque(
                request
                for request in self.prefilling
                if request.request_id not in collected_ids
            )

        failed_ids: list[str] = []
        retryable: list[Request] = []
        self._generation_overflow_recovery_ids.clear()
        for request in retry_candidates:
            request.generation_overflow_retries += 1
            request_id = request.request_id
            self._boundary_cache_snapshots.pop(request_id, None)
            if self._boundary_snapshot_store is not None:
                self._boundary_snapshot_store.cleanup_request(request_id)
            get_prefill_tracker().remove(request_id)
            if request.generation_overflow_retries > max_generation_overflow_retries:
                failed_ids.append(request_id)
                req = self.requests.pop(request_id, None)
                self._clear_request_admission_bookkeeping(request_id)
                if req is not None:
                    req._extracted_cache = None
                    req.prompt_cache = None
                continue

            self._reset_request_for_reprefill(request)
            retryable.append(request)
            self._generation_overflow_recovery_ids.add(request_id)

        for request in reversed(retryable):
            self.waiting.appendleft(request)

        if retryable:
            logger.info(
                "Rescheduled %d request(s) for serial generation-overflow retry",
                len(retryable),
            )
        return failed_ids

    # Max times a single request is requeued after a prefill memory-pressure
    # failure before we give up and emit a clean error to the client.
    _MAX_PREFILL_OOM_RETRIES = 2

    def _requeue_or_fail_prefill(
        self,
        request: "Request",
        error: Exception,
        *,
        memory_pressure: bool | None = None,
    ) -> bool:
        """Decide whether to requeue a prefill that hit the memory ceiling.

        The three #1405 catch sites have already torn the request down
        (released paged cache, popped ``self.requests``, removed the prefill
        tracker entry, cleared Metal). This either resets the request and puts
        it back on the waiting queue for a fresh attempt (returns ``True`` —
        caller continues without emitting an error), or — when the retry
        budget is exhausted or the failure is not a memory-pressure error —
        returns ``False`` so the caller emits the clean
        ``finish_reason="error"``.

        Only memory-limit failures are retried; any other RuntimeError fails
        immediately so genuine model errors don't loop.
        """
        if memory_pressure is None:
            memory_pressure = "Memory limit exceeded" in str(error)
        if not memory_pressure:
            return False
        if request.prefill_oom_retries >= self._MAX_PREFILL_OOM_RETRIES:
            logger.warning(
                "Prefill for %s exhausted %d memory-pressure retries; "
                "failing with a clean error.",
                request.request_id,
                self._MAX_PREFILL_OOM_RETRIES,
            )
            return False
        request.prefill_oom_retries += 1

        # Reclaim before requeue so the retry starts from a lower baseline.
        self._reclaim_prefill_headroom()
        self._requeue_prefill_retry(request)
        logger.warning(
            "Requeued %s for prefill retry %d/%d after memory pressure.",
            request.request_id,
            request.prefill_oom_retries,
            self._MAX_PREFILL_OOM_RETRIES,
        )
        return True

    def _requeue_prefill_retry(self, request: "Request") -> None:
        """Reset a torn-down prefill request and requeue it at the front."""
        # Drops only the SpecPrefill id. A request with an installed RoPE patch
        # skips external/chunked prefill, so it never reaches this reset.
        if self._specprefill_active_request_id == request.request_id:
            self._specprefill_active_request_id = None

        # Restore mRoPE deltas if an external VLM prefill was interrupted before
        # its own restore ran (value stashed on the request in
        # _do_external_prefill). Benign for non-VLM requests (stash is None).
        saved = getattr(request, "_prefill_saved_rope_deltas", None)
        if saved is not None:
            lm = getattr(self.model, "_language_model", None)
            if lm is not None and hasattr(lm, "_rope_deltas"):
                lm._rope_deltas = saved
            request._prefill_saved_rope_deltas = None

        # Reset scheduling + cache + output state to a clean pre-prefill state
        # (mirrors _reschedule_running_requests). We deliberately drop
        # cached_tokens / block_table so the retry does a cold full prefill and
        # does not re-attach the large cached prefix that produced the same
        # oversized SDPA span. VLM inputs/embeds are preserved.
        request.status = RequestStatus.WAITING
        request.batch_uid = None
        request.prompt_cache = None
        request.cached_tokens = 0
        request.prefill_resumed_tokens = 0
        request.remaining_tokens = request.prompt_token_ids
        request.block_table = None
        request.shared_prefix_blocks = 0
        request.output_token_ids = []
        request.output_text = ""
        request.num_computed_tokens = 0
        request._extracted_cache = None
        request._model_cache_config = None
        request.think_prefix_sent = False

        # Re-register (the catch site popped it) and requeue at the front. The
        # retry is throttled from its first chunk by the now-populated transient
        # EWMA, so it is strictly better-informed than this attempt.
        self.requests[request.request_id] = request
        self.waiting.appendleft(request)

    # Requeues per request before a memory-pressure abort.
    _MAX_MEMORY_REQUEUES = 2
    # Serialized blocks a requeue store may queue ahead of the SSD writer, so
    # it never buffers a whole request in host RAM while memory is short.
    _MEMORY_REQUEUE_PENDING_WRITES = 2

    def _memory_requeue_storage_ready(self) -> bool:
        return (
            self.block_aware_cache is not None
            and self.paged_ssd_cache_manager is not None
            and not self.config.hot_cache_only
            and getattr(self, "_unreconstructible_cache_model", None) is False
        )

    def _memory_requeue_blocker(self, request: "Request") -> str | None:
        """Why ``request`` cannot be requeued, or None. Safe on any thread."""
        request_id = request.request_id
        if request.memory_requeues >= self._MAX_MEMORY_REQUEUES:
            return "requeue budget spent"
        if (
            self._specprefill_active_request_id == request_id
            or request.specprefill_indices is not None
        ):
            return "specprefill"
        if _block_drafter_for(self.model) is not None:
            return "block drafter"
        if request_id in self._prefill_states:
            return None
        uid = self.request_id_to_uid.get(request_id)
        if uid is None or uid < 0:
            return "no generation row"
        return None

    def _memory_requeue_row(self, uid: int) -> tuple[Any, int] | None:
        """The generation batch and row index that hold ``uid``."""
        batch_generator = self.batch_generator
        if batch_generator is None:
            return None
        found = batch_generator._find_uids([uid]).get(uid)
        generation = getattr(batch_generator, "_generation_batch", None)
        if found is None or found[0] != 2 or generation is None:
            return None
        return generation, found[1]

    def _media_token_end(self, token_ids: list[int]) -> int:
        """Index after the last image, video or audio placeholder, or 0."""
        config = getattr(getattr(self.model, "_vlm_model", None), "config", None)
        media_ids = {
            int(value)
            for name in ("image_token_id", "video_token_id", "audio_token_id")
            if isinstance(value := getattr(config, name, None), int)
        }
        if not media_ids:
            return 0
        for index in range(len(token_ids) - 1, -1, -1):
            if token_ids[index] in media_ids:
                return index + 1
        return 0

    def _process_pending_memory_requeue(self) -> None:
        """Store every live request to the paged SSD cache and requeue it.

        Runs at the start of step() on the inference thread. The batch is
        dropped as a whole: removing rows one at a time copies the remaining
        rows, which needs the memory that is short.
        """
        if not self._pending_memory_requeue:
            return
        self._pending_memory_requeue = False
        live = sorted(
            [*self.running.values(), *self.prefilling], key=lambda r: r.arrival_time
        )
        if len(live) < 2 or not self._memory_requeue_storage_ready():
            return
        rows: dict[str, tuple[Any, int]] = {}
        for request in live:
            if self._memory_requeue_blocker(request) is not None:
                return
            if request.request_id in self._prefill_states:
                continue
            row = self._memory_requeue_row(self.request_id_to_uid[request.request_id])
            if row is None:
                return
            rows[request.request_id] = row

        started = time.perf_counter()
        _safe_sync_stream(self._stream)
        kept: list[str] = []
        ssd = self.paged_ssd_cache_manager
        with ssd.bounded_pending_writes(self._MEMORY_REQUEUE_PENDING_WRITES):
            for request in live:
                if request.request_id in self._pending_abort_ids:
                    continue
                state = self._prefill_states.get(request.request_id)
                live_tokens = (
                    _cache_base_sizes(state.cache)
                    if state is not None
                    else len(request.prompt_token_ids)
                    + len(request.output_token_ids)
                    - request.requeued_output_tokens
                )
                try:
                    stored = self._store_for_memory_requeue(request)
                    kept.append(f"{request.request_id[:8]} {stored}/{live_tokens}")
                except Exception as e:
                    logger.warning(
                        "Memory requeue store failed for %s: %s",
                        request.request_id,
                        e,
                    )
        for request in live:
            row = rows.get(request.request_id)
            if row is not None:
                self._save_requeue_row_state(request, *row)

        self.batch_generator = None
        self._current_sampler_params = None
        self.prefilling = deque()
        for request in live:
            self._detach_for_memory_requeue(request)
        for request in reversed(live):
            self.waiting.appendleft(request)
        self._memory_requeue_ids.update(r.request_id for r in live)
        Scheduler._clear_cache(self)
        logger.warning(
            "Memory pressure: requeued %d request(s) in %.1fs; tokens kept in the "
            "SSD cache: %s",
            len(live),
            time.perf_counter() - started,
            ", ".join(kept),
        )

    def _prepare_live_cache_store(
        self, request_id: str, raw_cache: list[Any], tokens: list[int]
    ) -> tuple[list[int], list[Any], Any, Any] | None:
        """Extract and evaluate a live cache for store_cache.

        Returns ``(tokens, cache, model_cache_config, snapshots)``; a stateful
        model stores up to its latest boundary snapshot within ``tokens``.
        """
        if not tokens:
            return None
        extracted, model_cache_config = self._extract_cache_states(raw_cache)
        if not extracted:
            return None
        cache_to_store = extracted
        snapshots = None
        if self._detect_boundary_snapshot_need():
            override = self._get_boundary_store_override(
                request_id, tokens, stop_at_generation_prompt=False
            )
            if override is None:
                return None
            tokens, boundary_cache, boundary_config, snapshots = override
            cache_to_store = self._merge_boundary_with_full_cache(
                boundary_cache, extracted
            )
            if boundary_config is not None:
                model_cache_config = boundary_config
        arrays = self._collect_arrays_from_extracted_cache(cache_to_store)
        if snapshots is not None:
            for snapshot in snapshots.iter_in_memory_extracted():
                arrays.extend(self._collect_arrays_from_extracted_cache(snapshot))
        if arrays:
            mx.eval(*arrays)
        return tokens, cache_to_store, model_cache_config, snapshots

    def _store_for_memory_requeue(self, request: "Request") -> int:
        """Write a live request's KV to the paged SSD cache; returns tokens kept."""
        if request.bypass_prefix_cache:
            return 0
        request_id = request.request_id
        state = self._prefill_states.get(request_id)
        if state is not None:
            raw_cache = state.cache
            tokens = list(request.prompt_token_ids[: _cache_base_sizes(raw_cache)])
            # The requeue drops this prefill state after the store.
            self._convert_dropped_prefill_cache(raw_cache)
        else:
            uid = self.request_id_to_uid[request_id]
            result = self.batch_generator.extract_cache([uid])
            if uid not in result:
                return 0
            raw_cache, live_tokens = result[uid]
            tokens = list(live_tokens or ())
            expected = list(request.prompt_token_ids) + list(
                request.output_token_ids[request.requeued_output_tokens :]
            )
            if tokens != expected[: len(tokens)]:
                return 0
            # The row's KV covers its whole resumed prompt. Leave the last token
            # to the resumed prefill: an exact hit on a stateful cache cannot
            # step back one token and prefills everything.
            tokens = tokens[:-1]
        prepared = self._prepare_live_cache_store(request_id, raw_cache, tokens)
        if prepared is None:
            return 0
        return self._store_live_cache(
            request,
            f"{request_id}#requeue{request.memory_requeues}",
            prepared,
            hot_cache_write_back=False,
            should_stop=lambda: request_id in self._pending_abort_ids,
        )

    def _store_live_cache(
        self,
        request: "Request",
        store_id: str,
        prepared: tuple[list[int], list[Any], Any, Any],
        *,
        hot_cache_write_back: bool,
        keep_staged_files: bool = False,
        should_stop: Callable[[], bool] | None = None,
    ) -> int:
        tokens, cache_to_store, model_cache_config, snapshots = prepared
        if snapshots is not None:
            snapshots.keep_staged_files = keep_staged_files
        tail_terminal = getattr(snapshots, "tail_terminal_token_count", None)
        table = None
        try:
            table = self.block_aware_cache.store_cache(
                store_id,
                tokens,
                cache_to_store,
                model_cache_config=model_cache_config,
                boundary_snapshots=snapshots,
                extra_keys=request.vlm_extra_keys_for_cache,
                extra_key_token_start=request.vlm_extra_key_token_start_for_cache,
                extra_key_ranges=request.vlm_extra_key_ranges_for_cache,
                hot_cache_write_back=hot_cache_write_back,
                _store_tail_terminal=tail_terminal == len(tokens),
                should_stop=should_stop,
            )
            return table.num_tokens if table else 0
        finally:
            if self.paged_cache_manager is not None:
                table = self.paged_cache_manager.detach_block_table(store_id) or table
                if table:
                    self.paged_cache_manager.release_for_eviction(table.block_ids)
            self.block_aware_cache.clear_request_entry(store_id)

    @staticmethod
    def _save_requeue_row_state(request: "Request", generation: Any, idx: int) -> None:
        """Keep a decoding row's sampler, processors and stop matcher."""
        generation._omlx_realign_rows()
        sampler = generation.samplers[idx] if generation.samplers else None
        processors = (
            list(generation.logits_processors[idx] or ())
            if generation.logits_processors
            else []
        )
        for processor in processors:
            # The token sampled for the dropped step is never sent.
            discard = getattr(processor, "discard_pending", None)
            if callable(discard):
                discard()
        request.requeue_row_state = (sampler, processors, generation._matchers[idx])

    def _detach_for_memory_requeue(self, request: "Request") -> None:
        """Release a request's live state but keep its stream and output."""
        request_id = request.request_id
        self._clear_request_admission_bookkeeping(request_id)
        self._prefill_states.pop(request_id, None)
        uid = self.request_id_to_uid.pop(request_id, None)
        if uid is not None:
            self.uid_to_request_id.pop(uid, None)
            if hasattr(self.model, "unregister_rope_delta"):
                self.model.unregister_rope_delta(uid)
            _unregister_uid_row(self.model, uid)
        self.running.pop(request_id, None)
        # Keep the blocks findable for the resume lookup, as an abort does, but
        # drop the table so the next admission starts a fresh one.
        if self.paged_cache_manager is not None:
            table = (
                self.paged_cache_manager.detach_block_table(request_id)
                or request.block_table
            )
            if table:
                self.paged_cache_manager.release_for_eviction(table.block_ids)
        if self.block_aware_cache is not None:
            self.block_aware_cache.clear_request_entry(request_id)
        self._boundary_cache_snapshots.pop(request_id, None)
        if self._boundary_snapshot_store is not None:
            self._boundary_snapshot_store.cleanup_request(request_id)
        get_prefill_tracker().remove(request_id)

        if not request.memory_requeues:
            request.requeue_reported_cached_tokens = max(
                0, request.cached_tokens - request.prefill_resumed_tokens
            )
        request.memory_requeues += 1
        new_outputs = request.output_token_ids[request.requeued_output_tokens :]
        if new_outputs:
            request.prompt_token_ids = list(request.prompt_token_ids) + list(
                new_outputs
            )
            request.requeued_output_tokens = len(request.output_token_ids)
        if request.vlm_inputs_embeds is None and (
            request.vlm_image_hash or request.vlm_cache_key_ranges
        ):
            request.requeue_media_end = self._media_token_end(request.prompt_token_ids)
        request.status = RequestStatus.WAITING
        request.batch_uid = None
        request.prompt_cache = None
        request.cached_tokens = 0
        request.prefill_resumed_tokens = 0
        request.remaining_tokens = None
        request.block_table = None
        request.shared_prefix_blocks = 0
        request._extracted_cache = None
        request._model_cache_config = None
        request.specprefill_indices = None

    def _media_prefill_should_yield(
        self,
        request: "Request",
        *,
        remaining: int,
        position: int,
        processed: int,
        minimum_prefix: int,
        tail_at: int | None,
    ) -> bool:
        if remaining <= 0 or processed <= 0 or processed < minimum_prefix:
            return False
        # Only the generation-prompt tail is left: finish it in this step.
        tail = tail_at if tail_at is not None else request.generation_prompt_start
        if tail and position >= tail:
            return False
        if not self.config.chunked_prefill and self._prefill_gate_open():
            return False
        pause_ok = getattr(self.model, "prefill_pause_ok", None)
        if not callable(pause_ok):
            return True
        return pause_ok(request.prompt_token_ids, position) is not False

    def _pause_for_decode_yield(self, request: "Request") -> None:
        request.status = RequestStatus.WAITING
        request.batch_uid = None
        self.waiting.appendleft(request)
        retained = sum(waiter.prompt_cache is not None for waiter in self.waiting)
        if self._num_admitted_requests() + retained < self._effective_max_num_seqs():
            self._promote_past_deferred_head(
                request,
                max_prompt_tokens=self._prefill_step_size_for_progress(
                    0, self.config.prefill_step_size
                ),
                text_only=True,
            )
        logger.debug(
            "Paused media prefill %s for decode fairness (%d tokens done)",
            request.request_id,
            request.prefill_resumed_tokens,
        )

    def _pause_for_prefill_eviction(
        self,
        request: "Request",
        eviction: PrefillEvictionRequest,
    ) -> None:
        """Hold a request until EngineCore can evict idle models asynchronously.

        The request's prefix-cache state (prompt_cache, block_table,
        cached_tokens, remaining_tokens) is deliberately left untouched so
        a reconstructed prefix survives the pause and the retry prefills
        only the uncached suffix instead of recomputing the prompt cold
        (#2180).
        """
        self._pending_prefill_eviction_request = eviction
        request.status = RequestStatus.WAITING
        request.batch_uid = None
        self.waiting.appendleft(request)
        logger.info(
            "Paused request %s for prefill LRU eviction (reason=%s)",
            request.request_id,
            eviction.reason,
        )

    def step(self) -> SchedulerOutput:
        """
        Execute one scheduling step with automatic error recovery.

        This method:
        1. Schedules waiting requests into the batch
        2. Runs one generation step via BatchGenerator
        3. Processes outputs and handles finished requests
        4. On cache corruption: clears all cache and reschedules requests
           for re-prefill (no error raised to caller)

        Returns:
            SchedulerOutput with results of this step
        """
        output = SchedulerOutput()
        prefill_forwards = getattr(self, "_prefill_forwards", 0)

        # Publish decode activity for cross-engine prefill fairness (a
        # count of 0 removes the entry, so idle engines never throttle a
        # prefilling one).
        with suppress(Exception):
            get_decode_activity().publish(
                self._decode_activity_key, len(self.running)
            )

        # Process pending aborts FIRST (thread-safe with hybrid executor)
        self._process_pending_aborts()
        self._process_pending_memory_requeue()
        if self._prefill_helper is not None:
            self._prefill_helper.sync(self._prefill_states)

        # Drain a deferred between-turn reclaim requested by the memory
        # enforcer (only acts when the scheduler is idle).
        self._process_pending_reclaim()

        # Drain async store_cache completions from prior steps. Each completed
        # entry triggers the deferred batch_generator.remove(uid) on the
        # inference thread. Inflight entries are left for a later step.
        drained_async_removes = self._drain_pending_async_removes()
        if drained_async_removes:
            output.has_work = True

        # Check memory pressure and evict if needed (tiered cache)
        if self.memory_monitor is not None:
            self._check_memory_pressure()

        try:
            # Alternate open prefill opportunities so neither admissions nor in-flight chunks starve.
            admit_first = False
            prefilling_before: set[str] | None = None
            prefill_gate_open = self._prefill_gate_open() if self.prefilling else True
            if (
                self._decode_fairness
                and self.prefilling
                and self.waiting
                and prefill_gate_open
            ):
                if not self._decode_contention():
                    # Nothing decodes. Requests that fit in one prefill chunk
                    # go ahead of the in-flight chunk, which then shrinks
                    # while they decode; behind it they would wait for whole
                    # chunks (#5148). Longer ones keep their turn.
                    if all(
                        request.num_prompt_tokens
                        <= Scheduler._base_prefill_step_size(
                            self, 0, request.num_prompt_tokens
                        )
                        for request in self.waiting
                    ):
                        admit_first = True
                        prefilling_before = {
                            request.request_id for request in self.prefilling
                        }
                else:
                    admit_first = self._admit_prefill_next
                    self._admit_prefill_next = not admit_first
            if admit_first:
                scheduled, rejected = self._schedule_waiting()
            # Short requests admitted above that wait to pack go ahead of the head.
            short_first = (
                {r.request_id for r in self.prefilling} - prefilling_before
                if prefilling_before is not None
                else set()
            )

            chunked_scheduled: list[Request] = []
            chunked_rejected: list[RequestOutput] = []
            if self.prefilling and prefill_gate_open:
                self._advance_chunked_prefills(
                    chunked_scheduled, chunked_rejected, first=short_first
                )

            if not admit_first:
                scheduled, rejected = self._schedule_waiting()
            # Merge chunked-prefill completions into the scheduled list.
            if chunked_scheduled:
                scheduled = chunked_scheduled + scheduled
            output.scheduled_request_ids = [r.request_id for r in scheduled]
            output.num_scheduled_tokens = sum(r.num_prompt_tokens for r in scheduled)
            # A step that advanced chunked prefills is work even with no
            # decode running: without this the engine loop sleeps up to
            # step_interval between chunks. A step that merely HELD a
            # prefill for another engine's decode is deliberately not work
            # — the engine-loop sleep is the hold.
            if scheduled or (
                self.prefilling and (prefill_gate_open or self.running)
            ):
                waiting = Scheduler._helper_waiting_jobs(self)
                if waiting and not scheduled and not self.running:
                    waiting[0].wait(_HELPER_POLL_S)
                output.has_work = True
            if chunked_rejected:
                output.outputs.extend(chunked_rejected)
                output.has_work = True
            if rejected:
                output.outputs.extend(rejected)
                output.has_work = True
            if self._pending_prefill_eviction_request is not None:
                output.prefill_eviction_request = self._pending_prefill_eviction_request
                self._pending_prefill_eviction_request = None
                output.has_work = True

            # Run generation step if we have running requests.
            # Use next_generated() which returns only GenerationBatch.Response
            # objects (prefill is handled externally before insert).
            if (
                self.batch_generator is not None or self._vlm_mtp_active
            ) and self.running:
                if self._moe_offload_slots_released:
                    self._moe_offload_slots_released = False
                    self.moe_offload_restore(lambda: Scheduler._clear_cache(self))
                _t_decode_start = time.perf_counter()
                if self.batch_generator is not None:
                    responses = list(self.batch_generator.next_generated())
                else:
                    responses = []
                # Drive vlm_mtp generators alongside BatchGenerator. Order
                # matters only for log determinism; _process_batch_responses
                # is per-uid.
                if self._vlm_mtp_active:
                    responses.extend(self._step_vlm_mtp())
                _decode_dt = time.perf_counter() - _t_decode_start
                self._repay_decode_debt(_decode_dt)
                self._sample_row_decode_rate(len(responses), _decode_dt)
                self._sample_decode_rate(len(responses), _decode_dt)
                output.has_work = True

                if responses:
                    outputs, finished_ids = self._process_batch_responses(responses)
                    output.outputs.extend(outputs)
                    output.finished_request_ids.update(finished_ids)

                    # Periodic decode cache materialization for models whose
                    # KV cache update graph can otherwise grow for thousands of
                    # tokens. MiniMax-M3 has one lazy cache-update chain per
                    # layer; evaluating the cache state periodically cuts those
                    # references before Metal's resource-count limit is hit.
                    self._row_steps_since_kv_cache_eval = getattr(
                        self, "_row_steps_since_kv_cache_eval", 0
                    ) + len({response.uid for response in responses})
                    kv_eval_interval = self._decode_eval_kv_cache_interval
                    if (
                        kv_eval_interval > 0
                        and self._row_steps_since_kv_cache_eval >= kv_eval_interval
                    ):
                        with mx.stream(self._stream):
                            evaluated = _eval_generation_batch_cache(
                                self.batch_generator
                            )
                        logger.debug(
                            "Materialized decode KV cache state: %d arrays",
                            evaluated,
                        )
                        self._row_steps_since_kv_cache_eval = 0

                    self._cleanup_finished(finished_ids)

                    # Periodic Metal allocator cleanup during long decodes.
                    # mx.random.categorical inside the sampler allocates a
                    # tiny scalar via gumbel → uniform on every call.
                    # omlx ships its own non-compiled sampler
                    # (omlx/utils/sampling.py) so that RNG state actually
                    # advances in the server, but the trade-off is that
                    # those scalars accumulate in the IOGPU residency set
                    # — macOS aborts at ~4096 entries. Long contexts
                    # (50k+) decoding thousands of tokens hit that limit
                    # mid-stream. Synchronise the generation stream first
                    # so any in-flight Metal command buffer that still
                    # references buffers we're about to drop has
                    # completed; the allocator only releases pool entries
                    # whose ref count is zero, but the sync guarantees
                    # there is no race window. Decode-only path —
                    # next_generated() returns nothing during prefill, so
                    # we never disrupt prefill activation buffers.
                    self._tokens_since_clear_cache = getattr(
                        self, "_tokens_since_clear_cache", 0
                    ) + len(responses)
                    if self._tokens_since_clear_cache >= 1024:
                        Scheduler._clear_cache(self)
                        self._tokens_since_clear_cache = 0
                        # Refresh the executor-owned MLX active-memory sample.
                        # The background enforcer reads this cached value
                        # during active decode; without a decode-side refresh
                        # it stays frozen at the last prefill's reading for
                        # the whole generation, blinding the hard-watermark
                        # abort to decode-time growth (#3226).
                        self._current_usage_bytes()

        except _PrefillAbortedError:
            # Prefill was interrupted by a pending abort.
            # BatchGenerator is in an inconsistent state (partial
            # prefill), so reset it entirely. Pending aborts will
            # be processed at the start of the next step().
            self.batch_generator = None
            self._current_sampler_params = None
            self._boundary_cache_snapshots.clear()
            if self._boundary_snapshot_store is not None:
                self._boundary_snapshot_store.cleanup_all()
            self._boundary_snapshot_required = None
            # Move any running requests back to waiting so they
            # can be rescheduled with a fresh BatchGenerator.
            self._reschedule_running_requests()

        except (TypeError, AttributeError, ValueError) as e:
            if self._is_cache_corruption_error(e):
                import traceback

                logger.warning(
                    f"Cache corruption detected: {e}, "
                    f"clearing cache and re-prefilling..."
                )
                logger.debug(f"Cache corruption traceback:\n{traceback.format_exc()}")
                # Full reset: clear batch generator, all caches, VLM state
                self._recover_from_cache_error()
                # Reschedule requests for re-prefill from scratch.
                # Requests exceeding max corruption retries are failed.
                failed_ids = self._reschedule_running_requests(is_corruption=True)
                for rid in failed_ids:
                    output.outputs.append(
                        RequestOutput(
                            request_id=rid,
                            finished=True,
                            finish_reason="error",
                            error=(
                                f"Cache corruption not recoverable "
                                f"after retries: {e}"
                            ),
                        )
                    )
                    output.finished_request_ids.add(rid)
            else:
                raise

        except OverflowError as e:
            if self._is_generation_overflow_error(e):
                import traceback

                logger.warning(
                    "Generation overflow detected: %s; resetting decode state "
                    "and retrying affected requests serially",
                    e,
                )
                logger.debug(
                    "Generation overflow traceback:\n%s", traceback.format_exc()
                )
                self._recover_from_generation_overflow_error()
                failed_ids = self._reschedule_generation_overflow_requests()
                for rid in failed_ids:
                    output.outputs.append(
                        RequestOutput(
                            request_id=rid,
                            finished=True,
                            finish_reason="error",
                            error=(
                                "Generation overflow not recoverable after "
                                f"serial retry: {e}"
                            ),
                        )
                    )
                    output.finished_request_ids.add(rid)
                output.has_work = True
            else:
                raise

        except Exception as e:
            import traceback

            logger.error(
                f"Error in batch generation step: {e}\n" f"{traceback.format_exc()}"
            )
            raise

        # Clear finished tracking for next step
        self.finished_req_ids = set()
        self._refresh_generation_overflow_recovery_ids()

        # Periodic Metal cache cleanup
        self._step_counter += 1
        should_clear = self._should_periodic_clear_cache()
        # Deferred post-completion cleanup: fire once the step counter reaches
        # the target set by _cleanup_finished() (#435, #557).
        if (
            self._deferred_clear_at is not None
            and self._step_counter >= self._deferred_clear_at
        ):
            should_clear = (
                should_clear
                or len(self.running) <= 1
                or self._should_clear_after_chunk()
                or mx.get_cache_memory() > self._PRE_STORE_POOL_CLEAR_FLOOR_BYTES
            )
            self._deferred_clear_at = None
        # Hard-pressure reclaim requested by ProcessMemoryEnforcer. Drains via
        # the same _sync_and_clear_cache path so freed hot-cache / pooled
        # buffers are returned to the OS at a synchronized, lock-protected
        # boundary (safe under load) — the idle-gated reclaim above never
        # fires while requests are running, which leaves the freed bytes
        # pooled and the enforcer wedged at hard pressure.
        if self._consume_pressure_clear():
            should_clear = True
        if should_clear or self._row_local_decode_needs_clear():
            Scheduler._clear_cache(self)
            # Route preflight cannot call mx.get_active_memory() from the
            # event-loop thread, so publish a fresh executor-owned sample once
            # the deferred pool reclaim has completed.
            self._current_usage_bytes()
        self._pace_early_kv_growth()
        if (
            self.config.gc_cleanup_interval > 0
            and self._step_counter % self.config.gc_cleanup_interval == 0
        ):
            gc.collect()

        self._publish_admin_snapshot()

        output.ran_prefill_chunk = (
            getattr(self, "_prefill_forwards", 0) != prefill_forwards
        )
        return output

    def _publish_admin_snapshot(self) -> None:
        """Atomically publish a fresh admin-visible snapshot.

        Called from step() on the engine thread, where running/waiting are
        not concurrently mutated. The admin endpoint reads the reference via
        snapshot_for_admin() and never iterates the live structures.
        """
        self._admin_snapshot = {
            "running_by_id": dict(self.running),
            "waiting": list(self.waiting),
        }

    def snapshot_for_admin(self) -> dict[str, Any]:
        """Return the most recently published admin snapshot.

        Reference read is GIL-atomic; the dict itself is no longer mutated
        after publication. May be one step stale, which is fine for dashboard
        polling.
        """
        return self._admin_snapshot

    def get_request(self, request_id: str) -> Request | None:
        """Get a request by ID."""
        return self.requests.get(request_id)

    def remove_finished_request(self, request_id: str) -> Request | None:
        """Remove a finished request from tracking."""
        request = self.requests.pop(request_id, None)
        self._clear_request_admission_bookkeeping(request_id)
        return request

    def get_stats(self) -> dict[str, Any]:
        """Get scheduler statistics."""
        stats = {
            "num_waiting": len(self.waiting),
            "num_prefilling": len(self.prefilling),
            "num_running": len(self.running),
            "num_requests_processed": self.num_requests_processed,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
        }
        stats["packed_prefill"] = dict(self._packed_prefill_stats)
        # Include cache stats
        if self.block_aware_cache is not None:
            stats["ssd_cache"] = self.block_aware_cache.get_stats()
        return stats

    def get_cache_stats(self) -> dict[str, Any] | None:
        """Get cache statistics."""
        if self.block_aware_cache is not None:
            return self.block_aware_cache.get_stats()
        return None

    def reset(self) -> None:
        """Reset the scheduler state."""
        _mtp_priming.clear_owned(getattr(self, "model", None))
        with suppress(Exception):
            get_decode_activity().remove(self._decode_activity_key)
        self._decode_time_owed_s = 0.0
        self._prefill_hold_until = 0.0
        self._admit_prefill_next = False
        # A store_cache worker may still be loading request-local boundary
        # snapshots or publishing blocks. reset() clears both namespaces, so
        # use the same bounded teardown barrier as shutdown() before aborting
        # requests or clearing caches. The drain performs the request-local
        # cleanup only after every future has completed.
        inflight = list(self._inflight_store_futures.values())
        if inflight:
            logger.info(
                "Waiting for %d inflight async store_cache future(s) before reset...",
                len(inflight),
            )
            _done, not_done = concurrent.futures.wait(
                inflight, timeout=FATAL_TEARDOWN_TIMEOUT_S
            )
            if not_done:
                fatal_exit(
                    "Scheduler reset timed out after "
                    f"{FATAL_TEARDOWN_TIMEOUT_S:.0f}s waiting for "
                    f"{len(not_done)} async store_cache future(s)"
                )
                return
            self._drain_pending_async_removes()

        # Drain any pending deferred aborts
        self._pending_abort_ids.clear()
        # Reset clears the cache and must not start stores after the barrier.
        self._abort_keep_cache_ids.clear()

        # Abort all requests directly (reset is synchronous)
        for request_id in list(self.requests.keys()):
            self._do_abort_request(request_id, allow_cache_store=False)

        self.waiting.clear()
        self.prefilling.clear()
        self._prefill_states.clear()
        self.running.clear()
        self.requests.clear()
        self.finished_req_ids.clear()
        _unregister_uid_rows_for_model(self.model)
        self.request_id_to_uid.clear()
        self.uid_to_request_id.clear()
        self._generation_overflow_recovery_ids.clear()
        self._memory_requeue_ids.clear()
        self._pending_memory_requeue = False
        # Async store_cache bookkeeping. shutdown() drains these before us,
        # but clear here too so reset() is safe to call standalone (e.g. tests
        # or recovery paths) without leaking Request refs through stale futures.
        self._pending_async_removes.clear()
        self._inflight_store_futures.clear()
        self._inflight_store_info.clear()
        self._cache_freshness_waits.clear()
        self._ssd_prefetches.clear()
        self._kept_turn_cache = None
        self._prefix_cache_prepared.clear()
        self.batch_generator = None
        self._current_sampler_params = None
        self._boundary_cache_snapshots.clear()
        if self._boundary_snapshot_store is not None:
            self._boundary_snapshot_store.cleanup_all()
        self._boundary_snapshot_required = None

        # Clear caches
        if self.block_aware_cache is not None:
            self.block_aware_cache.clear()
        self._cache_rate_tracker.clear()
        self._boundary_snapshot_diagnostics.clear()
        self._last_prefix_cache_lookup = None

        # Clear detokenizers
        self._request_detokenizers.clear()

        # Clear protocol-specific output parser sessions
        self._output_parser_sessions.clear()

        # Cancel any pending deferred Metal cache clear. A pending idle
        # reclaim is deliberately NOT cancelled -- reset() only drops Python
        # references (which moves bytes INTO the pooled cache), so an
        # enforcer request must survive to the next idle step; dropping it
        # anywhere re-opens the wedge, because the enforcer does not
        # re-issue below hard pressure (issue #2179).
        self._deferred_clear_at = None

    def deep_reset(self) -> None:
        """
        Deep reset that clears ALL cache state including model-level caches.

        This is more aggressive than reset() and should be used when
        switching engines or recovering from errors.
        """
        # Standard reset first
        self.reset()

        # Clear any model-level cache state
        # MLX models may have internal cache references
        if hasattr(self.model, "cache"):
            self.model.cache = None

        # Some MLX models store cache in layers
        if hasattr(self.model, "layers"):
            for layer in self.model.layers:
                if hasattr(layer, "cache"):
                    layer.cache = None
                if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "cache"):
                    layer.self_attn.cache = None

        # Release model and tokenizer references for GC
        self.model = None
        self.tokenizer = None
        self._logprob_detokenizer = None
        self._prefill_helper_retry = None  # Its helper holds the language model.
        self._lora_switch = None

        # Release all cache-related references for GC
        if self._boundary_snapshot_store is not None:
            try:
                self._boundary_snapshot_store.shutdown()
            except Exception as e:
                logger.warning("Boundary snapshot store shutdown error: %s", e)
        self._close_specprefill_draft_cache_manager()
        self.paged_cache_manager = None
        self._draft_prefix_cache = None
        self._specprefill_draft_model = None
        self.block_aware_cache = None
        self.memory_monitor = None
        self._boundary_snapshot_store = None
        # The drafter can retain the target through bound projection methods.
        self._vlm_mtp_drafter = None

        # Force garbage collection of any lingering cache objects
        import gc

        gc.collect()

        logger.info("Deep reset completed - all caches cleared")

    def _store_persistence_progress(self):
        manager = self.paged_ssd_cache_manager
        thread_id = getattr(self, "_store_cache_thread_id", None)
        if manager is None or thread_id is None:
            return None
        return manager.persistence_progress(thread_id)

    def shutdown(self) -> None:
        """
        Graceful shutdown.

        Flushes hot cache to SSD and closes the background writer.
        paged SSD cache files are NOT cleared to allow reuse on reload.
        """
        teardown = getattr(self, "_engine_teardown", None)
        _mtp_priming.clear_owned(getattr(self, "model", None))
        logger.info("Scheduler shutdown initiated...")
        with suppress(Exception):
            get_decode_activity().remove(self._decode_activity_key)
        # The store-cache gate is a non-blocking counter (#1496), so there is
        # no step-thread caller to wake here. Inflight futures are drained
        # below before the executor is asked to shut down.
        # Wait for any inflight async store_cache futures + drain pending
        # batch_generator removes so the writer thread / underlying paged SSD
        # cache see all blocks before close().
        if self._store_cache_executor is not None:
            try:
                inflight = list(self._inflight_store_futures.values())
                if inflight:
                    logger.info(
                        "Waiting for %d inflight async store_cache future(s)...",
                        len(inflight),
                    )
                    if teardown is not None:
                        teardown.set_phase(
                            "store_cache", self._store_persistence_progress
                        )
                    _done, not_done = concurrent.futures.wait(
                        inflight,
                        timeout=(
                            teardown.remaining()
                            if teardown is not None
                            else FATAL_TEARDOWN_TIMEOUT_S
                        ),
                    )
                    if not_done:
                        fatal_exit(
                            "Scheduler shutdown timed out after "
                            f"{FATAL_TEARDOWN_TIMEOUT_S:.0f}s waiting for "
                            f"{len(not_done)} async store_cache future(s)"
                        )
                if teardown is not None:
                    teardown.set_phase("store_cache_cleanup")
                self._drain_pending_async_removes()
                try:
                    clear_future = self._store_cache_executor.submit(
                        clear_thread_streams
                    )
                    clear_future.result(
                        timeout=(
                            teardown.remaining(mlx=True)
                            if teardown is not None
                            else FATAL_TEARDOWN_TIMEOUT_S
                        )
                    )
                except concurrent.futures.TimeoutError:
                    fatal_exit(
                        "Scheduler shutdown timed out after "
                        f"{FATAL_TEARDOWN_TIMEOUT_S:.0f}s while clearing "
                        "the store-cache worker's MLX streams"
                    )
                except Exception as exc:
                    fatal_exit(
                        "Scheduler store-cache worker stream cleanup failed: "
                        f"{exc!r}"
                    )
                self._store_cache_executor.shutdown(wait=False)
                # Final drain after the bounded wait. If all workers finished
                # before the timeout, skipped entries are now drainable. If not,
                # fatal_exit() above terminates the process instead of leaving
                # a partially torn-down engine alive.
                self._drain_pending_async_removes()
            except Exception as e:
                logger.warning(f"Async store_cache shutdown error: {e}")
            self._store_cache_executor = None
            self._store_cache_gate = None
            self._inflight_store_futures.clear()
            self._inflight_store_info.clear()
            self._cache_freshness_waits.clear()
            self._prefix_cache_prepared.clear()
        if self._ssd_prefetch_executor is not None:
            self._ssd_prefetch_stop.set()
            self._ssd_prefetch_executor.shutdown(wait=False, cancel_futures=True)
            self._ssd_prefetch_executor = None
            self._ssd_prefetches.clear()
        if self._boundary_snapshot_store is not None:
            try:
                self._boundary_snapshot_store.cleanup_all()
            except Exception as e:
                logger.warning("Boundary snapshot store cleanup error: %s", e)
            try:
                self._boundary_snapshot_store.shutdown()
            except Exception as e:
                logger.warning("Boundary snapshot store shutdown error: %s", e)
            self._boundary_snapshot_store = None
        self._close_specprefill_draft_cache_manager()
        self._draft_prefix_cache = None
        self._specprefill_draft_model = None
        if self.paged_ssd_cache_manager is not None:
            if teardown is not None:
                teardown.set_phase(
                    "primary_ssd", self.paged_ssd_cache_manager.persistence_progress
                )
                self.paged_ssd_cache_manager.close(teardown=teardown)
                teardown.set_phase("scheduler_cleanup")
            else:
                self.paged_ssd_cache_manager.close()
            self.paged_ssd_cache_manager = None
        # Release whatever the per-path unregisters did not reach, so nothing
        # survives this engine in the module-level row registry.
        _unregister_uid_rows_for_model(self.model)
        logger.info("Scheduler shutdown completed")

    def adjust_store_cache_cap(self, pressure_level: str) -> None:
        """Resize the store-cache gate based on memory pressure (#1383).

        Called from ProcessMemoryEnforcer on every poll. The cap walks one
        step per poll toward its target so transient spikes don't oscillate
        the cap. Bounded by [1, max_num_seqs]:
        - ok pressure: grow cap back toward max_num_seqs.
        - soft/hard pressure: shrink cap so KV cache backlog fits the system.
        """
        gate = self._store_cache_gate
        if gate is None:
            return
        current = gate.cap
        if pressure_level == "ok":
            new = min(self.config.max_num_seqs, current + 1)
        else:
            new = max(1, current - 1)
        if new != current:
            gate.set_cap(new)
            logger.debug(
                "store-cache queue cap: %d -> %d (pressure=%s)",
                current,
                new,
                pressure_level,
            )

    # =========================================================================
    # SSD Cache Methods
    # =========================================================================

    def _set_model_info_for_monitor(self) -> None:
        """Extract model info and set it on memory monitor for estimation."""
        if self.memory_monitor is None:
            return

        try:
            # Try to get model config
            config = None
            if hasattr(self.model, "config"):
                config = self.model.config
            elif hasattr(self.model, "args"):
                config = self.model.args

            if config is None:
                logger.debug("Could not extract model config for memory estimation")
                return

            def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
                if isinstance(obj, dict):
                    return obj.get(key, default)
                return getattr(obj, key, default)

            # VLM / multimodal configs (e.g. Qwen3.6-VL, Gemma-4) nest the
            # language-model dimensions under a sub-config. Prefer
            # ``text_config`` / ``language_config`` / ``llm_config`` when ANY
            # of them exposes the LM layer count, even if the top-level config
            # also has one — on some VLM packs (older Gemma-3, certain Llava /
            # HF auto-wrappers) the top-level field refers to the *vision
            # encoder*, not the LM, and accepting it silently miscalibrates
            # the SDPA-peak estimate by a constant factor (a 40-layer LM
            # wrapped in a 33-layer vision tower under-estimates by ~20 %).
            # Probe both ``num_hidden_layers`` and the legacy ``n_layer`` alias
            # so a GPT-style nested config is also picked up. Falls back to the
            # top-level config only when no sub-config has either field.
            for sub_attr in ("text_config", "language_config", "llm_config"):
                sub = _cfg_get(config, sub_attr)
                if sub is not None and (
                    _cfg_get(sub, "num_hidden_layers") or _cfg_get(sub, "n_layer")
                ):
                    config = sub
                    break

            # Extract KV cache dimensions. Vendor-pinned model ports (the
            # mlx_vlm deepseek_v41 fork) expose their runtime ModelConfig
            # under legacy field names (n_layers / dim / n_heads); without
            # these fallbacks every probe returned None, the whole model-info
            # block was skipped, and the guard priced those models from the
            # footprint-delta EWMA alone.
            num_layers = (
                _cfg_get(config, "num_hidden_layers")
                or _cfg_get(config, "n_layer")
                or _cfg_get(config, "n_layers")
            )
            num_kv_heads = (
                _cfg_get(config, "num_key_value_heads")
                or _cfg_get(config, "num_attention_heads")
                or _cfg_get(config, "n_head")
                or _cfg_get(config, "n_heads")
            )
            head_dim = _cfg_get(config, "head_dim")
            hidden_size = (
                _cfg_get(config, "hidden_size")
                or _cfg_get(config, "n_embd")
                or _cfg_get(config, "dim")
            )

            # Calculate head_dim if not directly available
            if head_dim is None and hidden_size and num_kv_heads:
                num_heads = _cfg_get(config, "num_attention_heads") or num_kv_heads
                head_dim = hidden_size // num_heads

            # Determine the activation dtype from an explicit model property or,
            # for mlx-lm text models (including DeepSeek V4), the embedding
            # weight that produces the hidden-state stream. ``mx.Dtype`` cannot
            # be compared with ``None`` safely, so keep matching guarded.
            model_dtype = getattr(self.model, "dtype", None)
            if model_dtype is None:
                model_body = getattr(self.model, "model", None)
                embed_tokens = getattr(model_body, "embed_tokens", None)
                embed_weight = getattr(embed_tokens, "weight", None)
                model_dtype = getattr(embed_weight, "dtype", None)

            def _dtype_matches(dtype: Any, expected: Any) -> bool:
                if dtype is None:
                    return False
                try:
                    return bool(dtype == expected)
                except (TypeError, ValueError):
                    return False

            # Determine base dtype size for uncompressed KV cache elements.
            base_dtype_size: float = 2  # Default float16/bfloat16
            if _dtype_matches(model_dtype, mx.float32):
                base_dtype_size = 4
            dtype_size = base_dtype_size

            # Extract num_attention_heads (query heads) for SDPA peak estimation
            num_attention_heads = (
                _cfg_get(config, "num_attention_heads")
                or _cfg_get(config, "n_head")
                or num_kv_heads
            )

            # Classify layer cache types for hybrid models
            cache_list_for_tq = None
            actual_kv_cache_layers = None
            num_kv_cache_layers = num_layers
            rotating_layer_specs: list[tuple[int, int]] = []
            arrays_cache_layers = 0
            if not hasattr(self.model, "make_cache"):
                actual_kv_cache_layers = num_layers
            elif collect_kv_layer_specs is not None:
                try:
                    cache_list = self.model.make_cache()
                    cache_list_for_tq = cache_list
                    full_layers, rotating_layer_specs, arrays_cache_layers = (
                        collect_kv_layer_specs(cache_list)
                    )
                    actual_kv_cache_layers = full_layers
                    num_kv_cache_layers = full_layers
                    # Fall back to charging every layer only when
                    # classification found nothing at all. A genuine 0
                    # full-attention count next to rotating/arrays layers
                    # must stay 0, or the rotating term would double-count
                    # on top of a linear all-layers term.
                    if (
                        full_layers == 0
                        and not rotating_layer_specs
                        and not arrays_cache_layers
                    ):
                        num_kv_cache_layers = num_layers
                except Exception:
                    pass

            affine_prefill = False
            if (
                self._turboquant_kv_bits is not None
                and isinstance(head_dim, int)
                and not isinstance(head_dim, bool)
                and head_dim > 0
                and isinstance(actual_kv_cache_layers, int)
                and actual_kv_cache_layers > 0
                and (
                    self._turboquant_eligible(cache_list_for_tq)
                    if cache_list_for_tq is not None
                    else not (
                        self._model_uses_mla() or self._model_uses_attention_sinks()
                    )
                )
            ):
                scheme = getattr(self, "_turboquant_kv_scheme", "turboquant")
                affine_prefill = scheme in ("affine4", "affine8")
                tq_dtype_size = (
                    (
                        ((head_dim * int(self._turboquant_kv_bits) + 31) // 32 * 4 + 4)
                        / head_dim
                    )
                    if affine_prefill
                    else float(self._turboquant_kv_bits) / 8.0 + (2.0 / head_dim)
                )
                if (
                    self._turboquant_skip_last
                    and not isinstance(actual_kv_cache_layers, bool)
                    and actual_kv_cache_layers > 1
                ):
                    dtype_size = (
                        (actual_kv_cache_layers - 1) * tq_dtype_size + base_dtype_size
                    ) / actual_kv_cache_layers
                else:
                    dtype_size = tq_dtype_size

            kv_bytes_per_token = None
            qsa_kv_dtype_size = None
            if estimate_qwen4_exp_kv_bytes_per_token is not None:
                qsa_kv_dtype_size = base_dtype_size
                if (
                    self._turboquant_kv_bits is not None
                    and getattr(self, "_turboquant_kv_scheme", "turboquant")
                    in ("affine4", "affine8")
                    and cache_list_for_tq is not None
                    and any(_is_qsa_kv_cache(c) for c in cache_list_for_tq)
                    and self._turboquant_eligible(cache_list_for_tq)
                    and isinstance(head_dim, int)
                    and head_dim > 0
                ):
                    qsa_bits = int(round(float(self._turboquant_kv_bits)))
                    quant_dtype_size = (
                        (head_dim * qsa_bits + 31) // 32 * 4
                        + 2 * max(1, head_dim // 64) * base_dtype_size
                    ) / head_dim
                    qsa_count = sum(1 for c in cache_list_for_tq if _is_qsa_kv_cache(c))
                    if self._turboquant_skip_last and qsa_count > 1:
                        qsa_kv_dtype_size = (
                            (qsa_count - 1) * quant_dtype_size + base_dtype_size
                        ) / qsa_count
                    else:
                        qsa_kv_dtype_size = quant_dtype_size
                kv_bytes_per_token = estimate_qwen4_exp_kv_bytes_per_token(
                    config,
                    cache_list_for_tq,
                    base_dtype_size,
                    kv_dtype_size=qsa_kv_dtype_size,
                )
            if (
                kv_bytes_per_token is None
                and estimate_mla_kv_bytes_per_token is not None
            ):
                kv_bytes_per_token = estimate_mla_kv_bytes_per_token(
                    config,
                    cache_list_for_tq,
                    base_dtype_size,
                    latent_kv_cache=Scheduler._model_stores_mla_latent(self),
                )
            if kv_bytes_per_token is None:
                kv_bytes_per_token = estimate_mistral_large5_kv_bytes_per_token(
                    config, base_dtype_size
                )
            prefill_memory_profile = (
                make_prefill_memory_profile(
                    config,
                    compute_dtype_size=base_dtype_size,
                    wsdpa_dtype_supported=_dtype_matches(model_dtype, mx.bfloat16),
                    kv_dtype_size=qsa_kv_dtype_size,
                )
                if make_prefill_memory_profile is not None
                else None
            )

            # Truthiness alone isn't enough — MagicMock proxies leaking
            # through the descent (test scaffolds that don't fully spec
            # ``model.config``) are truthy but fail any later numeric
            # comparison (``> 128`` etc.) deep inside MemoryMonitor.
            # Insist on real positive integers before calling.
            def _pos_int(v: Any) -> bool:
                return isinstance(v, int) and not isinstance(v, bool) and v > 0

            if _pos_int(num_layers) and _pos_int(num_kv_heads) and (
                # NoPE MLA can use head_dim=0 because the profile provides its dimensions.
                _pos_int(head_dim) or prefill_memory_profile is not None
            ):
                scratch_bytes, scratch_min_tokens = _prefill_scratch_requirements(
                    self.model
                )

                self.memory_monitor.set_model_info(
                    num_layers=num_layers,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    dtype_size=dtype_size,
                    # TurboQuant converts the prompt's KV only after prefill,
                    # so prefill holds full-width KV and then both copies.
                    # Affine caches stay packed throughout prefill.
                    prefill_dtype_size=(
                        dtype_size
                        if affine_prefill
                        else base_dtype_size + dtype_size
                        if dtype_size != base_dtype_size
                        else None
                    ),
                    affine_prefill=affine_prefill,
                    num_attention_heads=num_attention_heads,
                    num_kv_cache_layers=num_kv_cache_layers,
                    # SDPA scores are materialized at the compute/activation
                    # dtype, not the (possibly fractional TurboQuant) KV width.
                    compute_dtype_size=base_dtype_size,
                    kv_bytes_per_token=kv_bytes_per_token,
                    rotating_layer_specs=rotating_layer_specs,
                    prefill_memory_profile=prefill_memory_profile,
                    # ANE program weights are wired during prefill on top
                    # of KV+SDPA (issue #2841).
                    ane_prefill_transient_bytes=_ane_prefill_transient_bytes(
                        self.model
                    ),
                    prefill_scratch_bytes=scratch_bytes,
                    prefill_scratch_min_tokens=scratch_min_tokens,
                )
                # Fixed recurrent state (GDN/Mamba) can only be measured from
                # a live cache after the first forward; arm a one-shot probe.
                self._fixed_state_measure_armed = arrays_cache_layers > 0

                # Inkling builds its banded relative-position bias as a full
                # [H, LQ, S] tensor before SDPA, Inkling 2 in bounded blocks.
                model_type = str(getattr(self.model, "model_type", "") or "")
                mask_elements = None
                if model_type in INKLING2_MODEL_TYPES:
                    mask_elements = inkling2_prefill_mask_elements()
                full_bias = model_type in ("inkling", "inkling_mm_model")
                self.memory_monitor.set_attention_bias_transient(
                    base_dtype_size if full_bias or mask_elements else None,
                    mask_elements,
                )
                logger.debug(
                    f"Model info for memory estimation: "
                    f"layers={num_layers} ({num_kv_cache_layers} KVCache, "
                    f"rotating={rotating_layer_specs}, "
                    f"arrays={arrays_cache_layers}), "
                    f"kv_heads={num_kv_heads}, q_heads={num_attention_heads}, "
                    f"head_dim={head_dim}, dtype_size={dtype_size}"
                )
            else:
                logger.debug(
                    f"Incomplete model info: layers={num_layers}, "
                    f"kv_heads={num_kv_heads}, head_dim={head_dim}"
                )

        except Exception as e:
            logger.debug(f"Failed to extract model info: {e}")

    def _infer_live_layer_cache_types(
        self,
    ) -> tuple[list[str], float | None, dict[str, list[str]] | None] | None:
        """Infer the layer-cache signature that future SSD saves will use.

        Returns ``(layer_cache_types, turboquant_kv_bits,
        cachelist_subtypes)`` — the predicted per-layer type names, the
        depth requests will quantize at (None when TurboQuant is inactive
        or ineligible), and the sub composition of mixed CacheList layers
        (None when the model has none) — or None when no signature can be
        inferred.
        """
        if not HAS_CACHE_TYPE_HANDLERS or ModelCacheConfig is None:
            return None

        # Build the cache list the same way the request path does
        # (make_prompt_cache defers to model.make_cache when the model
        # defines one, and falls back to plain per-layer KVCache otherwise).
        # Requiring model.make_cache here made the refresh a silent no-op
        # for every plain dense model, so the manager never learned the
        # TurboQuant layout or bit depth (#2045).
        try:
            cache_list = make_prompt_cache(self.model)
        except Exception as e:
            logger.debug("Failed to build cache list for SSD signature: %s", e)
            return None

        if not isinstance(cache_list, (list, tuple)) or not cache_list:
            return None

        cache_list = list(cache_list)
        try:
            model_cache_config = ModelCacheConfig.from_cache_list(
                cache_list,
                model_name=self.config.model_name or "",
            )
            layer_cache_types = model_cache_config.get_type_names()
        except Exception as e:
            logger.debug("Failed to infer SSD layer cache signature: %s", e)
            return None

        if not layer_cache_types:
            return None

        try:
            from .cache.paged_ssd_cache import cachelist_subtypes_from_cache_list

            cachelist_subtypes = cachelist_subtypes_from_cache_list(cache_list)
        except Exception as e:
            logger.debug("Failed to infer CacheList sub composition: %s", e)
            cachelist_subtypes = None

        if self._turboquant_kv_bits is None:
            return layer_cache_types, None, cachelist_subtypes

        try:
            eligible = self._turboquant_eligible(cache_list)
        except Exception as e:
            # Fail safe: committing an un-rewritten (plain-KV) layout here
            # would make the stale-signature sweep evict every valid
            # TurboQuant block, so refuse to infer rather than guess.
            logger.debug("Failed to evaluate TurboQuant SSD signature: %s", e)
            return None
        if not eligible:
            return layer_cache_types, None, cachelist_subtypes

        kv_indices = [
            i for i, c in enumerate(cache_list) if _is_turboquant_kv_family_cache(c)
        ]
        skip_last = self._turboquant_skip_last and len(kv_indices) > 1
        last_kv_idx = kv_indices[-1] if skip_last else -1
        scheme = getattr(self, "_turboquant_kv_scheme", "turboquant")
        packed_type = {
            "affine4": "Affine4KVCache",
            "affine8": "Affine8KVCache",
        }.get(scheme, "TurboQuantKVCache")
        for idx in kv_indices:
            if idx != last_kv_idx and idx < len(layer_cache_types):
                if _is_qsa_kv_cache(cache_list[idx]):
                    layer_cache_types[idx] = "QSAQuantizedKVCache"
                else:
                    layer_cache_types[idx] = packed_type

        # The depth is keyed off the same eligibility gate the request path
        # uses, not the rewritten names: models whose convertible caches sit
        # inside CacheList layers report bare "CacheList" names at every
        # depth, so the bits field is the only signature discriminator for
        # them (#2045).
        return layer_cache_types, float(self._turboquant_kv_bits), cachelist_subtypes

    def refresh_ssd_layer_signature(self) -> list[str] | None:
        """Set the SSD manager's live layer signature before prefix lookup."""
        manager = self.paged_ssd_cache_manager
        if manager is None:
            return None

        inferred = self._infer_live_layer_cache_types()
        if inferred is None:
            if self._turboquant_kv_bits is not None:
                logger.warning(
                    "Could not infer the SSD cache layer signature; "
                    "TurboQuant bit-depth compatibility checks stay disabled "
                    "for this session (stale-depth blocks are not swept)."
                )
            return None
        layer_cache_types, turboquant_kv_bits, cachelist_subtypes = inferred
        numerics = numerics_revision_for_model(self.model, self.config.model_path)

        try:
            set_signature = getattr(manager, "set_expected_layer_signature", None)
            if callable(set_signature):
                set_signature(
                    layer_cache_types,
                    turboquant_kv_bits=turboquant_kv_bits,
                    cachelist_subtypes=cachelist_subtypes,
                    numerics=numerics,
                )
            else:
                manager.adopt_layer_signature_if_unset(layer_cache_types)
            manager.invalidate_stale_layer_signature()
        except Exception as e:
            logger.warning("Failed to refresh SSD layer cache signature: %s", e)
            return None

        if self.paged_cache_manager is not None:
            self.paged_cache_manager.cache_revision = numerics
        return layer_cache_types

    def _init_tiered_cache(self) -> bool:
        """Initialize paged SSD cache components if configured.

        In paged SSD-only mode:
        - All KV cache data is stored on paged SSD via PagedSSDCacheManager
        - PagedCacheManager only stores block metadata (no GPU memory for cache data)
        - BatchGenerator handles GPU memory for active inference
        """
        if not HAS_TIERED_CACHE:
            if self.config.paged_ssd_cache_dir:
                logger.warning(
                    "paged SSD cache requested but ssd_cache/memory_monitor modules "
                    "not available. Install required dependencies."
                )
            return False

        # In paged SSD-only mode, paged_ssd_cache_dir is required
        if not self.config.paged_ssd_cache_dir:
            logger.debug(
                "paged SSD cache not configured (no --ssd-cache-dir specified)"
            )
            return False

        try:
            cache_dir = (
                Path(self.config.paged_ssd_cache_dir)
                if self.config.paged_ssd_cache_dir
                else None
            )

            # Pass current model identity so stale blocks from a prior model
            # version (e.g., 30-layer cache after an upgrade to 40 layers via
            # #1404) are unlinked at startup instead of triggering a layer
            # mismatch reject on every prefix lookup. See #1413.
            expected_num_layers = (
                self.block_aware_cache.expected_num_layers
                if self.block_aware_cache is not None
                else 0
            )

            # Pending-writes queue sizing depends on per-block bytes
            # (block_size × per-token KV). Pass the *final* scheduler
            # block size — possibly adjusted from the config default by
            # RotatingKVCache / ArraysCache logic earlier in
            # ``__init__`` — and a model-derived per-token KV estimate
            # from the memory monitor.
            #
            # Gate on ``has_model_info()`` rather than just non-None:
            # ``estimate_block_memory(1)`` silently substitutes a
            # 7B-class fiction (32 layers × 8 KV heads × 128 head_dim
            # ≈ 128 KB/token) when dims were never set, and feeding
            # that "default" value into the writer-queue formula gives
            # the wrong cap on real workloads. When dims are missing
            # (test fixtures with skeletal model.config, unusual VLM
            # packs the nested-config walk doesn't recognise), pass
            # the PagedSSDCacheManager's 200 KB default explicitly so
            # the cap math degrades to a known constant instead of a
            # model-class fiction. The auto-init in ``Scheduler.__init__``
            # paired with ``_set_model_info_for_monitor()`` means the
            # happy path here is ``has_model_info() is True``; this
            # else branch only fires for skeletal test fixtures.
            if self.memory_monitor is not None and self.memory_monitor.has_model_info():
                # ``estimate_block_memory(1)`` returns the per-token K+V
                # bytes for the layers that actually retain KV state at the
                # dtype the monitor was configured with. Recurrent layers
                # keep fixed state and must not inflate the block estimate.
                # A rotating-only or ArraysCache-only layout therefore has a
                # legitimate zero estimate; it is not a safe queue-sizing
                # value because the cap formula would treat every block as a
                # one-byte payload and select the 256-entry ceiling.
                estimated_kv_bytes_per_token = (
                    self.memory_monitor.estimate_block_memory(1)
                )
                expected_kv_bytes_per_token = (
                    estimated_kv_bytes_per_token
                    if estimated_kv_bytes_per_token > 0
                    else 200_000  # PagedSSDCacheManager default
                )
                if estimated_kv_bytes_per_token <= 0:
                    logger.debug(
                        "No per-token KV layers detected; using the "
                        "PagedSSDCacheManager default for pending-write sizing"
                    )
            else:
                expected_kv_bytes_per_token = 200_000  # PagedSSDCacheManager default

            # Initialize paged SSD cache manager for SSD storage
            self.paged_ssd_cache_manager = PagedSSDCacheManager(
                cache_dir=cache_dir,
                max_size_bytes=self.config.paged_ssd_cache_max_size,
                auto_size=self.config.paged_ssd_cache_auto_size,
                hot_cache_max_bytes=self.config.hot_cache_max_size,
                hot_cache_only=self.config.hot_cache_only,
                compression=self.config.cache_compression,
                hot_cache_write_through=self.config.hot_cache_write_through,
                hot_cache_budget=self.config.hot_cache_budget,
                gdn_ssd_split_enabled=self.config.gdn_ssd_split_enabled,
                expected_model_name=self.config.model_name or "",
                expected_num_layers=expected_num_layers,
                expected_block_size=self.config.paged_cache_block_size,
                expected_block_size_tokens=self.config.paged_cache_block_size,
                expected_kv_bytes_per_token=expected_kv_bytes_per_token,
                gdn_sidecar_state_dtype=self.config.gdn_sidecar_state_dtype,
            )

            # Connect paged SSD cache manager to PagedCacheManager
            if self.paged_cache_manager is not None:
                self.paged_cache_manager.set_paged_ssd_cache_manager(
                    self.paged_ssd_cache_manager
                )

            # Connect paged SSD cache manager to BlockAwarePrefixCache for paged SSD-only mode
            if self.block_aware_cache is not None:
                self.block_aware_cache.set_paged_ssd_cache_manager(
                    self.paged_ssd_cache_manager
                )

            # Initialize boundary snapshot SSD store for offloading
            # non-sliceable cache snapshots during prefill.
            # Skip in hot_cache_only mode since snapshots would never be written.
            if BoundarySnapshotSSDStore is not None and not self.config.hot_cache_only:
                try:
                    self._boundary_snapshot_store = BoundarySnapshotSSDStore(
                        base_dir=Path(self.config.paged_ssd_cache_dir),
                        pending_max_bytes=self.config.gdn_ssd_pending_max_bytes,
                        gdn_sidecar_state_dtype=(
                            self.config.gdn_sidecar_state_dtype
                            if self.config.gdn_ssd_split_enabled
                            else "fp32"
                        ),
                        compression=self.config.cache_compression,
                        gdn_ssd_split_enabled=self.config.gdn_ssd_split_enabled,
                    )
                    if self.block_aware_cache is not None:
                        self.block_aware_cache.set_gdn_checkpoint_loader(
                            self._boundary_snapshot_store.load_file,
                            dequantization_counter=lambda: (
                                self._boundary_snapshot_store.gdn_state_dequantizations
                            ),
                        )
                        boundary_store = self._boundary_snapshot_store
                        paged_ssd_manager = self.paged_ssd_cache_manager
                        self.block_aware_cache.set_exact_gdn_checkpoint_writer(
                            lambda **kwargs: _BoundarySnapshotProvider.stage_and_commit(
                                store=boundary_store,
                                paged_ssd_manager=paged_ssd_manager,
                                **kwargs,
                            )
                        )
                except Exception as e:
                    logger.debug(
                        "Failed to initialize boundary snapshot SSD store: %s", e
                    )

            if self.config.hot_cache_only:
                logger.info(
                    f"hot-cache-only mode enabled: "
                    f"hot_cache_max={self._format_bytes(self.config.hot_cache_max_size)}, "
                    f"block_size={self.config.paged_cache_block_size} tokens"
                )
            else:
                logger.info(
                    f"paged SSD cache enabled: "
                    f"cache_dir={self.config.paged_ssd_cache_dir}, "
                    f"max_size={self._format_bytes(self.paged_ssd_cache_manager.max_size)}, "
                    f"block_size={self.config.paged_cache_block_size} tokens"
                )
            return True

        except Exception as e:
            logger.error(f"Failed to initialize paged SSD cache: {e}")
            self.paged_ssd_cache_manager = None
            return False

    def _disable_paged_cache_components(self) -> None:
        """Clear paged-cache runtime state after SSD cache setup fails."""
        if self.paged_ssd_cache_manager is not None:
            try:
                self.paged_ssd_cache_manager.close()
            except Exception as e:
                logger.debug("Failed to close paged SSD cache manager: %s", e)
        self.paged_ssd_cache_manager = None
        self.paged_cache_manager = None
        self.block_aware_cache = None
        self._boundary_snapshot_store = None

    def _check_memory_pressure(self) -> None:
        """Check memory and evict blocks if needed.

        In paged SSD-only mode, memory pressure is not monitored since
        KV cache data is stored on paged SSD, not GPU memory.
        """
        # In paged SSD-only mode, memory_monitor is not used
        # All KV cache data is on paged SSD, so no GPU memory pressure from PagedCache
        pass

    def _restore_block_from_cold(self, block_id: int, block_hash: bytes) -> bool:
        """
        Restore a block from cold storage (deprecated in paged SSD-only mode).

        In paged SSD-only mode, blocks don't store cache_data. Data is loaded
        directly from SSD when needed via reconstruct_cache().

        Kept for API compatibility.

        Args:
            block_id: Block ID to restore.
            block_hash: Block's content hash.

        Returns:
            True if block exists in cold storage.
        """
        if self.paged_ssd_cache_manager is None or self.paged_cache_manager is None:
            return False

        # In paged SSD-only mode, just verify block exists on paged SSD
        if not self.paged_ssd_cache_manager.has_block(block_hash):
            logger.warning(f"Block {block_id} not found in cold storage")
            return False

        # Touch the block to update LRU
        block = (
            self.paged_cache_manager.blocks[block_id]
            if block_id < len(self.paged_cache_manager.blocks)
            else None
        )
        if block:
            block.touch()

        logger.debug(
            f"Block {block_id} verified on paged SSD (hash={block_hash.hex()[:16]}...)"
        )
        return True

    def _collect_cache_counters(self) -> dict[str, int] | None:
        if self.block_aware_cache is None:
            return None

        prefix_stats = self.block_aware_cache.get_stats()
        counters = {
            "prefix_hits": prefix_stats.hits,
            "prefix_misses": prefix_stats.misses,
            "prefix_tokens_matched": prefix_stats.tokens_matched_total,
            "prefix_tokens_requested": prefix_stats.tokens_requested_total,
            "prefix_tokens_saved": prefix_stats.tokens_saved,
            "evictions": prefix_stats.evictions,
            "target_static_hits": prefix_stats.exact_prefix_hits,
            "target_static_misses": prefix_stats.exact_prefix_misses,
            "target_static_tokens_restored": (
                prefix_stats.exact_prefix_tokens_restored
            ),
        }

        # Target exact-prefix and draft ordinary-prefix reuse are separate
        # model-specific caches, so expose their counters independently.
        draft_prefix_cache = self._draft_prefix_cache
        if draft_prefix_cache is not None:
            draft_stats = draft_prefix_cache.get_stats()
            counters.update(
                {
                    "draft_prefix_hits": draft_stats.hits,
                    "draft_prefix_misses": draft_stats.misses,
                    "draft_prefix_tokens_saved": draft_stats.tokens_saved,
                }
            )

        if self.paged_ssd_cache_manager is not None:
            ssd = self.paged_ssd_cache_manager.get_stats()
            hot_hits = ssd.hot_cache_hits
            total_loads = ssd.loads
            counters.update(
                {
                    "ssd_hot_hits": hot_hits,
                    "ssd_disk_loads": max(0, total_loads - hot_hits),
                    "ssd_saves": ssd.saves,
                    "ssd_errors": ssd.errors,
                    "hot_cache_evictions": ssd.hot_cache_evictions,
                    "hot_cache_promotions": ssd.hot_cache_promotions,
                }
            )

        return counters

    def get_ssd_cache_stats(self) -> dict[str, Any] | None:
        """Get paged SSD + prefix cache observability statistics."""
        stats = {}

        if self.paged_ssd_cache_manager is not None:
            stats["ssd_cache"] = self.paged_ssd_cache_manager.get_stats()

        if self.paged_cache_manager is not None:
            stats["indexed_blocks"] = self.paged_cache_manager.cold_block_count
            stats["block_size"] = self.config.paged_cache_block_size

        if self._boundary_snapshot_store is not None:
            stats["gdn_staging"] = {
                "pending_bytes": self._boundary_snapshot_store.pending_bytes,
                "pending_peak_bytes": (
                    self._boundary_snapshot_store.pending_peak_bytes
                ),
                "backpressure_ms": self._boundary_snapshot_store.backpressure_ms,
                "state_dtype": (
                    self._boundary_snapshot_store.gdn_sidecar_state_dtype
                ),
                "state_dequantizations": (
                    self._boundary_snapshot_store.gdn_state_dequantizations
                ),
                "encode_failures": (
                    self._boundary_snapshot_store.gdn_encode_failures
                ),
                "decode_failures": (
                    self._boundary_snapshot_store.gdn_decode_failures
                ),
                "capability_fallbacks": (
                    self._boundary_snapshot_store.gdn_capability_fallbacks
                ),
                "legacy_fp32_fallbacks": (
                    self.paged_ssd_cache_manager.gdn_legacy_fp32_fallbacks
                    if self.paged_ssd_cache_manager is not None
                    else 0
                ),
                "sidecar_count": (
                    self.paged_ssd_cache_manager.gdn_sidecar_count
                    if self.paged_ssd_cache_manager is not None
                    else 0
                ),
                "sidecar_size_bytes": (
                    self.paged_ssd_cache_manager.gdn_sidecar_size_bytes
                    if self.paged_ssd_cache_manager is not None
                    else 0
                ),
            }

        if self.block_aware_cache is not None:
            prefix_stats = self.block_aware_cache.get_stats_dict()
            stats["prefix_cache"] = prefix_stats
            stats["boundary_snapshots"] = (
                self._boundary_snapshot_diagnostics.snapshot()
            )
            if self._last_prefix_cache_lookup is not None:
                stats["last_prefix_lookup"] = dict(
                    self._last_prefix_cache_lookup
                )
            specprefill_cache_stats = {
                "target_static_hits": prefix_stats["exact_prefix_hits"],
                "target_static_misses": prefix_stats["exact_prefix_misses"],
                "target_static_tokens_restored": prefix_stats[
                    "exact_prefix_tokens_restored"
                ],
                "target_static_stores": prefix_stats["exact_prefix_stores"],
                "target_static_store_failures": prefix_stats[
                    "exact_prefix_store_failures"
                ],
            }
            if self._draft_prefix_cache is not None:
                draft_stats = self._draft_prefix_cache.get_stats()
                specprefill_cache_stats.update(
                    {
                        "draft_prefix_hits": draft_stats.hits,
                        "draft_prefix_misses": draft_stats.misses,
                        "draft_prefix_tokens_saved": draft_stats.tokens_saved,
                    }
                )
            stats["specprefill_cache"] = specprefill_cache_stats

        counters = self._collect_cache_counters()
        if counters:
            stats["cache_rates"] = self._cache_rate_tracker.snapshot_and_get_rates(
                counters
            )

        return stats if stats else None

    # Alias for backwards compatibility
    get_tiered_cache_stats = get_ssd_cache_stats

    @staticmethod
    def _format_bytes(bytes_value: int) -> str:
        """Format bytes as human-readable string."""
        if bytes_value >= 1024**3:
            return f"{bytes_value / 1024**3:.2f} GB"
        elif bytes_value >= 1024**2:
            return f"{bytes_value / 1024**2:.2f} MB"
        elif bytes_value >= 1024:
            return f"{bytes_value / 1024:.2f} KB"
        else:
            return f"{bytes_value} B"
