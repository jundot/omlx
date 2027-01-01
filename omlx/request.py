# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-mlx (https://github.com/vllm-project/vllm-mlx).
"""
Request management for oMLX continuous batching.

This module provides Request and RequestStatus classes adapted from vLLM's
request management system, simplified for MLX backend.
"""

import enum
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

if TYPE_CHECKING:
    from .cache.paged_cache import BlockTable

# The live decode rate covers this much recent wall time.
DECODE_RATE_WINDOW_S = 3.0
_DECODE_MARK_INTERVAL_S = 0.5

DecodeMarks = tuple[tuple[float, int], ...]


def add_decode_mark(
    marks: DecodeMarks, tokens: int, last_at: float | None, now: float
) -> DecodeMarks:
    """Return ``marks`` with a (time, tokens) checkpoint for ``now``.

    ``tokens`` is the count before the tokens that arrive at ``now``, and
    ``last_at`` is when the previous ones arrived. The result is a new tuple,
    so a reader on another thread never sees a partial update.
    """
    if marks and now - marks[-1][0] < _DECODE_MARK_INTERVAL_S:
        return marks
    fresh: DecodeMarks = ((now, tokens),)
    if marks and last_at is not None and now - last_at >= _DECODE_MARK_INTERVAL_S:
        # No token since ``last_at``: pin the count at both ends of the gap.
        fresh = ((last_at, tokens), (now, tokens))
    keep = 0
    while keep + 1 < len(marks) and now - marks[keep + 1][0] >= DECODE_RATE_WINDOW_S:
        keep += 1
    return marks[keep:] + fresh


def live_decode_rate(
    marks: DecodeMarks,
    tokens: int,
    last_at: float | None,
    started_at: float | None,
    now: float,
) -> float:
    """Output tokens per second over about the last DECODE_RATE_WINDOW_S.

    A decoding row is measured from the window start to its newest mark. A
    row with no token for a mark interval is measured up to ``now``, so its
    rate falls to zero within one window. A row younger than the window
    reports its average since ``started_at``.
    """
    start = now - DECODE_RATE_WINDOW_S
    if marks and marks[0][0] <= start:
        points = marks
        if last_at is None or now - last_at >= _DECODE_MARK_INTERVAL_S:
            idle_since = max(last_at or 0.0, marks[-1][0])
            points = (*marks, (idle_since, tokens), (now, tokens))
        end = points[-1]
        before = points[0]
        for point in points[1:]:
            if point[0] > start:
                span = point[0] - before[0]
                share = (start - before[0]) / span if span > 0 else 0.0
                at_start = before[1] + (point[1] - before[1]) * share
                return max(0.0, end[1] - at_start) / (end[0] - start)
            before = point
    elapsed = now - started_at if started_at else 0.0
    return tokens / elapsed if elapsed > 0 else 0.0


class RequestStatus(enum.IntEnum):
    """Status of a request in the scheduling system."""

    # Request is waiting to be scheduled
    WAITING = enum.auto()
    # Request is currently being processed (generating tokens)
    RUNNING = enum.auto()
    # Request was preempted and needs to be resumed
    PREEMPTED = enum.auto()
    # Request finished successfully (hit stop token)
    FINISHED_STOPPED = enum.auto()
    # Request finished due to max_tokens limit
    FINISHED_LENGTH_CAPPED = enum.auto()
    # Request was aborted by user
    FINISHED_ABORTED = enum.auto()

    @staticmethod
    def is_finished(status: "RequestStatus") -> bool:
        """Check if the status indicates a finished request."""
        return status > RequestStatus.PREEMPTED

    @staticmethod
    def get_finish_reason(status: "RequestStatus") -> Optional[str]:
        """Get the finish reason string for a finished status."""
        if status == RequestStatus.FINISHED_STOPPED:
            return "stop"
        elif status == RequestStatus.FINISHED_LENGTH_CAPPED:
            return "length"
        elif status == RequestStatus.FINISHED_ABORTED:
            return "abort"
        return None


@dataclass
class SamplingParams:
    """Sampling parameters for text generation."""

    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 0  # 0 means disabled
    min_p: float = 0.0
    xtc_probability: float = 0.0
    xtc_threshold: float = 0.1
    repetition_penalty: float = 1.0
    # Look-back window (tokens) for the repetition penalty. None = engine
    # default (mlx-lm uses 20). Loop units longer than the window never
    # overlap their own penalty context.
    repetition_context_size: Optional[int] = None
    # Ban tokens that would repeat an n-gram of this size (0 = off), looking
    # only at the last ngram_window tokens when that is set (0 = all tokens).
    no_repeat_ngram_size: int = 0
    ngram_window: int = 0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    stop: Optional[List[str]] = None
    stop_token_ids: Optional[List[int]] = None
    # Forced-length generation (benchmark use): when True the model's own
    # EOS/EOT/generation_config stop tokens do not end generation — only
    # max_tokens does. Request-level stop strings / stop_token_ids still
    # stop as usual.
    ignore_eos: bool = False

    # Logprobs settings (memory optimization: disabled by default)
    logprobs: bool = False  # Whether to return logprobs
    top_logprobs: Optional[int] = None  # Number of top logprobs (1-20)
    logit_bias: dict[int, float] | None = None

    # Thinking budget (None = unlimited thinking)
    thinking_budget: Optional[int] = None

    # Compiled grammar for constrained decoding (xgrammar CompiledGrammar).
    # Typed as Any to avoid a hard dependency on xgrammar at import time.
    compiled_grammar: Any = None

    # Seed for reproducible generation (best-effort, per OpenAI spec)
    seed: Optional[int] = None

    # Stop strings skip the leading think block. Set by the APIs that return
    # reasoning separately; /v1/completions returns it inline.
    stop_skips_reasoning: bool = False

    # Read-only logits processor, applied after every other processor.
    logits_observer: Any = None

    # Activation steering pack (omlx.steering.SteeringPack) the request runs with.
    steering_pack: Any = None

    def __post_init__(self):
        if self.stop is None:
            self.stop = []
        if self.stop_token_ids is None:
            self.stop_token_ids = []


@dataclass
class Request:
    """
    Represents a single inference request in the scheduling system.

    Adapted from vLLM's Request class with simplifications for MLX backend.

    Attributes:
        request_id: Unique identifier for this request
        prompt: The input prompt (string or token ids)
        prompt_token_ids: Tokenized prompt
        sampling_params: Parameters for generation
        arrival_time: When the request was received
        status: Current status of the request
        num_prompt_tokens: Number of tokens in the prompt
        num_computed_tokens: Number of tokens processed so far
        output_token_ids: Generated token ids
        output_text: Generated text (decoded)
    """

    request_id: str
    prompt: Union[str, List[int]]
    sampling_params: SamplingParams
    arrival_time: float = field(default_factory=time.monotonic)
    priority: int = 0  # Lower is higher priority
    adapter: str | None = None

    # Set after tokenization
    prompt_token_ids: Optional[List[int]] = None
    num_prompt_tokens: int = 0

    # Generation state
    status: RequestStatus = RequestStatus.WAITING
    num_computed_tokens: int = 0
    output_token_ids: List[int] = field(default_factory=list)
    output_text: str = ""
    generation_started_at: Optional[float] = None
    prefill_started_at: Optional[float] = None
    prefill_due: int = 0
    last_activity_at: Optional[float] = None
    # (time, output tokens) checkpoints for the live decode rate, oldest first.
    decode_marks: DecodeMarks = ()

    # For BatchGenerator integration
    batch_uid: Optional[int] = None  # UID assigned by BatchGenerator

    # Prefix cache fields
    prompt_cache: Optional[List[Any]] = None  # Cached KV state from prefix cache
    cached_tokens: int = 0  # Prefix tokens in KV, including resumed prefill
    prefill_resumed_tokens: int = 0  # Locally computed tokens retained after a pause
    remaining_tokens: Optional[List[int]] = None  # Tokens still needing processing
    prompt_logits: Any | None = None

    # Paged cache fields (for BlockAwarePrefixCache)
    block_table: Optional["BlockTable"] = None  # Block table for paged cache
    shared_prefix_blocks: int = 0  # Number of shared prefix blocks
    # Ordinary prefix reuse awaiting scheduling validation; None once recorded.
    pending_prefix_cache_tokens: int | None = None
    prefix_published_tokens: int = 0

    # Memory-pressure requeue. The first ``requeued_output_tokens`` outputs
    # are folded into ``prompt_token_ids`` so re-admission prefills them;
    # ``requeue_row_state`` carries the row's sampler, logits processors and
    # stop matcher into the next insert.
    memory_requeues: int = 0
    requeued_output_tokens: int = 0
    requeue_reported_cached_tokens: int = 0
    requeue_row_state: Optional[Tuple[Any, List[Any], Any]] = None
    # Token index after the last media placeholder. Embeddings are gone by
    # then, so the resumed prefix must cover every media token.
    requeue_media_end: int = 0

    skip_cache_store: bool = False
    # Emit per-chunk timing diagnostics for an internal throughput benchmark.
    # This is never set by ordinary API traffic.
    benchmark_trace: bool = False
    benchmark_ane_sequence_length: int = 0
    # Effective prefill widths observed by the scheduler. These are populated
    # only for benchmark_trace requests so the benchmark summary can distinguish
    # a requested scheduler step from the model calls actually delivered after
    # cache-boundary and memory clamps.
    benchmark_prefill_chunks: List[int] = field(default_factory=list)
    benchmark_requested_steps: List[int] = field(default_factory=list)
    benchmark_boundary_enabled: bool = False
    benchmark_cache_block_size: int = 0
    # MoE expert offload counters when the request was added.
    moe_offload_start: Optional[Dict[str, Any]] = None

    # Multimodal content (images, video)
    images: Optional[List[Any]] = None
    videos: Optional[List[Any]] = None

    # VLM (Vision-Language Model) fields
    vlm_inputs_embeds: Optional[Any] = (
        None  # Pre-computed vision+text embeddings (mx.array)
    )
    vlm_extra_kwargs: Optional[Dict[str, Any]] = (
        None  # Model-specific kwargs (e.g., position_ids)
    )
    vlm_image_hash: Optional[str] = None  # SHA256 hash of images for prefix cache
    vlm_cache_key_start: int = 0  # Token index where image-specific cache keying starts
    vlm_cache_key_ranges: Optional[List[Tuple[int, str]]] = (
        None  # [(token_start, cumulative_image_hash)]
    )
    rope_deltas: float = 0.0  # Per-request mRoPE position delta (set after VLM prefill)

    @property
    def lora_cache_keys(self) -> Optional[Tuple[str, str]]:
        """The LoRA adapter this request runs with, as prefix cache extra_keys."""
        return None if self.adapter is None else ("lora", self.adapter)

    @property
    def _weight_cache_keys(self) -> Tuple[str, ...]:
        """Cache keys of what changes the weights' output: LoRA adapter and steering pack."""
        pack = self.sampling_params.steering_pack
        return (*(self.lora_cache_keys or ()), *((pack.cache_key,) if pack else ()))

    @property
    def vlm_extra_keys_for_cache(self) -> Optional[Tuple[str, ...]]:
        """LoRA adapter, steering pack and whole-request image hash as extra_keys tuple."""
        keys = self._weight_cache_keys
        if self.vlm_image_hash:
            keys += (self.vlm_image_hash,)
        return keys or None

    @property
    def vlm_extra_key_token_start_for_cache(self) -> Optional[int]:
        """Token index where image-specific cache keying begins."""
        if self.vlm_image_hash:
            return self.vlm_cache_key_start
        return None

    @property
    def vlm_extra_key_ranges_for_cache(
        self,
    ) -> Optional[List[Tuple[int, Tuple[str, ...]]]]:
        """Segmented VLM cache key ranges for per-image-turn keying.

        An adapter or a steering pack changes the KV from token 0 on, so it keys every block.
        """
        ranges, weights = self.vlm_cache_key_ranges, self._weight_cache_keys
        if self.sampling_params.steering_pack and not ranges and self.vlm_image_hash:
            ranges = [(self.vlm_cache_key_start, self.vlm_image_hash)]
        if not ranges and not self.sampling_params.steering_pack:
            return None
        ranges = [(start, (*weights, image)) for start, image in ranges or ()]
        return [(0, weights), *ranges] if weights else ranges

    # Metadata
    finish_reason: Optional[str] = None

    # Reasoning model support (for models with <think> tags)
    needs_think_prefix: bool = False  # True if prompt ends with <think> token
    preserve_reasoning: bool = False  # history keeps the <think> output, so output tokens are cacheable
    think_prefix_sent: bool = False  # Track if prefix already sent
    # Engine burst loop: set once a chunk with client-visible text is released.
    first_text_released: bool = False
    # Close-think token matched to the prompt's opener for multi-marker parsers
    think_end_token_id: int | None = None

    # Harmony model support (gpt-oss models)
    is_harmony_model: bool = False  # True if model uses Harmony format

    # SpecPrefill (sparse prefill for MoE models)
    specprefill_indices: Optional[Any] = None  # mx.array of selected token indices
    specprefill_total_tokens: int = 0  # Original total token count (M)
    specprefill_position_offset: int = 0  # RoPE offset = M - N
    specprefill_system_end: int = 0  # Token index where system prompt ends

    # Chat template suffix after the last message; the tail snapshot ends before it.
    generation_prompt_text: Optional[str] = None
    generation_prompt_start: int = 0  # Token index where the generation prompt starts
    generation_prompt_persists: bool = False  # History keeps the generation prompt

    # Rendered leading system block; a shared tail snapshot ends where it does.
    system_prefix_ids: Optional[List[int]] = None
    system_prefix_end: int = 0  # Token index where the shared system prefix ends
    junction_end: int = 0  # Where this prompt branches off a recent stored sequence

    # Cache corruption recovery
    cache_corruption_retries: int = 0  # Per-request corruption retry counter
    generation_overflow_retries: int = 0  # Per-request __next_prime retry counter

    # Prefill memory-pressure recovery
    prefill_oom_retries: int = 0  # Per-request prefill-OOM requeue counter
    prefill_eviction_retries: int = (
        0  # Per-request prefill-headroom eviction phase counter
    )
    prefill_offload_pauses: int = 0  # Pauses that released MoE offload slots
    packed_prefill_excluded: bool = False  # Retries alone after a failed pack
    join_waited: bool = False

    # Request-scoped tool schemas used by protocol output parsers.
    tools: list[dict[str, Any]] | None = None
    bypass_prefix_cache: bool = False

    def __post_init__(self) -> None:
        if self.bypass_prefix_cache:
            self.skip_cache_store = True

    @property
    def num_output_tokens(self) -> int:
        """Number of output tokens generated so far."""
        return len(self.output_token_ids)

    @property
    def num_tokens(self) -> int:
        """Total number of tokens (prompt + output)."""
        return self.num_prompt_tokens + self.num_output_tokens

    @property
    def max_tokens(self) -> int:
        """Maximum output tokens for this request."""
        return self.sampling_params.max_tokens

    def mark_decode_progress(self, now: float) -> None:
        """Checkpoint the output token count before this step's tokens land."""
        self.decode_marks = add_decode_mark(
            self.decode_marks, self.num_output_tokens, self.last_activity_at, now
        )

    def is_finished(self) -> bool:
        """Check if request has finished."""
        return RequestStatus.is_finished(self.status)

    def get_finish_reason(self) -> Optional[str]:
        """Get the finish reason if finished."""
        if self.finish_reason:
            return self.finish_reason
        return RequestStatus.get_finish_reason(self.status)

    def append_output_token(self, token_id: int) -> None:
        """Append a generated token to the output."""
        self.output_token_ids.append(token_id)
        self.num_computed_tokens += 1

    def set_finished(self, status: RequestStatus, reason: Optional[str] = None) -> None:
        """Mark the request as finished."""
        self.status = status
        self.finish_reason = reason or RequestStatus.get_finish_reason(status)

    def __lt__(self, other: "Request") -> bool:
        """Compare requests for priority queue ordering."""
        if self.priority != other.priority:
            return self.priority < other.priority
        return self.arrival_time < other.arrival_time

    def __hash__(self) -> int:
        return hash(self.request_id)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Request):
            return False
        return self.request_id == other.request_id


@dataclass
class TokenLogprob:
    """Log probability of one generated token or of one alternative to it."""

    token_id: int
    text: str
    token_bytes: List[int]
    logprob: float
    top: List["TokenLogprob"] = field(default_factory=list)


@dataclass
class RequestOutput:
    """
    Output for a single request after a generation step.

    This is returned by the engine to communicate results back to the API layer.
    """

    request_id: str
    # New tokens generated in this step
    new_token_ids: List[int] = field(default_factory=list)
    new_text: str = ""
    # Cumulative output
    output_token_ids: List[int] = field(default_factory=list)
    output_text: str = ""
    # Status
    finished: bool = False
    finish_reason: Optional[str] = None
    # Timing
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # Internal producer-side timestamp for the first generated token included in
    # this output. Consumers may receive aggregated chunks later than the token
    # was actually produced, so benchmark code must not rely only on receive time.
    generated_at: Optional[float] = None
    # Internal producer-side timestamp for the latest generated token included
    # in this output. This lets aggregated chunks preserve the decode interval.
    generated_until: Optional[float] = None
    # Timestamp of the very first generated token for this request (perf_counter).
    # Set by non-streaming generate() to allow TTFT / prefill-duration estimation.
    first_token_at: Optional[float] = None

    # Tool calls (for Harmony and other models with tool calling support)
    tool_calls: Optional[List[Dict[str, str]]] = None
    # One entry per token in new_token_ids when the request asked for logprobs.
    logprobs: Optional[List[TokenLogprob]] = None
    # Prefix cache stats
    cached_tokens: int = 0
    # Error message (set when engine encounters an unrecoverable error)
    error: Optional[str] = None
    # Structured internal error classification for API-layer mapping.
    error_code: Optional[str] = None
    error_metadata: Optional[Dict[str, Any]] = None
    # Internal benchmark instrumentation copied from the originating request.
    benchmark_prefill_chunks: List[int] = field(default_factory=list)
    benchmark_requested_steps: List[int] = field(default_factory=list)
    benchmark_boundary_enabled: bool = False
    benchmark_cache_block_size: int = 0

    @property
    def usage(self) -> Dict[str, int]:
        """Return usage statistics compatible with OpenAI API."""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }
