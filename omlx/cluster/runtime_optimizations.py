# SPDX-License-Identifier: Apache-2.0
"""Capability-gated optimizations for the pinned MLX-LM pipeline worker."""

from __future__ import annotations

import importlib
import inspect
import math
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from .performance import ExecutionSettings


def _capability(
    *,
    enabled: bool,
    active: bool,
    reason: str,
) -> dict[str, Any]:
    return {
        "enabled": bool(enabled),
        "active": bool(active),
        "reason": reason,
    }


def _supports_coordinator_sampling(
    pipeline_model: Any,
    *,
    batchable: bool,
    world_size: int,
) -> tuple[bool, str]:
    if world_size < 2:
        return False, "requires more than one pipeline rank"
    if not batchable:
        return False, "model is not compatible with MLX-LM continuous batching"
    call = type(pipeline_model).__dict__.get("__call__")
    if not callable(call):
        return False, "pipeline model has no callable forward path"
    try:
        source = inspect.getsource(call)
    except (OSError, TypeError):
        return False, "pipeline forward source is unavailable for validation"
    required = (
        "pipeline_rank",
        "pipeline_size",
        "distributed.all_gather",
        "distributed.send",
    )
    if any(token not in source for token in required):
        return False, "pipeline forward does not match the validated output contract"
    if source.count("distributed.all_gather") != 1:
        return False, "pipeline forward has an ambiguous collective output path"
    if source.count("distributed.send") != 1:
        return False, "pipeline forward has an ambiguous send path"
    return True, "validated final hidden-state gather replaced by token all-sum"


def _supports_native_async_step(generation_batch: Any) -> bool:
    step = getattr(generation_batch, "_step", None)
    try:
        source = inspect.getsource(step)
    except (OSError, TypeError):
        return False
    return "async_eval" in source and "_next_tokens" in source


def _supports_rank_zero_logits(model: Any) -> tuple[bool, int, str]:
    """Validate that worker ranks may advance the model without an LM head."""

    if not getattr(model, "_omlx_supports_rank_zero_logits", False):
        return False, 0, "model adapter has no rank-zero logits contract"
    call = type(model).__dict__.get("__call__")
    if not callable(call):
        return False, 0, "model adapter has no direct callable forward path"
    try:
        signature = inspect.signature(call)
    except (TypeError, ValueError):
        return False, 0, "model adapter forward signature is unavailable"
    if "skip_logits" not in signature.parameters:
        return False, 0, "model adapter does not explicitly accept skip_logits"
    try:
        vocab_size = int(model._omlx_output_vocab_size)
    except (AttributeError, TypeError, ValueError):
        return False, 0, "model adapter does not declare its output vocabulary"
    if vocab_size < 1:
        return False, 0, "model adapter declared an invalid output vocabulary"
    return (
        True,
        vocab_size,
        "worker ranks skip the vocabulary projection and log-softmax",
    )


def _agree_across_ranks(group: Any, local: dict[str, bool]) -> dict[str, bool]:
    """Keep a capability only if every rank supports it.

    Each rank validates the optimized paths against its own pipeline stage and
    runtime, but those paths change which collectives a rank issues. Ranks that
    resolve them differently wait on different collectives and deadlock without
    an error (#3521), so every rank votes and the minimum wins.
    """

    import mlx.core as mx

    names = sorted(local)
    votes = mx.array([1 if local[name] else 0 for name in names], dtype=mx.int32)
    totals = mx.distributed.all_sum(votes, group=group)
    mx.eval(totals)
    world_size = int(group.size())
    return {
        name: int(total) == world_size for name, total in zip(names, totals.tolist())
    }


def _supports_pipeline_prompt(prompt_batch: Any) -> tuple[bool, str]:
    """Validate the exact MLX-LM prompt loop this module replaces.

    This deliberately checks behavior-bearing source tokens instead of merely
    checking that a method with the right name exists. A future MLX-LM release
    can change cache preparation/finalization or prompt ownership without
    silently running a stale monkeypatch.
    """

    prompt = getattr(prompt_batch, "prompt", None)
    base_prompt = getattr(prompt_batch, "_omlx_base_prompt", prompt)
    known_wrapper = getattr(prompt_batch, "_omlx_prompt_wrapper", prompt)
    if prompt not in {base_prompt, known_wrapper}:
        return False, "another prompt-processing patch owns this model's prefill"
    try:
        source = inspect.getsource(base_prompt)
    except (OSError, TypeError):
        return False, "pinned prompt-processing source is unavailable"
    required = (
        "_right_pad_prompts",
        "self.prefill_step_size",
        "self.model(",
        "c.prepare(",
        "c.finalize()",
        "mx.eval([c.state for c in self.prompt_cache])",
    )
    if any(token not in source for token in required):
        return False, "MLX-LM prompt loop does not match the validated contract"
    return True, "validated staggered chunk scheduler and queued inter-stage sends"


@dataclass(frozen=True)
class PrefillSlot:
    """One rank's work in a fill/drain pipeline timeline."""

    iteration: int
    start: int | None
    end: int | None

    @property
    def is_real(self) -> bool:
        return self.start is not None


@dataclass
class _PingPongState:
    """Persistent per-group sub-caches for cross-step two-group pipeline decode."""

    uids: tuple[Any, ...]
    mid: int
    cache_a: list[Any]
    cache_b: list[Any]
    b_in_flight: bool = False
    pending_inputs_b: Any = None
    pending_tok_a: Any = None
    pending_lp_a: list[Any] | None = None


def _cache_supports_pingpong(prompt_cache: Any) -> bool:
    return bool(prompt_cache) and all(
        callable(getattr(entry, "extract", None))
        and callable(getattr(entry, "merge", None))
        and not (callable(getattr(entry, "empty", None)) and entry.empty())
        for entry in prompt_cache
    )


def _slice_batch_cache(prompt_cache: list[Any], indices: list[int]) -> list[Any]:
    """Extract a contiguous group of rows from a merged batch cache."""

    if len(indices) == 1:
        return [entry.extract(indices[0]) for entry in prompt_cache]
    sliced: list[Any] = []
    for entry in prompt_cache:
        parts = [entry.extract(idx) for idx in indices]
        sliced.append(type(parts[0]).merge(parts))
    return sliced


def _extract_pingpong_row(state: _PingPongState, idx: int) -> list[Any]:
    """Extract one sequence's cache from its active ping-pong group."""

    if idx < state.mid:
        if state.mid == 1:
            return list(state.cache_a)
        return [entry.extract(idx) for entry in state.cache_a]
    group_b_size = len(state.uids) - state.mid
    if group_b_size == 1:
        return list(state.cache_b)
    return [entry.extract(idx - state.mid) for entry in state.cache_b]


def _recombine_pingpong_cache(state: _PingPongState) -> list[Any]:
    """Merge both ping-pong sub-caches back into one GenerationBatch cache."""

    rows = [_extract_pingpong_row(state, idx) for idx in range(len(state.uids))]
    if not rows or not rows[0]:
        return []
    return [
        type(rows[0][layer]).merge([row[layer] for row in rows])
        for layer in range(len(rows[0]))
    ]


def pipeline_prefill_schedule(
    token_count: int,
    prefill_step_size: int,
    *,
    rank: int,
    world_size: int,
) -> tuple[PrefillSlot, ...]:
    """Return the Exo-style staggered fill/steady/drain schedule for one rank.

    Dummy slots do not issue a collective. Pipeline ``recv``/``send`` calls
    provide the actual dependency between adjacent ranks; issuing a different
    collective in a dummy slot would reorder the distributed graph and can
    deadlock. The slots remain explicit so telemetry and tests can prove every
    rank has the same total timeline and the expected offset.
    """

    if token_count < 0:
        raise ValueError("token_count must be non-negative")
    if prefill_step_size < 1:
        raise ValueError("prefill_step_size must be positive")
    if world_size < 2:
        raise ValueError("pipeline prefill requires at least two ranks")
    if not 0 <= rank < world_size:
        raise ValueError("rank must be inside the pipeline world")

    chunks = int(math.ceil(token_count / prefill_step_size))
    slots: list[PrefillSlot] = []
    total = chunks + world_size - 1
    # MLX-LM's pipeline flows from the highest rank to rank zero: rank r
    # receives from r+1 and sends to r-1. Exo's native pipeline numbers the
    # source stage as rank zero, so its ``rank`` leading-dummy formula must be
    # mirrored here. Using it verbatim makes rank zero block in recv while the
    # highest rank is still in a dummy slot.
    leading = world_size - 1 - rank
    for iteration in range(total):
        chunk = iteration - leading
        if 0 <= chunk < chunks:
            start = chunk * prefill_step_size
            slots.append(
                PrefillSlot(
                    iteration=iteration,
                    start=start,
                    end=min(start + prefill_step_size, token_count),
                )
            )
        else:
            slots.append(PrefillSlot(iteration=iteration, start=None, end=None))
    return tuple(slots)


@contextmanager
def wait_for_pipeline_peers_on_host(model: Any) -> Iterator[None]:
    """Wait for pipeline peers on the CPU during prefill and the steps after it.

    A GPU op that reads a ring/JACCL transfer waits inside its Metal command
    buffer, and Metal fails the buffer after ~5 s including that wait. A peer's
    long prefill chunk outlasts it.
    """

    import mlx.core as mx

    pipeline_model = getattr(model, "model", None)
    if getattr(pipeline_model, "pipeline_size", 1) < 2:
        yield
        return

    call = type(pipeline_model).__call__
    state = threading.local()
    transfers = {
        name: getattr(mx.distributed, name)
        for name in ("send", "recv", "recv_like", "all_gather")
    }

    def host_waited(name: str, transfer: Any) -> Any:
        def wait(*args: Any, **kwargs: Any) -> Any:
            value = transfer(*args, **kwargs)
            mode = getattr(state, "mode", None)
            # Prefill never evaluates the final gather.
            if mode == "decode" or (mode == "prefill" and name != "all_gather"):
                mx.eval(value)
            return value

        return wait

    def tracked_call(instance: Any, inputs: Any, *args: Any, **kwargs: Any) -> Any:
        steps = getattr(state, "steps", 0)
        if getattr(inputs, "ndim", 0) > 1 and inputs.shape[1] > 1:
            # Two decode steps, plus a one-token prompt remainder that looks
            # like decode.
            state.mode, state.steps = "prefill", 3
        elif steps:
            state.mode, state.steps = "decode", steps - 1
            mx.eval(inputs)
        try:
            return call(instance, inputs, *args, **kwargs)
        finally:
            state.mode = None

    for name, transfer in transfers.items():
        setattr(mx.distributed, name, host_waited(name, transfer))
    type(pipeline_model).__call__ = tracked_call
    try:
        yield
    finally:
        type(pipeline_model).__call__ = call
        for name, transfer in transfers.items():
            setattr(mx.distributed, name, transfer)


@contextmanager
def install_runtime_optimizations(
    model: Any,
    group: Any,
    execution: ExecutionSettings,
    *,
    batchable: bool,
    pipeline_parallel: bool = True,
) -> Iterator[dict[str, dict[str, Any]]]:
    """Install opt-in token-only output while reporting every capability."""

    import mlx.core as mx

    mlx_generate = importlib.import_module("mlx_lm.generate")

    pipeline_model = getattr(model, "model", None)
    world_size = int(group.size())
    sampling_supported, sampling_reason = _supports_coordinator_sampling(
        pipeline_model,
        batchable=batchable,
        world_size=world_size,
    )
    if not pipeline_parallel:
        sampling_supported = False
        sampling_reason = "pure tensor parallelism keeps MLX-LM's synchronized sampler"
    generation_batch_cls = getattr(mlx_generate, "GenerationBatch", None)
    prompt_batch_cls = getattr(mlx_generate, "PromptProcessingBatch", None)
    native_async = (
        _supports_native_async_step(generation_batch_cls)
        if generation_batch_cls
        else False
    )
    prompt_supported, prompt_reason = (
        _supports_pipeline_prompt(prompt_batch_cls)
        if prompt_batch_cls
        else (False, "MLX-LM has no prompt-processing batch")
    )
    (
        rank_zero_logits_supported,
        output_vocab_size,
        rank_zero_logits_reason,
    ) = _supports_rank_zero_logits(model)
    if execution.sampling_rank_only and pipeline_parallel and world_size > 1:
        agreed = _agree_across_ranks(
            group,
            {
                "prompt": prompt_supported,
                "rank_zero_logits": rank_zero_logits_supported,
                "sampling": sampling_supported,
            },
        )
        if sampling_supported and not agreed["sampling"]:
            sampling_supported = False
            sampling_reason = (
                "another rank cannot use the validated rank-zero sampling path"
            )
        if rank_zero_logits_supported and not agreed["rank_zero_logits"]:
            rank_zero_logits_supported = False
            rank_zero_logits_reason = (
                "another rank's model adapter has no rank-zero logits contract"
            )
        if prompt_supported and not agreed["prompt"]:
            prompt_supported = False
            prompt_reason = "another rank cannot use the validated pipeline prompt loop"
    sampling_active = execution.sampling_rank_only and sampling_supported
    rank_zero_logits_active = sampling_active and rank_zero_logits_supported
    prefill_active = (
        execution.async_overlap
        and sampling_active
        and prompt_supported
        and pipeline_parallel
        and execution.prefill_step_size > 1
    )
    batching_enabled = execution.pipeline_microbatch_size > 1
    batching_active = batching_enabled and batchable
    pingpong_enabled = bool(execution.pipeline_decode_pingpong)
    pingpong_active = bool(
        pingpong_enabled
        and execution.async_overlap
        and sampling_active
        and pipeline_parallel
        and world_size == 2
        and not execution.mtp
    )
    if pingpong_active:
        pingpong_reason = (
            "splits decode batches of 2+ requests into two groups so both "
            "pipeline stages compute simultaneously"
        )
    elif not pingpong_enabled:
        pingpong_reason = "two-group pipeline decode is disabled"
    elif execution.mtp:
        pingpong_reason = "disabled while cluster Lightning MTP is active"
    elif world_size != 2:
        pingpong_reason = "two-group pipeline decode currently requires world_size == 2"
    elif not pipeline_parallel:
        pingpong_reason = "requires pipeline parallelism"
    else:
        pingpong_reason = (
            "requires async overlap and the validated rank-zero sampling path"
        )
    capabilities = {
        "coalesced_batching": _capability(
            enabled=batching_enabled,
            active=batching_active,
            reason=(
                "MLX-LM continuous batching coalesces up to "
                f"{execution.pipeline_microbatch_size} requests per target batch"
                if batchable
                else (
                    "this model's KV cache cannot be merged, so MLX-LM serves "
                    "requests sequentially"
                )
            ),
        ),
        "sampling_rank_only": _capability(
            enabled=execution.sampling_rank_only,
            active=sampling_active,
            reason=(
                sampling_reason
                if execution.sampling_rank_only
                else "experimental optimization is disabled"
            ),
        ),
        "rank_zero_logits": _capability(
            enabled=execution.sampling_rank_only,
            active=rank_zero_logits_active,
            reason=rank_zero_logits_reason,
        ),
        "async_overlap": _capability(
            enabled=execution.async_overlap,
            active=execution.async_overlap and native_async,
            reason=(
                "pinned MLX-LM GenerationBatch dispatches the next token with "
                "mx.async_eval"
                if native_async
                else "pinned generation step has no validated async dispatch"
            ),
        ),
        "cache_affinity": _capability(
            enabled=execution.cache_affinity,
            active=execution.cache_affinity,
            reason=(
                "all requests for this model stay on one persistent deployment "
                "and its rank-local prompt caches"
                if execution.cache_affinity
                else "deployment cache affinity is disabled"
            ),
        ),
        "pipeline_prefill_overlap": _capability(
            enabled=execution.async_overlap and execution.sampling_rank_only,
            active=prefill_active,
            reason=(
                prompt_reason
                if prefill_active
                else (
                    prompt_reason
                    if sampling_active
                    else (
                        "requires the validated rank-zero sampling path; this model "
                        "keeps MLX-LM's synchronized prefill"
                    )
                )
            ),
        ),
        "pipeline_decode_pingpong": _capability(
            enabled=pingpong_enabled,
            active=pingpong_active,
            reason=pingpong_reason,
        ),
    }
    if not sampling_active:
        yield capabilities
        return

    original_all_gather = mx.distributed.all_gather
    original_send = mx.distributed.send
    original_pipeline_call = type(pipeline_model).__call__
    original_generation_step = mlx_generate.GenerationBatch._step
    original_prompt = (
        mlx_generate.PromptProcessingBatch.prompt if prefill_active else None
    )
    original_extract_cache = (
        mlx_generate.GenerationBatch.extract_cache if pingpong_active else None
    )
    original_filter = mlx_generate.GenerationBatch.filter if pingpong_active else None
    active_pingpong_batch: list[Any] = [None]
    original_extend = mlx_generate.GenerationBatch.extend if pingpong_active else None
    local_state = threading.local()

    def selective_all_gather(value: Any, *args: Any, **kwargs: Any) -> Any:
        if getattr(local_state, "skip_final_gather", False):
            return value
        return original_all_gather(value, *args, **kwargs)

    def local_pipeline_output(
        instance: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        previous = getattr(local_state, "skip_final_gather", False)
        local_state.skip_final_gather = True
        try:
            return original_pipeline_call(instance, *args, **kwargs)
        finally:
            local_state.skip_final_gather = previous

    def queued_pipeline_send(value: Any, *args: Any, **kwargs: Any) -> Any:
        """Materialize a stage output and defer only the transport operation."""

        if not getattr(local_state, "queue_prefill_sends", False):
            return original_send(value, *args, **kwargs)
        # Breaking the graph here is essential. Without it, the send remains
        # entangled with the entire layer graph and the downstream recv cannot
        # make forward progress while this rank starts its next chunk.
        mx.eval(value)
        pending = getattr(local_state, "pending_prefill_sends", None)
        if pending is None:
            pending = []
            local_state.pending_prefill_sends = pending
        pending.append((value, args, kwargs))
        return value

    def flush_prefill_sends() -> None:
        pending = getattr(local_state, "pending_prefill_sends", [])
        local_state.pending_prefill_sends = []
        for value, args, kwargs in pending:
            sent = original_send(value, *args, **kwargs)
            mx.async_eval(sent)

    def staggered_pipeline_prompt(instance: Any, tokens: list[list[int]]) -> None:
        """Pinned PromptProcessingBatch.prompt with pipeline fill/drain."""

        if len(instance.uids) != len(tokens):
            raise ValueError("The batch length doesn't match the number of inputs")
        if not tokens:
            return
        if active_pingpong_batch[0] is not None:
            _drain_b_in_flight(active_pingpong_batch[0])
        before_prompt = getattr(instance, "_omlx_before_prompt", None)
        if callable(before_prompt):
            before_prompt()

        for stored, incoming in zip(instance.tokens, tokens):
            stored += incoming

        lengths = [len(prompt) for prompt in tokens]
        max_length = max(lengths)
        padding = [max_length - length for length in lengths]
        max_padding = max(padding)
        if max_padding > 0:
            tokens_array = mlx_generate._right_pad_prompts(
                tokens,
                max_length=max_length,
            )
            for cache in instance.prompt_cache:
                cache.prepare(lengths=lengths, right_padding=padding)
        else:
            tokens_array = mx.array(tokens)

        # ``prefill_step_size`` is already the memory-admitted chunk size used
        # by MLX-LM and the rank prefill guard. Dividing it by the world size
        # here made a two-rank 4096-token deployment execute 2048-token chunks,
        # doubling every cache-state barrier and send boundary on long prompts.
        #
        # Staggering still overlaps adjacent stages: it is the rank offset in
        # ``pipeline_prefill_schedule`` that creates fill/steady/drain, not a
        # private reduction of the guarded compute chunk.
        step = max(1, int(instance.prefill_step_size))
        schedule = pipeline_prefill_schedule(
            int(tokens_array.shape[1]),
            step,
            rank=int(group.rank()),
            world_size=world_size,
        )
        local_state.pending_prefill_sends = []
        try:
            for slot in schedule:
                if not slot.is_real:
                    continue
                local_state.queue_prefill_sends = True
                try:
                    instance.model(
                        tokens_array[:, slot.start : slot.end],
                        cache=instance.prompt_cache,
                    )
                finally:
                    local_state.queue_prefill_sends = False
                flush_prefill_sends()
                mx.eval([cache.state for cache in instance.prompt_cache])
                mx.clear_cache()
        finally:
            local_state.queue_prefill_sends = False
            # A cancelled/failed prefill must never leak an old activation into
            # the next request.
            local_state.pending_prefill_sends = []

        if max_padding > 0:
            for cache in instance.prompt_cache:
                cache.finalize()
            mx.eval([cache.state for cache in instance.prompt_cache])
            mx.clear_cache()

    def _sample_group(
        instance: Any,
        logits: Any,
        group_inputs: Any,
        start: int,
        end: int,
    ) -> tuple[Any, list[Any], list[Any]]:
        token_context: list[Any] = []
        group_procs = instance.logits_processors[start:end]
        if any(group_procs):
            processed_logits = []
            for local_idx, global_idx in enumerate(range(start, end)):
                ctx = instance._token_context[global_idx].update_and_fetch(
                    group_inputs[local_idx : local_idx + 1]
                )
                token_context.append(ctx)
                sample_logits = logits[local_idx : local_idx + 1]
                for processor in instance.logits_processors[global_idx]:
                    sample_logits = processor(ctx, sample_logits)
                processed_logits.append(sample_logits)
            logits = mx.concatenate(processed_logits, axis=0)
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        group_samplers = instance.samplers[start:end]
        if any(group_samplers):
            sampled_parts = []
            for local_idx, sampler in enumerate(group_samplers):
                fn = sampler or instance.fallback_sampler
                sampled_parts.append(fn(logprobs[local_idx : local_idx + 1]))
            sampled = mx.concatenate(sampled_parts, axis=0)
        else:
            sampled = instance.fallback_sampler(logprobs)
        return sampled, list(logprobs), token_context

    def _worker_placeholder_logprobs(count: int) -> list[Any]:
        width = max(1, output_vocab_size)
        placeholder = mx.zeros((width,), dtype=mx.float32)
        return [placeholder] * count

    def _worker_forward_queued(
        instance: Any,
        group_inputs: Any,
        group_cache: list[Any],
    ) -> list[Any]:
        """Compute one group on the worker GPU and hold its send for FIFO flush."""
        local_state.pending_prefill_sends = []
        try:
            local_state.queue_prefill_sends = True
            try:
                if rank_zero_logits_active:
                    instance.model(
                        group_inputs[:, None],
                        cache=group_cache,
                        skip_logits=True,
                    )
                else:
                    instance.model(group_inputs[:, None], cache=group_cache)
            finally:
                local_state.queue_prefill_sends = False
            queued = list(getattr(local_state, "pending_prefill_sends", []))
            local_state.pending_prefill_sends = []
            return queued
        finally:
            local_state.queue_prefill_sends = False
            local_state.pending_prefill_sends = []

    def _flush_queued_sends(queued: list[Any]) -> None:
        for value, args, kwargs in queued:
            sent = original_send(value, *args, **kwargs)
            mx.async_eval(sent)

    def _drain_b_in_flight(instance: Any) -> None:
        state = getattr(instance, "_omlx_pingpong_state", None)
        if state is None or not state.b_in_flight:
            return
        coordinator = int(group.rank()) == 0
        total = len(state.uids)
        count_b = total - state.mid
        if coordinator:
            logits_b = instance.model(
                state.pending_inputs_b[:, None], cache=state.cache_b
            )[:, -1, :]
            tok_b, lp_b, tc_b = _sample_group(
                instance,
                logits_b,
                state.pending_inputs_b,
                state.mid,
                total,
            )
            tok_b = mx.distributed.all_sum(tok_b, group=group)
            mx.eval(tok_b, lp_b, tc_b)
        else:
            tok_b = mx.distributed.all_sum(
                mx.zeros((count_b,), dtype=mx.uint32), group=group
            )
            mx.eval(tok_b)
            lp_b = _worker_placeholder_logprobs(count_b)
        instance._next_tokens = mx.concatenate([state.pending_tok_a, tok_b], axis=0)
        instance._next_logprobs = list(state.pending_lp_a or []) + list(lp_b)
        state.b_in_flight = False
        state.pending_inputs_b = None
        state.pending_tok_a = None
        state.pending_lp_a = None
        if active_pingpong_batch[0] is instance:
            active_pingpong_batch[0] = None

    def coordinator_generation_step(instance: Any) -> Any:
        """Pinned GenerationBatch._step with one token collective per batch."""

        if (
            active_pingpong_batch[0] is not None
            and active_pingpong_batch[0] is not instance
        ):
            _drain_b_in_flight(active_pingpong_batch[0])
        coordinator = int(group.rank()) == 0
        state = getattr(instance, "_omlx_pingpong_state", None)
        current_uids = tuple(instance.uids)
        if pingpong_active and len(current_uids) >= 2:
            if state is not None and state.uids == current_uids:
                use_pingpong = True
            else:
                cache_ok = getattr(instance, "_omlx_pingpong_cache_ok", None)
                if cache_ok is None:
                    local_ok = _cache_supports_pingpong(instance.prompt_cache)
                    cache_ok = _agree_across_ranks(group, {"cache": local_ok})["cache"]
                    if cache_ok:
                        instance._omlx_pingpong_cache_ok = True
                use_pingpong = bool(cache_ok)
        else:
            use_pingpong = False

        if use_pingpong:
            if state is None or state.uids != current_uids:
                mid = len(current_uids) // 2
                cache_a = _slice_batch_cache(instance.prompt_cache, list(range(mid)))
                cache_b = _slice_batch_cache(
                    instance.prompt_cache,
                    list(range(mid, len(current_uids))),
                )
                state = _PingPongState(
                    uids=current_uids,
                    mid=mid,
                    cache_a=cache_a,
                    cache_b=cache_b,
                )
                instance._omlx_pingpong_state = state
                # Release the superseded merged cache so steady-state decode
                # does not hold two copies of the KV buffers in unified memory.
                instance.prompt_cache = cache_a + cache_b

            total = len(current_uids)
            mid = state.mid
            count_b = total - mid

            if not state.b_in_flight:
                # Fill step: rank 1 sends A(0) then immediately runs B(0) while
                # rank 0 computes A(0). B(0) stays in flight for step 1's slot 1.
                instance._current_tokens = instance._next_tokens
                instance._current_logprobs = instance._next_logprobs
                inputs = instance._current_tokens
                mx.eval(inputs)
                inputs_a = inputs[:mid]
                inputs_b = inputs[mid:]
                if coordinator:
                    logits_a = instance.model(inputs_a[:, None], cache=state.cache_a)[
                        :, -1, :
                    ]
                    tok_a_next, lp_a_next, tc_a = _sample_group(
                        instance, logits_a, inputs_a, 0, mid
                    )
                    tok_a_next = mx.distributed.all_sum(tok_a_next, group=group)
                    mx.eval(tok_a_next, lp_a_next, tc_a)
                else:
                    queued_a = _worker_forward_queued(instance, inputs_a, state.cache_a)
                    _flush_queued_sends(queued_a)
                    # Overlap B(0) GPU compute with rank 0's A(0), then keep
                    # strict FIFO wire order: all_sum(tok_A1) before send(h_B0).
                    queued_b = _worker_forward_queued(instance, inputs_b, state.cache_b)
                    tok_a_next = mx.distributed.all_sum(
                        mx.zeros((mid,), dtype=mx.uint32), group=group
                    )
                    mx.eval(tok_a_next)
                    _flush_queued_sends(queued_b)
                    lp_a_next = _worker_placeholder_logprobs(mid)
                state.b_in_flight = True
                active_pingpong_batch[0] = instance
                state.pending_inputs_b = inputs_b
                state.pending_tok_a = tok_a_next
                state.pending_lp_a = lp_a_next
                instance._next_tokens = None
                instance._next_logprobs = []
                mx.eval(inputs, instance._current_logprobs)
                input_values = inputs.tolist()
                for sequence_tokens, token in zip(instance.tokens, input_values):
                    sequence_tokens.append(token)
                return input_values, instance._current_logprobs

            # Steady-state cross-step 2-slot Cerebros ring:
            #   Slot 1: rank 1 runs A(t)   || rank 0 runs B(t-1) -> all_sum(tok_B_t)
            #   Slot 2: rank 1 runs B(t)   || rank 0 runs A(t)   -> all_sum(tok_A_{t+1})
            inputs_a = state.pending_tok_a
            lp_a_cur = list(state.pending_lp_a or [])
            prev_inputs_b = state.pending_inputs_b

            if coordinator:
                # Slot 1: finish B(t-1) while rank 1 computes A(t).
                logits_b = instance.model(prev_inputs_b[:, None], cache=state.cache_b)[
                    :, -1, :
                ]
                tok_b_cur, lp_b_cur, tc_b = _sample_group(
                    instance, logits_b, prev_inputs_b, mid, total
                )
                tok_b_cur = mx.distributed.all_sum(tok_b_cur, group=group)
                mx.eval(tok_b_cur, lp_b_cur, tc_b)

                # Slot 2: finish A(t) while rank 1 computes B(t).
                logits_a = instance.model(inputs_a[:, None], cache=state.cache_a)[
                    :, -1, :
                ]
                tok_a_next, lp_a_next, tc_a = _sample_group(
                    instance, logits_a, inputs_a, 0, mid
                )
                tok_a_next = mx.distributed.all_sum(tok_a_next, group=group)
                mx.eval(tok_a_next, lp_a_next, tc_a)
            else:
                # Slot 1: compute A(t) on GPU while rank 0 finishes B(t-1), then
                # strict FIFO wire order: all_sum(tok_B_t) before send(h_A_t).
                queued_a = _worker_forward_queued(instance, inputs_a, state.cache_a)
                tok_b_cur = mx.distributed.all_sum(
                    mx.zeros((count_b,), dtype=mx.uint32), group=group
                )
                mx.eval(tok_b_cur)
                _flush_queued_sends(queued_a)
                lp_b_cur = _worker_placeholder_logprobs(count_b)

                # Slot 2: compute B(t) on GPU while rank 0 finishes A(t), then
                # strict FIFO wire order: all_sum(tok_A_{t+1}) before send(h_B_t).
                queued_b = _worker_forward_queued(instance, tok_b_cur, state.cache_b)
                tok_a_next = mx.distributed.all_sum(
                    mx.zeros((mid,), dtype=mx.uint32), group=group
                )
                mx.eval(tok_a_next)
                _flush_queued_sends(queued_b)
                lp_a_next = _worker_placeholder_logprobs(mid)
            state.b_in_flight = True
            active_pingpong_batch[0] = instance
            state.pending_inputs_b = tok_b_cur
            state.pending_tok_a = tok_a_next
            state.pending_lp_a = lp_a_next
            emitted = mx.concatenate([inputs_a, tok_b_cur], axis=0)
            emitted_logprobs = lp_a_cur + lp_b_cur
            instance._current_tokens = emitted
            instance._current_logprobs = emitted_logprobs
            instance._next_tokens = None
            instance._next_logprobs = []
            input_values = emitted.tolist()
            for sequence_tokens, token in zip(instance.tokens, input_values):
                sequence_tokens.append(token)
            return input_values, emitted_logprobs

        instance._current_tokens = instance._next_tokens
        instance._current_logprobs = instance._next_logprobs
        inputs = instance._current_tokens

        if coordinator or not rank_zero_logits_active:
            logits = instance.model(inputs[:, None], cache=instance.prompt_cache)
            logits = logits[:, -1, :]
        else:
            instance.model(
                inputs[:, None],
                cache=instance.prompt_cache,
                skip_logits=True,
            )
            # The token all-sum must be issued after this rank's stage send.
            # MiniMax anchors that lazy send in its last KV cache entry, so
            # materializing the cache state both advances the cache and fixes
            # the distributed operation order without paying for an LM head.
            cache_states = [cache.state for cache in instance.prompt_cache]
            if not cache_states:
                raise RuntimeError(
                    "rank-zero logits requires a cache state to anchor the "
                    "worker-stage send"
                )
            mx.eval(cache_states)
            logits = None

        token_context = []
        if any(instance.logits_processors):
            token_context = [
                token_buffer.update_and_fetch(inputs[index : index + 1])
                for index, token_buffer in enumerate(instance._token_context)
            ]
            if logits is not None:
                processed_logits = []
                for index in range(len(instance.uids)):
                    sample_logits = logits[index : index + 1]
                    for processor in instance.logits_processors[index]:
                        sample_logits = processor(
                            token_context[index],
                            sample_logits,
                        )
                    processed_logits.append(sample_logits)
                logits = mx.concatenate(processed_logits, axis=0)

        if logits is not None:
            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        else:
            # Worker ResponseGenerator instances still index this vector while
            # draining their private response queues. Its values never leave
            # the worker, but it must retain the real vocabulary width.
            placeholder = mx.zeros((output_vocab_size,), dtype=mx.float32)
            logprobs = mx.stack([placeholder] * len(instance.uids))

        if coordinator:
            if any(instance.samplers):
                all_samples = []
                for index in range(len(instance.uids)):
                    sampler = instance.samplers[index] or instance.fallback_sampler
                    all_samples.append(sampler(logprobs[index : index + 1]))
                sampled = mx.concatenate(all_samples, axis=0)
            else:
                sampled = instance.fallback_sampler(logprobs)
        else:
            sampled = mx.zeros((len(instance.uids),), dtype=mx.uint32)

        # Rank zero contributes the selected IDs; all other ranks contribute
        # zeros. Every rank therefore advances the same local KV state without
        # gathering a hidden-state tensor.
        sampled = mx.distributed.all_sum(sampled, group=group)
        instance._next_tokens = sampled
        instance._next_logprobs = list(logprobs)
        # Schedule the logprob graph (and with it this rank's lazy stage
        # transfer) before the token all-sum. With the all-sum first, a CUDA
        # rank deadlocks: the CPU stream finishes the collective but its
        # event-signal kernel launch blocks while the GPU spins waiting for
        # that signal (#4743).
        mx.async_eval(
            instance._next_logprobs,
            token_context,
            instance._next_tokens,
        )

        mx.eval(inputs, instance._current_logprobs)
        input_values = inputs.tolist()
        for sequence_tokens, token in zip(instance.tokens, input_values):
            sequence_tokens.append(token)
        return input_values, instance._current_logprobs

    def pingpong_extract_cache(instance: Any, idx: int) -> Any:
        _drain_b_in_flight(instance)
        state = getattr(instance, "_omlx_pingpong_state", None)
        if state is not None and tuple(instance.uids) == state.uids:
            return _extract_pingpong_row(state, idx)
        return original_extract_cache(instance, idx)

    def pingpong_filter(instance: Any, keep: list[int]) -> None:
        _drain_b_in_flight(instance)
        state = getattr(instance, "_omlx_pingpong_state", None)
        if state is not None:
            instance._omlx_pingpong_state = None
            if keep:
                instance.prompt_cache = _recombine_pingpong_cache(state)
        if not keep:
            instance._omlx_pingpong_cache_ok = None
        original_filter(instance, keep)

    def pingpong_extend(instance: Any, batch: Any) -> None:
        for target in (instance, batch):
            _drain_b_in_flight(target)
            state = getattr(target, "_omlx_pingpong_state", None)
            if state is not None:
                target.prompt_cache = _recombine_pingpong_cache(state)
                target._omlx_pingpong_state = None
            if hasattr(target, "_omlx_pingpong_cache_ok"):
                target._omlx_pingpong_cache_ok = None
        original_extend(instance, batch)

    mx.distributed.all_gather = selective_all_gather
    mx.distributed.send = queued_pipeline_send
    type(pipeline_model).__call__ = local_pipeline_output
    mlx_generate.GenerationBatch._step = coordinator_generation_step
    if prefill_active:
        mlx_generate.PromptProcessingBatch.prompt = staggered_pipeline_prompt
    if pingpong_active:
        mlx_generate.GenerationBatch.extract_cache = pingpong_extract_cache
        mlx_generate.GenerationBatch.filter = pingpong_filter
        mlx_generate.GenerationBatch.extend = pingpong_extend
    try:
        yield capabilities
    finally:
        if original_prompt is not None:
            mlx_generate.PromptProcessingBatch.prompt = original_prompt
        if original_extend is not None:
            mlx_generate.GenerationBatch.extend = original_extend
        if original_filter is not None:
            mlx_generate.GenerationBatch.filter = original_filter
        if original_extract_cache is not None:
            mlx_generate.GenerationBatch.extract_cache = original_extract_cache
        mlx_generate.GenerationBatch._step = original_generation_step
        type(pipeline_model).__call__ = original_pipeline_call
        mx.distributed.send = original_send
        mx.distributed.all_gather = original_all_gather
