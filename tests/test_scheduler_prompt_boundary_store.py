# SPDX-License-Identifier: Apache-2.0
"""Tests for parser-stop prompt-boundary cache storage."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig


def _scheduler() -> Scheduler:
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.block_aware_cache = object()
    scheduler.config = SchedulerConfig(paged_cache_block_size=4)
    return scheduler


def _request(prompt_tokens):
    return SimpleNamespace(
        prompt_token_ids=prompt_tokens,
        specprefill_indices=None,
    )


def test_prompt_boundary_store_fills_only_sliceable_snapshot_placeholders():
    scheduler = _scheduler()
    prompt_tokens = list(range(10))
    boundary_tokens = prompt_tokens[:8]
    boundary_cache = [
        {"state": (), "class_name": "KVCache", "cache_type": "KVCache"},
        {
            "state": ("rotating-at-boundary",),
            "class_name": "RotatingKVCache",
            "cache_type": "RotatingKVCache",
        },
    ]
    live_cache = [
        {"state": ("kv-live",), "class_name": "KVCache", "cache_type": "KVCache"},
        {
            "state": ("rotating-live-tail",),
            "class_name": "RotatingKVCache",
            "cache_type": "RotatingKVCache",
        },
    ]

    scheduler._get_boundary_store_override = MagicMock(
        return_value=(boundary_tokens, boundary_cache, None, {})
    )
    scheduler._extract_live_request_cache_for_store = MagicMock(
        return_value=(live_cache, "live-config")
    )

    result = scheduler._prepare_prompt_boundary_cache_store(
        "req-parser-stop",
        _request(prompt_tokens),
        uid=7,
    )

    assert result is not None
    token_sequence, cache_to_store, model_config, intermediate_snapshots = result
    assert token_sequence == boundary_tokens
    assert cache_to_store == [live_cache[0], boundary_cache[1]]
    assert model_config == "live-config"
    assert intermediate_snapshots == {}
    scheduler._extract_live_request_cache_for_store.assert_called_once_with(
        "req-parser-stop",
        7,
        boundary_tokens,
    )


def test_prompt_boundary_store_refills_blanked_cachelist_members():
    """Member-filtered snapshots (#2550 follow-up): a promoted CacheList
    layer with a blanked sliceable sub must be refilled from the live
    cache, keeping the snapshot's boundary state for the other members."""
    scheduler = _scheduler()
    prompt_tokens = list(range(10))
    boundary_tokens = prompt_tokens[:8]
    boundary_cache = [
        {
            "state": [(), ("conv-at-boundary",)],
            "meta_state": (["KVCache", "ArraysCache"], [(), ()]),
            "class_name": "CacheList",
            "cache_type": "CacheList",
        },
    ]
    live_cache = [
        {
            "state": [("kv-live-keys", "kv-live-values"), ("conv-live-tail",)],
            "meta_state": (["KVCache", "ArraysCache"], [(), ()]),
            "class_name": "CacheList",
            "cache_type": "CacheList",
        },
    ]

    scheduler._get_boundary_store_override = MagicMock(
        return_value=(boundary_tokens, boundary_cache, None, {})
    )
    scheduler._extract_live_request_cache_for_store = MagicMock(
        return_value=(live_cache, "live-config")
    )

    result = scheduler._prepare_prompt_boundary_cache_store(
        "req-parser-stop",
        _request(prompt_tokens),
        uid=7,
    )

    assert result is not None
    token_sequence, cache_to_store, model_config, _ = result
    assert token_sequence == boundary_tokens
    layer = cache_to_store[0]
    assert layer["state"][0] == ("kv-live-keys", "kv-live-values")
    assert layer["state"][1] == ("conv-at-boundary",)
    assert model_config == "live-config"


def test_prompt_boundary_store_skips_unfillable_blanked_members():
    """When the live cache cannot supply a blanked CacheList member, the
    store must be skipped instead of persisting a partial composite."""
    scheduler = _scheduler()
    prompt_tokens = list(range(10))
    boundary_cache = [
        {
            "state": [(), ("conv-at-boundary",)],
            "class_name": "CacheList",
            "cache_type": "CacheList",
        },
    ]
    live_cache = [
        {"state": ("kv-live",), "class_name": "KVCache", "cache_type": "KVCache"},
    ]

    scheduler._get_boundary_store_override = MagicMock(
        return_value=(prompt_tokens[:8], boundary_cache, None, {})
    )
    scheduler._extract_live_request_cache_for_store = MagicMock(
        return_value=(live_cache, "live-config")
    )

    result = scheduler._prepare_prompt_boundary_cache_store(
        "req-parser-stop",
        _request(prompt_tokens),
        uid=7,
    )

    assert result is None


def test_prompt_boundary_store_skips_missing_snapshot_for_snapshot_models():
    scheduler = _scheduler()
    scheduler._get_boundary_store_override = MagicMock(return_value=None)
    scheduler._detect_boundary_snapshot_need = MagicMock(return_value=True)
    scheduler._extract_live_request_cache_for_store = MagicMock()

    result = scheduler._prepare_prompt_boundary_cache_store(
        "req-parser-stop",
        _request(list(range(10))),
        uid=7,
    )

    assert result is None
    scheduler._extract_live_request_cache_for_store.assert_not_called()


def test_prompt_boundary_store_keeps_sub_block_tail_snapshot():
    scheduler = _scheduler()
    prompt_tokens = list(range(3))
    tail_tokens = prompt_tokens[:2]
    tail_cache = [
        {
            "state": ("arrays-at-tail",),
            "class_name": "ArraysCache",
            "cache_type": "ArraysCache",
        }
    ]
    scheduler._get_boundary_store_override = MagicMock(
        return_value=(tail_tokens, tail_cache, "tail-config", {})
    )

    result = scheduler._prepare_prompt_boundary_cache_store(
        "req-parser-stop",
        _request(prompt_tokens),
        uid=7,
    )

    assert result == (tail_tokens, tail_cache, "tail-config", {})


def test_prompt_boundary_store_uses_live_cache_for_sliceable_models():
    scheduler = _scheduler()
    prompt_tokens = list(range(10))
    boundary_tokens = prompt_tokens[:8]
    live_cache = [
        {"state": ("kv-live",), "class_name": "KVCache", "cache_type": "KVCache"},
        {
            "state": ("batch-kv-live",),
            "class_name": "BatchKVCache",
            "cache_type": "BatchKVCache",
        },
    ]
    scheduler._get_boundary_store_override = MagicMock(return_value=None)
    scheduler._detect_boundary_snapshot_need = MagicMock(return_value=False)
    scheduler._extract_live_request_cache_for_store = MagicMock(
        return_value=(live_cache, "live-config")
    )

    result = scheduler._prepare_prompt_boundary_cache_store(
        "req-parser-stop",
        _request(prompt_tokens),
        uid=7,
    )

    assert result == (boundary_tokens, live_cache, "live-config", None)
    scheduler._extract_live_request_cache_for_store.assert_called_once_with(
        "req-parser-stop",
        7,
        boundary_tokens,
    )


def test_cleanup_finished_stores_prompt_boundary_without_extracted_cache(
    mock_model,
    mock_tokenizer,
):
    scheduler = Scheduler(
        model=mock_model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4),
    )
    scheduler.block_aware_cache = MagicMock()
    scheduler.paged_cache_manager = None

    request = Request(
        request_id="req-parser-stop",
        prompt="prompt",
        sampling_params=SamplingParams(),
    )
    request.prompt_token_ids = list(range(10))
    request.num_prompt_tokens = 10
    request.output_token_ids = [100, 101]
    request._extracted_cache = None

    boundary_tokens = list(range(8))
    boundary_cache = [
        {"state": ("kv-at-boundary",), "class_name": "KVCache", "cache_type": "KVCache"}
    ]
    scheduler.running[request.request_id] = request
    scheduler.requests[request.request_id] = request
    scheduler.request_id_to_uid[request.request_id] = 7
    scheduler.uid_to_request_id[7] = request.request_id

    with (
        patch.object(
            scheduler,
            "_prepare_prompt_boundary_cache_store",
            return_value=(boundary_tokens, boundary_cache, "boundary-config", None),
        ) as prepare,
        patch.object(scheduler, "_remove_uid_from_active_batch"),
    ):
        scheduler._cleanup_finished({request.request_id})

    prepare.assert_called_once_with(request.request_id, request, 7)
    scheduler.block_aware_cache.store_cache.assert_called_once()
    args, kwargs = scheduler.block_aware_cache.store_cache.call_args
    assert args[0] == request.request_id
    assert args[1] == boundary_tokens
    assert args[2] == boundary_cache
    assert kwargs["model_cache_config"] == "boundary-config"


@pytest.mark.parametrize("skip_reason", ["request", "unsupported", "probe_failure"])
@pytest.mark.parametrize("has_payload", [False, True])
def test_cleanup_finished_skip_cache_store_takes_leak_guard_branch(
    mock_model,
    mock_tokenizer,
    skip_reason,
    has_payload,
):
    """A skipped store must not prepare a payload, but its
    blocks still go through the leak-guard release path."""
    scheduler = Scheduler(
        model=mock_model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4),
    )
    if skip_reason == "unsupported":
        mock_model.make_cache = lambda: [type("UnknownKVCache", (), {})()]
    elif skip_reason == "probe_failure":
        mock_model.make_cache = MagicMock(side_effect=RuntimeError("probe failed"))
    scheduler.block_aware_cache = MagicMock()
    scheduler.paged_cache_manager = None

    request = Request(
        request_id="req-ctx-probe",
        prompt="prompt",
        sampling_params=SamplingParams(),
        skip_cache_store=skip_reason == "request",
    )
    request.prompt_token_ids = list(range(10))
    request.num_prompt_tokens = 10
    request.output_token_ids = [100]
    request._extracted_cache = ["kv-live"] if has_payload else None

    scheduler.running[request.request_id] = request
    scheduler.requests[request.request_id] = request
    scheduler.request_id_to_uid[request.request_id] = 7
    scheduler.uid_to_request_id[7] = request.request_id

    with (
        patch.object(scheduler, "_prepare_prompt_boundary_cache_store") as prepare,
        patch.object(scheduler, "_remove_uid_from_active_batch"),
    ):
        scheduler._cleanup_finished({request.request_id})

    prepare.assert_not_called()
    scheduler.block_aware_cache.store_cache.assert_not_called()
    scheduler.block_aware_cache.clear_request_entry.assert_called_once_with(
        request.request_id
    )
    assert request.request_id not in scheduler.running
    assert request.request_id not in scheduler.requests


@pytest.mark.parametrize(
    "preserve_reasoning, expected_sequence",
    [(False, list(range(6))), (True, list(range(12)))],
)
@pytest.mark.parametrize("folded", [0, 2])
def test_prompt_boundary_store_covers_output_when_reasoning_is_preserved(
    preserve_reasoning, expected_sequence, folded
):
    """A think-prefix request whose history keeps the reasoning stores prompt + output after a parser stop."""
    scheduler = _scheduler()
    request = SimpleNamespace(
        prompt_token_ids=list(range(6 + folded)),
        output_token_ids=list(range(6, 12)),
        memory_requeues=int(folded > 0),
        requeued_output_tokens=folded,
        needs_think_prefix=True,
        preserve_reasoning=preserve_reasoning,
        specprefill_indices=None,
    )
    scheduler._get_boundary_store_override = MagicMock(return_value=None)
    scheduler._detect_boundary_snapshot_need = MagicMock(return_value=False)
    scheduler._extract_live_request_cache_for_store = MagicMock(
        return_value=(
            [{"state": ("kv",), "class_name": "KVCache", "cache_type": "KVCache"}],
            "cfg",
        )
    )

    result = scheduler._prepare_prompt_boundary_cache_store("req", request, uid=3)

    scheduler._get_boundary_store_override.assert_called_once_with(
        "req", expected_sequence
    )
    assert result is not None
    assert result[0] == expected_sequence[: (len(expected_sequence) // 4) * 4]


def test_requeued_snapshot_store_rejects_mismatched_live_tokens():
    import mlx.core as mx

    scheduler = _scheduler()
    scheduler._stream = mx.default_stream(mx.default_device())
    request = _request(list(range(10)))
    request.memory_requeues = 1
    request.requeued_output_tokens = 2
    request.output_token_ids = list(range(8, 14))
    scheduler._get_boundary_store_override = MagicMock(
        return_value=(list(range(12)), [{"state": ("boundary",)}], None, {})
    )
    scheduler.batch_generator = MagicMock()
    scheduler.batch_generator.extract_cache.return_value = {
        7: ([object()], list(range(11)) + [99])
    }
    scheduler._extract_cache_states = MagicMock()

    assert scheduler._prepare_prompt_boundary_cache_store("req", request, 7) is None
    scheduler.batch_generator.extract_cache.assert_called_once_with([7])
    scheduler._extract_cache_states.assert_not_called()


def test_live_cache_extraction_re_raises_command_buffer_error():
    import mlx.core as mx

    scheduler = _scheduler()
    scheduler._stream = mx.default_stream(mx.default_device())
    scheduler.batch_generator = MagicMock()
    scheduler.batch_generator.extract_cache.side_effect = RuntimeError(
        "[METAL] Command buffer execution failed: Insufficient Memory "
        "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)"
    )

    with pytest.raises(RuntimeError, match="Insufficient Memory"):
        scheduler._extract_live_request_cache_for_store("req", 7, list(range(8)))
