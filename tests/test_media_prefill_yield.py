# SPDX-License-Identifier: Apache-2.0
"""Media prefills yield to running decodes between chunks (#6307)."""

from itertools import count
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlx.core as mx
import pytest

from omlx.decode_activity import get_decode_activity
from omlx.models.vlm import VLMModelAdapter
from omlx.prefill_progress import get_prefill_tracker
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig, _PrefillYieldNeeded


@pytest.fixture(autouse=True)
def isolated_activity():
    get_decode_activity().clear()
    get_prefill_tracker().clear()
    with patch("omlx.scheduler._sync_and_clear_cache"):
        yield
    get_decode_activity().clear()
    get_prefill_tracker().clear()


@pytest.fixture
def clock(monkeypatch):
    current = SimpleNamespace(now=100.0)
    monkeypatch.setattr("omlx.scheduler.time.perf_counter", lambda: current.now)
    return current


def make_scheduler(clock, **settings) -> tuple[Scheduler, list]:
    model = MagicMock()
    del model._omlx_prefill
    del model.prefill_pause_ok
    model.layers = []
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    config = SchedulerConfig(
        **{
            "max_num_seqs": 8,
            "prefill_step_size": 4,
            "chunked_prefill": False,
            "paged_cache_block_size": 0,
            **settings,
        }
    )
    scheduler = Scheduler(model=model, tokenizer=tokenizer, config=config)
    batch_generator = MagicMock()
    next_uid = count(42)
    batch_generator.insert.side_effect = lambda *args, **kwargs: [next(next_uid)]
    batch_generator.next_generated.return_value = iter([])
    scheduler.batch_generator = batch_generator
    scheduler._current_sampler_params = ()
    # Each chunk costs a constant 4 tokens of GPU time, whatever its size.
    scheduler._adaptive_chunk_size = lambda requested, **kw: requested
    scheduler._guard_prefill_chunk = lambda n_tokens, **kw: n_tokens
    calls = []

    def forward(tokens, **kwargs):
        embeds = kwargs.get("inputs_embeds")
        calls.append(
            (
                tokens.shape[1],
                None if embeds is None else int(embeds[0, 0, 0].item()),
            )
        )
        clock.now += 0.5

    model.side_effect = forward
    return scheduler, calls


def make_request(request_id: str, token_count: int = 14, media: bool = True):
    tokens = list(range(token_count))
    request = Request(
        request_id=request_id,
        prompt=tokens,
        sampling_params=SamplingParams(max_tokens=8),
    )
    request.prompt_token_ids = tokens
    request.num_prompt_tokens = len(tokens)
    request.remaining_tokens = tokens
    if media:
        # Position p of the embeddings holds the value p, so a resumed chunk
        # shows which offset it was sliced from.
        positions = mx.arange(token_count, dtype=mx.float32)
        request.vlm_inputs_embeds = mx.broadcast_to(
            positions[None, :, None], (1, token_count, 4)
        )
        request.vlm_extra_kwargs = {}
    return request


def run_admission(scheduler):
    # The mock model builds no cache layers; stand in for a real cache that
    # carries the paused prefix and validates on re-admission.
    with (
        patch("omlx.scheduler.make_prompt_cache", return_value=[]),
        patch.object(scheduler, "_validate_cache", return_value=True),
    ):
        return scheduler._schedule_waiting()


def test_media_prefill_pauses_while_a_decode_is_owed_time(clock):
    scheduler, calls = make_scheduler(clock)
    scheduler.running["decoder"] = make_request("decoder", media=False)
    request = make_request("image")
    scheduler.add_request(request)

    scheduled, rejected = run_admission(scheduler)

    assert scheduled == [] and rejected == []
    assert calls == [(4, 0)]  # one chunk, then a pause
    assert list(scheduler.waiting) == [request]
    assert request.cached_tokens == 4
    assert request.remaining_tokens == request.prompt_token_ids[4:]
    assert scheduler._decode_time_owed_s > 0.0


def test_media_prefill_resumes_from_the_saved_offset(clock):
    scheduler, calls = make_scheduler(clock)
    scheduler.running["decoder"] = make_request("decoder", media=False)
    request = make_request("image")
    scheduler.add_request(request)

    run_admission(scheduler)
    scheduler._repay_decode_debt(scheduler._decode_time_owed_s)
    run_admission(scheduler)

    # The resumed chunk starts at embedding position 4, not 0.
    assert calls == [(4, 0), (4, 4)]
    assert request.cached_tokens == 8


def test_media_prefill_runs_whole_without_running_decodes(clock):
    scheduler, calls = make_scheduler(clock)
    request = make_request("image")
    scheduler.add_request(request)

    scheduled, rejected = run_admission(scheduler)

    assert scheduled == [request] and rejected == []
    assert calls == [(4, 0), (4, 4), (4, 8), (1, 12)]
    assert not scheduler.waiting


def test_a_second_media_prompt_waits_behind_the_paused_one(clock):
    scheduler, calls = make_scheduler(clock)
    scheduler.running["decoder"] = make_request("decoder", media=False)
    first, second = make_request("image-a"), make_request("image-b")
    scheduler.add_request(first)
    scheduler.add_request(second)

    run_admission(scheduler)

    assert calls == [(4, 0)]
    assert list(scheduler.waiting) == [first, second]


def test_media_prefill_does_not_pause_where_the_model_forbids(clock):
    scheduler, calls = make_scheduler(clock)
    scheduler.model.prefill_pause_ok = MagicMock(return_value=False)
    scheduler.running["decoder"] = make_request("decoder", media=False)
    request = make_request("image")
    scheduler.add_request(request)

    scheduled, _ = run_admission(scheduler)

    assert scheduled == [request]
    assert len(calls) == 4
    scheduler.model.prefill_pause_ok.assert_called_with(request.prompt_token_ids, 12)


def test_media_prefill_finishes_the_generation_prompt_tail(clock):
    scheduler, calls = make_scheduler(clock)
    scheduler.running["decoder"] = make_request("decoder", media=False)
    request = make_request("image")
    request.generation_prompt_start = 4
    scheduler.add_request(request)

    scheduled, _ = run_admission(scheduler)

    assert scheduled == [request]
    assert len(calls) == 4


def test_text_external_prefill_never_pauses(clock):
    scheduler, calls = make_scheduler(clock)
    scheduler.running["decoder"] = make_request("decoder", media=False)
    request = make_request("text", media=False)

    with patch("omlx.scheduler.make_prompt_cache", return_value=[]):
        cache, last = scheduler._do_external_prefill(
            request, request.prompt_token_ids, existing_cache=None
        )

    assert [n for n, _ in calls] == [4, 4, 4, 1]
    assert last == request.prompt_token_ids[-1:]
    assert request.cached_tokens == 0


def test_yield_rules():
    scheduler = MagicMock(spec=Scheduler)
    scheduler._prefill_gate_open.return_value = False
    scheduler.model = SimpleNamespace()
    request = SimpleNamespace(generation_prompt_start=0, prompt_token_ids=[0] * 20)

    def should(**overrides):
        kwargs = dict(remaining=8, position=8, processed=8, minimum_prefix=0)
        kwargs.update(overrides)
        return Scheduler._media_prefill_should_yield(
            scheduler, request, tail_at=kwargs.pop("tail_at", None), **kwargs
        )

    assert should()
    assert not should(remaining=0)
    assert not should(processed=0)
    assert not should(minimum_prefix=12)  # DeepSeek V4 image prefix not done
    assert not should(tail_at=8)
    scheduler._prefill_gate_open.return_value = True
    assert not should()


@pytest.mark.parametrize(
    "bidirectional, position, expected",
    [
        ("vision", 1, True),  # before the image
        ("vision", 2, False),  # inside the image
        ("vision", 4, True),  # right after the image
        (None, 2, True),  # causal checkpoints pause anywhere
    ],
)
def test_pause_hook_keeps_two_way_images_whole(bidirectional, position, expected):
    vlm = SimpleNamespace(
        config=SimpleNamespace(
            image_token_id=7,
            video_token_id=None,
            text_config=SimpleNamespace(use_bidirectional_attention=bidirectional),
        )
    )
    adapter = VLMModelAdapter.__new__(VLMModelAdapter)
    adapter._vlm_model = vlm
    tokens = [1, 7, 7, 7, 2, 3]

    assert adapter.prefill_pause_ok(tokens, position) is expected


def test_yield_exception_is_internal():
    assert issubclass(_PrefillYieldNeeded, Exception)
