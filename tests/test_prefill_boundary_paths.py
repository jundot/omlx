"""Characterize existing prefill boundaries without changing execution policy."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlx.core as mx
import pytest
from mlx_lm.models.cache import KVCache

import omlx.scheduler as scheduler_module
from omlx.prefill_progress import get_prefill_tracker
from omlx.request import Request, SamplingParams
from omlx.scheduler import (
    Scheduler,
    SchedulerConfig,
    _PrefillAbortedError,
    _PrefillState,
)


@pytest.fixture
def boundary_scheduler():
    model = MagicMock()
    model.layers = []
    # Use the normal forward instead of an auto-created prefill mock.
    del model._omlx_prefill
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    scheduler = Scheduler(
        model=model,
        tokenizer=tokenizer,
        config=SchedulerConfig(
            prefill_step_size=6,
            chunked_prefill=True,
            paged_cache_block_size=0,
        ),
    )
    scheduler.config.paged_cache_block_size = 4
    scheduler.block_aware_cache = MagicMock()
    scheduler._memory_limit_bytes = 0
    scheduler.batch_generator = MagicMock()
    scheduler.batch_generator.insert.return_value = [42]
    events = []
    forwarded = []
    snapshots = []
    limit = SimpleNamespace(tokens=None)
    throttle = SimpleNamespace(tokens=None)

    def adaptive(token_count, **kwargs):
        events.append(("adaptive", token_count))
        if throttle.tokens is not None:
            return min(token_count, throttle.tokens)
        return token_count

    def guard(token_count, **kwargs):
        events.append(("guard", token_count))
        if limit.tokens is not None:
            return min(token_count, limit.tokens)
        return token_count

    def forward(tokens, *, cache, **kwargs):
        row = tokens.tolist()[0]
        forwarded.extend(row)
        events.append(("forward", len(row)))
        keys = mx.zeros((1, 1, len(row), 1))
        cache[0].update_and_fetch(keys, keys)

    def snapshot(request, cache, total_tokens):
        assert cache[0].offset == total_tokens
        snapshots.append(total_tokens)
        events.append(("snapshot", total_tokens))

    model.side_effect = forward
    get_prefill_tracker().clear()
    with ExitStack() as patches:
        patches.enter_context(patch("omlx.scheduler._sync_and_clear_cache"))
        patches.enter_context(
            patch("omlx.scheduler.get_phys_footprint", return_value=0)
        )
        patches.enter_context(
            patch("omlx.scheduler._prompt_cache_needs_snapshots", return_value=True)
        )
        patches.enter_context(
            patch(
                "omlx.scheduler._cache_base_sizes",
                side_effect=lambda cache: cache[0].offset,
            )
        )
        patches.enter_context(
            patch(
                "omlx.scheduler.mx.eval",
                side_effect=lambda *args: events.append(("eval",)),
            )
        )
        patches.enter_context(
            patch.object(scheduler, "_adaptive_chunk_size", side_effect=adaptive)
        )
        patches.enter_context(
            patch.object(scheduler, "_guard_prefill_chunk", side_effect=guard)
        )
        patches.enter_context(
            patch.object(scheduler, "_supports_skip_lm_head", return_value=False)
        )
        patches.enter_context(patch.object(scheduler, "_record_chunk_transient"))
        patches.enter_context(
            patch.object(scheduler, "_maybe_record_fixed_state_bytes")
        )
        patches.enter_context(
            patch.object(scheduler, "_should_clear_after_chunk", return_value=False)
        )
        patches.enter_context(
            patch.object(
                scheduler, "_emit_prefill_boundary_snapshot", side_effect=snapshot
            )
        )
        yield SimpleNamespace(
            scheduler=scheduler,
            events=events,
            forwarded=forwarded,
            snapshots=snapshots,
            limit=limit,
            throttle=throttle,
        )
    get_prefill_tracker().clear()


class _RowCache(KVCache):
    def extract(self, row):
        copy = _RowCache()
        copy.offset = self.offset
        return copy


@pytest.fixture
def joining(boundary_scheduler, monkeypatch):
    """A model that joins chunks of 4 tokens under a peak target of 36 bytes. A chunk
    needs 16, and each token of a further one holds a byte."""
    context = boundary_scheduler
    scheduler, context.joined, context.checkpoint = context.scheduler, [], None
    scheduler.config.prefill_step_size = 4
    scheduler.model._language_model.joined_chunks = 2, 1
    monkeypatch.setattr(Scheduler, "_PREFILL_TRANSIENT_SAFETY", 1)
    scheduler.moe_offload_releasable = lambda: 0
    monkeypatch.setattr(Scheduler, "_prefill_peak_target", lambda self: 36)
    monkeypatch.setattr(scheduler, "_current_usage_bytes", lambda: 0)
    monkeypatch.setattr(scheduler, "_cached_prefix_bytes", lambda tokens: 0)
    monkeypatch.setattr(
        scheduler, "_predicted_chunk_transient", lambda tokens, *a, **k: 4 * tokens
    )

    def packed(model, rows, checkpoint):
        if context.checkpoint is not None:
            context.checkpoint(checkpoint)
        sizes = [row.tokens.shape[1] for row in rows]
        assert [row.next_prefill_tokens for row in rows[:-1]] == sizes[1:]
        context.joined.append(sizes)
        end = rows[0].cache[0].offset
        for row, size in zip(rows, sizes):
            row.cache[0].offset = end = end + size

    monkeypatch.setattr("omlx.scheduler.run_packed_prefill", packed)
    monkeypatch.setattr("omlx.scheduler._mtp_priming.activate_request", MagicMock())
    return context


@pytest.mark.parametrize(
    "case, joined",
    [
        ({}, [[4, 4, 4, 4, 2]]),
        ({"cached": 2}, [[2, 4, 4, 4, 2]]),
        ({"most": 12}, [[4, 4, 4], [4, 2]]),
        ({"usage": 12}, [[4, 4, 4], [4, 2]]),
        ({"usage": 12, "cached": 2}, [[2, 4, 4], [4, 2]]),
        ({"decoding": True}, []),
        ({"images": True}, []),
    ],
)
def test_joined_chunks_fit_and_keep_every_boundary_snapshot(
    joining, monkeypatch, case, joined
):
    """As many chunks run together as fit under the peak target, their Engram rows are
    announced at once, and each leaves the snapshot of its own end."""
    scheduler, announced = joining.scheduler, []
    monkeypatch.setattr("omlx.scheduler._MAX_JOINED_TOKENS", case.get("most", 32768))
    monkeypatch.setattr(scheduler, "_others_decoding", lambda: "decoding" in case)
    monkeypatch.setattr(scheduler, "_current_usage_bytes", lambda: case.get("usage", 0))
    scheduler.model.prefetch_engram = lambda following, current, cache: announced.append(
        following.shape[1]
    )
    tokens, cached, cache = list(range(19)), case.get("cached", 0), [_RowCache()]
    cache[0].offset = cached
    request = Request("joined", prompt=tokens, sampling_params=SamplingParams())
    request.cached_tokens = cached
    images = (mx.zeros((1, 19, 1)), {}, 0) if "images" in case else None
    returned, _ = scheduler._do_external_prefill(
        request, tokens[cached:], cache, vlm_embeds=images
    )
    assert joining.joined == joined
    if joined:
        assert announced == [*map(sum, joined), 0]
        assert returned is cache and cache[0].offset == 18
    assert joining.snapshots == [4, 8, 12, 16]


def test_joined_chunks_serve_pressure_and_aborts_between_layers(joining):
    scheduler, cache = joining.scheduler, [_RowCache()]
    request = Request("aborted", prompt="", sampling_params=SamplingParams())
    scheduler.request_id_to_uid["aborted"] = 7
    scheduler.uid_to_request_id[7] = "aborted"

    def abort(checkpoint):
        checkpoint(0.5)
        assert get_prefill_tracker().get("aborted")["processed"] == 9
        scheduler.request_pressure_reclaim()
        cleared = scheduler_module._sync_and_clear_cache.call_count
        checkpoint(0.5)
        assert scheduler_module._sync_and_clear_cache.call_count == cleared + 1
        scheduler.abort_request("aborted")
        checkpoint(0.6)

    joining.checkpoint = abort
    with pytest.raises(_PrefillAbortedError) as error:
        scheduler._do_external_prefill(request, list(range(19)), cache)
    assert error.value.processed_tokens == 0 and cache[0].offset == 0
    assert joining.joined == []


@pytest.mark.parametrize("path", ["external", "resumable"])
@pytest.mark.parametrize(
    "base_tokens,prefill_tokens,boundaries,guard_limit,expected_chunks,expected_snapshots",
    [
        (0, 10, True, None, [4, 4, 2], [4, 8]),
        (3, 9, True, None, [1, 4, 4], [4, 8, 12]),
        (4, 7, True, None, [4, 3], [8]),
        (0, 8, True, None, [4, 4], [4, 8]),
        (3, 1, True, None, [1], [4]),
        (0, 1, True, None, [1], []),
        (0, 0, True, None, [], []),
        (3, 10, False, None, [6, 4], []),
        (0, 10, True, 2, [2, 2, 2, 2, 2], [4, 8]),
    ],
)
def test_existing_chunk_and_snapshot_sequence(
    boundary_scheduler,
    path,
    base_tokens,
    prefill_tokens,
    boundaries,
    guard_limit,
    expected_chunks,
    expected_snapshots,
):
    context = boundary_scheduler
    scheduler = context.scheduler
    context.limit.tokens = guard_limit
    if not boundaries:
        scheduler.block_aware_cache = None
    tokens = list(range(base_tokens + prefill_tokens + 1))
    request = Request(
        request_id="boundaries",
        prompt=tokens,
        sampling_params=SamplingParams(max_tokens=8),
    )
    request.prompt_token_ids = tokens
    request.num_prompt_tokens = len(tokens)
    request.cached_tokens = base_tokens
    request.remaining_tokens = tokens[base_tokens:]
    cache = [KVCache()]
    if base_tokens:
        keys = mx.zeros((1, 1, base_tokens, 1))
        cache[0].update_and_fetch(keys, keys)

    if path == "external":
        returned_cache, last_token = scheduler._do_external_prefill(
            request, request.remaining_tokens, cache
        )
        assert returned_cache is cache
        assert last_token == tokens[-1:]
    else:
        state = scheduler._begin_prefill(request, request.remaining_tokens, cache)
        state.sampler = MagicMock()
        state.sm = MagicMock()
        state.per_row_lps = []
        while not scheduler._step_prefill_chunk(state):
            pass
        assert state.tokens_processed == prefill_tokens
        assert state.tokens_remaining.shape[1] == 0
        scheduler._emit_final_boundary_if_needed(state)
        scheduled = []
        scheduler._insert_prefilled_request(request, state, scheduled)
        assert scheduled == [request]
        assert scheduler.running[request.request_id] is request
        assert scheduler.batch_generator.insert.call_args.args == ([tokens[-1:]],)
        assert scheduler.batch_generator.insert.call_args.kwargs["caches"][0] is cache

    assert context.forwarded == tokens[base_tokens:-1]
    assert cache[0].offset == base_tokens + prefill_tokens
    assert context.snapshots == expected_snapshots
    assert [
        event[1] for event in context.events if event[0] == "forward"
    ] == expected_chunks
    for event_index, event in enumerate(context.events):
        if event[0] == "forward":
            assert context.events[event_index - 2][0] == "adaptive"
            assert context.events[event_index - 1][0] == "guard"
            assert context.events[event_index + 1] == ("eval",)
        elif event[0] == "snapshot":
            assert context.events[event_index - 1] == ("eval",)


@pytest.mark.parametrize("path", ["external", "resumable"])
@pytest.mark.parametrize(
    "base_tokens,prefill_tokens,boundaries,throttle,expected_chunks",
    [
        (0, 10, True, 3, [2, 2, 2, 2, 2]),
        (3, 9, True, 3, [1, 2, 2, 2, 2]),
        (0, 10, False, 4, [4, 3, 3]),
    ],
)
def test_throttled_span_is_split_evenly(
    boundary_scheduler,
    path,
    base_tokens,
    prefill_tokens,
    boundaries,
    throttle,
    expected_chunks,
):
    context = boundary_scheduler
    scheduler = context.scheduler
    scheduler._prefill_min_chunk_tokens = 1
    context.throttle.tokens = throttle
    if not boundaries:
        scheduler.block_aware_cache = None
    tokens = list(range(base_tokens + prefill_tokens + 1))
    request = Request(
        request_id="throttled",
        prompt=tokens,
        sampling_params=SamplingParams(max_tokens=8),
    )
    request.prompt_token_ids = tokens
    request.num_prompt_tokens = len(tokens)
    request.cached_tokens = base_tokens
    request.remaining_tokens = tokens[base_tokens:]
    cache = [KVCache()]
    if base_tokens:
        keys = mx.zeros((1, 1, base_tokens, 1))
        cache[0].update_and_fetch(keys, keys)

    if path == "external":
        scheduler._do_external_prefill(request, request.remaining_tokens, cache)
    else:
        state = scheduler._begin_prefill(request, request.remaining_tokens, cache)
        state.sampler = MagicMock()
        state.sm = MagicMock()
        state.per_row_lps = []
        while not scheduler._step_prefill_chunk(state):
            pass

    assert context.forwarded == tokens[base_tokens:-1]
    assert [
        event[1] for event in context.events if event[0] == "forward"
    ] == expected_chunks


@pytest.mark.parametrize(
    "total_tokens,last_emitted,boundaries,expected",
    [
        (0, -1, True, []),
        (7, -1, True, []),
        (8, -1, True, [8]),
        (8, 4, True, [8]),
        (8, 8, True, []),
        (8, 12, True, []),
        (8, -1, False, []),
    ],
)
def test_existing_final_snapshot_eligibility(
    boundary_scheduler, total_tokens, last_emitted, boundaries, expected
):
    context = boundary_scheduler
    request = SimpleNamespace(request_id="final-boundary")
    cache = [KVCache()]
    cache[0].offset = total_tokens
    emitted = {request.request_id: last_emitted}
    state = _PrefillState(
        request=request,
        cache=cache,
        tokens_remaining=None,
        last_token=[1],
        tokens_processed=total_tokens,
        base_size=0,
        emitted_boundaries=emitted,
        boundary_enabled=boundaries,
        block_size=4,
        total_length=total_tokens + 1,
    )

    context.scheduler._emit_final_boundary_if_needed(state)

    assert context.snapshots == expected
    assert emitted == {request.request_id: last_emitted}


@pytest.mark.parametrize("base_tokens, capacity", [(0, 256), (17000, 17408)])
def test_a_short_tail_reserves_decode_room_behind_a_long_restored_prefix(
    boundary_scheduler, base_tokens, capacity
):
    tail = [1, 2, 3, 4]
    request = Request(
        request_id="restored", prompt=tail, sampling_params=SamplingParams()
    )
    cache = [KVCache()]
    if base_tokens:
        restored = mx.zeros((1, 1, base_tokens, 1))
        cache[0].state = (restored, restored, base_tokens)
    boundary_scheduler.scheduler._do_external_prefill(request, tail, cache)
    assert cache[0].offset == base_tokens + 3
    assert cache[0].keys.shape[2] == capacity


@pytest.mark.parametrize("path", ["external", "whole_prompt", "resumable"])
@pytest.mark.parametrize(
    "base_tokens,prefill_tokens,gen_start,system_end,"
    "expected_snapshots,expected_tails,expected_chunks",
    [
        (0, 7, 0, 0, [4], [7], [4, 3]),
        (0, 8, 0, 0, [4, 8], [], [4, 4]),
        (6, 5, 0, 0, [8], [11], [2, 3]),
        # The generation prompt marker splits the last chunk; no end tail.
        (0, 7, 5, 0, [4], [5], [4, 1, 2]),
        # A marker on a boundary is covered by that boundary: no tail at all.
        (0, 7, 4, 0, [4], [], [4, 3]),
        # Cached past the marker (repeat of a tailed prompt): no new tail.
        (6, 5, 5, 0, [8], [], [2, 3]),
        # The shared system prefix adds a stop before the marker.
        (0, 9, 7, 5, [4, 8], [5, 7], [4, 1, 2, 1, 1]),
        # Restored past the system prefix: only the marker stops.
        (6, 5, 9, 5, [8], [9], [2, 1, 2]),
    ],
)
@pytest.mark.parametrize("guard_limit", [None, 2])
def test_prefill_end_emits_tail_snapshot_off_the_grid(
    boundary_scheduler,
    path,
    base_tokens,
    prefill_tokens,
    gen_start,
    system_end,
    expected_snapshots,
    expected_tails,
    expected_chunks,
    guard_limit,
):
    """Both prefill paths capture the tail in front of the generation prompt,
    or at the prefill end when no marker lies inside the prefilled range, and
    one more at the shared system prefix end. A memory guard that shrinks
    chunks (context priority) only splits them further; boundaries and the
    tails still land exactly."""
    context = boundary_scheduler
    scheduler = context.scheduler
    context.limit.tokens = guard_limit
    if guard_limit is not None:
        # Re-split the expected chunk sequence at the guard cap.
        expected_chunks = [
            n
            for chunk in expected_chunks
            for n in [guard_limit] * (chunk // guard_limit)
            + ([chunk % guard_limit] if chunk % guard_limit else [])
        ]
    tails = []

    def tail(request, cache, total_tokens):
        assert cache[0].offset == total_tokens
        tails.append(total_tokens)

    tokens = list(range(base_tokens + prefill_tokens + 1))
    request = Request(
        request_id="tails",
        prompt=tokens,
        sampling_params=SamplingParams(max_tokens=8),
    )
    request.prompt_token_ids = tokens
    request.num_prompt_tokens = len(tokens)
    request.cached_tokens = base_tokens
    request.remaining_tokens = tokens[base_tokens:]
    request.generation_prompt_start = gen_start
    request.system_prefix_end = system_end
    cache = [KVCache()]
    if base_tokens:
        keys = mx.zeros((1, 1, base_tokens, 1))
        cache[0].update_and_fetch(keys, keys)

    scheduler.model.prefills_last_token = path == "whole_prompt"
    with patch.object(scheduler, "_emit_prefill_tail_snapshot", side_effect=tail):
        if path != "resumable":
            scheduler._do_external_prefill(request, request.remaining_tokens, cache)
        else:
            state = scheduler._begin_prefill(request, request.remaining_tokens, cache)
            state.sampler = MagicMock()
            state.sm = MagicMock()
            state.per_row_lps = []
            while not scheduler._step_prefill_chunk(state):
                pass
            scheduler._emit_final_boundary_if_needed(state)

    assert tails == expected_tails
    assert context.snapshots == expected_snapshots
    if path == "whole_prompt" and len(tokens) % 4:
        assert context.forwarded == request.remaining_tokens
        return
    assert [e[1] for e in context.events if e[0] == "forward"] == expected_chunks


@pytest.mark.parametrize("path", ["external", "resumable"])
@pytest.mark.parametrize(
    "base_tokens,prefill_tokens,gen_start,system_end,junction_end,"
    "expected_snapshots,expected_tails,expected_chunks",
    [
        # A branch point inside the prefill adds a stop before the marker.
        (0, 9, 7, 0, 5, [4, 8], [5, 7], [4, 1, 2, 1, 1]),
        # The system prefix keeps the stop; the branch point adds none.
        (0, 9, 7, 5, 6, [4, 8], [5, 7], [4, 1, 2, 1, 1]),
        # A system prefix that is already cached leaves the stop to the branch point.
        (6, 5, 9, 4, 7, [8], [7, 9], [1, 1, 1, 2]),
    ],
)
def test_prefill_stops_at_the_branch_point(
    boundary_scheduler,
    path,
    base_tokens,
    prefill_tokens,
    gen_start,
    system_end,
    junction_end,
    expected_snapshots,
    expected_tails,
    expected_chunks,
):
    """The prefill captures a shared tail where the prompt branches off a stored
    sequence, on both paths, and never stops twice for shared tails."""
    context = boundary_scheduler
    scheduler = context.scheduler
    tails = []

    def tail(request, cache, total_tokens):
        assert cache[0].offset == total_tokens
        tails.append(total_tokens)

    tokens = list(range(base_tokens + prefill_tokens + 1))
    request = Request(
        request_id="branch",
        prompt=tokens,
        sampling_params=SamplingParams(max_tokens=8),
    )
    request.prompt_token_ids = tokens
    request.num_prompt_tokens = len(tokens)
    request.cached_tokens = base_tokens
    request.remaining_tokens = tokens[base_tokens:]
    request.generation_prompt_start = gen_start
    request.system_prefix_end = system_end
    request.junction_end = junction_end
    cache = [KVCache()]
    if base_tokens:
        keys = mx.zeros((1, 1, base_tokens, 1))
        cache[0].update_and_fetch(keys, keys)

    with patch.object(scheduler, "_emit_prefill_tail_snapshot", side_effect=tail):
        if path == "external":
            scheduler._do_external_prefill(request, request.remaining_tokens, cache)
        else:
            state = scheduler._begin_prefill(request, request.remaining_tokens, cache)
            state.sampler = MagicMock()
            state.sm = MagicMock()
            state.per_row_lps = []
            while not scheduler._step_prefill_chunk(state):
                pass
            scheduler._emit_final_boundary_if_needed(state)

    assert context.snapshots == expected_snapshots
    assert tails == expected_tails
    assert [e[1] for e in context.events if e[0] == "forward"] == expected_chunks


@pytest.mark.parametrize("path", ["external", "resumable"])
def test_skip_cache_store_keeps_full_prefill_chunks(boundary_scheduler, path):
    context = boundary_scheduler
    scheduler = context.scheduler
    tails = []
    tokens = list(range(11))
    request = Request(
        request_id="skip-store",
        prompt=tokens,
        sampling_params=SamplingParams(max_tokens=8),
        skip_cache_store=True,
    )
    request.prompt_token_ids = tokens
    request.num_prompt_tokens = len(tokens)
    request.cached_tokens = 0
    request.remaining_tokens = tokens
    request.generation_prompt_start = 7
    request.system_prefix_end = 5
    request.junction_end = 6
    cache = [KVCache()]

    with patch.object(
        scheduler,
        "_emit_prefill_tail_snapshot",
        side_effect=lambda req, c, total: tails.append(total),
    ):
        if path == "external":
            scheduler._do_external_prefill(request, request.remaining_tokens, cache)
        else:
            state = scheduler._begin_prefill(request, request.remaining_tokens, cache)
            state.sampler = MagicMock()
            state.sm = MagicMock()
            state.per_row_lps = []
            while not scheduler._step_prefill_chunk(state):
                pass
            scheduler._emit_final_boundary_if_needed(state)

    assert context.snapshots == []
    assert tails == []
    assert [e[1] for e in context.events if e[0] == "forward"] == [6, 4]


def test_external_prefill_empties_the_pool_before_it_cuts_a_chunk(boundary_scheduler):
    scheduler = boundary_scheduler.scheduler
    events = boundary_scheduler.events
    request = Request(request_id="r", prompt=[1], sampling_params=SamplingParams())
    with (
        patch.object(Scheduler, "_clear_cache", lambda _: events.append(("clear", 0))),
        patch.object(Scheduler, "_prefill_peak_target", lambda _: 100),
        patch.object(scheduler, "_current_usage_bytes", return_value=90),
        patch.object(scheduler, "_predicted_chunk_transient", return_value=20),
        patch.object(scheduler, "_should_clear_after_chunk", return_value=False),
    ):
        scheduler._do_external_prefill(request, [1, 2, 3, 4], [KVCache()])
    assert [name for name, _ in events[:2]] == ["clear", "adaptive"]
