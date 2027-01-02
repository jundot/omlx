# SPDX-License-Identifier: Apache-2.0
"""Exercise completed hybrid requests through durable prefix reuse."""

import json
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlx.core as mx
import pytest
from mlx_lm.generate import BatchGenerator
from mlx_lm.models import qwen3
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen3_5 import Model, ModelArgs

from omlx.cache.boundary_snapshot_store import BoundarySnapshotSSDStore
from omlx.cache.paged_cache import PagedCacheManager
from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
from omlx.cache.prefix_cache import BlockAwarePrefixCache
from omlx.patches.turboquant_attention import apply_turboquant_attention_patch
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig, _cache_base_sizes


def _tiny_hybrid_model():
    return Model(
        ModelArgs(
            model_type="qwen3_5",
            text_config=dict(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                full_attention_interval=2,
                vocab_size=32,
                linear_num_value_heads=2,
                linear_num_key_heads=2,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                linear_conv_kernel_dim=4,
                partial_rotary_factor=1.0,
            ),
        )
    )


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("total_tokens", [3, 4, 5])
def test_completed_hybrid_boundary_reuses_final_response(
    mock_tokenizer, tmp_path, split, total_tokens
):
    mx.random.seed(7)
    model = _tiny_hybrid_model()
    scheduler = Scheduler(
        model=model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4, gdn_ssd_split_enabled=split),
    )
    paged = PagedCacheManager(
        block_size=4, max_blocks=16, initial_blocks=16, model_name="tiny-qwen"
    )
    ssd = PagedSSDCacheManager(
        cache_dir=tmp_path / "cache",
        max_size_bytes=16 * 1024**2,
        expected_model_name="tiny-qwen",
        expected_num_layers=2,
        expected_block_size=4,
        expected_layer_cache_types=["ArraysCache", "KVCache"],
        gdn_ssd_split_enabled=split,
    )
    boundary = BoundarySnapshotSSDStore(tmp_path / "cache")
    prefix = BlockAwarePrefixCache(
        model=model,
        paged_cache_manager=paged,
        paged_ssd_cache_manager=ssd,
        gdn_ssd_split_enabled=split,
    )
    prefix.set_gdn_checkpoint_loader(boundary.load_file)
    scheduler.paged_cache_manager = paged
    scheduler.paged_ssd_cache_manager = ssd
    scheduler._boundary_snapshot_store = boundary
    scheduler.block_aware_cache = prefix
    generator = BatchGenerator(
        model,
        max_tokens=1,
        sampler=lambda logits: mx.zeros(logits.shape[:-1], dtype=mx.int32),
        stream=scheduler._stream,
    )
    scheduler.batch_generator = generator
    tokens = list(range(3, 3 + total_tokens - 1))
    request = Request(
        request_id="finished",
        prompt=tokens,
        sampling_params=SamplingParams(max_tokens=1),
    )
    scheduler.add_request(request)
    scheduler.waiting.clear()
    scheduler.running[request.request_id] = request
    uid = generator.insert([tokens])[0]
    scheduler.request_id_to_uid[request.request_id] = uid
    scheduler.uid_to_request_id[uid] = request.request_id

    try:
        for _ in range(5):
            _, responses = generator.next()
            if responses:
                break
        assert responses[0].finish_reason == "length"
        assert responses[0].prompt_cache[-1].offset == total_tokens
        assert generator.extract_cache([uid]) == {}
        _, finished = scheduler._process_batch_responses(responses)
        assert finished == {request.request_id}
        scheduler._cleanup_finished(finished)
        for future in list(scheduler._inflight_store_futures.values()):
            future.result(timeout=10)
        scheduler._drain_pending_async_removes()

        extended = tokens + [0, 9, 10]
        table, remaining = prefix.fetch_cache("next", extended)
        # The generator prefilled directly, so no prefill tail was captured;
        # only an aligned completion boundary is reusable here. Unaligned
        # replies are not stored: the next turn renders them differently on
        # reasoning templates.
        if total_tokens % 4:
            assert table is None
            assert remaining == extended
        else:
            assert table is not None and table.num_tokens == total_tokens
            if split:
                sidecars = list(
                    (tmp_path / "cache" / "_gdn_sidecars").rglob("*.safetensors")
                )
                assert len(sidecars) == 1
                with sidecars[0].open("rb") as checkpoint:
                    header_size = struct.unpack("<Q", checkpoint.read(8))[0]
                    header = json.loads(checkpoint.read(header_size))
                # KV comes from the paged blocks; completion checkpoints
                # must retain only recurrent state, like prefill checkpoints.
                assert "layer_0_state_0" in header
                assert "layer_0_state_1" in header
                assert not any(key.startswith("layer_1_") for key in header)
            restored = prefix.reconstruct_cache(table)
            assert restored is not None
            assert remaining == [9, 10]
            with mx.stream(scheduler._stream):
                warm_logits = model(mx.array([remaining]), cache=restored)
                cold_logits = model(mx.array([extended]), cache=model.make_cache())
                mx.eval(warm_logits, cold_logits)
            assert mx.allclose(warm_logits[:, -1], cold_logits[:, -1], atol=1e-4)
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("hot_cache_only", [True, False], ids=["memory", "ssd"])
def test_finished_snapshot_metal_error_fails_the_request(
    mock_tokenizer, tmp_path, hot_cache_only
):
    mx.random.seed(7)
    scheduler = Scheduler(
        model=_tiny_hybrid_model(),
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(
            paged_ssd_cache_dir=str(tmp_path),
            hot_cache_only=hot_cache_only,
            hot_cache_max_size=1024**2,
        ),
    )
    error = RuntimeError("[METAL] Command buffer execution failed: Out of Memory")
    capture = scheduler._capture_finished_boundary_snapshot

    def capture_with_error(*args):
        with patch("mlx.core.eval", side_effect=[error, None]):
            capture(*args)

    scheduler._capture_finished_boundary_snapshot = capture_with_error
    prompt = [3] * (scheduler.config.paged_cache_block_size - 1)
    scheduler.add_request(
        Request("finished", prompt, sampling_params=SamplingParams(max_tokens=1))
    )
    try:
        with pytest.raises(RuntimeError, match="Command buffer execution failed"):
            for _ in range(10):
                scheduler.step()
        assert scheduler.fail_all_requests() == ["finished"]
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize(
    "offsets,expected",
    [([None], False), ([5], False), ([4, 5], False), ([4], True)],
)
def test_completion_boundary_requires_known_consistent_positions(
    mock_model, mock_tokenizer, offsets, expected
):
    scheduler = Scheduler(
        model=mock_model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4),
    )
    scheduler._boundary_snapshot_required = True
    scheduler._on_prefill_boundary_snapshot = MagicMock()
    request = Request(
        request_id="finished",
        prompt=[3, 4, 5],
        sampling_params=SamplingParams(max_tokens=1),
    )
    request.prompt_token_ids = [3, 4, 5]
    request.num_prompt_tokens = 3
    request.output_token_ids = [6]
    cache = [
        SimpleNamespace(
            caches=[
                SimpleNamespace(offset=offset),
                SimpleNamespace(),
            ]
        )
        for offset in offsets
    ]

    scheduler._capture_finished_boundary_snapshot(request, cache)

    assert scheduler._on_prefill_boundary_snapshot.called is expected
    scheduler.shutdown()


@pytest.mark.parametrize("preserve_reasoning, expected", [(False, False), (True, True)])
def test_completion_boundary_counts_output_only_when_reasoning_is_preserved(
    mock_model, mock_tokenizer, preserve_reasoning, expected
):
    """With a think prefix the terminal boundary covers prompt + output only if the history keeps the reasoning."""
    scheduler = Scheduler(
        model=mock_model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4),
    )
    scheduler._boundary_snapshot_required = True
    scheduler._on_prefill_boundary_snapshot = MagicMock()
    request = Request(
        request_id="finished-think",
        prompt=[3, 4, 5],
        sampling_params=SamplingParams(max_tokens=1),
        preserve_reasoning=preserve_reasoning,
    )
    request.prompt_token_ids = [3, 4, 5]
    request.num_prompt_tokens = 3
    request.output_token_ids = [6]
    request.needs_think_prefix = True
    cache = [SimpleNamespace(caches=[SimpleNamespace(offset=4), SimpleNamespace()])]

    scheduler._capture_finished_boundary_snapshot(request, cache)

    assert scheduler._on_prefill_boundary_snapshot.called is expected
    scheduler.shutdown()


@pytest.mark.parametrize(
    "total_tokens,existing,expected",
    [
        (8, {}, True),
        (8, {3: object()}, True),
        (8, {8: object()}, False),
        (5, {}, False),
    ],
)
def test_completion_capture_ignores_older_tail_but_stays_aligned(
    mock_model, mock_tokenizer, total_tokens, existing, expected
):
    """A prefill tail below the end must not block the aligned completion capture."""
    scheduler = Scheduler(
        model=mock_model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4),
    )
    scheduler._boundary_snapshot_required = True
    scheduler._on_prefill_boundary_snapshot = MagicMock()
    request = Request(
        request_id="finished-tail",
        prompt=[3, 4, 5],
        sampling_params=SamplingParams(max_tokens=8),
    )
    request.prompt_token_ids = [3, 4, 5]
    request.num_prompt_tokens = 3
    request.output_token_ids = list(range(6, 6 + total_tokens - 3))
    scheduler._boundary_cache_snapshots[request.request_id] = dict(existing)
    cache = [
        SimpleNamespace(
            caches=[SimpleNamespace(offset=total_tokens), SimpleNamespace()]
        )
    ]

    scheduler._capture_finished_boundary_snapshot(request, cache)

    assert scheduler._on_prefill_boundary_snapshot.called is expected
    if expected:
        args = scheduler._on_prefill_boundary_snapshot.call_args.args
        kwargs = scheduler._on_prefill_boundary_snapshot.call_args.kwargs
        assert args[2] == total_tokens
        assert kwargs["source"] == "completion"
    scheduler.shutdown()


def _tiny_rotating_model():
    from mlx_lm.models.gemma3_text import Model, ModelArgs

    return Model(
        ModelArgs(
            model_type="gemma3_text",
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=64,
            num_attention_heads=2,
            head_dim=16,
            vocab_size=32,
            num_key_value_heads=1,
            sliding_window=4,
            sliding_window_pattern=2,
            query_pre_attn_scalar=16,
        )
    )


def _run_through_scheduler(
    scheduler, tokens, marker, request_id, system_end=0, persists=False
):
    """Serve one request end to end: prefix lookup, prefill, decode, store."""
    request = Request(
        request_id=request_id,
        prompt=list(tokens),
        sampling_params=SamplingParams(max_tokens=1, temperature=0),
    )
    scheduler.add_request(request)
    request.generation_prompt_start = marker
    request.generation_prompt_persists = persists
    request.system_prefix_end = system_end
    for _ in range(50):
        scheduler.step()
        if request_id not in scheduler.requests:
            break
    for future in list(scheduler._inflight_store_futures.values()):
        future.result(timeout=30)
    scheduler._drain_pending_async_removes()
    return request


def _assert_restored_matches_cold(model, scheduler, prefix, tokens, expected_cached):
    table, remaining = prefix.fetch_cache("probe", tokens)
    assert table is not None and table.num_tokens == expected_cached
    restored = prefix.reconstruct_cache(table)
    assert restored is not None
    assert remaining == tokens[expected_cached:]
    with mx.stream(scheduler._stream):
        cache = make_prompt_cache(model)
        if scheduler._turboquant_kv_bits is None:
            cold = model(mx.array([tokens]), cache=cache)[:, -1]
        else:
            # TurboQuant blocks hold the quantized prefix.
            model(mx.array([tokens[:expected_cached]]), cache=cache)
            scheduler._apply_turboquant_kv_convert(cache)
            cold = model(mx.array([remaining]), cache=cache)[:, -1]
        warm = model(mx.array([remaining]), cache=restored)[:, -1]
        mx.eval(cold, warm)
    assert mx.allclose(warm, cold, atol=1e-4)
    prefix.release_cache("probe")


def test_finished_rows_of_a_batch_store_only_their_unsaved_tokens(
    mock_tokenizer, tmp_path, monkeypatch
):
    mx.random.seed(3)
    model = qwen3.Model(
        qwen3.ModelArgs(
            model_type="qwen3",
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            rms_norm_eps=1e-6,
            vocab_size=32,
            max_position_embeddings=128,
            rope_theta=10000.0,
            tie_word_embeddings=False,
        )
    )
    scheduler = Scheduler(
        model,
        mock_tokenizer,
        SchedulerConfig(
            model_name="tiny",
            paged_ssd_cache_dir=str(tmp_path),
            paged_cache_block_size=4,
        ),
    )
    scheduler._get_stop_tokens = set
    prefix = scheduler.block_aware_cache
    store, stored_lengths = prefix.store_cache, {}

    def spy(request_id, tokens, cache_data, **kwargs):
        stored_lengths[request_id] = cache_data[0]["state"][0].shape[2]
        if request_id == "turn2":
            prefix.paged_cache.delete_block_table(request_id)
        return store(request_id, tokens, cache_data, **kwargs)

    monkeypatch.setattr(prefix, "store_cache", spy)
    head = list(range(3, 11))
    try:
        _run_through_scheduler(scheduler, head, 0, "head")
        requests = [
            Request(
                request_id=f"turn{i}",
                prompt=head + [(7 * i + 3 * j) % 29 + 3 for j in range(20)],
                sampling_params=SamplingParams(max_tokens=n, temperature=0),
            )
            for i, n in enumerate((4, 8, 8))
        ]
        for request in requests:
            scheduler.add_request(request)
        while scheduler.has_requests():
            scheduler.step()
            for future in list(scheduler._inflight_store_futures.values()):
                future.result(timeout=30)
        for request, length, restored in zip(requests, (24, 28, 28), (32, 36, 8)):
            assert request.cached_tokens == 8
            assert stored_lengths[request.request_id] == length
            tokens = request.prompt_token_ids + request.output_token_ids + [3]
            _assert_restored_matches_cold(model, scheduler, prefix, tokens, restored)
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize(
    "kind,split,chunked",
    [
        ("gdn", False, False),
        ("gdn", True, True),
        ("rotating", False, True),
    ],
)
def test_prefill_tail_reuse_matches_cold_forward(
    mock_tokenizer, tmp_path, monkeypatch, kind, split, chunked
):
    """Tail blocks stored by the scheduler restore the same state a cold forward
    produces, for GDN (embedded and sidecar) and rotating layouts on both
    prefill paths, across a repeat, an extended prompt, a second turn, and a
    request that shares only the system prefix."""
    mx.random.seed(7)
    if kind == "gdn":
        model = _tiny_hybrid_model()
        layer_types = ["ArraysCache", "KVCache"]
    else:
        model = _tiny_rotating_model()
        layer_types = ["RotatingKVCache", "KVCache"]
    scheduler = Scheduler(
        model=model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(
            paged_cache_block_size=4,
            prefill_step_size=4,
            gdn_ssd_split_enabled=split,
            chunked_prefill=chunked,
        ),
    )
    paged = PagedCacheManager(
        block_size=4, max_blocks=64, initial_blocks=64, model_name="tiny"
    )
    ssd = PagedSSDCacheManager(
        cache_dir=tmp_path / "cache",
        max_size_bytes=16 * 1024**2,
        expected_model_name="tiny",
        expected_num_layers=2,
        expected_block_size=4,
        expected_layer_cache_types=layer_types,
        gdn_ssd_split_enabled=split,
    )
    boundary = BoundarySnapshotSSDStore(tmp_path / "cache")
    prefix = BlockAwarePrefixCache(
        model=model,
        paged_cache_manager=paged,
        paged_ssd_cache_manager=ssd,
        gdn_ssd_split_enabled=split,
    )
    prefix.set_gdn_checkpoint_loader(boundary.load_file)
    scheduler.paged_cache_manager = paged
    scheduler.paged_ssd_cache_manager = ssd
    scheduler._boundary_snapshot_store = boundary
    scheduler.block_aware_cache = prefix

    try:
        # Ten tokens, marker at 7: the tail [4:7) precedes the "generation
        # prompt", the prefill then crosses the boundary at 8, and the one
        # generated token leaves the sequence off the grid. Without the
        # persists flag the boundary at 8 must not outrank the tail.
        first = list(range(3, 13))
        _run_through_scheduler(scheduler, first, 7, "turn-1")
        _assert_restored_matches_cold(model, scheduler, prefix, first, 7)
        _assert_restored_matches_cold(model, scheduler, prefix, first + [1, 2, 5], 7)

        # Second turn reuses the tail, then stores its own tail at the
        # prefill end (its marker is the last prefilled token).
        second = first + [1, 2, 5, 6]
        request = _run_through_scheduler(scheduler, second, 13, "turn-2")
        assert request.cached_tokens == 7
        _assert_restored_matches_cold(model, scheduler, prefix, second + [7, 8], 13)

        # Fan-out on a system prefix shorter than a block (a root tail), then
        # on one whose user turn crosses a boundary. The shared tail survives
        # the other conversation's later turns.
        for system in ([20, 21, 22], [20, 21, 22, 23, 24, 25]):
            n = len(system)
            other = system + [26, 27, 28, 29]
            _run_through_scheduler(
                scheduler, other, len(other) - 1, f"a-{n}", system_end=n
            )
            turn = system + [30, 31, 0, 29]
            for i, extra in enumerate(([], [9, 10, 11, 29], [12, 13, 14, 29])):
                turn = turn + extra
                request = _run_through_scheduler(
                    scheduler, turn, len(turn) - 1, f"b-{n}-{i}", system_end=n
                )
                if i == 0:
                    assert request.cached_tokens == n
            probe = system + [15, 16, 29]
            _assert_restored_matches_cold(model, scheduler, prefix, probe, n)

        # Questions on one document: the second leaves the stored prompt at
        # token 10, off the grid, and its prefill keeps a shared tail there.
        # The third resumes at it, not at the block boundary below.
        monkeypatch.setattr(Scheduler, "_JUNCTION_MIN_TOKENS", 2)
        document = list(range(40, 50))
        _run_through_scheduler(scheduler, document + [51, 52, 53, 29], 13, "question-1")
        request = _run_through_scheduler(
            scheduler, document + [60, 61, 62, 29], 13, "question-2"
        )
        assert request.cached_tokens == 8
        assert request.junction_end == 10
        request = _run_through_scheduler(
            scheduler, document + [70, 71, 72, 29], 13, "question-3"
        )
        assert request.cached_tokens == 10
        assert request.junction_end == 0
        table, remaining = prefix.fetch_cache("probe", document + [80, 81, 29])
        assert table is not None and table.num_tokens == 10
        assert remaining == [80, 81, 29]
        prefix.release_cache("probe")
    finally:
        scheduler.shutdown()


def _chunked_scheduler_rig(mock_tokenizer, tmp_path, kind, split=False):
    """A chunked-prefill scheduler over a tiny model and a real paged SSD cache."""
    mx.random.seed(7)
    if kind == "gdn":
        model = _tiny_hybrid_model()
        layer_types = ["ArraysCache", "KVCache"]
    elif kind == "deepseek_v41":
        from test_deepseek_v41 import load_reference_weights, tiny

        from omlx.patches.deepseek_v41 import apply_patch
        from omlx.patches.deepseek_v41.language import LanguageModel

        apply_patch()
        model = LanguageModel(tiny())
        load_reference_weights(model)
        layer_types = ["DeepseekV41Cache"] * len(model.layers)
    elif kind == "dory2":
        from test_dory2_patch import small_config

        from omlx.patches.dory2 import dory2_model

        model = dory2_model.Model(dory2_model.ModelArgs.from_dict(small_config()))
        layer_types = [type(cache).__name__ for cache in model.make_cache()]
    else:
        model = _tiny_rotating_model()
        layer_types = ["RotatingKVCache", "KVCache"]
    scheduler = Scheduler(
        model=model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(
            paged_cache_block_size=4,
            prefill_step_size=4,
            chunked_prefill=True,
            gdn_ssd_split_enabled=split,
        ),
    )
    paged = PagedCacheManager(
        block_size=4, max_blocks=128, initial_blocks=128, model_name="tiny"
    )
    ssd = PagedSSDCacheManager(
        cache_dir=tmp_path / "cache",
        max_size_bytes=16 * 1024**2,
        expected_model_name="tiny",
        expected_num_layers=len(layer_types),
        expected_block_size=4,
        expected_layer_cache_types=layer_types,
        gdn_ssd_split_enabled=split,
    )
    boundary = BoundarySnapshotSSDStore(tmp_path / "cache")
    prefix = BlockAwarePrefixCache(
        model=model,
        paged_cache_manager=paged,
        paged_ssd_cache_manager=ssd,
        gdn_ssd_split_enabled=split,
    )
    prefix.set_gdn_checkpoint_loader(boundary.load_file)
    scheduler.paged_cache_manager = paged
    scheduler.paged_ssd_cache_manager = ssd
    scheduler._boundary_snapshot_store = boundary
    scheduler.block_aware_cache = prefix
    # The rig attaches the cache after construction, so add the async writer a
    # configured paged SSD cache would have.
    scheduler._store_cache_executor = ThreadPoolExecutor(max_workers=1)
    scheduler._get_stop_tokens = lambda: set()
    # Non-NAX hosts with 64 GB+ widen Qwen3.5 prefill chunks past these prompts.
    scheduler._qwen35_prefill_floor = 0
    # Fairness gates chunks on wall-clock decode time; a slow host would let the
    # decoding rows finish before the chunked prefill reaches its probe point.
    scheduler._decode_fairness = False
    return model, scheduler, prefix


@pytest.mark.parametrize(
    "kind,finish",
    [
        ("gdn", "cancel"),
        ("gdn", "parser_stop"),
        ("rotating", "cancel"),
        ("deepseek_v41", "parser_stop"),
    ],
)
def test_requeued_request_stores_each_output_token_once(
    mock_tokenizer, tmp_path, kind, finish
):
    from omlx.request import RequestStatus

    model, scheduler, prefix = _chunked_scheduler_rig(mock_tokenizer, tmp_path, kind)
    requests = [
        Request(
            request_id=str(i),
            prompt=list(range(3 + i, 13 + i)),
            sampling_params=SamplingParams(max_tokens=32, temperature=0),
        )
        for i in range(2)
    ]
    request = requests[0]
    original_prompt = list(request.prompt)
    try:
        for row in requests:
            scheduler.add_request(row)
        for _ in range(100):
            scheduler.step()
            if min(row.num_output_tokens for row in requests) >= 3:
                break
        assert scheduler.request_memory_requeue() == 2
        for _ in range(100):
            scheduler.step()
            if request.num_output_tokens >= 14:
                break
        assert request.num_output_tokens == 14
        tokens = original_prompt + request.output_token_ids

        if finish == "cancel":
            scheduler.abort_request(request.request_id, keep_cache=True)
            scheduler.step()
        else:
            request.set_finished(RequestStatus.FINISHED_STOPPED)
            scheduler._cleanup_finished({request.request_id})
        for future in list(scheduler._inflight_store_futures.values()):
            future.result(timeout=30)
        scheduler._drain_pending_async_removes()
        assert request.request_id not in scheduler.requests
        _assert_restored_matches_cold(
            model, scheduler, prefix, tokens + [7, 8], len(tokens)
        )
    finally:
        scheduler.shutdown()
        scheduler.batch_generator = None


def test_memory_requeue_preserves_thinking_budget(mock_tokenizer, tmp_path):
    from omlx.api.thinking import ThinkingBudgetProcessor

    _, scheduler, _ = _chunked_scheduler_rig(mock_tokenizer, tmp_path, "gdn")

    def fixed_logits(tokens, logits):
        result = mx.full(logits.shape, float("-inf"))
        result[..., 7] = 0.0
        return result

    scheduler._build_sampler_and_processors = lambda params, request: (
        lambda logits: mx.argmax(logits, axis=-1),
        [fixed_logits, ThinkingBudgetProcessor([31], 9)],
    )
    requests = [
        Request(
            request_id=str(i),
            prompt=list(range(3 + i, 13 + i)),
            sampling_params=SamplingParams(max_tokens=24, temperature=0),
        )
        for i in range(2)
    ]
    streamed = {request.request_id: [] for request in requests}

    def step():
        for output in scheduler.step().outputs:
            streamed[output.request_id].extend(output.new_token_ids)

    try:
        for request in requests:
            scheduler.add_request(request)
        for _ in range(100):
            step()
            if min(request.num_output_tokens for request in requests) >= 5:
                break
        assert scheduler.request_memory_requeue() == 2
        for _ in range(200):
            step()
            if all(request.is_finished() for request in requests):
                break
        for request in requests:
            assert request.memory_requeues == 1
            assert streamed[request.request_id] == [7] * 8 + [31] + [7] * 15
            assert request.output_token_ids == streamed[request.request_id]
    finally:
        scheduler.shutdown()
        scheduler.batch_generator = None


@pytest.mark.parametrize("kind", ["gdn", "rotating"])
def test_memory_requeue_resumes_decode_from_stored_prefix(
    mock_tokenizer, tmp_path, kind
):
    """A memory requeue stores two decoding rows and a chunked prefill, resumes
    them from the paged SSD cache, and streams every token once with the
    original usage."""
    model, scheduler, prefix = _chunked_scheduler_rig(mock_tokenizer, tmp_path, kind)

    prompts = {
        "a": list(range(3, 13)),
        "b": list(range(4, 12)),
        "c": [5 + i % 20 for i in range(30)],
    }
    requests = {
        rid: Request(
            request_id=rid,
            prompt=list(tokens),
            sampling_params=SamplingParams(max_tokens=12, temperature=0),
        )
        for rid, tokens in prompts.items()
    }
    streamed = {rid: [] for rid in requests}
    finals = {}

    def step():
        for output in scheduler.step().outputs:
            streamed[output.request_id].extend(output.new_token_ids)
            if output.finished:
                finals[output.request_id] = output

    try:
        for rid in ("a", "b"):
            scheduler.add_request(requests[rid])
        for _ in range(100):
            step()
            if all(len(requests[rid].output_token_ids) >= 5 for rid in ("a", "b")):
                break
        scheduler.add_request(requests["c"])
        for _ in range(100):
            step()
            state = scheduler._prefill_states.get("c")
            if state is not None and _cache_base_sizes(state.cache) >= 8:
                break
        prefilled = _cache_base_sizes(scheduler._prefill_states["c"].cache)
        sent = {rid: len(r.output_token_ids) for rid, r in requests.items()}
        assert sent["c"] == 0

        assert scheduler.request_memory_requeue() == 3
        step()
        for rid, request in requests.items():
            assert request.memory_requeues == 1
            assert request.requeued_output_tokens == sent[rid]
            assert len(request.prompt_token_ids) == len(prompts[rid]) + sent[rid]
            resumed = request.prompt_token_ids
            # A decoding row keeps every full block but its last token; a
            # prefill keeps every block it finished.
            stored = (len(resumed) - 1) // 4 * 4 if sent[rid] else prefilled // 4 * 4
            _assert_restored_matches_cold(model, scheduler, prefix, resumed, stored)

        for _ in range(200):
            step()
            if len(finals) == len(requests):
                break
        for rid, request in requests.items():
            assert streamed[rid] == request.output_token_ids
            assert len(streamed[rid]) == 12
            assert finals[rid].prompt_tokens == len(prompts[rid])
            assert finals[rid].completion_tokens == 12
            assert finals[rid].cached_tokens == 0
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("kind", ["gdn", "rotating"])
def test_memory_requeue_stops_the_store_of_an_aborted_request(
    mock_tokenizer, tmp_path, kind, monkeypatch
):
    model, scheduler, prefix = _chunked_scheduler_rig(mock_tokenizer, tmp_path, kind)
    requests = {
        rid: Request(
            request_id=rid,
            prompt=list(range(start, start + 20)),
            sampling_params=SamplingParams(max_tokens=12, temperature=0),
        )
        for rid, start in (("a", 3), ("b", 4))
    }
    real_store = BlockAwarePrefixCache.store_cache
    checks = []

    def store(self, store_id, *args, should_stop=None, **kwargs):
        if should_stop is None:
            return real_store(self, store_id, *args, **kwargs)

        def stop():
            if store_id.startswith("a#"):
                checks.append(store_id)
                if len(checks) == 3:
                    scheduler.abort_request("a")
            return should_stop()

        return real_store(self, store_id, *args, should_stop=stop, **kwargs)

    monkeypatch.setattr(BlockAwarePrefixCache, "store_cache", store)
    try:
        for request in requests.values():
            scheduler.add_request(request)
        for _ in range(100):
            scheduler.step()
            if all(len(r.output_token_ids) >= 5 for r in requests.values()):
                break
        assert scheduler.request_memory_requeue() == 2
        scheduler.step()
        a = requests["a"].prompt_token_ids
        b = requests["b"].prompt_token_ids
        _assert_restored_matches_cold(model, scheduler, prefix, a, 8)
        _assert_restored_matches_cold(
            model, scheduler, prefix, b, (len(b) - 1) // 4 * 4
        )
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("kind", ["gdn", "rotating"])
def test_client_cancel_keeps_computed_prefix(mock_tokenizer, tmp_path, kind):
    """A client cancel stores a decoding row's prompt and a chunked prefill's
    progress for a resend; a cancel under memory pressure stores nothing."""
    model, scheduler, prefix = _chunked_scheduler_rig(mock_tokenizer, tmp_path, kind)
    prompts = {
        "decode": list(range(3, 13)),
        "pressure": list(range(14, 24)),
        "prefill": [5 + i % 9 for i in range(30)],
    }
    requests = {
        rid: Request(
            request_id=rid,
            prompt=list(tokens),
            sampling_params=SamplingParams(max_tokens=50, temperature=0),
        )
        for rid, tokens in prompts.items()
    }
    try:
        for rid in ("decode", "pressure"):
            scheduler.add_request(requests[rid])
        for _ in range(100):
            scheduler.step()
            if all(
                len(requests[r].output_token_ids) >= 3 for r in ("decode", "pressure")
            ):
                break
        scheduler.add_request(requests["prefill"])
        for _ in range(100):
            scheduler.step()
            state = scheduler._prefill_states.get("prefill")
            if state is not None and _cache_base_sizes(state.cache) >= 8:
                break
        prefilled = _cache_base_sizes(scheduler._prefill_states["prefill"].cache)

        scheduler.abort_request("decode", keep_cache=True)
        scheduler.abort_request("prefill", keep_cache=True)
        scheduler.step()
        scheduler._admission_paused = True
        scheduler.abort_request("pressure", keep_cache=True)
        scheduler.step()
        for future in list(scheduler._inflight_store_futures.values()):
            future.result(timeout=30)
        scheduler._drain_pending_async_removes()
        assert not scheduler.requests

        table, _ = prefix.fetch_cache("probe-decode", prompts["decode"])
        assert table is not None and table.num_tokens >= 8
        prefix.release_cache("probe-decode")
        _assert_restored_matches_cold(
            model, scheduler, prefix, prompts["decode"], table.num_tokens
        )
        _assert_restored_matches_cold(
            model, scheduler, prefix, prompts["prefill"], prefilled // 4 * 4
        )
        table, _ = prefix.fetch_cache("probe-pressure", prompts["pressure"])
        assert table is None or table.num_tokens == 0
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize(
    "kind,turboquant",
    [("gdn", False), ("rotating", False), ("dory2", False), ("gdn", True)],
)
def test_client_cancel_keeps_external_prefill_progress(
    mock_tokenizer, tmp_path, kind, turboquant
):
    """A cancel that lands inside the external prefill loop stores the blocks
    that loop finished, so a resend restores them. Under TurboQuant they are
    stored in the quantized decode layout."""
    model, scheduler, prefix = _chunked_scheduler_rig(mock_tokenizer, tmp_path, kind)
    scheduler.config.chunked_prefill = False
    if turboquant:
        apply_turboquant_attention_patch()
        scheduler._turboquant_kv_bits = 4.0
        assert scheduler.refresh_ssd_layer_signature() == [
            "ArraysCache",
            "TurboQuantKVCache",
        ]
    prompt = [5 + i % 9 for i in range(30)]
    scheduler.add_request(
        Request(
            request_id="external",
            prompt=list(prompt),
            sampling_params=SamplingParams(max_tokens=8, temperature=0),
        )
    )
    check_aborts = scheduler._check_pending_aborts_for_uids
    chunks = []

    def cancel_after_two_chunks(uids):
        chunks.append(len(uids))
        if len(chunks) == 2:
            scheduler.abort_request("external", keep_cache=True)
        return check_aborts(uids)

    scheduler._check_pending_aborts_for_uids = cancel_after_two_chunks
    try:
        for _ in range(10):
            scheduler.step()
            if "external" not in scheduler.requests:
                break
        for future in list(scheduler._inflight_store_futures.values()):
            future.result(timeout=30)
        scheduler._drain_pending_async_removes()
        assert len(chunks) == 2
        assert not scheduler.requests

        table, _ = prefix.fetch_cache("probe-external", prompt)
        assert table is not None and table.num_tokens >= 4
        prefix.release_cache("probe-external")
        _assert_restored_matches_cold(
            model, scheduler, prefix, prompt, table.num_tokens
        )
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("bypass", [False, True])
def test_cold_ssd_prefix_is_read_before_its_request_is_admitted(
    mock_tokenizer, tmp_path, monkeypatch, bypass
):
    model, scheduler, prefix = _chunked_scheduler_rig(mock_tokenizer, tmp_path, "gdn")
    monkeypatch.setattr(Scheduler, "_SSD_PREFETCH_MIN_BYTES", 1)
    release = threading.Event()
    warm_files = PagedSSDCacheManager.warm_files

    def held_warm_files(files, stop, skip_superseded_recurrent):
        assert release.wait(30)
        return warm_files(files, stop, skip_superseded_recurrent)

    monkeypatch.setattr(
        PagedSSDCacheManager, "warm_files", staticmethod(held_warm_files)
    )
    document = list(range(3, 16))
    try:
        _run_through_scheduler(scheduler, document, len(document) - 1, "store")
        assert scheduler.paged_ssd_cache_manager.wait_for_pending_writes(10)
        scheduler._kept_turn_cache = None
        cached = Request(
            request_id="cached",
            prompt=document[:12] + [30, 31],
            sampling_params=SamplingParams(max_tokens=2, temperature=0),
        )
        other = Request(
            request_id="other",
            prompt=cached.prompt if bypass else [40, 41, 42, 43, 44],
            sampling_params=SamplingParams(max_tokens=2, temperature=0),
            bypass_prefix_cache=bypass,
        )
        scheduler.add_request(cached)
        scheduler.add_request(other)
        for _ in range(50):
            scheduler.step()
            if other.is_finished():
                break
        assert other.num_output_tokens == 2
        assert other.cached_tokens == 0
        assert [request.request_id for request in scheduler.waiting] == ["cached"]

        release.set()
        scheduler._ssd_prefetches["cached"].future.result(timeout=30)
        for _ in range(50):
            scheduler.step()
            if cached.is_finished():
                break
        assert cached.cached_tokens == 12
        assert cached.num_output_tokens == 2
    finally:
        release.set()
        scheduler.shutdown()


def test_waiter_restores_prefix_published_by_live_prefill(mock_tokenizer, tmp_path):
    model, scheduler, prefix = _chunked_scheduler_rig(
        mock_tokenizer, tmp_path, "gdn", split=True
    )
    prompt = list(range(3, 13))
    producer, waiter = (
        Request(
            request_id=rid,
            prompt=list(prompt),
            sampling_params=SamplingParams(max_tokens=2, temperature=0),
        )
        for rid in ("producer", "waiter")
    )
    try:
        scheduler.add_request(producer)
        scheduler.add_request(waiter)
        producer.generation_prompt_start = 8
        producer.system_prefix_end = 6
        for _ in range(50):
            scheduler.step()
            if waiter.request_id in scheduler._prefix_cache_prepared:
                break
        assert waiter.cached_tokens == 8
        assert producer.request_id in scheduler.running
        _assert_restored_matches_cold(model, scheduler, prefix, prompt, 8)

        for _ in range(50):
            scheduler.step()
            if not scheduler.requests:
                break
        for future in list(scheduler._inflight_store_futures.values()):
            future.result(timeout=30)
        scheduler._drain_pending_async_removes()
        _assert_restored_matches_cold(
            model, scheduler, prefix, prompt[:6] + [30, 31, 29], 6
        )
    finally:
        scheduler.shutdown()


def _admit_live_prefix_request(scheduler, rid, tokens, **options):
    request = Request(
        request_id=rid,
        prompt=tokens,
        sampling_params=SamplingParams(max_tokens=8),
        **options,
    )
    scheduler.add_request(request)
    scheduler._schedule_waiting()
    return request.cached_tokens


def test_live_prefix_extends_after_partial_store(mock_tokenizer, tmp_path):
    _, scheduler, _ = _chunked_scheduler_rig(
        mock_tokenizer, tmp_path, "gdn", split=True
    )
    scheduler.config.chunked_prefill = False
    pool = scheduler.paged_cache_manager
    prompt = list(range(3, 13))
    try:
        _admit_live_prefix_request(scheduler, "producer", prompt)
        held = pool.get_new_blocks(pool.free_blocks - 1)
        first = _admit_live_prefix_request(
            scheduler, "first", prompt, skip_cache_store=True
        )
        assert first == 4
        for block in held:
            pool.free_block(block.block_id)
        assert _admit_live_prefix_request(scheduler, "second", prompt) == 8
    finally:
        scheduler.shutdown()


def test_ready_prefix_used_during_turboquant_prefill(mock_tokenizer, tmp_path):
    _, scheduler, _ = _chunked_scheduler_rig(mock_tokenizer, tmp_path, "gdn")
    apply_turboquant_attention_patch()
    scheduler._turboquant_kv_bits = 4.0
    scheduler.refresh_ssd_layer_signature()
    common = list(range(3, 15))
    try:
        _admit_live_prefix_request(scheduler, "long", common + [5] * 56)
        _admit_live_prefix_request(scheduler, "ready", common[:8] + [22])
        scheduler._advance_chunked_prefills([], [])
        assert _admit_live_prefix_request(scheduler, "waiter", common + [25]) == 8
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("packable", [False, True])
def test_request_does_not_wait_for_a_prefix_queued_behind_a_long_prompt(
    mock_tokenizer, tmp_path, monkeypatch, packable
):
    _, scheduler, _ = _chunked_scheduler_rig(
        mock_tokenizer, tmp_path, "gdn", split=True
    )
    monkeypatch.setattr(Scheduler, "_packed_prefill_ready", lambda self: packable)
    monkeypatch.setattr(Scheduler, "_packing_fits_contended_cap", lambda self: False)
    scheduler._packed_min_row_tokens = 1
    common = [3 + i % 11 for i in range(40)]
    prompts = {
        "long": [15 + i % 13 for i in range(100)],
        "producer": common + [4 + i % 23 for i in range(120)],
        "waiter": common + list(range(20, 28)),
    }
    started = []
    try:
        for rid, prompt in prompts.items():
            if rid == "waiter":
                scheduler.step()
            scheduler.add_request(
                Request(
                    request_id=rid,
                    prompt=prompt,
                    sampling_params=SamplingParams(max_tokens=200, temperature=0),
                )
            )
        for _ in range(200):
            started += scheduler.step().scheduled_request_ids
            if len(started) == len(prompts):
                break
        assert started == ["waiter", "long", "producer"]
    finally:
        scheduler.shutdown()


def test_burst_waits_for_a_prefix_it_would_run_after_anyway(mock_tokenizer, tmp_path):
    _, scheduler, _ = _chunked_scheduler_rig(
        mock_tokenizer, tmp_path, "gdn", split=True
    )
    scheduler._packed_prefill_disabled = "test"
    common = [3 + i % 11 for i in range(40)]
    try:
        for index, prompt in enumerate(
            ([15] * 60, [16] * 60, common + [17] * 20, common + [18] * 20)
        ):
            request = Request(
                request_id=str(index),
                prompt=prompt,
                sampling_params=SamplingParams(max_tokens=8),
            )
            scheduler.add_request(request)
        for _ in range(80):
            scheduler.step()
        assert request.cached_tokens == len(common)
    finally:
        scheduler.shutdown()


def test_skip_cache_store_writes_no_boundary_snapshots(mock_tokenizer, tmp_path):
    _, scheduler, _ = _chunked_scheduler_rig(mock_tokenizer, tmp_path, "rotating")
    request = Request(
        request_id="no-store",
        prompt=list(range(3, 10)),
        sampling_params=SamplingParams(max_tokens=3, temperature=0),
        skip_cache_store=True,
    )
    try:
        scheduler.add_request(request)
        for _ in range(50):
            scheduler.step()
            if request.request_id not in scheduler.requests:
                break
        assert request.num_output_tokens == 3
        assert scheduler._boundary_snapshot_diagnostics.snapshot()["captures"] == 0
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize(
    "persists,offset,expected",
    [
        (True, 6, True),
        (True, 5, True),
        (True, 7, False),
        (True, 3, False),
        (False, 6, False),
    ],
)
def test_completion_tail_captures_off_grid_end_past_generation_prompt(
    mock_model, mock_tokenizer, persists, offset, expected
):
    """A cacheable reply that outruns the generation prompt gets a tail snapshot.

    The snapshot sits at the cache's own offset: the emitted end when the cache
    kept up, one token behind when speculative decode did not, and nothing when
    the cache is ahead of the emitted sequence or the template drops the prompt.
    """
    scheduler = Scheduler(
        model=mock_model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4),
    )
    scheduler._boundary_snapshot_required = True
    scheduler._on_prefill_boundary_snapshot = MagicMock()
    request = Request(
        request_id="finished-tail",
        prompt=[3, 4, 5, 6],
        sampling_params=SamplingParams(max_tokens=4),
    )
    request.prompt_token_ids = [3, 4, 5, 6]
    request.num_prompt_tokens = 4
    request.output_token_ids = [7, 8]
    request.generation_prompt_start = 3
    request.generation_prompt_persists = persists
    cache = [
        SimpleNamespace(caches=[SimpleNamespace(offset=offset), SimpleNamespace()])
    ]

    scheduler._capture_finished_boundary_snapshot(request, cache)

    assert scheduler._on_prefill_boundary_snapshot.called is expected
    if expected:
        args = scheduler._on_prefill_boundary_snapshot.call_args.args
        kwargs = scheduler._on_prefill_boundary_snapshot.call_args.kwargs
        assert args[2] == offset
        assert kwargs["source"] == "completion_tail"
    scheduler.shutdown()


def test_completion_tail_reuses_reply_and_keeps_generation_prompt_tail(
    mock_tokenizer, tmp_path
):
    """A persisted generation prompt stores the reply tail and the prompt tail.

    The next turn resumes at the whole prompt plus the reply; a turn that drops
    the reply's reasoning still resumes at the generation-prompt tail instead of
    the block grid.
    """
    model, scheduler, prefix = _chunked_scheduler_rig(
        mock_tokenizer, tmp_path, "deepseek_v41"
    )
    try:
        prompt = list(range(3, 13))
        request = _run_through_scheduler(scheduler, prompt, 7, "turn-1", persists=True)
        stored = prompt + request.output_token_ids
        assert len(stored) == 11
        _assert_restored_matches_cold(model, scheduler, prefix, stored + [1, 2, 5], 11)
        _assert_restored_matches_cold(
            model, scheduler, prefix, prompt[:7] + [9, 9, 9], 7
        )
    finally:
        scheduler.shutdown()
        scheduler.batch_generator = None


def test_parser_stop_completion_tail_uses_live_decode_cache(mock_tokenizer, tmp_path):
    """A parser stop has no terminal response cache; the live row supplies the tail."""
    from omlx.request import RequestStatus

    model, scheduler, prefix = _chunked_scheduler_rig(
        mock_tokenizer, tmp_path, "deepseek_v41"
    )
    try:
        prompt = list(range(3, 13))
        request = Request(
            request_id="parser-stop",
            prompt=list(prompt),
            sampling_params=SamplingParams(max_tokens=8, temperature=0),
        )
        request.generation_prompt_start = 7
        request.generation_prompt_persists = True
        scheduler.add_request(request)
        for _ in range(50):
            scheduler.step()
            if request.num_output_tokens >= 3:
                break
        assert request.num_output_tokens == 3
        request.set_finished(RequestStatus.FINISHED_STOPPED)
        scheduler._cleanup_finished({request.request_id})
        for future in list(scheduler._inflight_store_futures.values()):
            future.result(timeout=30)
        scheduler._drain_pending_async_removes()

        stored = prompt + request.output_token_ids
        assert len(stored) == 13
        _assert_restored_matches_cold(model, scheduler, prefix, stored + [1, 2, 5], 13)
        _assert_restored_matches_cold(
            model, scheduler, prefix, prompt[:7] + [9, 9, 9], 7
        )
    finally:
        scheduler.shutdown()
        scheduler.batch_generator = None


def test_parser_stop_keeps_late_terminal_response_cache(mock_model, mock_tokenizer):
    """A generator stop behind a parser stop still hands over its terminal cache."""
    scheduler = Scheduler(
        model=mock_model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4),
    )
    request = Request(
        request_id="late",
        prompt=[3, 4, 5],
        sampling_params=SamplingParams(max_tokens=8),
    )
    request.prompt_token_ids = [3, 4, 5]
    request.num_prompt_tokens = 3
    request.output_token_ids = [6]
    request.num_computed_tokens = 4
    scheduler.running["late"] = request
    scheduler.uid_to_request_id = {7: "late"}
    scheduler.request_id_to_uid = {"late": 7}
    scheduler._get_stop_tokens = lambda: set()
    late_cache = [SimpleNamespace()]
    responses = [
        SimpleNamespace(
            uid=7, token=7, finish_reason="stop", logprobs=None, prompt_cache=None
        ),
        SimpleNamespace(
            uid=7, token=1, finish_reason="stop", logprobs=None, prompt_cache=late_cache
        ),
    ]

    _, finished = scheduler._process_batch_responses(responses)

    assert finished == {"late"}
    assert request._late_prompt_cache is late_cache
    scheduler.shutdown()


@pytest.mark.parametrize("output_tokens", [1, 128])
def test_completion_tail_keeps_prompt_tail_after_decode_crosses_block(
    mock_model, mock_tokenizer, monkeypatch, output_tokens
):
    scheduler = Scheduler(
        model=mock_model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=8192),
    )
    scheduler._boundary_snapshot_required = True
    scheduler._boundary_snapshot_store = None
    prompt = list(range(131071))
    request = Request(
        request_id="completed-long-prompt",
        prompt=prompt,
        sampling_params=SamplingParams(max_tokens=output_tokens),
    )
    request.prompt_token_ids = prompt
    request.num_prompt_tokens = len(prompt)
    request.output_token_ids = list(range(200000, 200000 + output_tokens))
    request.generation_prompt_start = 131069
    request.generation_prompt_persists = True
    scheduler.requests[request.request_id] = request

    def snapshot(token_count):
        return (
            scheduler._PREFILL_SNAPSHOT_MARKER,
            [{"class_name": "ArraysCache", "state": (token_count,)}],
        )

    snapshots = {
        token_count: snapshot(token_count)
        for token_count in [*range(8192, 131073, 8192), 131069]
    }
    scheduler._boundary_cache_snapshots[request.request_id] = snapshots

    def capture(request_id, cache, token_count, **kwargs):
        snapshots[token_count] = snapshot(token_count)

    monkeypatch.setattr(scheduler, "_on_prefill_boundary_snapshot", capture)
    try:
        scheduler._capture_finished_boundary_snapshot(
            request, [SimpleNamespace(offset=131071 + output_tokens)]
        )
        payload = scheduler._get_boundary_store_override(
            request.request_id, prompt + request.output_token_ids
        )
        assert payload is not None
        tokens, _, _, provider = payload
        assert len(tokens) == 131071 + output_tokens
        assert provider.tail_terminal_token_count == (
            131199 if output_tokens == 128 else None
        )
        assert provider.extra_tail_token_count == 131069
        assert provider.extra_tail_provider().tail_terminal_token_count == 131069
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("phase", ["fetch", "store"])
@pytest.mark.parametrize(
    "error, propagates",
    [
        (RuntimeError("Command buffer execution failed: synthetic failure"), True),
        (
            RuntimeError(
                "Command buffer execution failed: "
                "kIOGPUCommandBufferCallbackErrorSubmissionsIgnored"
            ),
            True,
        ),
        (OSError("synthetic disk unavailable"), False),
        (ValueError("synthetic serialization failure"), False),
    ],
)
def test_branch_tail_store_preserves_command_buffer_errors(
    mock_model, mock_tokenizer, phase, error, propagates
):
    scheduler = Scheduler(
        model=mock_model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4),
    )
    prefix = MagicMock()
    prefix.fetch_cache.return_value = (SimpleNamespace(num_tokens=4), [])
    getattr(prefix, "fetch_cache" if phase == "fetch" else "store_cache").side_effect = (
        error
    )
    scheduler.block_aware_cache = prefix
    paged = MagicMock()
    paged.detach_block_table.return_value = SimpleNamespace(block_ids=[3])
    scheduler.paged_cache_manager = paged

    def store():
        scheduler._store_branch_tail(
            "request", list(range(7)), [], None, MagicMock(), None, None, None, True
        )

    try:
        if propagates:
            with pytest.raises(RuntimeError) as raised:
                store()
            assert raised.value is error
        else:
            store()
        paged.detach_block_table.assert_called_once_with("request#tail")
        paged.release_for_eviction.assert_called_once_with([3])
        prefix.clear_request_entry.assert_called_once_with("request#tail")
    finally:
        scheduler.block_aware_cache = None
        scheduler.paged_cache_manager = None
        scheduler.shutdown()


@pytest.mark.parametrize("prompt_length, marker", [(7, 5), (8, 6)])
def test_settled_native_cache_keeps_shorter_tail_for_exact_prompt(
    mock_tokenizer, tmp_path, prompt_length, marker
):
    model, scheduler, prefix = _chunked_scheduler_rig(
        mock_tokenizer, tmp_path, "deepseek_v41"
    )
    prompt = list(range(3, 3 + prompt_length))
    try:
        _run_through_scheduler(scheduler, prompt, marker, "cold", persists=True)
        assert not scheduler._inflight_store_futures
        repeat = Request("repeat", list(prompt), SamplingParams(max_tokens=1))
        scheduler.add_request(repeat)
        scheduler._prepare_prefix_cache_for_request(repeat)
        assert repeat.cached_tokens == marker
        assert repeat.remaining_tokens == prompt[marker:]
        with mx.stream(scheduler._stream):
            cold_cache = make_prompt_cache(model)
            cold = model(mx.array([prompt]), cache=cold_cache)[:, -1]
            warm = model(
                mx.array([repeat.remaining_tokens]), cache=repeat.prompt_cache
            )[:, -1]
            mx.eval(cold, warm)
        assert mx.allclose(warm, cold, atol=1e-4)
    finally:
        scheduler.shutdown()
        scheduler.batch_generator = None
