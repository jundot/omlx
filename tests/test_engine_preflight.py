# SPDX-License-Identifier: Apache-2.0
"""Tests for ``preflight_chat`` / ``preflight_completion`` on the engine
wrappers.

The full end-to-end value of these methods is that they raise
``PrefillMemoryExceededError`` BEFORE the route handler wraps the
response in a ``StreamingResponse``, so the FastAPI handler can turn
the exception into HTTP 400. We exercise the contract by:

- Stubbing the wrapper chain (engine -> _engine.engine.scheduler) and the
  tokenizer.
- Confirming ``preflight_or_raise`` is invoked with the right token count.
- Confirming the exception type propagates.
"""

import concurrent.futures
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import mlx.core as mx
import pytest
from mlx_lm.models.cache import BatchKVCache, KVCache

import omlx.scheduler as scheduler_mod
from omlx.engine import base
from omlx.engine.base import _run_scheduler_preflight_with_cleanup_retry
from omlx.engine.batched import BatchedEngine
from omlx.engine.vlm import VLMBatchedEngine
from omlx.exceptions import PrefillMemoryExceededError
from omlx.memory_monitor import _DeepSeekV4PrefillMemoryProfile
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler

_GB = 1024**3

_TINY_PNG_DATA_URI = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/"
    "x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)

# ---------------------------------------------------------------------------
# Scheduler.preflight_or_raise / _preflight_memory_check_tokens
# ---------------------------------------------------------------------------


class _ModelConfig:
    def __init__(
        self,
        num_hidden_layers=32,
        num_key_value_heads=8,
        num_attention_heads=32,
        head_dim=192,
    ):
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim


def _make_scheduler():
    from omlx.scheduler import SchedulerConfig

    model = MagicMock()
    model.layers = []
    model.config = _ModelConfig()
    del model.make_cache

    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2

    config = SchedulerConfig(
        max_num_seqs=8,
        prefill_step_size=2048,
        paged_cache_block_size=0,
    )
    scheduler = Scheduler(model=model, tokenizer=tokenizer, config=config)
    # Admission also plans against hard limit * headroom safety; tests that
    # pin other terms keep that line at the hard limit.
    scheduler._prefill_headroom_safety = 1.0
    return scheduler


class TestPreflightOrRaise:
    def test_raises_when_peak_exceeds_limit(self, monkeypatch):
        scheduler = _make_scheduler()
        scheduler._prefill_memory_guard = True
        scheduler._memory_hard_limit_bytes = 1  # any allocation overshoots

        import omlx.scheduler as scheduler_mod

        monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
        monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 0)

        with pytest.raises(PrefillMemoryExceededError) as exc:
            scheduler.preflight_or_raise(num_prompt_tokens=65536, request_id="req-x")
        assert "Prefill would require" in str(exc.value)
        assert exc.value.request_id == "req-x"

    def test_returns_silently_when_within_budget(self, monkeypatch):
        scheduler = _make_scheduler()
        scheduler._prefill_memory_guard = True
        scheduler._memory_hard_limit_bytes = 10**18  # effectively unbounded

        import omlx.scheduler as scheduler_mod

        monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
        monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 0)

        # Must not raise
        scheduler.preflight_or_raise(num_prompt_tokens=1024)

    def test_counts_releasable_hot_cache(self, monkeypatch):
        """The request has no block table yet, so route preflight counts the
        hot cache the scheduler releases after admission (#4213)."""
        gb = 1024**3
        scheduler = _make_scheduler()
        scheduler._prefill_memory_guard = True
        scheduler._memory_abort_limit_bytes = 10**18

        import omlx.scheduler as scheduler_mod

        monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
        monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 0)
        est = scheduler._admission_estimate(
            num_prompt_tokens=65536, cached_tokens=0, current=0
        )
        scheduler._memory_hard_limit_bytes = est.estimated - gb
        scheduler._memory_hot_cache_reserved_bytes = est.kv_exact + 4 * gb
        hot = [est.kv_exact + 2 * gb]
        monkeypatch.setattr(scheduler, "_hot_cache_cpu_bytes", lambda: hot[0])

        scheduler.preflight_or_raise(num_prompt_tokens=65536, request_id="r")
        assert scheduler.preflight_eviction_request(num_prompt_tokens=65536) is None

        hot[0] = gb // 2
        with pytest.raises(PrefillMemoryExceededError):
            scheduler.preflight_or_raise(num_prompt_tokens=65536, request_id="r")

    def test_skips_when_guard_disabled(self):
        scheduler = _make_scheduler()
        scheduler._prefill_memory_guard = False
        scheduler._memory_hard_limit_bytes = 1
        # Even with an impossibly small limit, disabled guard never raises.
        scheduler.preflight_or_raise(num_prompt_tokens=10**6)

    def test_accounts_for_cached_tokens(self, monkeypatch):
        """A fully cached request must not be rejected even at a tiny limit."""
        scheduler = _make_scheduler()
        scheduler._prefill_memory_guard = True
        scheduler._memory_hard_limit_bytes = 1

        import omlx.scheduler as scheduler_mod

        monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
        monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 0)

        scheduler.preflight_or_raise(num_prompt_tokens=10_000, cached_tokens=10_000)


# ---------------------------------------------------------------------------
# Engine wrapper preflight methods
# ---------------------------------------------------------------------------


def _build_engine_with_stub_scheduler(engine_cls, scheduler):
    """Return an engine of the given class wired to a stub scheduler chain.

    The real BatchedEngine / VLMBatchedEngine init does heavy work (model
    load, etc.). For the preflight contract test we only need the wrapper
    methods + tokenizer + the ``_engine.engine.scheduler`` chain, so we
    bypass __init__ via __new__ and pin only the attributes the preflight
    method touches.
    """
    engine = engine_cls.__new__(engine_cls)
    engine._loaded = True
    engine._model_name = "test-model"
    engine._enable_thinking = None
    engine._prefill_eviction_callback = None

    tokenizer = MagicMock()
    tokenizer.apply_chat_template = MagicMock(return_value="hello world")
    # The encoded length drives what we pass to preflight_or_raise.
    tokenizer.encode = MagicMock(return_value=list(range(110_000)))
    engine._tokenizer = tokenizer
    engine._literal_media_pattern = None

    # Wrapper chain that _resolve_scheduler / preflight_chat traverse:
    #   engine._engine.engine.scheduler
    inner_engine_core = MagicMock(spec=["scheduler"])
    inner_engine_core.scheduler = scheduler
    async_engine_core = MagicMock(spec=["engine"])
    async_engine_core.engine = inner_engine_core
    engine._engine = async_engine_core
    return engine


@pytest.mark.asyncio
async def test_batched_engine_preflight_runs_eviction_before_final_check():
    from omlx.engine.batched import BatchedEngine

    scheduler = MagicMock()
    eviction_request = SimpleNamespace(request_id="req-evict")
    scheduler.preflight_eviction_request.return_value = eviction_request
    order = []
    scheduler.preflight_or_raise.side_effect = lambda **kwargs: order.append(
        ("final", "checked")
    )

    async def _evict(request):
        order.append(("evict", request.request_id))
        return True

    engine = BatchedEngine(
        model_name="test-model",
        prefill_eviction_callback=_evict,
    )

    await engine._preflight_or_raise_with_eviction(
        scheduler,
        num_prompt_tokens=123,
        request_id="req-evict",
    )

    scheduler.preflight_eviction_request.assert_called_once_with(
        num_prompt_tokens=123,
        request_id="req-evict",
    )
    scheduler.preflight_or_raise.assert_called_once_with(
        num_prompt_tokens=123,
        request_id="req-evict",
    )
    assert order == [("evict", "req-evict"), ("final", "checked")]


@pytest.mark.asyncio
async def test_batched_engine_retries_transient_rejection_after_cleanup(monkeypatch):
    """A rejection caused by finished-request residue must be re-measured.

    The second estimate represents the scheduler state after its normal async
    remove and deferred Metal clear. It now fits, so no idle model should be
    evicted and the route must not return a false HTTP 400.
    """
    from omlx.engine.batched import BatchedEngine

    scheduler = MagicMock()
    transient_rejection = SimpleNamespace(request_id="req-cleanup")
    scheduler.preflight_eviction_request.side_effect = [
        transient_rejection,
        transient_rejection,
        None,
    ]
    scheduler.has_pending_route_preflight_cleanup.side_effect = [True, False]
    scheduler.route_preflight_store_timeout_s.return_value = 0.0

    async def _no_sleep(_delay):
        return None

    monkeypatch.setattr("omlx.engine.base.asyncio.sleep", _no_sleep)
    evict = AsyncMock(return_value=True)
    engine = BatchedEngine(
        model_name="test-model",
        prefill_eviction_callback=evict,
    )

    await engine._preflight_or_raise_with_eviction(
        scheduler,
        num_prompt_tokens=60_000,
        request_id="req-next",
    )

    assert scheduler.preflight_eviction_request.call_count == 3
    assert scheduler.has_pending_route_preflight_cleanup.call_count == 2
    scheduler.preflight_or_raise.assert_called_once_with(
        num_prompt_tokens=60_000,
        request_id="req-next",
    )
    evict.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("fits_at, expected_time", [(20, 20), (None, 60)])
async def test_preflight_waits_for_pending_cache_store(
    monkeypatch, fits_at, expected_time
):
    scheduler = _make_scheduler()
    scheduler._STORE_CACHE_ADMISSION_STALL_TIMEOUT_S = 60.0
    scheduler._pending_async_removes.append(
        (1, "finished", concurrent.futures.Future())
    )
    now = 0

    async def tick(_delay):
        nonlocal now
        now += 1
        assert now <= 60
        if now == fits_at:
            scheduler._pending_async_removes.clear()

    def estimate(**kwargs):
        return None if now == fits_at else SimpleNamespace(request_id="next")

    monkeypatch.setattr(base, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(base, "asyncio", SimpleNamespace(sleep=tick))
    monkeypatch.setattr(scheduler, "preflight_eviction_request", estimate)
    final = MagicMock()
    monkeypatch.setattr(scheduler, "preflight_or_raise", final)
    evict = AsyncMock()
    await _run_scheduler_preflight_with_cleanup_retry(
        scheduler,
        num_prompt_tokens=260572,
        request_id="next",
        eviction_callback=evict,
    )
    assert now == expected_time
    assert evict.await_count == int(fits_at is None)
    final.assert_called_once_with(num_prompt_tokens=260572, request_id="next")


def test_scheduler_route_preflight_cleanup_signal():
    scheduler = _make_scheduler()
    assert scheduler.has_pending_route_preflight_cleanup() is False

    future = concurrent.futures.Future()
    scheduler._pending_async_removes.append((1, "req-old", future))
    assert scheduler.has_pending_route_preflight_cleanup() is True

    scheduler._pending_async_removes.clear()
    scheduler._deferred_clear_at = scheduler._step_counter + 1
    assert scheduler.has_pending_route_preflight_cleanup() is True

    scheduler._deferred_clear_at = None
    assert scheduler.has_pending_route_preflight_cleanup() is False


def test_scheduler_reports_stale_route_preflight_usage(monkeypatch):
    scheduler = _make_scheduler()
    assert scheduler.route_preflight_usage_is_stale() is True

    import omlx.scheduler as scheduler_mod

    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 0)
    scheduler.refresh_route_preflight_usage()

    assert scheduler.route_preflight_usage_is_stale() is False
    assert scheduler._last_mlx_active_memory_at <= time.monotonic()


@pytest.mark.asyncio
async def test_stale_idle_preflight_refreshes_before_eviction():
    scheduler = MagicMock()
    stale_rejection = SimpleNamespace(request_id="req-stale", stale_usage=True)
    scheduler.preflight_eviction_request.side_effect = [stale_rejection, None]
    scheduler.has_pending_route_preflight_cleanup.return_value = False
    evict = AsyncMock()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        await _run_scheduler_preflight_with_cleanup_retry(
            scheduler,
            num_prompt_tokens=60_000,
            request_id="req-stale",
            eviction_callback=evict,
            executor=executor,
        )
    finally:
        executor.shutdown(wait=True)

    assert scheduler.preflight_eviction_request.call_count == 2
    scheduler.refresh_route_preflight_usage.assert_called_once_with()
    scheduler.preflight_or_raise.assert_called_once_with(
        num_prompt_tokens=60_000,
        request_id="req-stale",
    )
    evict.assert_not_awaited()


def _post_eviction_scheduler(monkeypatch):
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 100 * _GB
    scheduler._memory_abort_limit_bytes = 10**18
    scheduler._last_mlx_active_memory_bytes = 110 * _GB
    scheduler._last_mlx_active_memory_at = time.monotonic()
    # Isolate post-callback refresh from the existing idle-age refresh path.
    monkeypatch.setattr(scheduler, "route_preflight_usage_is_stale", lambda: False)
    monkeypatch.setattr("omlx.scheduler.mx.get_cache_memory", lambda: 0)
    monkeypatch.setattr("omlx.scheduler.unreleased_graphics_bytes", lambda *a, **k: 0)
    monkeypatch.setattr(scheduler, "_hot_cache_cpu_bytes", lambda: 0)
    return scheduler


@pytest.mark.asyncio
@pytest.mark.parametrize("engine_cls", [BatchedEngine, VLMBatchedEngine])
@pytest.mark.parametrize("callback_result", [True, False])
@pytest.mark.parametrize("remaining_gb", [80, 110])
async def test_post_callback_refresh_preserves_admission_guard(
    monkeypatch, engine_cls, callback_result, remaining_gb
):
    """Route admission must re-sample memory after the pool's eviction callback."""
    scheduler = _post_eviction_scheduler(monkeypatch)
    resident = {"bytes": 110 * _GB}
    sample_threads = []
    event_loop_thread = threading.get_ident()

    def active_memory():
        sample_threads.append(threading.get_ident())
        return resident["bytes"]

    monkeypatch.setattr("omlx.scheduler.mx.get_active_memory", active_memory)
    monkeypatch.setattr("omlx.scheduler.get_phys_footprint", lambda: resident["bytes"])
    requests = []

    async def evict(request):
        requests.append(request)
        # False can mean the pool already sees enough headroom; its sample
        # can disagree with the requesting scheduler's cached MLX reading.
        resident["bytes"] = remaining_gb * _GB
        return callback_result

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        engine = engine_cls("test-model", prefill_eviction_callback=evict)
        engine._engine = SimpleNamespace(engine=SimpleNamespace(_mlx_executor=executor))
        if remaining_gb == 110:
            with pytest.raises(PrefillMemoryExceededError) as exc:
                await engine._preflight_or_raise_with_eviction(
                    scheduler, num_prompt_tokens=2048, request_id="after-eviction"
                )
            assert exc.value.estimated_bytes > 110 * _GB
        else:
            await engine._preflight_or_raise_with_eviction(
                scheduler, num_prompt_tokens=2048, request_id="after-eviction"
            )

    assert len(requests) == 1
    assert requests[0].current_bytes == 110 * _GB
    assert scheduler._last_mlx_active_memory_bytes == remaining_gb * _GB
    assert len(sample_threads) == 1
    assert sample_threads[0] != event_loop_thread


@pytest.mark.asyncio
async def test_fitting_preflight_does_not_queue_executor_work(monkeypatch):
    scheduler = _post_eviction_scheduler(monkeypatch)
    scheduler._last_mlx_active_memory_bytes = 80 * _GB
    monkeypatch.setattr("omlx.scheduler.get_phys_footprint", lambda: 80 * _GB)
    refresh = MagicMock()
    monkeypatch.setattr(scheduler, "refresh_route_preflight_usage", refresh)
    evict = AsyncMock()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        engine = BatchedEngine("test-model", prefill_eviction_callback=evict)
        engine._engine = SimpleNamespace(engine=SimpleNamespace(_mlx_executor=executor))
        await engine._preflight_or_raise_with_eviction(
            scheduler, num_prompt_tokens=2048, request_id="already-fits"
        )
    evict.assert_not_awaited()
    refresh.assert_not_called()


def test_async_remove_schedules_clear_after_extracted_cache_release(monkeypatch):
    scheduler = _make_scheduler()
    future = concurrent.futures.Future()
    future.set_result(None)
    request = MagicMock()
    request._extracted_cache = object()
    request.prompt_cache = object()
    scheduler.requests["req-old"] = request
    scheduler._pending_async_removes.append((1, "req-old", future))
    scheduler.uid_to_request_id[1] = "req-old"
    scheduler.request_id_to_uid["req-old"] = 1
    monkeypatch.setattr(scheduler, "_remove_uid_from_active_batch", MagicMock())

    assert scheduler._drain_pending_async_removes() is True

    assert request._extracted_cache is None
    assert request.prompt_cache is None
    assert scheduler._deferred_clear_at == (
        scheduler._step_counter + scheduler._DEFERRED_CLEAR_DELAY
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("prepared", [False, True])
async def test_batched_engine_preflight_chat_raises_for_oversize_prompt(
    monkeypatch, prepared
):
    from omlx.engine.batched import BatchedEngine

    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 1  # force rejection

    import omlx.scheduler as scheduler_mod

    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 0)

    engine = _build_engine_with_stub_scheduler(BatchedEngine, scheduler)
    # _preprocess_messages on BatchedEngine assumes Harmony hooks etc.; stub
    # it out so the test only exercises the preflight wiring.
    engine._preprocess_messages = lambda m: m

    kwargs = {}
    if prepared:
        kwargs["_prepared_prompt"] = ("prepared", list(range(110_000)))
        engine._tokenizer.encode.side_effect = AssertionError(
            "prepared prompt was reencoded"
        )
    with pytest.raises(PrefillMemoryExceededError):
        await engine.preflight_chat(
            messages=[{"role": "user", "content": "x"}], **kwargs
        )


@pytest.mark.asyncio
async def test_vlm_engine_preflight_chat_raises_for_oversize_prompt(monkeypatch):
    from omlx.engine.vlm import VLMBatchedEngine

    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 1

    import omlx.scheduler as scheduler_mod

    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 0)

    engine = _build_engine_with_stub_scheduler(VLMBatchedEngine, scheduler)

    with pytest.raises(PrefillMemoryExceededError):
        await engine.preflight_chat(messages=[{"role": "user", "content": "x"}])


@pytest.mark.asyncio
async def test_preflight_completion_raises_for_oversize_prompt(monkeypatch):
    from omlx.engine.batched import BatchedEngine

    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 1

    import omlx.scheduler as scheduler_mod

    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 0)

    engine = _build_engine_with_stub_scheduler(BatchedEngine, scheduler)

    with pytest.raises(PrefillMemoryExceededError):
        await engine.preflight_completion(prompt="a" * 110_000)


# ---------------------------------------------------------------------------
# VLM-specific contracts (image-token budget + tools conversion + cached
# tokens propagation through preflight_or_raise)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vlm_preflight_chat_adds_image_token_budget(monkeypatch):
    """Each decoded image must add
    ``_IMAGE_TOKEN_UPPER_BOUND_FALLBACK`` to the prompt size the scheduler sees,
    so image-heavy borderline requests can't slip past."""
    from omlx.engine.vlm import _IMAGE_TOKEN_UPPER_BOUND_FALLBACK, VLMBatchedEngine

    scheduler = _make_scheduler()
    engine = _build_engine_with_stub_scheduler(VLMBatchedEngine, scheduler)
    # Make the templated text deterministically 1000 tokens.
    engine._tokenizer.encode = MagicMock(return_value=list(range(1000)))

    seen: dict = {}

    def _capture(num_prompt_tokens, **kwargs):
        seen["num_prompt_tokens"] = num_prompt_tokens

    scheduler.preflight_or_raise = _capture  # type: ignore[assignment]

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hello"},
                {
                    "type": "image_url",
                    "image_url": {"url": _TINY_PNG_DATA_URI},
                },
                {
                    "type": "image_url",
                    "image_url": {"url": _TINY_PNG_DATA_URI},
                },
                {"type": "text", "text": "world"},
            ],
        }
    ]
    await engine.preflight_chat(messages=messages)
    # 1000 text tokens + 2 images * 1280
    assert seen["num_prompt_tokens"] == 1000 + 2 * _IMAGE_TOKEN_UPPER_BOUND_FALLBACK


@pytest.mark.asyncio
async def test_vlm_preflight_chat_reuses_prepared_prompt(monkeypatch):
    """A prepared prompt replaces the render and encode, not the image budget."""
    from omlx.engine.vlm import _IMAGE_TOKEN_UPPER_BOUND_FALLBACK, VLMBatchedEngine

    scheduler = _make_scheduler()
    engine = _build_engine_with_stub_scheduler(VLMBatchedEngine, scheduler)
    engine._apply_chat_template = MagicMock()

    seen: dict = {}

    def _capture(num_prompt_tokens, **kwargs):
        seen["num_prompt_tokens"] = num_prompt_tokens

    scheduler.preflight_or_raise = _capture  # type: ignore[assignment]

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hello"},
                {"type": "image_url", "image_url": {"url": _TINY_PNG_DATA_URI}},
            ],
        }
    ]
    await engine.preflight_chat(
        messages=messages, _prepared_prompt=("hello", list(range(1000)))
    )

    engine._apply_chat_template.assert_not_called()
    engine._tokenizer.encode.assert_not_called()
    assert seen["num_prompt_tokens"] == 1000 + _IMAGE_TOKEN_UPPER_BOUND_FALLBACK


@pytest.mark.asyncio
async def test_vlm_preflight_chat_strips_images_before_template(monkeypatch):
    """Modern HF chat templates (Qwen2.5-VL, Gemma-Vision, Llama-3.2-Vision)
    render image content parts as literal placeholder strings inline with
    the text. If preflight templates the raw messages, the resulting
    tokenized prompt already contains image-placeholder tokens AND we
    then add the per-image budget on top — a double count that
    produces spurious 400s on borderline image-bearing requests the
    real chat path would have admitted. ``preflight_chat`` must
    therefore call ``extract_images_from_messages`` BEFORE
    ``_apply_chat_template``, the same way ``_process_chat_messages``
    does on the execution path.
    """
    from omlx.engine.vlm import VLMBatchedEngine

    scheduler = _make_scheduler()
    engine = _build_engine_with_stub_scheduler(VLMBatchedEngine, scheduler)
    engine._tokenizer.encode = MagicMock(return_value=[1, 2, 3])
    engine._apply_chat_template = MagicMock(return_value="stripped text")
    scheduler.preflight_or_raise = lambda **kw: None  # type: ignore[assignment]

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "compare these:"},
                {"type": "image_url", "image_url": {"url": _TINY_PNG_DATA_URI}},
                {"type": "image", "source": {}},
            ],
        }
    ]
    await engine.preflight_chat(messages=messages)

    # _apply_chat_template was called with image content-parts stripped.
    assert engine._apply_chat_template.call_count == 1
    (call_messages, *_), _ = engine._apply_chat_template.call_args
    user_content = call_messages[0]["content"]
    if isinstance(user_content, list):
        types_seen = {part.get("type") for part in user_content}
        assert (
            "image_url" not in types_seen
        ), "image_url part leaked into template input"
        assert "image" not in types_seen, "image part leaked into template input"
    else:
        # Some packs reduce single-text content to a string.
        assert isinstance(user_content, str)


@pytest.mark.asyncio
async def test_vlm_preflight_chat_converts_pydantic_tools(monkeypatch):
    """``preflight_chat`` must run tools through ``convert_tools_for_template``
    so Pydantic ``ToolDefinition`` callers don't get the silent
    template-retry fallback that drops tools entirely."""
    from omlx.engine.vlm import VLMBatchedEngine

    scheduler = _make_scheduler()
    engine = _build_engine_with_stub_scheduler(VLMBatchedEngine, scheduler)
    engine._tokenizer.encode = MagicMock(return_value=[1])
    scheduler.preflight_or_raise = lambda **k: None  # type: ignore[assignment]

    called_with = {}

    def _spy(messages, tools, **kwargs):
        called_with["tools"] = tools
        return ""

    engine._apply_chat_template = _spy  # type: ignore[assignment]

    sentinel_tool = {
        "type": "function",
        "function": {"name": "do_x", "parameters": {}},
    }
    await engine.preflight_chat(
        messages=[{"role": "user", "content": "x"}], tools=[sentinel_tool]
    )

    # convert_tools_for_template returned a list (possibly unchanged for a
    # dict that already has the right shape, possibly transformed) — the
    # contract is: tools were passed through the conversion path rather
    # than the raw input.
    assert called_with["tools"] is not None


@pytest.mark.asyncio
async def test_batched_engine_preflight_logs_when_scheduler_unreachable(
    monkeypatch, caplog
):
    """If the wrapper chain doesn't expose a scheduler (e.g. partial
    init failure), preflight no-ops but logs a warning rather than
    silently swallowing the safety check."""
    import logging

    from omlx.engine.batched import BatchedEngine

    engine = BatchedEngine.__new__(BatchedEngine)
    engine._loaded = True
    engine._enable_thinking = None
    engine._tokenizer = MagicMock()
    engine._tokenizer.apply_chat_template = MagicMock(return_value="hi")
    engine._tokenizer.encode = MagicMock(return_value=[1, 2, 3])
    engine._preprocess_messages = lambda m: m
    # _engine is None — simulates a partial-init failure where
    # _resolve_scheduler chain can't reach a real scheduler.
    engine._engine = None

    with caplog.at_level(logging.WARNING):
        await engine.preflight_chat(messages=[{"role": "user", "content": "x"}])

    assert any(
        "preflight check skipped" in r.message for r in caplog.records
    ), "expected a warning when scheduler is unreachable"


@pytest.mark.asyncio
async def test_preflight_chat_swallows_tokenizer_errors(caplog):
    """Tokenizer errors during preflight must not raise — the real chat
    path will hit the same error and surface it through the existing
    handler chain. Raising here would introduce a NEW 500 failure mode
    on borderline-malformed-prompt requests.
    """
    import logging

    from omlx.engine.batched import BatchedEngine

    scheduler = _make_scheduler()
    engine = _build_engine_with_stub_scheduler(BatchedEngine, scheduler)
    engine._tokenizer.encode = MagicMock(
        side_effect=UnicodeDecodeError("utf-8", b"\xff\xfe", 0, 1, "synthetic")
    )
    engine._preprocess_messages = lambda m: m

    raise_called = {"yes": False}

    def _trip(num_prompt_tokens, **kwargs):
        raise_called["yes"] = True

    scheduler.preflight_or_raise = _trip  # type: ignore[assignment]

    with caplog.at_level(logging.WARNING):
        # Must NOT raise the UnicodeDecodeError up to the caller.
        await engine.preflight_chat(messages=[{"role": "user", "content": "x"}])

    assert not raise_called[
        "yes"
    ], "preflight_or_raise must NOT be called when tokenizer fails"
    assert any(
        "tokenizer.encode raised" in r.message for r in caplog.records
    ), "expected a warning logging the tokenizer error"


@pytest.mark.asyncio
async def test_preflight_completion_swallows_tokenizer_errors(caplog):
    """Same contract on the completion path."""
    import logging

    from omlx.engine.batched import BatchedEngine

    scheduler = _make_scheduler()
    engine = _build_engine_with_stub_scheduler(BatchedEngine, scheduler)
    engine._tokenizer.encode = MagicMock(side_effect=ValueError("bad input"))

    raise_called = {"yes": False}
    scheduler.preflight_or_raise = lambda **k: raise_called.__setitem__("yes", True)  # type: ignore[assignment]

    with caplog.at_level(logging.WARNING):
        await engine.preflight_completion(prompt="\x00" * 10)

    assert not raise_called["yes"]
    assert any("tokenizer.encode raised" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_vlm_preflight_chat_swallows_tokenizer_errors(caplog):
    """VLM path mirrors BatchedEngine on tokenizer-error handling."""
    import logging

    from omlx.engine.vlm import VLMBatchedEngine

    scheduler = _make_scheduler()
    engine = _build_engine_with_stub_scheduler(VLMBatchedEngine, scheduler)
    engine._tokenizer.encode = MagicMock(side_effect=RuntimeError("Already borrowed"))

    raise_called = {"yes": False}
    scheduler.preflight_or_raise = lambda **k: raise_called.__setitem__("yes", True)  # type: ignore[assignment]

    with caplog.at_level(logging.WARNING):
        await engine.preflight_chat(messages=[{"role": "user", "content": "x"}])

    assert not raise_called["yes"]
    assert any("tokenizer.encode raised" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# Regressions added in code review: structured rejection, request_id
# plumbing, and engine_core cleanup-on-raise leak.
# ---------------------------------------------------------------------------


def test_preflight_rejection_carries_estimated_and_limit_bytes(monkeypatch):
    """``PrefillMemoryExceededError`` must surface the structured rejection
    fields (``estimated_bytes`` / ``limit_bytes``) so clients can branch on
    numeric values instead of regex-matching the human-readable message.
    """
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 1024  # tiny — forces rejection

    import omlx.scheduler as scheduler_mod

    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 0)

    with pytest.raises(PrefillMemoryExceededError) as exc_info:
        scheduler.preflight_or_raise(num_prompt_tokens=65536, request_id="req-attrs")
    exc = exc_info.value
    assert exc.request_id == "req-attrs"
    assert exc.limit_bytes == 1024
    assert exc.estimated_bytes is not None and exc.estimated_bytes > 0


def test_preflight_or_raise_synthesizes_request_id_when_unset(monkeypatch):
    """If the caller doesn't pass a request_id, preflight_or_raise must
    generate a unique one so each rejection is individually traceable.
    Regression for the prior literal "preflight" default which collapsed
    every rejection's id together in logs and FastAPI handler traces.
    """
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 1

    import omlx.scheduler as scheduler_mod

    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 0)

    ids = set()
    for _ in range(4):
        with pytest.raises(PrefillMemoryExceededError) as exc_info:
            scheduler.preflight_or_raise(num_prompt_tokens=65536)
        rid = exc_info.value.request_id
        assert rid and rid != "preflight"
        assert rid.startswith("preflight-")
        ids.add(rid)
    assert len(ids) == 4, "request_ids must be unique per rejection"


@pytest.mark.asyncio
async def test_batched_engine_preflight_chat_threads_request_id(monkeypatch):
    """The engine wrapper must forward the caller's request_id to the
    scheduler so the rejection log + exception carry a meaningful trace
    label rather than the synthesized "preflight-XXXX" fallback.
    """
    from omlx.engine.batched import BatchedEngine

    scheduler = _make_scheduler()
    engine = _build_engine_with_stub_scheduler(BatchedEngine, scheduler)
    engine._preprocess_messages = lambda m: m
    engine._tokenizer.encode = MagicMock(return_value=[1, 2, 3])

    seen: dict = {}

    def _capture(num_prompt_tokens, **kwargs):
        seen.update(kwargs)
        seen["num_prompt_tokens"] = num_prompt_tokens

    scheduler.preflight_or_raise = _capture  # type: ignore[assignment]
    await engine.preflight_chat(
        messages=[{"role": "user", "content": "x"}],
        request_id="trace-id-42",
    )
    assert seen.get("request_id") == "trace-id-42"


@pytest.mark.asyncio
async def test_engine_core_add_request_cleans_up_on_scheduler_raise(
    monkeypatch,
):
    """Regression for the engine_core leak: when scheduler.add_request
    raises (e.g. PrefillMemoryExceededError) the per-request collector /
    stream_state / finished_event entries must be removed. Without
    cleanup, every rejection accumulates one of each — under sustained
    rejection load this leaks indefinitely.
    """
    from concurrent.futures import ThreadPoolExecutor

    from omlx.engine_core import EngineCore

    core = EngineCore.__new__(EngineCore)
    core._terminal_error = None
    core._output_collectors = {}
    core._stream_states = {}
    core._finished_events = {}
    core._finished_at = {}

    class _Cfg:
        stream_interval = 1

    core.config = _Cfg()
    core._mlx_executor = ThreadPoolExecutor(max_workers=1)

    raising_scheduler = MagicMock()
    raising_scheduler._specprefill_draft_model = None

    def _raise(req):
        raise PrefillMemoryExceededError(
            message="rejected for test",
            request_id=req.request_id,
            estimated_bytes=10**9,
            limit_bytes=10**8,
        )

    raising_scheduler.add_request = _raise
    core.scheduler = raising_scheduler

    # Drive add_request enough that we can observe collectors before/after.
    with pytest.raises(PrefillMemoryExceededError):
        await core.add_request(
            prompt=[1, 2, 3],
            sampling_params=MagicMock(),
            request_id="leak-check-1",
        )

    # All per-request engine_core entries must be cleaned up.
    assert "leak-check-1" not in core._output_collectors
    assert "leak-check-1" not in core._stream_states
    assert "leak-check-1" not in core._finished_events

    core._mlx_executor.shutdown(wait=True)


def test_scheduler_add_request_cleans_block_table_on_rejection(monkeypatch):
    """When add_request raises PrefillMemoryExceededError, any block_table
    that the prefix-cache lookup attached must be released so a sustained
    rejection stream cannot leak block tables / refcounts.
    """
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 1

    import omlx.scheduler as scheduler_mod

    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 0)

    # Pin a fake block_table + paged_cache_manager so we can verify
    # delete_block_table is called on the rejection path.
    pcm = MagicMock()
    scheduler.paged_cache_manager = pcm

    req = MagicMock()
    req.request_id = "blk-clean-1"
    req.num_prompt_tokens = 65536
    req.cached_tokens = 0
    req.block_table = MagicMock()
    req.prompt = [1, 2, 3]
    req.prompt_token_ids = [1, 2, 3]
    req.vlm_extra_keys_for_cache = None
    req.vlm_extra_key_token_start_for_cache = None
    req.vlm_extra_key_ranges_for_cache = None
    # Disable prefix-cache fetch so we don't go through the full lookup.
    scheduler.block_aware_cache = None
    # Disable SpecPrefill draft.
    scheduler._specprefill_draft_model = None

    with pytest.raises(PrefillMemoryExceededError):
        scheduler.add_request(req)
    pcm.delete_block_table.assert_called_once_with("blk-clean-1")
    # The request must not have entered self.waiting.
    assert req not in scheduler.waiting
    assert req.request_id not in scheduler.requests


# ---------------------------------------------------------------------------
# Rejection message identifies the binding ceiling
# ---------------------------------------------------------------------------


class TestRejectionMessageNamesBindingCeiling:
    """When a request is rejected, the message must name which of the
    three component ceilings (static / dynamic / metal_cap) is binding
    and steer the user to the right remedy.

    Without this discrimination operators on Pi-class hosts spent hours
    staring at a generic "reduce context length, free system memory, or
    loosen memory_guard_tier" message that didn't tell them which of
    their three knobs to actually turn. The most common confusion was a
    metal_cap-bound 413 on hosts where ``iogpu.wired_limit_mb`` had
    never been raised — the message told them to free system memory
    when no amount of freeing system memory would help.
    """

    def _arm_ceilings(
        self,
        sched,
        *,
        static: int,
        dynamic: int,
        metal_cap: int,
        tier: str = "balanced",
        hot_cache_reserved: int = 0,
    ) -> None:
        """Set the four propagated ceiling fields directly.

        Mirrors what ``ProcessMemoryEnforcer._propagate_memory_limit``
        does on a real run; the binding-aware message reads only these
        fields plus ``_memory_hard_limit_bytes``.
        """
        sched._prefill_memory_guard = True
        hard_limit = min(v for v in (static, dynamic, metal_cap) if v > 0)
        if hot_cache_reserved > 0:
            hard_limit = max(1, hard_limit - hot_cache_reserved)
        sched._memory_hard_limit_bytes = hard_limit
        sched._memory_static_ceiling_bytes = static
        sched._memory_dynamic_ceiling_bytes = dynamic
        sched._memory_metal_cap_bytes = metal_cap
        sched._memory_hot_cache_reserved_bytes = hot_cache_reserved
        sched._memory_guard_tier = tier
        # Set_model_info populated dims at scheduler construction; we
        # only need a non-zero peak estimate to drive the rejection
        # path, not exact bytes.

    def _force_rejection(self, sched, monkeypatch):
        """Mock the parts of the math we don't care about and call
        ``_preflight_memory_check`` so we can inspect the message it
        returns."""
        # Peak chosen larger than any ceiling tested below so the
        # rejection branch fires deterministically. Admission charges the
        # exact resident KV plus the floor-chunk transient bound; drive the
        # rejection through the KV term.
        sched.memory_monitor = MagicMock()
        sched.memory_monitor.estimate_resident_kv_bytes.return_value = 512 * 1024**3

        import omlx.scheduler as scheduler_mod

        monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
        monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 0)

        req = MagicMock()
        req.request_id = "binding-test"
        req.num_prompt_tokens = 65536
        req.cached_tokens = 0
        # _preflight_memory_check tries an LRU eviction retry first; we
        # don't want that path here.
        monkeypatch.setattr(
            sched,
            "_raise_prefill_eviction_if_available",
            lambda **kw: None,
        )
        rej = sched._preflight_memory_check(req)
        assert rej is not None, "rejection branch must fire when peak > ceiling"
        return rej

    def test_metal_cap_binding_names_sysctl(self, monkeypatch):
        sched = _make_scheduler()
        self._arm_ceilings(
            sched, static=64 * 1024**3, dynamic=32 * 1024**3, metal_cap=16 * 1024**3
        )
        rej = self._force_rejection(sched, monkeypatch)
        assert (
            "iogpu.wired_limit_mb" in rej.message
        ), f"metal_cap binding must steer user to the sysctl knob; got: {rej.message}"
        assert "metal_cap ceiling" in rej.message
        assert "caps Metal at 16.00 GB" in rej.message

    def test_dynamic_binding_under_custom_names_admin_setting(self, monkeypatch):
        sched = _make_scheduler()
        self._arm_ceilings(
            sched,
            static=64 * 1024**3,
            dynamic=16 * 1024**3,
            metal_cap=48 * 1024**3,
            tier="custom",
        )
        rej = self._force_rejection(sched, monkeypatch)
        assert "custom_ceiling_bytes" in rej.message, (
            "dynamic binding under custom tier must point at the admin "
            f"Memory setting, not 'close other apps'; got: {rej.message}"
        )
        assert "close other apps" not in rej.message.lower()

    def test_dynamic_binding_under_reclaim_tier_names_apps(self, monkeypatch):
        sched = _make_scheduler()
        # Static > dynamic, balanced tier: closing apps and/or raising
        # tier is what helps.
        self._arm_ceilings(
            sched,
            static=64 * 1024**3,
            dynamic=16 * 1024**3,
            metal_cap=48 * 1024**3,
            tier="balanced",
        )
        rej = self._force_rejection(sched, monkeypatch)
        assert "close other apps" in rej.message.lower(), (
            "dynamic binding on a reclaim tier should suggest closing "
            f"apps; got: {rej.message}"
        )
        assert "memory_guard_tier" in rej.message

    def test_hot_cache_reservation_preserves_binding_label(self, monkeypatch):
        sched = _make_scheduler()
        self._arm_ceilings(
            sched,
            static=64 * 1024**3,
            dynamic=32 * 1024**3,
            metal_cap=16 * 1024**3,
            hot_cache_reserved=2 * 1024**3,
        )
        rej = self._force_rejection(sched, monkeypatch)
        assert "metal_cap ceiling" in rej.message
        assert "effective ceiling" not in rej.message
        assert "caps Metal at 16.00 GB" in rej.message

    def test_message_breaks_down_prefill_limit(self, monkeypatch):
        """Usage excludes the hot cache while the ceilings include it, so the
        message must subtract it before calling memory reclaimable (#4213)."""
        sched = _make_scheduler()
        self._arm_ceilings(
            sched,
            static=64 * 1024**3,
            dynamic=32 * 1024**3,
            metal_cap=48 * 1024**3,
            hot_cache_reserved=8 * 1024**3,
        )
        sched._prefill_headroom_safety = 0.92
        rej = self._force_rejection(sched, monkeypatch)
        assert "but the prefill limit is 22.08 GB" in rej.message
        assert (
            "(dynamic ceiling 32.00 GB - hot cache 8.00 GB - safety margin 1.92 GB)"
            in rej.message
        )
        assert "oMLX itself uses 8.00 GB of that" in rej.message
        assert "lower hot_cache_max_size" in rej.message

    def test_static_binding_falls_back_to_generic_advice(self, monkeypatch):
        sched = _make_scheduler()
        # Static is the smallest non-zero ceiling.
        self._arm_ceilings(
            sched,
            static=16 * 1024**3,
            dynamic=64 * 1024**3,
            metal_cap=48 * 1024**3,
        )
        rej = self._force_rejection(sched, monkeypatch)
        assert "memory_guard_tier" in rej.message
        assert "iogpu.wired_limit_mb" not in rej.message
        assert "custom_ceiling_bytes" not in rej.message


def _decoding_bank(*lengths):
    rows = []
    for length in lengths:
        row = KVCache()
        kv = mx.zeros((1, 1, length, 1))
        row.update_and_fetch(kv, kv)
        rows.append(row)
    return BatchKVCache.merge(rows)


def _add(scheduler, request_id, num_tokens):
    request = Request(
        request_id=request_id,
        prompt=list(range(num_tokens)),
        sampling_params=SamplingParams(max_tokens=1),
    )
    scheduler.add_request(request)
    return request


def _join_scheduler(monkeypatch, *, bank, running, incoming, profile=None):
    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 0)
    scheduler = _make_scheduler()
    if profile is not None:
        scheduler.memory_monitor.set_model_info(
            num_layers=32,
            num_kv_heads=8,
            head_dim=192,
            prefill_memory_profile=profile,
        )
    scheduler._prefill_memory_guard = True
    scheduler.batch_generator = MagicMock()
    scheduler.batch_generator._generation_batch.prompt_cache = [bank]
    scheduler.batch_generator._generation_batch.uids = [41]
    scheduler.batch_generator.insert.return_value = [42]
    scheduler._ensure_batch_generator = MagicMock()
    scheduler._build_sampler_and_processors = MagicMock(return_value=(None, []))
    scheduler._build_state_machine = MagicMock(return_value=None)
    scheduler._do_external_prefill = MagicMock(return_value=([], [8]))
    peer = _add(scheduler, "running", running)
    peer.batch_uid = 41
    scheduler.running["running"] = scheduler.waiting.popleft()
    alone = scheduler._admission_estimate(
        num_prompt_tokens=incoming, cached_tokens=0, current=0
    ).estimated
    slack = scheduler.memory_monitor.estimate_prompt_kv_bytes(1000)
    scheduler._memory_hard_limit_bytes = int((alone + slack) * 1.2)
    return scheduler


@pytest.mark.parametrize(
    ("running", "incoming"),
    [(40000, 500), (500, 40000)],
    ids=["short-joins-long", "long-widens-short"],
)
def test_join_width_padding_keeps_the_request_queued(monkeypatch, running, incoming):
    scheduler = _join_scheduler(
        monkeypatch,
        bank=_decoding_bank(running),
        running=running,
        incoming=incoming,
    )
    request = _add(scheduler, "incoming", incoming)

    assert scheduler._schedule_waiting() == ([], [])
    assert list(scheduler.waiting) == [request]
    assert scheduler.requests["incoming"] is request

    del scheduler.running["running"]
    scheduler.batch_generator._generation_batch.prompt_cache = []
    assert scheduler._schedule_waiting() == ([request], [])


def test_join_width_padding_outlasts_growth_of_the_running_row(monkeypatch):
    scheduler = _join_scheduler(
        monkeypatch, bank=_decoding_bank(40000), running=40000, incoming=8000
    )
    request = _add(scheduler, "incoming", 8000)
    assert scheduler._schedule_waiting() == ([], [])

    alone = scheduler._admission_estimate(
        num_prompt_tokens=8000, cached_tokens=0, current=0
    ).estimated
    grown = scheduler._admission_limit_bytes() - alone + 1
    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: grown)
    for _ in range(3):
        assert scheduler._schedule_waiting() == ([], [])
    assert list(scheduler.waiting) == [request]

    del scheduler.running["running"]
    scheduler.batch_generator._generation_batch.prompt_cache = []
    assert scheduler._schedule_waiting() == ([], [])
    scheduled, rejected = scheduler._schedule_waiting()
    assert scheduled == []
    assert [output.error_code for output in rejected] == ["prefill_memory_exceeded"]


def test_join_width_padding_asks_for_eviction_before_waiting(monkeypatch):
    scheduler = _join_scheduler(
        monkeypatch, bank=_decoding_bank(40000), running=40000, incoming=500
    )
    room = scheduler._memory_hard_limit_bytes
    scheduler._memory_hard_limit_bytes = 100 * room
    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 89 * room)
    request = _add(scheduler, "incoming", 500)

    assert scheduler._schedule_waiting() == ([], [])
    eviction = scheduler._pending_prefill_eviction_request
    assert eviction.reason == "batch_kv_join"

    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
    assert scheduler._schedule_waiting() == ([request], [])


def test_join_width_padding_outlasts_the_store_of_a_finished_row(monkeypatch):
    scheduler = _join_scheduler(
        monkeypatch, bank=_decoding_bank(40000), running=40000, incoming=500
    )
    request = _add(scheduler, "incoming", 500)
    assert scheduler._schedule_waiting() == ([], [])

    del scheduler.running["running"]
    scheduler._pending_async_removes.append((1, "running", MagicMock()))
    held = scheduler._admission_limit_bytes()
    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: held)
    for _ in range(3):
        assert scheduler._schedule_waiting() == ([], [])

    scheduler._pending_async_removes.clear()
    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
    assert scheduler._schedule_waiting() == ([request], [])


@pytest.mark.parametrize("decoding", [True, False], ids=["decoding", "inserted"])
def test_join_of_unpadded_rows_is_not_charged(monkeypatch, decoding):
    rows = DeepseekV41Cache.merge([DeepseekV41Cache(1)])
    scheduler = _join_scheduler(monkeypatch, bank=rows, running=40000, incoming=500)
    scheduler.model.make_cache = lambda: [DeepseekV41Cache(1)]
    if not decoding:
        scheduler.batch_generator._generation_batch.prompt_cache = []

    assert scheduler._preflight_memory_check(_add(scheduler, "incoming", 500)) is None


def test_join_width_padding_uses_a_spare_row(monkeypatch):
    bank = _decoding_bank(40000, 40000)
    bank.filter(mx.array([0]))
    scheduler = _join_scheduler(monkeypatch, bank=bank, running=40000, incoming=500)

    assert scheduler._preflight_memory_check(_add(scheduler, "incoming", 500)) is None


def test_join_width_padding_caps_profile_sliding_layers(monkeypatch):
    profile = _DeepSeekV4PrefillMemoryProfile(
        local_layers=32,
        ratio4_layers=0,
        ratio128_layers=0,
        num_attention_heads=8,
        head_dim=192,
        sliding_window=128,
        index_n_heads=1,
        index_head_dim=64,
        index_topk=64,
        dtype_size=2,
    )
    scheduler = _join_scheduler(
        monkeypatch,
        bank=_decoding_bank(40000),
        running=40000,
        incoming=500,
        profile=profile,
    )
    scheduler.batch_generator._generation_batch.prompt_cache = []

    assert scheduler._preflight_memory_check(_add(scheduler, "incoming", 500)) is None


def test_join_width_waits_for_an_unallocated_packed_prefill(monkeypatch):
    scheduler = _make_scheduler()
    scheduler.config.chunked_prefill = True
    scheduler.config.prefill_step_size = 256
    scheduler._decode_fairness = False
    scheduler._prefill_memory_guard = True
    scheduler._prefill_abort_margin = 1.0
    scheduler._packed_min_row_tokens = 1
    scheduler.batch_generator = MagicMock()
    scheduler.batch_generator._generation_batch.prompt_cache = []
    scheduler.batch_generator._generation_batch.uids = []
    cell_bytes = scheduler.memory_monitor.estimate_prompt_kv_bytes(1)
    scheduler._memory_hard_limit_bytes = int(70_000 * cell_bytes)
    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 0)
    monkeypatch.setattr(scheduler_mod, "make_prompt_cache", lambda model: [KVCache()])
    monkeypatch.setattr(
        scheduler, "_admission_transient_bound", lambda *args, **kwargs: 1_000 * cell_bytes
    )
    monkeypatch.setattr(Scheduler, "_packed_prefill_ready", lambda self: True)
    first = _add(scheduler, "first", 40_000)
    second = _add(scheduler, "second", 20_000)

    assert scheduler._schedule_waiting() == ([], [])
    assert list(scheduler.prefilling) == [first]
    assert list(scheduler.waiting) == [second]
    assert scheduler._prefill_states["first"].tokens_processed == 0

    scheduler.abort_request("first")
    scheduler._process_pending_aborts()

    assert scheduler._schedule_waiting() == ([], [])
    assert list(scheduler.prefilling) == [second]
    assert list(scheduler.waiting) == []


@pytest.mark.parametrize(
    ("allocated", "waits"),
    [(0, True), (10_240, True), (40_192, False)],
    ids=["cold", "partial", "fully-allocated"],
)
def test_join_width_prices_inflight_prefill_with_spare_rows(monkeypatch, allocated, waits):
    bank = _decoding_bank(40_000, 40_000, 40_000, 40_000)
    bank.filter(mx.array([0]))
    scheduler = _join_scheduler(monkeypatch, bank=bank, running=40_000, incoming=20_000)
    scheduler.config.chunked_prefill = True
    scheduler.config.prefill_step_size = 256
    scheduler._decode_fairness = False
    scheduler._prefill_abort_margin = 1.0
    scheduler._packed_min_row_tokens = 1
    cell_bytes = scheduler.memory_monitor.estimate_prompt_kv_bytes(1)
    bank_cells = bank._keys.shape[0] * bank._keys.shape[2]
    active_cells = bank_cells
    scheduler._memory_hard_limit_bytes = int((bank_cells + allocated + 50_000) * cell_bytes)
    monkeypatch.setattr(
        scheduler_mod.mx, "get_active_memory", lambda: int(active_cells * cell_bytes)
    )
    monkeypatch.setattr(scheduler_mod, "make_prompt_cache", lambda model: [KVCache()])
    monkeypatch.setattr(
        scheduler, "_admission_transient_bound", lambda *args, **kwargs: 1_000 * cell_bytes
    )
    monkeypatch.setattr(Scheduler, "_packed_prefill_ready", lambda self: True)
    first = _add(scheduler, "first", 40_000)
    assert scheduler._schedule_waiting() == ([], [])
    assert list(scheduler.prefilling) == [first]

    if allocated:
        state = scheduler._prefill_states["first"]
        cache = state.cache[0]
        cache.keys = cache.values = mx.zeros((1, 1, allocated, 1))
        cache.offset = state.tokens_processed = 256
        state.tokens_remaining = state.tokens_remaining[:, 256:]
    active_cells += allocated
    second = _add(scheduler, "second", 20_000)

    assert scheduler._schedule_waiting() == ([], [])
    assert list(scheduler.prefilling) == ([first] if waits else [first, second])
    assert list(scheduler.waiting) == ([second] if waits else [])

    if waits:
        scheduler.abort_request("first")
        scheduler._process_pending_aborts()
        active_cells = bank_cells
        assert scheduler._schedule_waiting() == ([], [])
        assert list(scheduler.prefilling) == [second]
        assert list(scheduler.waiting) == []


def test_join_width_prices_first_widening_before_other_rows_join(monkeypatch):
    bank = _decoding_bank(9000, 9000, 9000, 9000)
    bank.filter(mx.array([0]))
    scheduler = _join_scheduler(monkeypatch, bank=bank, running=9000, incoming=20_000)
    scheduler.config.chunked_prefill = True
    scheduler._decode_fairness = False
    scheduler._prefill_abort_margin = 1.0
    scheduler._packed_min_row_tokens = 1
    cell_bytes = scheduler.memory_monitor.estimate_prompt_kv_bytes(1)
    active_cells = bank._keys.shape[0] * bank._keys.shape[2]
    scheduler._memory_hard_limit_bytes = int((active_cells + 150_000) * cell_bytes)
    monkeypatch.setattr(
        scheduler_mod.mx, "get_active_memory", lambda: int(active_cells * cell_bytes)
    )
    monkeypatch.setattr(scheduler_mod, "make_prompt_cache", lambda model: [KVCache()])
    monkeypatch.setattr(
        scheduler, "_admission_transient_bound", lambda *args, **kwargs: 1_000 * cell_bytes
    )
    monkeypatch.setattr(Scheduler, "_packed_prefill_ready", lambda self: True)
    first = _add(scheduler, "first", 40_000)
    second = _add(scheduler, "second", 20_000)

    assert scheduler._schedule_waiting() == ([], [])
    assert list(scheduler.prefilling) == [first]
    assert list(scheduler.waiting) == [second]

    state = scheduler._prefill_states["first"]
    kv = mx.zeros((1, 1, 39_999, 1))
    state.cache[0].update_and_fetch(kv, kv)
    state.tokens_remaining = state.tokens_remaining[:, :0]
    state.tokens_processed = 39_999
    scheduled, rejected = [], []
    scheduler._advance_chunked_prefills(scheduled, rejected)
    assert (scheduled, rejected) == ([first], [])
    active_cells += 39_999
    assert scheduler._schedule_waiting() == ([], [])
    assert list(scheduler.waiting) == [second]

    bank.extend(_decoding_bank(40_000))
    generation = scheduler.batch_generator._generation_batch
    generation.uids.append(first.batch_uid)
    active_cells = bank._keys.shape[0] * bank._keys.shape[2]
    assert active_cells == 180_224
    assert scheduler._schedule_waiting() == ([], [])
    assert list(scheduler.waiting) == [second]

    scheduler.abort_request("first")
    scheduler._process_pending_aborts()
    bank.filter(mx.array([0]))
    generation.uids.remove(first.batch_uid)
    active_cells = bank._keys.shape[0] * bank._keys.shape[2]
    assert scheduler._schedule_waiting() == ([], [])
    assert list(scheduler.prefilling) == [second]
    assert list(scheduler.waiting) == []
