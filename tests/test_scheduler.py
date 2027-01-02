# SPDX-License-Identifier: Apache-2.0
"""
Tests for Scheduler module.

Tests cover:
- SchedulerConfig: default values, custom values
- SchedulerOutput: dataclass behavior
- Scheduler initialization with mock model/tokenizer
- add_request(): adding requests, tokenization
- abort_request(): aborting waiting/running requests
- has_requests(), get_num_waiting(), get_num_running()
- get_request(): request lookup
- get_stats(): statistics

Note: BatchGenerator is mocked; step() coverage is limited to targeted paths.
"""

import concurrent.futures
import copy
import gc
import json
import sys
import threading
import weakref
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.cache import ArraysCache, BatchKVCache, CacheList, KVCache
from mlx_lm.tokenizer_utils import BPEStreamingDetokenizer, SPMStreamingDetokenizer

import omlx.scheduler as scheduler_module
from omlx.adapter import muse_glimmer
from omlx.adapter import output_parser as output_parser_module
from omlx.affine4 import Affine8KVCache, BatchAffine8KVCache
from omlx.adapter.harmony import load_harmony_gpt_oss_encoding
from omlx.cache.paged_cache import PagedCacheManager
from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
from omlx.cache.prefix_cache import BlockAwarePrefixCache
from omlx.cache.stats import PrefixCacheStats
from omlx.exceptions import InvalidRequestError
from omlx.lora_adapters import AdapterSwitch
from omlx.models.vlm import VLMModelAdapter
from omlx.patches.deepseek_v41 import output_parser as dsv41_output_parser
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.specprefill import _OffsetAdjustedRoPE
from omlx.request import Request, RequestOutput, RequestStatus, SamplingParams
from omlx.scheduler import (
    Scheduler,
    SchedulerConfig,
    SchedulerOutput,
    SchedulingPolicy,
    _BoundarySnapshotProvider,
    _CacheKeys,
    _PrefillState,
    _PreflightRejection,
    _StoreCacheGate,
    _VLMMTPDecodeState,
)
from omlx.utils import metal_sync


def test_boundary_snapshot_provider_removes_failed_promotion(tmp_path):
    staged = tmp_path / "detached.safetensors"
    staged.write_bytes(b"checkpoint")
    store = MagicMock()
    store.take_staged_file.return_value = staged
    manager = MagicMock()
    manager.cache_signature_for.return_value = "signature"
    manager.commit_gdn_checkpoint_file.return_value = None
    provider = _BoundarySnapshotProvider(
        store,
        "request",
        [2048],
        {},
        paged_ssd_manager=manager,
    )

    assert not provider.commit_gdn_checkpoint(
        2048,
        b"source",
        layer_cache_types=["ArraysCache"],
        layer_meta_states=[()],
        model_name="model",
        block_size=2048,
    )
    assert not staged.exists()


class _ParserStopFactory:
    kind = "test"
    stop_token_ids = set()
    thinking_end_text = None

    create_session_with_tools = None

    def create_session(self, tokenizer):
        return _ParserStopSession()


class _ParserStopSession:
    def process_token(self, token_id):
        from omlx.adapter.output_parser import OutputParserTokenResult

        return OutputParserTokenResult(
            stream_text="",
            visible_text="",
            is_stop=True,
            record_token=False,
        )

    def finalize(self):
        from omlx.adapter.output_parser import OutputParserFinalizeResult

        return OutputParserFinalizeResult()


class TestSchedulerConfig:
    """Tests for SchedulerConfig dataclass."""

    def test_default_values(self):
        """Test SchedulerConfig has correct defaults."""
        config = SchedulerConfig()

        assert config.max_num_seqs == 256
        assert config.max_num_batched_tokens == 8192
        assert config.policy == SchedulingPolicy.FCFS
        assert config.completion_batch_size == 32
        assert config.embedding_batch_size == 32
        assert config.prefill_step_size == 2048
        assert config.paged_cache_block_size == 256
        assert config.max_cache_blocks is None
        assert config.initial_cache_blocks == 256
        assert config.paged_ssd_cache_dir is None
        assert config.paged_ssd_cache_max_size == 100 * 1024 * 1024 * 1024  # 100GB
        assert config.model_name == ""
        assert config.gc_cleanup_interval == 0
        assert config.mlx_cache_cleanup_interval == 512

    def test_custom_values(self):
        """Test SchedulerConfig with custom values."""
        config = SchedulerConfig(
            max_num_seqs=128,
            max_num_batched_tokens=4096,
            policy=SchedulingPolicy.PRIORITY,
            completion_batch_size=16,
            embedding_batch_size=12,
            prefill_step_size=1024,
            paged_cache_block_size=128,
            max_cache_blocks=500,
            initial_cache_blocks=100,
            paged_ssd_cache_dir="/tmp/cache",
            paged_ssd_cache_max_size=50 * 1024 * 1024 * 1024,
            model_name="test-model",
            gc_cleanup_interval=5,
            mlx_cache_cleanup_interval=20,
        )

        assert config.max_num_seqs == 128
        assert config.max_num_batched_tokens == 4096
        assert config.policy == SchedulingPolicy.PRIORITY
        assert config.completion_batch_size == 16
        assert config.embedding_batch_size == 12
        assert config.prefill_step_size == 1024
        assert config.paged_cache_block_size == 128
        assert config.max_cache_blocks == 500
        assert config.initial_cache_blocks == 100
        assert config.paged_ssd_cache_dir == "/tmp/cache"
        assert config.paged_ssd_cache_max_size == 50 * 1024 * 1024 * 1024
        assert config.model_name == "test-model"
        assert config.gc_cleanup_interval == 5
        assert config.mlx_cache_cleanup_interval == 20


class TestVLMExtraSlicing:
    """Tests for VLM prompt-aligned extra kwargs used during external prefill."""

    def test_slice_and_advance_token_type_ids(self):
        """Multimodal token types should stay aligned with inputs_embeds chunks."""
        extra = {
            "mm_token_type_ids": mx.array([[0, 1, 1, 0]]),
            "token_type_ids": mx.array([[0, 1, 1, 0]]),
            "per_layer_inputs": mx.zeros((1, 4, 2, 3)),
            "scalar": mx.array(7),
            "rope_deltas": mx.array([[-12]]),
            "_captured_rope_deltas": mx.array([[-12]]),
        }

        sliced = scheduler_module._slice_vlm_extra(extra, 3)
        assert sliced["mm_token_type_ids"].tolist() == [[0, 1, 1]]
        assert sliced["token_type_ids"].tolist() == [[0, 1, 1]]
        assert sliced["per_layer_inputs"].shape == (1, 3, 2, 3)
        assert sliced["scalar"] is extra["scalar"]

        advanced = scheduler_module._advance_vlm_extra(extra, 1)
        assert advanced["mm_token_type_ids"].tolist() == [[1, 1, 0]]
        assert advanced["token_type_ids"].tolist() == [[1, 1, 0]]
        assert advanced["per_layer_inputs"].shape == (1, 3, 2, 3)
        assert advanced["scalar"] is extra["scalar"]
        for key in ("rope_deltas", "_captured_rope_deltas"):
            assert sliced[key] is extra[key]
            assert advanced[key] is extra[key]


class TestSchedulingPolicy:
    """Tests for SchedulingPolicy enum."""

    def test_fcfs_policy(self):
        """Test FCFS policy value."""
        assert SchedulingPolicy.FCFS.value == "fcfs"

    def test_priority_policy(self):
        """Test Priority policy value."""
        assert SchedulingPolicy.PRIORITY.value == "priority"


class TestSchedulerOutput:
    """Tests for SchedulerOutput dataclass."""

    def test_default_values(self):
        """Test SchedulerOutput has correct defaults."""
        output = SchedulerOutput()

        assert output.scheduled_request_ids == []
        assert output.num_scheduled_tokens == 0
        assert output.finished_request_ids == set()
        assert output.outputs == []
        assert output.has_work is False

    def test_custom_values(self):
        """Test SchedulerOutput with custom values."""
        outputs = [
            RequestOutput(
                request_id="req-1",
                new_token_ids=[100],
                new_text="hello",
            )
        ]
        output = SchedulerOutput(
            scheduled_request_ids=["req-1", "req-2"],
            num_scheduled_tokens=100,
            finished_request_ids={"req-1"},
            outputs=outputs,
            has_work=True,
        )

        assert output.scheduled_request_ids == ["req-1", "req-2"]
        assert output.num_scheduled_tokens == 100
        assert output.finished_request_ids == {"req-1"}
        assert len(output.outputs) == 1
        assert output.outputs[0].request_id == "req-1"
        assert output.has_work is True


class TestSchedulerStepOutputs:
    """Tests for Scheduler.step output assembly."""

    def test_decode_outputs_preserve_prefill_rejections(
        self, mock_model, mock_tokenizer
    ):
        """Decode responses must not overwrite earlier rejection outputs."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        prefill_error = RequestOutput(
            request_id="prefill-failed",
            finished=True,
            finish_reason="error",
            error="Memory limit exceeded during prefill",
        )
        decode_output = RequestOutput(
            request_id="running",
            new_token_ids=[123],
            new_text="x",
        )

        scheduler._schedule_waiting = MagicMock(return_value=([], [prefill_error]))
        scheduler._process_batch_responses = MagicMock(
            return_value=([decode_output], {"running"})
        )
        scheduler._cleanup_finished = MagicMock()

        scheduler.running = {"running": MagicMock()}
        scheduler.batch_generator = MagicMock()
        scheduler.batch_generator.next_generated.return_value = iter([MagicMock()])

        output = scheduler.step()

        assert output.outputs == [prefill_error, decode_output]
        assert output.finished_request_ids == {"running"}
        scheduler._cleanup_finished.assert_called_once_with({"running"})

    def test_decode_materializes_cache_at_configured_interval(
        self, mock_model, mock_tokenizer
    ):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        scheduler._schedule_waiting = MagicMock(return_value=([], []))
        scheduler._process_batch_responses = MagicMock(return_value=([], set()))
        scheduler._cleanup_finished = MagicMock()

        scheduler.running = {"running": MagicMock()}
        scheduler.batch_generator = MagicMock()
        scheduler.batch_generator.next_generated.side_effect = lambda: iter(
            [MagicMock(uid=uid) for uid in (1, 1, 2, 2)]
        )
        scheduler._decode_eval_kv_cache_interval = 256
        scheduler._row_steps_since_kv_cache_eval = 252

        with patch.object(
            scheduler_module,
            "_eval_generation_batch_cache",
            return_value=1,
        ) as eval_cache:
            scheduler.step()
            eval_cache.assert_not_called()
            scheduler.step()

        eval_cache.assert_called_once_with(scheduler.batch_generator)
        assert scheduler._row_steps_since_kv_cache_eval == 0


class TestSchedulerInitialization:
    """Tests for Scheduler initialization."""

    def test_init_with_defaults(self, mock_model, mock_tokenizer):
        """Test Scheduler initializes with default config."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        assert scheduler.model is mock_model
        # Scheduler deep-copies tokenizer for thread safety (Rust RefCell
        # isolation between event loop and MLX executor threads).
        assert scheduler.tokenizer is not mock_tokenizer
        assert isinstance(scheduler.config, SchedulerConfig)
        assert isinstance(scheduler.waiting, deque)
        assert len(scheduler.waiting) == 0
        assert scheduler.running == {}
        assert scheduler.requests == {}
        assert scheduler.finished_req_ids == set()
        assert scheduler.request_id_to_uid == {}
        assert scheduler.uid_to_request_id == {}
        assert scheduler.batch_generator is None

    def test_init_with_custom_config(self, mock_model, mock_tokenizer):
        """Test Scheduler initializes with custom config."""
        config = SchedulerConfig(
            max_num_seqs=64,
        )
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=config,
        )

        assert scheduler.config.max_num_seqs == 64

    @pytest.mark.parametrize("model_type", ["llama4", "unlimited-ocr"])
    def test_serial_model_effective_cap_is_one(
        self, mock_model, mock_tokenizer, model_type
    ):
        """Llama 4 and Unlimited-OCR caches cannot join a multi-row batch."""
        mock_model.config.model_type = model_type
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(max_num_seqs=8),
        )

        assert scheduler._effective_max_num_seqs() == 1

    def test_serial_model_type_reads_module_attributes(self):
        """nn.Module subclasses dict, so model_type is read as an attribute."""
        import mlx.nn as nn

        class Llama4(nn.Module):  # mlx-lm Model keeps its ModelArgs as .args
            def __init__(self):
                super().__init__()
                self.args = SimpleNamespace(model_type="llama4")

        class Adapter(nn.Module):  # VLMModelAdapter exposes the VLM config
            @property
            def config(self):
                return SimpleNamespace(model_type="unlimited-ocr")

        assert scheduler_module._serial_model_type(Llama4()) == "llama4"
        assert scheduler_module._serial_model_type(Adapter()) == "unlimited-ocr"
        assert scheduler_module._serial_model_type(nn.Linear(2, 2)) is None

    def test_init_falls_back_when_paged_ssd_cache_unavailable(
        self, mock_model, mock_tokenizer, tmp_path, monkeypatch, caplog
    ):
        """Unusable SSD cache directories should not leave partial cache state."""
        if not scheduler_module.HAS_TIERED_CACHE:
            pytest.skip("tiered cache modules are unavailable")

        class BrokenPagedSSDCacheManager:
            def __init__(self, *args, **kwargs):
                raise OSError("cache directory is not writable")

        monkeypatch.setattr(
            scheduler_module,
            "PagedSSDCacheManager",
            BrokenPagedSSDCacheManager,
        )

        config = SchedulerConfig(paged_ssd_cache_dir=str(tmp_path / "missing-drive"))

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)

        assert scheduler.paged_ssd_cache_manager is None
        assert scheduler.paged_cache_manager is None
        assert scheduler.block_aware_cache is None
        assert scheduler._boundary_snapshot_store is None
        assert scheduler._store_cache_executor is None
        assert scheduler._store_cache_gate is None
        assert "Failed to initialize paged SSD cache" in caplog.text

    def test_init_statistics_zero(self, mock_model, mock_tokenizer):
        """Test Scheduler initializes with zero statistics."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        assert scheduler.num_requests_processed == 0
        assert scheduler.total_prompt_tokens == 0
        assert scheduler.total_completion_tokens == 0

    def test_snapshot_for_admin_is_isolated_from_live_state(
        self, mock_model, mock_tokenizer
    ):
        """Published admin snapshot must not mutate when live state changes."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        request = Request(
            request_id="req-snap",
            prompt=[1, 2, 3],
            sampling_params=SamplingParams(max_tokens=8),
        )
        request.prompt_token_ids = [1, 2, 3]
        request.num_prompt_tokens = 3

        scheduler.waiting.append(request)
        scheduler.running["req-snap"] = request
        scheduler._publish_admin_snapshot()

        snap = scheduler.snapshot_for_admin()
        assert snap["running_by_id"] == {"req-snap": request}
        assert snap["waiting"] == [request]

        scheduler.running.clear()
        scheduler.waiting.clear()
        # Snapshot reflects the published moment, not the live state.
        assert snap["running_by_id"] == {"req-snap": request}
        assert snap["waiting"] == [request]


class TestSchedulerAddRequest:
    """Tests for Scheduler.add_request()."""

    def _scheduler_with_mock_block_cache(
        self,
        mock_model,
        mock_tokenizer,
        *,
        hot_cache_max_size: int = 1024,
        hot_cache_only: bool = False,
    ):
        config = SchedulerConfig(
            hot_cache_max_size=hot_cache_max_size,
            hot_cache_only=hot_cache_only,
        )
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=config,
        )
        scheduler.block_aware_cache = MagicMock()
        scheduler.paged_cache_manager = MagicMock()
        scheduler.paged_ssd_cache_manager = MagicMock()
        scheduler._prefill_memory_guard = True
        scheduler._memory_limit_bytes = 100
        return scheduler

    def test_add_request_with_string_prompt(self, mock_model, mock_tokenizer):
        """Test adding a request with string prompt."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        request = Request(
            request_id="test-001",
            prompt="Hello, world!",
            sampling_params=SamplingParams(max_tokens=50),
        )
        scheduler.add_request(request)

        assert "test-001" in scheduler.requests
        assert request in scheduler.waiting
        assert request.prompt_token_ids is not None
        assert len(request.prompt_token_ids) > 0
        assert request.num_prompt_tokens == len(request.prompt_token_ids)

    def test_add_request_with_token_ids(self, mock_model, mock_tokenizer):
        """Test adding a request with pre-tokenized prompt."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        token_ids = [1, 100, 200, 300]
        request = Request(
            request_id="test-002",
            prompt=token_ids,
            sampling_params=SamplingParams(max_tokens=50),
        )
        # Pre-set token IDs
        request.prompt_token_ids = token_ids
        request.num_prompt_tokens = len(token_ids)

        scheduler.add_request(request)

        assert "test-002" in scheduler.requests
        assert request.prompt_token_ids == token_ids
        assert request.num_prompt_tokens == 4

    def test_add_duplicate_request_raises(self, mock_model, mock_tokenizer):
        """Test adding duplicate request raises ValueError."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        request = Request(
            request_id="test-001",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        scheduler.add_request(request)

        with pytest.raises(ValueError, match="already exists"):
            scheduler.add_request(request)

    def test_add_request_rejects_empty_prompt(self, mock_model, mock_tokenizer):
        """An empty prompt is refused at admission, not by insert() in step()."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        request = Request(
            request_id="empty",
            prompt=[],
            sampling_params=SamplingParams(max_tokens=16),
        )
        with pytest.raises(InvalidRequestError, match="at least one token"):
            scheduler.add_request(request)

        assert "empty" not in scheduler.requests
        assert not scheduler.waiting

    def test_add_multiple_requests(self, mock_model, mock_tokenizer):
        """Test adding multiple requests."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        for i in range(5):
            request = Request(
                request_id=f"test-{i:03d}",
                prompt=f"Prompt {i}",
                sampling_params=SamplingParams(),
            )
            scheduler.add_request(request)

        assert len(scheduler.requests) == 5
        assert len(scheduler.waiting) == 5

    def test_add_request_exact_cache_hit_trims_one_token(
        self, mock_model, mock_tokenizer
    ):
        """Exact cache hit should use (N-1) cache + last token for kickoff."""
        from omlx.cache.paged_cache import BlockTable

        class TrimCache:
            def __init__(self):
                self.trim_calls = 0

            def trim(self, n):
                self.trim_calls += 1
                return n

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        scheduler.paged_cache_manager = MagicMock()

        block_table = BlockTable(request_id="req-exact", block_ids=[1, 2], num_tokens=4)
        trim_cache_a = TrimCache()
        trim_cache_b = TrimCache()

        scheduler.block_aware_cache.fetch_cache.return_value = (block_table, [])
        scheduler.block_aware_cache.reconstruct_cache.return_value = [
            trim_cache_a,
            trim_cache_b,
        ]

        request = Request(
            request_id="req-exact",
            prompt=[11, 12, 13, 14],
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)
        scheduler._prepare_prefix_cache_for_request(request)

        assert request.cached_tokens == 3
        assert request.remaining_tokens == [14]
        assert request.prompt_cache is not None
        assert trim_cache_a.trim_calls == 1
        assert trim_cache_b.trim_calls == 1

    def test_add_request_exact_cache_hit_falls_back_if_not_trimmable(
        self, mock_model, mock_tokenizer
    ):
        """Exact cache hit should fallback when any layer cannot trim."""
        from omlx.cache.paged_cache import BlockTable

        class NonTrimmableCache:
            pass

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        scheduler.paged_cache_manager = MagicMock()

        block_table = BlockTable(request_id="req-fallback", block_ids=[3], num_tokens=4)
        scheduler.block_aware_cache.fetch_cache.return_value = (block_table, [])
        scheduler.block_aware_cache.reconstruct_cache.return_value = [
            NonTrimmableCache()
        ]

        request = Request(
            request_id="req-fallback",
            prompt=[21, 22, 23, 24],
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)
        scheduler._prepare_prefix_cache_for_request(request)

        assert request.cached_tokens == 0
        assert request.remaining_tokens == [21, 22, 23, 24]
        assert request.prompt_cache is None
        scheduler.paged_cache_manager.delete_block_table.assert_called_once_with(
            "req-fallback"
        )

    def test_add_request_exact_cache_hit_rotating_forces_fallback(
        self, mock_model, mock_tokenizer
    ):
        """Rotating cache exact hit should fallback to full prefill."""
        from omlx.cache.paged_cache import BlockTable

        RotatingCacheWithTrim = type(
            "RotatingKVCache",
            (),
            {"trim": lambda self, n: n},
        )

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        scheduler.paged_cache_manager = MagicMock()

        block_table = BlockTable(request_id="req-rotating", block_ids=[9], num_tokens=4)
        scheduler.block_aware_cache.fetch_cache.return_value = (block_table, [])
        scheduler.block_aware_cache.reconstruct_cache.return_value = [
            RotatingCacheWithTrim()
        ]

        request = Request(
            request_id="req-rotating",
            prompt=[31, 32, 33, 34],
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)
        scheduler._prepare_prefix_cache_for_request(request)

        assert request.cached_tokens == 0
        assert request.remaining_tokens == [31, 32, 33, 34]
        assert request.prompt_cache is None
        scheduler.paged_cache_manager.delete_block_table.assert_called_once_with(
            "req-rotating"
        )

    def test_partial_hit_refused_when_model_builds_unregistered_cache(
        self, mock_model, mock_tokenizer
    ):
        """Reject unknown cache classes before a partial hit loses their state."""
        from omlx.cache.paged_cache import BlockTable

        RingSlidingKVCache = type("RingSlidingKVCache", (), {})
        mock_model.make_cache = lambda: [RingSlidingKVCache()]

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        scheduler.paged_cache_manager = MagicMock()

        # Partial hit: 2 of 4 tokens cached, so the exact-hit guard cannot fire.
        block_table = BlockTable(request_id="req-ring", block_ids=[7], num_tokens=2)
        scheduler.block_aware_cache.fetch_cache.return_value = (block_table, [43, 44])
        # Reconstruction hands back a plain KVCache — the ring class is lost.
        scheduler.block_aware_cache.reconstruct_cache.return_value = [MagicMock()]

        request = Request(
            request_id="req-ring",
            prompt=[41, 42, 43, 44],
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)
        scheduler._prepare_prefix_cache_for_request(request)

        assert request.cached_tokens == 0
        assert request.remaining_tokens == [41, 42, 43, 44]
        assert request.prompt_cache is None
        scheduler.block_aware_cache.fetch_cache.assert_not_called()

    def test_plain_kvcache_model_still_uses_prefix_cache(
        self, mock_model, mock_tokenizer
    ):
        """The guard must not disable prefix reuse for ordinary KVCache models."""
        from omlx.cache.paged_cache import BlockTable

        KVCache = type("KVCache", (), {})
        mock_model.make_cache = lambda: [KVCache()]

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        scheduler.paged_cache_manager = MagicMock()

        block_table = BlockTable(request_id="req-plain", block_ids=[8], num_tokens=2)
        scheduler.block_aware_cache.fetch_cache.return_value = (block_table, [53, 54])
        scheduler.block_aware_cache.reconstruct_cache.return_value = [MagicMock()]

        request = Request(
            request_id="req-plain",
            prompt=[51, 52, 53, 54],
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)
        scheduler._prepare_prefix_cache_for_request(request)

        scheduler.block_aware_cache.fetch_cache.assert_called_once()
        assert request.cached_tokens == 2

    @pytest.mark.parametrize(
        "cache_class_name",
        [
            # Registered: reconstruction re-dispatches on the stored class name
            # and the boundary-snapshot path preserves the extra state.
            "RotatingKVCache",
            "ArraysCache",
            "MiniMaxM3KVCache",
            # Plainly sliceable, round-trips by block slicing.
            "ChunkedKVCache",
            "TurboQuantKVCache",
        ],
    )
    def test_supported_non_plain_cache_models_keep_prefix_cache(
        self, mock_model, mock_tokenizer, cache_class_name
    ):
        """Known non-plain cache classes must retain prefix reuse."""
        from omlx.cache.paged_cache import BlockTable

        mock_model.make_cache = lambda: [type(cache_class_name, (), {})()]

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        scheduler.paged_cache_manager = MagicMock()

        block_table = BlockTable(
            request_id="req-supported", block_ids=[11], num_tokens=2
        )
        scheduler.block_aware_cache.fetch_cache.return_value = (block_table, [63, 64])
        scheduler.block_aware_cache.reconstruct_cache.return_value = [MagicMock()]

        request = Request(
            request_id="req-supported",
            prompt=[61, 62, 63, 64],
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)
        scheduler._prepare_prefix_cache_for_request(request)

        assert scheduler._model_has_unreconstructible_cache() is False
        scheduler.block_aware_cache.fetch_cache.assert_called_once()

    def test_cache_list_refused_when_a_sub_cache_is_unregistered(
        self, mock_model, mock_tokenizer
    ):
        """CacheList round-trips per sub-cache, so one unknown sub-cache is fatal."""
        cache_list = type(
            "CacheList",
            (),
            {"caches": (type("KVCache", (), {})(), type("RingSlidingKVCache", (), {})())},
        )
        mock_model.make_cache = lambda: [cache_list()]

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()

        assert scheduler._model_has_unreconstructible_cache() is True

    def test_cache_list_allowed_when_every_sub_cache_is_supported(
        self, mock_model, mock_tokenizer
    ):
        """A CacheList of known sub-caches keeps prefix reuse."""
        cache_list = type(
            "CacheList",
            (),
            {"caches": (type("KVCache", (), {})(), type("RotatingKVCache", (), {})())},
        )
        mock_model.make_cache = lambda: [cache_list()]

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()

        assert scheduler._model_has_unreconstructible_cache() is False

    def test_probe_failure_refuses_reuse_and_is_not_memoized(
        self, mock_model, mock_tokenizer
    ):
        """Refuse reuse on probe failure and retry after recovery."""

        def _boom():
            raise RuntimeError("cannot build cache")

        mock_model.make_cache = _boom

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()

        assert scheduler._model_has_unreconstructible_cache() is True
        assert getattr(scheduler, "_unreconstructible_cache_model", None) is None

        # Once the underlying cause clears, the model is probed again.
        mock_model.make_cache = lambda: [type("KVCache", (), {})()]
        assert scheduler._model_has_unreconstructible_cache() is False

    def test_add_request_under_pressure_skips_hot_cache_preload_and_promotion(
        self, mock_model, mock_tokenizer
    ):
        """Memory pressure should bypass optional SSD hot-cache RAM copies."""
        from omlx.cache.paged_cache import BlockTable

        scheduler = self._scheduler_with_mock_block_cache(
            mock_model,
            mock_tokenizer,
        )
        scheduler._current_usage_bytes = MagicMock(return_value=100)

        block_table = BlockTable(
            request_id="req-pressure",
            block_ids=[1],
            num_tokens=2,
        )
        scheduler.block_aware_cache.fetch_cache.return_value = (
            block_table,
            [13, 14],
        )
        scheduler.block_aware_cache.reconstruct_cache.return_value = [MagicMock()]

        request = Request(
            request_id="req-pressure",
            prompt=[11, 12, 13, 14],
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)
        scheduler._prepare_prefix_cache_for_request(request)

        scheduler.block_aware_cache.preload_blocks.assert_not_called()
        scheduler.block_aware_cache.reconstruct_cache.assert_called_once_with(
            block_table,
            promote_to_hot_cache=False,
        )
        scheduler._current_usage_bytes.assert_called_once_with()

    def test_add_request_below_pressure_promotes_during_single_reconstruction(
        self, mock_model, mock_tokenizer
    ):
        """Normal state promotes while reconstructing, without a duplicate preload."""
        from omlx.cache.paged_cache import BlockTable

        scheduler = self._scheduler_with_mock_block_cache(
            mock_model,
            mock_tokenizer,
        )
        scheduler._current_usage_bytes = MagicMock(return_value=99)

        block_table = BlockTable(
            request_id="req-normal",
            block_ids=[1],
            num_tokens=2,
        )
        scheduler.block_aware_cache.fetch_cache.return_value = (
            block_table,
            [13, 14],
        )
        scheduler.block_aware_cache.reconstruct_cache.return_value = [MagicMock()]

        request = Request(
            request_id="req-normal",
            prompt=[11, 12, 13, 14],
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)
        scheduler._prepare_prefix_cache_for_request(request)

        scheduler.block_aware_cache.preload_blocks.assert_not_called()
        scheduler.block_aware_cache.reconstruct_cache.assert_called_once_with(
            block_table,
            promote_to_hot_cache=True,
        )

    def test_add_request_hot_cache_only_ignores_pressure_bypass(
        self, mock_model, mock_tokenizer
    ):
        """hot_cache_only mode must keep RAM hot-cache behavior unchanged."""
        from omlx.cache.paged_cache import BlockTable

        scheduler = self._scheduler_with_mock_block_cache(
            mock_model,
            mock_tokenizer,
            hot_cache_only=True,
        )
        scheduler._current_usage_bytes = MagicMock(return_value=100)

        block_table = BlockTable(
            request_id="req-hot-only",
            block_ids=[1],
            num_tokens=2,
        )
        scheduler.block_aware_cache.fetch_cache.return_value = (
            block_table,
            [13, 14],
        )
        scheduler.block_aware_cache.reconstruct_cache.return_value = [MagicMock()]

        request = Request(
            request_id="req-hot-only",
            prompt=[11, 12, 13, 14],
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)
        scheduler._prepare_prefix_cache_for_request(request)

        scheduler.block_aware_cache.preload_blocks.assert_not_called()
        scheduler.block_aware_cache.reconstruct_cache.assert_called_once_with(
            block_table,
            promote_to_hot_cache=True,
        )
        scheduler._current_usage_bytes.assert_not_called()

    def test_admission_defers_for_relevant_inflight_store(
        self, mock_model, mock_tokenizer
    ):
        """A same-conversation request should defer lookup until store finishes."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        prompt = list(range(9001))
        scheduler.block_aware_cache.fetch_cache.return_value = (None, prompt)

        future = MagicMock()
        future.done.return_value = False
        future.result.return_value = None
        scheduler._inflight_store_futures["req-prev"] = future
        scheduler._inflight_store_info["req-prev"] = (
            scheduler_module._InflightStoreInfo(tokens=list(range(9000)))
        )

        bypass = Request("bypass", prompt, SamplingParams(), bypass_prefix_cache=True)
        scheduler.add_request(bypass)
        assert not scheduler._should_defer_for_cache_freshness(bypass)
        scheduler._prepare_prefix_cache_for_request(bypass)
        assert not scheduler._abort_keeps_cache(bypass)

        request = Request(
            request_id="req-next",
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)

        future.result.assert_not_called()
        scheduler.block_aware_cache.fetch_cache.assert_not_called()
        assert scheduler._should_defer_for_cache_freshness(request) is True
        future.result.assert_not_called()
        scheduler.block_aware_cache.fetch_cache.assert_not_called()
        assert request.request_id in scheduler._cache_freshness_waits

        future.done.return_value = True
        assert scheduler._should_defer_for_cache_freshness(request) is False
        scheduler._prepare_prefix_cache_for_request(request)
        scheduler.block_aware_cache.fetch_cache.assert_called_once()

    def test_admission_defers_for_ratio_relevant_inflight_store(
        self, mock_model, mock_tokenizer
    ):
        """A large prompt should defer when the shared prefix is a high ratio."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        prompt = list(range(9001))
        scheduler.block_aware_cache.fetch_cache.return_value = (None, prompt)

        future = MagicMock()
        future.done.return_value = False
        future.result.return_value = None
        scheduler._inflight_store_futures["req-prev"] = future
        scheduler._inflight_store_info["req-prev"] = (
            scheduler_module._InflightStoreInfo(tokens=list(range(3000)))
        )

        request = Request(
            request_id="req-next",
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)

        future.result.assert_not_called()
        scheduler.block_aware_cache.fetch_cache.assert_not_called()
        assert scheduler._should_defer_for_cache_freshness(request) is True
        assert request.request_id in scheduler._cache_freshness_waits

    def test_admission_does_not_defer_below_common_and_ratio_thresholds(
        self, mock_model, mock_tokenizer
    ):
        """A moderate shared prefix should not defer below both relevance gates."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        prompt = list(range(30000))

        future = MagicMock()
        future.done.return_value = False
        future.result.return_value = None
        scheduler._inflight_store_futures["req-prev"] = future
        scheduler._inflight_store_info["req-prev"] = (
            scheduler_module._InflightStoreInfo(tokens=list(range(7000)))
        )

        request = Request(
            request_id="req-next",
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)

        future.result.assert_not_called()
        scheduler.block_aware_cache.fetch_cache.assert_not_called()
        assert scheduler._should_defer_for_cache_freshness(request) is False
        assert request.request_id not in scheduler._cache_freshness_waits

    def test_admission_defers_for_short_prompt_with_restorable_overlap(
        self, mock_model, mock_tokenizer
    ):
        """A sub-4K follow-up waits when whole blocks of the store are reusable (#3102)."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        prompt = list(range(4095))
        scheduler.block_aware_cache.fetch_cache.return_value = (None, prompt)

        future = MagicMock()
        future.done.return_value = False
        future.result.return_value = None
        scheduler._inflight_store_futures["req-prev"] = future
        scheduler._inflight_store_info["req-prev"] = (
            scheduler_module._InflightStoreInfo(tokens=list(range(3584)))
        )

        request = Request(
            request_id="req-next",
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)

        future.result.assert_not_called()
        scheduler.block_aware_cache.fetch_cache.assert_not_called()
        assert scheduler._should_defer_for_cache_freshness(request) is True
        assert request.request_id in scheduler._cache_freshness_waits
        wait = scheduler._cache_freshness_waits[request.request_id]
        assert wait.store_request_id == "req-prev"
        assert wait.common_prefix == 3584

        future.done.return_value = True
        assert scheduler._should_defer_for_cache_freshness(request) is False
        scheduler._prepare_prefix_cache_for_request(request)
        scheduler.block_aware_cache.fetch_cache.assert_called_once()
        future.result.assert_not_called()

    def test_admission_defers_for_instant_follow_up_on_gdn_boundary_store(
        self, mock_model, mock_tokenizer
    ):
        """The live #3102 shape: 2875-token turn 2 vs a 2048-token boundary store."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        scheduler.config.paged_cache_block_size = 2048
        prompt = list(range(2875))

        future = MagicMock()
        future.done.return_value = False
        scheduler._inflight_store_futures["req-prev"] = future
        scheduler._inflight_store_info["req-prev"] = (
            scheduler_module._InflightStoreInfo(tokens=list(range(2048)))
        )

        request = Request(
            request_id="req-next",
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)

        assert scheduler._should_defer_for_cache_freshness(request) is True
        assert request.request_id in scheduler._cache_freshness_waits
        future.result.assert_not_called()

    @pytest.mark.parametrize(
        ("block_size", "prompt_len", "store_len", "expected"),
        [
            # Less than one 256-token block is restorable: nothing to wait for.
            (256, 3000, 200, False),
            # A 2000-token overlap never reaches the 2048 GDN boundary block.
            (2048, 3000, 2000, False),
            # Exactly one full block is restorable: wait.
            (256, 300, 256, True),
        ],
    )
    def test_admission_freshness_gate_requires_one_restorable_block(
        self, mock_model, mock_tokenizer, block_size, prompt_len, store_len, expected
    ):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        scheduler.config.paged_cache_block_size = block_size
        prompt = list(range(prompt_len))

        future = MagicMock()
        future.done.return_value = False
        scheduler._inflight_store_futures["req-prev"] = future
        scheduler._inflight_store_info["req-prev"] = (
            scheduler_module._InflightStoreInfo(tokens=list(range(store_len)))
        )

        request = Request(
            request_id="req-next",
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)

        assert scheduler._should_defer_for_cache_freshness(request) is expected
        assert (request.request_id in scheduler._cache_freshness_waits) is expected
        future.result.assert_not_called()

    def test_admission_freshness_gate_waits_for_sub_block_tail_on_stateful_model(
        self, mock_model, mock_tokenizer
    ):
        """A stateful model's tail-terminal block makes a sub-block prompt reusable.

        Below one block there is no grid match, so without the tail path the
        wait never fires and the repeat request looks up before the store's
        tail is registered, re-prefilling from scratch (the <block_size cliff).
        """
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        scheduler.config.paged_cache_block_size = 2048
        scheduler._boundary_snapshot_required = True
        prompt = list(range(786))

        future = MagicMock()
        future.done.return_value = False
        scheduler._inflight_store_futures["req-prev"] = future
        scheduler._inflight_store_info["req-prev"] = (
            scheduler_module._InflightStoreInfo(tokens=list(range(781)))
        )

        request = Request(
            request_id="req-next",
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)

        assert scheduler._should_defer_for_cache_freshness(request) is True
        assert request.request_id in scheduler._cache_freshness_waits
        future.result.assert_not_called()

    def test_admission_freshness_gate_skips_tail_not_covering_the_prompt(
        self, mock_model, mock_tokenizer
    ):
        """A store longer than the prompt cannot serve it from a tail block,
        unless the store also writes a shared prefix tail the prompt covers."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        scheduler.config.paged_cache_block_size = 2048
        scheduler._boundary_snapshot_required = True
        prompt = list(range(1000))

        future = MagicMock()
        future.done.return_value = False
        scheduler._inflight_store_futures["req-prev"] = future
        scheduler._inflight_store_info["req-prev"] = (
            scheduler_module._InflightStoreInfo(tokens=list(range(3149)))
        )

        request = Request(
            request_id="req-next",
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)

        assert scheduler._should_defer_for_cache_freshness(request) is False
        assert request.request_id not in scheduler._cache_freshness_waits
        scheduler._inflight_store_info["req-prev"].shared_prefix_len = 900
        assert scheduler._should_defer_for_cache_freshness(request) is True
        future.result.assert_not_called()

    @pytest.mark.parametrize(
        ("prompt_len", "overlap", "store_len", "expected"),
        [
            # A side-request sharing one 2048-token block with a 100K-token
            # store: the wait would dwarf the prefill it saves.
            (2300, 2048, 100_000, False),
            # Exactly 16x the restorable overlap still waits ...
            (2300, 2048, 16 * 2048, True),
            # ... one token past it does not.
            (2300, 2048, 16 * 2048 + 1, False),
            # Applies above 4K too: a 5K prompt reusing 4096 of a 100K store.
            (5000, 4096, 100_000, False),
        ],
    )
    def test_admission_freshness_gate_bounds_store_size_by_overlap(
        self, mock_model, mock_tokenizer, prompt_len, overlap, store_len, expected
    ):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        stored = list(range(store_len))
        # The prompt diverges from the stored sequence right after `overlap`.
        prompt = stored[:overlap] + list(range(10**6, 10**6 + prompt_len - overlap))

        future = MagicMock()
        future.done.return_value = False
        scheduler._inflight_store_futures["req-prev"] = future
        scheduler._inflight_store_info["req-prev"] = (
            scheduler_module._InflightStoreInfo(tokens=stored)
        )

        request = Request(
            request_id="req-next",
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)

        assert scheduler._should_defer_for_cache_freshness(request) is expected
        assert (request.request_id in scheduler._cache_freshness_waits) is expected
        future.result.assert_not_called()

    def test_admission_freshness_gate_filters_candidates_before_ranking(
        self, mock_model, mock_tokenizer
    ):
        """An oversized longest-overlap store must not veto a smaller eligible one."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        big_store = list(range(100_000))
        prompt = big_store[:2048] + list(range(10**6, 10**6 + 2300 - 2048))
        # Shares the first 1024 tokens with the prompt, then diverges.
        small_store = big_store[:1024] + list(range(2 * 10**6, 2 * 10**6 + 2300 - 1024))

        big_future = MagicMock()
        big_future.done.return_value = False
        small_future = MagicMock()
        small_future.done.return_value = False
        scheduler._inflight_store_futures["req-big"] = big_future
        scheduler._inflight_store_info["req-big"] = scheduler_module._InflightStoreInfo(
            tokens=big_store
        )
        scheduler._inflight_store_futures["req-small"] = small_future
        scheduler._inflight_store_info["req-small"] = (
            scheduler_module._InflightStoreInfo(tokens=small_store)
        )

        request = Request(
            request_id="req-next",
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)

        assert scheduler._should_defer_for_cache_freshness(request) is True
        wait = scheduler._cache_freshness_waits[request.request_id]
        assert wait.store_request_id == "req-small"
        assert wait.common_prefix == 1024
        big_future.result.assert_not_called()
        small_future.result.assert_not_called()

        # With the only eligible store already visible, nothing is left to wait on.
        scheduler._cache_freshness_waits.clear()
        small_future.done.return_value = True
        assert scheduler._should_defer_for_cache_freshness(request) is False
        assert request.request_id not in scheduler._cache_freshness_waits

    @pytest.mark.parametrize(
        "split,stateful,prompt_len,store_len,expected",
        [
            (True, True, 2048, 2048, False),
            (True, True, 4096, 4096, True),
            (True, True, 4096, 65536, False),
            (True, True, 2600, 2048, True),
            (True, True, 2600, 4096, True),
            (False, True, 2600, 4096, True),
            (False, True, 2048, 2048, False),
            (False, False, 2048, 2048, True),
        ],
    )
    def test_freshness_exact_hit_uses_generation_reusable_overlap(
        self,
        mock_model,
        mock_tokenizer,
        split,
        stateful,
        prompt_len,
        store_len,
        expected,
    ):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.config.paged_cache_block_size = 2048
        scheduler.block_aware_cache = MagicMock()
        scheduler._gdn_split_active = MagicMock(return_value=split)
        scheduler._boundary_snapshot_required = stateful
        request = Request(
            request_id="next",
            prompt=list(range(prompt_len)),
            sampling_params=SamplingParams(max_tokens=1),
        )
        scheduler.add_request(request)
        future = concurrent.futures.Future()
        scheduler._inflight_store_futures["previous"] = future
        scheduler._inflight_store_info["previous"] = (
            scheduler_module._InflightStoreInfo(tokens=list(range(store_len)))
        )

        assert scheduler._should_defer_for_cache_freshness(request) is expected

    def test_admission_defers_for_immediate_4k_boundary_store(
        self, mock_model, mock_tokenizer
    ):
        """A 4K repeat should wait for its 3584-token boundary snapshot."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        prompt = list(range(4096))

        future = MagicMock()
        future.done.return_value = False
        future.result.return_value = None
        scheduler._inflight_store_futures["req-prev"] = future
        scheduler._inflight_store_info["req-prev"] = (
            scheduler_module._InflightStoreInfo(tokens=list(range(3584)))
        )

        request = Request(
            request_id="req-next",
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)

        future.result.assert_not_called()
        scheduler.block_aware_cache.fetch_cache.assert_not_called()
        assert scheduler._should_defer_for_cache_freshness(request) is True
        assert request.request_id in scheduler._cache_freshness_waits

    def test_admission_does_not_defer_for_4k_store_below_relevance_ratio(
        self, mock_model, mock_tokenizer
    ):
        """The lower size gate must not make weakly related 4K stores wait."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        prompt = list(range(4096))

        future = MagicMock()
        future.done.return_value = False
        scheduler._inflight_store_futures["req-prev"] = future
        scheduler._inflight_store_info["req-prev"] = (
            scheduler_module._InflightStoreInfo(tokens=list(range(1024)))
        )

        request = Request(
            request_id="req-next",
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)

        assert scheduler._should_defer_for_cache_freshness(request) is False
        assert request.request_id not in scheduler._cache_freshness_waits
        future.result.assert_not_called()

    def test_admission_defers_for_relevant_store_during_active_work(
        self, mock_model, mock_tokenizer
    ):
        """Active decode/prefill rows should not skip a highly relevant store."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        prompt = list(range(9001))
        scheduler.block_aware_cache.fetch_cache.return_value = (None, prompt)
        scheduler.running["req-running"] = MagicMock()
        scheduler.prefilling.append(MagicMock())

        future = MagicMock()
        future.done.return_value = False
        future.result.return_value = None
        scheduler._inflight_store_futures["req-prev"] = future
        scheduler._inflight_store_info["req-prev"] = (
            scheduler_module._InflightStoreInfo(tokens=list(range(9000)))
        )

        request = Request(
            request_id="req-next",
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=16),
        )

        scheduler.add_request(request)

        future.result.assert_not_called()
        scheduler.block_aware_cache.fetch_cache.assert_not_called()
        assert scheduler._should_defer_for_cache_freshness(request) is True

    def test_schedule_waiting_defers_cache_freshness_without_blocking(
        self, mock_model, mock_tokenizer
    ):
        """Freshness waits must defer admission, not block scheduler execution."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        prompt = list(range(9001))

        future = MagicMock()
        future.done.return_value = False
        scheduler._inflight_store_futures["req-prev"] = future
        scheduler._inflight_store_info["req-prev"] = (
            scheduler_module._InflightStoreInfo(tokens=list(range(9000)))
        )
        scheduler._ensure_batch_generator = MagicMock()

        request = Request(
            request_id="req-next",
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=16),
        )
        scheduler.add_request(request)

        scheduled, rejected = scheduler._schedule_waiting()

        assert scheduled == []
        assert rejected == []
        assert list(scheduler.waiting) == [request]
        assert request.request_id in scheduler._cache_freshness_waits
        future.result.assert_not_called()
        scheduler.block_aware_cache.fetch_cache.assert_not_called()
        scheduler._ensure_batch_generator.assert_not_called()

    @pytest.mark.parametrize(
        "waiter_keys",
        [{}, {"vlm_image_hash": "image-b", "vlm_cache_key_start": 4096}],
        ids=["text-waiter", "image-waiter"],
    )
    def test_schedule_waiting_defers_prompt_sharing_a_live_prefill(
        self, mock_model, mock_tokenizer, waiter_keys
    ):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        scheduler.block_aware_cache.fetch_cache.return_value = (None, [])
        scheduler.batch_generator = MagicMock()
        scheduler.batch_generator.insert.return_value = [42]
        scheduler._ensure_batch_generator = MagicMock()
        shared = list(range(4096))
        producer, waiter, other = (
            Request(
                request_id=rid,
                prompt=tokens,
                sampling_params=SamplingParams(max_tokens=16),
                **keys,
            )
            for rid, tokens, keys in (
                ("producer", shared + [1], {}),
                ("waiter", shared + [2], waiter_keys),
                ("other", [7], {}),
            )
        )
        for request in (producer, waiter, other):
            scheduler.add_request(request)
        scheduler.waiting.remove(producer)
        scheduler._prefill_states["producer"] = MagicMock(
            request=producer, base_size=0, tokens_processed=1024
        )

        scheduled, _ = scheduler._schedule_waiting()

        assert scheduled == [other]
        assert list(scheduler.waiting) == [waiter]
        assert [
            call.args[0]
            for call in scheduler.block_aware_cache.fetch_cache.call_args_list
        ] == ["other"]

    @pytest.mark.parametrize(
        "stored_keys, request_keys, defers",
        [
            (
                {"extra_keys": ("image-a",), "extra_key_token_start": 0},
                {"vlm_image_hash": "image-b", "vlm_cache_key_start": 0},
                False,
            ),
            (
                {},
                {
                    "vlm_image_hash": "image-b",
                    "vlm_cache_key_start": 9000,
                    "vlm_cache_key_ranges": [(9000, "image-b")],
                },
                True,
            ),
            (
                {"extra_key_ranges": [(100, ("image-a",))]},
                {
                    "vlm_image_hash": "image-ab",
                    "vlm_cache_key_start": 100,
                    "vlm_cache_key_ranges": [(100, "image-a"), (9000, "image-ab")],
                },
                True,
            ),
        ],
        ids=["different-image", "text-then-image", "image-then-second-image"],
    )
    def test_admission_defers_only_for_key_compatible_inflight_store(
        self, mock_model, mock_tokenizer, stored_keys, request_keys, defers
    ):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        prompt = list(range(9001))
        scheduler.block_aware_cache.fetch_cache.return_value = (None, prompt)

        future = MagicMock()
        future.done.return_value = False
        scheduler._inflight_store_futures["req-prev"] = future
        scheduler._inflight_store_info["req-prev"] = (
            scheduler_module._InflightStoreInfo(tokens=list(range(9000)), **stored_keys)
        )

        request = Request(
            request_id="req-next",
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=16),
            **request_keys,
        )

        scheduler.add_request(request)

        future.result.assert_not_called()
        assert scheduler._should_defer_for_cache_freshness(request) is defers
        scheduler._prepare_prefix_cache_for_request(request)
        scheduler.block_aware_cache.fetch_cache.assert_called_once()

    def test_async_store_cache_worker_forwards_hot_cache_write_back_flag(
        self, mock_model, mock_tokenizer
    ):
        """The async store worker must pass pressure mode to store_cache."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        scheduler.block_aware_cache.store_cache.return_value = None
        scheduler.paged_cache_manager = MagicMock()
        scheduler.paged_cache_manager.detach_block_table.return_value = None

        with patch("omlx.scheduler._safe_sync_stream"):
            scheduler._async_store_cache_worker(
                "req-store",
                [1, 2, 3, 4],
                [],
                None,
                None,
                None,
                None,
                None,
                hot_cache_write_back=False,
            )

        scheduler.block_aware_cache.store_cache.assert_called_once_with(
            "req-store",
            [1, 2, 3, 4],
            [],
            model_cache_config=None,
            boundary_snapshots=None,
            extra_keys=None,
            extra_key_token_start=None,
            extra_key_ranges=None,
            hot_cache_write_back=False,
            cache_token_start=None,
            _store_tail_terminal=False,
        )

    def test_async_store_cache_worker_propagates_failure_and_cleans_partial_state(
        self, mock_model, mock_tokenizer
    ):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        scheduler.block_aware_cache.store_cache.side_effect = OSError("disk full")
        scheduler.paged_cache_manager = MagicMock()
        table = SimpleNamespace(block_ids=[3, 4])
        scheduler.paged_cache_manager.detach_block_table.return_value = table

        with patch("omlx.scheduler._safe_sync_stream"), pytest.raises(
            OSError, match="disk full"
        ):
            scheduler._async_store_cache_worker(
                "req-store", [1, 2], [], None, None, None, None, None
            )

        scheduler.paged_cache_manager.release_for_eviction.assert_called_once_with(
            [3, 4]
        )
        scheduler.block_aware_cache.clear_request_entry.assert_called_once_with(
            "req-store"
        )

    def test_async_store_cache_worker_drops_paged_block_table(
        self, mock_model, mock_tokenizer
    ):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        paged = PagedCacheManager(
            block_size=4, max_blocks=10, model_name="test-model", initial_blocks=10
        )
        scheduler.paged_cache_manager = paged
        scheduler.block_aware_cache = MagicMock()
        scheduler.block_aware_cache.store_cache.side_effect = (
            lambda request_id, *args, **kwargs: paged.create_block_table(request_id)
        )

        with patch("omlx.scheduler._safe_sync_stream"):
            scheduler._async_store_cache_worker(
                "req-store", [1, 2], [], None, None, None, None, None
            )

        assert paged.request_tables == {}

    def test_async_store_cache_worker_forwards_tail_terminal_flag(
        self, mock_model, mock_tokenizer
    ):
        """The tail flag follows the provider only when the sequence ends on it."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        scheduler.block_aware_cache.store_cache.return_value = None
        scheduler.paged_cache_manager = MagicMock()
        scheduler.paged_cache_manager.detach_block_table.return_value = None
        provider = scheduler_module._BoundarySnapshotProvider(
            None, "req-store", [], {}, tail_terminal_token_count=4
        )

        with patch("omlx.scheduler._safe_sync_stream"):
            scheduler._async_store_cache_worker(
                "req-store", [1, 2, 3, 4], [], None, provider, None, None, None
            )
            scheduler._async_store_cache_worker(
                "req-store", [1, 2, 3, 4, 5], [], None, provider, None, None, None
            )

        calls = scheduler.block_aware_cache.store_cache.call_args_list
        assert calls[0].kwargs["_store_tail_terminal"] is True
        assert calls[1].kwargs["_store_tail_terminal"] is False


class TestSchedulerAbortRequest:
    """Tests for Scheduler.abort_request() (deferred abort pattern)."""

    def test_abort_enqueues_request(self, mock_model, mock_tokenizer):
        """Test abort_request() enqueues for deferred processing."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        request = Request(
            request_id="test-001",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        scheduler.add_request(request)

        result = scheduler.abort_request("test-001")

        # abort_request always returns True (enqueue is always successful)
        assert result is True
        # Request should still be in waiting (not yet processed)
        assert "test-001" in scheduler._pending_abort_ids

    def test_abort_waiting_request(self, mock_model, mock_tokenizer):
        """Test aborting a waiting request via deferred processing."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        request = Request(
            request_id="test-001",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        scheduler.add_request(request)

        scheduler.abort_request("test-001")
        scheduler._process_pending_aborts()

        assert request.status == RequestStatus.FINISHED_ABORTED
        assert request not in scheduler.waiting
        assert "test-001" in scheduler.finished_req_ids

    def test_abort_active_specprefill_restores_rope(self, mock_model, mock_tokenizer):
        """Aborting the active specprefill request restores RoPE (#766).

        Aborted requests never flow through _cleanup_finished, so the abort
        path itself must clear the wrapper and the active id, otherwise the
        specprefill guard defers all other requests forever.
        """
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        original_rope = MagicMock()
        layer = MagicMock()
        layer.self_attn = MagicMock()
        layer.self_attn.rope = _OffsetAdjustedRoPE(original_rope, adjustment=50)
        mock_model.layers = [layer]

        request = Request(
            request_id="test-001",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        scheduler.add_request(request)
        scheduler._specprefill_active_request_id = "test-001"

        scheduler.abort_request("test-001")
        scheduler._process_pending_aborts()

        assert scheduler._specprefill_active_request_id is None
        assert layer.self_attn.rope is original_rope

    def _start_specprefill_decode(self, scheduler, mock_model):
        """Put one request in decode with its offset RoPE installed."""
        original_rope = MagicMock()
        layer = MagicMock()
        layer.self_attn.rope = _OffsetAdjustedRoPE(original_rope, adjustment=50)
        mock_model.layers = [layer]
        request = Request(
            request_id="sp",
            prompt="Hello",
            sampling_params=SamplingParams(),
            prompt_token_ids=[1],
            num_prompt_tokens=1,
            status=RequestStatus.RUNNING,
        )
        scheduler.running["sp"] = request
        scheduler.requests["sp"] = request
        scheduler._specprefill_active_request_id = "sp"
        return request, layer, original_rope

    def test_fail_all_requests_releases_active_specprefill(
        self, mock_model, mock_tokenizer
    ):
        """An engine-loop failure must not leave later requests deferred."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        _, layer, original_rope = self._start_specprefill_decode(scheduler, mock_model)

        assert scheduler.fail_all_requests() == ["sp"]

        assert scheduler._specprefill_active_request_id is None
        assert layer.self_attn.rope is original_rope

    def test_cache_corruption_retry_readmits_active_specprefill(
        self, mock_model, mock_tokenizer
    ):
        """The re-queued request must not be deferred by its own SpecPrefill id."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        request, layer, original_rope = self._start_specprefill_decode(
            scheduler, mock_model
        )
        batch_generator = MagicMock()
        batch_generator.next_generated.side_effect = TypeError(
            "'NoneType' object is not subscriptable"
        )
        batch_generator.insert.return_value = [42]
        scheduler.batch_generator = batch_generator

        scheduler.step()

        assert layer.self_attn.rope is original_rope
        assert list(scheduler.waiting) == [request]
        # Recovery drops the batch generator; reinstall the stub for re-admission.
        scheduler.batch_generator = batch_generator
        scheduler._ensure_batch_generator = MagicMock()
        scheduled, _ = scheduler._schedule_waiting()
        assert scheduled == [request]

    def test_specprefill_deferred_while_plain_request_decoding(
        self, mock_model, mock_tokenizer
    ):
        """The model-wide offset RoPE must not reach live decode rows."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        plain = Request(
            request_id="plain",
            prompt="Hi",
            sampling_params=SamplingParams(),
            prompt_token_ids=[1],
            num_prompt_tokens=1,
            status=RequestStatus.RUNNING,
        )
        scheduler.running["plain"] = plain
        scheduler.requests["plain"] = plain

        spec = Request(
            request_id="sp",
            prompt="Long prompt",
            sampling_params=SamplingParams(),
        )
        spec.specprefill_indices = [0, 1, 2]
        scheduler.requests["sp"] = spec
        scheduler.waiting.append(spec)

        scheduled, _ = scheduler._schedule_waiting()

        assert scheduled == []
        assert list(scheduler.waiting) == [spec]

    def test_abort_nonexistent_request(self, mock_model, mock_tokenizer):
        """Test aborting a non-existent request is silently ignored."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        result = scheduler.abort_request("nonexistent")
        # Enqueue always succeeds
        assert result is True
        # Processing a non-existent abort is a no-op
        scheduler._process_pending_aborts()

    def test_abort_sets_finish_reason(self, mock_model, mock_tokenizer):
        """Test aborting sets correct finish reason."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        request = Request(
            request_id="test-001",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        scheduler.add_request(request)
        scheduler.abort_request("test-001")
        scheduler._process_pending_aborts()

        assert request.get_finish_reason() == "abort"

    def test_abort_running_request_removes_from_batch(self, mock_model, mock_tokenizer):
        """Abort must remove active UID from BatchGenerator."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        request = Request(
            request_id="req-run",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1]
        request.num_prompt_tokens = 1
        request.status = RequestStatus.RUNNING

        uid = 7
        scheduler.requests["req-run"] = request
        scheduler.running["req-run"] = request
        scheduler.request_id_to_uid["req-run"] = uid
        scheduler.uid_to_request_id[uid] = "req-run"

        scheduler.batch_generator = MagicMock()
        scheduler.batch_generator.active_batch = MagicMock(uids=[uid])

        scheduler.abort_request("req-run")
        scheduler._process_pending_aborts()

        scheduler.batch_generator.remove.assert_called_once_with([uid])

    def test_abort_running_request_always_calls_remove(
        self, mock_model, mock_tokenizer
    ):
        """Abort always calls remove() — BatchGenerator handles unknown UIDs."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        request = Request(
            request_id="req-run-missing",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1]
        request.num_prompt_tokens = 1
        request.status = RequestStatus.RUNNING

        uid = 8
        scheduler.requests["req-run-missing"] = request
        scheduler.running["req-run-missing"] = request
        scheduler.request_id_to_uid["req-run-missing"] = uid
        scheduler.uid_to_request_id[uid] = "req-run-missing"

        scheduler.batch_generator = MagicMock()

        scheduler.abort_request("req-run-missing")
        scheduler._process_pending_aborts()

        scheduler.batch_generator.remove.assert_called_once_with([uid])

    def test_abort_vlm_mtp_request_clears_active_generator(
        self, mock_model, mock_tokenizer
    ):
        """Aborting negative vlm_mtp UIDs must release the serialized drafter."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        request = Request(
            request_id="req-vlm-mtp",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1]
        request.num_prompt_tokens = 1
        request.status = RequestStatus.RUNNING

        class ClosableGenerator:
            closed = False

            def __next__(self):
                return 1

            def close(self):
                self.closed = True

        generator = ClosableGenerator()
        uid = -1
        scheduler.requests[request.request_id] = request
        scheduler.running[request.request_id] = request
        scheduler.request_id_to_uid[request.request_id] = uid
        scheduler.uid_to_request_id[uid] = request.request_id
        scheduler._vlm_mtp_active[uid] = _VLMMTPDecodeState(
            generator=generator,
            request=request,
            prompt_cache=[],
            sampler=MagicMock(),
            state_machine=MagicMock(),
            max_tokens=16,
        )
        scheduler.batch_generator = MagicMock()

        scheduler.abort_request(request.request_id)
        scheduler._process_pending_aborts()

        assert uid not in scheduler._vlm_mtp_active
        assert generator.closed is True
        scheduler.batch_generator.remove.assert_not_called()

    def test_abort_cleans_all_scheduler_state(self, mock_model, mock_tokenizer):
        """Abort must clean running, uid mappings, and requests dict.

        Regression test: previously _cleanup_request (engine_core) removed
        the request from self.requests before the deferred abort ran,
        causing _do_abort_request to early-return and leave ghost state
        in running/uid mappings/active batch.
        """
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        request = Request(
            request_id="req-ghost",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1]
        request.num_prompt_tokens = 1
        request.status = RequestStatus.RUNNING

        uid = 10
        scheduler.requests["req-ghost"] = request
        scheduler.running["req-ghost"] = request
        scheduler.request_id_to_uid["req-ghost"] = uid
        scheduler.uid_to_request_id[uid] = "req-ghost"

        scheduler.batch_generator = MagicMock()
        scheduler.batch_generator.active_batch = MagicMock(uids=[uid])

        scheduler.abort_request("req-ghost")
        scheduler._process_pending_aborts()

        # All scheduler state must be cleaned
        assert "req-ghost" not in scheduler.running
        assert "req-ghost" not in scheduler.requests
        assert "req-ghost" not in scheduler.request_id_to_uid
        assert uid not in scheduler.uid_to_request_id

    def test_abort_schedules_deferred_metal_clear(self, mock_model, mock_tokenizer):
        """_do_abort_request must schedule the deferred Metal clear.

        Aborts free KV/activation arrays into MLX's buffer pool just like
        normal finishes. Without the deferred clear, an abort burst followed
        by idle leaves the pooled bytes resident until the next
        admission-time or enforcer reclaim (#2179 residue).
        """
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        request = Request(
            request_id="req-abort-clear",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1]
        request.num_prompt_tokens = 1
        request.status = RequestStatus.RUNNING

        scheduler.requests["req-abort-clear"] = request
        scheduler.running["req-abort-clear"] = request

        with patch("omlx.scheduler.mx") as mock_mx:
            assert scheduler._do_abort_request("req-abort-clear") is True
            # Not cleared immediately -- deferred to avoid the IOKit race.
            mock_mx.clear_cache.assert_not_called()
        assert scheduler._deferred_clear_at == (
            scheduler._step_counter + Scheduler._DEFERRED_CLEAR_DELAY
        )
        # The pending clear counts as work so the idle engine loop keeps
        # stepping until it fires.
        assert scheduler.has_requests() is True

    def test_abort_defers_cleanup_while_async_store_is_pending(
        self, mock_model, mock_tokenizer
    ):
        """Abort must not delete snapshots still owned by store_cache."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        request = Request(
            request_id="req-store-pending",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        request.set_finished(RequestStatus.FINISHED_STOPPED)
        scheduler.requests[request.request_id] = request

        future = concurrent.futures.Future()
        scheduler._inflight_store_futures[request.request_id] = future
        scheduler._pending_async_removes.append(
            (123, request.request_id, future)
        )
        snapshot_store = MagicMock()
        scheduler._boundary_snapshot_store = snapshot_store
        scheduler.block_aware_cache = MagicMock()

        assert scheduler._do_abort_request(request.request_id) is False
        assert request.request_id in scheduler.requests
        snapshot_store.cleanup_request.assert_not_called()
        scheduler.block_aware_cache.clear_request_entry.assert_not_called()

        future.set_result(None)
        assert scheduler._drain_pending_async_removes() is True
        snapshot_store.cleanup_request.assert_called_once_with(request.request_id)
        assert request.request_id not in scheduler.requests


class TestPrefillAbortInterrupt:
    """Tests for prefill abort interrupt via _check_pending_aborts_for_uids."""

    def test_check_pending_aborts_returns_aborted_uids(
        self, mock_model, mock_tokenizer
    ):
        """_check_pending_aborts_for_uids returns UIDs with pending aborts."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        # Set up UID mapping
        scheduler.uid_to_request_id[0] = "req-a"
        scheduler.uid_to_request_id[1] = "req-b"
        scheduler._pending_abort_ids.add("req-a")

        result = scheduler._check_pending_aborts_for_uids([0, 1])
        assert result == [0]

    def test_check_pending_aborts_empty_when_no_aborts(
        self, mock_model, mock_tokenizer
    ):
        """Returns empty list when no pending aborts."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.uid_to_request_id[0] = "req-a"

        result = scheduler._check_pending_aborts_for_uids([0])
        assert result == []

    @pytest.mark.parametrize("step, clears", [(2, 2), (3, 1)])
    def test_external_prefill_abort_reclaims_metal_before_raise(
        self, mock_model, mock_tokenizer, step, clears
    ):
        """Aborted external prefill must clear transients before unwinding."""
        from omlx.scheduler import _PrefillAbortedError

        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(prefill_step_size=step),
        )
        request = Request(
            request_id="req-prefill-abort",
            prompt=[1, 2, 3],
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1, 2, 3]
        request.num_prompt_tokens = 3
        cache = [SimpleNamespace(state=mx.array([0]))]

        uid = 42
        scheduler.request_id_to_uid[request.request_id] = uid
        scheduler.uid_to_request_id[uid] = request.request_id
        scheduler._pending_abort_ids.add(request.request_id)

        with (
            patch.object(scheduler_module, "_sync_and_clear_cache") as clear_cache,
            patch.object(mx, "get_cache_memory", return_value=0),
        ):
            with pytest.raises(_PrefillAbortedError):
                scheduler._do_external_prefill(
                    request,
                    request.prompt_token_ids,
                    cache,
                )

        assert clear_cache.call_args_list == [call(scheduler._stream)] * clears
        assert request._prefill_saved_rope_deltas is None

    def test_prefill_abort_cleanup_removes_temp_uid_and_pending_abort(
        self, mock_model, mock_tokenizer
    ):
        """Schedule-time prefill aborts must not leave orphan scheduler state."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        request = Request(
            request_id="req-clean-prefill-abort",
            prompt=[1, 2, 3],
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1, 2, 3]
        request.num_prompt_tokens = 3
        scheduler.requests[request.request_id] = request

        temp_uid = id(request)
        scheduler.request_id_to_uid[request.request_id] = temp_uid
        scheduler.uid_to_request_id[temp_uid] = request.request_id
        scheduler._pending_abort_ids.add(request.request_id)

        scheduler._cleanup_prefill_abort_request(request, temp_uid=temp_uid)

        assert request.status == RequestStatus.FINISHED_ABORTED
        assert request.request_id not in scheduler.requests
        assert request.request_id not in scheduler.request_id_to_uid
        assert temp_uid not in scheduler.uid_to_request_id
        assert request.request_id not in scheduler._pending_abort_ids

    def test_prefill_aborted_error_resets_batch_generator(
        self, mock_model, mock_tokenizer
    ):
        """_PrefillAbortedError in step() resets batch_generator to None."""
        from omlx.scheduler import _PrefillAbortedError

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.batch_generator = MagicMock()

        # Make next_generated() raise _PrefillAbortedError
        # (simulates abort during external prefill in _schedule_waiting)
        scheduler.batch_generator.next_generated.side_effect = _PrefillAbortedError(
            [0], 1024
        )
        # Need running requests for next_generated() to be called
        request = Request(
            request_id="req-prefill",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1]
        request.num_prompt_tokens = 1
        request.status = RequestStatus.RUNNING
        scheduler.running["req-prefill"] = request
        scheduler.requests["req-prefill"] = request

        output = scheduler.step()

        # batch_generator should be reset
        assert scheduler.batch_generator is None
        # Request should be moved back to waiting
        assert "req-prefill" not in scheduler.running
        assert len(scheduler.waiting) > 0


class TestSchedulerQueryMethods:
    """Tests for Scheduler query methods."""

    def test_has_requests_empty(self, mock_model, mock_tokenizer):
        """Test has_requests() returns False when empty."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        assert scheduler.has_requests() is False

    def test_has_requests_with_waiting(self, mock_model, mock_tokenizer):
        """Test has_requests() returns True with waiting requests."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        request = Request(
            request_id="test-001",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        scheduler.add_request(request)
        assert scheduler.has_requests() is True

    def test_has_requests_with_pending_async_cleanup(self, mock_model, mock_tokenizer):
        """Async store-cache cleanup keeps the scheduler stepping."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        future = concurrent.futures.Future()
        scheduler._pending_async_removes.append((123, "req-cleanup", future))

        assert scheduler.has_requests() is True

    def test_has_requests_with_pending_idle_reclaim(self, mock_model, mock_tokenizer):
        """A pending idle reclaim counts as work for the engine loop.

        Without this the loop stops calling step() once the queues drain,
        and an enforcer-requested reclaim that arrived during the last busy
        steps strands forever (issue 2179's wedge).
        """
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        assert scheduler.has_requests() is False

        scheduler.request_idle_reclaim()

        assert scheduler.has_requests() is True

    def test_has_requests_with_pending_pressure_clear(self, mock_model, mock_tokenizer):
        """A pending hard-pressure clear counts as work for the engine loop."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        assert scheduler.has_requests() is False

        scheduler.request_pressure_reclaim()

        assert scheduler.has_requests() is True

    def test_pressure_clear_drains_under_load(self, mock_model, mock_tokenizer):
        """The pressure clear is consumed even while the scheduler is busy.

        This is the under-load complement of the idle-gated reclaim: a busy
        server never reaches the idle drain, so this flag must be consumed
        regardless of queue state. It feeds the step-boundary
        _sync_and_clear_cache, which synchronizes in-flight work before
        clearing (the same ordering the periodic clear relies on).
        """
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        request = Request(
            request_id="busy-req",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        scheduler.running[request.request_id] = request

        scheduler.request_pressure_reclaim()

        assert scheduler._consume_pressure_clear() is True
        assert scheduler._pending_pressure_clear is False
        # One-shot: no re-fire without a new enforcer request.
        assert scheduler._consume_pressure_clear() is False

    @pytest.mark.parametrize("rows", [2, 3, 4])
    def test_row_local_decode_reclaims_only_at_soft_limit(
        self, mock_model, mock_tokenizer, monkeypatch, rows
    ):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._prefill_memory_guard = True
        scheduler._memory_limit_bytes = 36 * 1024**3
        pool = scheduler._CHUNK_BACKPRESSURE_FLOOR_BYTES
        active = scheduler._memory_limit_bytes - pool
        local = SimpleNamespace(_omlx_row_local_kv=True)
        batch = SimpleNamespace(uids=list(range(rows)), prompt_cache=[object(), local])
        scheduler.batch_generator = SimpleNamespace(_generation_batch=batch)
        monkeypatch.setattr(mx, "get_cache_memory", lambda: pool)
        monkeypatch.setattr(mx, "get_active_memory", lambda: active)

        assert scheduler._row_local_decode_needs_clear()
        assert not scheduler._consume_pressure_clear()
        scheduler._schedule_deferred_metal_clear()
        assert not scheduler._row_local_decode_needs_clear()
        scheduler._deferred_clear_at = None
        active -= 1
        assert not scheduler._row_local_decode_needs_clear()
        active += 2
        pool -= 1
        assert not scheduler._row_local_decode_needs_clear()
        pool += 1
        local._omlx_row_local_kv = False
        assert not scheduler._row_local_decode_needs_clear()
        local._omlx_row_local_kv = True
        batch.uids = [0]
        assert not scheduler._row_local_decode_needs_clear()
        batch.uids = [0, 1]
        scheduler._prefill_memory_guard = False
        assert not scheduler._row_local_decode_needs_clear()

    def _install_reclaim_probe(self, scheduler):
        """Stub the Metal-touching reclaim internals; return the call log."""
        calls = []

        def fake_reclaim():
            calls.append(True)
            return 1 * 1024**3

        scheduler._current_usage_bytes = lambda: 2 * 1024**3
        scheduler._reclaim_prefill_headroom = fake_reclaim
        return calls

    @pytest.mark.parametrize("busy_queue", ["waiting", "prefilling", "running"])
    def test_busy_scheduler_defers_idle_reclaim(
        self, busy_queue, mock_model, mock_tokenizer
    ):
        """A reclaim request landing on a busy scheduler is deferred, not lost.

        The enforcer only re-issues the request at hard pressure, so a
        consumed-while-busy flag can never be replayed — the drain must keep
        it pending until an idle step (issue 2179). Every busy arm matters:
        clearing Metal buffers during an active decode or prefill is the #300
        crash class, so none of the three may be dropped from the gate.
        """
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        calls = self._install_reclaim_probe(scheduler)
        request = Request(
            request_id="busy-req",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        if busy_queue == "running":
            scheduler.running[request.request_id] = request
        else:
            getattr(scheduler, busy_queue).append(request)

        scheduler.request_idle_reclaim()
        scheduler._process_pending_reclaim()

        # Never clears Metal buffers while work exists, and the request
        # must survive the busy drain.
        assert calls == []
        assert scheduler._pending_reclaim_request is True

        # First idle step performs the reclaim and retires the request.
        if busy_queue == "running":
            scheduler.running.clear()
        else:
            getattr(scheduler, busy_queue).clear()
        scheduler._process_pending_reclaim()

        assert len(calls) == 1
        assert scheduler._pending_reclaim_request is False
        assert scheduler.has_requests() is False

    def test_failing_reclaim_does_not_refire(self, mock_model, mock_tokenizer):
        """A raising reclaim is contained and retired, never retried.

        The flag must be cleared before the reclaim runs and the exception
        must not escape step(): this can be the first step after an
        engine-loop error recovery with Metal already in an error state
        (#435), and a re-firing failure would turn that into an infinite
        error cycle.
        """
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        attempts = []

        def broken_reclaim():
            attempts.append(True)
            raise RuntimeError("Metal in error state")

        scheduler._current_usage_bytes = lambda: 2 * 1024**3
        scheduler._reclaim_prefill_headroom = broken_reclaim

        scheduler.request_idle_reclaim()
        scheduler.step()

        assert len(attempts) == 1
        assert scheduler._pending_reclaim_request is False

        # The failure is spent: no re-attempt on later steps.
        scheduler.step()
        assert len(attempts) == 1

    def test_idle_reclaim_drains_via_step(self, mock_model, mock_tokenizer):
        """step() on an idle scheduler executes a pending reclaim exactly once."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        calls = self._install_reclaim_probe(scheduler)

        scheduler.request_idle_reclaim()
        scheduler.step()

        assert len(calls) == 1
        assert scheduler._pending_reclaim_request is False

        # A second step must not re-fire the retired request.
        scheduler.step()
        assert len(calls) == 1

    def test_kept_turn_cache_is_released_after_ten_idle_minutes(
        self, mock_model, mock_tokenizer, monkeypatch
    ):
        now = 1000.0
        monkeypatch.setattr(scheduler_module.time, "monotonic", lambda: now)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        request = Request(
            request_id="turn", prompt="Hello", sampling_params=SamplingParams()
        )
        live = KVCache()
        live.update_and_fetch(mx.zeros((1, 1, 2, 4)), mx.zeros((1, 1, 2, 4)))
        scheduler._keep_turn_cache({"turn"}, request, [1, 2], [{}], [live])

        now += 599
        assert scheduler.has_requests() is False
        scheduler.step()
        assert scheduler.holds_kept_turn_cache is True

        now += 1
        assert scheduler.has_requests() is True
        scheduler.step()
        assert scheduler.holds_kept_turn_cache is False
        assert scheduler.has_requests() is False

    def test_get_num_waiting(self, mock_model, mock_tokenizer):
        """Test get_num_waiting() returns correct count."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        assert scheduler.get_num_waiting() == 0

        for i in range(3):
            request = Request(
                request_id=f"test-{i}",
                prompt=f"Prompt {i}",
                sampling_params=SamplingParams(),
            )
            scheduler.add_request(request)

        assert scheduler.get_num_waiting() == 3

    def test_get_num_running(self, mock_model, mock_tokenizer):
        """Test get_num_running() returns correct count."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        assert scheduler.get_num_running() == 0

        # Manually add to running for testing
        request = Request(
            request_id="test-001",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        scheduler.running["test-001"] = request

        assert scheduler.get_num_running() == 1

    def test_get_request(self, mock_model, mock_tokenizer):
        """Test get_request() returns correct request."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        request = Request(
            request_id="test-001",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        scheduler.add_request(request)

        retrieved = scheduler.get_request("test-001")
        assert retrieved is request

    def test_get_request_nonexistent(self, mock_model, mock_tokenizer):
        """Test get_request() returns None for nonexistent request."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        assert scheduler.get_request("nonexistent") is None


class TestSchedulerStatistics:
    """Tests for Scheduler.get_stats()."""

    def test_get_stats_initial(self, mock_model, mock_tokenizer):
        """Test get_stats() returns correct initial values."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        stats = scheduler.get_stats()

        assert stats["num_waiting"] == 0
        assert stats["num_running"] == 0
        assert stats["num_requests_processed"] == 0
        assert stats["total_prompt_tokens"] == 0
        assert stats["total_completion_tokens"] == 0

    def test_get_stats_with_requests(self, mock_model, mock_tokenizer):
        """Test get_stats() reflects added requests."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        for i in range(3):
            request = Request(
                request_id=f"test-{i}",
                prompt=f"Prompt {i}",
                sampling_params=SamplingParams(),
            )
            scheduler.add_request(request)

        stats = scheduler.get_stats()

        assert stats["num_waiting"] == 3
        assert stats["num_running"] == 0

    @pytest.mark.parametrize("offload", [False, True])
    def test_moe_offload_enables_qwen4_wide_prefill_without_nax(
        self, mock_model, mock_tokenizer, offload
    ):
        """On a 24 GB host without NAX, the wide qwen4 step needs offload."""
        from omlx.custom_kernels.attention import fast

        mock_model.config.model_type = "qwen4_exp_text"
        with (
            patch.object(fast, "is_native_available", return_value=True),
            patch.object(fast, "has_symbol", return_value=True),
            patch("omlx.custom_kernels.nax.is_nax_available", return_value=False),
            patch("omlx.settings.get_system_memory", return_value=24 * 1024**3),
        ):
            scheduler = Scheduler(
                model=mock_model,
                tokenizer=mock_tokenizer,
                config=SchedulerConfig(moe_offload_active=offload),
            )
        expected = scheduler_module._QWEN4_WIDE_PREFILL_STEP if offload else 0
        assert scheduler._qwen4_wide_prefill_step == expected

    @pytest.mark.parametrize("nax", [False, True])
    def test_mistral_large5_wide_prefill_needs_tensor_units(
        self, mock_model, mock_tokenizer, nax
    ):
        mock_model.config.model_type = "mistral_large5"
        with patch("omlx.custom_kernels.nax.is_nax_available", return_value=nax):
            scheduler = Scheduler(
                model=mock_model,
                tokenizer=mock_tokenizer,
                config=SchedulerConfig(prefill_step_size=2048),
            )
        expected = scheduler_module._MISTRAL5_WIDE_PREFILL_STEP if nax else 0
        assert scheduler._qwen4_wide_prefill_step == expected
        assert scheduler._prefill_step_size_for_progress(0, 100_000) == (
            expected or 2048
        )

    def test_offload_slots_released_for_a_lone_prefill_until_decode(
        self, mock_model, mock_tokenizer
    ):
        """Slots are released only while no other request runs on the engine,
        and the next decode step restores them once, whatever its batch width.
        Both get a reclaim on the scheduler's stream."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        release = MagicMock(return_value=3 * 1024**3)
        scheduler.moe_offload_release = release
        scheduler.moe_offload_restore = MagicMock()
        scheduler._reclaim_prefill_headroom = MagicMock()
        scheduler.running["decoding"] = MagicMock()
        assert scheduler.release_moe_offload_slots("prefilling", 2 * 1024**3) == 0
        release.assert_not_called()
        del scheduler.running["decoding"]
        assert (
            scheduler.release_moe_offload_slots("prefilling", 2 * 1024**3)
            == 3 * 1024**3
        )
        release.assert_called_once()
        need, reclaim = release.call_args.args
        assert need == 2 * 1024**3
        scheduler._reclaim_prefill_headroom.assert_called_once()
        with patch.object(scheduler_module, "_sync_and_clear_cache") as clear:
            reclaim()
        clear.assert_called_once_with(scheduler._stream)

        scheduler._schedule_waiting = MagicMock(return_value=([], []))
        scheduler._process_batch_responses = MagicMock(return_value=([], set()))
        scheduler._cleanup_finished = MagicMock()
        scheduler.running = {f"row-{i}": MagicMock() for i in range(9)}
        scheduler.batch_generator = MagicMock()
        for _ in range(2):
            scheduler.batch_generator.next_generated.return_value = iter([])
            scheduler.step()
        scheduler.moe_offload_restore.assert_called_once()
        (reclaim,) = scheduler.moe_offload_restore.call_args.args
        with patch.object(scheduler_module, "_sync_and_clear_cache") as clear:
            reclaim()
        clear.assert_called_once_with(scheduler._stream)

    def test_a_failed_offload_release_still_marks_slots_for_restore(
        self, mock_model, mock_tokenizer
    ):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.moe_offload_release = MagicMock(side_effect=RuntimeError)
        with pytest.raises(RuntimeError):
            scheduler.release_moe_offload_slots("prefilling", 1000)
        assert scheduler._moe_offload_slots_released is True


class TestSchedulerReset:
    """Tests for Scheduler reset methods."""

    def test_dropped_generator_keeps_wired_limit_for_other_models(
        self, mock_model, mock_tokenizer, monkeypatch
    ):
        """Unloading one model must not unwire a model still serving (#5165)."""
        small = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        large = Scheduler(model=type(mock_model)(), tokenizer=mock_tokenizer)
        recommended = 64 * 1024**3
        limit = {"bytes": 0}

        def set_wired_limit(value):
            previous, limit["bytes"] = limit["bytes"], value
            return previous

        monkeypatch.setattr(mx, "set_wired_limit", set_wired_limit)
        monkeypatch.setattr(mx, "synchronize", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            mx,
            "device_info",
            lambda: {"max_recommended_working_set_size": recommended},
        )

        small._ensure_batch_generator(SamplingParams())
        large._ensure_batch_generator(SamplingParams())
        small.batch_generator = None
        gc.collect()

        assert large.batch_generator is not None
        assert limit["bytes"] == recommended

    def test_reset_clears_state(self, mock_model, mock_tokenizer):
        """Test reset() clears all scheduler state."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._boundary_snapshot_diagnostics.record(
            "capture_attempt",
            request_id="before-reset",
            token_count=4,
            block_size=4,
        )
        scheduler._last_prefix_cache_lookup = {"request_id": "before-reset"}

        # Add some requests
        for i in range(3):
            request = Request(
                request_id=f"test-{i}",
                prompt=f"Prompt {i}",
                sampling_params=SamplingParams(),
            )
            scheduler.add_request(request)
        scheduler.request_idle_reclaim()

        scheduler.reset()

        assert len(scheduler.waiting) == 0
        assert len(scheduler.running) == 0
        assert len(scheduler.requests) == 0
        assert scheduler.batch_generator is None
        diagnostics = scheduler._boundary_snapshot_diagnostics.snapshot()
        assert diagnostics["capture_attempts"] == 0
        assert diagnostics["last_event"] is None
        assert scheduler._last_prefix_cache_lookup is None
        # reset() only drops Python references (bytes move INTO the pooled
        # cache), so an enforcer reclaim request must survive it: the
        # enforcer never re-issues below hard pressure, and dropping the
        # request anywhere re-opens the 2179 wedge.
        assert scheduler._pending_reclaim_request is True

    def test_cache_recovery_clears_cache_observability(
        self, mock_model, mock_tokenizer
    ):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = MagicMock()
        scheduler._boundary_snapshot_diagnostics.record(
            "capture_attempt",
            request_id="before-recovery",
            token_count=4,
            block_size=4,
        )
        scheduler._last_prefix_cache_lookup = {"request_id": "before-recovery"}

        scheduler._recover_from_cache_error()

        diagnostics = scheduler._boundary_snapshot_diagnostics.snapshot()
        assert diagnostics["capture_attempts"] == 0
        assert diagnostics["last_event"] is None
        assert scheduler._last_prefix_cache_lookup is None

    def test_reset_clears_async_store_cache_bookkeeping(
        self, mock_model, mock_tokenizer
    ):
        """reset() must drop _pending_async_removes and _inflight_store_futures.

        Regression for #1459: a slow async store_cache worker can leave the
        deferred _drain_pending_async_removes step that nulls req._extracted_cache
        pending. If reset() leaves these two containers populated, the futures
        keep Request references alive and the KV cache stays pinned for the rest
        of the process lifetime.
        """
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        fake_future = concurrent.futures.Future()
        fake_future.set_result(None)
        scheduler._pending_async_removes.append((999, "req-leaked", fake_future))
        scheduler._inflight_store_futures["req-leaked"] = fake_future

        scheduler.reset()

        assert len(scheduler._pending_async_removes) == 0
        assert len(scheduler._inflight_store_futures) == 0

    @pytest.mark.parametrize("phase", ["decode", "prefill", "external_prefill"])
    def test_reset_does_not_start_cancel_cache_store(
        self, mock_model, mock_tokenizer, phase
    ):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        request = Request(
            request_id="cancel-before-reset",
            prompt=[3, 4, 5],
            sampling_params=SamplingParams(),
        )
        scheduler.add_request(request)
        scheduler._abort_keeps_cache = MagicMock(return_value=True)
        scheduler._cleanup_finished = MagicMock()
        scheduler._submit_abort_store = MagicMock()
        scheduler._prepare_abort_prefill_store = MagicMock(return_value=object())
        if phase == "decode":
            scheduler.running[request.request_id] = request
            scheduler.request_id_to_uid[request.request_id] = 0
            scheduler.uid_to_request_id[0] = request.request_id
        elif phase == "prefill":
            scheduler._prefill_states[request.request_id] = SimpleNamespace(cache=[])
            scheduler.prefilling.append(request)
        else:
            request._abort_store_prepared = object()
        scheduler.abort_request(request.request_id, keep_cache=True)

        abort = scheduler._do_abort_request

        def abort_with_late_cancel(request_id, **kwargs):
            # A client can cancel after reset clears the pending flags.
            scheduler.abort_request(request_id, keep_cache=True)
            return abort(request_id, **kwargs)

        with patch.object(
            scheduler, "_do_abort_request", side_effect=abort_with_late_cancel
        ):
            scheduler.reset()

        scheduler._cleanup_finished.assert_not_called()
        scheduler._submit_abort_store.assert_not_called()
        assert not scheduler._abort_keep_cache_ids
        assert not scheduler.requests

    def test_reset_waits_for_store_worker_before_snapshot_and_cache_cleanup(
        self, mock_model, mock_tokenizer
    ):
        """reset() must cross the store-future barrier before destructive cleanup."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        request = Request(
            request_id="req-reset-barrier",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        request.set_finished(RequestStatus.FINISHED_STOPPED)
        request._extracted_cache = object()
        scheduler.requests[request.request_id] = request

        worker_started = threading.Event()
        release_worker = threading.Event()
        wait_entered = threading.Event()
        order = []

        def blocked_store_worker():
            worker_started.set()
            assert release_worker.wait(timeout=5)
            order.append("worker_done")

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = executor.submit(blocked_store_worker)
        assert worker_started.wait(timeout=2)
        scheduler._inflight_store_futures[request.request_id] = future
        scheduler._pending_async_removes.append(
            (321, request.request_id, future)
        )

        snapshot_store = MagicMock()
        snapshot_store.cleanup_request.side_effect = lambda _rid: order.append(
            "cleanup_request"
        )
        snapshot_store.cleanup_all.side_effect = lambda: order.append("cleanup_all")
        scheduler._boundary_snapshot_store = snapshot_store
        prefix_cache = MagicMock()
        prefix_cache.clear.side_effect = lambda: order.append("cache_clear")
        scheduler.block_aware_cache = prefix_cache

        real_wait = concurrent.futures.wait

        def wait_at_barrier(fs, timeout=None):
            wait_entered.set()
            return real_wait(fs, timeout=timeout)

        reset_errors = []

        def run_reset():
            try:
                scheduler.reset()
            except BaseException as exc:  # surfaced on the test thread below
                reset_errors.append(exc)

        reset_thread = threading.Thread(target=run_reset)
        try:
            with patch(
                "omlx.scheduler.concurrent.futures.wait",
                side_effect=wait_at_barrier,
            ):
                reset_thread.start()
                assert wait_entered.wait(timeout=2)
                snapshot_store.cleanup_request.assert_not_called()
                snapshot_store.cleanup_all.assert_not_called()
                prefix_cache.clear.assert_not_called()

                release_worker.set()
                reset_thread.join(timeout=5)
        finally:
            release_worker.set()
            reset_thread.join(timeout=5)
            executor.shutdown(wait=True)

        assert not reset_thread.is_alive()
        assert reset_errors == []
        assert order == [
            "worker_done",
            "cleanup_request",
            "cleanup_all",
            "cache_clear",
        ]

    def test_reset_fatal_exits_when_store_cache_worker_times_out(
        self, mock_model, mock_tokenizer
    ):
        """A stuck store worker cannot make reset wait forever or clear caches."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        future = concurrent.futures.Future()
        scheduler._inflight_store_futures["req-stuck"] = future
        snapshot_store = MagicMock()
        scheduler._boundary_snapshot_store = snapshot_store
        scheduler.block_aware_cache = MagicMock()

        with (
            patch("concurrent.futures.wait", return_value=(set(), {future})),
            patch("omlx.scheduler.fatal_exit", side_effect=SystemExit) as fatal,
            pytest.raises(SystemExit),
        ):
            scheduler.reset()

        assert "Scheduler reset timed out after 60s" in fatal.call_args.args[0]
        snapshot_store.cleanup_all.assert_not_called()
        scheduler.block_aware_cache.clear.assert_not_called()

    def test_shutdown_drains_after_bounded_wait(self, mock_model, mock_tokenizer):
        """shutdown() must drain pending removes after the bounded wait.

        Regression for #1459. If the bounded wait completes, every future is
        done and the second drain releases skipped entries. If it does not
        complete, shutdown takes the fatal-exit path instead of leaving a
        partially torn-down engine alive.

        Asserts: drain runs both before and after executor.shutdown(wait=False).
        """
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        fake_executor = MagicMock()
        scheduler._store_cache_executor = fake_executor
        scheduler._store_cache_gate = MagicMock()

        # Seed an inflight future so shutdown() enters the wait branch.
        scheduler._inflight_store_futures["req-slow"] = MagicMock()

        call_order = []
        original_drain = scheduler._drain_pending_async_removes

        def record_drain():
            call_order.append("drain")
            original_drain()

        def record_executor_shutdown(wait=True):
            call_order.append("executor_shutdown")

        fake_executor.shutdown.side_effect = record_executor_shutdown
        scheduler._drain_pending_async_removes = record_drain

        with patch("concurrent.futures.wait", return_value=({object()}, set())):
            scheduler.shutdown()

        assert call_order == [
            "drain",
            "executor_shutdown",
            "drain",
        ], f"Expected drain to bracket executor.shutdown, got: {call_order}"
        fake_executor.submit.assert_called_once_with(
            scheduler_module.clear_thread_streams
        )
        fake_executor.shutdown.assert_called_once_with(wait=False)

    def test_shutdown_closes_boundary_snapshot_store(
        self, mock_model, mock_tokenizer
    ):
        """shutdown() must stop the boundary snapshot writer thread.

        cleanup_all() only clears the store contents. If shutdown() is skipped,
        the writer thread can keep its last raw tensor-byte queue item alive.
        """
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        store = MagicMock()
        scheduler._boundary_snapshot_store = store

        scheduler.shutdown()

        store.cleanup_all.assert_called_once_with()
        store.shutdown.assert_called_once_with()
        assert scheduler._boundary_snapshot_store is None

    def test_deep_reset_closes_boundary_snapshot_store(
        self, mock_model, mock_tokenizer
    ):
        """deep_reset() destroys the scheduler and must stop snapshot writers."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        store = MagicMock()
        scheduler._boundary_snapshot_store = store

        scheduler.deep_reset()

        store.cleanup_all.assert_called_once_with()
        store.shutdown.assert_called_once_with()
        assert scheduler._boundary_snapshot_store is None

    def test_shutdown_fatal_exits_when_store_cache_worker_times_out(
        self, mock_model, mock_tokenizer
    ):
        """A stuck store-cache worker is fatal during scheduler shutdown."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        fake_executor = MagicMock()
        scheduler._store_cache_executor = fake_executor
        scheduler._store_cache_gate = MagicMock()
        future = MagicMock()
        scheduler._inflight_store_futures["req-stuck"] = future

        with (
            patch("concurrent.futures.wait", return_value=(set(), {future})),
            patch("omlx.scheduler.fatal_exit", side_effect=SystemExit) as fatal,
            pytest.raises(SystemExit),
        ):
            scheduler.shutdown()

        assert "Scheduler shutdown timed out after 60s" in fatal.call_args.args[0]
        fake_executor.shutdown.assert_not_called()


class TestSchedulerStopTokens:
    """Tests for stop token handling."""

    def test_get_stop_tokens(self, mock_model, mock_tokenizer):
        """Test _get_stop_tokens() retrieves EOS token."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        stop_tokens = scheduler._get_stop_tokens()

        # MockTokenizer has eos_token_id = 2
        assert mock_tokenizer.eos_token_id in stop_tokens

    def test_includes_eot_token_id(self, mock_model, mock_tokenizer):
        """Test _get_stop_tokens() includes end-of-turn token when available."""
        # eot_token_id as a single int
        mock_tokenizer.eot_token_id = 106
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        stop_tokens = scheduler._get_stop_tokens()
        assert 106 in stop_tokens
        assert mock_tokenizer.eos_token_id in stop_tokens  # EOS still there too

    def test_includes_eot_token_id_list(self, mock_model, mock_tokenizer):
        """Test _get_stop_tokens() handles eot_token_id as a list."""
        mock_tokenizer.eot_token_id = [106, 107]
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        stop_tokens = scheduler._get_stop_tokens()
        assert 106 in stop_tokens
        assert 107 in stop_tokens

    def test_falls_back_to_eot_token_encoding(self, mock_model, mock_tokenizer):
        """When eot_token_id is absent but eot_token string is present, encode it."""
        mock_tokenizer.eot_token = "<turn|>"
        # Ensure eot_token_id is NOT present
        assert (
            not hasattr(mock_tokenizer, "eot_token_id")
            or mock_tokenizer.eot_token_id is None
        )
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        stop_tokens = scheduler._get_stop_tokens()
        # The MockTokenizer.encode() returns hash-based IDs, so we get something
        assert len([t for t in stop_tokens if t != mock_tokenizer.eos_token_id]) > 0

    def test_no_eot_token_when_absent(self, mock_model, mock_tokenizer):
        """When neither eot_token_id nor eot_token string is present, no crash."""
        # MockTokenizer has no eot_token_id or eot_token by default
        assert not hasattr(mock_tokenizer, "eot_token_id")
        assert not hasattr(mock_tokenizer, "eot_token")
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        stop_tokens = scheduler._get_stop_tokens()
        assert mock_tokenizer.eos_token_id in stop_tokens


class TestSchedulerSuppressTokens:
    """Tests for generation_config.suppress_tokens handling."""

    def test_loads_generation_config_suppress_tokens(
        self, mock_model, mock_tokenizer, tmp_path
    ):
        (tmp_path / "generation_config.json").write_text(
            json.dumps({"suppress_tokens": [258883, 258882]}),
            encoding="utf-8",
        )
        mock_tokenizer.name_or_path = str(tmp_path)

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        assert scheduler._model_suppress_tokens == {258883, 258882}

    def test_suppress_logits_processor_masks_configured_ids(
        self, mock_model, mock_tokenizer
    ):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._model_suppress_tokens = {2}

        _, processors = scheduler._build_sampler_and_processors(SamplingParams())

        assert processors
        logits = mx.array([[0.0, 4.0, 100.0, 2.0]])
        masked = processors[-1](mx.array([1]), logits)
        mx.eval(masked)

        assert float(masked[0, 2].item()) == float("-inf")
        assert float(masked[0, 1].item()) == 4.0

    @pytest.mark.parametrize("verifies_rows", [False, True])
    def test_vlm_adapter_masks_suppressed_tokens_without_a_processor(
        self, mock_tokenizer, tmp_path, verifies_rows
    ):
        (tmp_path / "generation_config.json").write_text(
            json.dumps({"suppress_tokens": [2, 0]}), encoding="utf-8"
        )
        mock_tokenizer.name_or_path = str(tmp_path)
        language_model = MagicMock(spec=["mtp_verify_rows"] if verifies_rows else [])
        language_model.side_effect = lambda *args, **kwargs: SimpleNamespace(
            logits=mx.array([[[5.0, 4.0, 9.0, 2.0]]]), hidden_states=[]
        )
        adapter = VLMModelAdapter(SimpleNamespace(language_model=language_model))

        scheduler = Scheduler(model=adapter, tokenizer=mock_tokenizer)
        _, processors = scheduler._build_sampler_and_processors(SamplingParams())
        step = adapter(mx.array([[1]]))
        verify = adapter(mx.array([[1]]), return_hidden=True).logits

        masked = [-mx.inf, 4.0, -mx.inf, 2.0]
        expected = [5.0, 4.0, 9.0, 2.0] if verifies_rows else masked
        assert len(processors) == int(verifies_rows)
        assert step.tolist() == verify.tolist() == [[expected]]

    def test_vlm_adapter_masks_the_logits_of_a_logits_and_hidden_pair(self):
        language_model = MagicMock(spec=[])
        language_model.side_effect = lambda *args, **kwargs: (
            mx.array([[[5.0, 4.0, 9.0, 2.0]]]),
            mx.zeros((1, 1, 2)),
        )
        adapter = VLMModelAdapter(SimpleNamespace(language_model=language_model))
        adapter.suppress_token_ids = (0, 2)

        logits, _ = adapter(mx.array([[1]]), return_hidden=True)

        assert logits.tolist() == [[[-mx.inf, 4.0, -mx.inf, 2.0]]]

    def test_vlm_mtp_first_bonus_uses_suppressing_sampler(
        self, mock_model, mock_tokenizer
    ):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._model_suppress_tokens = {3}
        scheduler._vlm_mtp_drafter = MagicMock()

        class FakeLanguageModel:
            def rollback_speculative_cache(self):
                pass

            def __call__(self, *args, **kwargs):
                return SimpleNamespace(
                    logits=mx.array([[[0.0, 0.0, 5.0, 99.0, 0.0]]]),
                    hidden_states=mx.zeros((1, 1, 4)),
                    shared_kv_states={},
                )

        class FakeVLMAdapter:
            def __init__(self):
                self._language_model = FakeLanguageModel()
                self.calls = []
                self.batch_rope_deltas = None

            def set_batch_rope_deltas(self, deltas):
                self.batch_rope_deltas = deltas

            def __call__(self, *args, **kwargs):
                self.calls.append((args, kwargs))
                return self._language_model(*args, **kwargs)

        mock_model = FakeVLMAdapter()
        scheduler.model = mock_model
        request = Request(
            request_id="req-mtp",
            prompt=[1],
            sampling_params=SamplingParams(max_tokens=4),
        )
        request.prompt_token_ids = [1]
        request.rope_deltas = 123.0
        cache = [SimpleNamespace(state=mx.array([0]))]
        request.prompt_cache = cache

        def sampler(logits):
            return mx.argmax(logits, axis=-1)

        captured = {}

        def fake_run_vlm_mtp_decode(**kwargs):
            captured.update(kwargs)

            def _gen():
                yield kwargs["first_bonus"]

            return _gen()

        with patch.object(
            scheduler_module,
            "run_vlm_mtp_decode",
            side_effect=fake_run_vlm_mtp_decode,
        ):
            uid = scheduler._route_to_vlm_mtp(
                request,
                cache,
                [1],
                sampler,
                state_machine=object(),
            )

        assert uid is not None
        assert request.prompt_cache is None
        assert scheduler._vlm_mtp_active[uid].prompt_cache is cache
        assert mock_model.calls
        assert captured["target_language_model"] is mock_model
        assert float(mock_model.batch_rope_deltas.item()) == 123.0
        assert captured["first_bonus"] == 2
        assert "prompt_tokens" not in captured

        round_logits = mx.array([[0.0, 0.0, 1.0, 99.0, 0.0]])
        round_token = captured["sampler"](round_logits)
        mx.eval(round_token)
        assert int(round_token.item()) == 2


class TestSchedulerNoRepeatNgram:
    @staticmethod
    def _decode(model, tokenizer, rows):
        scheduler = Scheduler(model=model, tokenizer=tokenizer)
        requests = [
            Request(request_id=f"r{i}", prompt=list(prompt), sampling_params=params)
            for i, (prompt, params) in enumerate(rows)
        ]
        for request in requests:
            scheduler.add_request(request)
        for _ in range(200):
            scheduler.step()
            if not any(r.request_id in scheduler.requests for r in requests):
                break
        scheduler.shutdown()
        return [list(r.output_token_ids) for r in requests]

    def test_batched_greedy_decode_bans_only_its_own_row(self, mock_tokenizer):
        from mlx_lm.models.llama import Model, ModelArgs

        mx.random.seed(0)
        model = Model(
            ModelArgs(
                model_type="llama",
                hidden_size=32,
                num_hidden_layers=2,
                intermediate_size=64,
                num_attention_heads=2,
                num_key_value_heads=1,
                rms_norm_eps=1e-5,
                vocab_size=64,
                tie_word_embeddings=True,
            )
        )
        greedy = SamplingParams(max_tokens=40, temperature=0)
        banned = SamplingParams(max_tokens=40, temperature=0, no_repeat_ngram_size=3)
        short, long = [5, 9, 12], [7, 3, 30, 22, 14, 9, 41, 8, 17]

        def repeated_trigrams(tokens):
            trigrams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
            return len(trigrams) - len(set(trigrams))

        loop, neighbour = self._decode(
            model, mock_tokenizer, [(short, greedy), (long, greedy)]
        )
        fixed, same_neighbour = self._decode(
            model, mock_tokenizer, [(short, banned), (long, greedy)]
        )

        # The tiny greedy model loops; with the ban, prompt plus output never
        # repeats a trigram, and the other row of the batch is untouched.
        assert repeated_trigrams(short + loop) > 10
        assert len(fixed) > 10 and repeated_trigrams(short + fixed) == 0
        assert same_neighbour == neighbour


class TestSchedulerXtcSpecialTokens:
    """Tests for _get_xtc_special_tokens()."""

    def test_includes_newline_and_eos(self, mock_model, mock_tokenizer):
        """Test that XTC special tokens include newline encoding and EOS."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        tokens = scheduler._get_xtc_special_tokens()

        # Should include tokens from encoding "\n"
        newline_tokens = mock_tokenizer.encode("\n")
        for t in newline_tokens:
            assert t in tokens

        # Should include eos_token_id (MockTokenizer has eos_token_id=2)
        assert mock_tokenizer.eos_token_id in tokens

    def test_includes_eos_token_ids_plural(self, mock_model, mock_tokenizer):
        """Test that eos_token_ids (plural) is used when available."""
        mock_tokenizer.eos_token_ids = [2, 100, 200]
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        tokens = scheduler._get_xtc_special_tokens()

        for eos_id in [2, 100, 200]:
            assert eos_id in tokens

    def test_falls_back_to_singular_eos(self, mock_model, mock_tokenizer):
        """Test fallback to eos_token_id when eos_token_ids is absent."""
        # MockTokenizer has eos_token_id=2 but no eos_token_ids
        assert not hasattr(mock_tokenizer, "eos_token_ids")
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        tokens = scheduler._get_xtc_special_tokens()

        assert 2 in tokens

    def test_includes_parser_stop_tokens_without_base_stop(
        self, mock_model, mock_tokenizer
    ):
        """Parser stop tokens are XTC-protected but not BatchGenerator stops."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._output_parser_factory = _ParserStopFactory()
        scheduler._output_parser_factory.stop_token_ids = {101, 102}

        stop_tokens = scheduler._get_stop_tokens()
        xtc_tokens = scheduler._get_xtc_special_tokens()

        assert 101 not in stop_tokens
        assert 102 not in stop_tokens
        assert 101 in xtc_tokens
        assert 102 in xtc_tokens


class TestSyncAndClearCache:
    """Tests for module-level _sync_and_clear_cache() helper (#300, #888)."""

    def test_swallows_generation_stream_thread_error(self):
        """generation_stream sync failing must not break cache clear.

        Reproduces #888: on some MLX builds mx.synchronize(generation_stream)
        raises 'There is no Stream(gpu, 0) in current thread' when called
        from an executor thread that has not submitted work to that stream
        (e.g. during teardown before the thread submits work). The helper must
        swallow that RuntimeError and still drain the default stream + clear
        the cache.
        """
        from omlx import scheduler as sched_mod

        calls = []

        def fake_gen_sync(stream):
            calls.append(("gen_sync", stream))
            raise RuntimeError("There is no Stream(gpu, 0) in current thread.")

        def fake_default_sync():
            calls.append(("default_sync",))

        def fake_clear_cache():
            calls.append(("clear_cache",))

        def dispatch(*args, **kwargs):
            if args:
                fake_gen_sync(args[0])
            else:
                fake_default_sync()

        with (
            patch.object(sched_mod.mx, "synchronize", side_effect=dispatch),
            patch.object(sched_mod.mx, "clear_cache", side_effect=fake_clear_cache),
        ):
            sched_mod._sync_and_clear_cache()

        assert calls[0][0] == "gen_sync"
        assert ("default_sync",) in calls
        assert ("clear_cache",) in calls

    @pytest.mark.parametrize(
        "code",
        [
            "00000003:kIOGPUCommandBufferCallbackErrorHang",
            "00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim",
            "00000002:kIOGPUCommandBufferCallbackErrorTimeout",
        ],
    )
    def test_raises_generation_stream_command_buffer_error(self, code):
        """A failed engine-stream buffer must reach the caller (#4224).

        MLX clears the stored error when it raises, so a swallowed error
        lets the engine keep decoding on results the GPU discarded.
        """
        error = RuntimeError(f"[METAL] Command buffer execution failed: ({code}).")

        def synchronize(*args):
            if args:
                raise error

        with (
            patch.object(metal_sync.mx, "synchronize", side_effect=synchronize),
            patch.object(metal_sync.mx, "clear_cache") as clear,
            pytest.raises(RuntimeError, match=code),
        ):
            metal_sync._sync_and_clear_cache("engine-stream")
        clear.assert_not_called()

    @pytest.mark.parametrize("stage", ["generation", "default", "clear"])
    def test_terminal_gpu_error_exits_before_further_cleanup(self, stage):
        from omlx.utils import metal_sync

        error = RuntimeError(
            "[METAL] Command buffer execution failed: "
            "kIOGPUCommandBufferCallbackErrorSubmissionsIgnored"
        )

        def synchronize(*args):
            if (stage == "generation" and args) or (stage == "default" and not args):
                raise error

        with (
            patch.object(metal_sync.mx, "synchronize", side_effect=synchronize),
            patch.object(
                metal_sync.mx,
                "clear_cache",
                side_effect=error if stage == "clear" else None,
            ) as clear,
            patch("omlx.utils.fatal.fatal_exit", side_effect=SystemExit) as fatal,
            pytest.raises(SystemExit),
        ):
            metal_sync._sync_and_clear_cache()
        fatal.assert_called_once()
        assert clear.call_count == (1 if stage == "clear" else 0)

    def test_propagates_default_stream_error(self):
        """Errors on the default stream sync are not swallowed."""
        from omlx import scheduler as sched_mod

        def dispatch(*args, **kwargs):
            if not args:
                raise RuntimeError("default stream failure")

        with (
            patch.object(sched_mod.mx, "synchronize", side_effect=dispatch),
            patch.object(sched_mod.mx, "clear_cache") as clear_cache,
        ):
            with pytest.raises(RuntimeError, match="default stream failure"):
                sched_mod._sync_and_clear_cache()
            clear_cache.assert_not_called()


class TestStoreCacheWorkerSync:
    """Tests for store-cache worker stream-scoped sync (#1437).

    Worker must wait on generation_stream specifically, not on the
    default stream. mx.synchronize() with no args only blocks on the
    default stream (gpu:0) and leaves the gpu:2 dispatched work
    unwaited, racing the buffer-protocol access in
    _extract_tensor_bytes -> SIGABRT in get_command_encoder(gpu:2).
    """

    def test_safe_sync_passes_generation_stream(self):
        """_safe_sync_stream() with no args must invoke mx.synchronize with
        the module-level _default_generation_stream object, not call the
        no-args variant.

        Regression: PR #1146 wired the worker to bare mx.synchronize()
        under the (incorrect) assumption that it was a global barrier
        and that stream-scoped sync was unsafe cross-thread. Both
        assumptions are wrong: synchronize() defaults to a single
        stream, and Stream objects are not thread-local. The worker
        path now routes through this helper so the regression has a
        single chokepoint to assert against.
        """
        from omlx import scheduler as sched_mod

        calls = []

        def fake_sync(*args, **kwargs):
            calls.append(args)

        with patch.object(sched_mod.mx, "synchronize", side_effect=fake_sync):
            sched_mod._safe_sync_stream()

        assert len(calls) == 1
        assert (
            calls[0] and calls[0][0] is sched_mod._default_generation_stream
        ), f"Worker sync must target _default_generation_stream, got: {calls}"

    def test_safe_sync_swallows_no_stream_runtime_error(self):
        """A 'no Stream' RuntimeError from cross-thread sync must be
        swallowed so the worker can still proceed to extract bytes.

        On some MLX builds mx.synchronize(stream) raises 'There is no
        Stream(gpu, X) in current thread' from a thread that has not
        submitted work to that stream. In the store-cache worker that
        condition means there is no in-flight gpu:2 work to drain, so
        it is safe to continue.
        """
        from omlx import scheduler as sched_mod

        def fake_sync(*args, **kwargs):
            raise RuntimeError("There is no Stream(gpu, 2) in current thread.")

        with patch.object(sched_mod.mx, "synchronize", side_effect=fake_sync):
            sched_mod._safe_sync_stream()

    def test_safe_sync_propagates_other_runtime_errors(self):
        """Real GPU errors must not be silently swallowed."""
        from omlx import scheduler as sched_mod

        def fake_sync(*args, **kwargs):
            raise RuntimeError("Metal command buffer execution failed")

        with patch.object(sched_mod.mx, "synchronize", side_effect=fake_sync):
            with pytest.raises(RuntimeError, match="command buffer execution failed"):
                sched_mod._safe_sync_stream()


class TestSchedulerFormatBytes:
    """Tests for Scheduler._format_bytes()."""

    def test_format_bytes_bytes(self):
        """Test formatting bytes."""
        assert Scheduler._format_bytes(100) == "100 B"
        assert Scheduler._format_bytes(1023) == "1023 B"

    def test_format_bytes_kilobytes(self):
        """Test formatting kilobytes."""
        result = Scheduler._format_bytes(1024)
        assert "KB" in result

        result = Scheduler._format_bytes(2048)
        assert "2.00 KB" in result

    def test_format_bytes_megabytes(self):
        """Test formatting megabytes."""
        result = Scheduler._format_bytes(1024 * 1024)
        assert "MB" in result

        result = Scheduler._format_bytes(5 * 1024 * 1024)
        assert "5.00 MB" in result

    def test_format_bytes_gigabytes(self):
        """Test formatting gigabytes."""
        result = Scheduler._format_bytes(1024 * 1024 * 1024)
        assert "GB" in result

        result = Scheduler._format_bytes(2 * 1024 * 1024 * 1024)
        assert "2.00 GB" in result


class TestSchedulerRemoveFinishedRequest:
    """Tests for Scheduler.remove_finished_request()."""

    def test_remove_finished_request(self, mock_model, mock_tokenizer):
        """Test removing a finished request from tracking."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        request = Request(
            request_id="test-001",
            prompt="Hello",
            sampling_params=SamplingParams(),
        )
        scheduler.add_request(request)

        removed = scheduler.remove_finished_request("test-001")

        assert removed is request
        assert "test-001" not in scheduler.requests

    def test_remove_nonexistent_request(self, mock_model, mock_tokenizer):
        """Test removing nonexistent request returns None."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        result = scheduler.remove_finished_request("nonexistent")

        assert result is None


class TestSchedulerBoundarySnapshots:
    """Tests for boundary cache snapshots on non-sliceable cache models."""

    def test_capture_boundary_snapshot_at_block_boundary(
        self, mock_model, mock_tokenizer
    ):
        """Capture snapshot when total tokens land exactly on block boundary."""
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        scheduler.block_aware_cache = MagicMock()
        scheduler._boundary_snapshot_required = True

        # New API: _extract_boundary_snapshot uses batch_generator.extract_cache()
        # which returns {uid: (cache_list, tokens_list)}.
        mock_layer_cache = MagicMock()
        type(mock_layer_cache).__name__ = "BatchArraysCache"
        # Positional-consistency guard: the cache must hold exactly the
        # boundary token count at capture time (standard decode invariant).
        mock_layer_cache.offset = 4

        scheduler.batch_generator = MagicMock()
        scheduler.batch_generator.extract_cache.return_value = {
            123: ([mock_layer_cache], [10, 11, 12, 13])
        }

        request = Request(
            request_id="req-boundary",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [10, 11]
        request.num_prompt_tokens = 2
        request.output_token_ids = [12, 13]  # Total = 4 (boundary)

        scheduler._maybe_capture_boundary_snapshot(request, 123)

        assert 4 in scheduler._boundary_cache_snapshots["req-boundary"]
        diagnostics = scheduler._boundary_snapshot_diagnostics.snapshot()
        assert diagnostics["capture_attempts"] == 1
        assert diagnostics["captures"] == 1
        assert diagnostics["captures_memory"] == 1
        snapshot = scheduler._boundary_cache_snapshots["req-boundary"][4]
        # The in-memory fallback pre-extracts eagerly (retaining raw cache
        # objects kept the full KV member of pm-eligible CacheLists alive
        # per boundary — the quadratic-RAM fallback gap from the #2550
        # review). A stub layer that defeats extraction falls back to the
        # raw objects, so both shapes are legitimate; the raw list must
        # only appear via the explicit fallback, marker-free.
        if isinstance(snapshot, tuple):
            assert snapshot[0] == Scheduler._PREFILL_SNAPSHOT_MARKER
            assert len(snapshot[1]) == 1
        else:
            assert snapshot == [mock_layer_cache]

    def test_boundary_snapshot_skipped_on_speculative_skew(
        self, mock_model, mock_tokenizer
    ):
        """Speculative (MTP) decode advances the cache in bursts and emits
        from a queue, so the cache can be a few tokens ahead of the emitted
        count when the boundary token surfaces. A snapshot captured then
        would pair the boundary label with recurrent state from a different
        position — the capture must be skipped instead."""
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        scheduler.block_aware_cache = MagicMock()
        scheduler._boundary_snapshot_required = True

        mock_layer_cache = MagicMock()
        type(mock_layer_cache).__name__ = "BatchArraysCache"
        mock_layer_cache.offset = 6  # cache ran ahead of the emitted count

        scheduler.batch_generator = MagicMock()
        scheduler.batch_generator.extract_cache.return_value = {
            123: ([mock_layer_cache], [10, 11, 12, 13])
        }

        request = Request(
            request_id="req-skew",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [10, 11]
        request.num_prompt_tokens = 2
        request.output_token_ids = [12, 13]  # Total = 4 (boundary)

        scheduler._maybe_capture_boundary_snapshot(request, 123)

        assert "req-skew" not in scheduler._boundary_cache_snapshots
        diagnostics = scheduler._boundary_snapshot_diagnostics.snapshot()
        assert diagnostics["capture_attempts"] == 1
        assert diagnostics["captures"] == 0
        assert diagnostics["reasons"]["cache_offset_mismatch"] == 1

    @staticmethod
    def _cache_list_layer(leaf_offset: int):
        """CacheList-style wrapper: no own offset, sub-caches carry it."""

        class _Leaf:
            offset = leaf_offset

        class _PoolingLeaf:
            # Offset counts pooled windows, not tokens — must not be used
            # by the guard (it walks depth-first, leading leaf wins).
            offset = leaf_offset // 4

        class _CacheListLike:
            caches = [_Leaf(), _PoolingLeaf()]

        return _CacheListLike()

    def test_boundary_snapshot_skew_guard_sees_cachelist_sub_offsets(
        self, mock_model, mock_tokenizer
    ):
        """DeepSeek/GLM-style CacheList layers expose no offset themselves;
        the guard must walk into sub-caches or a skewed capture passes."""
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        scheduler.block_aware_cache = MagicMock()
        scheduler._boundary_snapshot_required = True

        layer = self._cache_list_layer(leaf_offset=6)  # ran ahead of boundary 4
        scheduler.batch_generator = MagicMock()
        scheduler.batch_generator.extract_cache.return_value = {
            123: ([layer], [10, 11, 12, 13])
        }

        request = Request(
            request_id="req-cl-skew",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [10, 11]
        request.num_prompt_tokens = 2
        request.output_token_ids = [12, 13]  # Total = 4 (boundary)

        scheduler._maybe_capture_boundary_snapshot(request, 123)

        assert "req-cl-skew" not in scheduler._boundary_cache_snapshots

    def test_boundary_snapshot_captured_through_cachelist(
        self, mock_model, mock_tokenizer
    ):
        """Aligned CacheList sub-offsets pass the guard and capture proceeds."""
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        scheduler.block_aware_cache = MagicMock()
        scheduler._boundary_snapshot_required = True

        layer = self._cache_list_layer(leaf_offset=4)
        scheduler.batch_generator = MagicMock()
        scheduler.batch_generator.extract_cache.return_value = {
            123: ([layer], [10, 11, 12, 13])
        }

        request = Request(
            request_id="req-cl-ok",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [10, 11]
        request.num_prompt_tokens = 2
        request.output_token_ids = [12, 13]

        scheduler._maybe_capture_boundary_snapshot(request, 123)

        assert 4 in scheduler._boundary_cache_snapshots["req-cl-ok"]

    @pytest.mark.parametrize(
        "prompt_tokens,output_tokens,cached_tokens,shared_prefix_blocks,needs_think_prefix,"
        "preserve_reasoning,expected_reason",
        [
            (34885, 1, 0, 0, False, False, "boundary_snapshot_unavailable"),
            (34885, 1, 32768, 8, False, False, "no_new_boundary"),
            (36863, 1, 32768, 8, False, False, "boundary_snapshot_unavailable"),
            (34885, 3000, 32768, 8, True, False, "no_new_boundary"),
            (34885, 3000, 32768, 8, True, True, "boundary_snapshot_unavailable"),
            (1024, 1, 0, 0, False, False, "no_new_boundary"),
            (34885, 1, 32768, 0, False, False, "boundary_snapshot_unavailable"),
        ],
    )
    def test_cleanup_finished_skips_store_without_boundary_snapshot(
        self,
        mock_model,
        mock_tokenizer,
        caplog,
        prompt_tokens,
        output_tokens,
        cached_tokens,
        shared_prefix_blocks,
        needs_think_prefix,
        preserve_reasoning,
        expected_reason,
    ):
        """Only missing snapshots beyond the restored prefix indicate a failure."""
        config = SchedulerConfig(paged_cache_block_size=4096)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        scheduler.block_aware_cache = MagicMock()
        scheduler.paged_cache_manager = MagicMock()
        block_table = scheduler.paged_cache_manager.detach_block_table.return_value
        block_table.block_ids = [7, 8]
        scheduler._boundary_snapshot_required = True

        request = Request(
            request_id="req-no-snap",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1] * prompt_tokens
        request.num_prompt_tokens = prompt_tokens
        request.output_token_ids = [2] * output_tokens
        request.cached_tokens = cached_tokens
        request.shared_prefix_blocks = shared_prefix_blocks
        request.needs_think_prefix = needs_think_prefix
        request.preserve_reasoning = preserve_reasoning
        request._extracted_cache = [{"state": "live-cache"}]
        request._model_cache_config = "live-config"

        scheduler.running[request.request_id] = request
        scheduler.requests[request.request_id] = request

        with caplog.at_level("DEBUG", logger="omlx.scheduler"):
            scheduler._cleanup_finished({request.request_id})

        scheduler.block_aware_cache.store_cache.assert_not_called()
        scheduler.block_aware_cache.clear_request_entry.assert_called_with(
            request.request_id
        )
        scheduler.paged_cache_manager.release_for_eviction.assert_called_once_with(
            [7, 8]
        )
        diagnostics = scheduler._boundary_snapshot_diagnostics.snapshot()
        assert diagnostics["override_attempts"] == 1
        assert diagnostics["override_misses"] == 1
        assert diagnostics["store_skips"] == 1
        assert diagnostics["reasons"] == {expected_reason: 1, "no_snapshots": 1}
        event = diagnostics["last_event"]
        assert event["cause"] == "no_snapshots"
        assert event["prompt_tokens"] == prompt_tokens
        assert event["cached_tokens"] == cached_tokens
        assert event["uncached_prompt_tokens"] == prompt_tokens - cached_tokens
        skip = next(r for r in caplog.records if "Skipping cache store" in r.message)
        assert f"reason={expected_reason}" in skip.message
        assert f"prompt_tokens={prompt_tokens}" in skip.message
        assert f"cached_tokens={cached_tokens}" in skip.message
        assert f"uncached_prompt_tokens={prompt_tokens - cached_tokens}" in skip.message
        assert skip.levelname == (
            "DEBUG" if expected_reason == "no_new_boundary" else "INFO"
        )

    def test_cleanup_finished_reports_unreadable_existing_boundary(
        self, mock_model, mock_tokenizer, caplog
    ):
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(paged_cache_block_size=4096),
        )
        scheduler.block_aware_cache = MagicMock()
        scheduler._boundary_snapshot_required = True
        scheduler._boundary_snapshot_store = MagicMock()
        scheduler._boundary_snapshot_store.load.return_value = None
        request = Request(
            request_id="req-unreadable-snapshot",
            prompt="hello",
            prompt_token_ids=[1] * 34885,
            sampling_params=SamplingParams(),
        )
        request.cached_tokens = 32768
        request.shared_prefix_blocks = 8
        request.output_token_ids = [2]
        request._extracted_cache = [{"state": "live-cache"}]
        scheduler.running[request.request_id] = request
        scheduler.requests[request.request_id] = request
        scheduler._boundary_cache_snapshots[request.request_id] = {32768: None}

        with caplog.at_level("INFO", logger="omlx.scheduler"):
            scheduler._cleanup_finished({request.request_id})

        scheduler.block_aware_cache.store_cache.assert_not_called()
        event = scheduler._boundary_snapshot_diagnostics.snapshot()["last_event"]
        assert event["reason"] == "boundary_snapshot_unavailable"
        assert event["cause"] == "ssd_load_failed"
        assert event["available_boundaries"] == 1
        assert "reason=boundary_snapshot_unavailable" in caplog.text
        assert "no_new_boundary" not in caplog.text

    def test_prefix_lookup_observation_explains_reprefill_boundary(
        self, mock_model, mock_tokenizer
    ):
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        scheduler._cache_probe_seqs.append(
            ("stored-a", [1, 2, 3, 4, 5, 6, 7, 8], _CacheKeys(None, None, None))
        )
        request = Request(
            request_id="lookup-a",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1, 2, 3, 4, 5, 6, 7, 99]
        request.num_prompt_tokens = 8
        request.cached_tokens = 4

        scheduler._log_prefix_divergence(request)

        assert scheduler._last_prefix_cache_lookup == {
            "request_id": "lookup-a",
            "prompt_tokens": 8,
            "reused_kv_tokens": 4,
            "reprefill_tokens": 4,
            "block_size": 4,
            "matched_blocks": 1,
            "reason": "closest_recent_store",
            "closest_request_id": "stored-a",
            "common_prefix_tokens": 7,
            "comparable_tokens": 8,
            "unreused_common_prefix_tokens": 3,
        }

    def test_cleanup_finished_skips_output_tokens_for_reasoning_model(
        self, mock_model, mock_tokenizer
    ):
        """Reasoning models (needs_think_prefix=True) should store only prompt tokens."""
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        scheduler.block_aware_cache = MagicMock()
        scheduler.paged_cache_manager = None

        request = Request(
            request_id="req-reasoning",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1, 2, 3, 4, 5, 6, 7, 8]
        request.num_prompt_tokens = 8
        request.output_token_ids = [9, 10, 11, 12]
        request.needs_think_prefix = True
        request._extracted_cache = [{"state": "cache"}]
        request._model_cache_config = None

        scheduler.running["req-reasoning"] = request
        scheduler.requests["req-reasoning"] = request

        scheduler._cleanup_finished({"req-reasoning"})

        scheduler.block_aware_cache.store_cache.assert_called_once()
        args, kwargs = scheduler.block_aware_cache.store_cache.call_args
        assert args[0] == "req-reasoning"
        assert args[1] == [1, 2, 3, 4, 5, 6, 7, 8]  # prompt only

    def test_cleanup_finished_stores_output_tokens_when_reasoning_is_preserved(
        self, mock_model, mock_tokenizer
    ):
        """A reasoning request whose history keeps the <think> output caches prompt + output."""
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        scheduler.block_aware_cache = MagicMock()
        scheduler.paged_cache_manager = None

        request = Request(
            request_id="req-reasoning-kept",
            prompt="hello",
            sampling_params=SamplingParams(),
            preserve_reasoning=True,
        )
        request.prompt_token_ids = [1, 2, 3, 4, 5, 6, 7, 8]
        request.num_prompt_tokens = 8
        request.output_token_ids = [9, 10, 11, 12]
        request.needs_think_prefix = True
        request._extracted_cache = [{"state": "cache"}]
        request._model_cache_config = None

        scheduler.running["req-reasoning-kept"] = request
        scheduler.requests["req-reasoning-kept"] = request

        scheduler._cleanup_finished({"req-reasoning-kept"})

        scheduler.block_aware_cache.store_cache.assert_called_once()
        args, kwargs = scheduler.block_aware_cache.store_cache.call_args
        assert args[1] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

    def test_cleanup_finished_stores_output_tokens_for_non_reasoning_model(
        self, mock_model, mock_tokenizer
    ):
        """Non-reasoning models should store prompt + output tokens."""
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        scheduler.block_aware_cache = MagicMock()
        scheduler.paged_cache_manager = None

        request = Request(
            request_id="req-nonreasoning",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1, 2, 3, 4]
        request.num_prompt_tokens = 4
        request.output_token_ids = [5, 6, 7, 8]
        request._extracted_cache = [{"state": "cache"}]
        request._model_cache_config = None

        scheduler.running["req-nonreasoning"] = request
        scheduler.requests["req-nonreasoning"] = request

        scheduler._cleanup_finished({"req-nonreasoning"})

        scheduler.block_aware_cache.store_cache.assert_called_once()
        args, kwargs = scheduler.block_aware_cache.store_cache.call_args
        assert args[1] == [1, 2, 3, 4, 5, 6, 7, 8]  # prompt + output

    def test_cleanup_finished_uses_boundary_snapshot_for_partial_trailing_tokens(
        self, mock_model, mock_tokenizer
    ):
        """When final length has trailing partial tokens, store boundary snapshot."""
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        scheduler.block_aware_cache = MagicMock()
        scheduler.paged_cache_manager = None

        request = Request(
            request_id="req-partial",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1, 2, 3, 4]
        request.num_prompt_tokens = 4
        request.output_token_ids = [5, 6, 7]  # Total = 7 (partial trailing block)
        request._extracted_cache = [{"state": "final-cache"}]
        request._model_cache_config = "final-config"

        scheduler.running["req-partial"] = request
        scheduler.requests["req-partial"] = request
        scheduler._boundary_cache_snapshots["req-partial"] = {4: [MagicMock()]}

        snapshot_extracted = [{"state": "boundary-cache"}]
        with patch.object(
            scheduler,
            "_extract_cache_states",
            return_value=(snapshot_extracted, "boundary-config"),
        ):
            scheduler._cleanup_finished({"req-partial"})

        scheduler.block_aware_cache.store_cache.assert_called_once()
        args, kwargs = scheduler.block_aware_cache.store_cache.call_args
        assert args[0] == "req-partial"
        assert args[1] == [1, 2, 3, 4]
        assert args[2] == snapshot_extracted
        assert kwargs["model_cache_config"] == "boundary-config"
        assert "req-partial" not in scheduler._boundary_cache_snapshots

    def test_boundary_override_preextracts_in_memory_intermediate_snapshots(
        self, mock_model, mock_tokenizer
    ):
        """In-memory boundary snapshots must be extracted before worker access."""
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)

        request = Request(
            request_id="req-hot-cache",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        scheduler.requests["req-hot-cache"] = request

        raw_intermediate = object()
        raw_latest = object()
        extracted_intermediate = [{"state": ("intermediate",)}]
        extracted_latest = [{"state": ("latest",)}]
        scheduler._boundary_cache_snapshots["req-hot-cache"] = {
            4: raw_intermediate,
            8: raw_latest,
        }

        def extract(raw_cache):
            if raw_cache is raw_latest:
                return extracted_latest, "latest-config"
            if raw_cache is raw_intermediate:
                return extracted_intermediate, "intermediate-config"
            raise AssertionError("unexpected raw cache")

        with patch.object(
            scheduler, "_extract_cache_states", side_effect=extract
        ) as ex:
            result = scheduler._get_boundary_store_override(
                "req-hot-cache", list(range(10))
            )

        assert result is not None
        token_sequence, cache_to_store, model_config, provider = result
        assert token_sequence == list(range(8))
        assert cache_to_store is extracted_latest
        assert model_config == "latest-config"
        assert 4 in provider

        ex.reset_mock()
        assert provider[4] is extracted_intermediate
        ex.assert_not_called()

    def test_boundary_override_prefers_tail_snapshot_past_last_boundary(
        self, mock_model, mock_tokenizer
    ):
        """The newest tail snapshot wins the terminal slot over an older boundary."""
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        request = Request(
            request_id="req-tail-override",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        scheduler.requests[request.request_id] = request

        raw_aligned, raw_tail = object(), object()
        extracted_aligned = [{"state": ("aligned",)}]
        extracted_tail = [{"state": ("tail",)}]
        scheduler._boundary_cache_snapshots[request.request_id] = {
            4: raw_aligned,
            7: raw_tail,
        }

        def extract(raw_cache):
            if raw_cache is raw_tail:
                return extracted_tail, "tail-config"
            if raw_cache is raw_aligned:
                return extracted_aligned, "aligned-config"
            raise AssertionError("unexpected raw cache")

        with patch.object(scheduler, "_extract_cache_states", side_effect=extract):
            result = scheduler._get_boundary_store_override(
                request.request_id, list(range(9))
            )

        assert result is not None
        token_sequence, cache_to_store, model_config, provider = result
        assert token_sequence == list(range(7))
        assert cache_to_store is extracted_tail
        assert model_config == "tail-config"
        assert provider.tail_terminal_token_count == 7
        assert 4 in provider
        assert 7 not in provider

    @pytest.mark.parametrize("persists,expected_tc", [(False, 7), (True, 8)])
    def test_boundary_override_stops_at_generation_prompt_unless_it_persists(
        self, mock_model, mock_tokenizer, persists, expected_tc
    ):
        """Snapshots past the marker only count when the template keeps it."""
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        request = Request(
            request_id="req-marker",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        request.generation_prompt_start = 7
        request.generation_prompt_persists = persists
        scheduler.requests[request.request_id] = request

        raw = {4: object(), 7: object(), 8: object()}
        scheduler._boundary_cache_snapshots[request.request_id] = dict(raw)
        extracted = {tc: [{"state": (tc,)}] for tc in raw}

        def extract(raw_cache):
            for tc, obj in raw.items():
                if raw_cache is obj:
                    return extracted[tc], f"config-{tc}"
            raise AssertionError("unexpected raw cache")

        with patch.object(scheduler, "_extract_cache_states", side_effect=extract):
            result = scheduler._get_boundary_store_override(
                request.request_id, list(range(10))
            )

        assert result is not None
        token_sequence, cache_to_store, _, provider = result
        assert token_sequence == list(range(expected_tc))
        assert cache_to_store is extracted[expected_tc]
        assert provider.tail_terminal_token_count == (7 if not persists else None)
        assert 4 in provider

    @pytest.mark.parametrize("shared_end", ["system_prefix_end", "junction_end"])
    def test_boundary_override_keeps_system_prefix_tail_for_its_own_store(
        self, mock_model, mock_tokenizer, shared_end
    ):
        """Only the side store picks a shared tail as its terminal."""
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        request = Request(
            request_id="req-system-tail",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        request.generation_prompt_start = 7
        setattr(request, shared_end, 6)
        scheduler.requests[request.request_id] = request
        raw = {4: object(), 6: object(), 7: object()}
        extracted = {tc: [{"state": (tc,)}] for tc in raw}

        def extract(raw_cache):
            for tc, obj in raw.items():
                if raw_cache is obj:
                    return extracted[tc], f"config-{tc}"
            raise AssertionError("unexpected raw cache")

        def override(snapshots, tokens, **kwargs):
            scheduler._boundary_cache_snapshots[request.request_id] = {
                tc: raw[tc] for tc in snapshots
            }
            with patch.object(scheduler, "_extract_cache_states", side_effect=extract):
                tokens, _, _, provider = scheduler._get_boundary_store_override(
                    request.request_id, tokens, **kwargs
                )
            return len(tokens), provider.tail_terminal_token_count, 4 in provider

        assert override((4, 6, 7), list(range(9))) == (7, 7, True)
        assert override((4, 6, 7), list(range(6)), system_tail=True) == (6, 6, False)
        # A requeue store before the marker keeps the aligned prefix only.
        assert override(
            (4, 6), list(range(9)), stop_at_generation_prompt=False
        ) == (4, None, False)

    def test_displaced_prompt_tail_end_guards(self):
        """displaced_prompt_tail_end filters non-displaced, aligned, and small tails."""
        from types import SimpleNamespace

        from omlx.scheduler import displaced_prompt_tail_end

        def make_req(prompt_len, gen_start=0, cached=0, requeued=0):
            return SimpleNamespace(
                prompt_token_ids=list(range(prompt_len)),
                generation_prompt_start=gen_start,
                cached_tokens=cached,
                requeued_output_tokens=requeued,
            )

        # Typical #5961 case: 16216-token prompt, gen_start=16211, stored=16384.
        req = make_req(16216, gen_start=16211, cached=8192)
        assert (
            displaced_prompt_tail_end(req, 16384, 8192, {8192, 16211, 16384}) == 16211
        )
        # Decode did not cross boundary: stored_tokens == prompt_end.
        assert displaced_prompt_tail_end(req, 16211, 8192, {8192, 16211}) == 0
        # Snapshot missing.
        assert displaced_prompt_tail_end(req, 16384, 8192, {8192, 16384}) == 0
        # On-grid prompt tail needs no side store.
        aligned = make_req(16389, gen_start=16384, cached=8192)
        assert displaced_prompt_tail_end(aligned, 24576, 8192, {16384, 24576}) == 0
        # Below threshold past the aligned grid (even when cold, cached=0).
        tiny_cold = make_req(8250, gen_start=8245, cached=0)
        assert (
            displaced_prompt_tail_end(tiny_cold, 16384, 8192, {8192, 8245, 16384}) == 0
        )
        # Below threshold past an already-cached shared prefix tail.
        near_cached = make_req(16216, gen_start=16211, cached=16000)
        assert (
            displaced_prompt_tail_end(near_cached, 16384, 8192, {16211, 16384}) == 0
        )
        # Raw prompt (gen_start=0) with requeued output folded into prompt_token_ids.
        raw_requeued = make_req(16220, gen_start=0, cached=8192, requeued=4)
        assert (
            displaced_prompt_tail_end(raw_requeued, 16384, 8192, {8192, 16215, 16384})
            == 16215
        )

    def test_prepare_system_prefix_store_promotes_repeated_displaced_tail(
        self, mock_model, mock_tokenizer, monkeypatch
    ):
        """Priority, VLM key isolation, failed-override retention, LRU, and reset."""
        from omlx.scheduler import (
            _DisplacedPromptTailTracker,
            displaced_prompt_tail_digest,
        )

        tracker = _DisplacedPromptTailTracker(max_entries=2)
        tracker.record(b"a")
        tracker.record(b"b")
        tracker.record(b"a")  # refreshes "a"
        tracker.record(b"c")  # evicts "b"
        assert tracker.contains(b"a")
        assert not tracker.contains(b"b")
        assert tracker.contains(b"c")

        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        monkeypatch.setattr(Scheduler, "_JUNCTION_MIN_TOKENS", 2)

        prompt = list(range(10, 21))  # len=11, gen_start=10 -> displaced by 12
        raw_6, raw_10, raw_12 = object(), object(), object()
        extracted = {
            6: [{"state": (6,)}],
            10: [{"state": (10,)}],
            12: [{"state": (12,)}],
        }
        full_cache = [{"state": ("full",)}]

        def extract(raw_cache):
            for tc, obj in ((6, raw_6), (10, raw_10), (12, raw_12)):
                if raw_cache is obj:
                    return extracted[tc], f"cfg-{tc}"
            raise AssertionError("unexpected raw cache")

        def make_req(rid, *, system_end=0, cached=0, image_hash=None):
            req = Request(
                request_id=rid,
                prompt=list(prompt),
                sampling_params=SamplingParams(),
            )
            req.prompt_token_ids = list(prompt)
            req.generation_prompt_start = 10
            req.generation_prompt_persists = True
            req.system_prefix_end = system_end
            req.cached_tokens = cached
            req.vlm_image_hash = image_hash
            scheduler.requests[rid] = req
            return req

        # 1. Req 1 has system_prefix_end=6 AND displaced prompt tail=10:
        #    system_prefix_end wins the side store, while 10 is recorded.
        r1 = make_req("r1", system_end=6, cached=0)
        scheduler._boundary_cache_snapshots["r1"] = {6: raw_6, 10: raw_10, 12: raw_12}
        with patch.object(scheduler, "_extract_cache_states", side_effect=extract):
            res1 = scheduler._prepare_system_prefix_store(
                r1, full_cache, stored_tokens=12
            )
        assert res1 is not None
        assert len(res1[0]) == 6
        digest_text = displaced_prompt_tail_digest(prompt[:10])
        assert scheduler._displaced_prompt_tails.contains(digest_text)

        # 2. VLM request with identical token IDs but different extra_keys must
        #    NOT consume or promote the text prompt's displaced-tail digest.
        r_vlm = make_req("r-vlm", cached=8, image_hash="img-hash-A")
        scheduler._boundary_cache_snapshots["r-vlm"] = {10: raw_10, 12: raw_12}
        with patch.object(scheduler, "_extract_cache_states", side_effect=extract):
            res_vlm = scheduler._prepare_system_prefix_store(
                r_vlm, full_cache, stored_tokens=12
            )
        assert res_vlm is None
        assert scheduler._displaced_prompt_tails.contains(digest_text)

        # 3. Failed override on Req 2 retains the digest so the next repeat can
        #    still promote it.
        r2_fail = make_req("r2-fail", cached=8)
        scheduler._boundary_cache_snapshots["r2-fail"] = {10: raw_10, 12: raw_12}
        with patch.object(
            scheduler, "_get_boundary_store_override", return_value=None
        ):
            assert (
                scheduler._prepare_system_prefix_store(
                    r2_fail, full_cache, stored_tokens=12
                )
                is None
            )
        assert scheduler._displaced_prompt_tails.contains(digest_text)

        # 4. Successful repeat promotes tail 10 and consumes the digest.
        r2_ok = make_req("r2-ok", cached=8)
        scheduler._boundary_cache_snapshots["r2-ok"] = {10: raw_10, 12: raw_12}
        with patch.object(scheduler, "_extract_cache_states", side_effect=extract):
            res2 = scheduler._prepare_system_prefix_store(
                r2_ok, full_cache, stored_tokens=12
            )
        assert res2 is not None
        assert len(res2[0]) == 10
        assert res2[3].tail_terminal_token_count == 10
        assert not scheduler._displaced_prompt_tails.contains(digest_text)

        # 5. system_prefix_end == displaced_end does not re-record the digest,
        #    and scheduler.reset() clears any remaining tracked digests.
        r_same = make_req("r-same", system_end=10, cached=0)
        scheduler._boundary_cache_snapshots["r-same"] = {10: raw_10, 12: raw_12}
        with patch.object(scheduler, "_extract_cache_states", side_effect=extract):
            res_same = scheduler._prepare_system_prefix_store(
                r_same, full_cache, stored_tokens=12
            )
        assert res_same is not None and len(res_same[0]) == 10
        assert not scheduler._displaced_prompt_tails.contains(digest_text)

        scheduler._displaced_prompt_tails.record(digest_text)
        scheduler.reset()
        assert not scheduler._displaced_prompt_tails.contains(digest_text)

    def test_boundary_override_prefers_aligned_snapshot_past_tail(
        self, mock_model, mock_tokenizer
    ):
        """A boundary reached during decode outranks an earlier prefill tail."""
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        request = Request(
            request_id="req-aligned-override",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        scheduler.requests[request.request_id] = request

        raw_tail, raw_aligned = object(), object()
        extracted_aligned = [{"state": ("aligned",)}]
        scheduler._boundary_cache_snapshots[request.request_id] = {
            3: raw_tail,
            4: raw_aligned,
        }

        def extract(raw_cache):
            if raw_cache is raw_aligned:
                return extracted_aligned, "aligned-config"
            raise AssertionError("the tail must not be extracted")

        with patch.object(scheduler, "_extract_cache_states", side_effect=extract):
            result = scheduler._get_boundary_store_override(
                request.request_id, list(range(5))
            )

        assert result is not None
        token_sequence, cache_to_store, _, provider = result
        assert token_sequence == list(range(4))
        assert cache_to_store is extracted_aligned
        assert provider.tail_terminal_token_count is None
        assert 3 not in provider
        assert len(provider) == 0

    def test_cleanup_finished_pre_evals_intermediate_boundary_snapshots(
        self, mock_model, mock_tokenizer
    ):
        """Intermediate boundary snapshot arrays are materialized on engine thread."""
        from omlx import scheduler as sched_mod

        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        scheduler.block_aware_cache = MagicMock()
        scheduler.paged_cache_manager = None

        latest_arr = mx.zeros((1,))
        intermediate_arr = mx.ones((1,))
        latest_cache = [{"state": (latest_arr,), "cache_type": "ArraysCache"}]
        intermediate_cache = [
            {"state": (intermediate_arr,), "cache_type": "ArraysCache"}
        ]
        provider = sched_mod._BoundarySnapshotProvider(
            store=None,
            request_id="req-hot-cache",
            valid_tcs=[4],
            in_memory_snapshots={4: intermediate_cache},
        )

        request = Request(
            request_id="req-hot-cache",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1, 2, 3, 4]
        request.num_prompt_tokens = 4
        request.output_token_ids = [5, 6, 7]
        request._extracted_cache = [{"state": ("final",)}]
        request._model_cache_config = None
        scheduler.running["req-hot-cache"] = request
        scheduler.requests["req-hot-cache"] = request

        with (
            patch.object(
                scheduler,
                "_get_boundary_store_override",
                return_value=([1, 2, 3, 4], latest_cache, None, provider),
            ),
            patch.object(sched_mod.mx, "eval") as eval_,
            patch.object(sched_mod, "_safe_sync_stream"),
        ):
            scheduler._cleanup_finished({"req-hot-cache"})

        eval_.assert_called_once()
        assert eval_.call_args.args == (latest_arr, intermediate_arr)

    def test_boundary_snapshot_synchronizes_generation_stream(
        self, mock_model, mock_tokenizer
    ):
        """Boundary snapshot extraction must synchronize generation_stream
        before accessing batch cache tensors to prevent Metal command buffer conflicts.
        """
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        scheduler.block_aware_cache = MagicMock()
        scheduler._boundary_snapshot_required = True

        mock_batch = MagicMock()
        mock_batch.uids = [42]
        mock_batch.extract_cache.return_value = [MagicMock()]

        scheduler.batch_generator = MagicMock()
        scheduler.batch_generator.active_batch = mock_batch

        request = Request(
            request_id="req-sync",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1, 2]
        request.num_prompt_tokens = 2
        request.output_token_ids = [3, 4]  # Total = 4 (boundary)

        with patch("omlx.scheduler.mx") as mock_mx:
            scheduler._maybe_capture_boundary_snapshot(request, 42)
            mock_mx.synchronize.assert_called()
            mock_mx.stream.assert_called()

    def test_cleanup_finished_synchronizes_before_cache_store(
        self, mock_model, mock_tokenizer
    ):
        """_cleanup_finished must synchronize generation_stream before cache
        storage even when active_batch is None (all requests finished)."""
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        scheduler.block_aware_cache = MagicMock()
        scheduler.paged_cache_manager = None

        # Simulate active_batch = None (all requests finished in this step)
        scheduler.batch_generator = MagicMock()
        scheduler.batch_generator.active_batch = None

        request = Request(
            request_id="req-cleanup-sync",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1, 2, 3, 4]
        request.num_prompt_tokens = 4
        request.output_token_ids = [5]
        request._extracted_cache = [{"state": "cache"}]
        request._model_cache_config = None

        scheduler.running["req-cleanup-sync"] = request
        scheduler.requests["req-cleanup-sync"] = request

        with patch("omlx.scheduler.mx") as mock_mx:
            scheduler._cleanup_finished({"req-cleanup-sync"})
            mock_mx.synchronize.assert_called()
            mock_mx.stream.assert_called()
            # Metal buffer cache clear is now DEFERRED by _DEFERRED_CLEAR_DELAY
            # generation steps to avoid IOKit completeMemory() race (#435).
            # It should NOT be called immediately in _cleanup_finished.
            mock_mx.clear_cache.assert_not_called()
            assert scheduler._deferred_clear_at == (
                scheduler._step_counter + Scheduler._DEFERRED_CLEAR_DELAY
            )

    def test_cleanup_finished_re_raises_command_buffer_error(
        self, mock_model, mock_tokenizer
    ):
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        scheduler.block_aware_cache = MagicMock()
        scheduler.batch_generator = MagicMock()
        request = Request("req-oom", prompt="hello", sampling_params=SamplingParams())
        request.prompt_token_ids = [1, 2, 3, 4]
        request.num_prompt_tokens = 4
        request.output_token_ids = [5]
        request._extracted_cache = [{"state": "cache"}]
        scheduler.running["req-oom"] = scheduler.requests["req-oom"] = request
        error = RuntimeError("[METAL] Command buffer execution failed: Out of Memory")

        with (
            patch("omlx.scheduler.mx") as mock_mx,
            patch.object(
                scheduler, "_collect_arrays_from_extracted_cache", return_value=[1]
            ),
            pytest.raises(RuntimeError, match="Command buffer"),
        ):
            mock_mx.eval.side_effect = error
            scheduler._cleanup_finished({"req-oom"})

        assert scheduler.fail_all_requests() == ["req-oom"]

    def test_prefill_boundary_snapshot_records_rotating_cache(
        self, mock_model, mock_tokenizer
    ):
        """Prefill callback should store rotating boundary snapshots.

        Regression: deliberately leave ``request_id_to_uid`` /
        ``uid_to_request_id`` unset, matching what happens in production
        during prefill (the request has not been inserted into
        BatchGenerator yet). The earlier shape passed a uid that
        resolved to None and silently dropped the snapshot.
        """
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(paged_cache_block_size=4),
        )
        scheduler.block_aware_cache = MagicMock()

        request = Request(
            request_id="req-prefill-boundary",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        scheduler.requests[request.request_id] = request
        scheduler.running[request.request_id] = request

        RotatingStub = type("RotatingKVCache", (), {})
        snapshot_cache = [RotatingStub()]

        scheduler._on_prefill_boundary_snapshot(request.request_id, snapshot_cache, 4)

        assert 4 in scheduler._boundary_cache_snapshots[request.request_id]
        assert (
            scheduler._boundary_cache_snapshots[request.request_id][4] == snapshot_cache
        )
        assert scheduler._boundary_snapshot_required is True
        assert mock_model._omlx_mtp_commit_align == 4

    def test_add_request_arms_mtp_boundary_alignment_before_decode(
        self, mock_model, mock_tokenizer
    ):
        """A prompt shorter than a block meets its first boundary mid-decode, so the
        MTP commit alignment must be armed at admission, not at the first capture."""
        RotatingStub = type("RotatingKVCache", (), {})
        mock_model.make_cache = lambda: [RotatingStub()]
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(paged_cache_block_size=4),
        )
        scheduler.block_aware_cache = MagicMock()
        request = Request(
            request_id="req-short-prompt",
            prompt="hello",
            sampling_params=SamplingParams(),
        )

        scheduler.add_request(request)

        assert scheduler._boundary_snapshot_required is True
        assert mock_model._omlx_mtp_commit_align == 4

    def test_prefill_boundary_snapshot_ignores_non_boundary_token_count(
        self, mock_model, mock_tokenizer
    ):
        """Prefill callback should ignore non-boundary token counts."""
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(paged_cache_block_size=4),
        )
        scheduler.block_aware_cache = MagicMock()

        request = Request(
            request_id="req-prefill-non-boundary",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        scheduler.requests[request.request_id] = request
        scheduler.running[request.request_id] = request

        RotatingStub = type("RotatingKVCache", (), {})
        scheduler._on_prefill_boundary_snapshot(request.request_id, [RotatingStub()], 3)

        assert request.request_id not in scheduler._boundary_cache_snapshots

    def test_prefill_tail_snapshot_source_passes_alignment_guard(
        self, mock_model, mock_tokenizer
    ):
        """Tail sources may record a snapshot off the block grid."""
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(paged_cache_block_size=4),
        )
        scheduler.block_aware_cache = MagicMock()

        request = Request(
            request_id="req-prefill-tail",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        scheduler.requests[request.request_id] = request
        scheduler.running[request.request_id] = request

        RotatingStub = type("RotatingKVCache", (), {})
        snapshot_cache = [RotatingStub()]
        with patch("omlx.scheduler._mtp_priming.capture_tail_boundary") as capture:
            scheduler._emit_prefill_tail_snapshot(request, snapshot_cache, 3)
        capture.assert_called_once_with(mock_model, request.request_id, 3)
        # Other sources stay on the grid.
        scheduler._on_prefill_boundary_snapshot(
            request.request_id, [RotatingStub()], 5, source="completion"
        )
        scheduler._on_prefill_boundary_snapshot(
            request.request_id, [RotatingStub()], 6, source="prefill"
        )

        recorded = scheduler._boundary_cache_snapshots[request.request_id]
        assert set(recorded) == {3}
        assert recorded[3] == snapshot_cache

    @pytest.mark.parametrize(
        "prompt,gen_start,expected",
        [
            ([1, 2, 3, 4, 5, 6, 7, 8, 9], 7, 6),
            # The user text merged into the last prefix token: keep the LCP.
            ([1, 2, 3, 4, 5, 9, 8, 9], 6, 5),
            # The prefix reaches the generation prompt: nothing is shared.
            ([1, 2, 3, 4, 5, 6, 7], 6, 0),
            # On the block grid: the boundary snapshot already covers it.
            ([1, 2, 3, 4, 9, 9, 9], 6, 0),
            # A template that moves the system block shares only a few tokens.
            ([1, 9, 9, 9, 9, 9, 9, 9], 6, 0),
        ],
    )
    def test_resolve_system_prefix_end(
        self, mock_model, mock_tokenizer, prompt, gen_start, expected
    ):
        """The shared prefix ends at the token LCP, off the grid, before the marker."""
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(paged_cache_block_size=4),
        )
        request = Request(
            request_id="req-system", prompt="hello", sampling_params=SamplingParams()
        )
        request.prompt_token_ids = prompt
        request.generation_prompt_start = gen_start
        request.system_prefix_ids = [1, 2, 3, 4, 5, 6]
        scheduler._resolve_system_prefix_end(request)
        assert request.system_prefix_end == expected

    def test_resolve_generation_prompt_start_requires_exact_suffix_match(
        self, mock_model, mock_tokenizer
    ):
        """The marker is accepted only when its tokens end the prompt exactly."""
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(paged_cache_block_size=4),
        )
        scheduler.tokenizer = MagicMock()
        scheduler.tokenizer.encode.side_effect = lambda text, **kw: (
            [8, 9] if text == "<gen>" else [7, 7]
        )

        request = Request(
            request_id="req-gen", prompt="hello", sampling_params=SamplingParams()
        )
        request.prompt_token_ids = [1, 2, 3, 8, 9]
        request.generation_prompt_text = "<gen>"
        scheduler._resolve_generation_prompt_start(request)
        assert request.generation_prompt_start == 3

        mismatch = Request(
            request_id="req-gen-miss", prompt="hello", sampling_params=SamplingParams()
        )
        mismatch.prompt_token_ids = [1, 2, 3, 8, 9]
        mismatch.generation_prompt_text = "<other>"
        scheduler._resolve_generation_prompt_start(mismatch)
        assert mismatch.generation_prompt_start == 0

        # A suffix that spans the whole prompt leaves nothing to reuse.
        whole = Request(
            request_id="req-gen-whole", prompt="hello", sampling_params=SamplingParams()
        )
        whole.prompt_token_ids = [8, 9]
        whole.generation_prompt_text = "<gen>"
        scheduler._resolve_generation_prompt_start(whole)
        assert whole.generation_prompt_start == 0

    def test_emit_prefill_boundary_snapshot_persists_before_uid_assignment(
        self, mock_model, mock_tokenizer
    ):
        """Snapshots emitted during prefill must persist even though the
        request has not yet been inserted into BatchGenerator.

        The regression this guards against: the wrapper used to route
        through ``request_id_to_uid.get(rid, -1)`` →
        ``uid_to_request_id.get(-1)`` → ``None`` → silent return, so
        every block-boundary snapshot during prefill was dropped. For
        hybrid (ArraysCache / GDN) models that meant every non-last
        cached block stored a placeholder and identical-prefix re-
        uploads re-prefilled from scratch.
        """
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(paged_cache_block_size=4),
        )
        scheduler.block_aware_cache = MagicMock()

        request = Request(
            request_id="req-prefill-pre-insert",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        scheduler.requests[request.request_id] = request
        scheduler.running[request.request_id] = request
        # Deliberately do NOT populate request_id_to_uid /
        # uid_to_request_id — that mirrors production state at the
        # time _emit_prefill_boundary_snapshot fires.
        assert request.request_id not in scheduler.request_id_to_uid

        RotatingStub = type("RotatingKVCache", (), {})
        prompt_cache = [RotatingStub()]

        scheduler._emit_prefill_boundary_snapshot(request, prompt_cache, 4)

        assert request.request_id in scheduler._boundary_cache_snapshots
        assert 4 in scheduler._boundary_cache_snapshots[request.request_id]


class TestSchedulerRotatingBlockAlignment:
    """Tests for rotating window/block-size alignment."""

    def test_aligns_block_size_to_rotating_window(self, mock_tokenizer):
        RotatingStub = type("RotatingKVCache", (), {})

        class RotatingModel:
            def __init__(self):
                self.config = MagicMock()
                self.config.num_hidden_layers = 1

            def make_cache(self):
                cache = RotatingStub()
                cache.max_size = 128
                return [cache]

        scheduler = Scheduler(
            model=RotatingModel(),
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(paged_cache_block_size=256),
        )
        scheduler.config.paged_ssd_cache_dir = "/tmp/cache"
        scheduler._align_paged_cache_block_size()

        # window_size=128 is below _ROTATING_BLOCK_SIZE_MIN (512),
        # so it gets rounded up to 512 (smallest multiple of 128 >= 512).
        assert scheduler.config.paged_cache_block_size == 512

    def test_pooling_cache_model_aligns_block_size_to_2048(self, mock_tokenizer):
        RotatingStub = type("RotatingKVCache", (), {})
        PoolingStub = type("PoolingCache", (), {})
        CacheListStub = type("CacheList", (), {})

        class PoolingModel:
            def __init__(self):
                self.config = MagicMock()
                self.config.num_hidden_layers = 2

            def make_cache(self):
                rotating = RotatingStub()
                rotating.max_size = 128
                sparse = CacheListStub()
                inner_rotating = RotatingStub()
                inner_rotating.max_size = 128
                sparse.caches = [inner_rotating, PoolingStub(), PoolingStub()]
                return [rotating, sparse]

        scheduler = Scheduler(
            model=PoolingModel(),
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(paged_cache_block_size=256),
        )
        scheduler.config.paged_ssd_cache_dir = "/tmp/cache"
        scheduler._align_paged_cache_block_size()

        # PoolingCache models (DeepSeek V4 family) target 2048 so prefill
        # chunks reach the regime where the native prefill kernels pay off.
        assert scheduler.config.paged_cache_block_size == 2048

    @staticmethod
    def _mimo_scheduler(mock_tokenizer):
        RotatingStub = type("RotatingKVCache", (), {})

        class MiMoModel:
            model_type = "mimo_v2"

            def __init__(self):
                self.config = MagicMock()
                self.config.num_hidden_layers = 1

            def make_cache(self):
                cache = RotatingStub()
                cache.max_size = 128
                return [cache]

        return Scheduler(
            model=MiMoModel(),
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(paged_cache_block_size=256),
        )

    @pytest.mark.parametrize("floor,expected", [(0, 2048), (4096, 4096), (8192, 8192)])
    def test_mimo_block_size_follows_prefill_floor(
        self, mock_tokenizer, floor, expected
    ):
        """With the prefix cache on, a block below the floor would split the
        wider MiMo chunks back to the block size."""
        scheduler = self._mimo_scheduler(mock_tokenizer)
        scheduler._qwen35_prefill_floor = floor
        scheduler.config.paged_ssd_cache_dir = "/tmp/cache"
        scheduler._align_paged_cache_block_size()
        assert scheduler.config.paged_cache_block_size == expected

    @pytest.mark.parametrize(
        "memory_gb,nax,fused,expected",
        [
            (128, True, True, 8192),
            (256, False, True, 4096),
            (256, True, False, 0),  # unfused 192/128 attention
            (96, True, True, 0),
        ],
    )
    def test_mimo_prefill_floor(self, mock_tokenizer, memory_gb, nax, fused, expected):
        scheduler = self._mimo_scheduler(mock_tokenizer)
        with (
            patch("omlx.settings.get_system_memory", return_value=memory_gb * 1024**3),
            patch("omlx.custom_kernels.nax.is_nax_available", return_value=nax),
            patch.object(
                scheduler_module, "_mimo_fused_full_attention", return_value=fused
            ),
        ):
            assert scheduler._detect_qwen35_prefill_floor() == expected

    def test_multiple_rotating_window_sizes_raise(self, mock_tokenizer):
        RotatingStub = type("RotatingKVCache", (), {})

        class MultiRotatingModel:
            def __init__(self):
                self.config = MagicMock()
                self.config.num_hidden_layers = 2

            def make_cache(self):
                c1 = RotatingStub()
                c1.max_size = 128
                c2 = RotatingStub()
                c2.max_size = 256
                return [c1, c2]

        scheduler = Scheduler(
            model=MultiRotatingModel(),
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(paged_cache_block_size=256),
        )
        scheduler.config.paged_ssd_cache_dir = "/tmp/cache"

        with pytest.raises(ValueError):
            scheduler._align_paged_cache_block_size()

    def test_cleanup_finished_always_calls_remove_for_mapped_uid(
        self, mock_model, mock_tokenizer
    ):
        """_cleanup_finished should always call remove() for UIDs with mapping,
        regardless of whether the UID is in the active batch.
        The new _remove_uid_from_active_batch unconditionally calls remove()."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        request = Request(
            request_id="req-skip-remove",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1, 2]
        request.num_prompt_tokens = 2
        request.output_token_ids = [3]

        uid = 55
        scheduler.running["req-skip-remove"] = request
        scheduler.requests["req-skip-remove"] = request
        scheduler.request_id_to_uid["req-skip-remove"] = uid
        scheduler.uid_to_request_id[uid] = "req-skip-remove"

        scheduler.batch_generator = MagicMock()
        scheduler.batch_generator.active_batch = MagicMock(uids=[77])

        scheduler._cleanup_finished({"req-skip-remove"})

        scheduler.batch_generator.remove.assert_called_once_with([uid])

    def test_cleanup_finished_removes_uid_from_active_batch(
        self, mock_model, mock_tokenizer
    ):
        """_cleanup_finished should remove active UID from batch."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        request = Request(
            request_id="req-remove-active",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1, 2]
        request.num_prompt_tokens = 2
        request.output_token_ids = [3]

        uid = 56
        scheduler.running["req-remove-active"] = request
        scheduler.requests["req-remove-active"] = request
        scheduler.request_id_to_uid["req-remove-active"] = uid
        scheduler.uid_to_request_id[uid] = "req-remove-active"

        scheduler.batch_generator = MagicMock()
        scheduler.batch_generator.active_batch = MagicMock(uids=[uid])

        scheduler._cleanup_finished({"req-remove-active"})

        scheduler.batch_generator.remove.assert_called_once_with([uid])

    def test_cleanup_finished_defers_metal_buffer_cache_clear(
        self, mock_model, mock_tokenizer
    ):
        """_cleanup_finished must defer Metal buffer cache clear (#435).

        Immediate mx.clear_cache() after request completion races with
        IOKit's asynchronous completeMemory() callbacks. Instead,
        _cleanup_finished sets _deferred_clear_at so the clear happens
        after _DEFERRED_CLEAR_DELAY generation steps.
        """
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        request = Request(
            request_id="req-clear-cache",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = [1, 2]
        request.num_prompt_tokens = 2
        request.output_token_ids = [3]

        scheduler.running["req-clear-cache"] = request
        scheduler.requests["req-clear-cache"] = request

        with patch("omlx.scheduler.mx") as mock_mx:
            scheduler._cleanup_finished({"req-clear-cache"})
            # Should NOT clear immediately — deferred to avoid IOKit race
            mock_mx.clear_cache.assert_not_called()
            # Target step should be set for deferred clearing
            assert scheduler._deferred_clear_at == (
                scheduler._step_counter + Scheduler._DEFERRED_CLEAR_DELAY
            )

    @pytest.mark.parametrize(
        "requests,usage_gb,pool_gb,clears",
        [(2, 10, 1, False), (1, 10, 1, True), (2, 41, 1, True), (2, 10, 3, True)],
    )
    def test_deferred_clear_keeps_a_small_pool_while_others_decode(
        self, mock_model, mock_tokenizer, requests, usage_gb, pool_gb, clears
    ):
        gib = 1024**3
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._memory_limit_bytes = 40 * gib
        scheduler._current_usage_bytes = MagicMock(return_value=usage_gb * gib)
        scheduler._deferred_clear_at = scheduler._step_counter + 1
        scheduler.running = {str(i): MagicMock() for i in range(requests)}
        with (
            patch.object(mx, "get_cache_memory", return_value=pool_gb * gib),
            patch("omlx.scheduler._sync_and_clear_cache") as clear,
        ):
            scheduler.step()
        assert clear.called == clears
        assert scheduler._deferred_clear_at is None

    @pytest.mark.parametrize("tokens,kept", [(6, False), (8, True)])
    def test_finished_row_keeps_recurrent_state_only_at_a_block_end(
        self, mock_model, mock_tokenizer, tokens, kept
    ):
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        scheduler._boundary_snapshot_required = True
        bank, state = KVCache(), ArraysCache(2)
        bank.update_and_fetch(*[mx.zeros((1, 1, tokens, 1))] * 2)
        state.cache = [mx.zeros((1, 1))] * 2
        row = scheduler_module._ExtractedRow([state, bank])
        types = scheduler._extract_cache_states(row)[1].get_type_names()
        scheduler._drop_unstorable_state(row)
        assert row == [state if kept else None, bank]
        assert scheduler._extract_cache_states(row)[1].get_type_names() == types
        composite = scheduler_module._ExtractedRow([bank, CacheList(state, bank)])
        scheduler._drop_unstorable_state(composite)
        assert None not in composite

    @pytest.mark.parametrize(
        "usage_gb,store_running,expected",
        [(41, False, "clear,submit"), (39, False, "submit"), (41, True, "submit")],
    )
    def test_cleanup_finished_clears_pool_before_store_under_pressure(
        self, mock_model, mock_tokenizer, usage_gb, store_running, expected
    ):
        """Under pressure, clear the pool before the store takes the lock (#5454)."""
        gib = 1024**3
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        scheduler.block_aware_cache = MagicMock()
        scheduler.paged_cache_manager = None
        scheduler._prefill_memory_guard = True
        scheduler._memory_limit_bytes = 40 * gib
        scheduler._current_usage_bytes = MagicMock(return_value=usage_gb * gib)
        order = []
        executor = scheduler._store_cache_executor = MagicMock()
        executor.submit.side_effect = lambda *args: order.append("submit")
        request = Request(request_id="r", prompt="hi", sampling_params=SamplingParams())
        request.prompt_token_ids = [1, 2, 3, 4]
        request._extracted_cache = [{"state": "cache"}]
        scheduler.running["r"] = scheduler.requests["r"] = request
        # Held like a running store; the timer makes a blocking acquire fail, not hang.
        lock = threading.Lock()
        if store_running:
            lock.acquire()
            threading.Timer(5, lock.release).start()
        with (
            patch.object(scheduler_module, "_mx_buffer_access_lock", lock),
            patch.object(mx, "get_cache_memory", return_value=8 * gib),
            patch(
                "omlx.scheduler._sync_and_clear_cache",
                side_effect=lambda *args: order.append("clear"),
            ),
        ):
            scheduler._cleanup_finished({"r"})

        assert ",".join(order) == expected

    def test_async_store_cache_worker_releases_buffer_lock_between_blocks(
        self, mock_model, mock_tokenizer, tmp_path
    ):
        config = SchedulerConfig(paged_cache_block_size=4)
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)
        ssd_manager = PagedSSDCacheManager(
            cache_dir=tmp_path / "ssd",
            max_size_bytes=16 * 1024 * 1024,
            hot_cache_max_bytes=16 * 1024 * 1024,
        )
        paged_manager = PagedCacheManager(
            block_size=4,
            max_blocks=16,
            initial_blocks=16,
            model_name="test-model",
        )
        scheduler.paged_cache_manager = paged_manager
        scheduler.block_aware_cache = BlockAwarePrefixCache(
            model=mock_model,
            paged_cache_manager=paged_manager,
            paged_ssd_cache_manager=ssd_manager,
        )
        keys = mx.ones((1, 2, 8, 16), dtype=mx.bfloat16)
        values = mx.ones((1, 2, 8, 16), dtype=mx.bfloat16)
        mx.eval(keys, values)
        cache_to_store = [
            {
                "state": (keys, values),
                "meta_state": (),
                "cache_type": "KVCache",
                "class_name": "KVCache",
            }
        ]

        entered_put = threading.Event()
        release_put = threading.Event()
        original_put = ssd_manager._hot_cache_put

        def gated_put(block_hash: bytes, entry: dict) -> None:
            if not entered_put.is_set():
                entered_put.set()
                assert release_put.wait(timeout=5.0)
            original_put(block_hash, entry)

        try:
            with patch.object(ssd_manager, "_hot_cache_put", side_effect=gated_put):
                worker = threading.Thread(
                    target=scheduler._async_store_cache_worker,
                    args=(
                        "req-lock-scope",
                        [1, 2, 3, 4, 5, 6, 7, 8],
                        cache_to_store,
                        None,
                        None,
                        None,
                        None,
                        None,
                    ),
                )
                worker.start()
                assert entered_put.wait(timeout=5.0)
                acquired = metal_sync._mx_buffer_access_lock.acquire(blocking=False)
                if acquired:
                    metal_sync._mx_buffer_access_lock.release()
                release_put.set()
                worker.join(timeout=5.0)

            assert not worker.is_alive()
            assert acquired is True
            assert ssd_manager.get_stats().saves == 2
        finally:
            ssd_manager.close()

    def test_cleanup_finished_skips_clear_cache_when_no_finished(
        self, mock_model, mock_tokenizer
    ):
        """_cleanup_finished must not schedule deferred clear when no requests finished."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        with patch("omlx.scheduler.mx") as mock_mx:
            scheduler._cleanup_finished(set())
            mock_mx.clear_cache.assert_not_called()
            assert scheduler._deferred_clear_at is None

    def test_cleanup_finished_extends_deferred_clear_for_concurrent_completions(
        self, mock_model, mock_tokenizer
    ):
        """Concurrent completions must extend the deferred clear window (#557).

        With max_num_seqs > 1, two requests can finish in the same batch
        or in consecutive steps. Each completion must get a full
        _DEFERRED_CLEAR_DELAY window from its own finish step, otherwise
        the second request's KV cache blocks can be re-allocated before
        IOKit finishes completeMemory() callbacks.
        """
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        # Simulate first completion at step 0
        req1 = Request(
            request_id="req-concurrent-1",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        req1.prompt_token_ids = [1, 2]
        req1.num_prompt_tokens = 2
        req1.output_token_ids = [3]
        scheduler.running["req-concurrent-1"] = req1
        scheduler.requests["req-concurrent-1"] = req1

        with patch("omlx.scheduler.mx"):
            scheduler._cleanup_finished({"req-concurrent-1"})
        first_target = scheduler._deferred_clear_at
        assert first_target == scheduler._step_counter + Scheduler._DEFERRED_CLEAR_DELAY

        # Advance step counter to simulate a later step
        scheduler._step_counter += 3

        # Simulate second completion at step 3
        req2 = Request(
            request_id="req-concurrent-2",
            prompt="world",
            sampling_params=SamplingParams(),
        )
        req2.prompt_token_ids = [4, 5]
        req2.num_prompt_tokens = 2
        req2.output_token_ids = [6]
        scheduler.running["req-concurrent-2"] = req2
        scheduler.requests["req-concurrent-2"] = req2

        with patch("omlx.scheduler.mx"):
            scheduler._cleanup_finished({"req-concurrent-2"})

        # Target must be extended to cover the second completion's full window
        second_target = scheduler._step_counter + Scheduler._DEFERRED_CLEAR_DELAY
        assert scheduler._deferred_clear_at == second_target
        assert scheduler._deferred_clear_at > first_target


class TestSchedulerArraysCacheBlockAlignment:
    """ArraysCache boundaries must match the effective prefill chunk."""

    @pytest.mark.parametrize("nested", [False, True])
    def test_deepseek_v41_subclass_uses_8192_boundaries(
        self, mock_tokenizer, tmp_path, nested
    ):
        model = self._hybrid_model(model_type="deepseek_v41")
        model.make_cache = lambda: [
            CacheList(KVCache(), DeepseekV41Cache(4))
            if nested
            else DeepseekV41Cache(4)
        ]
        scheduler = Scheduler(
            model=model,
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(
                paged_ssd_cache_dir=str(tmp_path),
                paged_cache_block_size=256,
                prefill_step_size=2048,
            ),
        )
        try:
            assert scheduler._model_has_arrays_cache()
            assert scheduler._qwen35_prefill_floor == 8192
            assert scheduler.config.paged_cache_block_size == 8192
            assert scheduler._prefill_step_size_for_progress(0, 9216) == 8192
        finally:
            scheduler.shutdown()

    def test_plain_kv_cache_is_not_arrays_cache(self):
        assert not Scheduler._cache_tree_has_arrays_cache(KVCache())

    @pytest.mark.parametrize("speed", [False, True])
    def test_mistral_offload_prefill_aligns_cache_boundaries(
        self, mock_tokenizer, tmp_path, speed
    ):
        with patch("omlx.custom_kernels.nax.is_nax_available", return_value=False):
            scheduler = Scheduler(
                model=self._hybrid_model("mistral_large5"),
                tokenizer=mock_tokenizer,
                config=SchedulerConfig(
                    paged_ssd_cache_dir=str(tmp_path),
                    moe_offload_active=True,
                    prefill_speed_priority=speed,
                ),
            )
        try:
            assert scheduler._prefill_step_size_for_progress(0, 14790) == 8192
            assert scheduler.config.paged_cache_block_size == 8192
            charge = 8192 if speed else scheduler._prefill_min_chunk_tokens
            assert scheduler._admission_charge_tokens(32768) == charge
            assert scheduler._prefill_forward_kwargs(8192)["expert_batch_step"] == 2048
        finally:
            scheduler.shutdown()

    @staticmethod
    def _hybrid_model(model_type="qwen3_5_moe"):
        class ArraysCache:
            def __init__(self):
                self.state = [mx.zeros((1,))]

            def size(self):
                return 0

        class HybridModel:
            def __init__(self):
                self.config = SimpleNamespace(
                    model_type=model_type,
                    num_hidden_layers=1,
                )
                self.model_type = model_type
                self.prefill_calls = []

            def make_cache(self):
                return [ArraysCache()]

            def __call__(self, tokens, cache=None, **kwargs):
                self.prefill_calls.append(int(tokens.shape[1]))
                return mx.zeros((1, tokens.shape[1], 1))

        return HybridModel()

    @pytest.mark.parametrize(
        ("model_type", "expected"),
        [("qwen3_5_moe", 4096), ("qwen3_5", 2048), ("prism_hadamard_qwen35", 2048)],
    )
    def test_qwen35_wide_prefill_aligns_block_size(
        self, mock_tokenizer, tmp_path, model_type, expected
    ):
        with (
            patch("omlx.settings.get_system_memory", return_value=64 * 1024**3),
            patch("omlx.custom_kernels.nax.is_nax_available", return_value=False),
        ):
            scheduler = Scheduler(
                model=self._hybrid_model(model_type),
                tokenizer=mock_tokenizer,
                config=SchedulerConfig(
                    paged_ssd_cache_dir=str(tmp_path),
                    paged_cache_block_size=256,
                ),
            )

        try:
            assert scheduler._prefill_step_size_for_progress(0, 4096) == expected
            assert scheduler.config.paged_cache_block_size == expected
        finally:
            scheduler.shutdown()

    @pytest.mark.parametrize(
        "model_type", ["qwen4_exp_text", "qwen4_moe_text", "glm5_next"]
    )
    def test_sparse_hybrid_wide_prefill_aligns_block_size_to_4096(
        self, mock_tokenizer, tmp_path, model_type
    ):
        with (
            patch("omlx.settings.get_system_memory", return_value=256 * 1024**3),
            patch("omlx.custom_kernels.nax.is_nax_available", return_value=False),
            patch(
                "omlx.custom_kernels.attention.fast.is_native_available",
                return_value=True,
            ),
            patch(
                "omlx.custom_kernels.attention.fast.has_symbol",
                return_value=True,
            ),
        ):
            scheduler = Scheduler(
                model=self._hybrid_model(model_type=model_type),
                tokenizer=mock_tokenizer,
                config=SchedulerConfig(
                    paged_ssd_cache_dir=str(tmp_path),
                    paged_cache_block_size=256,
                ),
            )

        try:
            assert scheduler._qwen35_prefill_floor == 4096
            assert scheduler._prefill_step_size_for_progress(0, 4096) == 4096
            assert scheduler.config.paged_cache_block_size == 4096
        finally:
            scheduler.shutdown()

    @pytest.mark.parametrize(
        ("nax_sparse_mla", "memory_gb", "expected"),
        [(True, 256, 4096), (True, 96, 4096), (True, 48, 0), (False, 256, 0)],
    )
    def test_glm5_next_nax_host_prefill_step(
        self, mock_tokenizer, tmp_path, nax_sparse_mla, memory_gb, expected
    ):
        """On NAX hosts GLM-5.3 takes 4096-token chunks (and blocks) when the
        tensor-unit sparse MLA path is available."""
        fake = SimpleNamespace(nax_sparse_mla_available=lambda: nax_sparse_mla)
        with (
            patch.dict(
                sys.modules, {"omlx.patches.glm_moe_dsa.sparse_mla_nax": fake}
            ),
            patch(
                "omlx.settings.get_system_memory",
                return_value=memory_gb * 1024**3,
            ),
            patch("omlx.custom_kernels.nax.is_nax_available", return_value=True),
            patch(
                "omlx.custom_kernels.attention.fast.is_native_available",
                return_value=True,
            ),
            patch(
                "omlx.custom_kernels.attention.fast.has_symbol",
                return_value=True,
            ),
        ):
            scheduler = Scheduler(
                model=self._hybrid_model(model_type="glm5_next"),
                tokenizer=mock_tokenizer,
                config=SchedulerConfig(
                    paged_ssd_cache_dir=str(tmp_path),
                    paged_cache_block_size=256,
                ),
            )

        try:
            step = expected or 2048
            assert scheduler._qwen35_prefill_floor == expected
            assert scheduler._prefill_step_size_for_progress(0, 16384) == step
            assert scheduler.config.paged_cache_block_size == step
        finally:
            scheduler.shutdown()

    @pytest.mark.parametrize(
        ("native_available", "symbol_available"),
        [(False, False), (True, False)],
    )
    @pytest.mark.parametrize("model_type", ["qwen4_exp_text", "glm5_next"])
    def test_sparse_hybrid_keeps_2048_without_sparse_native_path(
        self,
        mock_tokenizer,
        tmp_path,
        model_type,
        native_available,
        symbol_available,
    ):
        with (
            patch("omlx.settings.get_system_memory", return_value=256 * 1024**3),
            patch("omlx.custom_kernels.nax.is_nax_available", return_value=False),
            patch(
                "omlx.custom_kernels.attention.fast.is_native_available",
                return_value=native_available,
            ),
            patch(
                "omlx.custom_kernels.attention.fast.has_symbol",
                return_value=symbol_available,
            ),
        ):
            scheduler = Scheduler(
                model=self._hybrid_model(model_type=model_type),
                tokenizer=mock_tokenizer,
                config=SchedulerConfig(
                    paged_ssd_cache_dir=str(tmp_path),
                    paged_cache_block_size=256,
                ),
            )

        try:
            assert scheduler._qwen35_prefill_floor == 0
            assert scheduler._prefill_step_size_for_progress(0, 4096) == 2048
            assert scheduler.config.paged_cache_block_size == 2048
        finally:
            scheduler.shutdown()

    @pytest.mark.parametrize("paged", [True, False])
    def test_qwen4_long_prompt_uses_wide_block_grid(
        self, mock_tokenizer, tmp_path, paged
    ):
        with (
            patch("omlx.settings.get_system_memory", return_value=128 * 1024**3),
            patch("omlx.custom_kernels.nax.is_nax_available", return_value=True),
            patch(
                "omlx.custom_kernels.attention.fast.is_native_available",
                return_value=True,
            ),
            patch(
                "omlx.custom_kernels.attention.fast.has_symbol",
                return_value=True,
            ),
        ):
            scheduler = Scheduler(
                model=self._hybrid_model(model_type="qwen4_exp_text"),
                tokenizer=mock_tokenizer,
                config=SchedulerConfig(
                    prefill_step_size=2048,
                    paged_ssd_cache_dir=str(tmp_path) if paged else None,
                    paged_cache_block_size=256,
                ),
            )

        try:
            step = scheduler._prefill_step_size_for_progress
            assert scheduler._qwen4_wide_prefill_step == 8192
            # Resident PLE (no gather-ahead): the first chunk is wide too.
            assert scheduler._qwen4_wide_first_chunk is True
            assert step(0, 16384) == 8192
            assert step(0, 4095) == 8192
            if paged:
                # After the first chunk the rest runs wide; the block clamp
                # ends each wide request on the 8192 grid.
                assert scheduler.config.paged_cache_block_size == 8192
                assert step(2048, 2047) == 8192
                assert step(2048, 2048) == 8192
                assert step(2048, 8191) == 8192
                assert step(2048, 14336) == 8192
            else:
                # Without the clamp the wide step itself ends on the 8192 grid.
                assert step(2048, 2047) == 6144
                assert step(2048, 2048) == 6144
                assert step(2048, 8191) == 6144
                assert step(2048, 14336) == 6144
        finally:
            scheduler.shutdown()

    def test_qwen4_gather_ahead_ple_keeps_narrow_first_chunk(
        self, mock_tokenizer, tmp_path
    ):
        model = self._hybrid_model(model_type="qwen4_exp_text")
        model.prefetch_ple = lambda next_ids, current_ids: None
        model.ple_gathers_ahead = lambda: True
        with (
            patch("omlx.settings.get_system_memory", return_value=128 * 1024**3),
            patch("omlx.custom_kernels.nax.is_nax_available", return_value=True),
            patch(
                "omlx.custom_kernels.attention.fast.is_native_available",
                return_value=True,
            ),
            patch(
                "omlx.custom_kernels.attention.fast.has_symbol",
                return_value=True,
            ),
        ):
            scheduler = Scheduler(
                model=model,
                tokenizer=mock_tokenizer,
                config=SchedulerConfig(prefill_step_size=2048),
            )

        try:
            step = scheduler._prefill_step_size_for_progress
            assert scheduler._qwen4_wide_first_chunk is False
            assert step(0, 16384) == 2048
            assert step(2048, 14336) == 6144
        finally:
            scheduler.shutdown()

    def test_qwen35_nax_host_keeps_2048_block(self, mock_tokenizer, tmp_path):
        with (
            patch("omlx.settings.get_system_memory", return_value=64 * 1024**3),
            patch("omlx.custom_kernels.nax.is_nax_available", return_value=True),
        ):
            scheduler = Scheduler(
                model=self._hybrid_model(),
                tokenizer=mock_tokenizer,
                config=SchedulerConfig(
                    paged_ssd_cache_dir=str(tmp_path),
                    paged_cache_block_size=256,
                ),
            )

        try:
            assert scheduler._qwen35_prefill_floor == 0
            assert scheduler._prefill_step_size_for_progress(0, 4096) == 2048
            assert scheduler.config.paged_cache_block_size == 2048
        finally:
            scheduler.shutdown()

    def test_qwen35_small_host_keeps_2048_block(self, mock_tokenizer, tmp_path):
        with patch("omlx.settings.get_system_memory", return_value=32 * 1024**3):
            scheduler = Scheduler(
                model=self._hybrid_model(),
                tokenizer=mock_tokenizer,
                config=SchedulerConfig(
                    paged_ssd_cache_dir=str(tmp_path),
                    paged_cache_block_size=256,
                ),
            )

        try:
            assert scheduler._qwen35_prefill_floor == 0
            assert scheduler.config.paged_cache_block_size == 2048
        finally:
            scheduler.shutdown()

    def test_non_qwen_arrays_cache_keeps_2048_block(
        self, mock_tokenizer, tmp_path
    ):
        with patch("omlx.settings.get_system_memory", return_value=64 * 1024**3):
            scheduler = Scheduler(
                model=self._hybrid_model(model_type="other_hybrid"),
                tokenizer=mock_tokenizer,
                config=SchedulerConfig(
                    paged_ssd_cache_dir=str(tmp_path),
                    paged_cache_block_size=256,
                ),
            )

        try:
            assert scheduler._qwen35_prefill_floor == 0
            assert scheduler.config.paged_cache_block_size == 2048
        finally:
            scheduler.shutdown()

    def test_custom_prefill_step_raises_arrays_block(self, mock_tokenizer, tmp_path):
        scheduler = Scheduler(
            model=self._hybrid_model(model_type="other_hybrid"),
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(
                prefill_step_size=4096,
                paged_ssd_cache_dir=str(tmp_path),
                paged_cache_block_size=256,
            ),
        )

        try:
            assert scheduler._qwen35_prefill_floor == 0
            assert scheduler.config.paged_cache_block_size == 4096
        finally:
            scheduler.shutdown()

    def test_explicit_larger_block_is_preserved(self, mock_tokenizer, tmp_path):
        with (
            patch("omlx.settings.get_system_memory", return_value=64 * 1024**3),
            patch("omlx.custom_kernels.nax.is_nax_available", return_value=False),
        ):
            scheduler = Scheduler(
                model=self._hybrid_model(),
                tokenizer=mock_tokenizer,
                config=SchedulerConfig(
                    paged_ssd_cache_dir=str(tmp_path),
                    paged_cache_block_size=8192,
                ),
            )

        try:
            assert scheduler._qwen35_prefill_floor == 4096
            assert scheduler.config.paged_cache_block_size == 8192
        finally:
            scheduler.shutdown()

    def test_qwen35_cache_boundary_does_not_split_4096_prefill(
        self, mock_tokenizer, tmp_path
    ):
        model = self._hybrid_model()
        with (
            patch("omlx.settings.get_system_memory", return_value=64 * 1024**3),
            patch("omlx.custom_kernels.nax.is_nax_available", return_value=False),
        ):
            scheduler = Scheduler(
                model=model,
                tokenizer=mock_tokenizer,
                config=SchedulerConfig(
                    paged_ssd_cache_dir=str(tmp_path),
                    paged_cache_block_size=256,
                ),
            )

        request = Request(
            request_id="qwen-wide-prefill",
            prompt=list(range(4097)),
            sampling_params=SamplingParams(),
        )
        request.prompt_token_ids = list(range(4097))
        request.num_prompt_tokens = 4097
        request.benchmark_trace = True

        try:
            with patch.object(scheduler, "_emit_prefill_boundary_snapshot"):
                scheduler._do_external_prefill(
                    request,
                    request.prompt_token_ids,
                    model.make_cache(),
                )

            assert model.prefill_calls == [4096]
            assert request.benchmark_prefill_chunks == [4096]
            assert request.benchmark_cache_block_size == 4096
        finally:
            scheduler.shutdown()


class TestPeriodicClearGating:
    """Tests for the conditional periodic clear (#978/#1040 mitigation)."""

    def test_periodic_clear_skipped_when_cache_below_threshold(
        self, mock_model, mock_tokenizer
    ):
        """Periodic clear should NOT fire when MLX buffer pool is small.

        The pre-fix behavior fired every mlx_cache_cleanup_interval steps
        unconditionally, producing IOGPUFamily refcount transitions even
        when there was nothing meaningful to release. After the fix, the
        clear only fires when accumulated cache memory exceeds the
        threshold (memory_limit/3 or absolute 2 GiB floor).
        """
        from omlx import scheduler as sched_mod

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._step_counter = scheduler.config.mlx_cache_cleanup_interval
        scheduler._memory_limit_bytes = 0  # → use absolute 2 GiB threshold

        # 1 GiB cached, well under the 2 GiB threshold
        with patch.object(sched_mod.mx, "get_cache_memory", return_value=1 * 1024**3):
            assert scheduler._should_periodic_clear_cache() is False

    def test_periodic_clear_fires_when_cache_above_threshold(
        self, mock_model, mock_tokenizer
    ):
        """Periodic clear must fire when MLX buffer pool exceeds threshold."""
        from omlx import scheduler as sched_mod

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._step_counter = scheduler.config.mlx_cache_cleanup_interval
        scheduler._memory_limit_bytes = 0  # → 2 GiB absolute floor

        # 3 GiB cached, exceeds the 2 GiB threshold
        with patch.object(sched_mod.mx, "get_cache_memory", return_value=3 * 1024**3):
            assert scheduler._should_periodic_clear_cache() is True

    def test_periodic_clear_threshold_scales_with_memory_limit(
        self, mock_model, mock_tokenizer
    ):
        """Threshold must be max(memory_limit/3, 2 GiB) when limit is set."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        # Limit 30 GiB → threshold 10 GiB (memory_limit / 3)
        scheduler._memory_limit_bytes = 30 * 1024**3
        assert scheduler._periodic_clear_threshold_bytes() == 10 * 1024**3

        # Limit 3 GiB → threshold 2 GiB (floor wins)
        scheduler._memory_limit_bytes = 3 * 1024**3
        assert scheduler._periodic_clear_threshold_bytes() == 2 * 1024**3

        # No limit → 2 GiB absolute floor
        scheduler._memory_limit_bytes = 0
        assert scheduler._periodic_clear_threshold_bytes() == 2 * 1024**3

    def test_early_kv_growth_waits_for_the_deferred_clear(
        self, mock_model, mock_tokenizer, monkeypatch
    ):
        """One early-grown bank at a time: the next waits for the #435-delayed clear."""
        from omlx.patches import vlm_batch_kv_capacity as capacity

        monkeypatch.setattr(capacity, "_early_growth", {"allowed": False, "grown": True})
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._pace_early_kv_growth()
        assert scheduler._deferred_clear_at == (
            scheduler._step_counter + Scheduler._DEFERRED_CLEAR_DELAY
        )
        assert capacity._early_growth == {"allowed": False, "grown": False}
        scheduler._deferred_clear_at = None
        scheduler._pace_early_kv_growth()
        assert capacity._early_growth["allowed"] is True


class TestExtractCacheStatesCacheList:
    """Tests for CacheList handling in _extract_cache_states."""

    @pytest.fixture
    def scheduler(self):
        """Create a minimal scheduler mock for testing _extract_cache_states."""
        from omlx.scheduler import Scheduler

        mock_scheduler = MagicMock(spec=Scheduler)
        mock_scheduler.model_name = "test"
        mock_scheduler._extract_cache_states = Scheduler._extract_cache_states.__get__(
            mock_scheduler, Scheduler
        )
        return mock_scheduler

    def test_extract_cache_states_cache_list(self, scheduler):
        """Test CacheList layer extraction."""
        # Create a mock CacheList object
        mock_kv_sub = MagicMock(spec=[])
        mock_kv_sub.__class__ = type("KVCache", (), {})
        mock_kv_sub.state = (MagicMock(), MagicMock())
        mock_kv_sub.meta_state = (32,)

        mock_cache_list = MagicMock(spec=[])
        mock_cache_list.__class__ = type("CacheList", (), {})
        mock_cache_list.caches = (mock_kv_sub,)
        mock_cache_list.state = [(MagicMock(), MagicMock())]  # CacheList.state
        mock_cache_list.meta_state = (["KVCache"], [(32,)])

        # Standard KVCache layer
        mock_kv = MagicMock(spec=[])
        mock_kv.__class__ = type("KVCache", (), {})
        mock_kv.state = (MagicMock(), MagicMock())
        mock_kv.meta_state = (64,)

        raw_cache = [mock_cache_list, mock_kv]

        extracted, config = scheduler._extract_cache_states(raw_cache)

        assert len(extracted) == 2
        assert extracted[0]["class_name"] == "CacheList"
        assert extracted[0]["cache_type"] == "CacheList"
        assert isinstance(extracted[0]["state"], list)
        assert isinstance(extracted[0]["meta_state"], tuple)
        assert len(extracted[0]["meta_state"]) == 2

    def test_extract_cache_states_cache_list_no_handlers(self, scheduler):
        """Test CacheList extraction when HAS_CACHE_TYPE_HANDLERS=False."""
        # Use real stub classes so type(obj).__name__ returns the correct name
        # (needed because the fallback branch uses type().__name__ for detection)
        KVCacheStub = type(
            "KVCache",
            (),
            {
                "state": (MagicMock(), MagicMock()),
                "meta_state": (32,),
            },
        )
        mock_kv_sub = KVCacheStub()

        CacheListStub = type(
            "CacheList",
            (),
            {
                "caches": (mock_kv_sub,),
                "state": [(MagicMock(), MagicMock())],
                "meta_state": (["KVCache"], [(32,)]),
            },
        )
        mock_cache_list = CacheListStub()

        raw_cache = [mock_cache_list]

        # Patch HAS_CACHE_TYPE_HANDLERS to False
        with patch("omlx.scheduler.HAS_CACHE_TYPE_HANDLERS", False):
            extracted, config = scheduler._extract_cache_states(raw_cache)

        # Must still have 1 extracted entry (Issue #1: no layer count mismatch)
        assert len(extracted) == 1
        assert extracted[0]["class_name"] == "CacheList"
        assert isinstance(extracted[0]["state"], list)


class TestExtractCacheStatesRotatingNormalization:
    """Tests for RotatingKVCache snapshot normalization during extraction."""

    def test_extract_cache_states_normalizes_oversized_rotating_snapshot(
        self, mock_model, mock_tokenizer
    ):
        """Oversized rotating snapshot should be canonicalized to max_size."""
        mx = pytest.importorskip("mlx.core")
        cache_mod = pytest.importorskip("mlx_lm.models.cache")
        RotatingKVCache = cache_mod.RotatingKVCache

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        rotating = RotatingKVCache(max_size=128, keep=0)
        rotating.keys = mx.arange(255).reshape(1, 1, 255, 1)
        rotating.values = mx.arange(1000, 1255).reshape(1, 1, 255, 1)
        rotating.offset = 1280
        rotating._idx = 255

        expected_keys = rotating.keys[..., -128:, :]
        expected_values = rotating.values[..., -128:, :]

        extracted, _ = scheduler._extract_cache_states([rotating])

        assert len(extracted) == 1
        normalized_keys, normalized_values = extracted[0]["state"]
        normalized_meta = tuple(extracted[0]["meta_state"])

        assert normalized_keys.shape == (1, 1, 128, 1)
        assert normalized_values.shape == (1, 1, 128, 1)
        assert bool(mx.all(normalized_keys == expected_keys).item())
        assert bool(mx.all(normalized_values == expected_values).item())
        assert normalized_meta == ("0", "128", "1280", "128")

    def test_extract_cache_states_normalizes_buffered_rotating_snapshot(
        self, mock_model, mock_tokenizer
    ):
        """mlx-vlm MTP BufferedRotatingKVCache should use rotating semantics."""
        mx = pytest.importorskip("mlx.core")

        class BufferedRotatingKVCache:
            def __init__(self):
                self.keys = mx.arange(255).reshape(1, 1, 255, 1)
                self.values = mx.arange(1000, 1255).reshape(1, 1, 255, 1)
                self.keep = 0
                self.max_size = 128
                self.offset = 1280
                self._idx = 255

            @property
            def state(self):
                return self.keys, self.values

            @property
            def meta_state(self):
                return ("0", "128", "1280", "255", "1025", "64")

            def _temporal_order(self, tensor):
                return tensor

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        buffered = BufferedRotatingKVCache()

        expected_keys = buffered.keys[..., -128:, :]
        expected_values = buffered.values[..., -128:, :]

        extracted, _ = scheduler._extract_cache_states([buffered])

        assert len(extracted) == 1
        assert extracted[0]["class_name"] == "BufferedRotatingKVCache"
        assert extracted[0]["cache_type"] == "RotatingKVCache"
        normalized_keys, normalized_values = extracted[0]["state"]
        normalized_meta = tuple(extracted[0]["meta_state"])

        assert normalized_keys.shape == (1, 1, 128, 1)
        assert normalized_values.shape == (1, 1, 128, 1)
        assert bool(mx.all(normalized_keys == expected_keys).item())
        assert bool(mx.all(normalized_values == expected_values).item())
        assert normalized_meta == ("0", "128", "1280", "128")

    def test_extract_cache_states_normalizes_nested_cachelist_rotating_snapshot(
        self, mock_model, mock_tokenizer
    ):
        """CacheList sub-caches should receive the same rotating normalization."""
        mx = pytest.importorskip("mlx.core")
        cache_mod = pytest.importorskip("mlx_lm.models.cache")
        CacheList = cache_mod.CacheList
        RotatingKVCache = cache_mod.RotatingKVCache

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        rotating = RotatingKVCache(max_size=128, keep=0)
        rotating.keys = mx.arange(255).reshape(1, 1, 255, 1)
        rotating.values = mx.arange(1000, 1255).reshape(1, 1, 255, 1)
        rotating.offset = 1280
        rotating._idx = 255
        cache_list = CacheList(rotating)

        expected_keys = rotating.keys[..., -128:, :]
        expected_values = rotating.values[..., -128:, :]

        extracted, _ = scheduler._extract_cache_states([cache_list])

        assert len(extracted) == 1
        assert extracted[0]["class_name"] == "CacheList"
        sub_states = extracted[0]["state"]
        sub_class_names, sub_meta_states = extracted[0]["meta_state"]
        normalized_keys, normalized_values = sub_states[0]

        assert sub_class_names == ["RotatingKVCache"]
        assert tuple(sub_meta_states[0]) == ("0", "128", "1280", "128")
        assert normalized_keys.shape == (1, 1, 128, 1)
        assert normalized_values.shape == (1, 1, 128, 1)
        assert bool(mx.all(normalized_keys == expected_keys).item())
        assert bool(mx.all(normalized_values == expected_values).item())


class TestSchedulerSSDLayerSignature:
    """Tests for pre-lookup SSD layer signature refresh."""

    def test_refresh_uses_final_turboquant_layout_and_sweeps(
        self, mock_tokenizer, tmp_path
    ):
        from mlx_lm.models.cache import KVCache

        from omlx.cache.paged_ssd_cache import (
            PagedSSDBlockMetadata,
            _cache_compat_signature,
        )

        class TwoLayerModel:
            config = SimpleNamespace(
                num_hidden_layers=2,
                num_key_value_heads=2,
                num_attention_heads=2,
                head_dim=32,
            )

            def make_cache(self):
                return [KVCache(), KVCache()]

        scheduler = Scheduler(
            model=TwoLayerModel(),
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(
                paged_ssd_cache_dir=str(tmp_path),
                paged_cache_block_size=4,
                model_name="test-model",
            ),
        )
        try:
            manager = scheduler.paged_ssd_cache_manager
            assert manager is not None
            assert manager._expected_layer_cache_types is None

            stale = PagedSSDBlockMetadata(
                block_hash=b"stale".ljust(32, b"\0"),
                file_path=tmp_path / "stale.safetensors",
                file_size=1024,
                token_count=4,
                created_at=0.0,
                last_access=0.0,
                num_layers=2,
                model_name="test-model",
                block_size=4,
                layer_cache_types=["KVCache", "KVCache"],
            )
            fresh = PagedSSDBlockMetadata(
                block_hash=b"fresh".ljust(32, b"\0"),
                file_path=tmp_path / "fresh.safetensors",
                file_size=1024,
                token_count=4,
                created_at=0.0,
                last_access=0.0,
                num_layers=2,
                model_name="test-model",
                block_size=4,
                layer_cache_types=["TurboQuantKVCache", "KVCache"],
                # TurboQuant blocks must prove their bit depth to survive a
                # sweep under an active depth expectation (#2045); this is
                # the signature the save path stamps since the fix.
                cache_signature=_cache_compat_signature(
                    model_name="test-model",
                    num_layers=2,
                    block_size=4,
                    layer_cache_types=["TurboQuantKVCache", "KVCache"],
                    turboquant_kv_bits=4.0,
                ),
            )
            manager._index.add(stale)
            manager._index.add(fresh)

            scheduler._turboquant_kv_bits = 4.0
            scheduler._turboquant_skip_last = True

            layer_cache_types = scheduler.refresh_ssd_layer_signature()

            assert layer_cache_types == ["TurboQuantKVCache", "KVCache"]
            assert manager._expected_layer_cache_types == layer_cache_types
            assert manager._index.get(stale.block_hash) is None
            assert manager._index.get(fresh.block_hash) is not None
        finally:
            scheduler.shutdown()

    def test_refresh_infers_layout_without_model_make_cache(
        self, mock_tokenizer, tmp_path
    ):
        # Plain dense models (most mlx-lm architectures) define no
        # make_cache; the request path builds their caches through
        # make_prompt_cache's per-layer KVCache fallback. The refresh must
        # infer through the same fallback — requiring model.make_cache made
        # it a silent no-op for these models, so the manager never learned
        # the TurboQuant bit depth and mixed-width blocks kept loading
        # after a turboquant_kv_bits change (#2045).
        from omlx.cache.paged_ssd_cache import (
            PagedSSDBlockMetadata,
            _cache_compat_signature,
        )

        turbo_types = ["TurboQuantKVCache", "KVCache"]

        class PlainDenseModel:
            config = SimpleNamespace(
                num_hidden_layers=2,
                num_key_value_heads=2,
                num_attention_heads=2,
                head_dim=32,
            )
            layers = [object(), object()]

        scheduler = Scheduler(
            model=PlainDenseModel(),
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(
                paged_ssd_cache_dir=str(tmp_path),
                paged_cache_block_size=4,
                model_name="test-model",
            ),
        )
        try:
            manager = scheduler.paged_ssd_cache_manager
            assert manager is not None

            def _block(block_hash: bytes, bits: float | None) -> PagedSSDBlockMetadata:
                return PagedSSDBlockMetadata(
                    block_hash=block_hash,
                    file_path=tmp_path / "never-touched.safetensors",
                    file_size=1024,
                    token_count=4,
                    created_at=0.0,
                    last_access=0.0,
                    num_layers=2,
                    model_name="test-model",
                    block_size=4,
                    layer_cache_types=turbo_types,
                    cache_signature=_cache_compat_signature(
                        model_name="test-model",
                        num_layers=2,
                        block_size=4,
                        layer_cache_types=turbo_types,
                        turboquant_kv_bits=bits,
                    ),
                )

            old_depth = _block(b"old".ljust(32, b"\0"), 4.0)
            unproven = _block(b"unproven".ljust(32, b"\0"), None)
            current = _block(b"current".ljust(32, b"\0"), 6.0)
            manager._index.add(old_depth)
            manager._index.add(unproven)
            manager._index.add(current)

            scheduler._turboquant_kv_bits = 6.0
            scheduler._turboquant_skip_last = True

            layer_cache_types = scheduler.refresh_ssd_layer_signature()

            assert layer_cache_types == turbo_types
            assert manager._expected_turboquant_kv_bits == 6.0
            assert manager._index.get(old_depth.block_hash) is None
            assert manager._index.get(unproven.block_hash) is None
            assert manager._index.get(current.block_hash) is not None
        finally:
            scheduler.shutdown()


class TestSpecPrefillCaches:
    """Regression coverage for target-prefix reuse and draft-cache isolation."""

    def test_target_prefill_replaces_request_owned_ordinary_cache(
        self, mock_model, mock_tokenizer
    ):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        old_cache = [object()]
        restored_cache = [object()]
        request = Request(
            request_id="specprefill-cache-owner",
            prompt="prompt",
            sampling_params=SamplingParams(max_tokens=4),
            prompt_token_ids=[1, 2, 3, 4],
            num_prompt_tokens=4,
            cached_tokens=2,
            remaining_tokens=[3, 4],
            prompt_cache=old_cache,
            specprefill_indices=mx.array([0]),
            specprefill_position_offset=1,
            specprefill_system_end=3,
        )
        request._specprefill_system_tokens = 1
        scheduler.waiting.append(request)
        scheduler.requests[request.request_id] = request

        batch_generator = MagicMock()
        batch_generator.insert.return_value = [42]
        scheduler.batch_generator = batch_generator
        scheduler._ensure_batch_generator = MagicMock()
        scheduler._validate_cache = MagicMock(return_value=True)
        scheduler._build_sampler_and_processors = MagicMock(
            return_value=(MagicMock(), [])
        )
        scheduler._build_state_machine = MagicMock(return_value=MagicMock())
        scheduler._preflight_memory_check = MagicMock(return_value=None)

        target_result = SimpleNamespace(
            prompt_cache=restored_cache,
            tokens_to_process=[4],
        )

        def insert(*args, **kwargs):
            assert request.prompt_cache is restored_cache
            return [42]

        batch_generator.insert.side_effect = insert
        try:
            with patch(
                "omlx.specprefill.target.run_specprefill_target_prefill",
                return_value=target_result,
            ):
                scheduled, rejected = scheduler._schedule_waiting()

            assert rejected == []
            assert scheduled == [request]
            assert request.prompt_cache is None
            assert batch_generator.insert.call_args.kwargs["caches"] == [
                restored_cache
            ]
        finally:
            scheduler.shutdown()

    def test_sparse_prefill_failure_drops_partially_appended_cache_hit(
        self, mock_model, mock_tokenizer
    ):
        """A sparse-prefill failure must not fall through with the cache hit.

        run_specprefill_target_prefill appends KV to the restored prefix cache
        in place when the request had a cache hit (#2443), so after a
        mid-prefill failure the hit may already carry partial appends;
        re-prefilling only the post-hit remainder on top of it would
        double-write those positions. The fallback has to drop the hit and
        prefill the full prompt from scratch.
        """
        # The failure handler runs cleanup_rope, which walks model.layers.
        mock_model.layers = []
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        old_cache = [object()]
        fresh_cache = [object()]
        request = Request(
            request_id="specprefill-fallback",
            prompt="prompt",
            sampling_params=SamplingParams(max_tokens=4),
            prompt_token_ids=[1, 2, 3, 4],
            num_prompt_tokens=4,
            cached_tokens=2,
            remaining_tokens=[3, 4],
            prompt_cache=old_cache,
            specprefill_indices=mx.array([0]),
            specprefill_position_offset=1,
            specprefill_system_end=3,
        )
        request._specprefill_system_tokens = 1
        scheduler.waiting.append(request)
        scheduler.requests[request.request_id] = request
        # Keep the preset hit state: without this, the no-paged-cache branch
        # of _prepare_prefix_cache_for_request resets remaining_tokens to the
        # full prompt before the specprefill block runs.
        scheduler._prefix_cache_prepared.add(request.request_id)

        batch_generator = MagicMock()
        batch_generator.insert.return_value = [42]
        scheduler.batch_generator = batch_generator
        scheduler._ensure_batch_generator = MagicMock()
        scheduler._validate_cache = MagicMock(return_value=True)
        scheduler._build_sampler_and_processors = MagicMock(
            return_value=(MagicMock(), [])
        )
        scheduler._build_state_machine = MagicMock(return_value=MagicMock())
        scheduler._preflight_memory_check = MagicMock(return_value=None)
        scheduler._do_external_prefill = MagicMock(
            return_value=(fresh_cache, [4])
        )

        try:
            with patch(
                "omlx.specprefill.target.run_specprefill_target_prefill",
                side_effect=RuntimeError("sparse prefill failed mid-append"),
            ):
                scheduled, rejected = scheduler._schedule_waiting()

            assert rejected == []
            assert scheduled == [request]
            # The full prompt is re-prefilled without the abandoned hit.
            prefill_args = scheduler._do_external_prefill.call_args.args
            assert prefill_args[1] == [1, 2, 3, 4]
            assert prefill_args[2] is None
            assert request.prompt_cache is None
            assert request.cached_tokens == 0
            assert request.remaining_tokens == [1, 2, 3, 4]
            assert request.specprefill_indices is None
            assert batch_generator.insert.call_args.kwargs["caches"] == [
                fresh_cache
            ]
        finally:
            scheduler.shutdown()

    def test_sparse_prefill_command_buffer_error_restores_rope(
        self, mock_model, mock_tokenizer
    ):
        rope = object()
        attention = SimpleNamespace(rope=_OffsetAdjustedRoPE(rope, 3))
        mock_model.layers = [SimpleNamespace(self_attn=attention)]
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._ensure_batch_generator = MagicMock()
        scheduler.batch_generator = MagicMock()
        request = Request(
            request_id="specprefill-oom",
            prompt=[1, 2, 3, 4],
            sampling_params=SamplingParams(max_tokens=4),
            specprefill_indices=mx.array([0]),
        )
        scheduler.add_request(request)
        message = "Command buffer execution failed: Insufficient Memory"

        try:
            with (
                patch(
                    "omlx.specprefill.target.run_specprefill_target_prefill",
                    side_effect=RuntimeError(message),
                ),
                pytest.raises(RuntimeError, match=message),
            ):
                scheduler._schedule_waiting()
            assert attention.rope is rope
        finally:
            scheduler.shutdown()

    def test_rejected_cache_hit_falls_back_to_dense_full_prefill(
        self, mock_model, mock_tokenizer
    ):
        """Indices scored against a rejected prefix hit must not drive prefill.

        SpecPrefill scores only the suffix after the restored hit, so once
        _validate_cache rejects that hit the full prompt is prefilled densely.
        """
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        request = Request(
            request_id="specprefill-rejected-hit",
            prompt="prompt",
            sampling_params=SamplingParams(max_tokens=4),
            prompt_token_ids=[1, 2, 3, 4],
            num_prompt_tokens=4,
            cached_tokens=2,
            remaining_tokens=[3, 4],
            prompt_cache=[object()],
            specprefill_indices=mx.array([0]),
        )
        scheduler.waiting.append(request)
        scheduler.requests[request.request_id] = request
        scheduler._prefix_cache_prepared.add(request.request_id)

        batch_generator = MagicMock()
        batch_generator.insert.return_value = [42]
        scheduler.batch_generator = batch_generator
        scheduler._ensure_batch_generator = MagicMock()
        scheduler._validate_cache = MagicMock(return_value=False)
        scheduler._do_external_prefill = MagicMock(return_value=([object()], [4]))

        try:
            with patch(
                "omlx.specprefill.target.run_specprefill_target_prefill"
            ) as sparse_prefill:
                scheduled, _ = scheduler._schedule_waiting()

            assert scheduled == [request]
            sparse_prefill.assert_not_called()
            prefill_args = scheduler._do_external_prefill.call_args.args
            assert prefill_args[1] == [1, 2, 3, 4]
            assert prefill_args[2] is None
        finally:
            scheduler.shutdown()

    def test_cache_counters_work_before_a_draft_model_is_configured(
        self, mock_model, mock_tokenizer
    ):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.block_aware_cache = SimpleNamespace(
            get_stats=lambda: PrefixCacheStats(hits=2, misses=1)
        )
        try:
            counters = scheduler._collect_cache_counters()

            assert counters is not None
            assert counters["prefix_hits"] == 2
            assert "draft_prefix_hits" not in counters
        finally:
            scheduler.shutdown()

    def test_static_target_prefix_does_not_create_an_independent_ram_cache(
        self, mock_model, mock_tokenizer
    ):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        try:
            scheduler.set_specprefill_draft_model(object())

            assert not hasattr(scheduler, "_specprefill_static_prefix_kv_cache")
        finally:
            scheduler.shutdown()

    def test_draft_settings_are_scoring_defaults(self, mock_model, mock_tokenizer):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        try:
            scheduler.set_specprefill_draft_model(
                object(), keep_pct=0.4, threshold=100352
            )
            request = Request(
                request_id="sp-defaults",
                prompt=[1, 2, 3],
                sampling_params=SamplingParams(max_tokens=8),
            )
            request.prompt_token_ids = [1, 2, 3]
            request._specprefill_enabled = True
            with patch(
                "omlx.specprefill.policy.plan_specprefill_scoring", return_value=None
            ) as plan:
                scheduler._try_specprefill_scoring(request)

            assert plan.call_args.kwargs["default_threshold"] == 100352
            assert plan.call_args.kwargs["default_keep_pct"] == 0.4
        finally:
            scheduler.shutdown()

    def test_cache_counters_distinguish_target_static_and_draft_reuse(self):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.block_aware_cache = SimpleNamespace(
            get_stats=lambda: PrefixCacheStats(
                hits=11,
                misses=3,
                tokens_saved=9_000,
                exact_prefix_hits=4,
                exact_prefix_misses=1,
                exact_prefix_tokens_restored=24_000,
            )
        )
        scheduler._draft_prefix_cache = SimpleNamespace(
            get_stats=lambda: PrefixCacheStats(
                hits=8,
                misses=2,
                tokens_saved=48_000,
            )
        )
        scheduler.paged_ssd_cache_manager = None

        counters = scheduler._collect_cache_counters()

        assert counters is not None
        assert counters["target_static_hits"] == 4
        assert counters["target_static_misses"] == 1
        assert counters["target_static_tokens_restored"] == 24_000
        assert counters["draft_prefix_hits"] == 8
        assert counters["draft_prefix_misses"] == 2
        assert counters["draft_prefix_tokens_saved"] == 48_000

    def test_draft_cache_reconstructs_with_target_turboquant_enabled(
        self, mock_tokenizer, tmp_path
    ):
        from mlx_lm.models.cache import ArraysCache, KVCache

        from omlx.cache.paged_ssd_cache import _canonicalize_layer_cache_types

        class HybridModel:
            def __init__(self, repeats: int):
                self.repeats = repeats
                self.config = SimpleNamespace(
                    num_hidden_layers=repeats * 4,
                    num_key_value_heads=2,
                    num_attention_heads=2,
                    head_dim=32,
                )

            def make_cache(self):
                return [
                    cache
                    for _ in range(self.repeats)
                    for cache in (
                        ArraysCache(size=2),
                        ArraysCache(size=2),
                        ArraysCache(size=2),
                        KVCache(),
                    )
                ]

        scheduler = Scheduler(
            model=HybridModel(repeats=2),
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(
                paged_ssd_cache_dir=str(tmp_path),
                paged_cache_block_size=4,
                model_name="target-model",
            ),
        )
        try:
            scheduler._turboquant_kv_bits = 4.0
            scheduler._turboquant_skip_last = True
            target_manager = scheduler.paged_ssd_cache_manager
            target_types = [
                "ArraysCache",
                "ArraysCache",
                "ArraysCache",
                "TurboQuantKVCache",
                "ArraysCache",
                "ArraysCache",
                "ArraysCache",
                "KVCache",
            ]
            assert scheduler.refresh_ssd_layer_signature() == target_types
            assert target_manager is not None

            scheduler.set_specprefill_draft_model(
                HybridModel(repeats=1), draft_model_name="draft-model"
            )
            draft_cache = scheduler._draft_prefix_cache
            assert draft_cache is not None

            draft_manager = draft_cache.paged_ssd_cache
            assert draft_manager is not target_manager
            assert target_manager._expected_model_name == "target-model"
            assert target_manager._expected_layer_cache_types == target_types
            assert draft_manager._expected_model_name == "draft-model"
            assert draft_manager._expected_layer_cache_types == [
                "ArraysCache", "ArraysCache", "ArraysCache", "KVCache"
            ]
            block_size = draft_cache.block_size
            arrays_state = (
                mx.ones((1, 3, 8)),
                mx.ones((1, 2, 8, 8)),
            )
            kv_state = (
                mx.ones((1, 2, 4, 32)),
                mx.ones((1, 2, 4, 32)),
            )
            draft_types = [
                "ArraysCache",
                "ArraysCache",
                "ArraysCache",
                "KVCache",
            ]
            block_metadata = {
                "model_name": "draft-model",
                "num_layers": 4,
                "block_size": block_size,
                "layer_cache_types": draft_types,
                "layer_meta_states": [(), (), (), ()],
            }

            with (
                patch.object(
                    draft_cache.paged_ssd_cache,
                    "has_block",
                    return_value=True,
                ),
                patch.object(
                    draft_cache.paged_ssd_cache,
                    "load_block_with_metadata",
                    return_value=(
                        [arrays_state, arrays_state, arrays_state, kv_state],
                        block_metadata,
                    ),
                ),
            ):
                block_table, remaining_tokens = draft_cache.fetch_cache(
                    "draft-request", list(range(block_size))
                )
                assert block_table is not None
                assert remaining_tokens == []
                reconstructed = draft_cache.reconstruct_cache(block_table)

            assert reconstructed is not None
            reconstructed_types = [type(layer).__name__ for layer in reconstructed]
            assert _canonicalize_layer_cache_types(reconstructed_types) == draft_types
            scheduler.deep_reset()
            assert scheduler._specprefill_draft_model is None
            assert scheduler._draft_prefix_cache is None
            assert scheduler._draft_paged_ssd_cache_manager is None
            assert draft_manager._writer_thread is None or not (
                draft_manager._writer_thread.is_alive()
            )
        finally:
            scheduler.shutdown()

    def test_replacing_draft_preserves_manager_when_close_fails(
        self, mock_model, mock_tokenizer
    ):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        previous_manager = MagicMock()
        previous_manager.close.side_effect = RuntimeError("writer still active")
        previous_model = object()
        previous_manager._writer_thread = None
        previous_prefix_cache = object()
        scheduler._draft_paged_ssd_cache_manager = previous_manager
        scheduler._specprefill_draft_model = previous_model
        scheduler._draft_prefix_cache = previous_prefix_cache

        try:
            with pytest.raises(
                RuntimeError,
                match="Could not close the previous SpecPrefill draft SSD cache manager",
            ):
                scheduler.set_specprefill_draft_model(
                    object(), draft_model_name="replacement-draft"
                )

            assert scheduler._draft_paged_ssd_cache_manager is previous_manager
            assert scheduler._specprefill_draft_model is previous_model
            assert scheduler._draft_prefix_cache is previous_prefix_cache
        finally:
            previous_manager.close.side_effect = None
            scheduler.shutdown()


class TestCacheCorruptionRecovery:
    """Tests for cache corruption detection and recovery."""

    def _make_scheduler(self, mock_model, mock_tokenizer):
        """Create a Scheduler with requests in running state."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        for i in range(3):
            req = Request(
                request_id=f"req-{i}",
                prompt=f"test prompt {i}",
                sampling_params=SamplingParams(),
                prompt_token_ids=[1, 2, 3],
                num_prompt_tokens=3,
                status=RequestStatus.RUNNING,
                batch_uid=i,
                remaining_tokens=[1, 2, 3],
            )
            scheduler.running[req.request_id] = req
            scheduler.requests[req.request_id] = req
        return scheduler

    def test_reschedule_resets_all_fields(self, mock_model, mock_tokenizer):
        """Rescheduling must reset all request fields for clean re-prefill."""
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        req = scheduler.running["req-0"]
        # Simulate partial generation state
        req.output_token_ids = [10, 20, 30]
        req.output_text = "partial output"
        req.num_computed_tokens = 5
        req.block_table = MagicMock()
        req.shared_prefix_blocks = 4
        req._extracted_cache = MagicMock()
        req._model_cache_config = MagicMock()
        req.think_prefix_sent = True
        req.prompt_cache = MagicMock()
        req.cached_tokens = 10
        req.specprefill_indices = mx.array([0, 2])

        scheduler._reschedule_running_requests()

        assert req.status == RequestStatus.WAITING
        assert req.batch_uid is None
        assert req.prompt_cache is None
        assert req.cached_tokens == 0
        assert req.remaining_tokens == [1, 2, 3]
        assert req.block_table is None
        assert req.shared_prefix_blocks == 0
        assert req.output_token_ids == []
        assert req.output_text == ""
        assert req.num_computed_tokens == 0
        assert req._extracted_cache is None
        assert req._model_cache_config is None
        assert req.think_prefix_sent is False
        assert req.specprefill_indices is None

    def test_reschedule_corruption_increments_counter(self, mock_model, mock_tokenizer):
        """Corruption reschedule increments per-request retry counter."""
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)

        failed = scheduler._reschedule_running_requests(is_corruption=True)

        assert failed == []
        for req in scheduler.waiting:
            assert req.cache_corruption_retries == 1

    def test_reschedule_corruption_fails_after_max_retries(
        self, mock_model, mock_tokenizer
    ):
        """Requests exceeding max corruption retries are failed."""
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        # Set one request near the limit
        scheduler.running["req-1"].cache_corruption_retries = 3

        failed = scheduler._reschedule_running_requests(
            is_corruption=True, max_corruption_retries=3
        )

        assert failed == ["req-1"]
        assert "req-1" not in scheduler.running
        assert "req-1" not in scheduler.requests
        # Other requests should be rescheduled
        waiting_ids = {r.request_id for r in scheduler.waiting}
        assert "req-0" in waiting_ids
        assert "req-2" in waiting_ids

    def test_reschedule_no_corruption_does_not_increment_counter(
        self, mock_model, mock_tokenizer
    ):
        """Non-corruption reschedule (e.g. PrefillAborted) does not touch counter."""
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)

        failed = scheduler._reschedule_running_requests(is_corruption=False)

        assert failed == []
        for req in scheduler.waiting:
            assert req.cache_corruption_retries == 0

    def _add_prefilling_request(self, scheduler, request_id="req-prefill"):
        req = Request(
            request_id=request_id,
            prompt="chunked prompt",
            sampling_params=SamplingParams(),
            prompt_token_ids=[1, 2, 3, 4],
            num_prompt_tokens=4,
            status=RequestStatus.RUNNING,
            remaining_tokens=[1, 2, 3, 4],
        )
        scheduler.requests[request_id] = req
        scheduler.prefilling.append(req)
        scheduler._prefill_states[request_id] = MagicMock()
        return req

    def _add_inflight_request(self, scheduler, request_id="req-inflight"):
        """A request being prefilled inside _schedule_waiting: in no queue."""
        req = Request(
            request_id=request_id,
            prompt="in-flight prompt",
            sampling_params=SamplingParams(),
            prompt_token_ids=[5, 6, 7],
            num_prompt_tokens=3,
            status=RequestStatus.RUNNING,
            remaining_tokens=[5, 6, 7],
        )
        scheduler.requests[request_id] = req
        return req

    def test_corruption_reschedule_drains_prefilling(
        self, mock_model, mock_tokenizer
    ):
        """Chunked prefills hold cache state and must be requeued (issue #2372)."""
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        req = self._add_prefilling_request(scheduler)

        failed = scheduler._reschedule_running_requests(is_corruption=True)

        assert failed == []
        assert not scheduler.prefilling
        assert "req-prefill" not in scheduler._prefill_states
        assert req in scheduler.waiting
        assert req.status == RequestStatus.WAITING
        assert req.cache_corruption_retries == 1

    def test_corruption_reschedule_drains_inflight_request(
        self, mock_model, mock_tokenizer
    ):
        """A request mid-prefill sits in no queue at all and was orphaned."""
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        req = self._add_inflight_request(scheduler)

        failed = scheduler._reschedule_running_requests(is_corruption=True)

        assert failed == []
        assert req in scheduler.waiting
        assert req.status == RequestStatus.WAITING
        assert req.cache_corruption_retries == 1

    def test_corruption_reschedule_skips_waiting_and_inflight_store(
        self, mock_model, mock_tokenizer
    ):
        """Waiting requests hold no cache state; store_cache futures own theirs."""
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        waiting_req = Request(
            request_id="req-waiting",
            prompt="queued",
            sampling_params=SamplingParams(),
            prompt_token_ids=[1],
            num_prompt_tokens=1,
            status=RequestStatus.WAITING,
            remaining_tokens=[1],
        )
        scheduler.requests["req-waiting"] = waiting_req
        scheduler.waiting.append(waiting_req)
        storing_req = self._add_inflight_request(scheduler, "req-storing")
        scheduler._inflight_store_futures["req-storing"] = MagicMock()

        scheduler._reschedule_running_requests(is_corruption=True)

        assert waiting_req.cache_corruption_retries == 0
        assert storing_req.cache_corruption_retries == 0
        assert [r for r in scheduler.waiting if r.request_id == "req-waiting"] == [
            waiting_req
        ]

    def test_corruption_reschedule_fails_prefilling_after_max_retries(
        self, mock_model, mock_tokenizer
    ):
        """A prefilling request over the retry limit is failed, not left behind."""
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        req = self._add_prefilling_request(scheduler)
        req.cache_corruption_retries = 3

        failed = scheduler._reschedule_running_requests(
            is_corruption=True, max_corruption_retries=3
        )

        assert "req-prefill" in failed
        assert not scheduler.prefilling
        assert "req-prefill" not in scheduler._prefill_states
        assert "req-prefill" not in scheduler.requests

    def test_non_corruption_reschedule_leaves_prefilling_alone(
        self, mock_model, mock_tokenizer
    ):
        """PrefillAborted recovery keeps its running-only scope."""
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        req = self._add_prefilling_request(scheduler)

        scheduler._reschedule_running_requests(is_corruption=False)

        assert list(scheduler.prefilling) == [req]
        assert "req-prefill" in scheduler._prefill_states
        assert req not in scheduler.waiting

    def test_fail_all_requests_exits_on_terminal_gpu_error(
        self, mock_model, mock_tokenizer
    ):
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        error = RuntimeError(
            "[METAL] Command buffer execution failed: "
            "kIOGPUCommandBufferCallbackErrorSubmissionsIgnored"
        )
        with (
            patch("omlx.utils.metal_sync.mx.synchronize", side_effect=error),
            patch("omlx.utils.fatal.fatal_exit", side_effect=SystemExit) as fatal,
            pytest.raises(SystemExit),
        ):
            scheduler.fail_all_requests()
        fatal.assert_called_once()

    def test_fail_all_requests_clears_everything(self, mock_model, mock_tokenizer):
        """fail_all_requests removes all running and waiting requests."""
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        # Also add a waiting request
        wait_req = Request(
            request_id="req-wait",
            prompt="waiting",
            sampling_params=SamplingParams(),
            prompt_token_ids=[4, 5],
            num_prompt_tokens=2,
        )
        scheduler.waiting.append(wait_req)
        scheduler.requests[wait_req.request_id] = wait_req

        failed_ids = scheduler.fail_all_requests()

        assert set(failed_ids) == {"req-0", "req-1", "req-2", "req-wait"}
        assert len(scheduler.running) == 0
        assert len(scheduler.waiting) == 0
        assert not scheduler.has_requests()
        # Verify requests dict is also cleaned up (no memory leak)
        for rid in failed_ids:
            assert rid not in scheduler.requests

    def test_fail_all_requests_republishes_admin_snapshot(
        self, mock_model, mock_tokenizer
    ):
        """fail_all_requests must publish a fresh (empty) admin snapshot.

        The snapshot is normally published at the end of a successful step().
        When step() raises and fail_all_requests() clears the queues, the
        stale snapshot would keep listing the dead requests, so the dashboard
        and the macOS app show them as "generating" forever (#2126).
        """
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        # Simulate the last successful step publishing the running requests.
        scheduler._publish_admin_snapshot()
        assert len(scheduler.snapshot_for_admin()["running_by_id"]) == 3

        scheduler.fail_all_requests()

        snap = scheduler.snapshot_for_admin()
        assert snap["running_by_id"] == {}
        assert snap["waiting"] == []

    def test_fail_all_requests_removes_prefill_tracker_entries(
        self, mock_model, mock_tokenizer
    ):
        """fail_all_requests must drop PrefillProgressTracker entries.

        A request failed mid-prefill never reaches processed >= total, so its
        tracker entry has no auto-removal path. The local RuntimeError
        handlers in the prefill paths cover memory errors (#1405), but other
        exception types bubble up to fail_all_requests and would leave a
        phantom "PP" row on the dashboard forever (#2126).
        """
        from omlx.prefill_progress import get_prefill_tracker

        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        tracker = get_prefill_tracker()
        tracker.clear()
        tracker.update("req-0", processed=10, total=100, model_id="test")
        assert tracker.get_model_progress("test"), "tracker entry not set up"

        try:
            scheduler.fail_all_requests()
            assert tracker.get_model_progress("test") == []
        finally:
            tracker.clear()

    def test_fail_all_requests_preserves_cache(self, mock_model, mock_tokenizer):
        """fail_all_requests resets batch_generator but preserves block cache."""
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        scheduler.batch_generator = MagicMock()
        scheduler.block_aware_cache = MagicMock()

        scheduler.fail_all_requests()

        assert scheduler.batch_generator is None
        assert scheduler._current_sampler_params is None
        # Cache should NOT be cleared (not a corruption error)
        scheduler.block_aware_cache.clear.assert_not_called()

    def test_fail_all_requests_includes_in_flight_orphans(
        self, mock_model, mock_tokenizer
    ):
        """Catch requests popped from self.waiting but not yet in self.running.

        Regression test for the hang triggered when ``_do_external_prefill``
        raises inside ``_schedule_waiting``: the request has already been
        popped from ``self.waiting`` and has not yet been inserted into
        ``self.running``, so the three-queue sweep misses it. The orphan
        still lives in ``self.requests`` and the HTTP collector for its id
        keeps awaiting a result that never arrives.
        """
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        orphan = Request(
            request_id="req-orphan",
            prompt="orphan",
            sampling_params=SamplingParams(),
            prompt_token_ids=[6, 7],
            num_prompt_tokens=2,
        )
        # Orphan only: present in self.requests, absent from all three queues.
        scheduler.requests[orphan.request_id] = orphan
        # _schedule_waiting assigns a temp_uid (id(request)) before prefill and
        # only clears it on the success path, so an orphan leaves both uid maps
        # populated.
        temp_uid = id(orphan)
        scheduler.request_id_to_uid[orphan.request_id] = temp_uid
        scheduler.uid_to_request_id[temp_uid] = orphan.request_id
        assert orphan.request_id not in scheduler.waiting
        assert orphan.request_id not in scheduler.running
        assert orphan.request_id not in scheduler.prefilling

        failed_ids = scheduler.fail_all_requests()

        assert "req-orphan" in failed_ids
        assert "req-orphan" not in scheduler.requests
        # Stale uid mappings for the orphan must be cleared too.
        assert "req-orphan" not in scheduler.request_id_to_uid
        assert temp_uid not in scheduler.uid_to_request_id

    def test_fail_all_requests_excludes_async_cleanup_in_flight(
        self, mock_model, mock_tokenizer
    ):
        """Finished requests awaiting async cache-store cleanup must not be failed.

        ``_cleanup_finished`` keeps a finished request in ``self.requests``
        and registers its store future in ``_inflight_store_futures`` until
        ``_drain_pending_async_removes`` finalizes the cleanup. That request
        has already emitted ``finished=True`` to its collector; if
        ``fail_all_requests`` runs during this window, appending an error
        output via the orphan sweep would override the success for
        non-streaming ``generate()`` (engine_core returns the last queued
        output). The sweep must skip ids present in
        ``_inflight_store_futures`` and leave them for the async drain.
        """
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        finished_pending_cleanup = Request(
            request_id="req-async-cleanup",
            prompt="finished",
            sampling_params=SamplingParams(),
            prompt_token_ids=[8, 9],
            num_prompt_tokens=2,
        )
        # Simulate _cleanup_finished's terminal state: request lives in
        # self.requests + _inflight_store_futures, absent from all three queues.
        scheduler.requests[finished_pending_cleanup.request_id] = (
            finished_pending_cleanup
        )
        scheduler._inflight_store_futures[finished_pending_cleanup.request_id] = (
            MagicMock()
        )
        # Its uid mapping is still live for _drain_pending_async_removes and
        # must survive fail_all_requests untouched.
        scheduler.request_id_to_uid[finished_pending_cleanup.request_id] = 999
        scheduler.uid_to_request_id[999] = finished_pending_cleanup.request_id

        failed_ids = scheduler.fail_all_requests()

        assert "req-async-cleanup" not in failed_ids
        assert "req-async-cleanup" in scheduler.requests
        assert "req-async-cleanup" in scheduler._inflight_store_futures
        # uid mapping preserved for the async drain.
        assert scheduler.request_id_to_uid["req-async-cleanup"] == 999
        assert scheduler.uid_to_request_id[999] == "req-async-cleanup"

    def test_drain_after_fail_all_leaves_reused_uid_alone(
        self, mock_model, mock_tokenizer
    ):
        """A deferred remove must not touch a uid the next generator reused."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        finished = Request(
            request_id="req-finished",
            prompt="finished",
            sampling_params=SamplingParams(),
        )
        future = concurrent.futures.Future()
        scheduler.requests[finished.request_id] = finished
        scheduler._inflight_store_futures[finished.request_id] = future
        scheduler.request_id_to_uid[finished.request_id] = 0
        scheduler.uid_to_request_id[0] = finished.request_id
        scheduler._pending_async_removes.append((0, finished.request_id, future))
        scheduler.batch_generator = MagicMock()

        scheduler.fail_all_requests()

        # mlx-lm BatchGenerator uids restart at 0 on a new instance.
        new_batch_generator = MagicMock()
        scheduler.batch_generator = new_batch_generator
        scheduler.request_id_to_uid["req-new"] = 0
        scheduler.uid_to_request_id[0] = "req-new"
        future.set_result(None)

        with patch("omlx.scheduler._safe_sync_stream"):
            assert scheduler._drain_pending_async_removes() is True

        new_batch_generator.remove.assert_not_called()
        assert scheduler.uid_to_request_id[0] == "req-new"
        assert scheduler.request_id_to_uid["req-new"] == 0
        assert finished.request_id not in scheduler.request_id_to_uid
        assert finished.request_id not in scheduler.requests


class TestGenerationOverflowRecovery:
    """Tests for MLX __next_prime overflow recovery."""

    def _make_scheduler(self, mock_model, mock_tokenizer, count: int = 2):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.batch_generator = MagicMock()
        scheduler.batch_generator.next_generated.side_effect = OverflowError(
            "__next_prime overflow"
        )
        for i in range(count):
            request = Request(
                request_id=f"req-overflow-{i}",
                prompt=f"prompt {i}",
                sampling_params=SamplingParams(max_tokens=4),
                prompt_token_ids=[1, 2, 3],
                num_prompt_tokens=3,
                status=RequestStatus.RUNNING,
                batch_uid=i,
                remaining_tokens=[1, 2, 3],
            )
            request.output_token_ids = [10, 11]
            request.output_text = "partial"
            request.num_computed_tokens = 2
            scheduler.running[request.request_id] = request
            scheduler.requests[request.request_id] = request
            scheduler.request_id_to_uid[request.request_id] = i
            scheduler.uid_to_request_id[i] = request.request_id
        return scheduler

    def test_generation_overflow_detection(self, mock_model, mock_tokenizer):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)

        assert scheduler._is_generation_overflow_error(
            OverflowError("__next_prime overflow")
        )
        assert not scheduler._is_generation_overflow_error(
            OverflowError("integer conversion overflow")
        )
        assert not scheduler._is_generation_overflow_error(
            RuntimeError("__next_prime overflow")
        )

    def test_generation_overflow_reschedules_for_serial_retry(
        self, mock_model, mock_tokenizer
    ):
        scheduler = self._make_scheduler(mock_model, mock_tokenizer, count=3)
        scheduler.config.max_num_seqs = 8

        with patch("omlx.scheduler._sync_and_clear_cache"):
            output = scheduler.step()

        assert output.outputs == []
        assert output.has_work is True
        assert scheduler.batch_generator is None
        assert scheduler.running == {}
        assert list(scheduler.request_id_to_uid) == []
        waiting_ids = [request.request_id for request in scheduler.waiting]
        assert waiting_ids == [
            "req-overflow-0",
            "req-overflow-1",
            "req-overflow-2",
        ]
        for request in scheduler.waiting:
            assert request.generation_overflow_retries == 1
            assert request.output_token_ids == []
            assert request.output_text == ""
            assert request.num_computed_tokens == 0
        assert scheduler._effective_max_num_seqs() == 1

    def test_generation_overflow_fails_after_serial_retry(
        self, mock_model, mock_tokenizer
    ):
        scheduler = self._make_scheduler(mock_model, mock_tokenizer, count=1)
        request = next(iter(scheduler.running.values()))
        request.generation_overflow_retries = 1

        with patch("omlx.scheduler._sync_and_clear_cache"):
            output = scheduler.step()

        assert len(output.outputs) == 1
        error_output = output.outputs[0]
        assert error_output.request_id == request.request_id
        assert error_output.finished is True
        assert error_output.finish_reason == "error"
        assert "Generation overflow not recoverable" in error_output.error
        assert request.request_id in output.finished_request_ids
        assert scheduler.running == {}
        assert scheduler.waiting == deque()
        assert request.request_id not in scheduler.requests
        assert scheduler.has_requests() is False

    def test_unrelated_overflow_still_raises(self, mock_model, mock_tokenizer):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.batch_generator = MagicMock()
        scheduler.batch_generator.next_generated.side_effect = OverflowError(
            "integer conversion overflow"
        )
        request = Request(
            request_id="req-other-overflow",
            prompt="prompt",
            sampling_params=SamplingParams(max_tokens=4),
            prompt_token_ids=[1],
            num_prompt_tokens=1,
            status=RequestStatus.RUNNING,
        )
        scheduler.running[request.request_id] = request
        scheduler.requests[request.request_id] = request

        with pytest.raises(OverflowError, match="integer conversion overflow"):
            scheduler.step()


class TestStoreCacheAdmissionBackpressure:
    """Tests for store-cache admission backpressure (#1684)."""

    def _make_request(self, request_id: str = "req-store-gate") -> Request:
        return Request(
            request_id=request_id,
            prompt="hello",
            sampling_params=SamplingParams(max_tokens=4),
            prompt_token_ids=[1],
            num_prompt_tokens=1,
        )

    def _queue_request(self, scheduler: Scheduler, request: Request) -> None:
        scheduler.waiting.append(request)
        scheduler.requests[request.request_id] = request

    def test_schedule_waiting_defers_when_gate_full_without_running(
        self, mock_model, mock_tokenizer
    ):
        """Sequential turns must respect store-cache backpressure."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        gate = _StoreCacheGate(cap=1)
        gate.note_submitted()
        scheduler._store_cache_gate = gate
        request = self._make_request()
        self._queue_request(scheduler, request)
        scheduler._ensure_batch_generator = MagicMock()

        scheduled, rejected = scheduler._schedule_waiting()

        assert scheduled == []
        assert rejected == []
        assert list(scheduler.waiting) == [request]
        assert scheduler.running == {}
        scheduler._ensure_batch_generator.assert_not_called()

    @pytest.mark.parametrize("admission_paused", [False, True])
    def test_memory_guard_times_out_only_after_decode_stalls(
        self, mock_model, mock_tokenizer, admission_paused
    ):
        """Decode progress keeps a queued request alive until progress stops."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        request = self._make_request("req-stalled")
        self._queue_request(scheduler, request)
        running = self._make_request("req-running")
        scheduler.running[running.request_id] = running
        scheduler.requests[running.request_id] = running
        scheduler.uid_to_request_id[1] = running.request_id
        scheduler._admission_paused = admission_paused
        scheduler._prefill_memory_guard = True
        scheduler._memory_limit_bytes = 100
        scheduler._current_usage_bytes = MagicMock(return_value=101)
        scheduler._memory_admission_blocked_request_id = request.request_id
        scheduler._memory_admission_blocked_since = 0.0

        with patch("omlx.scheduler.time.monotonic", return_value=30.0):
            scheduler._process_batch_responses(
                [SimpleNamespace(uid=1, token=42, finish_reason=None)]
            )
        with patch("omlx.scheduler.time.monotonic", return_value=61.0):
            scheduled, rejected = scheduler._schedule_waiting()
        assert scheduled == []
        assert rejected == []
        assert list(scheduler.waiting) == [request]

        with patch("omlx.scheduler.time.monotonic", return_value=91.0):
            scheduled, rejected = scheduler._schedule_waiting()

        assert scheduled == []
        assert len(rejected) == 1
        assert rejected[0].request_id == request.request_id
        assert rejected[0].finish_reason == "error"
        assert rejected[0].error_code == "memory_admission_stalled"
        # The remedy has to point up the tier ladder; lowering the tier
        # shrinks the ceiling that caused the stall.
        assert "Raise memory_guard_tier (safe → balanced → aggressive)" in (
            rejected[0].error
        )
        assert "lower hot_cache_max_size" in rejected[0].error
        assert "lower memory_guard_tier" not in rejected[0].error
        assert request.request_id not in scheduler.requests
        assert list(scheduler.waiting) == []
        assert scheduler.running[running.request_id] is running

    def test_store_cache_gate_fails_persistent_non_memory_stall(
        self, mock_model, mock_tokenizer
    ):
        """A stuck store-cache gate must not leave admission waiting forever."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        gate = _StoreCacheGate(cap=1)
        gate.note_submitted()
        scheduler._store_cache_gate = gate
        request = self._make_request("req-store-stalled")
        self._queue_request(scheduler, request)
        scheduler._prefill_memory_guard = True
        scheduler._memory_limit_bytes = 100
        scheduler._current_usage_bytes = MagicMock(return_value=50)
        scheduler._store_cache_admission_blocked_request_id = request.request_id
        scheduler._store_cache_admission_blocked_since = 0.0
        scheduler._ensure_batch_generator = MagicMock()

        with patch("omlx.scheduler.time.monotonic", return_value=61.0):
            scheduled, rejected = scheduler._schedule_waiting()

        assert scheduled == []
        assert len(rejected) == 1
        assert rejected[0].request_id == request.request_id
        assert rejected[0].finish_reason == "error"
        assert rejected[0].error_code == "store_cache_admission_stalled"
        assert rejected[0].error_metadata["store_cache_in_flight"] == 1
        assert request.request_id not in scheduler.requests
        assert list(scheduler.waiting) == []
        scheduler._ensure_batch_generator.assert_not_called()

    def test_store_cache_stall_timer_clears_when_gate_recovers_before_freshness_wait(
        self, mock_model, mock_tokenizer
    ):
        """A recovered store-cache gate must not accumulate stale stall time."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        gate = _StoreCacheGate(cap=2)
        gate.note_submitted()
        gate.note_submitted()
        scheduler._store_cache_gate = gate
        request = self._make_request("req-store-recovered")
        self._queue_request(scheduler, request)
        scheduler._prefill_memory_guard = True
        scheduler._memory_limit_bytes = 100
        scheduler._current_usage_bytes = MagicMock(return_value=50)
        scheduler._ensure_batch_generator = MagicMock()

        with patch("omlx.scheduler.time.monotonic", return_value=0.0):
            scheduled, rejected = scheduler._schedule_waiting()

        assert scheduled == []
        assert rejected == []
        assert scheduler._store_cache_admission_blocked_request_id == request.request_id

        gate.note_done()
        scheduler._should_defer_for_cache_freshness = MagicMock(return_value=True)
        with patch("omlx.scheduler.time.monotonic", return_value=30.0):
            scheduled, rejected = scheduler._schedule_waiting()

        assert scheduled == []
        assert rejected == []
        assert list(scheduler.waiting) == [request]
        assert scheduler._store_cache_admission_blocked_request_id is None

        gate.note_submitted()
        scheduler._should_defer_for_cache_freshness = MagicMock(return_value=False)
        with patch("omlx.scheduler.time.monotonic", return_value=61.0):
            scheduled, rejected = scheduler._schedule_waiting()

        assert scheduled == []
        assert rejected == []
        assert list(scheduler.waiting) == [request]
        assert scheduler._store_cache_admission_blocked_request_id == request.request_id
        assert scheduler._store_cache_admission_blocked_since == 61.0
        scheduler._ensure_batch_generator.assert_not_called()

    def test_schedule_waiting_allows_when_gate_has_capacity(
        self, mock_model, mock_tokenizer
    ):
        """Below-cap store-cache cleanup must not block admission."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        gate = _StoreCacheGate(cap=2)
        gate.note_submitted()
        scheduler._store_cache_gate = gate
        request = self._make_request()
        self._queue_request(scheduler, request)

        batch_generator = MagicMock()
        batch_generator.insert.return_value = [42]
        scheduler.batch_generator = batch_generator
        scheduler._ensure_batch_generator = MagicMock()
        scheduler._build_sampler_and_processors = MagicMock(
            return_value=(MagicMock(), [])
        )
        scheduler._build_state_machine = MagicMock(return_value=MagicMock())
        scheduler._preflight_memory_check = MagicMock(return_value=None)

        scheduled, rejected = scheduler._schedule_waiting()

        assert rejected == []
        assert scheduled == [request]
        assert scheduler.waiting == deque()
        assert scheduler.running[request.request_id] is request
        scheduler._ensure_batch_generator.assert_called_once_with(
            request.sampling_params
        )

    def test_llama4_admission_serializes_waiting_requests(
        self, mock_model, mock_tokenizer
    ):
        """A second Llama 4 request stays queued instead of forming a batch."""
        mock_model.config.model_type = "llama4"
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(max_num_seqs=4),
        )
        first = self._make_request("req-llama4-1")
        second = self._make_request("req-llama4-2")
        self._queue_request(scheduler, first)
        self._queue_request(scheduler, second)

        batch_generator = MagicMock()
        batch_generator.insert.return_value = [42]
        scheduler.batch_generator = batch_generator
        scheduler._ensure_batch_generator = MagicMock()
        scheduler._build_sampler_and_processors = MagicMock(
            return_value=(MagicMock(), [])
        )
        scheduler._build_state_machine = MagicMock(return_value=MagicMock())
        scheduler._preflight_memory_check = MagicMock(return_value=None)

        scheduled, rejected = scheduler._schedule_waiting()

        assert rejected == []
        assert scheduled == [first]
        assert list(scheduler.waiting) == [second]
        assert list(scheduler.running) == [first.request_id]
        assert batch_generator.insert.call_count == 1

    def test_schedule_waiting_defers_when_pending_cleanups_reach_cap(
        self, mock_model, mock_tokenizer
    ):
        """Deferred removals still own cache refs even if the gate has room."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._store_cache_gate = _StoreCacheGate(cap=2)
        scheduler._pending_async_removes.append(
            (1, "req-cleanup-1", concurrent.futures.Future())
        )
        scheduler._pending_async_removes.append(
            (2, "req-cleanup-2", concurrent.futures.Future())
        )
        request = self._make_request()
        self._queue_request(scheduler, request)
        scheduler._ensure_batch_generator = MagicMock()

        scheduled, rejected = scheduler._schedule_waiting()

        assert scheduled == []
        assert rejected == []
        assert list(scheduler.waiting) == [request]
        scheduler._ensure_batch_generator.assert_not_called()

    def test_drain_pending_async_removes_releases_done_entries_out_of_order(
        self, mock_model, mock_tokenizer
    ):
        """One slow store-cache future must not pin later completed caches."""
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler.batch_generator = MagicMock()
        gate = _StoreCacheGate(cap=2)
        gate.note_submitted()
        gate.note_submitted()
        scheduler._store_cache_gate = gate

        slow_future = concurrent.futures.Future()
        done_future = concurrent.futures.Future()
        done_future.set_result(None)

        slow_request = self._make_request("req-slow")
        done_request = self._make_request("req-done")
        slow_request._extracted_cache = object()
        done_request._extracted_cache = object()
        scheduler.requests[slow_request.request_id] = slow_request
        scheduler.requests[done_request.request_id] = done_request
        scheduler._inflight_store_futures[slow_request.request_id] = slow_future
        scheduler._inflight_store_futures[done_request.request_id] = done_future
        scheduler._inflight_store_info[slow_request.request_id] = (
            scheduler_module._InflightStoreInfo(tokens=[1, 2, 3])
        )
        scheduler._inflight_store_info[done_request.request_id] = (
            scheduler_module._InflightStoreInfo(tokens=[1, 2, 3])
        )
        scheduler.request_id_to_uid[slow_request.request_id] = 1
        scheduler.request_id_to_uid[done_request.request_id] = 2
        scheduler.uid_to_request_id[1] = slow_request.request_id
        scheduler.uid_to_request_id[2] = done_request.request_id
        scheduler._pending_async_removes.append(
            (1, slow_request.request_id, slow_future)
        )
        scheduler._pending_async_removes.append(
            (2, done_request.request_id, done_future)
        )
        self._queue_request(scheduler, self._make_request("req-waiting"))
        with patch("omlx.scheduler.time.monotonic", return_value=0.0):
            assert (
                scheduler._memory_admission_stall_output("store_cache_backpressure")
                is None
            )

        with (
            patch("omlx.scheduler._safe_sync_stream"),
            patch("omlx.scheduler.time.monotonic", return_value=30.0),
        ):
            drained = scheduler._drain_pending_async_removes()

        with patch("omlx.scheduler.time.monotonic", return_value=61.0):
            assert (
                scheduler._memory_admission_stall_output("store_cache_backpressure")
                is None
            )
        assert drained is True
        assert list(scheduler._pending_async_removes) == [
            (1, slow_request.request_id, slow_future)
        ]
        assert slow_request.request_id in scheduler.requests
        assert done_request.request_id not in scheduler.requests
        assert done_request.request_id not in scheduler._inflight_store_futures
        assert done_request.request_id not in scheduler._inflight_store_info
        assert slow_request.request_id in scheduler._inflight_store_info
        assert done_request.request_id not in scheduler.request_id_to_uid
        assert 2 not in scheduler.uid_to_request_id
        assert gate.in_flight == 1
        scheduler.batch_generator.remove.assert_called_once_with([2])


class TestBatchGeneratorAllTokens:
    """TokenBuffer seed passed to mlx-lm BatchGenerator.insert."""

    def _make_scheduler(self, mock_model, mock_tokenizer):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        batch_generator = MagicMock()
        batch_generator.insert.return_value = [42]
        scheduler.batch_generator = batch_generator
        scheduler._ensure_batch_generator = MagicMock()
        scheduler._build_sampler_and_processors = MagicMock(
            return_value=(MagicMock(), [])
        )
        scheduler._build_state_machine = MagicMock(return_value=MagicMock())
        scheduler._preflight_memory_check = MagicMock(return_value=None)
        scheduler._validate_cache = MagicMock(return_value=True)
        return scheduler

    def _queue_request(
        self,
        scheduler: Scheduler,
        request: Request,
        *,
        prompt_tokens: list[int],
        remaining_tokens: list[int],
        cached_tokens: int = 0,
        prompt_cache=None,
    ) -> None:
        request.prompt_token_ids = prompt_tokens
        request.num_prompt_tokens = len(prompt_tokens)
        request.remaining_tokens = remaining_tokens
        request.cached_tokens = cached_tokens
        request.prompt_cache = prompt_cache
        scheduler.waiting.append(request)
        scheduler.requests[request.request_id] = request

    def test_cache_hit_insert_seeds_prompt_prefix(self, mock_model, mock_tokenizer):
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        request = Request(
            request_id="req-cache-hit-all-tokens",
            prompt=[11, 12, 13, 14],
            sampling_params=SamplingParams(max_tokens=4),
        )
        self._queue_request(
            scheduler,
            request,
            prompt_tokens=[11, 12, 13, 14],
            remaining_tokens=[14],
            cached_tokens=3,
            prompt_cache=[MagicMock()],
        )

        scheduler._schedule_waiting()

        call_kwargs = scheduler.batch_generator.insert.call_args.kwargs
        assert call_kwargs["all_tokens"] == [[11, 12, 13]]

    @pytest.mark.parametrize("chunked", [False, True])
    @pytest.mark.parametrize("outcome", ["success", "empty", "raises"])
    def test_restored_cache_ownership_transfers_only_after_insert(
        self, mock_model, mock_tokenizer, chunked, outcome
    ):
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        request = Request(
            "restored-owner", [11, 12, 13, 14], SamplingParams(max_tokens=4)
        )
        row = KVCache()
        values = mx.ones((1, 2, 3, 8), mx.bfloat16)
        row.update_and_fetch(values, values)
        original = [row]
        ref = weakref.ref(row)
        self._queue_request(
            scheduler,
            request,
            prompt_tokens=[11, 12, 13, 14],
            remaining_tokens=[14],
            cached_tokens=3,
            prompt_cache=original,
        )
        state = SimpleNamespace(
            cache=original,
            last_token=[14],
            sampler=MagicMock(),
            sm=MagicMock(),
            per_row_lps=[],
        )
        receiver = []

        def insert(*args, **kwargs):
            if outcome == "raises":
                raise RuntimeError("insert failed")
            if outcome == "empty":
                return []
            receiver.extend(kwargs["caches"][0])
            return [42]

        scheduler.batch_generator.insert.side_effect = insert

        def handoff():
            if chunked:
                scheduler._insert_prefilled_request(request, state, [])
            else:
                scheduler._schedule_waiting()

        if outcome == "raises":
            with pytest.raises(RuntimeError, match="insert failed"):
                handoff()
        else:
            handoff()
        if outcome != "success":
            assert request.prompt_cache is original
            return

        assert request.prompt_cache is None
        assert receiver[0] is row
        batch = BatchKVCache.merge(receiver)
        assert mx.array_equal(batch.state[0][..., :3, :], values).item()
        # After batching copies the row, the request must not keep the old bank.
        receiver.clear()
        state.cache = None
        scheduler.batch_generator.reset_mock()
        scheduler._validate_cache.reset_mock()
        del row, original
        gc.collect()
        assert ref() is None

    def test_external_prefill_insert_seeds_prompt_prefix(
        self, mock_model, mock_tokenizer
    ):
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        scheduler._do_external_prefill = MagicMock(return_value=([MagicMock()], [14]))
        request = Request(
            request_id="req-prefill-all-tokens",
            prompt=[11, 12, 13, 14],
            sampling_params=SamplingParams(max_tokens=4),
        )
        self._queue_request(
            scheduler,
            request,
            prompt_tokens=[11, 12, 13, 14],
            remaining_tokens=[11, 12, 13, 14],
        )

        scheduler._schedule_waiting()

        call_kwargs = scheduler.batch_generator.insert.call_args.kwargs
        assert call_kwargs["all_tokens"] == [[11, 12, 13]]

    def test_single_token_prompt_uses_empty_seed(self, mock_model, mock_tokenizer):
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        request = Request(
            request_id="req-single-token-all-tokens",
            prompt=[99],
            sampling_params=SamplingParams(max_tokens=4),
        )
        self._queue_request(
            scheduler,
            request,
            prompt_tokens=[99],
            remaining_tokens=[99],
        )

        scheduler._schedule_waiting()

        call_kwargs = scheduler.batch_generator.insert.call_args.kwargs
        assert call_kwargs["all_tokens"] == [[]]

    def test_concurrent_inserts_keep_per_request_seed(self, mock_model, mock_tokenizer):
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        first = Request(
            request_id="req-concurrent-a",
            prompt=[11, 12, 13],
            sampling_params=SamplingParams(max_tokens=4),
        )
        second = Request(
            request_id="req-concurrent-b",
            prompt=[21, 22, 23, 24],
            sampling_params=SamplingParams(max_tokens=4),
        )
        self._queue_request(
            scheduler,
            first,
            prompt_tokens=[11, 12, 13],
            remaining_tokens=[13],
            prompt_cache=[MagicMock()],
        )
        self._queue_request(
            scheduler,
            second,
            prompt_tokens=[21, 22, 23, 24],
            remaining_tokens=[24],
            prompt_cache=[MagicMock()],
        )

        scheduler._schedule_waiting()

        calls = scheduler.batch_generator.insert.call_args_list
        assert [call.kwargs["all_tokens"] for call in calls] == [
            [[11, 12]],
            [[21, 22, 23]],
        ]

    def test_chunked_prefill_insert_seeds_prompt_prefix(
        self, mock_model, mock_tokenizer
    ):
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        request = Request(
            request_id="req-chunked-all-tokens",
            prompt=[11, 12, 13, 14],
            sampling_params=SamplingParams(max_tokens=4),
        )
        request.prompt_token_ids = [11, 12, 13, 14]
        request.num_prompt_tokens = 4
        state = _PrefillState(
            request=request,
            cache=[MagicMock()],
            tokens_remaining=mx.array([[]]),
            last_token=[14],
            tokens_processed=3,
            base_size=0,
            emitted_boundaries={},
            boundary_enabled=False,
            block_size=0,
            total_length=4,
            sampler=MagicMock(),
            sm=MagicMock(),
            per_row_lps=[],
        )
        scheduled = []

        scheduler._insert_prefilled_request(request, state, scheduled)

        call_kwargs = scheduler.batch_generator.insert.call_args.kwargs
        assert call_kwargs["all_tokens"] == [[11, 12, 13]]
        assert scheduled == [request]

    def test_chunked_prefill_converts_turboquant_cache_before_insert(
        self, mock_model, mock_tokenizer
    ):
        """Chunked prefill must mirror external prefill's TQ epilogue."""
        from mlx_lm.models.cache import KVCache
        from mlx_vlm.turboquant import TurboQuantKVCache

        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        scheduler._turboquant_kv_bits = 4.0
        scheduler._turboquant_skip_last = False

        kv_cache = KVCache()
        kv_cache.update_and_fetch(
            mx.random.normal((1, 2, 4, 32)),
            mx.random.normal((1, 2, 4, 32)),
        )

        request = Request(
            request_id="req-chunked-tq",
            prompt=[11, 12, 13, 14, 15],
            sampling_params=SamplingParams(max_tokens=4),
        )
        request.prompt_token_ids = [11, 12, 13, 14, 15]
        request.num_prompt_tokens = 5
        request.cached_tokens = 4
        state = _PrefillState(
            request=request,
            cache=[kv_cache],
            tokens_remaining=mx.array([[]]),
            last_token=[15],
            tokens_processed=4,
            base_size=4,
            emitted_boundaries={},
            boundary_enabled=False,
            block_size=0,
            total_length=5,
            sampler=MagicMock(),
            sm=MagicMock(),
            per_row_lps=[],
        )
        scheduled = []

        with patch("omlx.scheduler._materialize_cache_storage") as materialize:
            with patch("omlx.scheduler._sync_and_clear_cache") as sync_clear:
                scheduler._insert_prefilled_request(request, state, scheduled)

        call_kwargs = scheduler.batch_generator.insert.call_args.kwargs
        inserted_cache = call_kwargs["caches"][0][0]
        assert isinstance(inserted_cache, TurboQuantKVCache)
        assert state.cache[0] is inserted_cache
        materialize.assert_called_once_with(state.cache)
        sync_clear.assert_called_once_with(scheduler._stream)
        assert scheduled == [request]

    def test_chunked_prefill_converts_after_sized_arrays_restore(
        self, mock_model, mock_tokenizer
    ):
        """Restored ArraysCache wrappers must not skip the TQ epilogue."""
        from mlx_lm.models.cache import ArraysCache, KVCache
        from mlx_vlm.turboquant import TurboQuantKVCache

        from omlx.cache.type_handlers import SizedArraysCache

        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        scheduler._turboquant_kv_bits = 4.0
        scheduler._turboquant_skip_last = False

        arrays_cache = ArraysCache(size=2)
        arrays_cache.cache[0] = mx.random.normal((1, 3, 16))
        arrays_cache.cache[1] = mx.random.normal((1, 2, 16, 16))
        sized_arrays_cache = SizedArraysCache(arrays_cache, token_count=4)

        kv_cache = KVCache()
        kv_cache.update_and_fetch(
            mx.random.normal((1, 2, 4, 32)),
            mx.random.normal((1, 2, 4, 32)),
        )

        request = Request(
            request_id="req-chunked-tq-sized-arrays",
            prompt=[11, 12, 13, 14, 15],
            sampling_params=SamplingParams(max_tokens=4),
        )
        request.prompt_token_ids = [11, 12, 13, 14, 15]
        request.num_prompt_tokens = 5
        request.cached_tokens = 4
        state = _PrefillState(
            request=request,
            cache=[sized_arrays_cache, kv_cache],
            tokens_remaining=mx.array([[]]),
            last_token=[15],
            tokens_processed=4,
            base_size=4,
            emitted_boundaries={},
            boundary_enabled=False,
            block_size=0,
            total_length=5,
            sampler=MagicMock(),
            sm=MagicMock(),
            per_row_lps=[],
        )
        scheduled = []

        with patch("omlx.scheduler._materialize_cache_storage") as materialize:
            with patch("omlx.scheduler._sync_and_clear_cache") as sync_clear:
                scheduler._insert_prefilled_request(request, state, scheduled)

        call_kwargs = scheduler.batch_generator.insert.call_args.kwargs
        inserted_cache = call_kwargs["caches"][0]
        assert inserted_cache[0] is sized_arrays_cache
        assert isinstance(inserted_cache[1], TurboQuantKVCache)
        assert state.cache[1] is inserted_cache[1]
        materialize.assert_called_once_with(state.cache)
        sync_clear.assert_called_once_with(scheduler._stream)
        assert scheduled == [request]


class TestRequestSeedStream:
    @pytest.mark.parametrize("chunked", [False, True])
    @pytest.mark.parametrize("seeded_row", ["running", "requeued", "finished"])
    def test_unseeded_insert_after_seeded_request(
        self, mock_model, mock_tokenizer, chunked, seeded_row
    ):
        helper = TestBatchGeneratorAllTokens()

        def insert_then_draw(scheduler, request):
            cache = [MagicMock()]
            helper._queue_request(
                scheduler,
                request,
                prompt_tokens=[11, 12],
                remaining_tokens=[12],
                cached_tokens=1,
                prompt_cache=cache,
            )
            if chunked:
                scheduler.waiting.clear()
                state = SimpleNamespace(
                    cache=cache,
                    last_token=[12],
                    sampler=MagicMock(),
                    sm=MagicMock(),
                    per_row_lps=[],
                )
                scheduler._insert_prefilled_request(request, state, [])
            else:
                scheduler._schedule_waiting()
            return mx.random.categorical(mx.zeros((8, 100_000))).tolist()

        def seeded_then_unseeded():
            scheduler = helper._make_scheduler(mock_model, mock_tokenizer)
            seeded, unseeded = (
                Request(f"r{seed}", [11, 12], SamplingParams(max_tokens=4, seed=seed))
                for seed in (1234, None)
            )
            first = insert_then_draw(scheduler, seeded)
            if seeded_row == "requeued":
                scheduler.running.clear()
                seeded.status = RequestStatus.WAITING
                seeded.requeued_output_tokens = 1
            elif seeded_row == "finished":
                scheduler.running.clear()
                seeded.set_finished(RequestStatus.FINISHED_STOPPED)
            return first, insert_then_draw(scheduler, unseeded)

        seeded_draws, unseeded_draws = zip(
            *(seeded_then_unseeded() for _ in range(2)), strict=True
        )

        assert seeded_draws[0] == seeded_draws[1]
        assert (unseeded_draws[0] == unseeded_draws[1]) is (seeded_row != "finished")


class TestDetectNeedsThinkPrefix:
    """Tests for _detect_needs_think_prefix() method.

    Verifies that <think></think> (disabled thinking) patterns are correctly
    distinguished from <think>\\n (enabled thinking) patterns.
    """

    def _make_scheduler(self, mock_model, think_start_id, think_end_id=None):
        """Create scheduler with think token IDs on the tokenizer."""
        from conftest import MockTokenizer

        tokenizer = MockTokenizer()
        tokenizer.think_start_id = think_start_id
        if think_end_id is not None:
            tokenizer.think_end_id = think_end_id
        return Scheduler(model=mock_model, tokenizer=tokenizer)

    def _make_request(self, prompt_token_ids):
        """Create a request with given prompt token IDs."""
        return Request(
            request_id="test-think",
            prompt="test",
            sampling_params=SamplingParams(),
            prompt_token_ids=list(prompt_token_ids),
            num_prompt_tokens=len(prompt_token_ids),
        )

    def test_enabled_thinking_with_newline(self, mock_model):
        """<think> + \\n at end -> True (enabled thinking, e.g. DeepSeek)."""
        scheduler = self._make_scheduler(
            mock_model, think_start_id=100, think_end_id=101
        )
        request = self._make_request([1, 2, 3, 100, 198])  # 198 = \n
        assert scheduler._detect_needs_think_prefix(request) is True

    def test_enabled_thinking_last_token(self, mock_model):
        """<think> as last token -> True."""
        scheduler = self._make_scheduler(
            mock_model, think_start_id=100, think_end_id=101
        )
        request = self._make_request([1, 2, 3, 100])
        assert scheduler._detect_needs_think_prefix(request) is True

    def test_disabled_thinking_adjacent(self, mock_model):
        """<think></think> adjacent -> False (disabled, e.g. Nemotron)."""
        scheduler = self._make_scheduler(
            mock_model, think_start_id=100, think_end_id=101
        )
        request = self._make_request([1, 2, 3, 100, 101])
        assert scheduler._detect_needs_think_prefix(request) is False

    def test_disabled_thinking_with_prefix(self, mock_model):
        """X <think></think> -> False (disabled with preceding token)."""
        scheduler = self._make_scheduler(
            mock_model, think_start_id=100, think_end_id=101
        )
        request = self._make_request([1, 2, 50, 100, 101])
        assert scheduler._detect_needs_think_prefix(request) is False

    def test_no_think_token_in_tail(self, mock_model):
        """No <think> in last 3 tokens -> False."""
        scheduler = self._make_scheduler(
            mock_model, think_start_id=100, think_end_id=101
        )
        request = self._make_request([1, 2, 3, 4, 5])
        assert scheduler._detect_needs_think_prefix(request) is False

    def test_partial_reasoning_trace_in_the_final_turn_opens_thinking(
        self, mock_model
    ):
        scheduler = self._make_scheduler(
            mock_model, think_start_id=100, think_end_id=101
        )
        scheduler.tokenizer.convert_tokens_to_ids = lambda token: (
            7 if token == "<|im_start|>" else None
        )
        trace = self._make_request([7, 5, 6, 100, 8, 9, 10])
        assert scheduler._detect_needs_think_prefix(trace) is True
        earlier_turn = self._make_request([7, 100, 6, 7, 8])
        assert scheduler._detect_needs_think_prefix(earlier_turn) is False

    def test_no_think_start_id_on_tokenizer(self, mock_model):
        """Tokenizer without think_start_id -> False."""
        from conftest import MockTokenizer

        tokenizer = MockTokenizer()
        scheduler = Scheduler(model=mock_model, tokenizer=tokenizer)
        request = self._make_request([1, 2, 3])
        assert scheduler._detect_needs_think_prefix(request) is False

    def test_empty_prompt(self, mock_model):
        """Empty prompt -> False."""
        scheduler = self._make_scheduler(
            mock_model, think_start_id=100, think_end_id=101
        )
        request = self._make_request([])
        assert scheduler._detect_needs_think_prefix(request) is False

    def test_no_think_end_id_still_sets_true(self, mock_model):
        """<think> found but no think_end_id resolvable -> True (safe fallback)."""
        scheduler = self._make_scheduler(mock_model, think_start_id=100)
        request = self._make_request([1, 2, 100, 101])
        assert scheduler._detect_needs_think_prefix(request) is True

    def test_think_start_id_raises_type_error(self, mock_model):
        """Tokenizer whose think_start_id raises TypeError -> False.

        Models like context-1 (harmony parser) have _think_start_tokens=None
        in their mlx-lm tokenizer, causing think_start_id to raise TypeError.
        """
        from unittest.mock import PropertyMock

        from conftest import MockTokenizer

        tokenizer = MockTokenizer()
        type(tokenizer).think_start_id = PropertyMock(
            side_effect=TypeError("object of type 'NoneType' has no len()")
        )
        scheduler = Scheduler(model=mock_model, tokenizer=tokenizer)
        request = self._make_request([1, 2, 3])
        assert scheduler._detect_needs_think_prefix(request) is False


class TestOutputParserSmoke:
    """Smoke tests for scheduler output parser session integration."""

    class _Detokenizer:
        def __init__(self, decode_one):
            self._decode_one = decode_one
            self.last_segment = ""

        def reset(self):
            self.last_segment = ""

        def add_token(self, token_id):
            self.last_segment = self._decode_one(token_id)

        def finalize(self):
            self.last_segment = ""

    class _GemmaTokenizer:
        def __init__(self, token_map):
            self._token_map = token_map
            self.eos_token_id = 2
            self.pad_token_id = 0
            self.bos_token_id = 1

        @property
        def detokenizer(self):
            return TestOutputParserSmoke._Detokenizer(
                lambda token_id: self._token_map[token_id]
            )

        def encode(self, text: str, add_special_tokens: bool = True):
            if text == "\n":
                return [198]
            if text == "<|channel>thought":
                return [100, 45518]
            if text == "<channel|>":
                return [101]
            return [10]

        def decode(self, token_ids, skip_special_tokens: bool = True):
            return "".join(self._token_map.get(token_id, "") for token_id in token_ids)

    class _DeepSeekV4Tokenizer(_GemmaTokenizer):
        has_tool_calling = True
        tool_call_start = "<｜DSML｜tool_calls>"
        tool_call_end = "</｜DSML｜tool_calls>"

        def tool_parser(self, text: str, tools=None):
            from omlx.patches.deepseek_v4.tool_parser_v4 import parse_tool_call

            return parse_tool_call(text, tools)

    def test_gemma4_session_selected_and_markers_hidden(self, mock_model):
        mock_model.config.model_type = "gemma4"
        tokenizer = self._GemmaTokenizer(
            {
                11: "<|channel>",
                12: "thought\n",
                13: "reasoning",
                14: "<channel|>",
                15: "answer",
                16: "<turn|>",
            }
        )
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=tokenizer,
            config=SchedulerConfig(model_name="google/gemma-4b"),
        )

        assert scheduler._output_parser_kind == "gemma4"

        request = Request(
            request_id="gemma-req",
            prompt="prompt",
            sampling_params=SamplingParams(max_tokens=5),
            prompt_token_ids=[1, 2, 3],
            num_prompt_tokens=3,
            status=RequestStatus.RUNNING,
            batch_uid=99,
        )
        scheduler.running[request.request_id] = request
        scheduler.requests[request.request_id] = request
        scheduler.uid_to_request_id[99] = request.request_id
        scheduler.request_id_to_uid[request.request_id] = 99

        responses = [
            type("Resp", (), {"uid": 99, "token": 11, "finish_reason": None})(),
            type("Resp", (), {"uid": 99, "token": 12, "finish_reason": None})(),
            type("Resp", (), {"uid": 99, "token": 13, "finish_reason": None})(),
            type("Resp", (), {"uid": 99, "token": 14, "finish_reason": None})(),
            type("Resp", (), {"uid": 99, "token": 15, "finish_reason": None})(),
            type("Resp", (), {"uid": 99, "token": 16, "finish_reason": "length"})(),
        ]

        outputs, finished_ids = scheduler._process_batch_responses(responses)

        assert finished_ids == {"gemma-req"}
        assert outputs[-1].finished is True
        assert outputs[-1].output_text == "<think>reasoning</think>answer"

        full_stream = "".join(output.new_text for output in outputs)
        assert "<|channel>" not in full_stream
        assert "<channel|>" not in full_stream
        assert full_stream == "<think>reasoning</think>answer"

    def test_gemma4_session_reports_one_logprob_per_token(self, mock_model):
        mock_model.config.model_type = "gemma4"
        tokens = {11: "<|channel>", 12: "thought\n", 13: "r", 14: "<channel|>"}
        tokens.update({15: "answer", 16: "<turn|>"})
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=self._GemmaTokenizer(tokens),
            config=SchedulerConfig(model_name="google/gemma-4b"),
        )
        request = Request(
            request_id="gemma-req",
            prompt="prompt",
            sampling_params=SamplingParams(max_tokens=6, logprobs=True, top_logprobs=2),
            prompt_token_ids=[1, 2, 3],
            num_prompt_tokens=3,
            status=RequestStatus.RUNNING,
            batch_uid=99,
        )
        scheduler.running[request.request_id] = request
        scheduler.requests[request.request_id] = request
        scheduler.uid_to_request_id[99] = request.request_id
        scheduler.request_id_to_uid[request.request_id] = 99

        def response(token):
            logits = mx.where(mx.arange(32) == token, 4.0, -4.0)
            row = (logits - mx.logsumexp(logits)).astype(mx.bfloat16)
            finish = "length" if token == 16 else None
            return SimpleNamespace(
                uid=99, token=token, finish_reason=finish, logprobs=row
            )

        outputs, _ = scheduler._process_batch_responses([response(t) for t in tokens])

        entries = [entry for output in outputs for entry in output.logprobs or []]
        assert [entry.token_id for entry in entries] == list(tokens)
        assert entries[4].text == "answer"
        for entry in entries:
            assert entry.logprob == pytest.approx(-0.0104, abs=0.002)
            assert [alt.token_id for alt in entry.top][0] == entry.token_id
            assert len(entry.top) == 2

    def test_gemma4_prefilled_thought_after_tool_response(self, mock_model):
        """Tool continuations open the thought channel in the prompt.

        The scheduler must both prepend the normalized opening tag and seed
        the parser so the generated close marker ends reasoning instead of
        being discarded as stray markup.
        """
        mock_model.config.model_type = "gemma4"
        tokenizer = self._GemmaTokenizer(
            {
                13: "reasoning",
                14: "<channel|>",
                15: "answer",
                16: "<turn|>",
            }
        )
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=tokenizer,
            config=SchedulerConfig(model_name="google/gemma-4b"),
        )

        request = Request(
            request_id="gemma-prefilled-thought",
            prompt="prompt",
            sampling_params=SamplingParams(max_tokens=4),
            prompt_token_ids=[9, 100, 45518, 198],
            num_prompt_tokens=4,
            status=RequestStatus.RUNNING,
            batch_uid=99,
        )
        assert scheduler._detect_needs_think_prefix(request) is True
        request.needs_think_prefix = True

        scheduler.running[request.request_id] = request
        scheduler.requests[request.request_id] = request
        scheduler.uid_to_request_id[99] = request.request_id
        scheduler.request_id_to_uid[request.request_id] = 99

        responses = [
            type("Resp", (), {"uid": 99, "token": 13, "finish_reason": None})(),
            type("Resp", (), {"uid": 99, "token": 14, "finish_reason": None})(),
            type("Resp", (), {"uid": 99, "token": 15, "finish_reason": None})(),
            type("Resp", (), {"uid": 99, "token": 16, "finish_reason": "stop"})(),
        ]

        outputs, finished_ids = scheduler._process_batch_responses(responses)

        assert finished_ids == {request.request_id}
        assert "".join(output.new_text for output in outputs) == (
            "<think>reasoning</think>answer"
        )
        assert outputs[-1].output_text == "<think>reasoning</think>answer"

        disabled = Request(
            request_id="gemma-thinking-disabled",
            prompt="prompt",
            sampling_params=SamplingParams(),
            prompt_token_ids=[100, 45518, 198, 101],
            num_prompt_tokens=4,
        )
        assert scheduler._detect_needs_think_prefix(disabled) is False

    def test_gemma4_prefilled_thought_rejection_does_not_create_session(
        self, mock_model
    ):
        """A request rejected before admission must not retain a parser session."""
        mock_model.config.model_type = "gemma4"
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=self._GemmaTokenizer({}),
            config=SchedulerConfig(model_name="google/gemma-4b"),
        )
        request = Request(
            request_id="gemma-prefilled-rejected",
            prompt="prompt",
            sampling_params=SamplingParams(max_tokens=4),
            prompt_token_ids=[9, 100, 45518, 198],
            num_prompt_tokens=4,
            status=RequestStatus.WAITING,
        )
        scheduler.waiting.append(request)
        scheduler.requests[request.request_id] = request
        scheduler._preflight_memory_check = MagicMock(
            return_value=_PreflightRejection(
                message="too large",
                estimated_bytes=100,
                limit_bytes=50,
            )
        )
        scheduler._build_sampler_and_processors = MagicMock(
            return_value=(MagicMock(), [])
        )

        scheduled, rejected = scheduler._schedule_waiting()

        assert request.needs_think_prefix is True
        assert scheduled == []
        assert len(rejected) == 1
        assert request.request_id not in scheduler.requests
        assert request.request_id not in scheduler._output_parser_sessions

    def test_gemma4_batch_stop_token_not_streamed(self, mock_model):
        mock_model.config.model_type = "gemma4"
        tokenizer = self._GemmaTokenizer(
            {
                2: "<eos>",
            }
        )
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=tokenizer,
            config=SchedulerConfig(model_name="google/gemma-4b"),
        )

        assert scheduler._output_parser_kind == "gemma4"

        request = Request(
            request_id="gemma-stop-req",
            prompt="prompt",
            sampling_params=SamplingParams(max_tokens=5),
            prompt_token_ids=[1, 2, 3],
            num_prompt_tokens=3,
            status=RequestStatus.RUNNING,
            batch_uid=99,
        )
        scheduler.running[request.request_id] = request
        scheduler.requests[request.request_id] = request
        scheduler.uid_to_request_id[99] = request.request_id
        scheduler.request_id_to_uid[request.request_id] = 99

        responses = [
            type("Resp", (), {"uid": 99, "token": 2, "finish_reason": "stop"})(),
        ]

        outputs, finished_ids = scheduler._process_batch_responses(responses)

        assert finished_ids == {"gemma-stop-req"}
        assert outputs[-1].finished is True
        assert outputs[-1].finish_reason == "stop"
        assert outputs[-1].new_text == ""
        assert outputs[-1].output_text == ""
        assert outputs[-1].new_token_ids == []
        assert outputs[-1].output_token_ids == []

    @pytest.mark.parametrize("ignore_eos", [False, True])
    def test_parser_stop_sets_finish_reason(self, mock_model, ignore_eos):
        tokenizer = self._GemmaTokenizer({11: "<|return|>"})
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=tokenizer,
            config=SchedulerConfig(model_name="test-model"),
        )
        scheduler._output_parser_factory = _ParserStopFactory()

        request = Request(
            request_id="parser-stop-req",
            prompt="prompt",
            sampling_params=SamplingParams(max_tokens=5, ignore_eos=ignore_eos),
            prompt_token_ids=[1, 2, 3],
            num_prompt_tokens=3,
            status=RequestStatus.RUNNING,
            batch_uid=99,
        )
        scheduler.running[request.request_id] = request
        scheduler.requests[request.request_id] = request
        scheduler.uid_to_request_id[99] = request.request_id
        scheduler.request_id_to_uid[request.request_id] = 99

        responses = [
            type("Resp", (), {"uid": 99, "token": token, "finish_reason": None})()
            for token in (11, 12)
        ]

        outputs, finished_ids = scheduler._process_batch_responses(responses)

        if ignore_eos:
            # The latched parser stop neither ends the row nor drops tokens.
            assert finished_ids == set()
            assert outputs[-1].finished is False
            assert request.output_token_ids == [11, 12]
        else:
            assert finished_ids == {"parser-stop-req"}
            assert outputs[-1].finished is True
            assert outputs[-1].finish_reason == "stop"

    def test_deepseek_v4_tool_block_end_stops_batch_row(self, mock_model):
        mock_model.config.model_type = "deepseek_v4"
        tokenizer = self._DeepSeekV4Tokenizer(
            {
                11: "Working\n",
                12: '<｜DSML｜tool_calls>\n<｜DSML｜invoke name="Bash">\n',
                13: '<｜DSML｜parameter name="command" string="true">ls</｜DSML｜parameter>\n'
                "</｜DSML｜invoke>\n"
                "</｜DSML｜tool_calls>\n"
                '<｜DSML｜parameter name="command" string="true">pwd</｜DSML｜parameter>',
            }
        )
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=tokenizer,
            config=SchedulerConfig(model_name="DeepSeek-V4-Flash-oQ4e"),
        )

        assert scheduler._output_parser_kind == "deepseek_v4"

        request = Request(
            request_id="deepseek-v4-tool-req",
            prompt="prompt",
            sampling_params=SamplingParams(max_tokens=5),
            prompt_token_ids=[1, 2, 3],
            num_prompt_tokens=3,
            status=RequestStatus.RUNNING,
            batch_uid=99,
        )
        scheduler.running[request.request_id] = request
        scheduler.requests[request.request_id] = request
        scheduler.uid_to_request_id[99] = request.request_id
        scheduler.request_id_to_uid[request.request_id] = 99

        responses = [
            type("Resp", (), {"uid": 99, "token": 11, "finish_reason": None})(),
            type("Resp", (), {"uid": 99, "token": 12, "finish_reason": None})(),
            type("Resp", (), {"uid": 99, "token": 13, "finish_reason": None})(),
        ]

        outputs, finished_ids = scheduler._process_batch_responses(responses)

        assert finished_ids == {"deepseek-v4-tool-req"}
        assert outputs[-1].finished is True
        assert outputs[-1].finish_reason == "tool_calls"
        assert outputs[-1].output_text == "Working\n"
        assert outputs[-1].new_token_ids == []
        assert outputs[-1].tool_calls
        assert outputs[-1].tool_calls[0]["name"] == "Bash"
        assert json.loads(outputs[-1].tool_calls[0]["arguments"]) == {"command": "ls"}

        full_stream = "".join(output.new_text for output in outputs)
        assert full_stream == "Working\n"
        assert "pwd" not in full_stream
        assert "<｜DSML｜parameter" not in full_stream


class TestVLMPositionStateClearing:
    """Tests for conditional mRoPE position state clearing (#531).

    VLM batches must preserve position state set by get_input_embeddings();
    text-only batches must clear stale VLM position state.
    """

    def _make_vlm_model(self):
        """Create a mock model with clear_vlm_position_state.

        Includes make_cache (returning empty list) so that
        _do_external_prefill can call make_prompt_cache(model)
        without hitting AttributeError on model.layers.
        """
        model = MagicMock(
            spec=[
                "__call__",
                "clear_vlm_position_state",
                "parameters",
                "make_cache",
                "set_batch_rope_deltas",
            ]
        )
        model.clear_vlm_position_state = MagicMock()
        model.make_cache.return_value = []
        model.set_batch_rope_deltas = MagicMock()
        return model

    def test_schedule_waiting_preserves_vlm_position_state(self, mock_tokenizer):
        """VLM request in _schedule_waiting should NOT clear position state.

        With external prefill, clear_vlm_position_state is called inside
        _do_external_prefill only for text-only requests (vlm_embeds is None).
        VLM requests pass vlm_embeds, so the clear is skipped.
        """
        model = self._make_vlm_model()
        scheduler = Scheduler(model=model, tokenizer=mock_tokenizer)

        # Minimal batch generator mock
        mock_bg = MagicMock()
        mock_bg.insert = MagicMock(return_value=[42])
        scheduler.batch_generator = mock_bg

        request = Request(
            request_id="vlm-001",
            prompt="describe this image",
            sampling_params=SamplingParams(max_tokens=50),
        )
        request.prompt_token_ids = [1, 2, 3, 4, 5]
        request.num_prompt_tokens = 5
        # Use a real mx.array so _do_external_prefill can slice it
        request.vlm_inputs_embeds = mx.zeros((1, 5, 64))

        scheduler.waiting.append(request)
        scheduler.requests[request.request_id] = request

        scheduler._schedule_waiting()

        model.clear_vlm_position_state.assert_not_called()

    def test_schedule_waiting_uses_first_captured_rope_delta(self, mock_tokenizer):
        """Per-request capture must tolerate a stale multi-row delta array."""
        model = self._make_vlm_model()
        scheduler = Scheduler(model=model, tokenizer=mock_tokenizer)

        mock_bg = MagicMock()
        mock_bg.insert = MagicMock(return_value=[42])
        scheduler.batch_generator = mock_bg

        request = Request(
            request_id="vlm-multi-rope-delta",
            prompt="describe this image",
            sampling_params=SamplingParams(max_tokens=50),
        )
        request.prompt_token_ids = [1, 2, 3, 4, 5]
        request.num_prompt_tokens = 5
        request.vlm_inputs_embeds = mx.zeros((1, 5, 64))
        request.vlm_extra_kwargs = {
            "_captured_rope_deltas": mx.array([[-42.0], [-7.0]])
        }

        scheduler.waiting.append(request)
        scheduler.requests[request.request_id] = request

        scheduler._schedule_waiting()

        assert request.rope_deltas == -42.0

    def test_schedule_waiting_clears_text_only_position_state(self, mock_tokenizer):
        """Text-only request in _schedule_waiting should clear position state.

        With external prefill, clear_vlm_position_state is called inside
        _do_external_prefill when vlm_embeds is None (text-only).
        """
        model = self._make_vlm_model()
        scheduler = Scheduler(model=model, tokenizer=mock_tokenizer)

        mock_bg = MagicMock()
        mock_bg.insert = MagicMock(return_value=[42])
        scheduler.batch_generator = mock_bg

        request = Request(
            request_id="text-001",
            prompt="hello world",
            sampling_params=SamplingParams(max_tokens=50),
        )
        request.prompt_token_ids = [1, 2, 3, 4, 5]
        request.num_prompt_tokens = 5
        # vlm_inputs_embeds is None by default (text-only)

        scheduler.waiting.append(request)
        scheduler.requests[request.request_id] = request

        scheduler._schedule_waiting()

        model.clear_vlm_position_state.assert_called_once()

    def test_external_text_prefill_rebinds_mrope_before_every_chunk(
        self, mock_tokenizer
    ):
        """Concurrent decode or cleanup cannot leak adapter position state."""
        model = self._make_vlm_model()
        scheduler = Scheduler(
            model=model,
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(prefill_step_size=512),
        )
        request = Request(
            request_id="text-mrope-chunks",
            prompt="chunked",
            sampling_params=SamplingParams(max_tokens=1),
        )
        request.prompt_token_ids = list(range(1025))
        request.num_prompt_tokens = len(request.prompt_token_ids)
        request.rope_deltas = 7.0

        scheduler._do_external_prefill(
            request,
            tokens=request.prompt_token_ids,
            existing_cache=[],
            vlm_embeds=None,
        )

        assert model.call_count == 2
        assert model.set_batch_rope_deltas.call_count == 2
        for mock_call in model.set_batch_rope_deltas.call_args_list:
            delta = mock_call.args[0]
            assert delta.shape == (1,)
            assert delta.item() == 7.0

    def test_cached_text_only_prefill_seeds_zero_mrope_delta(self, mock_tokenizer):
        """Cached text-only mRoPE suffixes must start at the restored offset."""
        model = self._make_vlm_model()
        model._language_model = MagicMock()
        model._language_model._rope_deltas = mx.array([[123]])
        scheduler = Scheduler(model=model, tokenizer=mock_tokenizer)

        request = Request(
            request_id="text-cached-001",
            prompt="hello world",
            sampling_params=SamplingParams(max_tokens=50),
        )
        request.prompt_token_ids = [1, 2, 3, 4]
        request.num_prompt_tokens = 4
        request.cached_tokens = 2048

        with patch.object(
            scheduler_module,
            "_seed_text_only_mrope_delta_for_cached_prefill",
            wraps=scheduler_module._seed_text_only_mrope_delta_for_cached_prefill,
        ) as seed_mrope:
            scheduler._do_external_prefill(
                request,
                tokens=[1, 2, 3, 4],
                existing_cache=[],
                vlm_embeds=None,
            )

        model.clear_vlm_position_state.assert_called_once()
        seed_mrope.assert_called_once_with(model, request)
        seeded = model._language_model._rope_deltas
        assert seeded.shape == (1, 1)
        assert seeded.dtype == mx.int64
        assert seeded.item() == 0

    def test_cached_text_only_mrope_seed_is_materialized(self):
        """The exact restore-only seed must be concrete before prefill starts."""
        language_model = SimpleNamespace(_rope_deltas=mx.array([[123]]))
        model = SimpleNamespace(_language_model=language_model)
        request = SimpleNamespace(cached_tokens=2048)

        with patch.object(scheduler_module.mx, "eval") as eval_mock:
            scheduler_module._seed_text_only_mrope_delta_for_cached_prefill(
                model, request
            )

        seeded = language_model._rope_deltas
        assert seeded.shape == (1, 1)
        assert seeded.dtype == mx.int64
        assert eval_mock.call_count == 1
        assert eval_mock.call_args.args[0] is seeded

    def test_cached_vlm_prefill_builds_start_offset_views_on_engine_stream(
        self, mock_tokenizer
    ):
        """Restored-prefix VLM views must not come from the worker default stream.

        A default-stream slice at the head of the chunk graph leaves a
        cross-stream fence that the Qwen ANE prefill primitive can never
        satisfy while it blocks on the engine-stream buffer (#3305).
        """
        model = self._make_vlm_model()
        engine_stream = mx.new_stream(mx.cpu)
        scheduler = Scheduler(
            model=model, tokenizer=mock_tokenizer, stream=engine_stream
        )
        request = Request(
            request_id="vlm-cached-001",
            prompt="describe this image",
            sampling_params=SamplingParams(max_tokens=50),
        )
        request.prompt_token_ids = [1, 2, 3, 4, 5, 6]
        request.num_prompt_tokens = 6
        request.cached_tokens = 2
        embeds = mx.zeros((1, 6, 8))
        extra = {"position_ids": mx.zeros((3, 1, 6), dtype=mx.int32)}
        seen_streams = []
        real_advance = scheduler_module._advance_vlm_extra

        def advance_spy(extra_kwargs, n):
            seen_streams.append((n, mx.default_stream(mx.cpu)))
            return real_advance(extra_kwargs, n)

        with patch.object(
            scheduler_module, "_advance_vlm_extra", side_effect=advance_spy
        ):
            scheduler._do_external_prefill(
                request,
                tokens=[3, 4, 5, 6],
                existing_cache=[],
                vlm_embeds=(embeds, extra, 2),
            )

        # First advance skips the cached prefix, second advances past the chunk.
        assert seen_streams == [(2, engine_stream), (3, engine_stream)]
        chunk_kwargs = model.call_args.kwargs
        assert chunk_kwargs["inputs_embeds"].shape == (1, 3, 8)
        assert chunk_kwargs["vlm_extra_kwargs"]["position_ids"].shape == (3, 1, 3)

    def test_fresh_text_only_prefill_does_not_seed_or_evaluate_mrope(self):
        previous = mx.array([[123]])
        language_model = SimpleNamespace(_rope_deltas=previous)
        model = SimpleNamespace(_language_model=language_model)
        request = SimpleNamespace(cached_tokens=0)

        with patch.object(scheduler_module.mx, "eval") as eval_mock:
            scheduler_module._seed_text_only_mrope_delta_for_cached_prefill(
                model, request
            )

        assert language_model._rope_deltas is previous
        eval_mock.assert_not_called()

    @pytest.mark.parametrize(
        "model",
        [
            SimpleNamespace(),
            SimpleNamespace(_language_model=SimpleNamespace()),
        ],
    )
    def test_text_only_mrope_seed_ignores_models_without_state(self, model):
        before = vars(model).copy()
        request = SimpleNamespace(cached_tokens=2048)

        with patch.object(scheduler_module.mx, "eval") as eval_mock:
            scheduler_module._seed_text_only_mrope_delta_for_cached_prefill(
                model, request
            )

        assert vars(model) == before
        eval_mock.assert_not_called()

    def test_chunked_prefill_initialization_seeds_cached_text_mrope(
        self, mock_tokenizer
    ):
        model = self._make_vlm_model()
        model._language_model = SimpleNamespace(_rope_deltas=mx.array([[123]]))
        scheduler = Scheduler(model=model, tokenizer=mock_tokenizer)
        request = Request(
            request_id="text-cached-chunked-001",
            prompt="hello world",
            sampling_params=SamplingParams(max_tokens=50),
        )
        request.cached_tokens = 2048

        with patch.object(
            scheduler_module,
            "_seed_text_only_mrope_delta_for_cached_prefill",
            wraps=scheduler_module._seed_text_only_mrope_delta_for_cached_prefill,
        ) as seed_mrope:
            scheduler._begin_prefill(
                request,
                tokens=[1, 2, 3, 4],
                existing_cache=[],
            )

        model.clear_vlm_position_state.assert_called_once()
        seed_mrope.assert_called_once_with(model, request)

    def test_vlm_external_prefill_never_slices_embeds_longer_than_tokens(
        self, mock_tokenizer
    ):
        """An oversized chunk must keep token and embedding slice lengths equal."""
        model = self._make_vlm_model()
        scheduler = Scheduler(
            model=model,
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(prefill_step_size=4),
            stream=mx.new_stream(mx.cpu),
        )
        # Floor-always throttle stubs: mimics the throttle state that
        # inflates every chunk to the min-chunk floor.
        scheduler._adaptive_chunk_size = lambda requested, **kw: 256
        scheduler._guard_prefill_chunk = lambda n_tokens, **kw: n_tokens

        request = Request(
            request_id="vlm-tail-chunk",
            prompt="image prompt",
            sampling_params=SamplingParams(max_tokens=1),
        )
        request.prompt_token_ids = list(range(10))
        request.num_prompt_tokens = 10
        embeds = mx.zeros((1, 10, 4), dtype=mx.float32)

        scheduler._do_external_prefill(
            request,
            tokens=request.prompt_token_ids,
            existing_cache=[],
            vlm_embeds=(embeds, {}, 0),
        )

        assert model.call_count > 0
        for model_call in model.call_args_list:
            input_ids = model_call.args[0]
            inputs_embeds = model_call.kwargs["inputs_embeds"]
            assert inputs_embeds.shape[1] == input_ids.shape[1]


class TestBuildStateMachineStopStrings:
    """Tests for _build_state_machine stop-string tokenization.

    The scheduler must convert SamplingParams.stop (a list of strings)
    into token-sequence transitions on the per-request state machine,
    so mlx-lm's BatchGenerator can halt on user-supplied stop sequences.
    """

    def _make_scheduler(self, mock_model, mock_tokenizer):
        return Scheduler(model=mock_model, tokenizer=mock_tokenizer)

    def _request_with_stop(self, stop):
        return Request(
            request_id="stop-001",
            prompt="hello",
            sampling_params=SamplingParams(max_tokens=10, stop=stop),
        )

    def test_no_stop_string_only_eos_transitions(self, mock_model, mock_tokenizer):
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        sm = scheduler._build_state_machine(self._request_with_stop([]))
        assert sm.matcher().advance(mock_tokenizer.eos_token_id)

    def test_stop_string_added_as_token_sequence(self, mock_model, mock_tokenizer):
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        # MockTokenizer encodes "delta" to a single hash-derived token id.
        expected_seq = mock_tokenizer.encode("delta", add_special_tokens=False)
        assert expected_seq, "MockTokenizer must produce a token for 'delta'"

        sm = scheduler._build_state_machine(self._request_with_stop(["delta"]))
        matcher = sm.matcher()
        matches = [matcher.advance(token) for token in expected_seq]
        assert not any(matches[:-1])
        assert matches[-1]

    def test_empty_or_non_string_entries_skipped(self, mock_model, mock_tokenizer):
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        # Mixed list with empty string and non-string entry; only "real"
        # should be tokenized.
        sm = scheduler._build_state_machine(self._request_with_stop(["", "real", 123]))
        real_seq = mock_tokenizer.encode("real", add_special_tokens=False)
        matcher = sm.matcher()
        assert [matcher.advance(token) for token in real_seq][-1]

    def test_multiple_stop_strings_all_registered(self, mock_model, mock_tokenizer):
        scheduler = self._make_scheduler(mock_model, mock_tokenizer)
        sm = scheduler._build_state_machine(self._request_with_stop(["foo", "bar"]))
        for stop_str in ("foo", "bar"):
            seq = mock_tokenizer.encode(stop_str, add_special_tokens=False)
            matcher = sm.matcher()
            assert [matcher.advance(token) for token in seq][-1]


class _StopSequenceDetokenizer:
    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self.reset()

    def reset(self):
        self.text = ""
        self.offset = 0

    def add_token(self, token):
        self.text += self._tokenizer.pieces.get(token, "")

    @property
    def last_segment(self):
        segment = self.text[self.offset :]
        self.offset = len(self.text)
        return segment

    def finalize(self):
        pass


class _SplitUTF8StopSequenceDetokenizer(_StopSequenceDetokenizer):
    """Completes a split Korean character in the following token chunk."""

    def reset(self):
        super().reset()
        self._pending_utf8 = False

    def add_token(self, token):
        if token == 20:
            self._pending_utf8 = True
            return
        if self._pending_utf8:
            self.text += "잠"
            self._pending_utf8 = False
        self.text += self._tokenizer.pieces.get(token, "")


class _StopSequenceTokenizer:
    eos_token_id = 2
    stop_tokens = (51183, 64205, 57169, 27599)
    pieces = {
        2: "",
        10: "body\n",
        20: "",
        21: "",
        88: "x",
        51183: ">>>>",
        64205: ">>>",
        57169: " UPD",
        27599: "ATED",
        326: "\n",
    }

    def encode(self, text, add_special_tokens=False):
        if text == ">>>>>>> UPDATED":
            return list(self.stop_tokens)
        if text == ">>>>>>> UPDATED\n":
            return [*self.stop_tokens, 326]
        if text == "\n":
            return [326]
        return [99]

    def decode(self, token_ids, skip_special_tokens=True):
        text = ""
        pending_utf8 = False
        for token in token_ids:
            if token == 20:
                pending_utf8 = True
                continue
            if pending_utf8:
                text += "잠"
                pending_utf8 = False
            text += self.pieces.get(token, "")
        return text


class _ThinkingStopSequenceTokenizer(_StopSequenceTokenizer):
    """A stop-sequence tokenizer whose vocabulary carries think markers."""

    has_thinking = True
    think_start = "<think>"
    think_end = "</think>"
    think_start_id = 200
    think_end_id = 201
    think_start_tokens = (200,)
    think_end_tokens = (201,)
    pieces = {**_StopSequenceTokenizer.pieces, 200: "<think>", 201: "</think>"}

    def encode(self, text, add_special_tokens=False):
        if text == "<think>":
            return [200]
        if text == "</think>":
            return [201]
        return super().encode(text, add_special_tokens)


class TestStopStringOutputBuffer:
    """Regression coverage for partially emitted multi-token stops (#2386)."""

    def test_out_of_range_detokenizer_token_does_not_crash_batch(self, mock_model):
        scheduler = self._setup(mock_model)

        class _BoundedDetokenizer(_StopSequenceDetokenizer):
            def add_token(self, token):
                if token >= 100000:
                    raise IndexError("list index out of range")
                super().add_token(token)

        scheduler._request_detokenizers["stop-output"] = _BoundedDetokenizer(
            scheduler.tokenizer
        )

        out1, _ = scheduler._process_batch_responses([self._response(103400)])
        assert len(out1) == 1
        assert out1[0].new_text == ""
        out2, _ = scheduler._process_batch_responses([self._response(88)])
        assert out2[0].new_text == "x"

    @staticmethod
    def _response(token, finish_reason=None, match_sequence=None):
        return SimpleNamespace(
            uid=99,
            token=token,
            finish_reason=finish_reason,
            match_sequence=match_sequence,
            logprobs=None,
            prompt_cache=None,
        )

    def _setup(self, mock_model):
        tokenizer = _StopSequenceTokenizer()
        scheduler = Scheduler(model=mock_model, tokenizer=tokenizer)
        tokenizer = scheduler.tokenizer
        scheduler._get_detokenizer = lambda request_id: (
            scheduler._request_detokenizers.setdefault(
                request_id,
                _StopSequenceDetokenizer(tokenizer),
            )
        )
        request = Request(
            request_id="stop-output",
            prompt="prompt",
            sampling_params=SamplingParams(
                max_tokens=16,
                stop=[">>>>>>> UPDATED", ">>>>>>> UPDATED\n"],
            ),
            prompt_token_ids=[1],
            num_prompt_tokens=1,
            status=RequestStatus.RUNNING,
            batch_uid=99,
        )
        scheduler._build_state_machine(request)
        scheduler.running[request.request_id] = request
        scheduler.requests[request.request_id] = request
        scheduler.uid_to_request_id[99] = request.request_id
        scheduler.request_id_to_uid[request.request_id] = 99
        return scheduler

    def test_matched_stop_sequence_is_absent_from_stream_and_final_text(
        self, mock_model
    ):
        scheduler = self._setup(mock_model)
        stop_tokens = _StopSequenceTokenizer.stop_tokens
        responses = [
            self._response(10),
            *(self._response(token) for token in stop_tokens[:-1]),
            self._response(
                stop_tokens[-1],
                finish_reason="stop",
                match_sequence=stop_tokens,
            ),
        ]

        outputs = []
        finished_ids = set()
        for response in responses:
            step_outputs, step_finished_ids = scheduler._process_batch_responses(
                [response]
            )
            outputs.extend(step_outputs)
            finished_ids.update(step_finished_ids)

        assert finished_ids == {"stop-output"}
        assert "".join(output.new_text for output in outputs) == "body\n"
        assert outputs[-1].output_text == "body\n"
        assert outputs[-1].finish_reason == "stop"
        assert outputs[-1].output_token_ids == [10, *stop_tokens[:-1]]

    def test_regular_tokens_are_not_delayed(self, mock_model):
        scheduler = self._setup(mock_model)

        outputs, _ = scheduler._process_batch_responses([self._response(10)])

        assert len(outputs) == 1
        assert outputs[0].new_text == "body\n"

    @pytest.mark.parametrize("finish_reason", [None, "length"])
    @pytest.mark.parametrize(
        "pieces",
        [
            [" START_A", " STOP", "_MARK END_B"],
            [" START_A STOP", "_MARK END_B"],
            [" START_A STOP_MARK END_B"],
            [" START_A ", "S", "T", "O", "P", "_MARK END_B"],
        ],
    )
    def test_contextual_stop_tokens_do_not_leak(
        self, mock_model, pieces, finish_reason
    ):
        scheduler = self._setup(mock_model)
        request = scheduler.running["stop-output"]
        request.sampling_params.stop = ["STOP_MARK"]
        scheduler.tokenizer.pieces = dict(scheduler.tokenizer.pieces)
        scheduler.tokenizer.pieces.update(enumerate(pieces, 100))
        # The standalone stop encoding is [99], unlike these contextual tokens.
        scheduler._build_state_machine(request)
        responses = [self._response(100 + i) for i in range(len(pieces))]
        responses[-1].finish_reason = finish_reason

        outputs, finished = scheduler._process_batch_responses(responses)

        assert finished == {request.request_id}
        assert "".join(output.new_text for output in outputs) == " START_A "
        assert outputs[-1].output_text == " START_A "
        assert outputs[-1].finish_reason == "stop"
        assert sum(output.finished for output in outputs) == 1
        assert not request._stop_output_state.pending

    @pytest.mark.parametrize("finish_reason", ["stop", "length", None])
    def test_contextual_partial_stop_is_preserved(self, mock_model, finish_reason):
        scheduler = self._setup(mock_model)
        request = scheduler.running["stop-output"]
        request.sampling_params.stop = ["STOP_MARK"]
        scheduler.tokenizer.pieces = {**scheduler.tokenizer.pieces, 100: " STOP"}
        scheduler._build_state_machine(request)
        outputs, _ = scheduler._process_batch_responses([self._response(100)])
        assert outputs == []
        token = 2 if finish_reason == "stop" else 88
        outputs, _ = scheduler._process_batch_responses(
            [self._response(token, finish_reason=finish_reason)]
        )
        expected = " STOP" if finish_reason == "stop" else " STOPx"
        assert "".join(output.new_text for output in outputs) == expected
        assert not request._stop_output_state.pending

    @pytest.mark.parametrize("use_parser", [False, True])
    @pytest.mark.parametrize("terminal_reason", ["length", "stop"])
    @pytest.mark.parametrize(
        "pieces, stops, expected",
        [
            (["START_A", " STOP", "_MARK", " END_B"], ["STOP_MARK"], "START_A "),
            (["START_A", " STOP", "_MARK"], ["STOP_MARK"], "START_A "),
            (["START_A STOP_MARK END_B"], ["STOP_MARK"], "START_A "),
            (["잠 START_A", " STOP", "_MARK"], ["STOP_MARK"], "잠 START_A "),
            (["START_A", " <thi"], ["<thi"], "START_A "),
            (["START_A STOP_MARK END_B"], ["END_B", "STOP_MARK"], "START_A "),
            (["<think>reason", " STOP", "_MARK"], ["STOP_MARK"], "<think>reason "),
        ],
    )
    def test_text_stop_with_protocol_parser(
        self,
        mock_model,
        monkeypatch,
        use_parser,
        terminal_reason,
        pieces,
        stops,
        expected,
    ):
        from omlx.patches.deepseek_v41 import output_parser

        scheduler = self._setup(mock_model)
        request = scheduler.running["stop-output"]
        request.sampling_params.stop = stops
        tokenizer = scheduler.tokenizer
        tokenizer.pieces = {**tokenizer.pieces, **dict(enumerate(pieces, 100))}
        scheduler._build_state_machine(request)
        if use_parser:
            monkeypatch.setattr(
                output_parser,
                "create_streaming_detokenizer",
                lambda tokenizer, model_path: _StopSequenceDetokenizer(tokenizer),
            )
            session = output_parser.DeepSeekV41OutputParserSession(tokenizer)
            scheduler._output_parser_sessions[request.request_id] = session
            scheduler._get_output_parser_session = lambda request_id: session
        responses = [self._response(100 + i) for i in range(len(pieces))]
        if terminal_reason == "stop":
            responses.append(self._response(tokenizer.eos_token_id, "stop"))
        else:
            responses[-1].finish_reason = "length"

        outputs, finished = scheduler._process_batch_responses(responses)

        assert finished == {request.request_id}
        assert "".join(output.new_text for output in outputs) == expected
        assert outputs[-1].output_text == expected
        assert outputs[-1].finish_reason == "stop"
        assert sum(output.finished for output in outputs) == 1

    @pytest.mark.parametrize("terminal_reason", ["length", "stop"])
    def test_deepseek_v41_calls_without_outer_close(
        self, mock_model, monkeypatch, terminal_reason
    ):
        from omlx.patches.deepseek_v41 import output_parser

        scheduler = self._setup(mock_model)
        request = scheduler.running["stop-output"]
        request.sampling_params.stop = []
        tokenizer = scheduler.tokenizer
        pieces = [
            "Prose.\n\n",
            '<｜DSML｜ calls>\n<｜DSML｜ invoke name="get">\n',
            '<｜DSML｜ parameter name="city" string="true">Seoul</｜DSML｜ parameter>\n',
            "</｜DSML｜ invoke>\n",
        ]
        tokenizer.pieces = {**tokenizer.pieces, **dict(enumerate(pieces, 100))}
        scheduler._build_state_machine(request)
        monkeypatch.setattr(
            output_parser,
            "create_streaming_detokenizer",
            lambda tokenizer, model_path: _StopSequenceDetokenizer(tokenizer),
        )
        session = output_parser.DeepSeekV41OutputParserSession(tokenizer)
        scheduler._output_parser_sessions[request.request_id] = session
        scheduler._get_output_parser_session = lambda request_id: session
        responses = [self._response(100 + i) for i in range(len(pieces))]
        if terminal_reason == "stop":
            responses.append(self._response(tokenizer.eos_token_id, "stop"))
        else:
            responses[-1].finish_reason = "length"

        outputs, _ = scheduler._process_batch_responses(responses)

        if terminal_reason == "stop":
            assert outputs[-1].finish_reason == "tool_calls"
            assert [call["name"] for call in outputs[-1].tool_calls] == ["get"]
            assert outputs[-1].output_text == "Prose.\n\n"
        else:
            assert outputs[-1].finish_reason == "length"
            assert not outputs[-1].tool_calls
            assert outputs[-1].output_text == "".join(pieces)

    def test_inkling_malformed_call_reports_tool_call_finish(
        self, mock_model, monkeypatch
    ):
        scheduler = self._setup(mock_model)
        request = scheduler.running["stop-output"]
        request.sampling_params.stop = []
        request.tools = [{"type": "function", "function": {"name": "get"}}]
        tokenizer = scheduler.tokenizer
        tokenizer.pieces = {
            **tokenizer.pieces,
            100: "<|message_model|><|content_thinking|>Check the value.<|end_message|>",
            101: "<|message_model|>get<|content_invoke_tool_json|>",
            102: '{"name":"get","args":{"key":"value",}}<|end_message|>',
        }
        scheduler._build_state_machine(request)
        monkeypatch.setattr(
            output_parser_module,
            "create_streaming_detokenizer",
            lambda tokenizer, model_path: _StopSequenceDetokenizer(tokenizer),
        )
        session = output_parser_module.InklingOutputParserSession(tokenizer)
        scheduler._get_output_parser_session = lambda request_id: session
        responses = [self._response(token) for token in (100, 101, 102)]
        responses.append(self._response(tokenizer.eos_token_id, "stop"))

        outputs, _ = scheduler._process_batch_responses(responses)

        assert outputs[-1].finish_reason == "tool_calls"
        assert outputs[-1].tool_calls is None

    @pytest.mark.parametrize(
        ("last_piece", "finish_reason"),
        [
            ('<atem:parameter name="content">x = 1\ny =', "length"),
            ("</atem:invoke><|eot|>", "tool_calls"),
        ],
    )
    def test_muse_glimmer_call_finish_at_max_tokens(
        self, mock_model, monkeypatch, last_piece, finish_reason
    ):
        scheduler = self._setup(mock_model)
        request = scheduler.running["stop-output"]
        request.sampling_params.stop = []
        tokenizer = scheduler.tokenizer
        tokenizer.pieces = {
            **tokenizer.pieces,
            100: ' to=write<|message|><atem:invoke name="write">\n',
            101: '<atem:parameter name="path">a.py</atem:parameter>\n',
            102: last_piece,
        }
        scheduler._build_state_machine(request)
        monkeypatch.setattr(
            muse_glimmer,
            "create_streaming_detokenizer",
            lambda tokenizer, model_path: _StopSequenceDetokenizer(tokenizer),
        )
        session = muse_glimmer.MuseGlimmerOutputParserSession(tokenizer)
        scheduler._get_output_parser_session = lambda request_id: session

        outputs, _ = scheduler._process_batch_responses(
            [
                self._response(100),
                self._response(101),
                self._response(102, finish_reason="length"),
            ]
        )

        assert outputs[-1].finish_reason == finish_reason

    def test_partial_stop_prefix_is_flushed_on_eos(self, mock_model):
        scheduler = self._setup(mock_model)
        responses = [
            self._response(51183),
            self._response(2, finish_reason="stop", match_sequence=(2,)),
        ]

        outputs, _ = scheduler._process_batch_responses(responses)

        assert "".join(output.new_text for output in outputs) == ">>>>"
        assert outputs[-1].output_text == ">>>>"

    def test_diverged_stop_prefix_is_released(self, mock_model):
        scheduler = self._setup(mock_model)
        responses = [self._response(51183), self._response(88)]

        outputs, _ = scheduler._process_batch_responses(responses)

        assert "".join(output.new_text for output in outputs) == ">>>>x"

    def test_split_utf8_text_is_unchanged_without_stop_match(self, mock_model):
        scheduler = self._setup(mock_model)
        tokenizer = scheduler.tokenizer
        scheduler._get_detokenizer = lambda request_id: (
            scheduler._request_detokenizers.setdefault(
                request_id,
                _SplitUTF8StopSequenceDetokenizer(tokenizer),
            )
        )
        responses = [
            self._response(20),
            self._response(21),
            self._response(2, finish_reason="stop", match_sequence=(2,)),
        ]

        outputs, _ = scheduler._process_batch_responses(responses)

        streamed_text = "".join(output.new_text for output in outputs)
        assert streamed_text == "잠"
        assert outputs[-1].output_text == "잠"
        assert "�" not in streamed_text

    def test_split_utf8_before_matched_stop_is_preserved(self, mock_model):
        scheduler = self._setup(mock_model)
        tokenizer = scheduler.tokenizer
        scheduler._get_detokenizer = lambda request_id: (
            scheduler._request_detokenizers.setdefault(
                request_id,
                _SplitUTF8StopSequenceDetokenizer(tokenizer),
            )
        )
        stop_tokens = _StopSequenceTokenizer.stop_tokens
        responses = [
            self._response(20),
            *(self._response(token) for token in stop_tokens[:-1]),
            self._response(
                stop_tokens[-1],
                finish_reason="stop",
                match_sequence=stop_tokens,
            ),
        ]

        outputs = []
        for response in responses:
            step_outputs, _ = scheduler._process_batch_responses([response])
            outputs.extend(step_outputs)

        streamed_text = "".join(output.new_text for output in outputs)
        assert streamed_text == "잠"
        assert outputs[-1].output_text == "잠"
        assert "�" not in streamed_text


class TestStopStringsSkipReasoning:
    """Stop strings skip the leading think block (#3943)."""

    _response = staticmethod(TestStopStringOutputBuffer._response)
    _pieces = {
        100: "Count: 1 2 3 4 5 6 7 8 9",
        101: " 10",
        102: "\n\n",
        103: "The answer is 7",
        104: ".",
        105: " Use ",
        106: " END",
        107: " more",
    }

    def _setup(
        self,
        mock_model,
        stops,
        needs_think_prefix=False,
        stop_skips_reasoning=True,
        tokenizer=None,
        factory=None,
    ):
        tokenizer = tokenizer or _ThinkingStopSequenceTokenizer()
        scheduler = Scheduler(model=mock_model, tokenizer=tokenizer)
        tokenizer = scheduler.tokenizer
        tokenizer.pieces = {**tokenizer.pieces, **self._pieces}
        scheduler._get_detokenizer = lambda request_id: (
            scheduler._request_detokenizers.setdefault(
                request_id,
                _StopSequenceDetokenizer(tokenizer),
            )
        )
        scheduler._output_parser_factory = factory
        request = Request(
            request_id="stop-output",
            prompt="prompt",
            sampling_params=SamplingParams(
                max_tokens=32, stop=stops, stop_skips_reasoning=stop_skips_reasoning
            ),
            prompt_token_ids=[1],
            num_prompt_tokens=1,
            status=RequestStatus.RUNNING,
            batch_uid=99,
        )
        request.needs_think_prefix = needs_think_prefix
        scheduler._build_state_machine(request)
        scheduler.running[request.request_id] = request
        scheduler.requests[request.request_id] = request
        scheduler.uid_to_request_id[99] = request.request_id
        scheduler.request_id_to_uid[request.request_id] = 99
        return scheduler, request

    def _run(self, scheduler, tokens):
        responses = [self._response(token) for token in tokens]
        responses.append(self._response(scheduler.tokenizer.eos_token_id, "stop"))
        outputs, _ = scheduler._process_batch_responses(responses)
        assert outputs[-1].finish_reason == "stop"
        return outputs[-1].output_text, "".join(o.new_text for o in outputs)

    @pytest.mark.parametrize(
        "prompt_opened, tokens, stops, text",
        [
            # Stop only in the reasoning.
            (
                True,
                [100, 101, 201, 102, 103, 104],
                ["10"],
                "Count: 1 2 3 4 5 6 7 8 9 10</think>\n\nThe answer is 7.",
            ),
            # Stop in the reasoning and the answer.
            (
                True,
                [100, 101, 201, 102, 103, 104],
                ["7"],
                "Count: 1 2 3 4 5 6 7 8 9 10</think>\n\nThe answer is ",
            ),
            # Model-opened block.
            (
                False,
                [200, 100, 101, 201, 102, 103, 104],
                ["10"],
                "<think>Count: 1 2 3 4 5 6 7 8 9 10</think>\n\nThe answer is 7.",
            ),
            # Stop right after the block closes.
            (
                True,
                [100, 201, 102, 103, 104],
                ["\n\nThe"],
                "Count: 1 2 3 4 5 6 7 8 9</think>",
            ),
            # Reasoning that never closes.
            (True, [100, 101], ["10"], "Count: 1 2 3 4 5 6 7 8 9 10"),
        ],
    )
    def test_stop_strings_skip_the_leading_think_block(
        self, mock_model, prompt_opened, tokens, stops, text
    ):
        scheduler, _ = self._setup(mock_model, stops, needs_think_prefix=prompt_opened)

        output_text, streamed = self._run(scheduler, tokens)

        assert output_text == text
        assert streamed == ("<think>" if prompt_opened else "") + text

    @pytest.mark.parametrize(
        "prompt_opened, tokens, stops, flagged, text",
        [
            # A think marker in the answer is answer text.
            (
                False,
                [103, 105, 200, 106, 107],
                ["END"],
                True,
                "The answer is 7 Use <think> ",
            ),
            (
                True,
                [100, 201, 102, 105, 200, 106, 107],
                ["END"],
                True,
                "Count: 1 2 3 4 5 6 7 8 9</think>\n\n Use <think> ",
            ),
            # /v1/completions returns reasoning inline and keeps the old match.
            (
                True,
                [100, 101, 201, 102, 103],
                ["10"],
                False,
                "Count: 1 2 3 4 5 6 7 8 9 ",
            ),
        ],
    )
    def test_stop_strings_match_outside_the_leading_think_block(
        self, mock_model, prompt_opened, tokens, stops, flagged, text
    ):
        scheduler, _ = self._setup(
            mock_model,
            stops,
            needs_think_prefix=prompt_opened,
            stop_skips_reasoning=flagged,
        )

        output_text, _ = self._run(scheduler, tokens)

        assert output_text == text

    def test_token_matcher_skips_only_the_leading_think_block(self, mock_model):
        scheduler, request = self._setup(mock_model, [">>>>>>> UPDATED"])
        stop = list(_StopSequenceTokenizer.stop_tokens)
        eos = scheduler.tokenizer.eos_token_id

        def run(automaton, tokens):
            matcher = automaton.matcher()
            return [matcher.advance(token) for token in tokens]

        automaton = scheduler._build_state_machine(request)
        assert not any(run(automaton, [200, *stop]))
        assert run(automaton, [200, 201, *stop])[-1]
        assert run(automaton, [200, eos])[-1]
        # A later think marker does not pause the stop strings.
        assert run(automaton, [10, 200, *stop])[-1]
        assert run(automaton, [200, 201, 200, *stop])[-1]

        # The MTP draft path advances a copy on its own.
        matcher = automaton.matcher()
        draft = copy.copy(matcher)
        draft.advance(200)
        assert [matcher.advance(token) for token in stop][-1]

        request.needs_think_prefix = True
        prompt_opened = scheduler._build_state_machine(request)
        assert not any(run(prompt_opened, stop))
        assert run(prompt_opened, [201, *stop])[-1]

        # A multi-token open marker counts only at the start of the output.
        tracker = scheduler_module._ThinkTracker((7, 8, 9), (5,), False)
        assert [tracker.advance(t) for t in (7, 8, 9, 1, 5)] == [False] * 4 + [True]
        tracker = scheduler_module._ThinkTracker((7, 8, 9), (5,), False)
        for token in (1, 7, 8, 9):
            tracker.advance(token)
        assert not tracker.in_thinking

    @pytest.mark.parametrize(
        "stops, answer", [(["10"], "The answer is 7."), (["7"], "The answer is ")]
    )
    def test_harmony_analysis_channel_is_skipped(
        self, mock_model, monkeypatch, stops, answer
    ):
        encoding = load_harmony_gpt_oss_encoding()

        def ids(text):
            return encoding.encode(text, allowed_special="all")

        analysis = "Count: 1 2 3 4 5 6 7 8 9 10"
        tokens = [
            *ids("<|channel|>analysis<|message|>"),
            *ids(analysis),
            *ids("<|end|><|start|>assistant<|channel|>final<|message|>"),
            *ids("The answer is 7."),
        ]

        text_pieces = {token: encoding.decode([token]) for token in tokens}
        # Header tokens carry no text.
        text_pieces.update(
            dict.fromkeys(ids("<|channel|><|message|><|end|><|start|>"), "")
        )

        class _HarmonyTokenizer(_StopSequenceTokenizer):
            eos_token_id = ids("<|return|>")[0]
            pieces = text_pieces

            def encode(self, text, add_special_tokens=False):
                return ids(text)

        factory = SimpleNamespace(
            kind="harmony",
            stop_token_ids=set(encoding.stop_tokens_for_assistant_actions()),
            thinking_start_text="<|channel|>analysis<|message|>",
            thinking_end_text="<|end|>",
        )
        scheduler, _ = self._setup(
            mock_model, stops, tokenizer=_HarmonyTokenizer(), factory=factory
        )
        monkeypatch.setattr(
            output_parser_module,
            "create_streaming_detokenizer",
            lambda tokenizer, model_path: _StopSequenceDetokenizer(tokenizer),
        )
        session = output_parser_module.HarmonyOutputParserSession(scheduler.tokenizer)
        scheduler._get_output_parser_session = lambda request_id: session

        output_text, streamed = self._run(scheduler, tokens)

        # Non-streaming responses read the reasoning from this prefix.
        assert output_text == f"<think>\n{analysis}\n</think>\n{answer}"
        assert analysis in streamed
        assert streamed.endswith(answer)

    @pytest.mark.parametrize(
        "stops, answer", [(["10"], "The answer is 7."), (["7"], "The answer is ")]
    )
    def test_protocol_parser_reasoning_is_skipped(
        self, mock_model, monkeypatch, stops, answer
    ):
        scheduler, _ = self._setup(
            mock_model, stops, factory=SimpleNamespace(kind="deepseek_v41")
        )
        monkeypatch.setattr(
            dsv41_output_parser,
            "create_streaming_detokenizer",
            lambda tokenizer, model_path: _StopSequenceDetokenizer(tokenizer),
        )
        session = dsv41_output_parser.DeepSeekV41OutputParserSession(
            scheduler.tokenizer
        )
        scheduler._get_output_parser_session = lambda request_id: session

        output_text, _ = self._run(scheduler, [200, 100, 101, 201, 102, 103, 104])

        assert output_text == (
            "<think>Count: 1 2 3 4 5 6 7 8 9 10</think>\n\n" + answer
        )


class TestTurboQuantMLAGuard:
    """Regression tests for #1613: MLA models must not be TurboQuant-converted.

    GLM-4.7-Flash / DeepSeek use Multi-head Latent Attention and read fetched
    cache tensors directly (k_pe.swapaxes(...)), which crashes on TurboQuant's
    quantized NamedTuple states ('TurboQuantMSEState' object has no attribute
    'swapaxes'). _turboquant_eligible() must return False for them so they stay
    fp16.
    """

    def test_mla_model_ineligible_by_config(self, mock_model, mock_tokenizer):
        from mlx_lm.models.cache import KVCache

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._turboquant_kv_bits = 4.0
        # MLA config exposes kv_lora_rank (GLM-4.7-Flash, DeepSeek-V*).
        scheduler.model = SimpleNamespace(args=SimpleNamespace(kv_lora_rank=512))
        scheduler._mla_model = None

        assert scheduler._model_uses_mla() is True
        assert scheduler._turboquant_eligible([KVCache()]) is False

    def test_mla_model_ineligible_by_architecture(self, mock_model, mock_tokenizer):
        from mlx_lm.models.cache import KVCache

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._turboquant_kv_bits = 4.0
        # No kv_lora_rank in config, but an attention submodule with the MLA
        # down-projection / latent layernorm.
        attn = SimpleNamespace(
            kv_a_proj_with_mqa=object(),
            kv_a_layernorm=object(),
            kv_lora_rank=512,
        )
        scheduler.model = SimpleNamespace(
            args=SimpleNamespace(), modules=lambda: [attn]
        )
        scheduler._mla_model = None

        assert scheduler._model_uses_mla() is True
        assert scheduler._turboquant_eligible([KVCache()]) is False

    def test_standard_model_still_eligible(self, mock_model, mock_tokenizer):
        from mlx_lm.models.cache import KVCache

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._turboquant_kv_bits = 4.0
        # Standard MHA/GQA model: no kv_lora_rank, no MLA submodules.
        scheduler.model = SimpleNamespace(
            args=SimpleNamespace(num_hidden_layers=4), modules=lambda: []
        )
        scheduler._mla_model = None

        assert scheduler._model_uses_mla() is False
        assert scheduler._turboquant_eligible([KVCache()]) is True

    def test_mla_model_ineligible_nested_text_config(self, mock_model, mock_tokenizer):
        # VLM MLA (e.g. kimi_vl): kv_lora_rank is nested under text_config, not
        # on the top-level args.
        from mlx_lm.models.cache import KVCache

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._turboquant_kv_bits = 4.0
        scheduler.model = SimpleNamespace(
            args=SimpleNamespace(text_config=SimpleNamespace(kv_lora_rank=512))
        )
        scheduler._mla_model = None

        assert scheduler._model_uses_mla() is True
        assert scheduler._turboquant_eligible([KVCache()]) is False

    def test_mla_vlm_adapter_delegates_to_language_model(
        self, mock_model, mock_tokenizer
    ):
        # VLMModelAdapter exposes _language_model; its args surface kv_lora_rank.
        from mlx_lm.models.cache import KVCache

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._turboquant_kv_bits = 4.0
        lm = SimpleNamespace(args=SimpleNamespace(kv_lora_rank=512))
        scheduler.model = SimpleNamespace(args=SimpleNamespace(), _language_model=lm)
        scheduler._mla_model = None

        assert scheduler._model_uses_mla() is True
        assert scheduler._turboquant_eligible([KVCache()]) is False

    def test_mla_detection_is_memoized(self, mock_model, mock_tokenizer):
        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        calls = {"n": 0}

        def _modules():
            calls["n"] += 1
            return []

        scheduler.model = SimpleNamespace(args=SimpleNamespace(), modules=_modules)
        scheduler._mla_model = None

        assert scheduler._model_uses_mla() is False
        assert scheduler._model_uses_mla() is False
        assert calls["n"] == 1  # walked once, then cached


class TestTurboQuantAttentionSinkGuard:
    """Attention-sink models must not use TQ kernels that drop sink logits."""

    def test_attention_sink_model_ineligible_by_module_mapping(
        self, mock_model, mock_tokenizer
    ):
        from mlx_lm.models.cache import KVCache

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._turboquant_kv_bits = 4.0
        scheduler.model = SimpleNamespace(
            args=SimpleNamespace(),
            modules=lambda: [{"sinks": mx.zeros((8,))}],
        )
        scheduler._mla_model = None
        scheduler._attention_sink_model = None

        assert scheduler._model_uses_attention_sinks() is True
        assert scheduler._turboquant_eligible([KVCache()]) is False

    def test_attention_sink_model_ineligible_by_module_attribute(
        self, mock_model, mock_tokenizer
    ):
        from mlx_lm.models.cache import KVCache

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._turboquant_kv_bits = 4.0
        attn = SimpleNamespace(sinks=mx.zeros((8,)))
        scheduler.model = SimpleNamespace(
            args=SimpleNamespace(), modules=lambda: [attn]
        )
        scheduler._mla_model = None
        scheduler._attention_sink_model = None

        assert scheduler._model_uses_attention_sinks() is True
        assert scheduler._turboquant_eligible([KVCache()]) is False

    def test_standard_model_without_sinks_still_eligible(
        self, mock_model, mock_tokenizer
    ):
        from mlx_lm.models.cache import KVCache

        scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
        scheduler._turboquant_kv_bits = 4.0
        scheduler.model = SimpleNamespace(
            args=SimpleNamespace(model_type="llama"), modules=lambda: []
        )
        scheduler._mla_model = None
        scheduler._attention_sink_model = None

        assert scheduler._model_uses_attention_sinks() is False
        assert scheduler._turboquant_eligible([KVCache()]) is True


class TestSchedulerModelIdDerivation:
    """Regression tests for PR #2178: the scheduler must use
    config.model_name directly as model_id for tracker lookups, rather than
    os.path.basename(config.model_name).  HF cache snapshot hashes must not
    leak into prefill progress tracking."""

    def test_prompt_progress_uses_model_name_not_basename(
        self, mock_model, mock_tokenizer
    ):
        """_on_prompt_progress passes config.model_name to the tracker, not
        os.path.basename(config.model_name)."""
        from omlx.prefill_progress import get_prefill_tracker

        config = SchedulerConfig(
            model_name="Jundot--Qwen3.6-35B-oQ4",
            model_path="/cache/models--Jundot--Qwen3.6-35B-oQ4/snapshots/def456",
        )
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=config,
        )
        tracker = get_prefill_tracker()
        tracker.clear()

        # _on_prompt_progress looks up request_id via uid_to_request_id
        scheduler.uid_to_request_id[0] = "test-req"
        scheduler._on_prompt_progress([(0, 50, 200)])

        progress = tracker.get_model_progress("Jundot--Qwen3.6-35B-oQ4")
        assert len(progress) == 1
        progress_none = tracker.get_model_progress("def456")
        assert len(progress_none) == 0
        tracker.clear()

    def test_prompt_progress_records_prompt_and_cached_tokens(
        self, mock_model, mock_tokenizer
    ):
        """Tracker counts cover the uncached suffix; the stream's
        prompt_progress needs the full prompt, cache size and start time."""
        from omlx.prefill_progress import get_prefill_tracker

        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(model_name="model"),
        )
        tracker = get_prefill_tracker()
        tracker.clear()

        scheduler.uid_to_request_id[0] = "test-req"
        scheduler.requests["test-req"] = SimpleNamespace(
            num_prompt_tokens=48000, cached_tokens=30000, prefill_started_at=12.5
        )
        scheduler._on_prompt_progress([(0, 2048, 18000)])

        entry = tracker.get("test-req")
        assert entry["processed"] == 2048
        assert entry["prompt_tokens"] == 48000
        assert entry["cached_tokens"] == 30000
        assert entry["prefill_started_at"] == 12.5
        tracker.clear()


class TestSupportsSkipLmHead:
    """Regression coverage for Scheduler._supports_skip_lm_head.

    Chunked prefill discards every chunk's logits, so patched DeepSeek-V4
    models accept ``skip_lm_head=True`` to skip the full-vocabulary
    projection. Unknown models must keep stock behavior.
    """

    def _scheduler_with_model(self, model):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.model = model
        return scheduler

    def test_detects_support(self):
        class PatchedModel:
            def __call__(self, inputs, cache=None, skip_lm_head=False):
                return None

        scheduler = self._scheduler_with_model(PatchedModel())
        assert scheduler._supports_skip_lm_head() is True
        # Result is cached on the instance.
        assert scheduler._skip_lm_head_supported is True

    @pytest.mark.parametrize(
        "model_type, expected",
        [("deepseek_v41", True), ("qwen4_exp", True), ("qwen3_vl", False)],
    )
    def test_vlm_capability_controls_prefill_skip_and_log(
        self, model_type, expected, caplog
    ):
        adapter = VLMModelAdapter(
            SimpleNamespace(
                config=SimpleNamespace(model_type=model_type),
                language_model=SimpleNamespace(),
            )
        )
        scheduler = self._scheduler_with_model(adapter)
        with caplog.at_level("INFO", logger="omlx.scheduler"):
            assert scheduler._supports_skip_lm_head() is expected
            assert scheduler._supports_skip_lm_head() is expected
        assert caplog.text.count("Prefill lm_head skip enabled") == int(expected)

    def test_rejects_stock_model(self):
        class StockModel:
            def __call__(self, inputs, cache=None):
                return None

        scheduler = self._scheduler_with_model(StockModel())
        assert scheduler._supports_skip_lm_head() is False
        assert scheduler._skip_lm_head_supported is False

    def test_rejects_missing_call(self):
        class NoCall:
            pass

        scheduler = self._scheduler_with_model(NoCall())
        assert scheduler._supports_skip_lm_head() is False


class TestFailAllRequestsSnapshotCleanup:
    """fail_all_requests must release boundary snapshots and block refs.

    Regression tests for the failure-path leak (#3226): every engine-loop
    error used to strand the failed requests' boundary snapshot sets (live
    mx.arrays in the in-memory fallback, orphaned dirs on SSD) and their
    paged-cache reservations until process exit.
    """

    def _scheduler(self, mock_model, mock_tokenizer):
        config = SchedulerConfig(paged_cache_block_size=4)
        return Scheduler(
            model=mock_model, tokenizer=mock_tokenizer, config=config
        )

    def test_fail_all_requests_drops_boundary_snapshots(
        self, mock_model, mock_tokenizer
    ):
        scheduler = self._scheduler(mock_model, mock_tokenizer)
        request = Request(
            request_id="req-fail",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        scheduler.running["req-fail"] = request
        scheduler.requests["req-fail"] = request
        scheduler._boundary_cache_snapshots["req-fail"] = {4: [MagicMock()]}
        store = MagicMock()
        scheduler._boundary_snapshot_store = store

        with patch.object(
            scheduler, "_release_paged_cache_for_request"
        ) as release:
            failed = scheduler.fail_all_requests()

        assert failed == ["req-fail"]
        assert "req-fail" not in scheduler._boundary_cache_snapshots
        store.cleanup_request.assert_called_once_with("req-fail")
        release.assert_called_once_with("req-fail")

    def test_fail_all_requests_keeps_inflight_store_snapshots(
        self, mock_model, mock_tokenizer
    ):
        scheduler = self._scheduler(mock_model, mock_tokenizer)
        request = Request(
            request_id="req-storing",
            prompt="hello",
            sampling_params=SamplingParams(),
        )
        scheduler.requests["req-storing"] = request
        scheduler._inflight_store_futures["req-storing"] = MagicMock()
        scheduler._boundary_cache_snapshots["req-storing"] = {4: None}
        store = MagicMock()
        scheduler._boundary_snapshot_store = store

        failed = scheduler.fail_all_requests()

        assert "req-storing" not in failed
        assert "req-storing" in scheduler._boundary_cache_snapshots
        store.cleanup_request.assert_not_called()

    def test_drop_helper_tolerates_store_errors(
        self, mock_model, mock_tokenizer
    ):
        scheduler = self._scheduler(mock_model, mock_tokenizer)
        scheduler._boundary_cache_snapshots["req-x"] = {4: None}
        store = MagicMock()
        store.cleanup_request.side_effect = OSError("disk gone")
        scheduler._boundary_snapshot_store = store

        scheduler._drop_boundary_snapshots_for_request("req-x")

        assert "req-x" not in scheduler._boundary_cache_snapshots


class TestPeriodicClearThresholdCap:
    """The periodic-clear byte gate must stay reachable on big machines."""

    def test_threshold_capped_at_16gib(self, mock_model, mock_tokenizer):
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(),
        )
        scheduler._memory_limit_bytes = 438 * 1024**3  # 512GB-class soft limit
        assert scheduler._periodic_clear_threshold_bytes() == 16 * 1024**3

    def test_threshold_small_limits_unchanged(self, mock_model, mock_tokenizer):
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=SchedulerConfig(),
        )
        scheduler._memory_limit_bytes = 24 * 1024**3
        assert scheduler._periodic_clear_threshold_bytes() == 8 * 1024**3
        scheduler._memory_limit_bytes = 0
        assert scheduler._periodic_clear_threshold_bytes() == 2 * 1024**3


class TestHybridDecodeKvEvalDefault:
    """ArraysCache hybrids get periodic decode KV materialization by default.

    Regression test for the Metal resource-count exhaustion (#3226): the
    lazily rebound recurrent state of ArraysCache hybrid models (GLM-5.3,
    Qwen3.5-Next, ...) pins one buffer chain per decode step unless it is
    periodically materialized; the interval used to default on only for
    MiniMax by name.
    """

    class _ArraysCacheStub:
        pass

    def _model_with_cache(self, cache_objs):
        model = MagicMock()
        model.make_cache = MagicMock(return_value=cache_objs)
        model.config = SimpleNamespace(model_type="test")
        return model

    def test_arrays_cache_model_defaults_to_256(self, mock_tokenizer):
        stub = type("ArraysCache", (), {})()
        model = self._model_with_cache([stub])
        scheduler = Scheduler(
            model=model, tokenizer=mock_tokenizer, config=SchedulerConfig()
        )
        assert scheduler._decode_eval_kv_cache_interval == 256

    def test_pooling_cache_model_defaults_to_256(self, mock_tokenizer):
        stub = type("PoolingCache", (), {})()
        model = self._model_with_cache([stub])
        scheduler = Scheduler(
            model=model, tokenizer=mock_tokenizer, config=SchedulerConfig()
        )
        assert scheduler._decode_eval_kv_cache_interval == 256

    def test_plain_kv_model_defaults_to_0(self, mock_tokenizer):
        stub = type("KVCache", (), {})()
        model = self._model_with_cache([stub])
        scheduler = Scheduler(
            model=model, tokenizer=mock_tokenizer, config=SchedulerConfig()
        )
        assert scheduler._decode_eval_kv_cache_interval == 0

    def test_no_make_cache_defaults_to_0(self, mock_model, mock_tokenizer):
        scheduler = Scheduler(
            model=mock_model, tokenizer=mock_tokenizer, config=SchedulerConfig()
        )
        assert scheduler._decode_eval_kv_cache_interval == 0


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_unsupported_cache_skips_boundary_storage(mock_model, mock_tokenizer, phase):
    from mlx_lm.models.cache import KVCache

    class UnknownKVCache(KVCache):
        pass

    mock_model.make_cache = lambda: [UnknownKVCache()]
    scheduler = Scheduler(
        mock_model, mock_tokenizer, SchedulerConfig(paged_cache_block_size=4)
    )
    scheduler.block_aware_cache = MagicMock()
    scheduler._boundary_snapshot_store = MagicMock()
    request = Request("unsupported", [1, 2, 3, 4], SamplingParams())
    scheduler.add_request(request)
    with (
        patch.object(scheduler, "_extract_boundary_snapshot") as extract,
        patch.object(scheduler, "_prefill_snapshot_value") as materialize,
    ):
        if phase == "prefill":
            scheduler._on_prefill_boundary_snapshot(
                request.request_id, mock_model.make_cache(), 4
            )
        else:
            scheduler._maybe_capture_boundary_snapshot(request, 0)
    extract.assert_not_called()
    materialize.assert_not_called()
    assert not scheduler._boundary_snapshot_store.mock_calls
    assert request.request_id not in scheduler._boundary_cache_snapshots


def test_mock_cache_has_no_implicit_reconstruction_support(mock_model, mock_tokenizer):
    scheduler = Scheduler(mock_model, mock_tokenizer)
    assert not scheduler._cache_layer_is_reconstructible(MagicMock())


def _fake_batch(n, max_tokens=None):
    """A minimal GenerationBatch stand-in for _emit_ragged_responses."""
    max_tokens = max_tokens or [1000] * n

    class _Batch:
        # ``_emit_ragged_responses`` builds ``type(gen_batch).Response(...)``.
        Response = SimpleNamespace

        def __init__(self):
            self.uids = list(range(n))
            self.tokens = [[] for _ in range(n)]
            self._num_tokens = [0] * n
            self.max_tokens = list(max_tokens)
            # matcher that never triggers a stop sequence
            self._matchers = [
                SimpleNamespace(advance=lambda token: False) for _ in range(n)
            ]
            self.filtered = None

        def extract_cache(self, idx):
            return f"cache-{idx}"

        def filter(self, keep):
            self.filtered = list(keep)

    return _Batch()


class TestEmitRagged:
    def test_each_row_emits_its_full_ragged_run(self):
        # Row 0 commits 3 tokens, row 1 commits 1 — different lengths (ragged).
        batch = _fake_batch(2)
        state = SimpleNamespace(states={})  # states absent -> stat bump skipped
        per_row = {
            0: [(101, None, "draft"), (102, None, "draft"), (103, None, "verify")],
            1: [(201, None, "verify")],
        }
        responses = bg._emit_ragged_responses(batch, state, per_row)

        # 3 + 1 = 4 Response objects, in order, all with finish_reason None
        assert len(responses) == 4
        assert [r.token for r in responses] == [101, 102, 103, 201]
        assert all(r.finish_reason is None for r in responses)
        # tokens appended to the right rows, counters advanced
        assert batch.tokens[0] == [101, 102, 103]
        assert batch.tokens[1] == [201]
        assert batch._num_tokens == [3, 1]
        # no row finished -> batch not filtered
        assert batch.filtered is None

    def test_length_finish_truncates_row_midrun(self):
        # Row 0 is allowed only 2 tokens but commits 3 -> stops at the 2nd (length)
        # and is filtered out; row 1 keeps going.
        batch = _fake_batch(2, max_tokens=[2, 1000])
        state = SimpleNamespace(states={})
        per_row = {
            0: [(101, None, "draft"), (102, None, "verify"), (103, None, "draft")],
            1: [(201, None, "verify")],
        }
        responses = bg._emit_ragged_responses(batch, state, per_row)

        # row 0 emits only 2 (the 3rd is never reached), row 1 emits 1 -> 3 total
        row0 = [r for r in responses if r.uid == 0]
        assert [r.token for r in row0] == [101, 102]
        assert row0[-1].finish_reason == "length"
        assert row0[-1].prompt_cache == "cache-0"  # finish path extracts cache
        assert batch.tokens[0] == [101, 102]
        # finished row 0 filtered out, kept = [row 1 index]
        assert batch.filtered == [1]


def test_scheduler_ignores_remaining_responses_after_string_stop():

    scheduler = TestStopStringOutputBuffer()._setup(MagicMock())
    request = scheduler.running["stop-output"]
    request.sampling_params.stop = ["body"]
    batch = _fake_batch(2)
    batch.uids = [99, 100]
    responses = bg._emit_ragged_responses(
        batch,
        SimpleNamespace(states={}),
        {
            99: [(10, None, "draft"), (88, None, "bonus")],
            100: [(88, None, "verify")],
        },
    )
    outputs, finished = scheduler._process_batch_responses(responses)
    assert finished == {"stop-output"}
    assert request.output_token_ids == [10]
    assert all(o.finished for o in outputs)


def test_vlm_chunked_cache_keeps_serial_scheduler_contract():
    from mlx_vlm.models.cache import ChunkedKVCache

    cache = ChunkedKVCache(chunk_size=8)
    keys = mx.ones((1, 1, 3, 4))
    cache.update_and_fetch(keys, keys)
    merged = scheduler_module._patched_merge_caches([[cache]])
    assert merged[0] is cache
    cache.filter([0])
    assert cache.extract(0) is cache
    with pytest.raises(NotImplementedError, match="batch_size > 1"):
        cache.merge([cache, cache])
    cache.filter([])
    assert cache.empty() and cache.offset == 0 and cache.start_position == 0


@pytest.mark.parametrize(
    "cached, truncated, expected", [(2, False, 0), (8, False, 8), (8, True, 0)]
)
def test_image_prefix_cache_requires_complete_image_span(
    mock_model, mock_tokenizer, cached, truncated, expected
):
    from omlx.cache.paged_cache import BlockTable

    mock_model.minimum_prefill_prefix = lambda tokens: 6
    scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
    scheduler.block_aware_cache = MagicMock()
    scheduler.paged_cache_manager = MagicMock()
    scheduler._model_has_unreconstructible_cache = lambda: False
    table = BlockTable(request_id="image-prefix", block_ids=[1], num_tokens=cached)
    scheduler.block_aware_cache.fetch_cache.return_value = (table, [])

    def reconstruct(*args, **kwargs):
        if truncated:
            table.num_tokens = 2
        return [KVCache()]

    scheduler.block_aware_cache.reconstruct_cache.side_effect = reconstruct
    request = Request(
        request_id="image-prefix",
        prompt=list(range(10)),
        sampling_params=SamplingParams(),
    )
    scheduler.add_request(request)
    scheduler._prepare_prefix_cache_for_request(request)
    assert request.cached_tokens == expected
    assert request.remaining_tokens == request.prompt_token_ids[expected:]
    if not expected:
        scheduler.paged_cache_manager.delete_block_table.assert_called_once_with(
            request.request_id
        )


def test_external_prefill_keeps_image_prefix_atomic(mock_model, mock_tokenizer):
    from mlx_vlm.models.cache import RotatingKVCache

    mock_model.minimum_prefill_prefix = lambda tokens: 6
    scheduler = Scheduler(
        model=mock_model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(prefill_step_size=2, paged_cache_block_size=4),
    )
    scheduler.block_aware_cache = MagicMock()
    scheduler._emit_prefill_boundary_snapshot = MagicMock()
    cache = [RotatingKVCache(max_size=16)]
    request = Request(
        request_id="atomic-image",
        prompt=list(range(13)),
        sampling_params=SamplingParams(),
    )
    request.prompt_token_ids = list(range(13))
    request.num_prompt_tokens = 13
    request.benchmark_trace = True
    scheduler._do_external_prefill(
        request,
        request.prompt_token_ids,
        cache,
        vlm_embeds=(mx.zeros((1, 13, 8)), {}, 0),
    )
    assert request.benchmark_prefill_chunks == [8, 2, 2]
    assert [
        c.args[2] for c in scheduler._emit_prefill_boundary_snapshot.call_args_list
    ] == [8, 12]


def test_external_prefill_keeps_full_chunks_without_snapshots(
    mock_model, mock_tokenizer
):
    """Layouts the prefix cache never stores are not cut at block boundaries."""
    from mlx_vlm.models.cache import RotatingKVCache

    scheduler = Scheduler(
        model=mock_model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(prefill_step_size=8, paged_cache_block_size=4),
    )
    scheduler.block_aware_cache = MagicMock()
    scheduler._model_has_unreconstructible_cache = lambda: True
    request = Request(
        request_id="no-snapshots",
        prompt=list(range(13)),
        sampling_params=SamplingParams(),
    )
    request.prompt_token_ids = list(range(13))
    request.num_prompt_tokens = 13
    request.benchmark_trace = True
    scheduler._do_external_prefill(
        request,
        request.prompt_token_ids,
        [RotatingKVCache(max_size=16)],
        vlm_embeds=(mx.zeros((1, 13, 8)), {}, 0),
    )
    assert request.benchmark_prefill_chunks == [8, 4]


@pytest.mark.parametrize("on_ssd", [True, False])
def test_first_image_boundary_reached_during_decode(mock_model, mock_tokenizer, on_ssd):
    from mlx_vlm.models.cache import CacheList, PoolingCache, RotatingKVCache

    from omlx.patches.deepseek_v4 import apply_deepseek_v4_patch

    apply_deepseek_v4_patch()
    mock_model.minimum_prefill_prefix = lambda tokens: 6
    scheduler = Scheduler(mock_model, mock_tokenizer, SchedulerConfig(paged_cache_block_size=4))
    scheduler.block_aware_cache = MagicMock()
    scheduler._boundary_snapshot_required = True
    scheduler._model_has_unreconstructible_cache = lambda: False
    request = Request(request_id="decode-image", prompt=list(range(7)), sampling_params=SamplingParams())
    request.prompt_token_ids = list(range(7))
    request.num_prompt_tokens = 7
    request.output_token_ids = [2]
    rotating = RotatingKVCache(max_size=4)
    rotating.update_and_fetch(mx.ones((1, 1, 8, 8)), mx.ones((1, 1, 8, 8)))
    pool = PoolingCache(4)
    pool.state = (None, None, mx.ones((1, 2, 8)))
    scheduler._extract_boundary_snapshot = MagicMock(return_value=[CacheList(rotating, pool)])
    if on_ssd:
        scheduler._boundary_snapshot_store = MagicMock()
        scheduler._boundary_snapshot_store.save.return_value = True
    scheduler._maybe_capture_boundary_snapshot(request, 0)
    if on_ssd:
        assert scheduler._boundary_snapshot_store.save.call_args.kwargs["block_size"] == 8
    else:
        _, layers = scheduler._boundary_cache_snapshots[request.request_id][8]
        assert layers[0]["pooling_delta_ranges"]["1"] == [0, 2]
        assert layers[0]["state"][1][2].shape[1] == 2


def test_token_bytes_follow_the_detokenizer_vocab():
    class Vocab:
        def __init__(self, tokens):
            self.tokens = tokens

        def __len__(self):
            return len(self.tokens)

        def convert_ids_to_tokens(self, ids):
            return [self.tokens[i] for i in ids]

    # U+0120 and U+00EC are the byte-level BPE spellings of 0x20 and 0xEC.
    for detokenizer in (
        SPMStreamingDetokenizer(Vocab(["\u2581hi", "<0xEC>"])),
        BPEStreamingDetokenizer(Vocab(["\u0120hi", "\u00ec"])),
    ):
        assert scheduler_module._token_bytes(detokenizer, None, 0) == b" hi"
        assert scheduler_module._token_bytes(detokenizer, None, 1) == b"\xec"


def _cache_arrays(layers):
    return [x for c in layers for x in c.state if isinstance(x, mx.array)]


class _FilterBatch:
    def __init__(self, layers, rows):
        self.prompt_cache = layers
        self.uids = list(range(rows))

    def filter(self, keep):
        self.uids = [self.uids[i] for i in keep]
        for c in self.prompt_cache:
            c.filter(keep)


def test_batch_filter_rebuilds_one_layer_at_a_time(monkeypatch):
    monkeypatch.setattr(scheduler_module, "_JOINT_EVAL_BYTES", 0)
    layers = [BatchKVCache([0] * 3) for _ in range(3)]
    for c in layers:
        k = mx.zeros((3, 1, 4, 8))
        c.update_and_fetch(k, k)
    batch = _FilterBatch(layers, 3)
    seen = []
    monkeypatch.setattr(
        scheduler_module, "_original_generation_batch_filter", _FilterBatch.filter
    )
    monkeypatch.setattr(
        scheduler_module,
        "_eval_cache_layer",
        lambda *_: seen.append([c.keys.shape[0] for c in layers]),
    )
    scheduler_module._patched_generation_batch_filter(batch, [1, 2])
    assert seen[:3] == [[2, 3, 3], [2, 2, 3], [2, 2, 2]]
    assert batch.uids == [1, 2]


def test_joining_small_layers_does_not_wait_for_them(monkeypatch):
    def layers(rows):
        caches = [BatchKVCache([0] * rows) for _ in range(6)]
        for c in caches:
            k = mx.ones((rows, 1, 4, 8))
            c.update_and_fetch(k, k)
        return caches

    evaluate, calls = mx.eval, []
    monkeypatch.setattr(mx, "eval", lambda *a: calls.append(a) or evaluate(*a))
    joined = scheduler_module._patched_extend_cache(layers(2), layers(1))
    assert not calls
    assert [c.keys.shape[0] for c in joined] == [3] * 6


def test_finished_row_copy_lets_the_old_batch_free():
    batch = []
    for _ in range(4):
        c = BatchKVCache([0] * 3)
        k = mx.random.normal((3, 8, 2048, 128)).astype(mx.bfloat16)
        c.update_and_fetch(k, k)
        batch.append(c)
    mx.eval(_cache_arrays(batch))
    gc.collect()
    gc.disable()
    try:
        row = [c.extract(1) for c in batch]
        want = [mx.array(x) for x in _cache_arrays(row)]
        mx.eval(want)
        detached = scheduler_module._detach_finished_row(row)
        assert all(
            mx.array_equal(a, b) for a, b in zip(_cache_arrays(detached), want)
        )
        mx.synchronize()
        before = mx.get_active_memory()
        del batch
        mx.synchronize()
        assert before - mx.get_active_memory() >= 2 * sum(x.nbytes for x in want)
    finally:
        gc.enable()


def _state_arrays(cache):
    return [getattr(s, f) for s in cache.state for f in s._fields]


def test_finished_quantized_row_copy_can_still_be_stored(mock_model, mock_tokenizer):
    rows = []
    for length in (300, 260):
        c = Affine8KVCache(bits=8.0)
        k = mx.random.normal((1, 4, length, 256)).astype(mx.bfloat16)
        c.update_and_fetch(k, k)
        rows.append(c)
    row = BatchAffine8KVCache.merge(rows).extract(1)
    want = [mx.array(x) for x in _state_arrays(row)]
    mx.eval(want)

    detached = scheduler_module._detach_finished_row([row])
    assert type(detached[0].keys) is type(rows[1].keys)
    assert all(mx.array_equal(a, b) for a, b in zip(_state_arrays(detached[0]), want))

    scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
    extracted, _ = scheduler._extract_cache_states(detached)
    assert len(extracted) == 1


class _AdapterMarkerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Identity()

    def adapter_switch(self):
        one = mx.ones((1, 1))
        pairs = {"tone": (one, one), "style": (one, 3 * one)}
        return AdapterSwitch(self, list(pairs), [(self, "projection", pairs)], [])

    def make_cache(self):
        return [KVCache()]

    def __call__(self, inputs, cache, **kwargs):
        rows, length = inputs.shape
        marker = self.projection(mx.ones((rows, length, 1)))
        kv = mx.broadcast_to(marker[:, None, :, :], (rows, 1, length, 4))
        keys, _ = cache[0].update_and_fetch(kv, kv)
        markers = keys[:, 0, :, 0]
        current = markers[:, -1:]
        matches = markers == current
        if isinstance(cache[0], BatchKVCache):
            padding = mx.arange(markers.shape[1]) < cache[0].left_padding[:, None]
            matches = matches | padding
        token = mx.where(mx.all(matches, axis=1, keepdims=True), current + 10, 13)
        logits = mx.where(mx.arange(64) == token[:, :, None], 100.0, -100.0)
        return mx.broadcast_to(logits, (rows, length, 64))


class TestSchedulerAdapterGrouping:
    @pytest.fixture
    def make_scheduler(self, mock_tokenizer):
        schedulers = []

        def make(**config):
            model = _AdapterMarkerModel()
            scheduler = Scheduler(model, mock_tokenizer, SchedulerConfig(**config))
            scheduler._lora_switch = model.adapter_switch()
            schedulers.append(scheduler)
            return scheduler

        yield make
        for scheduler in schedulers:
            scheduler.shutdown()

    @staticmethod
    def _enqueue(scheduler, request_id, adapter, prompt=(4,) * 19, max_tokens=2):
        request = Request(
            request_id,
            list(prompt),
            SamplingParams(max_tokens=max_tokens, temperature=0),
            adapter=adapter,
        )
        scheduler.add_request(request)
        return request

    @staticmethod
    def _drain(scheduler):
        for _ in range(32):
            assert not any(output.error for output in scheduler.step().outputs)
            for future in list(scheduler._inflight_store_futures.values()):
                future.result(timeout=5)
            if not scheduler.has_requests():
                return
        pytest.fail("scheduler did not drain")

    def test_waiting_queue_never_mixes_adapters(self, make_scheduler):
        scheduler = make_scheduler()
        for rid, adapter in [("a", "tone"), ("b", "tone"), ("c", None), ("d", "tone")]:
            self._enqueue(scheduler, rid, adapter)
        scheduled, _ = scheduler._schedule_waiting()
        assert [r.request_id for r in scheduled] == ["a", "b"]
        assert [r.request_id for r in scheduler.waiting] == ["c", "d"]
        assert scheduler.model.projection(mx.ones((1, 1))).item() == 2

    def test_unloaded_adapter_only_rejects_its_own_request(self, make_scheduler):
        scheduler = make_scheduler()
        self._enqueue(scheduler, "stale", "removed")
        valid = self._enqueue(scheduler, "valid", "tone")
        errors = [out for out in scheduler.step().outputs if out.error]
        assert [(out.request_id, out.finished) for out in errors] == [("stale", True)]
        self._drain(scheduler)
        assert valid.output_token_ids == [12, 12]

    def test_adapter_request_cannot_restore_a_base_prefix(
        self, make_scheduler, tmp_path
    ):
        scheduler = make_scheduler(
            model_name="marker",
            paged_ssd_cache_dir=str(tmp_path),
            paged_cache_block_size=8,
            paged_ssd_cache_max_size=16 << 20,
        )
        scheduler.refresh_ssd_layer_signature()
        for round_ in range(2):
            base = self._enqueue(scheduler, f"base{round_}", None)
            adapted = self._enqueue(scheduler, f"adapted{round_}", "tone")
            self._drain(scheduler)
            assert scheduler.paged_ssd_cache_manager.wait_for_pending_writes(5)
            assert base.output_token_ids == [11, 11]
            assert adapted.output_token_ids == [12, 12]
            assert (base.cached_tokens, adapted.cached_tokens) == (16 * round_,) * 2

    def test_numerics_variant_blocks_survive_engine_reload(
        self, make_scheduler, tmp_path
    ):
        config = dict(
            model_name="marker",
            paged_ssd_cache_dir=str(tmp_path),
            paged_cache_block_size=8,
            paged_ssd_cache_max_size=16 << 20,
        )

        def reload(revision):
            scheduler = make_scheduler(**config)
            object.__setattr__(
                scheduler.model.projection, "_omlx_lora_signature", revision
            )
            scheduler.refresh_ssd_layer_signature()
            return scheduler

        for index, revision in enumerate(("first", "second")):
            scheduler = reload(revision)
            request = self._enqueue(scheduler, f"fill-{index}", None)
            self._drain(scheduler)
            assert scheduler.paged_ssd_cache_manager.wait_for_pending_writes(5)
            assert request.cached_tokens == 0
            scheduler.shutdown()

        for revision in ("first", "second"):
            scheduler = reload(revision)
            request = self._enqueue(scheduler, f"reuse-{revision}", None)
            self._drain(scheduler)
            assert request.cached_tokens == 16
            scheduler.shutdown()

    def test_replaced_weights_do_not_reuse_ssd_blocks(self, make_scheduler, tmp_path):
        model_path = tmp_path / "model"
        model_path.mkdir()
        weights = model_path / "model.safetensors"
        (model_path / "consolidated.safetensors").symlink_to(tmp_path / "deleted")

        def cached_tokens(request_id):
            scheduler = make_scheduler(
                model_name="marker",
                model_path=str(model_path),
                paged_ssd_cache_dir=str(tmp_path / "ssd"),
                paged_cache_block_size=8,
                paged_ssd_cache_max_size=16 << 20,
            )
            scheduler.refresh_ssd_layer_signature()
            request = self._enqueue(scheduler, request_id, None)
            self._drain(scheduler)
            assert scheduler.paged_ssd_cache_manager.wait_for_pending_writes(5)
            scheduler.shutdown()
            return request.cached_tokens

        weights.write_bytes(b"old")
        assert cached_tokens("fill") == 0
        assert cached_tokens("same-files") == 16
        weights.write_bytes(b"replaced")
        assert cached_tokens("replaced") == 0
        assert cached_tokens("replaced-again") == 16

    def test_deferred_prefix_keeps_its_place_across_adapters(
        self, make_scheduler, tmp_path
    ):
        scheduler = make_scheduler(
            model_name="marker",
            chunked_prefill=True,
            prefill_step_size=256,
            paged_ssd_cache_dir=str(tmp_path),
            paged_cache_block_size=256,
            hot_cache_only=True,
            hot_cache_max_size=8 << 20,
        )
        scheduler.refresh_ssd_layer_signature()
        shared = [4] * 1024
        producer = self._enqueue(scheduler, "producer", "tone", shared + [5], 12)
        scheduler.step()
        waiter = self._enqueue(scheduler, "waiter", "tone", shared + [6])
        other = self._enqueue(scheduler, "other", "style")
        later = self._enqueue(scheduler, "later", "tone")
        scheduler.step()
        assert list(scheduler.waiting) == [waiter, other, later]

        self._drain(scheduler)
        assert producer.prefix_published_tokens == waiter.cached_tokens == 1024
        assert waiter.output_token_ids == later.output_token_ids == [12, 12]
        assert other.output_token_ids == [14, 14]
