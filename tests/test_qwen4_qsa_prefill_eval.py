# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA prefill must materialize the pooled index bank each chunk (#6659).

The last QSA layer's output is never evaluated during prefill. Without
evaluating ``_pooled_index_keys`` alongside the cache state, its lazy
slice-assign chain pins one raw index buffer per chunk until prefill ends.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import mlx.core as mx
import pytest

import omlx.scheduler as scheduler_module
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
from omlx.request import Request, SamplingParams
from omlx.scheduler import (
    Scheduler,
    SchedulerConfig,
    _prefill_eval_arrays,
    _PrefillChunkPlan,
    _PrefillState,
)


def _qwen4_attention(total: int):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models import qwen4_exp
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpAttention

    config = qwen4_exp.TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=3,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=16,
        moe_intermediate_size=16,
        rms_norm_eps=1e-6,
        vocab_size=64,
        num_key_value_heads=1,
        max_position_embeddings=max(total + 16, 4096),
        hc_count=2,
        hc_lowrank=8,
        head_dim=128,
        layer_types=["linear_attention", "full_attention"],
        ple_layer_ids=[1],
        ple_embed_dim=32,
        ple_conv_kernel_size=3,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=4,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        eos_token_id=1,
        rope_parameters={
            "rope_type": "default",
            "mrope_section": [11, 11, 10],
            "rope_theta": 10_000,
            "partial_rotary_factor": 0.25,
        },
    )
    attention = Qwen4ExpAttention(config)
    mx.eval(attention.parameters())
    return attention, config


def _real_qsa_cache():
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    return QSAKVCache()


def test_prefill_eval_arrays_appends_the_pooled_index_bank():
    cache = _real_qsa_cache()
    cache.update_indexer(
        mx.ones((1, 2048, 128), dtype=mx.bfloat16),
        mx.arange(2048, dtype=mx.int32)[None],
    )
    cache.pooled_indexer_keys(
        4,
        lambda x: x,
        lambda x, positions: x,
        cache_tag=cache,
    )
    bank = cache._pooled_index_keys
    assert bank is not None

    arrays = _prefill_eval_arrays([cache])
    assert len(arrays) == 2
    assert arrays[1] is bank

    plain = SimpleNamespace(state=(mx.zeros((1,)),))
    assert _prefill_eval_arrays([plain]) == [plain.state]


@pytest.mark.parametrize("total", [65536, 131072])
def test_qwen4_qsa_prefill_floor_stays_flat_at_two_lengths(total):
    chunk = 2048
    attention, config = _qwen4_attention(total)
    cache = _real_qsa_cache()
    cache.reserve_index_capacity(total)
    hidden = mx.random.normal((1, chunk, config.hidden_size)).astype(mx.bfloat16)
    mx.eval(hidden)
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    floor = None
    peak_floor = None
    try:
        for index in range(total // chunk):
            output = attention(hidden, mask="causal", cache=cache)
            del output
            mx.eval(_prefill_eval_arrays([cache]))
            if index == 0:
                cache.reserve_prefill_capacity(total)
                mx.eval(cache.keys, cache.values)
            active = mx.get_active_memory()
            if index >= 1:
                assert cache._pooled_index_keys is not None
                if floor is None:
                    floor = active
                else:
                    grown = active - floor
                    assert grown <= 8 * 1024 * 1024, (
                        f"QSA prefill floor grew {grown / 2**20:.1f} MiB "
                        f"at {total} tokens (chunk {index + 1})"
                    )
                peak_floor = mx.get_peak_memory()
        assert floor is not None
        assert peak_floor - floor <= 16 * 1024 * 1024, (
            f"QSA prefill peak exceeded floor by "
            f"{(peak_floor - floor) / 2**20:.1f} MiB at {total} tokens"
        )
        assert mx.get_active_memory() - base > 0
    finally:
        del cache, attention
        mx.clear_cache()


def test_qwen4_qsa_prefill_eval_preserves_chunk_outputs_exactly():
    total, chunk = 16384, 2048
    attention, config = _qwen4_attention(total)
    fixed = _real_qsa_cache()
    control = _real_qsa_cache()
    for cache in (fixed, control):
        cache.reserve_index_capacity(total)
    mx.random.seed(123)
    hidden_chunks = [
        mx.random.normal((1, chunk, config.hidden_size)).astype(mx.bfloat16)
        for _ in range(total // chunk)
    ]
    for index, hidden in enumerate(hidden_chunks):
        fixed_out = attention(hidden, mask="causal", cache=fixed)
        control_out = attention(hidden, mask="causal", cache=control)
        mx.eval(
            fixed_out,
            control_out,
            _prefill_eval_arrays([fixed]),
            control.state,
        )
        assert mx.array_equal(fixed_out, control_out).item()
        if index == 0:
            for cache in (fixed, control):
                cache.reserve_prefill_capacity(total)
                mx.eval(cache.keys, cache.values)
    for fixed_state, control_state in zip(fixed.state, control.state):
        assert mx.array_equal(fixed_state, control_state).item()
    assert fixed._pooled_index_keys is not None
    mx.eval(fixed._pooled_index_keys, control._pooled_index_keys)
    assert mx.array_equal(fixed._pooled_index_keys, control._pooled_index_keys).item()


class _BankCache:
    """Minimal cache stand-in carrying a QSA-like pooled index bank."""

    def __init__(self):
        self.state = (mx.zeros((1, 1, 1, 1), dtype=mx.float32),)
        self._pooled_index_keys = mx.zeros((1, 4, 128), dtype=mx.bfloat16)
        self.keys = None
        self.values = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        return keys, values


class _PrefillModel:
    def __init__(self):
        self.layers = [SimpleNamespace()]
        self.args = SimpleNamespace(num_hidden_layers=1)

    def __call__(self, inputs, cache=None, **kwargs):
        return mx.zeros((1, inputs.shape[1], 8))

    def make_cache(self):
        return [_BankCache()]


def _minimal_scheduler():
    model = _PrefillModel()
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    scheduler = Scheduler(
        model=model,
        tokenizer=tokenizer,
        config=SchedulerConfig(
            prefill_step_size=4,
            chunked_prefill=True,
            paged_cache_block_size=0,
        ),
    )
    scheduler.batch_generator = SimpleNamespace(insert=lambda *a, **kw: [7])
    scheduler._memory_limit_bytes = 0
    scheduler._memory_hard_limit_bytes = 0
    scheduler._current_sampler_params = ()
    return scheduler, model


def _prefill_state(cache, tokens, request):
    return _PrefillState(
        request=request,
        cache=cache,
        tokens_remaining=mx.array([list(tokens)], dtype=mx.int32),
        last_token=[0],
        tokens_processed=0,
        base_size=0,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=0,
        total_length=len(tokens) + 1,
        sampler=SimpleNamespace(),
        sm=SimpleNamespace(),
        per_row_lps=[],
    )


def _request(tokens):
    request = Request(
        request_id="qsa-6659",
        prompt=list(tokens),
        sampling_params=SamplingParams(max_tokens=4),
    )
    request.prompt_token_ids = list(tokens)
    request.num_prompt_tokens = len(tokens)
    request.remaining_tokens = list(tokens)
    return request


def test_scheduler_prefill_loops_materialize_the_pooled_index_bank(monkeypatch):
    scheduler, model = _minimal_scheduler()
    calls = []
    original = scheduler_module._prefill_eval_arrays

    def recording(caches):
        caches = list(caches)
        calls.append(caches)
        return original(caches)

    monkeypatch.setattr(scheduler_module, "_prefill_eval_arrays", recording)

    # External prefill loop.
    cache = _BankCache()
    request = _request(range(5))
    scheduler._do_external_prefill(request, list(range(5)), [cache])
    assert any(cache in batch for batch in calls)
    assert cache._pooled_index_keys in original([cache])

    # Chunked prefill loop.
    calls.clear()
    cache = _BankCache()
    state = _prefill_state([cache], range(3), _request(range(3)))
    scheduler._forward_prefill_chunk(
        _PrefillChunkPlan(
            state=state,
            tokens=3,
            requested_step=3,
            gathered_core=False,
            qwen4_accounting=False,
            throttled=False,
            started=0.0,
        )
    )
    assert calls == [[cache]]

    # Packed prefill loop.
    calls.clear()
    cache = _BankCache()
    state = _prefill_state([cache], range(3), _request(range(3)))
    monkeypatch.setattr(scheduler_module, "run_packed_prefill", lambda *a, **kw: None)
    scheduler._forward_packed_prefill(
        [
            _PrefillChunkPlan(
                state=state,
                tokens=3,
                requested_step=3,
                gathered_core=False,
                qwen4_accounting=False,
                throttled=False,
                started=0.0,
            )
        ]
    )
    assert calls == [[cache]]

    # Helper chunk loop (both evals).
    calls.clear()
    cache = _BankCache()
    request = _request(range(3))
    state = _prefill_state([cache], range(3), request)
    part = SimpleNamespace(
        index=0,
        layers=0,
        start=0,
        size=3,
        seconds=0.01,
        boundary={},
        state=None,
    )

    class _Adapter:
        def language_model(self, model):
            return model

        def prefetch(self, *args, **kwargs):
            pass

        def run_rest(self, *args, **kwargs):
            return {}

        def apply_state(self, *args, **kwargs):
            pass

        def finish_chunk(self, *args, **kwargs):
            pass

    session = SimpleNamespace(adapter=_Adapter(), observe=lambda *a, **kw: None)
    state.helper = SimpleNamespace(
        session=session,
        layers=0,
        chunk=part,
        capture=None,
        next_size=lambda: 0,
    )
    chunk = mx.zeros((1, 3), dtype=mx.int32)
    scheduler._forward_helper_chunk(state, chunk, model, {})
    assert len(calls) == 2
    assert calls[0] == [cache] and calls[1] == [cache]
