# SPDX-License-Identifier: Apache-2.0
"""Tests for chunked QSA pooled indexer scoring and long-context prefill chunk capping."""

from __future__ import annotations

from unittest.mock import MagicMock

import mlx.core as mx

from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch
from omlx.scheduler import Scheduler, SchedulerConfig
from test_mlx_vlm_qwen4_exp_compat import _tiny_config


def test_pooled_selection_mask_chunked_matches_unchunked_exact(monkeypatch):
    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpQSAIndexer

    cfg = _tiny_config()
    indexer = Qwen4ExpQSAIndexer(cfg.text_config, rotary_emb=None)
    mx.random.seed(42)

    for past_len, seq_len in [(0, 29), (32, 23), (64, 37)]:
        key_len = past_len + seq_len
        blocks = key_len // indexer.compress_ratio
        query = mx.random.normal((1, indexer.n_heads, seq_len, indexer.head_dim)).astype(
            mx.float16
        )
        pooled_keys = mx.random.normal((1, blocks, indexer.head_dim)).astype(mx.float16)

        monkeypatch.setattr(indexer, "_POOLED_SCORE_MAX_ELEMENTS", 10**9, raising=False)
        expected = indexer._pooled_selection_mask(query, pooled_keys, past_len, key_len)

        monkeypatch.setattr(indexer, "_POOLED_SCORE_MAX_ELEMENTS", 64, raising=False)
        actual = indexer._pooled_selection_mask(query, pooled_keys, past_len, key_len)

        mx.eval(expected, actual)
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert bool(mx.array_equal(actual, expected))


def test_long_context_qsa_prefill_cap():
    sched = Scheduler.__new__(Scheduler)
    sched.config = SchedulerConfig(prefill_step_size=2048)
    sched._glm_dsa_adaptive_prefill = None
    sched._minimax_m3_adaptive_prefill = None
    sched._qwen35_ane_pipeline = None
    sched._qwen35_prefill_floor = 0
    sched._qwen4_wide_prefill_step = 0
    sched._qwen4_wide_first_chunk = False
    sched._contended_prefill_cap = lambda: 0

    monitor = MagicMock()
    monitor.is_qwen4_gathered_prefill_profile.return_value = True
    sched.memory_monitor = monitor

    assert sched._prefill_step_size_for_progress(0, 10000, kv_len=0) == 2048
    assert sched._prefill_step_size_for_progress(0, 10000, kv_len=127_999) == 2048
    assert sched._prefill_step_size_for_progress(0, 10000, kv_len=128_000) == 1024
    assert sched._prefill_step_size_for_progress(0, 10000, kv_len=399_999) == 1024
    assert sched._prefill_step_size_for_progress(0, 10000, kv_len=400_000) == 512
    assert sched._prefill_step_size_for_progress(0, 10000, kv_len=800_000) == 512

    monitor.is_qwen4_gathered_prefill_profile.return_value = False
    assert sched._prefill_step_size_for_progress(0, 10000, kv_len=600_000) == 2048
