# SPDX-License-Identifier: Apache-2.0
"""Validation and prefix-chain tests for serialized Qwen4 QSA pooled states."""

import mlx.core as mx
import pytest

from omlx.cache.type_handlers import Qwen4QSAKVCacheHandler


def _state(length: int, *, batch: int = 1, value: float = 0.0):
    return {
        "states": (
            mx.full((batch, 1, length, 4), value, dtype=mx.float32),
            mx.full((batch, 1, length, 4), value, dtype=mx.float32),
            mx.full((batch, length // 4, 8), value, dtype=mx.float32),
        )
    }


def test_incompatible_batch_shape_is_rejected():
    handler = Qwen4QSAKVCacheHandler()
    bad = (
        mx.zeros((2, 1, 8, 4)),
        mx.zeros((1, 1, 8, 4)),
        mx.zeros((2, 2, 8)),
    )
    with pytest.raises(ValueError, match="mismatch"):
        handler.concatenate_states([{"states": bad}])


def test_partial_auxiliary_state_is_rejected():
    handler = Qwen4QSAKVCacheHandler()
    bad = (mx.zeros((1, 1, 8, 4)), mx.zeros((1, 1, 8, 4)), None)
    with pytest.raises(ValueError, match="pooled_index_keys"):
        handler.concatenate_states([{"states": bad}])


def test_empty_cache_block_is_rejected_in_non_empty_prefix():
    handler = Qwen4QSAKVCacheHandler()
    with pytest.raises(ValueError, match="empty cache blocks"):
        handler.concatenate_states([_state(8), {"states": (None, None, None)}])


def test_state_info_lists_every_qsa_state_element():
    handler = Qwen4QSAKVCacheHandler()
    info = handler.get_state_info()
    assert info.state_keys == ("keys", "values", "pooled_index_keys")


def test_fourteen_block_topology_reconstructs_exact_prefix():
    handler = Qwen4QSAKVCacheHandler()
    segments = [_state(16, value=float(i)) for i in range(14)]
    merged = handler.concatenate_states(segments)
    restored = handler.reconstruct_cache(merged)
    mx.eval(restored.state)
    assert restored.offset == 14 * 16
    assert restored.pooled_index_keys.shape == (1, 14 * 4, 8)
    assert restored.indexer_aligned_with(14 * 16)
