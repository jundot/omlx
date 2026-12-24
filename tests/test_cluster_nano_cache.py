# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

from omlx.cluster.prefill_guard import RankPrefillGuard, rank_monitor
from omlx.exceptions import PrefillMemoryExceededError
from omlx.patches.mistral_large5.pipeline import Model


class _Stage:
    dtype = mx.float16
    config = NS(
        num_hidden_layers=40,
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=256,
    )
    _omlx_stage_cache_bytes = Model._omlx_stage_cache_bytes

    def __init__(self):
        gdp = NS(
            num_v_heads=24,
            head_k_dim=128,
            head_v_dim=64,
            conv_kernel_size=4,
            conv_dim=16896,
        )
        mqa = NS(k_size=256, v_size=256, indexer=NS(head_dim=128))
        self.layers = [
            NS(is_linear_attention=True, self_attn=gdp) for _ in range(16)
        ] + [NS(is_linear_attention=False, self_attn=mqa) for _ in range(4)]

    def make_cache(self):
        return [ArraysCache(size=2) for _ in range(16)] + [
            CacheList(KVCache(), KVCache()) for _ in range(4)
        ]


def test_nano_stage_counts_indexer_keys_and_fixed_state_once():
    model = _Stage()
    assert model._omlx_stage_cache_bytes(2) == (5120, 14_204_928)
    monitor = rank_monitor(model, layer_count=20)
    assert monitor.estimate_prompt_kv_bytes(65536) == 320 * 1024**2
    assert monitor.estimate_resident_kv_bytes(65536) == 349_749_248


@pytest.mark.parametrize("layers, tp", [(19, 1), (20, 2)])
def test_nano_mismatched_stage_or_tensor_split_keeps_generic_estimate(layers, tp):
    monitor = rank_monitor(_Stage(), layer_count=layers, tensor_parallel_size=tp)
    assert monitor.estimate_resident_kv_bytes(65536) == 512 * 1024**2


def test_nano_guard_still_rejects_a_prompt_over_budget():
    monitor = rank_monitor(_Stage(), layer_count=20)
    peak = int(monitor.estimate_prefill_peak_bytes(65536, 128))
    guard = RankPrefillGuard(monitor, ceiling_bytes=2**30, prefill_step_size=128)
    guard.check(65536, current_usage_bytes=2**30 - peak)
    with pytest.raises(PrefillMemoryExceededError):
        guard.check(65536, current_usage_bytes=2**30 - peak + 1)
