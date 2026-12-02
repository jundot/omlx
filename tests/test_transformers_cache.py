# SPDX-License-Identifier: Apache-2.0
import pytest

from omlx.cache.paged_cache import PagedCacheManager
from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
from omlx.cache.prefix_cache import BlockAwarePrefixCache
from omlx.cache.transformers_cache import (
    UnsupportedCacheLayoutError,
    describe_cache_layout,
    export_cache_states,
    import_cache_states,
    numerics_revision,
    restored_to_host,
    states_to_mlx,
    verify_cache_round_trip,
)
from omlx.scheduler import Scheduler

try:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache
except ImportError:
    torch = None

pytestmark = pytest.mark.skipif(torch is None, reason="torch is not installed")

BLOCK = 8
TOKENS = 40
CHUNKS = [
    chunk
    for start in range(0, TOKENS, BLOCK)
    for chunk in ((start, start + 1), (start + 1, start + BLOCK))
]
_ATTENTION = dict(
    vocab_size=128,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=4,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=16,
)
TINY_MODELS = {
    "qwen3_5_text": dict(
        _ATTENTION,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        full_attention_interval=2,
    ),
    "gemma3_text": dict(
        _ATTENTION,
        sliding_window=12,
        layer_types=["sliding_attention", "full_attention"] * 2,
    ),
    "deepseek_v3": dict(
        _ATTENTION,
        num_hidden_layers=2,
        num_key_value_heads=2,
        head_dim=8,
        moe_intermediate_size=16,
        kv_lora_rank=16,
        q_lora_rank=16,
        qk_rope_head_dim=8,
        qk_nope_head_dim=8,
        v_head_dim=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        first_k_dense_replace=1,
    ),
    "lfm2": dict(_ATTENTION, layer_types=["conv", "full_attention"] * 2),
}


def _tiny_model(model_type, **overrides):
    torch.manual_seed(0)
    config = AutoConfig.for_model(model_type, initializer_range=1.0, **overrides)
    return AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).eval()


def _prefill(model, cache, ids, chunk):
    with torch.inference_mode():
        output = model(
            input_ids=ids[:, chunk[0] : chunk[1]],
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
        )
    return output.logits[:, -1]


def _prefix_cache(path, model, layout):
    ssd = PagedSSDCacheManager(
        cache_dir=path,
        max_size_bytes=64 * 1024**2,
        expected_model_name="tiny:transformers",
        expected_num_layers=len(layout.layer_cache_types),
        expected_block_size=BLOCK,
    )
    ssd.set_expected_layer_signature(
        layout.layer_cache_types, numerics=numerics_revision(model)
    )
    paged = PagedCacheManager(
        block_size=BLOCK,
        max_blocks=64,
        model_name="tiny:transformers",
        initial_blocks=64,
    )
    paged.set_paged_ssd_cache_manager(ssd)
    return BlockAwarePrefixCache(layout, paged, ssd), ssd


@pytest.mark.parametrize("model_type", list(TINY_MODELS))
def test_ssd_restore_resumes_prefill_bit_exact(tmp_path, model_type):
    model = _tiny_model(model_type, **TINY_MODELS[model_type])
    layout = describe_cache_layout(model)
    ids = torch.randint(128, (1, TOKENS), generator=torch.Generator().manual_seed(1))
    tokens = ids[0].tolist()

    live = DynamicCache(config=model.config)
    logits = {}
    snapshots = {}
    for chunk in CHUNKS:
        logits[chunk] = _prefill(model, live, ids, chunk)
        if chunk[1] % BLOCK == 0:
            snapshot = export_cache_states(live, layout, chunk[1], include_kv=False)
            snapshots[chunk[1]] = states_to_mlx(snapshot)
    stored = TOKENS - BLOCK
    full = states_to_mlx(export_cache_states(live, layout, TOKENS))
    prefix_cache, ssd = _prefix_cache(tmp_path, model, layout)
    table = prefix_cache.store_cache(
        "store",
        tokens[:stored],
        Scheduler._merge_boundary_with_full_cache(snapshots[stored], full),
        boundary_snapshots={tc: s for tc, s in snapshots.items() if tc < stored},
    )
    assert table is not None and table.num_tokens == stored
    ssd.close()

    prefix_cache, ssd = _prefix_cache(tmp_path, model, layout)
    for hit in (2 * BLOCK, stored):
        table, _ = prefix_cache.fetch_cache(f"hit-{hit}", tokens[: hit + 1])
        restored = restored_to_host(prefix_cache.reconstruct_cache(table))
        assert table.num_tokens == hit
        resumed = import_cache_states(model, layout, restored, hit)
        for chunk in CHUNKS[CHUNKS.index((hit, hit + 1)) :]:
            assert torch.equal(_prefill(model, resumed, ids, chunk), logits[chunk])
    ssd.close()


@pytest.mark.parametrize("model_type", list(TINY_MODELS))
def test_canary_passes_supported_layouts(model_type):
    model = _tiny_model(model_type, **TINY_MODELS[model_type])
    layout = describe_cache_layout(model)

    assert verify_cache_round_trip(model, layout, on_mlx_thread=lambda fn: fn()) is None


def test_canary_reports_a_lost_state():
    model = _tiny_model("qwen3_5_text", **TINY_MODELS["qwen3_5_text"])
    layout = describe_cache_layout(model)

    def drop_recurrent_state(fn):
        restored = fn()
        restored[0][1].zero_()
        return restored

    mismatch = verify_cache_round_trip(
        model, layout, on_mlx_thread=drop_recurrent_state
    )

    assert mismatch is not None and mismatch.startswith("logits after resuming")


@pytest.mark.parametrize(
    ("model_type", "overrides", "reason"),
    [
        (
            "mamba",
            dict(vocab_size=128, hidden_size=32, num_hidden_layers=2, state_size=4),
            "Mamba1",
        ),
        (
            "minimax",
            dict(
                _ATTENTION,
                num_hidden_layers=2,
                num_local_experts=2,
                num_experts_per_tok=1,
                layer_types=["linear_attention", "full_attention"],
            ),
            "unsupported cache class MiniMaxCache",
        ),
        (
            "falcon_h1",
            dict(
                _ATTENTION,
                num_hidden_layers=2,
                mamba_d_state=8,
                mamba_n_heads=4,
                mamba_d_head=8,
                mamba_d_ssm=32,
            ),
            "unsupported cache layer LinearAttentionAndFullAttentionLayer",
        ),
    ],
)
def test_unsupported_layouts_are_refused(model_type, overrides, reason):
    model = _tiny_model(model_type, **overrides)

    with pytest.raises(UnsupportedCacheLayoutError, match=reason):
        describe_cache_layout(model)
