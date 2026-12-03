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
from omlx.engine.transformers_engine import pytorch_version
from omlx.scheduler import Scheduler

try:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
except ImportError:
    torch = None

pytestmark = pytest.mark.skipif(pytorch_version() is None, reason="needs PyTorch")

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
_LINEAR = dict(
    _ATTENTION,
    linear_num_key_heads=2,
    linear_num_value_heads=2,
    linear_key_head_dim=8,
    linear_value_head_dim=8,
    linear_conv_kernel_dim=4,
)
_MLA = dict(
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
)
TINY_MODELS = {
    "qwen3_5_text": dict(_LINEAR, full_attention_interval=2),
    "gemma3_text": dict(
        _ATTENTION,
        sliding_window=12,
        layer_types=["sliding_attention", "full_attention"] * 2,
    ),
    "deepseek_v3": _MLA,
    "lfm2": dict(_ATTENTION, layer_types=["conv", "full_attention"] * 2),
    "glm_moe_dsa": dict(
        _MLA,
        num_hidden_layers=4,
        index_topk=8,
        index_head_dim=16,
        index_n_heads=2,
        indexer_types=["full", "shared"] * 2,
    ),
    "qwen4_exp_text": dict(
        _LINEAR,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=2,
        hc_lowrank=8,
        ple_layer_ids=[1],
        ple_embed_dim=16,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=1,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=1,
        layer_types=["linear_attention", "indexed_attention"] * 2,
        eos_token_id=1,
    ),
    "zamba2": dict(
        _ATTENTION,
        mamba_d_state=8,
        mamba_headdim=8,
        n_mamba_heads=8,
        layers_block_type=["mamba", "hybrid"] * 2,
    ),
    "inkling2_text": dict(
        _ATTENTION,
        unpadded_vocab_size=128,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=16,
        sliding_window_size=8,
        moe_intermediate_size=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        layer_types=["hybrid_sliding", "hybrid"] * 2,
    ),
    "minimax_m3_vl_text": dict(
        _ATTENTION,
        num_local_experts=2,
        num_experts_per_tok=1,
        dense_intermediate_size=64,
        shared_intermediate_size=32,
        rotary_dim=8,
        index_n_heads=2,
        index_head_dim=16,
        index_block_size=4,
        index_topk_blocks=2,
        layer_types=["minimax_m3_sparse", "full_attention"] * 2,
    ),
    "minimax": dict(
        _ATTENTION,
        num_local_experts=2,
        num_experts_per_tok=1,
        num_hidden_layers=3,
        block_size=8,
        layer_types=["linear_attention", "full_attention", "linear_attention"],
    ),
}


def _tiny_model(model_type, **overrides):
    torch.manual_seed(0)
    config = AutoConfig.for_model(model_type, initializer_range=1.0, **overrides)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            if not parameter.any():
                parameter.normal_()
    return model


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

    live = layout.new_cache()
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
            "zamba",
            dict(
                _ATTENTION,
                num_key_value_heads=2,
                attention_hidden_size=64,
                attention_head_dim=32,
                n_mamba_heads=2,
                mamba_d_state=4,
                layers_block_type=["mamba", "hybrid"] * 2,
            ),
            "Mamba1",
        ),
    ],
)
def test_unsupported_layouts_are_refused(model_type, overrides, reason):
    model = _tiny_model(model_type, **overrides)

    with pytest.raises(UnsupportedCacheLayoutError, match=reason):
        describe_cache_layout(model)
