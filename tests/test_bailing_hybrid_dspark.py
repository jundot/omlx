# SPDX-License-Identifier: Apache-2.0

import importlib
import json
from types import SimpleNamespace

import mlx.core as mx
import pytest

from omlx.patches.bailing_hybrid import apply_bailing_hybrid_patch, dspark
from omlx.patches.bailing_moe_v3_vl import ling_dspark_shapes


def _bundle(tmp_path):
    text = dict(
        model_type="bailing_hybrid",
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=72,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        n_group=1,
        topk_group=1,
        first_k_dense_replace=0,
        layer_group_size=8,
        group_norm_size=1,
        vocab_size=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=4096,
        routed_scaling_factor=2.5,
        head_dim=8,
        kv_lora_rank=16,
        qk_rope_head_dim=8,
        qk_nope_head_dim=8,
        v_head_dim=8,
        q_lora_rank=16,
        gated_attention_proj_granularity_type="head_wise",
        router_dtype="fp32",
    )
    return text, _draft_weights(tmp_path, text)


def _draft_weights(tmp_path, text):
    draft = dict(
        architectures=["LingV3ForCausalLMDSparkMLA"],
        attention_type="mla",
        num_target_layers=72,
        target_layer_ids=[55, 63, 71],
        num_hidden_layers=3,
        first_k_dense_replace=0,
        layer_group_size=1,
        num_nextn_predict_layers=0,
        block_size=5,
        mask_token_id=63,
        markov_rank=8,
        markov_head_type="vanilla",
        confidence_head_with_markov=True,
        confidence_head_pre_norm=True,
        swa_window_size=2048,
        quantization_config=None,
        num_experts=2,
        num_experts_per_tok=2,
    )
    config = dict(
        dspark_bundle_format="namespaced_safetensors",
        dspark_bundle_version=1,
        text_config=text,
        dspark_config=draft,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    args = SimpleNamespace(**{**text, **draft})
    weights = {
        name: (mx.random.normal(shape) * 0.05).astype(
            mx.float32 if name.endswith("expert_bias") else mx.bfloat16
        )
        for name, shape in ling_dspark_shapes(args, draft["markov_rank"]).items()
    }
    filename = "draft_model.safetensors"
    index = {
        "metadata": {"total_size": sum(w.nbytes for w in weights.values())},
        "weight_map": dict.fromkeys(weights, filename),
    }
    (tmp_path / f"{filename}.index.json").write_text(json.dumps(index))
    return weights


def _fixture(tmp_path):
    text, weights = _bundle(tmp_path)
    apply_bailing_hybrid_patch()
    bailing = importlib.import_module("mlx_lm.models.bailing_hybrid")
    target = bailing.Model(bailing.ModelArgs.from_dict(text))
    target.set_dtype(mx.bfloat16)
    return target, weights


def test_native_block_and_markov(tmp_path):
    target, weights = _fixture(tmp_path)
    mx.save_safetensors(str(tmp_path / "draft_model.safetensors"), weights)
    draft = dspark.load_drafter(tmp_path, target)
    rows = mx.random.normal((1, 7, 96)).astype(mx.bfloat16)
    anchor = mx.array([[2]], dtype=mx.uint32)
    cache = draft.make_cache()
    logits, hidden = draft.forward(rows, anchor, cache, draft_length=2)
    full, block = draft.forward(rows, anchor, draft.make_cache(), draft_length=5)
    assert logits.shape == (1, 2, 64)
    assert hidden.shape == block.shape == (1, 5, 32)
    assert mx.array_equal(logits, full[:, :2])
    assert mx.array_equal(full, target.lm_head(block))
    assert [c.offset for c in cache] == [7, 7, 7]
    assert all(c.keys.shape[2] == 7 for c in cache)

    previous = anchor.reshape(1)
    bias, _ = draft.markov(previous)
    assert bias.shape == (1, 64)
    w1 = weights["dspark.markov_head.markov_w1.weight"]
    w2 = weights["dspark.markov_head.markov_w2.weight"]
    assert mx.array_equal(bias, (w1[anchor] @ w2.T)[:, 0])


def test_committed_window_is_request_local(tmp_path):
    target, weights = _fixture(tmp_path)
    mx.save_safetensors(str(tmp_path / "draft_model.safetensors"), weights)
    draft = dspark.load_drafter(tmp_path, target)
    rows = mx.random.normal((1, 2052, 96)).astype(mx.bfloat16)
    first, other = draft.make_cache(), draft.make_cache()
    draft.append_context(rows[:, :-2], first, start_offset=17)
    assert all(c.keys is None and c.offset == 0 for c in other)
    assert all(c.keys.shape[2] == 2048 and c.offset == 2067 for c in first)
    draft.append_context(rows[:, 2:-2], other, start_offset=19)
    assert all(mx.array_equal(a.keys, b.keys) for a, b in zip(first, other))
    with pytest.raises(ValueError, match="contiguous"):
        draft.append_context(rows[:, -2:], first, start_offset=2066)
    anchor = mx.array([[3]])
    actual, _ = draft.forward(rows[:, -2:], anchor, first, draft_length=5)
    assert all(c.offset == 2067 for c in other)
    expected, _ = draft.forward(rows[:, -2:], anchor, other, draft_length=5)
    for a, b in zip(first, other):
        assert a.offset == b.offset == 2069
        assert a.keys.shape == (1, 1, 2048, 24)
        assert mx.array_equal(a.keys, b.keys)
    assert mx.array_equal(actual, expected)


def test_rejects_wrong_expert_precision(tmp_path):
    target, weights = _fixture(tmp_path)
    key = "dspark.layers.2.mlp.experts.1.down_proj.weight"
    weights[key] = weights[key].astype(mx.float16)
    mx.save_safetensors(str(tmp_path / "draft_model.safetensors"), weights)
    with pytest.raises(ValueError, match=key):
        dspark.load_drafter(tmp_path, target)


def test_draft_override_cannot_hide_incompatible_target_gate(tmp_path):
    target, weights = _fixture(tmp_path)
    mx.save_safetensors(str(tmp_path / "draft_model.safetensors"), weights)
    path = tmp_path / "config.json"
    bundle = json.loads(path.read_text())
    gate = "gated_attention_proj_granularity_type"
    bundle["text_config"][gate] = "element_wise"
    bundle["dspark_config"][gate] = "head_wise"
    path.write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match="head_wise"):
        dspark.load_drafter(tmp_path, target)
