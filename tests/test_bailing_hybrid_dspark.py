# SPDX-License-Identifier: Apache-2.0

import importlib
import json

import mlx.core as mx

from omlx.patches.bailing_hybrid import apply_bailing_hybrid_patch, dspark


def _bundle(tmp_path):
    text = dict(
        model_type="bailing_hybrid",
        hidden_size=64,
        intermediate_size=64,
        moe_intermediate_size=64,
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


def _draft_shapes(c):
    h, v, q, k = c["hidden_size"], c["vocab_size"], c["q_lora_rank"], c["kv_lora_rank"]
    n, rank, wide = c["num_attention_heads"], c["markov_rank"], c["moe_intermediate_size"]
    nope, rope, value = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
    layer = {
        "input_layernorm.weight": (h,),
        "post_attention_layernorm.weight": (h,),
        "attention.q_a_proj.weight": (q, h),
        "attention.q_a_layernorm.weight": (q,),
        "attention.q_b_proj.weight": (n * (nope + rope), q),
        "attention.kv_a_proj_with_mqa.weight": (k + rope, h),
        "attention.kv_a_layernorm.weight": (k,),
        "attention.kv_b_proj.weight": (n * (nope + value), k),
        "attention.g_proj.weight": (n, h),
        "attention.dense.weight": (h, n * value),
        "mlp.gate.weight": (c["num_experts"], h),
        "mlp.gate.expert_bias": (c["num_experts"],),
    }
    experts = [f"experts.{i}" for i in range(c["num_experts"])]
    for path in (*experts, "shared_experts"):
        layer[f"mlp.{path}.gate_proj.weight"] = (wide, h)
        layer[f"mlp.{path}.up_proj.weight"] = (wide, h)
        layer[f"mlp.{path}.down_proj.weight"] = (h, wide)
    shapes = {
        "target_proj.weight": (h, 3 * h),
        "target_norm.weight": (h,),
        "final_layernorm.weight": (h,),
        "markov_head.markov_w1.weight": (v, rank),
        "markov_head.markov_w2.weight": (v, rank),
        "confidence_head.proj.weight": (1, h + rank),
        "confidence_head.proj.bias": (1,),
    }
    for i in range(c["num_hidden_layers"]):
        shapes.update({f"layers.{i}.{name}": shape for name, shape in layer.items()})
    return shapes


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
        moe_intermediate_size=64,
    )
    config = dict(
        dspark_bundle_format="namespaced_safetensors",
        dspark_bundle_version=1,
        text_config=text,
        dspark_config=draft,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    return {
        f"dspark.{name}": (mx.random.normal(shape) * 0.05).astype(
            mx.float32 if name.endswith("expert_bias") else mx.bfloat16
        )
        for name, shape in _draft_shapes({**text, **draft}).items()
    }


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
    draft = dspark.Drafter(tmp_path, target)
    rows = mx.random.normal((1, 7, 192)).astype(mx.bfloat16)
    anchor = mx.array([[2]], dtype=mx.uint32)
    cache = draft.make_cache()
    logits, hidden = draft.forward(rows, anchor, cache, draft_length=2)
    full, block = draft.forward(rows, anchor, draft.make_cache(), draft_length=5)
    assert logits.shape == (1, 2, 64) and block.shape == (1, 5, 64)
    assert mx.array_equal(logits, full[:, :2])
    assert mx.array_equal(hidden, block[:, :2])
    assert [c.offset for c in cache] == [7, 7, 7]
    assert all(c.keys.shape[2] == 7 for c in cache)

    previous = anchor.reshape(1)
    bias, _ = draft.markov(previous)
    w1 = weights["dspark.markov_head.markov_w1.weight"]
    w2 = weights["dspark.markov_head.markov_w2.weight"]
    assert mx.array_equal(bias, (w1[anchor] @ w2.T)[:, 0])
    sure = weights["dspark.confidence_head.proj.weight"][0].astype(mx.float32)
    row = mx.concatenate([block[0, 0], w1[2]]).astype(mx.float32)
    want = mx.sigmoid(row @ sure + weights["dspark.confidence_head.proj.bias"])
    assert mx.allclose(draft.confidence(block[:, :1], previous), want, atol=1e-5)


def test_committed_window_is_request_local(tmp_path):
    target, weights = _fixture(tmp_path)
    mx.save_safetensors(str(tmp_path / "draft_model.safetensors"), weights)
    draft = dspark.Drafter(tmp_path, target)
    rows = mx.random.normal((1, 2052, 192)).astype(mx.bfloat16)
    first, other = draft.make_cache(), draft.make_cache()
    draft.append_context(rows[:, :-2], first, start_offset=17)
    assert all(c.keys is None and c.offset == 0 for c in other)
    assert all(c.keys.shape[2] == 2048 and c.offset == 2067 for c in first)
    draft.append_context(rows[:, 2:-2], other, start_offset=19)
    assert all(mx.array_equal(a.keys, b.keys) for a, b in zip(first, other))
    anchor = mx.array([[3]])
    actual, _ = draft.forward(rows[:, -2:], anchor, first, draft_length=5)
    assert all(c.offset == 2067 for c in other)
    expected, _ = draft.forward(rows[:, -2:], anchor, other, draft_length=5)
    for a, b in zip(first, other):
        assert a.offset == b.offset == 2069
        assert a.keys.shape == (1, 1, 2048, 24)
        assert mx.array_equal(a.keys, b.keys)
    assert mx.array_equal(actual, expected)
