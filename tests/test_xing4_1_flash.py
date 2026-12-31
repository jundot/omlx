# SPDX-License-Identifier: Apache-2.0
"""Tests for the Xing4.1-Flash (xing4_1_flash) port."""

import json
import sys

import mlx.core as mx
import pytest

from omlx.patches.xing4_1_flash import apply_xing4_1_flash_mlx_lm_patch
from omlx.patches.xing4_1_flash.model import Indexer, Model, ModelArgs

MINI = {
    "model_type": "xing4_1_flash",
    "vocab_size": 512,
    "hidden_size": 64,
    "index_head_dim": 16,
    "index_n_heads": 4,
    "index_topk": 8,
    "intermediate_size": 128,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 6,
    "num_attention_heads": 4,
    "n_shared_experts": 1,
    "n_routed_experts": 8,
    "routed_scaling_factor": 2.5,
    "kv_lora_rank": 32,
    "q_lora_rank": 48,
    "qk_rope_head_dim": 16,
    "v_head_dim": 16,
    "qk_nope_head_dim": 16,
    "topk_method": "noaux_tc",
    "norm_topk_prob": True,
    "n_group": 1,
    "topk_group": 1,
    "num_experts_per_tok": 2,
    "moe_layer_freq": 1,
    "first_k_dense_replace": 2,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "rope_scaling": {
        "type": "yarn",
        "factor": 2.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 2048,
        "beta_fast": 32,
        "beta_slow": 1,
    },
    "attention_bias": False,
    "indexer_types": ["full", "full", "shared", "shared", "full", "shared"],
}


def _hf_weights(args: ModelArgs) -> dict:
    def normal(*shape):
        return mx.random.normal(shape) * 0.02

    weights = {
        "model.embed_tokens.weight": normal(args.vocab_size, args.hidden_size),
        "lm_head.weight": normal(args.vocab_size, args.hidden_size),
        "model.norm.weight": mx.ones((args.hidden_size,)),
    }
    for layer in range(args.num_hidden_layers):
        prefix = f"model.layers.{layer}"
        weights[f"{prefix}.input_layernorm.weight"] = mx.ones((args.hidden_size,))
        weights[f"{prefix}.post_attention_layernorm.weight"] = mx.ones(
            (args.hidden_size,)
        )
        attn = f"{prefix}.self_attn"
        weights[f"{attn}.q_a_proj.weight"] = normal(args.q_lora_rank, args.hidden_size)
        weights[f"{attn}.q_a_layernorm.weight"] = mx.ones((args.q_lora_rank,))
        weights[f"{attn}.q_b_proj.weight"] = normal(
            args.num_attention_heads * (args.qk_nope_head_dim + args.qk_rope_head_dim),
            args.q_lora_rank,
        )
        weights[f"{attn}.kv_a_proj_with_mqa.weight"] = normal(
            args.kv_lora_rank + args.qk_rope_head_dim, args.hidden_size
        )
        weights[f"{attn}.kv_a_layernorm.weight"] = mx.ones((args.kv_lora_rank,))
        weights[f"{attn}.kv_b_proj.weight"] = normal(
            args.num_attention_heads * (args.qk_nope_head_dim + args.v_head_dim),
            args.kv_lora_rank,
        )
        weights[f"{attn}.o_proj.weight"] = normal(
            args.hidden_size, args.num_attention_heads * args.v_head_dim
        )
        if args.indexer_types[layer] == "full":
            indexer = f"{attn}.indexer"
            weights[f"{indexer}.wq_b.weight"] = normal(
                args.index_n_heads * args.index_head_dim, args.q_lora_rank
            )
            weights[f"{indexer}.wk.weight"] = normal(
                args.index_head_dim, args.hidden_size
            )
            weights[f"{indexer}.k_norm.weight"] = mx.ones((args.index_head_dim,))
            weights[f"{indexer}.k_norm.bias"] = mx.zeros((args.index_head_dim,))
            weights[f"{indexer}.weights_proj.weight"] = normal(
                args.index_n_heads, args.hidden_size
            )
        mlp = f"{prefix}.mlp"
        if layer >= args.first_k_dense_replace:
            for expert in range(args.n_routed_experts):
                weights[f"{mlp}.experts.{expert}.gate_proj.weight"] = normal(
                    args.moe_intermediate_size, args.hidden_size
                )
                weights[f"{mlp}.experts.{expert}.up_proj.weight"] = normal(
                    args.moe_intermediate_size, args.hidden_size
                )
                weights[f"{mlp}.experts.{expert}.down_proj.weight"] = normal(
                    args.hidden_size, args.moe_intermediate_size
                )
            weights[f"{mlp}.gate.weight"] = normal(
                args.n_routed_experts, args.hidden_size
            )
            weights[f"{mlp}.gate.e_score_correction_bias"] = normal(
                args.n_routed_experts
            )
            shared = args.moe_intermediate_size * args.n_shared_experts
            weights[f"{mlp}.shared_experts.gate_proj.weight"] = normal(
                shared, args.hidden_size
            )
            weights[f"{mlp}.shared_experts.up_proj.weight"] = normal(
                shared, args.hidden_size
            )
            weights[f"{mlp}.shared_experts.down_proj.weight"] = normal(
                args.hidden_size, shared
            )
        else:
            weights[f"{mlp}.gate_proj.weight"] = normal(
                args.intermediate_size, args.hidden_size
            )
            weights[f"{mlp}.up_proj.weight"] = normal(
                args.intermediate_size, args.hidden_size
            )
            weights[f"{mlp}.down_proj.weight"] = normal(
                args.hidden_size, args.intermediate_size
            )
    weights["model.layers.6.eh_proj.weight"] = normal(args.hidden_size)
    weights["model.layers.6.enorm.weight"] = mx.ones((args.hidden_size,))
    return weights


@pytest.fixture(scope="module")
def registered():
    assert apply_xing4_1_flash_mlx_lm_patch() is True
    return True


def test_registration_resolves_classes(registered):
    from mlx_lm.utils import _get_classes

    model_class, args_class = _get_classes(MINI)
    assert model_class is Model
    assert args_class is ModelArgs
    assert sys.modules["mlx_lm.models.xing4_1_flash"].Model is Model


def test_indexer_types_derived_from_frequency():
    config = {k: v for k, v in MINI.items() if k != "indexer_types"}
    config["index_topk_freq"] = 4
    config["index_skip_topk_offset"] = 2
    args = ModelArgs.from_dict(config)
    assert args.indexer_types == [
        "full",
        "full",
        "shared",
        "shared",
        "shared",
        "full",
    ]


def test_indexer_types_must_start_full():
    config = dict(
        MINI, indexer_types=["shared", "full", "shared", "full", "full", "shared"]
    )
    with pytest.raises(ValueError):
        ModelArgs.from_dict(config)


def test_indexer_exists_only_on_full_layers(registered):
    model = Model(ModelArgs.from_dict(MINI))
    layers = model.model.layers
    assert all(isinstance(layer.self_attn.indexer, Indexer) for layer in layers[0:2])
    assert all(layers[i].self_attn.indexer is None for i in (2, 3, 5))
    assert isinstance(layers[4].self_attn.indexer, Indexer)


def test_prefill_forward_with_sparse_selection(registered):
    model = Model(ModelArgs.from_dict(MINI))
    ids = mx.array(mx.random.randint(0, MINI["vocab_size"], (1, 32)))
    cache = model.make_cache()
    logits = model(ids, cache)
    mx.eval(logits)
    assert logits.shape == (1, 32, MINI["vocab_size"])
    assert bool(mx.isfinite(logits).all())


def test_decode_steps_with_cache(registered):
    model = Model(ModelArgs.from_dict(MINI))
    ids = mx.array(mx.random.randint(0, MINI["vocab_size"], (1, 12)))
    cache = model.make_cache()
    logits = model(ids, cache)
    mx.eval(logits)
    for _ in range(3):
        nxt = logits[:, -1:].argmax(axis=-1)
        logits = model(nxt, cache)
        mx.eval(logits)
        assert logits.shape == (1, 1, MINI["vocab_size"])
        assert bool(mx.isfinite(logits).all())


def test_sanitize_matches_hf_checkpoint_layout(registered):
    args = ModelArgs.from_dict(MINI)
    model = Model(args)
    cleaned = model.sanitize(_hf_weights(args))
    assert not any(k.startswith("model.layers.6.") for k in cleaned)
    assert cleaned["model.layers.2.mlp.switch_mlp.gate_proj.weight"].shape == (
        8,
        32,
        64,
    )
    assert cleaned["model.layers.2.self_attn.embed_q.weight"].shape == (4, 32, 16)
    assert cleaned["model.layers.2.self_attn.unembed_out.weight"].shape == (4, 16, 32)
    assert "model.layers.2.self_attn.kv_b_proj.weight" not in cleaned
    assert "model.layers.2.mlp.gate.e_score_correction_bias" in cleaned
    model.load_weights(list(cleaned.items()), strict=True)
    gate = model.model.layers[2].mlp.gate
    assert float(mx.abs(gate.e_score_correction_bias).sum()) > 0
    assert float(mx.abs(gate.weight).sum()) > 0
    ids = mx.array(mx.random.randint(0, MINI["vocab_size"], (1, 16)))
    logits = model(ids, model.make_cache())
    mx.eval(logits)
    assert bool(mx.isfinite(logits).all())


def test_parse_tool_call_typed_params():
    from omlx.patches.xing4_1_flash.tool_parser import parse_tool_call

    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "properties": {
                        "command": {"type": "string"},
                        "timeout": {"type": "integer"},
                    }
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write",
                "parameters": {
                    "properties": {
                        "force": {"type": "boolean"},
                        "text": {"type": "string"},
                    }
                },
            },
        },
    ]
    text = (
        "Sure.<bash><param_key>command</param_key><param_value>ls -la</param_value>"
        "<param_key>timeout</param_key><param_value>30</param_value></function-name>"
        "<write><param_key>force</param_key><param_value>true</param_value>"
        "<param_key>text</param_key><param_value>multi\nline</param_value>"
        "</function-name> done."
    )
    calls = parse_tool_call(text, tools)
    assert [call["name"] for call in calls] == ["bash", "write"]
    assert json.loads(calls[0]["arguments"]) == {"command": "ls -la", "timeout": 30}
    assert json.loads(calls[1]["arguments"]) == {"force": True, "text": "multi\nline"}


def test_parse_tool_call_ignores_incomplete_tail():
    from omlx.patches.xing4_1_flash.tool_parser import parse_tool_call

    text = (
        "<bash><param_key>command</param_key><param_value>pwd</param_value>"
        "</function-name>"
        "<bash><param_key>command</param_key><param_value>ls"
    )
    calls = parse_tool_call(text, None)
    assert len(calls) == 1
    assert json.loads(calls[0]["arguments"]) == {"command": "pwd"}


def test_parse_tool_calls_impl_xing_branch():
    from types import SimpleNamespace

    from omlx.api.tool_calling import _parse_tool_calls_impl

    tokenizer = SimpleNamespace(
        chat_template=None,
        has_tool_calling=False,
        tool_parser=None,
        tool_call_start=None,
        tool_call_end=None,
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {"properties": {"command": {"type": "string"}}},
            },
        }
    ]
    text = (
        "Sure.<bash><param_key>command</param_key><param_value>pwd</param_value>"
        "</function-name>"
    )
    cleaned, calls = _parse_tool_calls_impl(text, tokenizer, tools)
    assert cleaned == "Sure."
    assert len(calls) == 1
    assert calls[0].function.name == "bash"
    assert json.loads(calls[0].function.arguments) == {"command": "pwd"}


def test_parse_tool_call_envelope_glued_open():
    from omlx.patches.xing4_1_flash.tool_parser import parse_tool_call

    text = (
        "Let's execute.\n\nJ'appelle la commande.\n"
        ">bash<param_key>command</param_key><param_value>ls -la /tmp</param_value>"
        "</function-name>"
    )
    calls = parse_tool_call(text, None)
    assert [call["name"] for call in calls] == ["bash"]
    assert json.loads(calls[0]["arguments"]) == {"command": "ls -la /tmp"}


def test_parse_tool_call_glued_open_multiple_calls():
    from omlx.patches.xing4_1_flash.tool_parser import parse_tool_call

    text = (
        ">bash<param_key>command</param_key><param_value>pwd</param_value>"
        ">write<param_key>path</param_key><param_value>a.txt</param_value>"
        "</function-name>"
    )
    calls = parse_tool_call(text, None)
    assert [call["name"] for call in calls] == ["bash", "write"]
    assert json.loads(calls[0]["arguments"]) == {"command": "pwd"}
    assert json.loads(calls[1]["arguments"]) == {"path": "a.txt"}


def test_make_cache_matches_indexer_presence():
    model = Model(ModelArgs.from_dict(MINI))
    cache = model.make_cache()
    assert len(cache) == len(model.model.layers)
    for layer, layer_cache in zip(model.model.layers, cache):
        expected = 2 if layer.self_attn.indexer is not None else 1
        assert len(layer_cache.caches) == expected
