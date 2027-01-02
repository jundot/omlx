# SPDX-License-Identifier: Apache-2.0
"""Tests for the Ling 3.0 Flash ``bailing_hybrid`` mlx-lm patch."""

import importlib
import json
import sys
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten
from mlx_lm.generate import BatchGenerator
from mlx_lm.utils import load_model

from omlx.oq import (
    _OQE_CALIB_DATASET,
    _collect_imatrix_from_model,
    quantize_oq_streaming,
)
from omlx.patches.bailing_hybrid.kda_decode import bailing_kda_decode_step
from omlx.patches.deepseek_v4.switch_layers import QuantizedSwitchLinear
from omlx.patches.mlx_lm_mtp import batch_generator, set_mtp_active, set_mtp_depth
from omlx.patches.qwen35_verify_qmm import set_verify_qmm_armed
from omlx.utils.model_loading import maybe_apply_pre_load_patches


def _minimal_config(**overrides):
    config = {
        "model_type": "bailing_hybrid",
        "architectures": ["BailingHybridForCausalLM"],
        "hidden_size": 32,
        "intermediate_size": 64,
        "moe_intermediate_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "num_shared_experts": 0,
        "n_group": 1,
        "topk_group": 1,
        "first_k_dense_replace": 1,
        "layer_group_size": 2,
        "group_norm_size": 1,
        "vocab_size": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 256,
        "routed_scaling_factor": 1.0,
        "head_dim": 8,
        "kv_lora_rank": 8,
        "qk_rope_head_dim": 4,
        "qk_nope_head_dim": 4,
        "v_head_dim": 4,
        "short_conv_kernel_size": 3,
    }
    config.update(overrides)
    return config


def _load_patch_module():
    from omlx.patches.bailing_hybrid import apply_bailing_hybrid_patch

    apply_bailing_hybrid_patch()
    return importlib.import_module("mlx_lm.models.bailing_hybrid")


def test_sparse_attention_accepts_a_shared_causal_mask_for_a_batch():
    bailing = _load_patch_module()
    args = bailing.ModelArgs.from_dict(_minimal_config(
        q_lora_rank=16, index_compress_ratio=4, index_topk=8,
        index_n_heads=2, index_head_dim=8, index_weighted_pooling=True,
        index_k_norm_type="LayerNorm", indexer_rope_interleave=True,
    ))
    mx.random.seed(173)
    attention = bailing.MultiLatentAttention(args)
    attention.w_kc = mx.random.normal(attention.w_kc.shape) * 0.1
    attention.w_vc = mx.random.normal(attention.w_vc.shape) * 0.1
    x = mx.random.normal((4, 16, args.hidden_size))
    mask = mx.tril(mx.ones((16, 16), dtype=mx.bool_))
    expected = mx.concatenate([attention(x[i:i + 1], mask=mask) for i in range(4)])
    actual = attention(x, mask=mask)
    explicit = attention(x, mask=mx.broadcast_to(mask, (4, 1, 16, 16)))
    assert mx.array_equal(actual, explicit).item()
    assert mx.allclose(actual, expected, atol=1e-5).item()


def test_apply_registers_bailing_hybrid_module():
    module = _load_patch_module()

    assert module.__package__ == "mlx_lm.models"
    assert sys.modules["mlx_lm.models.bailing_hybrid"] is module

    import mlx_lm.models as models_pkg

    assert models_pkg.bailing_hybrid is module


def test_apply_is_idempotent():
    from omlx.patches.bailing_hybrid import (
        apply_bailing_hybrid_patch,
        is_applied,
    )

    first = apply_bailing_hybrid_patch()
    second = apply_bailing_hybrid_patch()

    assert is_applied() is True
    assert second is False
    assert first in (True, False)


def test_apply_replaces_upstream_ling26_module(monkeypatch):
    """Upstream mlx-lm's bailing_hybrid is Ling 2.6, not the vendored Ling 3.0."""
    import mlx_lm.models as models_pkg

    from omlx.patches import bailing_hybrid

    upstream = SimpleNamespace(
        __file__="/site-packages/mlx_lm/models/bailing_hybrid.py"
    )
    monkeypatch.setitem(sys.modules, "mlx_lm.models.bailing_hybrid", upstream)
    monkeypatch.setattr(models_pkg, "bailing_hybrid", upstream, raising=False)
    monkeypatch.setattr(bailing_hybrid, "_APPLIED", False)

    assert bailing_hybrid.apply_bailing_hybrid_patch() is True

    module = sys.modules["mlx_lm.models.bailing_hybrid"]
    assert module is not upstream
    assert module.__file__.endswith("bailing_hybrid_model.py")
    assert models_pkg.bailing_hybrid is module


def test_cluster_planner_judges_the_vendored_module():
    """Upstream's Ling 2.6 module declares pipelining; Ling 3.0 does not."""
    from omlx.cluster import planner

    _load_patch_module()

    assert planner._supports_pipeline(_minimal_config()) is False


def test_apply_propagates_clamp_install_failure(monkeypatch):
    from omlx.patches import bailing_hybrid

    upstream = SimpleNamespace()
    models_pkg = SimpleNamespace()

    def fake_import(name):
        if name == "mlx_lm.models.bailing_hybrid":
            return upstream
        if name == "mlx_lm.models":
            return models_pkg
        raise AssertionError(f"unexpected import: {name}")

    def fail_install(_module):
        raise RuntimeError("clamp install failed")

    monkeypatch.setattr(bailing_hybrid, "_APPLIED", False)
    monkeypatch.setattr(bailing_hybrid.importlib, "import_module", fake_import)
    monkeypatch.setattr(bailing_hybrid, "ensure_swiglu_clamp", fail_install)

    with pytest.raises(RuntimeError, match="clamp install failed"):
        bailing_hybrid.apply_bailing_hybrid_patch()

    assert bailing_hybrid.is_applied() is False


def test_get_classes_resolves_bailing_hybrid():
    _load_patch_module()

    from mlx_lm.utils import _get_classes

    model_cls, args_cls = _get_classes(_minimal_config())

    assert model_cls.__name__ == "Model"
    assert args_cls.__name__ == "ModelArgs"


def test_mixed_global_and_linear_attention_cache_forward():
    bailing_hybrid = _load_patch_module()
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.models.cache import ArraysCache, KVCache

    model = bailing_hybrid.Model(
        bailing_hybrid.ModelArgs.from_dict(_minimal_config())
    )
    cache = model.make_cache()

    assert type(cache[0]) is ArraysCache
    assert type(cache[1]) is KVCache

    prefill = model(mx.array([[1, 2, 3]], dtype=mx.int32), cache=cache)
    decode = model(mx.array([[4]], dtype=mx.int32), cache=cache)
    mx.eval(prefill, decode)

    assert prefill.shape == (1, 3, 128)
    assert decode.shape == (1, 1, 128)
    assert cache[0][0] is not None
    assert cache[1].offset == 4

    generator = BatchGenerator(
        model,
        max_tokens=2,
        prefill_batch_size=2,
        completion_batch_size=2,
        sampler=lambda logits: mx.argmax(logits, axis=-1),
    )
    uids = generator.insert([[1, 2, 3], [4, 5]], max_tokens=[2, 2])
    finished = []
    for _ in range(8):
        _, responses = generator.next()
        finished.extend(r for r in responses if r.finish_reason is not None)
        if len(finished) == 2:
            break

    assert uids == [0, 1]
    assert {response.uid for response in finished} == {0, 1}
    assert all(response.finish_reason == "length" for response in finished)


def _batch_greedy_tokens(model, prompts, max_tokens=6):
    from mlx_lm.generate import BatchGenerator

    generator = BatchGenerator(
        model,
        max_tokens=max_tokens,
        prefill_batch_size=len(prompts),
        completion_batch_size=len(prompts),
        sampler=lambda logits: mx.argmax(logits, axis=-1),
    )
    uids = generator.insert(prompts, max_tokens=[max_tokens] * len(prompts))
    tokens = {uid: [] for uid in uids}
    for _ in range(max_tokens + 4):
        _, responses = generator.next()
        for response in responses:
            tokens[response.uid].append(response.token)
        if all(len(output) == max_tokens for output in tokens.values()):
            break
    return [tokens[uid] for uid in uids]


def test_variable_length_batch_matches_single_request_greedy_tokens():
    bailing_hybrid = _load_patch_module()
    mx.random.seed(7)
    model = bailing_hybrid.Model(bailing_hybrid.ModelArgs.from_dict(_minimal_config()))

    short_prompt = [4, 5]
    long_prompt = [7, 8, 9, 10, 11, 12]
    single = _batch_greedy_tokens(model, [short_prompt])[0]
    batched = _batch_greedy_tokens(model, [short_prompt, long_prompt])[0]

    assert batched == single


def test_depthwise_conv_matches_token_loop_reference():
    bailing_hybrid = _load_patch_module()
    conv = bailing_hybrid.DepthwiseConv1d(channels=4, kernel_size=3)
    conv.weight = mx.arange(12, dtype=mx.float32).reshape(4, 1, 3) / 12
    x = mx.arange(32, dtype=mx.float32).reshape(2, 4, 4) / 32
    initial_cache = mx.arange(24, dtype=mx.float32).reshape(2, 4, 3) / 24

    expected_cache = initial_cache
    expected_outputs = []
    weight = conv.weight[:, 0, :]
    for token_idx in range(x.shape[1]):
        current = x[:, token_idx : token_idx + 1, :].transpose(0, 2, 1)
        expected_cache = mx.concatenate(
            [expected_cache[:, :, 1:], current],
            axis=2,
        )
        value = (expected_cache * weight[None, :, :]).sum(axis=2)
        expected_outputs.append(mx.sigmoid(value) * value)
    expected = mx.stack(expected_outputs, axis=1)

    actual, actual_cache = conv(x, initial_cache)
    mx.eval(expected, expected_cache, actual, actual_cache)

    assert mx.allclose(actual, expected, rtol=1e-5, atol=1e-6)
    assert mx.allclose(actual_cache, expected_cache)


def test_depthwise_conv_uses_lengths_for_right_padded_cache_state():
    bailing_hybrid = _load_patch_module()
    conv = bailing_hybrid.DepthwiseConv1d(channels=4, kernel_size=3)
    conv.weight = mx.arange(12, dtype=mx.float32).reshape(4, 1, 3) / 12
    x = mx.arange(32, dtype=mx.float32).reshape(2, 4, 4) / 32
    initial_cache = mx.arange(24, dtype=mx.float32).reshape(2, 4, 3) / 24
    mask = mx.array(
        [[True, True, False, False], [True, True, True, True]],
        dtype=mx.bool_,
    )

    batch_output, batch_cache = conv(
        x,
        initial_cache,
        mask=mask,
        lengths=mx.array([2, 4]),
    )
    single_output, single_cache = conv(x[:1, :2], initial_cache[:1])
    mx.eval(batch_output, batch_cache, single_output, single_cache)

    assert mx.allclose(batch_output[0, :2], single_output[0])
    assert mx.allclose(batch_cache[0], single_cache[0])


@pytest.mark.parametrize("safe_gate", [False, True])
def test_fused_kda_matches_reference(safe_gate):
    bailing_hybrid = _load_patch_module()
    batch, length, heads, head_dim = 1, 5, 2, 8
    q = mx.arange(batch * length * heads * head_dim, dtype=mx.float32).reshape(
        batch, length, heads, head_dim
    )
    q = q / 100
    k = q + 0.1
    v = q + 0.2
    g = q + 0.3
    beta = mx.arange(batch * length * heads, dtype=mx.float32).reshape(
        batch, length, heads
    )
    beta = beta / 10
    a_log = mx.array([-0.2, 0.3], dtype=mx.float32)
    dt_bias = mx.arange(heads * head_dim, dtype=mx.float32) / 50
    initial_state = mx.arange(
        batch * heads * head_dim * head_dim,
        dtype=mx.float32,
    ).reshape(batch, heads, head_dim, head_dim)
    initial_state = initial_state / 1000

    reference_state = initial_state
    reference_outputs = []
    for token_idx in range(length):
        q_t = q[:, token_idx]
        k_t = k[:, token_idx]
        v_t = v[:, token_idx]
        q_t = q_t / mx.sqrt(mx.sum(q_t * q_t, axis=-1, keepdims=True) + 1e-6)
        k_t = k_t / mx.sqrt(mx.sum(k_t * k_t, axis=-1, keepdims=True) + 1e-6)
        gate_input = g[:, token_idx] + dt_bias.reshape(heads, head_dim)
        if safe_gate:
            log_decay = -5.0 * mx.sigmoid(
                mx.exp(a_log)[None, :, None] * gate_input
            )
        else:
            log_decay = -mx.exp(a_log)[None, :, None] * mx.logaddexp(
                gate_input,
                mx.array(0.0),
            )
        reference_state = reference_state * mx.exp(log_decay)[..., None]
        delta = v_t - mx.sum(reference_state * k_t[..., None], axis=2)
        delta = delta * mx.sigmoid(beta[:, token_idx])[..., None]
        reference_state = reference_state + k_t[..., None] * delta[..., None, :]
        reference_outputs.append(
            mx.sum(reference_state * q_t[..., None], axis=2) * (head_dim**-0.5)
        )
    expected = mx.stack(reference_outputs, axis=1)

    actual, actual_state = bailing_hybrid.recurrent_kda(
        q,
        k,
        v,
        g,
        beta,
        a_log,
        dt_bias,
        initial_state,
        safe_gate=safe_gate,
        lower_bound=-5.0,
    )
    mx.eval(expected, reference_state, actual, actual_state)

    assert mx.allclose(actual, expected, rtol=2e-4, atol=2e-5)
    assert mx.allclose(actual_state, reference_state, rtol=2e-4, atol=2e-5)


def test_external_prefill_upgrades_legacy_one_slot_cache():
    bailing_hybrid = _load_patch_module()
    from mlx_lm.models.cache import ArraysCache

    from omlx.request import Request, SamplingParams
    from omlx.scheduler import Scheduler

    model = bailing_hybrid.Model(
        bailing_hybrid.ModelArgs.from_dict(_minimal_config())
    )
    source_cache = model.make_cache()
    prefix_logits = model(
        mx.array([[1, 2]], dtype=mx.int32),
        cache=source_cache,
    )
    mx.eval(prefix_logits)

    legacy_cache = ArraysCache(size=1)
    legacy_cache[0] = tuple(source_cache[0].cache)
    cache = [legacy_cache, source_cache[1]]
    request = Request(
        request_id="ling-legacy-prefill",
        prompt=[3, 4],
        sampling_params=SamplingParams(max_tokens=1),
    )
    request.prompt_token_ids = [3, 4]
    request.num_prompt_tokens = 2

    tokenizer = SimpleNamespace(
        encode=lambda _text: [0],
        eos_token_id=127,
        all_special_ids=[127],
    )
    scheduler = Scheduler(model=model, tokenizer=tokenizer)
    prefilled_cache, last_token = scheduler._do_external_prefill(
        request,
        request.prompt_token_ids,
        cache,
    )

    assert prefilled_cache is cache
    assert last_token == [4]
    assert len(legacy_cache.cache) == 4
    assert all(state is not None for state in legacy_cache.cache)


def test_scheduler_rejects_legacy_zero_slot_cache():
    bailing_hybrid = _load_patch_module()
    from mlx_lm.models.cache import ArraysCache

    from omlx.scheduler import Scheduler

    model = bailing_hybrid.Model(
        bailing_hybrid.ModelArgs.from_dict(_minimal_config())
    )
    source_cache = model.make_cache()
    logits = model(mx.array([[1, 2]], dtype=mx.int32), cache=source_cache)
    mx.eval(logits)

    tokenizer = SimpleNamespace(
        encode=lambda _text: [0],
        eos_token_id=127,
        all_special_ids=[127],
    )
    scheduler = Scheduler(model=model, tokenizer=tokenizer)

    assert scheduler._validate_cache([ArraysCache(size=0), source_cache[1]]) is False
    assert scheduler._validate_cache(source_cache) is True


def test_sanitize_remaps_moe_and_mla_weights():
    bailing_hybrid = _load_patch_module()
    model = bailing_hybrid.Model(
        bailing_hybrid.ModelArgs.from_dict(_minimal_config())
    )

    weights = {
        "model.layers.1.mlp.gate.weight": mx.ones((2, 32)),
        "model.layers.1.mlp.gate.bias": mx.ones((2,)),
        "model.layers.1.attention.kv_b_proj.weight": mx.arange(128).reshape(16, 8),
        "model.layers.2.mtp.weight": mx.ones((1,)),
    }
    for projection, shape in (
        ("gate_proj", (16, 32)),
        ("up_proj", (16, 32)),
        ("down_proj", (32, 16)),
    ):
        for expert in range(2):
            weights[f"model.layers.1.mlp.experts.{expert}.{projection}.weight"] = (
                mx.full(shape, expert + 1)
            )

    sanitized = model.sanitize(weights)

    assert "model.layers.1.mlp.gate.weight" not in sanitized
    assert "model.layers.1.mlp.gate.bias" not in sanitized
    assert sanitized["model.layers.1.mlp.gate.gate_proj.weight"].shape == (2, 32)
    assert sanitized["model.layers.1.mlp.gate.gate_proj.bias"].shape == (2,)
    assert sanitized["model.layers.1.mlp.switch_mlp.gate_proj.weight"].shape == (
        2,
        16,
        32,
    )
    assert sanitized["model.layers.1.mlp.switch_mlp.up_proj.weight"].shape == (
        2,
        16,
        32,
    )
    assert sanitized["model.layers.1.mlp.switch_mlp.down_proj.weight"].shape == (
        2,
        32,
        16,
    )
    assert sanitized["model.layers.1.attention.embed_q.weight"].shape == (2, 8, 4)
    assert sanitized["model.layers.1.attention.unembed_out.weight"].shape == (
        2,
        4,
        8,
    )
    assert "model.layers.1.attention.kv_b_proj.weight" not in sanitized
    assert "model.layers.2.mtp.weight" not in sanitized


def test_sanitize_converts_block_fp8_weights_to_affine_runtime_layout():
    bailing_hybrid = _load_patch_module()
    config = _minimal_config(
        hidden_size=64,
        intermediate_size=128,
        quantization_config={
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        },
    )
    model = bailing_hybrid.Model(bailing_hybrid.ModelArgs.from_dict(config))
    source = mx.linspace(-1.0, 1.0, 16 * 64).reshape(16, 64)
    fp8 = mx.to_fp8(source)
    weight_key = "model.layers.0.attention.q_proj.weight"
    scale_key = f"{weight_key}_scale_inv"

    sanitized = model.sanitize(
        {
            weight_key: fp8,
            scale_key: mx.array([[0.5]], dtype=mx.float32),
        }
    )
    restored = mx.dequantize(
        sanitized[weight_key],
        sanitized[weight_key.replace("weight", "scales")],
        sanitized[weight_key.replace("weight", "biases")],
        group_size=64,
        bits=8,
    )
    expected = mx.from_fp8(fp8, dtype=mx.bfloat16) * 0.5
    mx.eval(restored, expected)

    assert scale_key not in sanitized
    assert sanitized[weight_key].dtype == mx.uint32
    assert mx.allclose(restored, expected, rtol=2e-2, atol=5e-3)


def test_sanitize_dequantizes_fp8_kv_b_proj_before_mla_split():
    bailing_hybrid = _load_patch_module()
    config = _minimal_config(
        quantization_config={"quant_method": "fp8", "weight_block_size": [128, 128]}
    )
    model = bailing_hybrid.Model(bailing_hybrid.ModelArgs.from_dict(config))
    kv_b_key = "model.layers.1.attention.kv_b_proj.weight"
    fp8 = mx.to_fp8(mx.linspace(-1.0, 1.0, 16 * 8).reshape(16, 8))

    sanitized = model.sanitize(
        {kv_b_key: fp8, f"{kv_b_key}_scale_inv": mx.array([[0.5]], dtype=mx.float32)}
    )
    expected = (mx.from_fp8(fp8, dtype=mx.float32) * 0.5).reshape(2, 8, 8)

    assert not any(key.endswith("weight_scale_inv") for key in sanitized)
    assert mx.allclose(
        sanitized["model.layers.1.attention.embed_q.weight"].astype(mx.float32),
        expected[:, :4].swapaxes(-1, -2),
        atol=5e-3,
    )
    assert mx.allclose(
        sanitized["model.layers.1.attention.unembed_out.weight"].astype(mx.float32),
        expected[:, 4:],
        atol=5e-3,
    )


def test_sanitize_stacks_fp8_expert_weights_and_sidecars():
    bailing_hybrid = _load_patch_module()
    config = _minimal_config(
        hidden_size=64,
        intermediate_size=128,
        quantization_config={
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        },
    )
    model = bailing_hybrid.Model(bailing_hybrid.ModelArgs.from_dict(config))
    weights = {}
    for expert in range(2):
        prefix = f"model.layers.1.mlp.experts.{expert}.gate_proj"
        source = mx.full((16, 64), 0.25 * (expert + 1), dtype=mx.float32)
        weights[f"{prefix}.weight"] = mx.to_fp8(source)
        weights[f"{prefix}.weight_scale_inv"] = mx.ones((1, 1))

    sanitized = model.sanitize(weights)
    prefix = "model.layers.1.mlp.switch_mlp.gate_proj"

    assert sanitized[f"{prefix}.weight"].shape == (2, 16, 16)
    assert sanitized[f"{prefix}.scales"].shape == (2, 16, 1)
    assert sanitized[f"{prefix}.biases"].shape == (2, 16, 1)
    assert not any(key.endswith("weight_scale_inv") for key in sanitized)


def test_sanitize_preserves_packed_mxfp4_expert_weights():
    bailing_hybrid = _load_patch_module()
    config = _minimal_config(
        hidden_size=64,
        intermediate_size=128,
        quantization_config={
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
            "routed_experts_quant_method": "mxfp4",
            "routed_experts_group_size": 32,
        },
    )
    model = bailing_hybrid.Model(bailing_hybrid.ModelArgs.from_dict(config))
    weights = {}
    expected = []
    for expert in range(2):
        prefix = f"model.layers.1.mlp.experts.{expert}.gate_proj"
        source = mx.linspace(-1.0, 1.0, 16 * 64).reshape(16, 64) * (expert + 1)
        packed, scales = mx.quantize(
            source,
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        weights[f"{prefix}.weight"] = packed.view(mx.int8)
        weights[f"{prefix}.weight_scale_inv"] = scales
        expected.append(
            mx.dequantize(
                packed,
                scales,
                None,
                group_size=32,
                bits=4,
                mode="mxfp4",
            )
        )

    sanitized = model.sanitize(weights)
    prefix = "model.layers.1.mlp.switch_mlp.gate_proj"
    restored = mx.dequantize(
        sanitized[f"{prefix}.weight"],
        sanitized[f"{prefix}.scales"],
        None,
        group_size=32,
        bits=4,
        mode="mxfp4",
    )
    expected = mx.stack(expected)
    mx.eval(restored, expected)

    assert sanitized[f"{prefix}.weight"].shape == (2, 16, 8)
    assert sanitized[f"{prefix}.weight"].dtype == mx.uint32
    assert sanitized[f"{prefix}.scales"].shape == (2, 16, 2)
    assert sanitized[f"{prefix}.scales"].dtype == mx.uint8
    assert not any(key.endswith("weight_scale_inv") for key in sanitized)
    assert mx.array_equal(restored, expected)


def test_sanitize_decodes_e8m0_fp8_block_scales():
    bailing_hybrid = _load_patch_module()
    config = _minimal_config(
        hidden_size=64,
        intermediate_size=128,
        quantization_config={
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        },
    )
    model = bailing_hybrid.Model(bailing_hybrid.ModelArgs.from_dict(config))
    source = mx.linspace(-1.0, 1.0, 16 * 64).reshape(16, 64)
    fp8 = mx.to_fp8(source)
    weight_key = "model.layers.0.attention.q_proj.weight"

    sanitized = model.sanitize(
        {
            weight_key: fp8,
            f"{weight_key}_scale_inv": mx.array([[126]], dtype=mx.uint8),
        }
    )
    restored = mx.dequantize(
        sanitized[weight_key],
        sanitized[weight_key.replace("weight", "scales")],
        sanitized[weight_key.replace("weight", "biases")],
        group_size=64,
        bits=8,
    )
    expected = mx.from_fp8(fp8, dtype=mx.bfloat16) * 0.5
    mx.eval(restored, expected)

    assert mx.allclose(restored, expected, rtol=2e-2, atol=5e-3)


def test_bailing_fp8_config_normalizes_to_affine_runtime_quantization():
    from omlx.utils.model_loading import normalize_bailing_hybrid_fp8_quant

    config = _minimal_config(
        quantization_config={
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        }
    )

    assert normalize_bailing_hybrid_fp8_quant(config) is config
    assert config["quantization"] == {"group_size": 64, "bits": 8}


def test_bailing_mixed_fp4_config_adds_routed_expert_overrides():
    from omlx.utils.model_loading import normalize_bailing_hybrid_fp8_quant

    config = _minimal_config(
        num_hidden_layers=3,
        first_k_dense_replace=1,
        num_nextn_predict_layers=1,
        quantization_config={
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
            "routed_experts_quant_method": "mxfp4",
            "routed_experts_group_size": 32,
        },
    )

    assert normalize_bailing_hybrid_fp8_quant(config) is config
    quantization = config["quantization"]
    assert quantization["group_size"] == 64
    assert quantization["bits"] == 8
    assert "model.layers.0.mlp.switch_mlp.gate_proj" not in quantization
    expected = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    for base in ("model.layers.1", "model.layers.2", "mtp.0"):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            assert quantization[f"{base}.mlp.switch_mlp.{projection}"] == expected


def test_fp8_checkpoint_loads_strictly_as_quantized_model(tmp_path):
    bailing_hybrid = _load_patch_module()
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    config = _minimal_config(
        hidden_size=64,
        intermediate_size=128,
        quantization_config={
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
        },
    )
    source_model = bailing_hybrid.Model(bailing_hybrid.ModelArgs.from_dict(config))
    weights = dict(tree_flatten(source_model.parameters()))
    weight_key = "model.layers.0.attention.q_proj.weight"
    source_weight = weights[weight_key]
    weights[weight_key] = mx.to_fp8(source_weight.astype(mx.float32))
    weights[f"{weight_key}_scale_inv"] = mx.ones((1, 1), dtype=mx.float32)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    (tmp_path / "config.json").write_text(json.dumps(config))

    from mlx_lm.utils import load_model

    from omlx.utils.model_loading import maybe_apply_pre_load_patches

    maybe_apply_pre_load_patches(str(tmp_path))
    loaded, loaded_config = load_model(tmp_path, strict=True)
    logits = loaded(mx.array([[1, 2, 3]], dtype=mx.int32))
    mx.eval(logits)

    assert loaded_config["quantization"] == {"group_size": 64, "bits": 8}
    assert isinstance(loaded.model.layers[0].attention.q_proj, nn.QuantizedLinear)
    assert logits.shape == (1, 3, config["vocab_size"])


def test_mixed_fp4_checkpoint_loads_strictly(tmp_path):
    bailing_hybrid = _load_patch_module()
    from mlx.utils import tree_flatten
    config = _minimal_config(
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        quantization_config={
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
            "routed_experts_quant_method": "mxfp4",
            "routed_experts_group_size": 32,
        },
    )
    source_model = bailing_hybrid.Model(bailing_hybrid.ModelArgs.from_dict(config))
    weights = dict(tree_flatten(source_model.parameters()))
    for projection in ("gate_proj", "up_proj", "down_proj"):
        runtime_key = f"model.layers.1.mlp.switch_mlp.{projection}.weight"
        expert_weights = weights.pop(runtime_key)
        for expert, expert_weight in enumerate(expert_weights):
            packed, scales = mx.quantize(
                expert_weight,
                group_size=32,
                bits=4,
                mode="mxfp4",
            )
            checkpoint_prefix = (
                f"model.layers.1.mlp.experts.{expert}.{projection}"
            )
            weights[f"{checkpoint_prefix}.weight"] = packed.view(mx.int8)
            weights[f"{checkpoint_prefix}.weight_scale_inv"] = scales

    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    (tmp_path / "config.json").write_text(json.dumps(config))

    from mlx_lm.utils import load_model

    from omlx.utils.model_loading import maybe_apply_pre_load_patches

    maybe_apply_pre_load_patches(str(tmp_path))
    loaded, loaded_config = load_model(tmp_path, strict=True)
    logits = loaded(mx.array([[1, 2, 3]], dtype=mx.int32))
    mx.eval(logits)

    quantization = loaded_config["quantization"]
    expected = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    assert (
        quantization["model.layers.1.mlp.switch_mlp.gate_proj"] == expected
    )
    assert isinstance(
        loaded.model.layers[1].mlp.switch_mlp.gate_proj,
        QuantizedSwitchLinear,
    )
    assert loaded.model.layers[1].mlp.switch_mlp.gate_proj.mode == "mxfp4"
    assert logits.shape == (1, 3, config["vocab_size"])


def test_oq_discovers_ling_embeddings_and_hybrid_layer_masks():
    bailing_hybrid = _load_patch_module()
    from omlx.oq import (
        _find_model_layers,
        _layer_masks_for_model,
        _uses_quantized_source_sensitivity,
    )

    config = _minimal_config(
        quantization_config={"quant_method": "fp8"},
    )
    model = bailing_hybrid.Model(bailing_hybrid.ModelArgs.from_dict(config))
    embed_fn, layers = _find_model_layers(model)
    hidden = embed_fn(mx.array([[1, 2, 3]], dtype=mx.int32))
    masks = _layer_masks_for_model(model, layers, hidden)

    assert embed_fn is model.model.word_embeddings
    assert layers is model.model.layers
    assert masks[0] is None
    assert masks[1] is not None
    assert _uses_quantized_source_sensitivity(config) is True


def test_pre_load_dispatch_calls_bailing_hybrid_patch(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        "omlx.patches.bailing_hybrid.apply_bailing_hybrid_patch",
        lambda: calls.append(True) or True,
    )
    (tmp_path / "config.json").write_text(json.dumps(_minimal_config()))

    from omlx.utils.model_loading import maybe_apply_pre_load_patches

    maybe_apply_pre_load_patches(str(tmp_path))

    assert calls == [True]


def test_bailing_hybrid_is_discovered_as_llm(tmp_path):
    from omlx.model_discovery import detect_model_type

    (tmp_path / "config.json").write_text(json.dumps(_minimal_config()))

    assert detect_model_type(tmp_path) == "llm"


@pytest.fixture
def mtp_active():
    set_mtp_active(True)
    yield
    set_mtp_active(False)
    set_mtp_depth(1)


def _mtp_config(**overrides):
    return _minimal_config(
        num_hidden_layers=4, num_nextn_predict_layers=1, **overrides
    )


def _checkpoint_weights(model, config):
    """Model parameters in the published layout that ``sanitize`` consumes."""
    nextn = f"model.layers.{config['num_hidden_layers']}."
    weights = {
        key.replace("mtp.0.", nextn): value
        for key, value in tree_flatten(model.parameters())
    }
    checkpoint = {}
    for key, value in weights.items():
        if ".mlp.switch_mlp." in key:
            for expert in range(value.shape[0]):
                checkpoint[key.replace("switch_mlp", f"experts.{expert}")] = value[
                    expert
                ]
        elif ".mlp.gate.gate_proj." in key:
            checkpoint[key.replace("gate.gate_proj", "gate")] = value
        elif key.endswith("attention.embed_q.weight"):
            wv = weights[key.replace("embed_q", "unembed_out")]
            checkpoint[key.replace("embed_q", "kv_b_proj")] = mx.concatenate(
                [value.swapaxes(-1, -2), wv], axis=1
            ).reshape(-1, value.shape[1])
        elif not key.endswith("attention.unembed_out.weight"):
            checkpoint[key] = value
    return checkpoint


@pytest.mark.parametrize("accepted", [0, 1, 2])
def test_mtp_partial_rollback_matches_decoding_only_accepted_tokens(accepted):
    bailing_hybrid = _load_patch_module()
    mx.random.seed(11)
    model = bailing_hybrid.Model(
        bailing_hybrid.ModelArgs.from_dict(_mtp_config(head_dim=32))
    )
    prompt = mx.array([[3, 5, 7, 9, 11]])
    tokens = [13, 17, 19, 23, 29]  # confirmed, three drafts, next step
    verified, reference = model.make_cache(), model.make_cache()
    for cache in (verified, reference):
        mx.eval(model(prompt, cache=cache))

    model(mx.array([tokens[:4]]), cache=verified, return_hidden=True, n_confirmed=1)
    assert model.mtp_partial_rollback(verified, accepted, 3)
    model(mx.array([tokens[: accepted + 1]]), cache=reference)

    step = mx.array([[tokens[accepted + 1]]])
    assert mx.allclose(
        model(step, cache=verified), model(step, cache=reference), atol=1e-4
    )


def test_dspark_verify_q8_matches_one_token_decode():
    module = _load_patch_module()
    mx.random.seed(76)
    args = module.ModelArgs.from_dict(
        _minimal_config(
            hidden_size=4096,
            head_dim=128,
            intermediate_size=512,
            num_attention_heads=16,
            num_key_value_heads=16,
            short_conv_kernel_size=4,
            kda_lower_bound=-5.0,
            kda_safe_gate=True,
            index_compress_ratio=4,
            index_topk=8,
            index_n_heads=2,
            index_head_dim=16,
            first_k_dense_replace=2,
            q_lora_rank=32,
        )
    )
    model = module.Model(args)
    model.set_dtype(mx.bfloat16)
    layer = model.layers[0].attention
    for name in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj", "o_proj"):
        setattr(layer, name, getattr(layer, name).to_quantized(group_size=64, bits=8))
    model.eval()
    grouped, serial = model.make_cache(), model.make_cache()
    prompt = mx.arange(38)[None]
    block = mx.array([[17, 19, 23, 29, 31, 37]])
    for cache in (grouped, serial):
        mx.eval(model(prompt, cache=cache))
    set_verify_qmm_armed(True, row_exact=True)
    try:
        result = model.model(block, cache=grouped, n_confirmed=1, dspark_features=[])
        mx.eval(result)
    finally:
        set_verify_qmm_armed(False)
    serial_rows = [model.model(x, cache=serial) for x in mx.split(block, 6, axis=1)]
    assert mx.array_equal(result, mx.concatenate(serial_rows, axis=1))
    for actual, expected in zip(grouped[0].cache, serial[0].cache):
        assert mx.array_equal(actual, expected)


@pytest.mark.parametrize("accepted", [0, 2, 4])
def test_dspark_restores_recurrent_and_indexed_cache(accepted):
    module = _load_patch_module()
    mx.random.seed(73)
    config = _minimal_config(
        head_dim=32,
        q_lora_rank=16,
        index_compress_ratio=4,
        index_topk=8,
        index_n_heads=2,
        index_head_dim=16,
        first_k_dense_replace=2,
    )
    model = module.Model(module.ModelArgs.from_dict(config))
    attention = model.layers[1].attention
    attention.w_kc = mx.random.normal(attention.w_kc.shape)
    attention.w_vc = mx.random.normal(attention.w_vc.shape)
    verified, reference = model.make_cache(), model.make_cache()
    prompt = mx.arange(38)[None]
    block = mx.array([[17, 19, 23, 29, 31, 37]])
    for cache in (verified, reference):
        mx.eval(model(prompt, cache=cache))
    mx.eval(model.model(block, cache=verified, n_confirmed=1, dspark_features=[]))
    assert model.mtp_partial_rollback(verified, accepted, 5)
    mx.eval(model(block[:, : accepted + 1], cache=reference))
    offset = prompt.shape[1] + 1 + accepted
    assert verified[1].offset == reference[1].offset == offset
    # KVCache.trim moves the cursor without clearing unused capacity.
    for name in ("keys", "values"):
        actual = getattr(verified[1], name)[:, :, :offset]
        expected = getattr(reference[1], name)[:, :, :offset]
        assert mx.allclose(actual, expected, atol=1e-4)
    assert len(verified[0].cache) == len(reference[0].cache) == 4
    for actual, expected in zip(verified[0].cache, reference[0].cache):
        assert mx.allclose(actual, expected, atol=1e-4)
    correction = mx.array([[41]])
    assert mx.allclose(
        model(correction, cache=verified), model(correction, cache=reference), atol=1e-4
    )


def test_csa_masked_first_token_preserves_group_boundaries():
    module = _load_patch_module()
    args = module.ModelArgs.from_dict(
        _minimal_config(
            q_lora_rank=16,
            index_compress_ratio=4,
            index_topk=8,
            index_n_heads=2,
            index_head_dim=16,
        )
    )
    indexer = module.CSAIndexer(args)
    x = mx.zeros((1, 13, args.hidden_size))
    query = mx.zeros((1, 2, 13, 12))
    key = mx.zeros((1, 1, 13, 12))
    key[:, :, 9:, :8] = 3
    mask = module.create_attention_mask(x, return_array=True)
    mask[-1, 0] = False

    output = indexer(x, x[..., :16], query, key, None, mask, 0, 1.0)

    # [1:4] is a partial block, [4:8] and [8:12] spend the budget,
    # and token 12 is the tail. All twelve visible keys contribute.
    assert mx.array_equal(output[:, :, -1], mx.ones((1, 2, 8)))


@pytest.mark.parametrize("lengths", [[1, 3], [0, 3]])
def test_kda_partial_rollback_preserves_padded_state(lengths):
    module = _load_patch_module()
    mx.random.seed(217)
    model = module.Model(
        module.ModelArgs.from_dict(
            _minimal_config(
                index_compress_ratio=4,
                q_lora_rank=16,
                index_topk=8,
                index_n_heads=2,
                index_head_dim=16,
                first_k_dense_replace=2,
            )
        )
    )
    attention = model.layers[0].attention
    x = mx.random.normal((2, 8, 32), key=mx.random.key(1337))
    verified, reference = (module.ArraysCache(4) for _ in range(2))
    for cache in (verified, reference):
        mx.eval(attention(x[:, :4], cache=cache))
        cache.prepare(lengths=lengths)

    mx.eval(attention(x[:, 4:7], cache=verified, n_confirmed=1))
    assert model.mtp_partial_rollback([verified, module.KVCache()], 0, 2)
    mx.eval(attention(x[:, 4:5], cache=reference))

    assert all(
        mx.allclose(actual, expected, atol=1e-6).item()
        for actual, expected in zip(verified.cache, reference.cache, strict=True)
    )
    assert verified.lengths.tolist() == [length - 1 for length in lengths]
    assert mx.allclose(
        attention(x[:, 7:], cache=verified), attention(x[:, 7:], cache=reference),
        atol=1e-6,
    )


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_dspark_rollback_replays_only_the_kept_kda_state(monkeypatch):
    h = _load_patch_module()
    args = h.ModelArgs.from_dict(
        _minimal_config(
            hidden_size=512,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=128,
            short_conv_kernel_size=4,
            kda_safe_gate=True,
            kda_lower_bound=-5.0,
            index_compress_ratio=4,
            q_lora_rank=16,
            index_topk=8,
            index_n_heads=2,
            index_head_dim=16,
        )
    )
    layer = h.DecoderLayer(args, 0)
    att = layer.attention
    att.set_dtype(mx.bfloat16)
    nn.quantize(
        att,
        group_size=64,
        bits=8,
        class_predicate=lambda name, mod: (
            isinstance(mod, nn.Linear) and name != "b_proj"
        ),
    )
    att.eval()
    calls = []
    step = h.bailing_kda_decode_step

    def capture(proj, *args, **kwargs):
        result = step(proj, *args, **kwargs)
        if result is not None and not kwargs["compute_y"]:
            calls.append(proj.shape[1])
        return result

    monkeypatch.setattr(h, "bailing_kda_decode_step", capture)
    model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    a, b = h.ArraysCache(size=4), h.ArraysCache(size=4)
    x = mx.random.normal((1, 23, 512), key=mx.random.key(217)).astype(mx.bfloat16)
    for cache in (a, b):
        mx.eval(att(x[:, :5], cache=cache), cache.state)
    for j, keep in enumerate((1, 2, 3, 4, 5)):
        block = x[:, 5 + j : 11 + j]
        output = att(block, cache=a, n_confirmed=1, verify=True)
        assert h.Model.mtp_partial_rollback(model, [a], keep - 1, 5)
        expected = mx.concatenate(
            [att(row, cache=b) for row in mx.split(block[:, :keep], keep, axis=1)],
            axis=1,
        )
        assert mx.array_equal(output[:, :keep], expected)
        for actual, ref in zip(a.cache, b.cache, strict=True):
            assert mx.array_equal(actual, ref)
    assert calls == [1, 2, 3, 4, 5]


def test_mtp_head_loads_from_nextn_layer(mtp_active):
    bailing_hybrid = _load_patch_module()
    config = _mtp_config()
    args = bailing_hybrid.ModelArgs.from_dict(config)
    source = bailing_hybrid.Model(args)
    checkpoint = _checkpoint_weights(source, config)

    model = bailing_hybrid.Model(args)
    model.load_weights(list(model.sanitize(dict(checkpoint)).items()), strict=True)
    expected = dict(tree_flatten(source.parameters()))
    loaded = dict(tree_flatten(model.parameters()))
    assert loaded.keys() == expected.keys()
    assert all(mx.array_equal(loaded[key], expected[key]) for key in expected)

    # Published exports may declare the nextn layer without its weights.
    stripped = bailing_hybrid.Model(args)
    weights = {
        k: v for k, v in checkpoint.items() if not k.startswith("model.layers.4.")
    }
    stripped.load_weights(list(stripped.sanitize(weights).items()), strict=True)
    assert not hasattr(stripped, "mtp")
    assert stripped._omlx_mtp_decode_enabled is False


def test_sanitize_accepts_conv1d_weights_in_channels_kernel_one_layout():
    bailing_hybrid = _load_patch_module()
    config = _minimal_config()
    args = bailing_hybrid.ModelArgs.from_dict(config)
    source = bailing_hybrid.Model(args)
    checkpoint = _checkpoint_weights(source, config)
    conv_keys = [key for key in checkpoint if key.endswith("_conv1d.weight")]
    assert len(conv_keys) == 3
    for key in conv_keys:
        checkpoint[key] = checkpoint[key].swapaxes(1, 2)

    model = bailing_hybrid.Model(args)
    model.load_weights(list(model.sanitize(dict(checkpoint)).items()), strict=True)

    expected = dict(tree_flatten(source.parameters()))
    loaded = dict(tree_flatten(model.parameters()))
    assert loaded.keys() == expected.keys()
    assert all(mx.array_equal(loaded[key], expected[key]) for key in expected)


def test_lightning_mtp_generation_matches_greedy_decoding(mtp_active, monkeypatch):
    bailing_hybrid = _load_patch_module()
    batch_generator.apply()
    set_mtp_depth(3, fixed=True)
    mx.random.seed(5)
    model = bailing_hybrid.Model(
        bailing_hybrid.ModelArgs.from_dict(_mtp_config(head_dim=32))
    )
    rollbacks = []
    real_rollback = bailing_hybrid.Model.mtp_partial_rollback

    def counted(self, cache, accepted, num_drafts):
        rollbacks.append(accepted)
        return real_rollback(self, cache, accepted, num_drafts)

    monkeypatch.setattr(bailing_hybrid.Model, "mtp_partial_rollback", counted)
    prompt = [3, 4, 5, 6, 7, 8, 9, 10, 11]
    expected, cache = [], model.make_cache()
    # The generator prefills prompt[:-1] in steps of 4.
    for start in range(0, len(prompt) - 1, 4):
        model(mx.array([prompt[start : min(start + 4, len(prompt) - 1)]]), cache=cache)
    ids = mx.array([prompt[-1:]])
    for _ in range(24):
        token = int(mx.argmax(model(ids, cache=cache)[0, -1]).item())
        expected.append(token)
        ids = mx.array([[token]])

    generator = BatchGenerator(
        model,
        max_tokens=24,
        prefill_step_size=4,
        sampler=lambda logits: mx.argmax(logits, -1),
    )
    result = []
    try:
        generator.insert([prompt])
        for _ in range(96):
            _, responses = generator.next()
            result.extend(response.token for response in responses)
            if len(result) >= 24:
                break
    finally:
        generator.close()

    assert rollbacks, "verify cycles must reject and roll back random drafts"
    assert result[:24] == expected


def test_oq_preserves_ling_mtp_head(tmp_path, mtp_active):
    bailing_hybrid = _load_patch_module()
    config = _mtp_config(hidden_size=64, intermediate_size=128)
    source_model = bailing_hybrid.Model(bailing_hybrid.ModelArgs.from_dict(config))
    source = tmp_path / "source"
    source.mkdir()
    mx.save_safetensors(
        str(source / "model.safetensors"), _checkpoint_weights(source_model, config)
    )
    (source / "config.json").write_text(json.dumps(config))

    output = tmp_path / "oQ4"
    quantize_oq_streaming(
        str(source),
        str(output),
        4,
        enhanced=False,
        preserve_mtp=True,
        sensitivity_map_override={i: i + 1.0 for i in range(4)},
    )
    maybe_apply_pre_load_patches(str(output))
    set_mtp_active(True)
    model, _ = load_model(output, strict=True)
    assert type(model.mtp[0].eh_proj) is nn.Linear
    assert isinstance(model.mtp[0].mlp.switch_mlp.gate_proj, QuantizedSwitchLinear)


def test_oqe_calibrates_mtp_head_on_the_served_hidden(mtp_active, monkeypatch):
    bailing_hybrid = _load_patch_module()
    config = _mtp_config()
    model = bailing_hybrid.Model(bailing_hybrid.ModelArgs.from_dict(config))
    tokens = mx.random.randint(0, 100, (2, 12), key=mx.random.key(7))
    _, served = model(tokens, return_hidden=True)
    seen = []
    head = bailing_hybrid.MTPLayer.__call__

    def record(self, h, *args):
        seen.append(h)
        return head(self, h, *args)

    monkeypatch.setattr(bailing_hybrid.MTPLayer, "__call__", record)
    monkeypatch.setattr("omlx.oq._load_calibration_data", lambda *a, **kw: tokens)
    _collect_imatrix_from_model(
        model,
        object(),
        config,
        calib_dataset=_OQE_CALIB_DATASET,
        num_samples=2,
        seq_length=12,
    )
    assert mx.allclose(
        mx.concatenate(seen), served[:, :-1], rtol=1e-5, atol=1e-6
    ).item()


def test_kda_fused_in_proj_matches_unfused_and_preserves_parameters(mtp_active):
    bailing_hybrid = _load_patch_module()
    mx.random.seed(17)
    config = _minimal_config(
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        kv_lora_rank=16,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        short_conv_kernel_size=4,
        kda_safe_gate=True,
        kda_lower_bound=-5.0,
        num_nextn_predict_layers=1,
    )
    args = bailing_hybrid.ModelArgs.from_dict(config)

    def quant_pred(_p, m):
        return isinstance(m, nn.Linear) and m.weight.shape[-1] % 64 == 0

    fused_model = bailing_hybrid.Model(args)
    nn.quantize(fused_model, group_size=64, bits=8, class_predicate=quant_pred)
    fused_model.eval()
    mx.eval(fused_model.parameters())
    params_before = {
        k: (v.shape, v.dtype, mx.array(v))
        for k, v in tree_flatten(fused_model.parameters())
    }

    ref_model = bailing_hybrid.Model(args)
    nn.quantize(ref_model, group_size=64, bits=8, class_predicate=quant_pred)
    ref_model.load_weights([(k, v) for k, (_, _, v) in params_before.items()])
    ref_model.eval()
    mx.eval(ref_model.parameters())
    for layer in ref_model.layers:
        if not layer.is_global:
            layer.attention._fused_in_proj = lambda *_: None

    prompt = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
    verify_ids = mx.array([[7, 8, 9]], dtype=mx.int32)
    follow_ids = (
        mx.array([[10]], dtype=mx.int32),
        mx.array([[11]], dtype=mx.int32),
    )

    for accepted in (0, 1):
        c_fused = fused_model.make_cache()
        c_ref = ref_model.make_cache()

        assert mx.allclose(
            fused_model(prompt, cache=c_fused),
            ref_model(prompt, cache=c_ref),
            rtol=1e-4,
            atol=1e-4,
        ).item()
        assert mx.allclose(
            fused_model(verify_ids, cache=c_fused, n_confirmed=1),
            ref_model(verify_ids, cache=c_ref, n_confirmed=1),
            rtol=1e-4,
            atol=1e-4,
        ).item()
        assert fused_model.mtp_partial_rollback(c_fused, accepted, num_drafts=2)
        assert ref_model.mtp_partial_rollback(c_ref, accepted, num_drafts=2)
        for step_ids in follow_ids:
            assert mx.allclose(
                fused_model(step_ids, cache=c_fused),
                ref_model(step_ids, cache=c_ref),
                rtol=1e-4,
                atol=1e-4,
            ).item()

    kda = fused_model.layers[0].attention
    assert kda._fused_in_bank is not None
    params_after = dict(tree_flatten(fused_model.parameters()))
    assert set(params_after) == set(params_before)
    for key, (shape, dtype, expected) in params_before.items():
        actual = params_after[key]
        assert (actual.shape, actual.dtype) == (shape, dtype)
        assert mx.array_equal(actual, expected).item()

    x = mx.random.normal((1, 2, 64), key=mx.random.key(31))
    before_q = kda._fused_in_proj(x)[0][..., :64]
    kda.q_proj.weight = mx.zeros_like(kda.q_proj.weight)
    kda.q_proj.biases = mx.zeros_like(kda.q_proj.biases)
    after_q = kda._fused_in_proj(x)[0][..., :64]
    assert not mx.allclose(before_q, after_q).item()
    assert mx.allclose(after_q, kda.q_proj(x), rtol=1e-4, atol=1e-4).item()

    kda.b_proj = nn.QuantizedLinear.from_linear(
        nn.Linear(64, 2, bias=False), group_size=64, bits=4
    )
    assert kda._fused_in_proj(x) is None
    assert kda._fused_in_bank is None


@pytest.mark.skipif(
    mx.default_device() != mx.gpu or not mx.metal.is_available(),
    reason="needs Metal",
)
@pytest.mark.parametrize("batch_size", [1, 2])
def test_bailing_kda_decode_step_metal_matches_reference(batch_size):
    bailing_hybrid = _load_patch_module()
    heads, hd = 4, 128
    qkv = heads * hd
    config = _minimal_config(
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=heads,
        num_key_value_heads=heads,
        head_dim=hd,
        kv_lora_rank=64,
        qk_nope_head_dim=64,
        qk_rope_head_dim=32,
        v_head_dim=64,
        short_conv_kernel_size=4,
        kda_safe_gate=True,
        kda_lower_bound=-5.0,
    )
    args = bailing_hybrid.ModelArgs.from_dict(config)
    layer = bailing_hybrid.LinearAttention(args, layer_idx=0)
    layer.A_log = mx.random.normal((heads,), key=mx.random.key(11)) * 0.2
    layer.dt_bias = mx.random.normal((qkv,), key=mx.random.key(12)) * 0.1
    layer.o_norm.weight = mx.random.uniform(
        0.5, 1.5, (hd,), key=mx.random.key(13)
    ).astype(mx.bfloat16)
    for conv in (layer.q_conv1d, layer.k_conv1d, layer.v_conv1d):
        conv.weight = conv.weight.astype(mx.bfloat16)
    mx.eval(layer.parameters())

    pts = [qkv, 2 * qkv, 3 * qkv, 4 * qkv, 5 * qkv]

    def run_ref(p, st):
        x_q, x_k, x_v, f, g, beta = mx.split(p, pts, axis=-1)
        out_r, next_st = layer._process_chunk(x_q, x_k, x_v, f, beta, st, None, None)
        y_r = layer.o_norm(out_r, g.reshape(batch_size, p.shape[1], heads, hd)).reshape(
            batch_size, p.shape[1], qkv
        )
        return y_r, next_st

    def run_fused(p, st, compute_y=True):
        return bailing_kda_decode_step(
            p,
            layer.q_conv1d.weight,
            layer.k_conv1d.weight,
            layer.v_conv1d.weight,
            layer.A_log,
            layer.dt_bias,
            layer.o_norm.weight if compute_y else None,
            st,
            heads=heads,
            head_dim=hd,
            norm_eps=layer.o_norm.eps,
            lower_bound=layer.lower_bound,
            compute_y=compute_y,
        )

    state_ref = (None, None, None, None)
    state_fused = (None, None, None, None)
    prev_state_ref = (None, None, None, None)
    prev_state_fused = (None, None, None, None)

    for step, tokens in enumerate((1, 3, 4, 8)):
        proj = (
            mx.random.normal(
                (batch_size, tokens, 5 * qkv + heads),
                key=mx.random.key(20 + 10 * batch_size + step),
            )
            * 0.2
        ).astype(mx.bfloat16)
        y_ref, state_ref = run_ref(proj, state_ref)
        res = run_fused(proj, state_fused, compute_y=True)
        assert res is not None
        y_f, state_fused = res
        mx.eval(y_ref, y_f, *state_ref, *state_fused)
        assert mx.allclose(y_f, y_ref, rtol=1e-2, atol=2e-2).item()
        for sr, sf in zip(state_ref, state_fused):
            assert mx.allclose(sf, sr, rtol=1e-3, atol=1e-3).item()

        if tokens > 1:
            for keep in dict.fromkeys((1, tokens - 1)):
                _, st_ref_k = run_ref(proj[:, :keep], prev_state_ref)
                rep = run_fused(proj[:, :keep], prev_state_fused, compute_y=False)
                assert rep is not None and rep[0] is None
                st_f_k = rep[1]
                for sr, sf in zip(st_ref_k, st_f_k):
                    assert mx.allclose(sf, sr, rtol=1e-3, atol=1e-3).item()
                for follow in range(2):
                    f_proj = (
                        mx.random.normal(
                            (batch_size, 1, 5 * qkv + heads),
                            key=mx.random.key(200 + 20 * step + 4 * keep + follow),
                        )
                        * 0.2
                    ).astype(mx.bfloat16)
                    fy_ref, st_ref_k = run_ref(f_proj, st_ref_k)
                    f_res = run_fused(f_proj, st_f_k, compute_y=True)
                    assert f_res is not None
                    fy_f, st_f_k = f_res
                    mx.eval(fy_ref, fy_f, *st_ref_k, *st_f_k)
                    assert mx.allclose(fy_f, fy_ref, rtol=1e-2, atol=2e-2).item()
        prev_state_ref = state_ref
        prev_state_fused = state_fused


@pytest.mark.skipif(
    mx.default_device() != mx.gpu or not mx.metal.is_available(),
    reason="needs Metal",
)
@pytest.mark.parametrize("accepted", [None, 0, 2])
def test_kda_fused_decode_model_matches_reference_with_rollback(
    accepted, mtp_active, monkeypatch
):
    bailing_hybrid = _load_patch_module()
    mx.random.seed(19)
    config = _mtp_config(
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        head_dim=128,
        short_conv_kernel_size=4,
        kda_safe_gate=True,
        kda_lower_bound=-5.0,
    )
    model = bailing_hybrid.Model(bailing_hybrid.ModelArgs.from_dict(config))

    def quant_pred(_p, m):
        return isinstance(m, nn.Linear) and m.weight.shape[-1] % 64 == 0

    nn.quantize(model, group_size=64, bits=8, class_predicate=quant_pred)
    model.set_dtype(mx.bfloat16)
    model.eval()
    mx.eval(model.parameters())

    prompt = mx.array([[3, 5, 7, 9, 11, 13, 15, 17, 19, 21]], dtype=mx.int32)
    block = mx.array([[23, 29, 31, 37]], dtype=mx.int32)

    def run():
        cache = model.make_cache()
        model(prompt, cache=cache)
        if accepted is None:
            outputs = [model(block[:, :1], cache=cache), model(block, cache=cache)]
        else:
            model(block, cache=cache, return_hidden=True, n_confirmed=1)
            assert model.mtp_partial_rollback(cache, accepted, num_drafts=3)
            outputs = [
                model(mx.array([[tok]], dtype=mx.int32), cache=cache)
                for tok in (41, 43)
            ]
        states = [
            s
            for c in cache
            if not isinstance(c, bailing_hybrid.KVCache)
            for s in c.cache
        ]
        mx.eval(outputs, states)
        return outputs, states

    calls = []
    real_step = bailing_hybrid.bailing_kda_decode_step

    def counted_step(*args, **kwargs):
        calls.append(kwargs.get("compute_y", True))
        return real_step(*args, **kwargs)

    monkeypatch.setattr(bailing_hybrid, "bailing_kda_decode_step", counted_step)
    fused = run()
    assert True in calls
    if accepted is not None:
        assert False in calls

    monkeypatch.setattr(bailing_hybrid, "bailing_kda_decode_step", lambda *a, **k: None)
    reference = run()

    for actual, expected in zip(fused[0] + fused[1], reference[0] + reference[1]):
        assert actual.shape == expected.shape
        assert mx.allclose(actual, expected, rtol=2e-2, atol=2e-2).item()
