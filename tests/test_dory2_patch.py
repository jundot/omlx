# SPDX-License-Identifier: Apache-2.0
"""Dory2.0 arithmetic, loop caches and checkpoint loading."""

import functools
import json

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.generate import BatchGenerator, generate_step
from mlx_lm.models.cache import ArraysCache, BatchKVCache, KVCache
from mlx_lm.utils import load_model
from transformers import AutoConfig

from omlx import oq
from omlx.patches.dory2 import dory2_model
from omlx.patches.dory2.dory2_model import GatedDeltaProduct, Model, ModelArgs
from omlx.utils.model_loading import maybe_apply_pre_load_patches

TOKENS = [3, 1, 4, 1, 5, 9, 2, 6]

# Last-token logits of NVIDIA's own runtime (ggml-org/llama.cpp#32766) on the
# checkpoint that _write_checkpoint makes, by loop count.
NVIDIA_LOGITS = {
    1: """0.5291 -0.6236 -0.6143 1.6835 0.3870 -0.7894 -0.6202 -0.5581
          -0.3248 -0.2175 -1.7825 0.6883 0.7735 0.1467 -1.6308 0.8769""",
    4: """0.4506 -0.1521 -0.8568 1.4182 0.7936 -1.1856 -1.0066 -0.0968
          0.1661 0.7020 -1.4327 0.4595 0.5894 0.1042 -1.6064 0.9938""",
}


def small_config(**overrides):
    return {
        "model_type": "dory2",
        "architectures": ["Dory2ForCausalLM"],
        "hidden_act": "relu2",
        "vocab_size": 16,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 8,
        "layer_types": [
            "linear_attention",
            "mlp",
            "linear_attention",
            "full_attention",
            "mlp",
            "full_attention",
            "linear_attention",
            "mlp",
        ],
        "n_input_layers": 2,
        "n_recurrent_layers": 3,
        "n_output_layers": 3,
        "n_recurrent_loops": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 4,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 32,
        "linear_conv_kernel_dim": 4,
        "linear_num_householder": 3,
        "loop_conditioning_hidden_size": 8,
        "loop_conditioning_max_loops": 4,
        "loop_adapter_rank": 4,
        "loop_input_mixing": True,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": False,
        "max_position_embeddings": 128,
        **overrides,
    }


def _write_checkpoint(path, **overrides):
    """A tiny checkpoint in NVIDIA's layout, the same on every machine."""
    config = small_config(**overrides)
    shapes = {
        name: value.shape
        for name, value in tree_flatten(Model(ModelArgs.from_dict(config)).parameters())
    }
    rng = np.random.RandomState(0)
    weights = {}
    for name in sorted(shapes):
        shape = shapes[name]
        if name.endswith("conv1d.weight"):
            shape = (shape[0], shape[2], shape[1])
        value = rng.normal(size=shape) * (0.3 if len(shape) == 1 else shape[-1] ** -0.5)
        if "norm" in name:
            value += 1
        weights[name] = mx.array(value.astype(np.float32))
    mx.save_safetensors(str(path / "model.safetensors"), weights)
    (path / "config.json").write_text(json.dumps(config))


def _load(path, **overrides):
    _write_checkpoint(path, **overrides)
    maybe_apply_pre_load_patches(str(path))
    model, _ = load_model(path)
    return model


@pytest.mark.parametrize("loops", NVIDIA_LOGITS)
def test_checkpoint_matches_nvidia_logits(tmp_path, loops):
    model = _load(tmp_path, n_recurrent_loops=loops)
    logits = model(mx.array([TOKENS]))[0, -1]
    expected = np.array(NVIDIA_LOGITS[loops].split(), np.float32)
    np.testing.assert_allclose(np.array(logits), expected, atol=1e-3)
    config = AutoConfig.from_pretrained(tmp_path)
    assert config.layer_types == small_config()["layer_types"]


@pytest.mark.parametrize("loops", [1, 3])
def test_cached_steps_match_one_forward(tmp_path, loops):
    model = _load(tmp_path, n_recurrent_loops=loops)
    cache = model.make_cache()
    assert [type(c).__name__ for c in cache] == [
        "ArraysCache",
        *["ArraysCache", "KVCache"] * loops,
        "KVCache",
        "ArraysCache",
    ]
    tokens = mx.array([TOKENS])
    chunks = [tokens[:, :3], tokens[:, 3:7], tokens[:, 7:]]
    steps = mx.concatenate([model(chunk, cache=cache) for chunk in chunks], axis=1)
    np.testing.assert_allclose(np.array(steps), np.array(model(tokens)), atol=1e-4)


def test_padded_batch_matches_single_prompts(tmp_path):
    model = _load(tmp_path)
    prompts = [TOKENS, TOKENS[:1], TOKENS[2:] * 3]
    generator = BatchGenerator(model, max_tokens=6, prefill_step_size=5)
    uids = generator.insert(prompts)
    batched = {uid: [] for uid in uids}
    while any(len(tokens) < 6 for tokens in batched.values()):
        for response in generator.next()[1]:
            batched[response.uid].append(response.token)
    generator.close()
    for uid, prompt in zip(uids, prompts):
        single = generate_step(mx.array(prompt), model, max_tokens=6)
        assert batched[uid] == [token for token, _ in single]


def test_left_padding_does_not_reach_the_prompt(tmp_path):
    model = _load(tmp_path)
    cache = [
        (
            BatchKVCache([2])
            if isinstance(c, KVCache)
            else ArraysCache(2, left_padding=[2])
        )
        for c in model.make_cache()
    ]
    padded = model(mx.array([[7, 7, *TOKENS]]), cache=cache)[:, 2:]
    single = model(mx.array([TOKENS]))
    np.testing.assert_allclose(np.array(padded), np.array(single), atol=1e-4)


def test_training_mode_matches_the_recurrence_and_its_gradients(monkeypatch):
    # The Metal kernel of the recurrence has no gradient.
    steps = functools.partial(dory2_model.gated_delta_update, use_kernel=False)
    monkeypatch.setattr(dory2_model, "gated_delta_update", steps)
    mx.random.seed(0)
    args = ModelArgs.from_dict(small_config())
    layer = GatedDeltaProduct(args)
    x = mx.random.normal((1, 30, args.hidden_size))
    cotangent = mx.random.normal(x.shape)

    def recurrence(x):
        cache = ArraysCache(size=2)
        return mx.concatenate(
            [layer(token, None, cache) for token in mx.split(x, 30, 1)], 1
        )

    expected = mx.vjp(recurrence, [x], [cotangent])
    layer.train()
    actual = mx.vjp(layer, [x], [cotangent])
    for (got,), (want,) in zip(actual, expected):
        np.testing.assert_allclose(np.array(got), np.array(want), atol=1e-5)


def test_training_mode_follows_changed_loop_weights(tmp_path):
    model = _load(tmp_path)
    tokens = mx.array([TOKENS])
    before = model(tokens)
    gate = model.layers[3].loop_conditioning.gate_head
    gate.bias = gate.bias + 1
    assert mx.array_equal(model(tokens), before)
    model.train()
    assert not mx.allclose(model(tokens), before, atol=1e-2)


@pytest.mark.parametrize(
    "override", [{"n_recurrent_loops": 0}, {"recurrent_kv_cache_mode": "last_loop"}]
)
def test_unsupported_loop_settings_are_rejected(override):
    with pytest.raises(ValueError, match="Dory2"):
        ModelArgs.from_dict(small_config(**override))


def test_oq_sanitizer_uses_the_dory2_model():
    name = "model.layers.0.mixer.conv1d.weight"
    sanitize = oq._build_model_sanitizer(small_config())
    assert sanitize({name: mx.zeros((304, 1, 4))})[name].shape == (304, 4, 1)


def test_oq_sensitivity_scores_every_layer(tmp_path, monkeypatch):
    config = small_config(
        hidden_size=64,
        intermediate_size=64,
        linear_value_head_dim=16,
        loop_conditioning_hidden_size=64,
        loop_adapter_rank=64,
    )
    model = _load(tmp_path, **config)
    tokens = mx.array([TOKENS])
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *args, **kwargs: tokens)
    scores = oq._measure_sensitivity_from_model(model, None, config, 4)
    assert sorted(scores) == list(range(8))
    assert min(scores.values()) > 0
    assert not model.training


def test_oqe_calibration_runs_every_loop(tmp_path, monkeypatch):
    model = _load(tmp_path)
    tokens = mx.array([TOKENS])
    embed, layers = oq._find_model_layers(model)
    h, _, state = oq._prepare_layer_inputs(model, layers, tokens, embed(tokens))
    for step, layer in enumerate(layers):
        h, aux = oq._forward_layer_result(layer, h, None, state, layer_idx=step)
        oq._commit_layer_forward_aux(state, step, aux)
    logits = model.lm_head(model.model.norm_f(h))
    np.testing.assert_allclose(np.array(logits), np.array(model(tokens)), atol=1e-5)

    monkeypatch.setattr(oq, "_load_calibration_data", lambda *args, **kwargs: tokens)
    entries, report = oq._collect_imatrix_from_model(
        model, None, small_config(), calib_dataset="", num_samples=1, seq_length=8
    )
    linears = {name for name, m in model.named_modules() if isinstance(m, nn.Linear)}
    assert set(entries) == linears
    assert report["skipped_layer_forwards"] == 0
