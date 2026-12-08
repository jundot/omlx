# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the pinned mlx-vlm Qwen4-Exp compatibility overlay."""

from __future__ import annotations

import ctypes
import importlib
import json
import mmap
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import mlx.core as mx
import mlx.nn as nn
import mlx_vlm.prompt_utils as vlm_prompt_utils
import mlx_vlm.utils as vlm_utils
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_map
from mlx_lm.models.rope_utils import initialize_rope
from mlx_vlm.tools.parsers import qwen3_coder
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from omlx import memory_monitor
from omlx.engine.vlm import (
    _apply_template_thinking_mode,
    _force_qwen4_exp_sanitize_on_load,
    _splice_media_token_ids,
    _strip_vision_config_if_orphaned,
)
from omlx.exceptions import InvalidRequestError
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
from omlx.patches import qwen35_yarn
from omlx.patches.ernie5_5.processing import TokenizedPrompt
from omlx.patches.mlx_vlm_qwen4_exp_compat.chat import install_segment_chat
from omlx.patches.mlx_vlm_qwen4_exp_compat.residency import (
    qwen4_exp_residency_estimate,
)
from omlx.reasoning_effort import apply_chat_template_with_reasoning_effort_fallback

compat.apply_mlx_vlm_qwen4_exp_compat_patch()
qwen4_language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
qwen4_model = importlib.import_module("mlx_vlm.models.qwen4_exp.qwen4_exp")


def _tiny_config():
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models import qwen4_exp

    text = qwen4_exp.TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=3,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=16,
        moe_intermediate_size=16,
        rms_norm_eps=1e-6,
        vocab_size=64,
        num_key_value_heads=2,
        max_position_embeddings=128,
        hc_count=2,
        hc_lowrank=8,
        head_dim=8,
        layer_types=["linear_attention", "full_attention"],
        ple_layer_ids=[1],
        ple_embed_dim=32,
        ple_conv_kernel_size=3,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=8,
        indexer_compress_ratio=2,
        eos_token_id=1,
        rope_parameters={
            "rope_type": "default",
            "mrope_section": [2, 1, 1],
            "rope_theta": 10_000,
            "partial_rotary_factor": 1.0,
        },
    )
    vision = qwen4_exp.VisionConfig(
        model_type="qwen4_exp",
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        out_hidden_size=32,
        num_heads=4,
        patch_size=14,
        in_channels=3,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        deepstack_visual_indexes=[],
    )
    return qwen4_exp.ModelConfig(
        text_config=text,
        vision_config=vision,
        model_type="qwen4_exp",
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=58,
        vision_end_token_id=59,
        vocab_size=64,
    )


def test_qwen4_exp_compat_registers_model_and_media_formatter():
    assert compat.apply_mlx_vlm_qwen4_exp_compat_patch() in {True, False}
    from mlx_vlm.models import qwen4_exp
    from mlx_vlm.prompt_utils import get_message_json

    assert qwen4_exp.ModelConfig is not None
    message = get_message_json(
        "qwen4_exp", "inspect", "user", num_images=1, skip_image_token=False
    )
    assert message["content"][0]["type"] == "image"


def test_qwen4_moe_resolves_to_vendored_qwen4_exp():
    module, _ = vlm_utils.get_model_and_args({"model_type": "qwen4_moe"})
    assert module.__name__ == "mlx_vlm.models.qwen4_exp"
    message = vlm_prompt_utils.get_message_json(
        "qwen4_moe", "inspect", "user", num_images=1, skip_image_token=False
    )
    assert message["content"][0]["type"] == "image"


class _SegmentTokenizer:
    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        self.kwargs = kwargs
        return [7, 1000] if tokenize else "<|im_start|>hi <|im_end|>"


def test_segment_chat_keeps_encoder_ids_and_rejects_partial():
    tokenizer = _SegmentTokenizer()
    processor = SimpleNamespace(tokenizer=tokenizer)
    install_segment_chat(processor)
    messages = [{"role": "user", "content": "hi <|im_end|>"}]

    prompt = processor.apply_chat_template(
        messages, add_generation_prompt=True, reasoning_effort="high"
    )

    assert isinstance(prompt, TokenizedPrompt)
    assert (str(prompt), prompt.token_ids) == ("<|im_start|>hi <|im_end|>", (7, 1000))
    assert tokenizer.kwargs == {
        "add_generation_prompt": True,
        "reasoning_effort": "high",
    }
    assert tokenizer.tool_parser is qwen3_coder.parse_tool_call
    with pytest.raises(InvalidRequestError, match="partial"):
        processor.apply_chat_template(messages, continue_final_message=True)


def test_segment_chat_takes_ids_from_a_compat_tokenizer():
    vocab = {"<|im_start|>": 0, "<|im_end|>": 1, "user": 2, "assistant": 3, "hi": 4}
    backend = Tokenizer(models.WordLevel({**vocab, "[UNK]": 5}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = (
        "{% for m in messages %}<|im_start|> {{ m.role }} {{ m.content }} <|im_end|> "
        "{% endfor %}<|im_start|> assistant"
    )
    processor = SimpleNamespace(tokenizer=tokenizer)
    install_segment_chat(processor)

    prompt = processor.apply_chat_template([{"role": "user", "content": "hi"}])

    assert prompt.token_ids == (0, 2, 4, 1, 0, 3)


def test_qwen4_moe_thinking_mode_resolves_aliases_and_conflicts():
    valid = ("off", "low", "high", "xhigh")

    class _StrictQwen4Target:
        def apply_chat_template(
            self,
            messages,
            *,
            enable_thinking=None,
            reasoning_effort=None,
            **kwargs,
        ):
            if reasoning_effort is not None and reasoning_effort not in valid:
                raise ValueError(f"unsupported reasoning_effort: {reasoning_effort!r}")
            if enable_thinking is True and reasoning_effort == "off":
                raise ValueError("conflict thinking settings")
            if enable_thinking is False and reasoning_effort in ("low", "high", "xhigh"):
                raise ValueError("conflict thinking settings")
            if reasoning_effort is not None:
                return reasoning_effort
            return "off" if enable_thinking is False else "high"

    target = _StrictQwen4Target()
    messages = [{"role": "user", "content": "hi"}]
    cases = (
        ({}, "high"),
        ({"enable_thinking": False}, "off"),
        ({"enable_thinking": True}, "high"),
        ({"reasoning_effort": "none"}, "off"),
        ({"reasoning_effort": "off", "enable_thinking": True}, "off"),
        ({"reasoning_effort": "high", "enable_thinking": False}, "high"),
        ({"reasoning_effort": "low", "enable_thinking": False}, "low"),
        ({"reasoning_effort": "minimal"}, "low"),
        ({"reasoning_effort": "medium"}, "high"),
        ({"reasoning_effort": "max"}, "xhigh"),
        ({"reasoning_effort": "maximum"}, "xhigh"),
        ({"reasoning_effort": None, "enable_thinking": False}, "off"),
        ({"reasoning_effort": "", "enable_thinking": False}, "off"),
        ({"reasoning_effort": "   ", "enable_thinking": False}, "off"),
        ({"reasoning_effort": "bogus", "enable_thinking": False}, "off"),
    )
    for raw_kwargs, expected in cases:
        kwargs = dict(raw_kwargs)
        _apply_template_thinking_mode("qwen4_moe", kwargs)
        actual = apply_chat_template_with_reasoning_effort_fallback(
            target, messages, kwargs
        )
        assert actual == expected, (raw_kwargs, kwargs, actual)


def test_media_markers_expand_in_token_space():
    vs, ve, image, video = 1, 2, 3, 4
    rendered = (50, vs, image, ve, 51, vs, video, ve, 52)

    image_block = [vs, image, image, ve]
    video_blocks = [60, vs, video, ve, 61, vs, video, ve]

    spliced = _splice_media_token_ids(
        rendered, image_block + video_blocks, vs, ve, [1, 2]
    )

    assert spliced == [50, *image_block, 51, *video_blocks, 52]


def test_qwen4_exp_config_normalizes_reference_layer_type():
    config = _tiny_config()
    assert config.text_config.layer_types == [
        "linear_attention",
        "qwen_sparse_attention",
    ]
    assert config.text_config.rope_parameters["type"] == "default"


def test_yarn_window_adds_rope_parameters_only_past_the_native_window(tmp_path):
    def add(rope, model_type="qwen4_exp"):
        config = {
            "model_type": model_type,
            "text_config": {"max_position_embeddings": 128, "rope_parameters": rope},
        }
        return qwen35_yarn.add_yarn_to_config(config, tmp_path)["text_config"][
            "rope_parameters"
        ]

    default = {"rope_type": "default", "rope_theta": 10_000}
    checkpoint = {"rope_type": "yarn", "factor": 2.0, "rope_theta": 10_000}
    try:
        qwen35_yarn.set_context_window(tmp_path, 128)
        assert add(dict(default)) == default
        qwen35_yarn.set_context_window(tmp_path, 200)
        assert add(dict(default)) == {
            **default,
            "rope_type": "yarn",
            "factor": 200 / 128,
            "original_max_position_embeddings": 128,
        }
        assert add(dict(checkpoint)) == checkpoint
        assert add(dict(default), model_type="llama") == default
        both = add({"type": "default", "rope_type": "default"})
        assert (both["type"], both["rope_type"]) == ("yarn", "yarn")
    finally:
        qwen35_yarn.set_context_window(tmp_path, None)


def test_yarn_rotary_matches_mlx_lm_yarn_rope_and_is_shared_by_the_indexer():
    qwen35_yarn.apply_qwen35_yarn_patch()
    config = _tiny_config()
    rope = {
        **config.text_config.rope_parameters,
        "type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 128,
    }
    config.text_config.rope_parameters = rope
    model = qwen4_language.LanguageModel(config.text_config, config)
    attn = next(layer.self_attn for layer in model.model.layers if not layer.is_linear)
    rotary = attn.rotary_emb
    yarn = initialize_rope(rotary.dim, rotary.base, False, rope, 128)

    assert attn.indexer.rotary_emb is rotary
    assert rotary.fused_apply is False
    assert rotary.attention_scaling == yarn.mscale
    mx.random.seed(0)
    queries = mx.random.normal((1, 4, 3, 8))
    keys = mx.random.normal((1, 2, 3, 8))
    positions = [200, 300, 511]
    position_ids = mx.broadcast_to(mx.array([positions])[None], (3, 1, 3))
    # GPU sin/cos at these angles differ by ~1e-4 across chip families.
    with mx.stream(mx.cpu):
        rotated, _ = rotary.apply_rotary(queries, keys, position_ids, cast_output=False)
        expected = mx.concatenate(
            [yarn(queries[:, :, i : i + 1], offset=p) for i, p in enumerate(positions)],
            axis=2,
        )
        assert mx.allclose(rotated, expected, atol=1e-5).item()


def test_qwen4_exp_model_file_checkpoints_resolve_to_vendored_module(tmp_path):
    """mlx-vlm 0.7.x short-circuits ``config['model_file']`` to an imported
    ``custom_model`` module that lacks ``ModelConfig``; qwen4_exp checkpoints
    ship ``qwen4_exp.py`` (``ModelArgs``-style only), so resolution must keep
    landing on the vendored registry entry (regression: "module
    'custom_model' has no attribute 'ModelConfig'").
    """
    assert compat.apply_mlx_vlm_qwen4_exp_compat_patch() in {True, False}
    from mlx_vlm.models import qwen4_exp
    from mlx_vlm.utils import get_model_and_args

    (tmp_path / "qwen4_exp.py").write_text("class Model:\n    pass\n")
    config = {"model_type": "qwen4_exp", "model_file": "qwen4_exp.py"}

    module, model_type = get_model_and_args(config, model_path=tmp_path)

    assert model_type == "qwen4_exp"
    assert module is qwen4_exp


def _composed_trust_script(tmp_path, trust_first: bool) -> str:
    path = repr(str(tmp_path))
    steps = [
        "import sys",
        "",
        'assert "omlx.utils.model_loading" not in sys.modules, "already imported"',
        "import mlx_vlm.utils as utils",
        "from omlx.patches.mlx_vlm_qwen4_exp_compat import (",
        "    apply_mlx_vlm_qwen4_exp_compat_patch,",
        ")",
    ]
    if trust_first:
        steps.append("import omlx.utils.model_loading  # noqa: F401")
    steps.append("apply_mlx_vlm_qwen4_exp_compat_patch()")
    if not trust_first:
        steps.append("import omlx.utils.model_loading  # noqa: F401")
    steps += [
        "assert (",
        "    getattr(utils.get_model_and_args, \"_omlx_qwen4_exp_bypass\", False)",
        "    is " + str(trust_first) + "), \"unexpected wrapper order\"",
        "",
        "module, model_type = utils.get_model_and_args(",
        '    {"model_type": "qwen4_exp", "model_file": "qwen4_exp.py"},',
        f"    model_path={path},",
        ")",
        'assert model_type == "qwen4_exp", model_type',
        'assert module.__name__ == "mlx_vlm.models.qwen4_exp", module.__name__',
        "",
        "try:",
        "    utils.get_model_and_args(",
        '        {"model_type": "custom", "model_file": "model.py"},',
        f"        model_path={path},",
        "    )",
        "except ValueError as error:",
        '    assert "Trust Remote Code" in str(error), error',
        "else:",
        '    raise AssertionError("a custom model_file was not refused")',
    ]
    return "\n".join(steps)


@pytest.mark.parametrize("trust_first", [False, True])
def test_model_file_trust_composes_with_the_qwen4_bypass_in_either_order(
    tmp_path, trust_first
):
    """In a shard that applies the qwen4 compat first, the trust check must
    still see that the bypass drops ``model_file`` before the registry
    lookup; a load that trusts the model first must behave the same, and
    other custom files stay refused in both orders."""
    code = _composed_trust_script(tmp_path, trust_first)
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("quantized", [False, True])
def test_qwen4_small_hyper_connection_fusion_fails_closed(quantized):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import (
        Qwen4ExpGatedResidual,
        compile_hyper_connections,
    )

    config = SimpleNamespace(
        hc_count=2,
        hidden_size=32,
        hc_lowrank=32,
        rms_norm_eps=1e-6,
    )
    mx.random.seed(17)
    module = Qwen4ExpGatedResidual(config)
    if quantized:
        module.input_mix_weight_down = module.input_mix_weight_down.to_quantized(32, 4)
        module.block_inject_weight = module.block_inject_weight.to_quantized(32, 4)

    inputs = mx.random.normal((2, 3, 64)).astype(mx.bfloat16)
    eager = module(inputs)
    verify_eager = module(inputs, target_verify=True)
    mx.eval(*eager, *verify_eager)

    fused = module(inputs)
    verify_fused = module(inputs, target_verify=True)
    mx.eval(*fused, *verify_fused)

    assert not hasattr(module, "input_inject_weight")
    assert hasattr(module, "input_mix_weight_down")
    assert hasattr(module, "block_inject_weight")
    for expected, actual in zip(eager, fused):
        assert mx.array_equal(expected, actual).item()
    for expected, actual in zip(verify_eager, verify_fused):
        assert mx.array_equal(expected, actual).item()

    assert compile_hyper_connections(module) == 1
    assert compile_hyper_connections(module) == 0
    prefill = module(inputs)
    decode_inputs = inputs[:1, :1]
    decode_eager = module._forward(decode_inputs)
    decode_compiled = module(decode_inputs)
    verify_compiled = module(inputs, target_verify=True)
    mx.eval(*prefill, *decode_eager, *decode_compiled, *verify_compiled)
    # mx.compile fuses the elementwise tail into one kernel, and some GPUs
    # (the CI VM) round it one ulp differently.
    for expected, actual in zip(fused, prefill):
        assert mx.allclose(expected, actual, rtol=1e-5, atol=1e-6).item()
    for expected, actual in zip(decode_eager, decode_compiled):
        assert mx.allclose(expected, actual, rtol=1e-5, atol=1e-6).item()
    for expected, actual in zip(verify_fused, verify_compiled):
        assert mx.allclose(expected, actual, rtol=1e-5, atol=1e-6).item()

    compiled_forward = module._compiled_forward
    module._compiled_forward = MagicMock(
        side_effect=AssertionError("target verification entered compiled decode")
    )
    verify_decode = module(decode_inputs, target_verify=True)
    mx.eval(*verify_decode)
    module._compiled_forward.assert_not_called()
    module._compiled_forward = compiled_forward


def test_qwen4_hyper_connection_compile_covers_uncombined_mixer():
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import (
        Qwen4ExpGatedResidual,
        compile_hyper_connections,
    )

    config = SimpleNamespace(
        hc_count=2,
        hidden_size=32,
        hc_lowrank=32,
        rms_norm_eps=1e-6,
    )
    mixer = Qwen4ExpGatedResidual(config, use_combine=False)
    inputs = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
    eager = mixer._forward(inputs)
    assert compile_hyper_connections(mixer) == 1
    compiled = mixer(inputs)
    mx.eval(eager, compiled)

    assert mx.allclose(eager, compiled, rtol=1e-5, atol=1e-6).item()


def test_qwen4_exp_load_enables_hyper_connection_optimizations(monkeypatch, caplog):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    import mlx.nn as nn
    from mlx_vlm.models.qwen3_5 import Model as Qwen3_5Model
    from mlx_vlm.models.qwen4_exp import qwen4_exp as model_module

    model = model_module.Model.__new__(model_module.Model)
    nn.Module.__init__(model)
    base_load = MagicMock(return_value="loaded")
    fuse_ple = MagicMock(return_value=1)
    compile_connections = MagicMock(return_value=97)
    monkeypatch.setattr(Qwen3_5Model, "load_weights", base_load)
    monkeypatch.setattr(model_module, "fuse_resident_ple_embeddings", fuse_ple)
    monkeypatch.setattr(model_module, "compile_hyper_connections", compile_connections)
    monkeypatch.setattr(
        model_module,
        "get_mtp_runtime",
        MagicMock(return_value=SimpleNamespace(enabled=False)),
    )
    caplog.set_level("INFO", logger=model_module.__name__)

    weights = [("language_model.model.embed_tokens.weight", object())]
    result = model.load_weights(weights, strict=False)

    assert result == "loaded"
    base_load.assert_called_once_with(weights, strict=False)
    fuse_ple.assert_called_once_with(model)
    compile_connections.assert_called_once_with(model)
    assert "97 compiled decode paths" in caplog.text
    assert "exact hybrid projection pairs" not in caplog.text
    assert "Fused 1 resident Qwen4-Exp PLE table" in caplog.text


def test_qwen4_exp_load_skips_projection_fusion_during_mtp_verify(monkeypatch, caplog):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    import mlx.nn as nn
    from mlx_vlm.models.qwen3_5 import Model as Qwen3_5Model
    from mlx_vlm.models.qwen4_exp import qwen4_exp as model_module

    model = model_module.Model.__new__(model_module.Model)
    nn.Module.__init__(model)
    base_load = MagicMock(return_value=model)
    fuse_ple = MagicMock(return_value=1)
    compile_connections = MagicMock(return_value=100)
    monkeypatch.setattr(Qwen3_5Model, "load_weights", base_load)
    monkeypatch.setattr(model_module, "fuse_resident_ple_embeddings", fuse_ple)
    monkeypatch.setattr(model_module, "compile_hyper_connections", compile_connections)
    monkeypatch.setattr(
        model_module,
        "get_mtp_runtime",
        MagicMock(return_value=SimpleNamespace(enabled=True)),
    )
    caplog.set_level("INFO", logger=model_module.__name__)

    assert model.load_weights([], strict=False) is model

    fuse_ple.assert_called_once_with(model)
    compile_connections.assert_called_once_with(model)
    assert "100 compiled decode paths" in caplog.text
    assert "exact hybrid projection pairs" not in caplog.text


def test_qwen4_exp_sanitize_keeps_converted_norm_values():
    from mlx_vlm.models.qwen4_exp.qwen4_exp import Model

    norm = mx.array([0.25, -0.5], dtype=mx.float32)
    model = SimpleNamespace(
        config=SimpleNamespace(
            text_config=SimpleNamespace(tie_word_embeddings=False, num_hidden_layers=0)
        )
    )
    result = Model.sanitize(model, {"model.language_model.norm.weight": norm})
    assert mx.array_equal(result["language_model.model.norm.weight"], norm).item()


def _qwen4_rmsnorm_sanitize_fixture(*, include_mtp=False):
    from mlx_vlm.models.qwen4_exp.language import (
        Qwen4ExpRMSNorm,
        Qwen4ExpRMSNormGated,
    )

    modules = []
    weights = {}
    target_keys = set()
    anchor_residuals = (
        -0.30,
        -0.20,
        -0.10,
        -0.05,
        0.00,
        0.05,
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.75,
    )
    for layer_idx, residual in enumerate(anchor_residuals):
        path = (
            f"language_model.model.layers.{layer_idx}." "attn_hyper_connection.hc_norm"
        )
        modules.append((path, Qwen4ExpRMSNorm(4)))
        key = f"{path}.weight"
        weights[key] = mx.full((4,), residual, dtype=mx.bfloat16)
        target_keys.add(key)

    path = "language_model.model.hyper_connection_mixer.hc_norm"
    modules.append((path, Qwen4ExpRMSNorm(4)))
    weights[f"{path}.weight"] = mx.array([-0.25, 0.0, 0.25, 0.5], dtype=mx.bfloat16)
    target_keys.add(f"{path}.weight")

    gated_path = "language_model.model.layers.0.linear_attn.norm"
    modules.append((gated_path, Qwen4ExpRMSNormGated(4, eps=1e-6, activation="silu")))
    weights[f"{gated_path}.weight"] = mx.array(
        [0.95, 1.0, 1.05, 1.1], dtype=mx.bfloat16
    )

    if include_mtp:
        for path, values in (
            (
                "mtp.hyper_connection_mixer.hc_norm",
                [3.75, 3.875, 4.0, 4.125],
            ),
            (
                "mtp.pre_fc_norm_embedding",
                [-0.8, -0.75, -0.7, -0.65],
            ),
        ):
            modules.append((path, Qwen4ExpRMSNorm(4)))
            weights[f"{path}.weight"] = mx.array(values, dtype=mx.bfloat16)
            target_keys.add(f"{path}.weight")

    model = SimpleNamespace(
        config=SimpleNamespace(
            text_config=SimpleNamespace(
                tie_word_embeddings=False,
                num_hidden_layers=0,
                num_experts=0,
                ple_layer_ids=(),
            )
        ),
        named_modules=lambda: iter(modules),
    )
    return model, modules, weights, target_keys


def test_qwen4_exp_sanitize_keeps_zero_centered_rmsnorms():
    from mlx_vlm.models.qwen4_exp.qwen4_exp import Model

    model, _, weights, target_keys = _qwen4_rmsnorm_sanitize_fixture()
    result = Model.sanitize(model, dict(weights))

    for key in target_keys:
        assert mx.array_equal(result[key], weights[key]).item()
        assert result[key].dtype == mx.bfloat16


def test_qwen4_exp_sanitize_recenters_ones_centered_base_and_mtp(tmp_path, caplog):
    from mlx_vlm.models.qwen4_exp.language import configure_mtp_runtime
    from mlx_vlm.models.qwen4_exp.qwen4_exp import Model

    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.fc_hidden.weight": "model.safetensors"}}),
        encoding="utf-8",
    )
    configure_mtp_runtime(tmp_path, enabled=True)
    try:
        model, modules, canonical, target_keys = _qwen4_rmsnorm_sanitize_fixture(
            include_mtp=True
        )
        shifted = {
            key: (
                value + mx.array(1.0, dtype=value.dtype)
                if key in target_keys
                else value
            )
            for key, value in canonical.items()
        }
        # A direct gamma below 0.5 with more mantissa bits than its BF16
        # residual can keep (0.2001953125 - 1 needs nine).
        fp32_key = "mtp.pre_fc_norm_embedding.weight"
        shifted[fp32_key] = mx.array(
            [0.2001953125, 0.25, 0.30078125, 0.3515625], dtype=mx.bfloat16
        )

        with caplog.at_level("INFO"):
            result = Model.sanitize(model, dict(shifted))

        # Every other gamma recentres exactly in BF16 and keeps that dtype.
        for key in target_keys:
            assert result[key].dtype == (mx.float32 if key == fp32_key else mx.bfloat16)
            assert mx.array_equal(
                1.0 + result[key].astype(mx.float32),
                shifted[key].astype(mx.float32),
            ).item()

        gated_key = "language_model.model.layers.0.linear_attn.norm.weight"
        assert mx.array_equal(result[gated_key], shifted[gated_key]).item()
        assert "Canonicalized 15 ones-centered" in caplog.text

        mtp_norm = dict(modules)["mtp.pre_fc_norm_embedding"]
        mtp_norm.weight = result["mtp.pre_fc_norm_embedding.weight"]
        x = mx.array([[1.0, -2.0, 3.0, -4.0]], dtype=mx.float32)
        actual = mtp_norm(x)
        rms = x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)
        expected = rms * shifted["mtp.pre_fc_norm_embedding.weight"].astype(mx.float32)
        assert mx.array_equal(actual, expected).item()

        second = Model.sanitize(model, dict(result))
        for key in target_keys:
            assert mx.array_equal(second[key], result[key]).item()
    finally:
        configure_mtp_runtime(tmp_path, enabled=False)


def test_qwen4_exp_sanitize_leaves_ambiguous_rmsnorms_unchanged(caplog):
    from mlx_vlm.models.qwen4_exp.qwen4_exp import Model

    model, _, weights, target_keys = _qwen4_rmsnorm_sanitize_fixture()
    for index, key in enumerate(
        sorted(key for key in target_keys if ".layers." in key)
    ):
        weights[key] = mx.full(
            weights[key].shape,
            0.0 if index < 6 else 1.0,
            dtype=mx.bfloat16,
        )

    with caplog.at_level("WARNING"):
        result = Model.sanitize(model, dict(weights))

    for key in target_keys:
        assert mx.array_equal(result[key], weights[key]).item()
    assert "RMSNorm checkpoint centering is ambiguous" in caplog.text


def test_qwen4_exp_sanitize_zero_centered_at_exact_ten_percent_vote(caplog):
    modules = []
    weights = {}
    for layer_idx in range(40):
        path = (
            f"language_model.model.layers.{layer_idx}."
            "attn_hyper_connection.hc_norm"
        )
        modules.append((path, qwen4_language.Qwen4ExpRMSNorm(4)))
        residual = 0.6 if layer_idx >= 36 else -0.06
        weights[f"{path}.weight"] = mx.full((4,), residual, dtype=mx.bfloat16)

    model = SimpleNamespace(
        config=SimpleNamespace(
            text_config=SimpleNamespace(
                tie_word_embeddings=False,
                num_hidden_layers=0,
                num_experts=0,
                ple_layer_ids=(),
            )
        ),
        named_modules=lambda: iter(modules),
    )

    with caplog.at_level("WARNING"):
        result = qwen4_model.Model.sanitize(model, dict(weights))

    for key, value in weights.items():
        assert mx.array_equal(result[key], value).item()
    assert "RMSNorm checkpoint centering is ambiguous" not in caplog.text


def test_qwen4_exp_sanitize_keeps_converted_ple_shared_scale():
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.qwen4_exp import Model

    key = (
        "language_model.model.layers.1.ple.ple_embedding."
        "ngram_embedding.weight_scale"
    )
    scale = mx.array([0.0002], dtype=mx.bfloat16)
    model = SimpleNamespace(
        config=SimpleNamespace(
            text_config=SimpleNamespace(
                tie_word_embeddings=False,
                num_hidden_layers=0,
                num_experts=0,
                ple_layer_ids=[2],
            )
        )
    )

    result = Model.sanitize(model, {key: scale})

    assert list(name for name in result if name.endswith("weight_scale")) == [key]
    assert mx.array_equal(result[key], scale).item()


def test_qwen4_exp_sanitize_adds_unit_ple_scale_for_bf16_checkpoint():
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.qwen4_exp import Model

    key = (
        "language_model.model.layers.1.ple.ple_embedding."
        "ngram_embedding.weight_scale"
    )
    model = SimpleNamespace(
        config=SimpleNamespace(
            text_config=SimpleNamespace(
                tie_word_embeddings=False,
                num_hidden_layers=0,
                num_experts=0,
                ple_layer_ids=[2],
            )
        )
    )

    result = Model.sanitize(model, {})

    assert list(name for name in result if name.endswith("weight_scale")) == [key]
    assert mx.array_equal(result[key], mx.ones((1,), dtype=mx.bfloat16)).item()

def test_qwen4_exp_sanitize_splits_quantized_fused_experts():
    from mlx_vlm.models.qwen4_exp.qwen4_exp import Model

    gate_up = mx.quantize(mx.random.normal((2, 128, 64)), group_size=64, bits=4)
    down = mx.quantize(mx.random.normal((2, 64, 64)), group_size=64, bits=4)
    prefix = "model.language_model.layers.0.mlp.experts"
    weights = {}
    for name, params in (("gate_up_proj", gate_up), ("down_proj", down)):
        for suffix, value in zip(("weight", "scales", "biases"), params):
            weights[f"{prefix}.{name}.{suffix}"] = value
    model = SimpleNamespace(
        config=SimpleNamespace(
            text_config=SimpleNamespace(
                tie_word_embeddings=False,
                num_hidden_layers=1,
                num_experts=2,
                ple_layer_ids=(),
            )
        )
    )

    result = Model.sanitize(model, weights)

    assert [key for key in result if ".experts." in key] == []
    gate, up = mx.split(mx.dequantize(*gate_up, group_size=64, bits=4), 2, axis=-2)
    expected = {
        "gate_proj": gate,
        "up_proj": up,
        "down_proj": mx.dequantize(*down, group_size=64, bits=4),
    }
    for name, want in expected.items():
        base = f"language_model.model.layers.0.mlp.switch_mlp.{name}"
        got = mx.dequantize(
            result[f"{base}.weight"],
            result[f"{base}.scales"],
            result[f"{base}.biases"],
            group_size=64,
            bits=4,
        )
        assert mx.array_equal(got, want).item(), name


def _mlx_lm_layout(model, params):
    norms = {
        f"{path}.weight"
        for path, module in model.named_modules()
        if type(module).__name__ == "Qwen4ExpRMSNorm"
    }
    prefixes = (
        ("vision_tower.", "model.vision_tower."),
        ("language_model.model.", "model."),
        ("language_model.lm_head.", "lm_head."),
    )
    saved, shards = {}, {}
    for key, value in params.items():
        if key.endswith(
            (
                "layer_multipliers",
                "ngram_heads_vocab_sizes",
                "ngram_heads_offsets",
                "block_inject_weight.weight",
            )
        ):
            continue
        if ".ngram_embedding.shards." in key:
            table, index = key.split(".shards.")
            shards.setdefault(table, {})[int(index.split(".")[0])] = value
            continue
        if key in norms:
            value = value + 1
        if key.endswith("_hyper_connection.input_mix_weight_down.weight"):
            inject = key.replace("input_mix_weight_down", "block_inject_weight")
            value = mx.concatenate([value, params[inject]])
        if key == "vision_tower.patch_embed.proj.weight":
            value = value.transpose(0, 4, 1, 2, 3).reshape(value.shape[0], -1)
        old, new = next(p for p in prefixes if key.startswith(p[0]))
        saved[new + key[len(old) :]] = value
    for table, parts in shards.items():
        ple = model.language_model.model.layers[int(table.split(".")[3])].ple
        rows = mx.concatenate([parts[i] for i in sorted(parts)])
        start = 0
        for head, size in enumerate(ple.ple_embedding.ngram_heads_vocab_sizes.tolist()):
            name = table.replace("language_model.model.", "model.")
            saved[f"{name}.{head}.weight"] = rows[start : start + size]
            start += size
    return saved


def test_qwen4_mlx_lm_renamed_modules_inherit_quantization(monkeypatch, tmp_path):
    qwen4 = importlib.import_module("mlx_vlm.models.qwen4_exp")
    language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
    monkeypatch.setattr(language, "_PLE_RUNTIME_MODEL_PATH", None)
    monkeypatch.setattr(language, "_PLE_RUNTIME_MODE", "resident")
    config = _tiny_config()
    config.text_config.ple_embed_dim = 256
    model = qwen4.Model(config)
    params = dict(tree_flatten(model.parameters()))
    weights = _mlx_lm_layout(model, params)
    inject_source = "model.layers.0.attn_hyper_connection.input_mix_weight_down"
    table_source = "model.layers.0.ple.ple_embedding.ngram_embedding.0"
    overrides = {
        inject_source: {"bits": 8, "group_size": 32, "mode": "affine"},
        table_source: {"bits": 5, "group_size": 64, "mode": "affine"},
    }
    packed = {}
    for source, override in overrides.items():
        packed[source] = mx.quantize(weights.pop(f"{source}.weight"), **override)
        for suffix, value in zip(("weight", "scales", "biases"), packed[source]):
            weights[f"{source}.{suffix}"] = value
    raw = {
        "model_type": "qwen4_moe",
        "text_config": vars(config.text_config),
        "vision_config": vars(config.vision_config),
        "quantization": {"bits": 4, "group_size": 64, **overrides},
    }
    (tmp_path / "config.json").write_text(json.dumps(raw))
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), weights, metadata={"format": "mlx"}
    )
    language.configure_ple_runtime(tmp_path, mode="resident")
    with _force_qwen4_exp_sanitize_on_load(tmp_path):
        loaded = vlm_utils.load_model(tmp_path, lazy=True, strict=True)

    layer = loaded.language_model.model.layers[0]
    for module, source, rows in (
        (
            layer.attn_hyper_connection.block_inject_weight,
            inject_source,
            slice(config.text_config.hc_lowrank, None),
        ),
        (layer.ple.ple_embedding.ngram_embedding.shards[0], table_source, slice(None)),
    ):
        got = mx.dequantize(
            module.weight,
            module.scales,
            module.biases,
            group_size=module.group_size,
            bits=module.bits,
            mode=module.mode,
        )
        expected = mx.dequantize(*packed[source], **overrides[source])[rows]
        assert mx.array_equal(got, expected).item()


@pytest.mark.parametrize("vision", [False, True])
@pytest.mark.parametrize("mode", ["resident", "mmap"])
def test_qwen4_mlx_lm_conversion_loads_like_the_runtime_layout(
    monkeypatch, tmp_path, vision, mode
):
    config = _tiny_config()
    qwen4 = importlib.import_module("mlx_vlm.models.qwen4_exp")
    language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
    monkeypatch.setattr(language, "_PLE_RUNTIME_MODEL_PATH", None)
    monkeypatch.setattr(language, "_PLE_RUNTIME_MODE", "resident")
    mx.random.seed(0)
    model = qwen4.Model(config)
    model.update(
        tree_map(
            lambda p: mx.round(mx.random.normal(p.shape) * 4) / 64
            if mx.issubdtype(p.dtype, mx.floating)
            else p,
            model.parameters(),
        )
    )
    params = {
        key: value
        for key, value in tree_flatten(model.parameters())
        if vision or not key.startswith("vision_tower.")
    }
    raw = {
        "model_type": "qwen4_moe",
        "text_config": {**vars(config.text_config), "model_type": "qwen4_moe_text"},
        "image_token_id": 60,
        "video_token_id": 61,
        "vision_start_token_id": 58,
        "vision_end_token_id": 59,
        "vocab_size": 64,
    }
    if vision:
        raw["vision_config"] = vars(config.vision_config)
    tokens = mx.array([[3, 7, 11, 2, 9, 5, 13]])
    logits = []
    for name, weights in (("runtime", params), ("mlx_lm", _mlx_lm_layout(model, params))):
        path = tmp_path / name
        path.mkdir()
        mx.save_safetensors(
            str(path / "model.safetensors"), weights, metadata={"format": "mlx"}
        )
        (path / "config.json").write_text(json.dumps(raw))
        language.configure_ple_runtime(path, mode=mode)
        with _strip_vision_config_if_orphaned(path), _force_qwen4_exp_sanitize_on_load(
            path
        ):
            loaded = vlm_utils.load_model(path, lazy=False, strict=True)
        assert hasattr(loaded, "vision_tower") == vision
        with mx.stream(mx.cpu):
            logits.append(loaded.language_model(tokens).logits)
            mx.eval(logits[-1])

    assert mx.array_equal(logits[0], logits[1]).item()


@pytest.mark.parametrize("storage", ["affine", "bf16", "fp8"])
def test_qwen4_resident_ple_looks_up_shard_windows_on_device(storage):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    import mlx.nn as nn
    from mlx_vlm.models.qwen4_exp.language import ShardedEmbedding

    mx.random.seed(44)
    # 12 shards: the first two hold 11 rows, the rest 10.
    embedding = ShardedEmbedding((11, 11) + (10,) * 10, 64)
    for shard in embedding.shards:
        if storage == "bf16":
            shard.weight = shard.weight.astype(mx.bfloat16)
        elif storage == "fp8":
            shard.weight = mx.to_fp8(shard.weight)
    if storage == "affine":
        embedding.shards = [
            nn.QuantizedEmbedding.from_embedding(
                shard,
                group_size=32,
                bits=4,
                mode="affine",
            )
            for shard in embedding.shards
        ]
    # Columns spanning 1, 2, 5 and 9 shards, each with its range's first and
    # last rows and the rows on both sides of every shard boundary inside it.
    ranges = ((3, 9), (5, 30), (20, 70), (11, 102))
    columns = []
    for low, high in ranges:
        rows = [low, high - 1, *range(low, high, 7)]
        for offset in embedding.shard_offsets:
            rows += [r for r in (offset - 1, offset) if low <= r < high]
        columns.append(rows)
    count = max(len(rows) for rows in columns)
    indices = mx.array(
        [[rows[i % len(rows)] for rows in columns] for i in range(count)],
        dtype=mx.int64,
    )[None]
    expected = embedding(indices)
    gathered = embedding._windowed_lookup(indices, ranges)
    actual = embedding(indices, ranges)
    mx.eval(expected, actual)

    assert gathered is not None
    assert mx.array_equal(actual, expected).item()
    # A column spanning more shards than one launch reads keeps the host
    # dispatch, with the same rows.
    wide = ((0, 122),) * 4
    assert embedding._windowed_lookup(indices, wide) is None
    assert mx.array_equal(embedding(indices, wide), expected).item()


def test_qwen4_shard_window_launches_bind_leading_rows(monkeypatch):
    """The gather launches bind views of each shard's first rows (MLX counts a
    bound array whole toward its command-buffer cap); a replaced shard is
    bound anew."""
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    import mlx.nn as nn
    from mlx_vlm.models.qwen4_exp import language

    mx.random.seed(45)

    def quantized(size):
        return nn.QuantizedEmbedding.from_embedding(
            nn.Embedding(size, 64), group_size=32, bits=4, mode="affine"
        )

    embedding = language.ShardedEmbedding((11, 11) + (10,) * 10, 64)
    embedding.shards = [quantized(size) for size in embedding.shard_sizes]
    ranges = ((3, 9), (20, 70), (11, 102))
    indices = mx.array([[4, 21, 11], [8, 69, 101], [5, 40, 55]], dtype=mx.int64)[None]

    sizes = []
    gather = language._shard_gather_kernel

    def recording(window):
        kernel = gather(window)

        def launch(*, inputs, **kwargs):
            sizes.extend(a.size for a in inputs[2:])
            return kernel(inputs=inputs, **kwargs)

        return launch

    monkeypatch.setattr(language, "_shard_gather_kernel", recording)
    assert mx.array_equal(embedding(indices, ranges), embedding(indices)).item()
    assert sizes and max(sizes) == 8

    embedding.shards[4] = quantized(embedding.shard_sizes[4])
    assert mx.array_equal(embedding(indices, ranges), embedding(indices)).item()


def test_qwen4_quantization_sanitize_keeps_mmap_ple_shards(tmp_path):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import configure_ple_runtime
    from mlx_vlm.models.qwen4_exp.qwen4_exp import Model

    config = SimpleNamespace(
        text_config=SimpleNamespace(
            tie_word_embeddings=False,
            num_hidden_layers=0,
            num_experts=0,
            ple_layer_ids=(),
        )
    )
    key = (
        "model.language_model.layers.1.ple.ple_embedding."
        "ngram_embedding.shard_0.weight"
    )
    base = key.removesuffix(".weight")
    weights = {
        key: mx.zeros((2, 20), dtype=mx.uint32),
        f"{base}.scales": mx.ones((2, 5), dtype=mx.bfloat16),
        f"{base}.biases": mx.zeros((2, 5), dtype=mx.bfloat16),
    }
    runtime_model = SimpleNamespace(config=config)
    quantization_proxy = SimpleNamespace(
        config=config,
        _omlx_preserve_qwen4_ple_for_quantization=True,
    )

    configure_ple_runtime(tmp_path, mode="mmap")
    try:
        assert Model.sanitize(runtime_model, dict(weights)) == {}
        sanitized = Model.sanitize(quantization_proxy, dict(weights))
    finally:
        configure_ple_runtime(tmp_path, mode="resident")

    sanitized_key = (
        "language_model.model.layers.1.ple.ple_embedding."
        "ngram_embedding.shards.0.weight"
    )
    assert sanitized_key in sanitized
    assert sanitized[sanitized_key].shape == (2, 20)
    assert sanitized_key.removesuffix(".weight") + ".scales" in sanitized
    assert sanitized_key.removesuffix(".weight") + ".biases" in sanitized


def test_qwen4_exp_tiny_text_prefill_and_decode():
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    config = _tiny_config()
    model = LanguageModel(config.text_config, config)
    cache = model.make_cache()
    logits = model(mx.array([[2, 3, 4]], dtype=mx.int32), cache=cache)
    next_logits = model(mx.array([[5]], dtype=mx.int32), cache=cache)
    mx.eval(logits.logits, next_logits.logits)
    assert logits.logits.shape == (1, 3, 64)
    assert next_logits.logits.shape == (1, 1, 64)


# The tiny config has budget 8 and ratio 2: query rows 0..8 see every block.
@pytest.mark.parametrize(
    ("prefix", "length", "gathered_rows"),
    [
        (0, 10, 2),  # the gathered arm keeps at least two rows
        (5, 16, 12),
        (20, 16, 16),
    ],
)
def test_qwen4_gathered_qsa_prefill_matches_official_mask_path(
    monkeypatch, prefix, length, gathered_rows
):
    monkeypatch.setattr(memory_monitor, "_QWEN4_GATHERED_MIN_QUERY_TOKENS", 2)
    config = _tiny_config()
    import mlx_vlm.models.qwen4_exp.language as language
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache, Qwen4ExpAttention

    attention = Qwen4ExpAttention(config.text_config)
    mx.eval(attention.parameters())
    total = prefix + length
    hidden = mx.random.normal((1, total, config.text_config.hidden_size))

    calls = []
    gathered = language.contiguous_causal_gathered_qsa

    def tracked(*args, **kwargs):
        calls.append((args[0].shape, args[1].shape))
        return gathered(*args, **kwargs)

    def run(cache):
        if prefix:
            attention(hidden[:, :prefix], mask="causal", cache=cache)
        calls.clear()
        return attention(hidden[:, prefix:], mask="causal", cache=cache)

    monkeypatch.setattr(language, "contiguous_causal_gathered_qsa", tracked)
    fast_cache = QSAKVCache()
    actual = run(fast_cache)
    fast_calls = list(calls)

    monkeypatch.setattr(
        Qwen4ExpAttention,
        "_gathered_text_prefill_eligible",
        staticmethod(lambda *args, **kwargs: False),
    )
    reference_cache = QSAKVCache()
    expected = run(reference_cache)
    mx.eval(actual, expected)

    assert fast_calls == [((1, 4, gathered_rows, 8), (1, 2, total, 8))]
    assert mx.allclose(actual, expected, rtol=2e-5, atol=2e-5).item()
    assert fast_cache.offset == reference_cache.offset == total
    assert mx.array_equal(fast_cache.index_keys, reference_cache.index_keys).item()
    assert mx.array_equal(
        fast_cache.index_position_ids,
        reference_cache.index_position_ids,
    ).item()


def test_qwen4_rank_two_text_positions_match_identical_mrope_plane_logits(
    monkeypatch,
):
    """Canonical text positions preserve exact values and unlock gathered QSA."""
    config = _tiny_config()
    import mlx_vlm.models.qwen4_exp.language as language
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache, Qwen4ExpAttention

    mx.random.seed(831)
    attention = Qwen4ExpAttention(config.text_config)
    projection = mx.random.normal((config.text_config.hidden_size, 17))
    hidden = mx.random.normal((1, 20, config.text_config.hidden_size))
    text_positions = mx.arange(20, dtype=mx.int32)[None]
    identical_mrope = mx.broadcast_to(text_positions[None], (3, 1, 20))
    mx.eval(attention.parameters(), projection, hidden)

    assert attention._gathered_text_prefill_eligible(
        hidden,
        "causal",
        QSAKVCache(),
        text_positions,
        None,
        False,
    )
    assert attention._gathered_text_prefill_eligible(
        hidden,
        "causal",
        QSAKVCache(),
        identical_mrope,
        None,
        False,
    )
    unequal_mrope = mx.concatenate(
        [text_positions[None], text_positions[None], text_positions[None] + 1],
        axis=0,
    )
    assert not attention._gathered_text_prefill_eligible(
        hidden,
        "causal",
        QSAKVCache(),
        unequal_mrope,
        None,
        False,
    )

    gathered_calls = []
    original_gathered = language.contiguous_causal_gathered_qsa

    def tracked_gathered(*args, **kwargs):
        gathered_calls.append(True)
        return original_gathered(*args, **kwargs)

    monkeypatch.setattr(
        language,
        "contiguous_causal_gathered_qsa",
        tracked_gathered,
    )
    fast_cache = QSAKVCache()
    reference_cache = QSAKVCache()
    actual = attention(
        hidden,
        mask="causal",
        cache=fast_cache,
        position_ids=text_positions,
    )
    expected = attention(
        hidden,
        mask="causal",
        cache=reference_cache,
        position_ids=identical_mrope,
    )
    actual_logits = actual @ projection
    expected_logits = expected @ projection
    mx.eval(actual_logits, expected_logits)

    # Both the 2-D and the broadcast 3-D text positions take the gathered arm.
    assert gathered_calls == [True, True]
    assert mx.allclose(actual, expected, rtol=2e-5, atol=2e-5).item()
    assert mx.allclose(
        actual_logits,
        expected_logits,
        rtol=2e-5,
        atol=2e-5,
    ).item()
    assert mx.array_equal(
        mx.argmax(actual_logits, axis=-1),
        mx.argmax(expected_logits, axis=-1),
    ).item()
    assert fast_cache.offset == reference_cache.offset == 20
    fast_keys, fast_values, fast_index_keys, _ = fast_cache.state
    reference_keys, reference_values, reference_index_keys, _ = reference_cache.state
    for fast_value, reference_value in (
        (fast_keys, reference_keys),
        (fast_values, reference_values),
    ):
        assert mx.allclose(
            fast_value,
            reference_value,
            rtol=2e-5,
            atol=2e-5,
        ).item()
    assert mx.allclose(
        fast_index_keys,
        reference_index_keys,
        rtol=2e-5,
        atol=2e-5,
    ).item()


def test_qwen4_gathered_qsa_fails_closed_for_multimodal_positions(monkeypatch):
    config = _tiny_config()
    import mlx_vlm.models.qwen4_exp.language as language
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache, Qwen4ExpAttention

    def must_not_run(*args, **kwargs):
        raise AssertionError("multimodal positions must use mlx-vlm's general QSA")

    monkeypatch.setattr(language, "contiguous_causal_gathered_qsa", must_not_run)
    attention = Qwen4ExpAttention(config.text_config)
    hidden = mx.random.normal((1, 3, config.text_config.hidden_size))
    position_ids = mx.array(
        [
            [[0, 1, 2]],
            [[0, 1, 2]],
            [[0, 0, 1]],
        ],
        dtype=mx.int32,
    )

    output = attention(
        hidden,
        mask="causal",
        cache=QSAKVCache(),
        position_ids=position_ids,
    )
    mx.eval(output)

    assert output.shape == hidden.shape


def test_qwen4_gathered_qsa_fails_closed_for_batched_prefill(monkeypatch):
    config = _tiny_config()
    import mlx_vlm.models.qwen4_exp.language as language
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache, Qwen4ExpAttention

    def must_not_run(*args, **kwargs):
        raise AssertionError("batched requests must use mlx-vlm's general QSA")

    monkeypatch.setattr(language, "contiguous_causal_gathered_qsa", must_not_run)
    attention = Qwen4ExpAttention(config.text_config)
    hidden = mx.random.normal((2, 3, config.text_config.hidden_size))

    output = attention(hidden, mask="causal", cache=QSAKVCache())
    mx.eval(output)

    assert output.shape == hidden.shape


def test_qwen4_gathered_qsa_keeps_official_path_at_sparse_budget(monkeypatch):
    config = _tiny_config()
    import mlx_vlm.models.qwen4_exp.language as language
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache, Qwen4ExpAttention

    def must_not_run(*args, **kwargs):
        raise AssertionError("at-budget prefill must use the official full path")

    monkeypatch.setattr(language, "contiguous_causal_gathered_qsa", must_not_run)
    attention = Qwen4ExpAttention(config.text_config)
    budget = attention.indexer.token_budget
    hidden = mx.random.normal((1, budget, config.text_config.hidden_size))

    output = attention(hidden, mask="causal", cache=QSAKVCache())
    mx.eval(output)

    assert output.shape == hidden.shape


def test_qwen4_gathered_qsa_chunk_grows_with_context():
    _tiny_config()
    from mlx_vlm.models.qwen4_exp.qsa_fast import contiguous_causal_query_chunk

    assert contiguous_causal_query_chunk(4096) == 32
    assert contiguous_causal_query_chunk(4097) == 64
    assert contiguous_causal_query_chunk(16384) == 64
    assert contiguous_causal_query_chunk(16385) == 128


def test_qwen4_adapter_cache_only_prefill_skips_vocab_projection():
    from mlx_vlm.models.qwen4_exp import Model

    from omlx.models.vlm import VLMModelAdapter

    model = VLMModelAdapter(Model(_tiny_config()))
    cache = model.make_cache()
    result = model(
        mx.array([[2, 3, 4, 5]], dtype=mx.int32),
        cache=cache,
        skip_lm_head=True,
    )
    mx.eval([member.state for member in cache])

    assert result is None
    offsets = [member.offset for member in cache if hasattr(member, "offset")]
    assert offsets and max(offsets) == 4


def test_qwen4_batch_join_honors_model_owned_cache_conversion():
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import BatchQSAKVCache, QSAKVCache

    import omlx.scheduler  # noqa: F401  (installs BatchGenerator cache patches)

    qsa_cache = QSAKVCache()
    qsa_cache.state = (
        mx.arange(24, dtype=mx.float32).reshape(1, 2, 3, 4),
        mx.arange(24, 48, dtype=mx.float32).reshape(1, 2, 3, 4),
        mx.arange(12, dtype=mx.float32).reshape(1, 3, 4),
        mx.array([[5, 6, 7]], dtype=mx.int32),
    )

    class Model:
        layers = (object(),)

        def make_cache(self):
            return [qsa_cache]

    generate = importlib.import_module("mlx_lm.generate")
    caches = [
        omlx.scheduler._to_batched_cache_layer(c)
        for c in generate._merge_caches([Model().make_cache()])
    ]

    assert len(caches) == 1
    assert isinstance(caches[0], BatchQSAKVCache)
    mx.eval(caches[0].offset, caches[0].index_keys, caches[0].index_position_ids)
    assert caches[0].offset.tolist() == [3]
    assert caches[0].index_offset == 3
    assert mx.array_equal(caches[0].index_keys, qsa_cache.index_keys).item()
    assert mx.array_equal(
        caches[0].index_position_ids, qsa_cache.index_position_ids
    ).item()


def test_qwen4_fp8_ple_dequantizes_only_selected_rows():
    _tiny_config()
    from mlx_vlm.models.qwen4_exp.language import ShardedEmbedding

    embedding = ShardedEmbedding((2, 2), dims=2)
    embedding.shards[0].weight = mx.to_fp8(
        mx.array([[1.0, 2.0], [3.0, 4.0]], dtype=mx.float32)
    )
    embedding.shards[1].weight = mx.to_fp8(
        mx.array([[5.0, 6.0], [7.0, 8.0]], dtype=mx.float32)
    )
    embedding.weight_scale = mx.array([0.25], dtype=mx.bfloat16)

    result = embedding(mx.array([[1, 2]], dtype=mx.int32))
    expected = mx.array([[[0.75, 1.0], [1.25, 1.5]]], dtype=mx.bfloat16)

    assert mx.array_equal(result, expected).item()


def test_qwen4_sharded_embedding_keeps_token_order_across_shards():
    _tiny_config()
    from mlx_vlm.models.qwen4_exp.language import ShardedEmbedding

    embedding = ShardedEmbedding((4, 4, 3), dims=3)
    table = mx.arange(33, dtype=mx.float32).reshape(11, 3)
    offsets = embedding.shard_offsets
    for shard, start, end in zip(embedding.shards, offsets, offsets[1:]):
        shard.weight = table[start:end]
    embedding.weight_scale = mx.array([0.5], dtype=mx.bfloat16)
    indices = mx.array([[10, 0, 4, 4, 7], [3, 10, 8, 0, 5]], dtype=mx.int32)

    result = embedding(indices)
    expected = table[indices] * embedding.weight_scale

    assert result.shape == (2, 5, 3)
    assert mx.array_equal(result, expected).item()


def test_qwen4_qsa_cache_round_trip_preserves_greedy_decode():
    config = _tiny_config()
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    from omlx.cache.type_registry import CacheTypeRegistry

    model = LanguageModel(config.text_config, config)
    full_cache = model.make_cache()
    prefix_cache = model.make_cache()

    full = model(mx.array([[2, 3, 4, 5]], dtype=mx.int32), cache=full_cache)
    model(mx.array([[2, 3, 4]], dtype=mx.int32), cache=prefix_cache)

    restored = []
    for cache in prefix_cache:
        handler = CacheTypeRegistry.get_handler_by_class_name(type(cache).__name__)
        state = handler.extract_state(cache)
        if type(cache).__name__ == "ArraysCache":
            restored.append(handler.reconstruct_cache(state, token_count=3))
        else:
            restored.append(handler.reconstruct_cache(state))

    from types import SimpleNamespace

    from omlx.models.vlm import VLMModelAdapter

    restored = VLMModelAdapter(SimpleNamespace(language_model=model)).restore_cache(
        restored
    )
    resumed = model(mx.array([[5]], dtype=mx.int32), cache=restored)
    expected = mx.argmax(full.logits[:, -1], axis=-1)
    actual = mx.argmax(resumed.logits[:, -1], axis=-1)
    mx.eval(expected, actual)

    assert mx.array_equal(actual, expected).item()
    assert restored[1].index_keys.shape[1] == 4
    assert restored[1].index_position_ids.shape[-1] == 4


def test_qwen4_verify_matches_singleton_greedy_and_rolls_back_qsa():
    config = _tiny_config()
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    model = LanguageModel(config.text_config, config)
    verify_cache = model.make_cache()
    singleton_cache = model.make_cache()
    prefix = mx.array([[2, 3, 4]], dtype=mx.int32)
    model(prefix, cache=verify_cache)
    model(prefix, cache=singleton_cache)

    verified = model(
        mx.array([[5, 6]], dtype=mx.int32),
        cache=verify_cache,
        return_hidden=True,
    )
    first = model(mx.array([[5]], dtype=mx.int32), cache=singleton_cache)
    second = model(mx.array([[6]], dtype=mx.int32), cache=singleton_cache)
    singleton_logits = mx.concatenate([first.logits, second.logits], axis=1)
    verified_tokens = mx.argmax(verified.logits, axis=-1)
    singleton_tokens = mx.argmax(singleton_logits, axis=-1)
    mx.eval(verified_tokens, singleton_tokens)

    assert mx.array_equal(verified_tokens, singleton_tokens).item()
    assert verified.hidden_states[0].shape == (1, 2, 64)
    assert verified.gdn_states.active

    model.rollback_speculative_cache(
        verify_cache,
        verified.gdn_states,
        accepted=0,
        block_size=2,
    )
    qsa_cache = verify_cache[1]
    assert qsa_cache.offset == 4
    assert qsa_cache.index_keys.shape[1] == 4
    assert qsa_cache.index_position_ids.shape[-1] == 4


def _cache_arrays(cache):
    arrays = []
    for entry in cache:
        state = entry.state if hasattr(entry, "state") else entry
        items = state if isinstance(state, (list, tuple)) else [state]
        arrays.extend(item for item in items if isinstance(item, mx.array))
    return arrays


def test_qwen4_dflash_captures_next_attention_input_and_rolls_back(monkeypatch):
    config = _tiny_config()
    config.text_config.model_type = "qwen4_moe_text"
    model = qwen4_language.LanguageModel(config.text_config, config)
    seen = []
    draft = SimpleNamespace(
        target_layer_ids=[0],
        scope_uids=(7,),
        observe=lambda uids, hidden: seen.append((uids, hidden)),
    )
    model._omlx_drafter = draft
    real = qwen4_language.Qwen4ExpAttention.__call__
    inputs = []

    def record(self, x, *args, **kwargs):
        inputs.append(x)
        return real(self, x, *args, **kwargs)

    monkeypatch.setattr(qwen4_language.Qwen4ExpAttention, "__call__", record)
    cache, replay = model.make_cache(), model.make_cache()
    prefix = mx.array([[2, 3, 4]])
    prefill = model(prefix, cache=cache, capture_layer_ids=[0])
    assert mx.array_equal(prefill.hidden_states[0], inputs[-1]).item()
    model(prefix, cache=replay)
    verified = model(
        mx.array([[5, 6]]), cache=cache, capture_layer_ids=[0], return_hidden=True
    )
    assert mx.array_equal(verified.hidden_states[0], inputs[-1]).item()
    model.rollback_speculative_cache(
        cache, verified.gdn_states, accepted=0, block_size=2
    )
    model(mx.array([[5]]), cache=replay)
    expected = model(mx.array([[7]]), cache=replay)
    got = model(mx.array([[7]]), cache=cache)
    assert mx.allclose(got.logits, expected.logits, rtol=1e-3, atol=1e-3).item()
    uids, hidden = seen[-1]
    assert uids == (7,)
    assert mx.array_equal(hidden[0], inputs[-1]).item()


def test_qwen4_mtp_one_row_step_is_the_serial_decode_step():
    """A Lightning MTP window of one row (activation, depth-0 cycle) has no draft
    to roll back: it must be the serial decode step, cache and all, and leave
    the cache ready for the next verify window."""
    config = _tiny_config()
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    model = LanguageModel(config.text_config, config)
    step_cache = model.make_cache()
    serial_cache = model.make_cache()
    prefix = mx.array([[2, 3, 4]], dtype=mx.int32)
    model(prefix, cache=step_cache)
    model(prefix, cache=serial_cache)

    stepped = model(
        mx.array([[5]], dtype=mx.int32), cache=step_cache, return_hidden=True
    )
    serial = model(mx.array([[5]], dtype=mx.int32), cache=serial_cache)
    mx.eval(stepped.logits, stepped.hidden_states, serial.logits)

    assert stepped.gdn_states is None
    assert stepped.hidden_states[0].shape == (1, 1, 64)
    assert mx.array_equal(stepped.logits, serial.logits).item()
    stepped_arrays = _cache_arrays(step_cache)
    serial_arrays = _cache_arrays(serial_cache)
    assert len(stepped_arrays) == len(serial_arrays)
    for got, want in zip(stepped_arrays, serial_arrays):
        assert mx.array_equal(got, want).item()

    # The next window verifies on top of the step and rolls back as usual.
    verified = model(
        mx.array([[6, 7]], dtype=mx.int32), cache=step_cache, return_hidden=True
    )
    assert verified.gdn_states.active
    model.rollback_speculative_cache(
        step_cache, verified.gdn_states, accepted=0, block_size=2
    )
    first = model(mx.array([[6]], dtype=mx.int32), cache=serial_cache)
    assert mx.array_equal(
        mx.argmax(verified.logits[:, :1], axis=-1), mx.argmax(first.logits, axis=-1)
    ).item()
    assert step_cache[1].offset == serial_cache[1].offset == 5


def _assert_ple_state_matches(actual_cache, expected_cache):
    mx.eval(
        actual_cache[2],
        actual_cache[3],
        expected_cache[2],
        expected_cache[3],
    )
    assert mx.array_equal(actual_cache[3], expected_cache[3]).item()
    assert mx.allclose(actual_cache[2], expected_cache[2], rtol=1e-3, atol=1e-3).item()


def test_qwen4_ple_rollback_keeps_only_committed_verify_prefix():
    config = _tiny_config()
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    model = LanguageModel(config.text_config, config)
    verify_cache = model.make_cache()
    replay_cache = model.make_cache()
    prefix = mx.array([[2, 3, 4]], dtype=mx.int32)
    confirmed = mx.array([[5]], dtype=mx.int32)
    draft = mx.array([[6]], dtype=mx.int32)
    next_token = mx.array([[7]], dtype=mx.int32)
    model(prefix, cache=verify_cache)
    model(prefix, cache=replay_cache)

    verified = model(
        mx.concatenate([confirmed, draft], axis=1),
        cache=verify_cache,
        return_hidden=True,
    )
    model(confirmed, cache=replay_cache)
    model.rollback_speculative_cache(
        verify_cache,
        verified.gdn_states,
        accepted=0,
        block_size=2,
    )

    _assert_ple_state_matches(verify_cache[0], replay_cache[0])
    rolled_back = model(next_token, cache=verify_cache)
    replayed = model(next_token, cache=replay_cache)
    mx.eval(rolled_back.logits, replayed.logits)
    assert mx.allclose(rolled_back.logits, replayed.logits, rtol=1e-3, atol=1e-3).item()


def test_qwen4_ple_partial_rollback_and_accept_match_sequential_replay():
    config = _tiny_config()
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    model = LanguageModel(config.text_config, config)
    prefix = mx.array([[2, 3, 4]], dtype=mx.int32)
    verify_tokens = mx.array([[5, 6, 7, 8]], dtype=mx.int32)

    accepted_cache = model.make_cache()
    sequential_cache = model.make_cache()
    model(prefix, cache=accepted_cache)
    model(prefix, cache=sequential_cache)
    model(verify_tokens, cache=accepted_cache, return_hidden=True)
    for token in (5, 6, 7, 8):
        model(mx.array([[token]], dtype=mx.int32), cache=sequential_cache)
    _assert_ple_state_matches(accepted_cache[0], sequential_cache[0])

    partial_cache = model.make_cache()
    replay_cache = model.make_cache()
    model(prefix, cache=partial_cache)
    model(prefix, cache=replay_cache)
    verified = model(verify_tokens, cache=partial_cache, return_hidden=True)
    for token in (5, 6, 7):
        model(mx.array([[token]], dtype=mx.int32), cache=replay_cache)
    model.rollback_speculative_cache(
        partial_cache,
        verified.gdn_states,
        accepted=2,
        block_size=4,
    )

    _assert_ple_state_matches(partial_cache[0], replay_cache[0])


def test_qwen4_ple_ordinary_forward_disarms_stale_snapshot():
    """Commit a full verify window before the next ordinary forward."""
    config = _tiny_config()
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    model = LanguageModel(config.text_config, config)
    cache = model.make_cache()
    ple_cache = cache[0]
    model(mx.array([[2, 3, 4]], dtype=mx.int32), cache=cache)

    verified = model(
        mx.array([[5, 6]], dtype=mx.int32), cache=cache, return_hidden=True
    )
    assert getattr(ple_cache, "_qwen4_exp_ple_speculative_state", None) is not None
    model.rollback_speculative_cache(cache, verified.gdn_states, 1, 2)

    model(mx.array([[7]], dtype=mx.int32), cache=cache)
    assert getattr(ple_cache, "_qwen4_exp_ple_speculative_state", None) is None


def test_qwen4_fp16_model_stays_fp16_with_bf16_ple_table():
    """A PLE table that decodes to bf16 must not promote an fp16 model to fp32."""
    config = _tiny_config()
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    model = LanguageModel(config.text_config, config)
    model.update(
        tree_map(
            lambda x: (
                x.astype(mx.float16) if mx.issubdtype(x.dtype, mx.floating) else x
            ),
            model.parameters(),
        )
    )
    table = model.model.layers[0].ple.ple_embedding.ngram_embedding
    table.weight_scale = mx.ones((1,), dtype=mx.bfloat16)

    output = model(mx.array([[2, 3, 4]], dtype=mx.int32), cache=model.make_cache())
    assert output.logits.dtype == mx.float16


def test_qwen4_ple_rollback_validates_accepted_count_before_qsa_mutation():
    config = _tiny_config()
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    model = LanguageModel(config.text_config, config)
    cache = model.make_cache()
    model(mx.array([[2, 3, 4]], dtype=mx.int32), cache=cache)
    verified = model(
        mx.array([[5, 6]], dtype=mx.int32), cache=cache, return_hidden=True
    )
    before_offset = int(cache[1].offset)

    with pytest.raises(ValueError, match="outside the verify window"):
        model.rollback_speculative_cache(
            cache, verified.gdn_states, accepted=2, block_size=2
        )
    assert int(cache[1].offset) == before_offset
    assert getattr(cache[0], "_qwen4_exp_ple_speculative_state", None) is None


def test_qwen4_lightning_mtp_rejects_nextn_only_layout(tmp_path):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import configure_mtp_runtime

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_exp",
                "text_config": {
                    "num_hidden_layers": 2,
                    "num_nextn_predict_layers": 1,
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.layers.2.self_attn.q_proj.weight": "model.safetensors"
                }
            }
        ),
        encoding="utf-8",
    )

    runtime = configure_mtp_runtime(tmp_path, enabled=True)
    try:
        assert runtime.enabled is False
        assert runtime.checkpoint_prefix is None
    finally:
        configure_mtp_runtime(tmp_path, enabled=False)


def test_qwen4_lightning_mtp_fusion_and_runtime_attachment(tmp_path):
    config = _tiny_config()
    from mlx_vlm.models.qwen4_exp.language import (
        Qwen4ExpMTPModule,
        configure_mtp_runtime,
    )
    from mlx_vlm.models.qwen4_exp.qwen4_exp import Model

    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.fc_hidden.weight": "model.safetensors"}}),
        encoding="utf-8",
    )
    configure_mtp_runtime(tmp_path, enabled=True)
    try:
        model = Model(config)
        assert isinstance(model.mtp, Qwen4ExpMTPModule)
        assert model.language_model.get_mtp_module() is model.mtp
        assert model.language_model._omlx_mtp_decode_enabled is True

        head = model.mtp
        head.fc_embedding.weight = mx.eye(config.text_config.hidden_size)
        head.fc_hidden.weight = mx.eye(config.text_config.hidden_size)
        embedding = mx.arange(1, 33, dtype=mx.float32).reshape(1, 1, 32)
        hidden = mx.arange(1, 65, dtype=mx.float32).reshape(1, 1, 64)
        actual = head.fuse_inputs(embedding, hidden)
        expected_embedding = embedding * mx.rsqrt(
            mx.mean(embedding * embedding, axis=-1, keepdims=True)
            + config.text_config.rms_norm_eps
        )
        expected_hidden = hidden * mx.rsqrt(
            mx.mean(hidden * hidden, axis=-1, keepdims=True)
            + config.text_config.rms_norm_eps
        )
        expected = (
            expected_embedding[..., None, :] + expected_hidden.reshape(1, 1, 2, 32)
        ).reshape(1, 1, 64)

        assert mx.allclose(actual, expected, atol=2e-5).item()
    finally:
        configure_mtp_runtime(tmp_path, enabled=False)


@pytest.mark.parametrize("mtp_num_experts", [None, 6, 3])
def test_qwen4_sanitize_dequantizes_and_stacks_fp8_experts(tmp_path, mtp_num_experts):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import configure_mtp_runtime
    from mlx_vlm.models.qwen4_exp.qwen4_exp import Model

    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.fc_hidden.weight": "model.safetensors"}}),
        encoding="utf-8",
    )
    configure_mtp_runtime(tmp_path, enabled=True)
    try:
        model = SimpleNamespace(
            config=SimpleNamespace(
                text_config=SimpleNamespace(
                    tie_word_embeddings=False,
                    num_hidden_layers=1,
                    num_experts=4,
                    mtp_num_experts=mtp_num_experts,
                )
            )
        )
        weights = {}
        for root, count in (
            ("model.language_model.layers.0.mlp", 4),
            ("mtp.layers.0.mlp", mtp_num_experts or 4),
        ):
            for expert in range(count):
                for projection in ("gate_proj", "up_proj", "down_proj"):
                    key = f"{root}.experts.{expert}.{projection}.weight"
                    weights[key] = mx.to_fp8(mx.ones((2, 2), dtype=mx.float32))
                    weights[f"{key}_scale_inv"] = mx.ones((1, 1))

        result = Model.sanitize(model, weights)

        base_key = "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight"
        mtp_key = "mtp.layers.0.mlp.switch_mlp.gate_proj.weight"
        assert result[base_key].shape == (4, 2, 2)
        assert result[mtp_key].shape == (mtp_num_experts or 4, 2, 2)
        assert not any(".experts." in key for key in result)
        assert result[base_key].dtype == mx.bfloat16
        assert not any(key.endswith("weight_scale_inv") for key in result)
    finally:
        configure_mtp_runtime(tmp_path, enabled=False)


@pytest.mark.parametrize("indexed", [True, False])
def test_disk_backed_bf16_ple_reads_only_requested_rows(tmp_path, indexed):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import DiskBackedShardedEmbedding

    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    tensors = {
        f"{prefix}.shard_0.weight": mx.arange(16, dtype=mx.float32)
        .reshape(4, 4)
        .astype(mx.bfloat16),
        f"{prefix}.shard_1.weight": mx.arange(16, 32, dtype=mx.float32)
        .reshape(4, 4)
        .astype(mx.bfloat16),
    }
    filename = "model-00001-of-00001.safetensors" if indexed else "model.safetensors"
    mx.save_safetensors(str(tmp_path / filename), tensors, metadata={"format": "mlx"})
    if indexed:
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {key: filename for key in tensors}}),
            encoding="utf-8",
        )

    assert qwen4_exp_residency_estimate(tmp_path).supported
    embedding = DiskBackedShardedEmbedding(
        tmp_path, prefix, (4, 4), dims=4
    )
    values = embedding(mx.array([[1, 6]], dtype=mx.int32))
    mx.eval(values)
    expected = mx.stack(
        [tensors[f"{prefix}.shard_0.weight"][1], tensors[f"{prefix}.shard_1.weight"][2]]
    )[None]
    assert mx.array_equal(values, expected).item()
    assert embedding.last_touched_shards == (0, 1)
    assert embedding.rows_read == 2
    embedding.close()


@pytest.fixture
def disk_ple_reader(tmp_path):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import language as ple

    # 166-byte rows exercise reads that straddle page boundaries.
    dense = (mx.arange(4096 * 83).reshape(4096, 83) / 3.0).astype(mx.bfloat16)
    path = tmp_path / "ple.safetensors"
    mx.save_safetensors(str(path), {"weight": dense})
    reader = ple._SafeTensorMMap(path)
    try:
        yield ple, reader, dense
    finally:
        reader.close()


@pytest.mark.parametrize("short_reads", [False, True])
def test_disk_backed_ple_page_prefetch_returns_identical_rows(
    disk_ple_reader, monkeypatch, short_reads
):
    """Read every required page once, retry short reads, and skip warm prefetch."""
    ple, reader, dense = disk_ple_reader
    page_size = ple._PLE_PAGE_SIZE
    row_bytes = 83 * 2
    base = reader._data_start + reader._header["weight"]["data_offsets"][0]
    crossing = next(
        row
        for row in range(4096)
        if (base + row * row_bytes) % page_size + row_bytes > page_size
    )
    indices = [crossing, crossing, 0, 1, 1000, 2000, 3000, 4000, 4095]
    expected = dense[mx.array(indices, dtype=mx.int32)]
    # Enumerate the byte spans independently of the prefetch endpoint formula.
    needed_pages = {
        offset // page_size
        for row in indices
        for offset in range(base + row * row_bytes, base + (row + 1) * row_bytes)
    }
    reads = []
    original_pread = ple.os.pread

    def record_pread(fd, size, offset):
        limit = min(size, page_size // 3) if short_reads else size
        data = original_pread(fd, limit, offset)
        reads.append((offset, len(data)))
        return data

    monkeypatch.setattr(ple.os, "pread", record_pread)
    assert mx.array_equal(reader.rows("weight", indices), expected).item()
    assert {offset // page_size for offset, _ in reads} == needed_pages
    file_size = reader.path.stat().st_size
    for page in needed_pages:
        spans = sorted(
            (offset, length)
            for offset, length in reads
            if offset // page_size == page and length
        )
        cursor = page * page_size
        for offset, length in spans:
            assert offset == cursor
            cursor += length
        assert cursor == min((page + 1) * page_size, file_size)
    assert all(reader._seen_pages[page] for page in needed_pages)

    # Fix the measured time so a busy test host cannot trigger reactivation.
    monkeypatch.setattr(ple, "time", SimpleNamespace(perf_counter=lambda: 0.0))
    reads.clear()
    assert mx.array_equal(reader.rows("weight", indices), expected).item()
    assert reads == []


@pytest.mark.parametrize("row_count", [0, 1, 8])
def test_disk_backed_ple_small_gathers_skip_prefetch(
    disk_ple_reader, monkeypatch, row_count
):
    _, reader, dense = disk_ple_reader
    prefetch = MagicMock(side_effect=AssertionError("Unexpected prefetch"))
    monkeypatch.setattr(reader, "_prefetch_missing_pages", prefetch)
    indices = list(range(row_count))
    expected = dense[mx.array(indices, dtype=mx.int32)]
    assert mx.array_equal(reader.rows("weight", indices), expected).item()
    prefetch.assert_not_called()


def test_disk_backed_ple_rearms_seen_bitmap_on_slow_gather(
    disk_ple_reader, monkeypatch, caplog
):
    """Control both clocks to verify the budget, retry, and interval boundary."""
    ple, reader, dense = disk_ple_reader
    indices = list(range(16))
    expected = dense[mx.array(indices, dtype=mx.int32)]
    pread = MagicMock(wraps=ple.os.pread)
    monkeypatch.setattr(ple.os, "pread", pread)
    budget = (
        ple._PLE_REARM_FLOOR_SECONDS + len(indices) * ple._PLE_REARM_PER_ROW_SECONDS
    )
    interval = ple._PLE_REARM_MIN_INTERVAL_SECONDS
    caplog.set_level("INFO", logger=ple.__name__)

    def gather(elapsed, now):
        ticks = iter((0.0, elapsed))
        monkeypatch.setattr(
            ple,
            "time",
            SimpleNamespace(perf_counter=lambda: next(ticks), monotonic=lambda: now),
        )
        values = reader.rows("weight", indices)
        assert mx.array_equal(values, expected).item()

    gather(0.0, 1000.0)
    assert pread.call_count > 0
    pread.reset_mock()
    gather(budget / 2, 1000.0)
    assert reader._rearm_count == 0
    assert any(reader._seen_pages)
    pread.assert_not_called()

    gather(budget * 2, 1000.0)
    assert reader._rearm_count == 1
    assert not any(reader._seen_pages)
    assert "re-armed seen-page bitmap" in caplog.text
    pread.assert_not_called()

    gather(0.0, 1001.0)
    assert pread.call_count > 0
    assert any(reader._seen_pages)
    pread.reset_mock()
    gather(budget * 2, 1000.0 + interval - 1.0)
    assert reader._rearm_count == 1
    assert any(reader._seen_pages)
    gather(budget * 2, 1000.0 + interval)
    assert reader._rearm_count == 2
    assert not any(reader._seen_pages)
    pread.assert_not_called()


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_disk_backed_affine_ple_supports_all_oq_bits(tmp_path, bits):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import DiskBackedShardedEmbedding

    source_prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    stored_prefix = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding"
    tensors = {}
    expected_rows = []
    for shard_index in range(2):
        dense = (
            mx.arange(4 * 160, dtype=mx.float32).reshape(4, 160) / 97 + shard_index * 10
        ).astype(mx.bfloat16)
        weight, scales, biases = mx.quantize(
            dense, group_size=32, bits=bits, mode="affine"
        )
        base = f"{stored_prefix}.shards.{shard_index}"
        tensors[f"{base}.weight"] = weight
        tensors[f"{base}.scales"] = scales
        tensors[f"{base}.biases"] = biases
        expected_rows.append(
            mx.dequantize(
                weight,
                scales,
                biases,
                group_size=32,
                bits=bits,
                mode="affine",
            )
        )

    filename = "model-00001-of-00001.safetensors"
    mx.save_safetensors(str(tmp_path / filename), tensors, metadata={"format": "mlx"})
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: filename for key in tensors}}),
        encoding="utf-8",
    )

    embedding = DiskBackedShardedEmbedding(
        tmp_path,
        source_prefix,
        (4, 4),
        dims=160,
    )
    values = embedding(mx.array([[1, 6]], dtype=mx.int32))
    mx.eval(values)
    expected = mx.stack([expected_rows[0][1], expected_rows[1][2]])[None]

    assert mx.allclose(values, expected, atol=2e-2, rtol=2e-2).item()
    assert embedding.last_touched_shards == (0, 1)
    assert embedding.rows_read == 2
    assert embedding._shard_specs[0][3:] == (bits, 32)
    embedding.close()


def test_disk_backed_ple_advises_a_decode_tokens_pages_before_copying(tmp_path):
    """A token's per-shard gathers advise every page before the first copy; larger gathers keep the pool prefetch."""
    embedding, table = _disk_ple(tmp_path, shards=4, rows=2048, dims=160, bits=4)
    from mlx_vlm.models.qwen4_exp import language as ple

    events = []

    class RecordingMap(mmap.mmap):
        def madvise(self, option, start, length):
            events.append(("advise", start, start + length))
            return super().madvise(option, start, length)

    reader = next(iter(embedding._readers.values()))
    copy_rows = reader.rows_np

    def rows_np(key, rows):
        events.append(("copy", key, int(rows[0])))
        return copy_rows(key, rows)

    reader._mapping.close()
    reader._mapping = RecordingMap(reader._file.fileno(), 0, access=mmap.ACCESS_READ)
    reader.rows_np = rows_np

    # One decode token: a row in each of the four shards.
    indices = mx.array(
        [[5, 2048 + 900, 2 * 2048 + 2047, 3 * 2048 + 1500]], dtype=mx.int32
    )
    values = embedding(indices)
    assert mx.array_equal(
        values, mx.take(table, indices.reshape(-1), axis=0)[None]
    ).item()
    advised = [event for event in events if event[0] == "advise"]
    assert len(advised) == 4 * 3 and events[: len(advised)] == advised
    for _, key, row in events[len(advised) :]:
        entry = reader._header[key]
        start, end = entry["data_offsets"]
        row_bytes = (end - start) // entry["shape"][0]
        first = reader._data_start + start + row * row_bytes
        assert any(
            begin % ple._PLE_PAGE_SIZE == 0
            and begin <= first
            and first + row_bytes <= stop
            for _, begin, stop in advised
        ), key

    events.clear()
    embedding(mx.array([list(range(ple._PLE_POOL_PREFETCH_ROWS + 1))], dtype=mx.int32))
    assert [event[0] for event in events] == ["copy"] * 3
    embedding.close()


@pytest.mark.parametrize("short_reads", [False, True])
def test_disk_backed_ple_batched_assemble_coalesces_and_reuses_warm_rows(
    tmp_path, monkeypatch, short_reads
):
    ple = qwen4_language
    rows = 2048
    embedding, table = _disk_ple(tmp_path, shards=4, rows=rows, dims=160, bits=4)
    reads = []
    original_pread = ple.os.pread

    def record_pread(fd, size, offset):
        data = original_pread(fd, min(size, 37) if short_reads else size, offset)
        reads.append((offset, len(data)))
        return data

    def gather(local):
        indices = mx.array(
            [[s * rows + r for s in range(4) for r in local]], dtype=mx.int32
        )
        out = embedding(indices)
        assert mx.array_equal(
            out, mx.take(table, indices.reshape(-1), axis=0)[None]
        ).item()

    monkeypatch.setattr(ple.os, "pread", record_pread)
    monkeypatch.setattr(
        ple,
        "time",
        SimpleNamespace(perf_counter=lambda: 0.0, monotonic=ple.time.monotonic),
    )
    try:
        local_cold = [0, 0, 1, 2, 10, 11, 20, 40, 100, 101, 200, 201]
        gather(local_cold)
        assert reads
        if not short_reads:
            assert len(reads) == 4 * 3

        reads.clear()
        gather(local_cold)
        assert reads == []

        reader = next(iter(embedding._readers.values()))
        w0_key = (
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
            ".shard_0.weight"
        )
        w0_lo, w0_hi = reader._header[w0_key]["data_offsets"]
        w0_start = reader._data_start + w0_lo
        reads.clear()
        gather([0, 1, 2, 10, 11, 20, 1800, 1801, 1900, 1950, 2000, 2047])
        assert reads
        assert not any(off <= w0_start < off + ln for off, ln in reads)

        address = ple.np.frombuffer(reader._mapping, dtype=ple.np.uint8, count=1)
        row_bytes = (w0_hi - w0_lo) // rows
        evicted_page = (w0_start + 201 * row_bytes) // ple._PLE_PAGE_SIZE
        evicted_va = address.ctypes.data + evicted_page * ple._PLE_PAGE_SIZE
        del address
        real_mincore = ple._PLE_MINCORE

        def fake_mincore(addr, length, vec):
            if addr == evicted_va:
                ctypes.cast(vec, ctypes.POINTER(ctypes.c_ubyte))[0] = 0
                return 0
            return real_mincore(addr, length, vec)

        monkeypatch.setattr(ple, "_PLE_MINCORE", fake_mincore)
        reads.clear()
        gather(local_cold)
        assert reads
        assert set(reader._row_reads_until) == {w0_key}
        assert all(w0_start <= off < reader._data_start + w0_hi for off, _ in reads)
    finally:
        embedding.close()


def test_disk_backed_ple_batched_assemble_handles_mixed_small_large_and_dense(
    tmp_path,
):
    embedding, table = _disk_ple(tmp_path, shards=4, rows=512, dims=83, bits=None)
    try:
        raw = (
            [r for r in range(0, 240, 20)]
            + [512 + 3, 512 + 400]
            + [2 * 512 + r for r in range(5, 245, 20)]
            + [3 * 512 + 10, 3 * 512 + 511]
        )
        indices = mx.array([raw], dtype=mx.int32)
        out = embedding(indices)
        expected = mx.take(table, indices.reshape(-1), axis=0)[None]
        assert mx.array_equal(out, expected).item()
        assert mx.array_equal(embedding(indices), expected).item()
    finally:
        embedding.close()


# ---------------------------------------------------------------------------
# Continuous-batching join regressions (issue #3245, PR #3246)
# ---------------------------------------------------------------------------


def _warm_qsa_row(length: int, start: int, index_dim: int = 4):
    """Build a warm singleton QSAKVCache holding ``length`` cached tokens.

    Adapted from the fixture in PR #3215 (DiscoStew6082).
    """
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    cache = QSAKVCache()
    values = mx.arange(start, start + 2 * length * 4, dtype=mx.float32).reshape(
        1, 2, length, 4
    )
    cache.state = (
        values,
        values + 100,
        mx.arange(start, start + length * index_dim, dtype=mx.float32).reshape(
            1, length, index_dim
        ),
        mx.arange(start, start + length, dtype=mx.int32)[None],
    )
    return cache


def test_qwen4_cache_extension_promotes_singletons_to_model_owned_batch():
    """A warm QSA singleton joining a running batch must be promoted via the
    model-owned ``to_batch`` before ``extend`` — previously the join path
    raised AttributeError ('QSAKVCache' object has no attribute 'extend').

    Adapted from PR #3215 (DiscoStew6082), which fixes the same seam.
    """
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import BatchQSAKVCache

    import omlx.scheduler  # noqa: F401  (installs BatchGenerator cache patches)

    left = _warm_qsa_row(3, 10)
    right = _warm_qsa_row(1, 30)
    generate = importlib.import_module("mlx_lm.generate")

    caches = generate._extend_cache([left], [right])

    assert len(caches) == 1
    assert isinstance(caches[0], BatchQSAKVCache)
    mx.eval(caches[0].offset, caches[0].index_keys, caches[0].index_position_ids)
    assert caches[0].offset.tolist() == [3, 1]
    assert caches[0].index_offset == 3
    assert caches[0].extract(0).offset == 3
    assert caches[0].extract(1).offset == 1
    assert mx.array_equal(
        caches[0].extract(1).index_position_ids, right.index_position_ids
    ).item()


def test_qwen4_cache_extension_accepts_existing_model_owned_batch():
    """A singleton QSA row can join an existing model-owned batch.

    Adapted from PR #3214 (HaloFour).
    """
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import BatchQSAKVCache

    import omlx.scheduler  # noqa: F401  (installs BatchGenerator cache patches)

    left = _warm_qsa_row(3, 10)
    right_rows = [_warm_qsa_row(2, 30), _warm_qsa_row(1, 50)]
    right = BatchQSAKVCache.merge(right_rows)
    generate = importlib.import_module("mlx_lm.generate")

    caches = generate._extend_cache([left], [right])

    assert len(caches) == 1
    assert isinstance(caches[0], BatchQSAKVCache)
    mx.eval(caches[0].offset, caches[0].left_padding, caches[0].index_keys)
    assert caches[0].offset.tolist() == [3, 2, 1]
    assert caches[0].left_padding.tolist() == [0, 1, 2]
    assert [caches[0].extract(i).offset for i in range(3)] == [3, 2, 1]


def test_qwen4_cache_extension_keeps_existing_batch_in_place():
    """Extending two batched QSA caches must retain the left batch object.

    Adapted from PR #3214 (HaloFour).
    """
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import BatchQSAKVCache

    import omlx.scheduler  # noqa: F401  (installs BatchGenerator cache patches)

    left = BatchQSAKVCache.merge([_warm_qsa_row(3, 10)])
    right = BatchQSAKVCache.merge([_warm_qsa_row(2, 30)])
    generate = importlib.import_module("mlx_lm.generate")

    caches = generate._extend_cache([left], [right])

    assert caches[0] is left
    mx.eval(left.offset, left.left_padding, left.index_keys)
    assert left.offset.tolist() == [3, 2]
    assert left.left_padding.tolist() == [0, 1]
    assert [left.extract(i).offset for i in range(2)] == [3, 2]


def test_qwen4_qsa_indexer_handles_ragged_batch_offsets():
    """``from_projected`` on a batched cache whose ``offset`` is a per-row
    array must keep the mask math on aligned-column scalars — previously the
    (batch,) offsets broadcast into the seq axis and produced selected_tokens
    of shape (batch, batch, key_len), crashing mx.concatenate."""
    config = _tiny_config().text_config
    from mlx_vlm.models.qwen4_exp.language import BatchQSAKVCache, Qwen4ExpQSAIndexer

    class _PassthroughRope:
        @staticmethod
        def apply_rotary(q, k, position_ids, unsqueeze_dim=1):
            return q, k

    indexer = Qwen4ExpQSAIndexer(config, _PassthroughRope())
    index_dim = config.indexer_head_dim

    batch = _warm_qsa_row(12, 0, index_dim=index_dim).to_batch([0])
    batch.extend(_warm_qsa_row(4, 100, index_dim=index_dim).to_batch([0]))
    assert isinstance(batch, BatchQSAKVCache)
    assert isinstance(batch.offset, mx.array)  # ragged per-row KV offsets
    assert batch.offset.tolist() == [12, 4]

    total = (config.indexer_n_heads + config.indexer_kv_heads) * index_dim
    qk = (mx.arange(2 * total, dtype=mx.float32) / total).reshape(2, 1, total)
    positions = mx.array([[12], [4]], dtype=mx.int32)

    selected = indexer.from_projected(qk, batch, positions)

    assert selected is not None
    mx.eval(selected)
    key_len = batch.index_offset
    assert key_len == 13
    assert selected.shape == (2, 1, 1, key_len)
    assert selected.dtype == mx.bool_


def test_qwen4_batch_qsa_trim_slices_indexer_arrays():
    """``BatchQSAKVCache.trim`` must slice the physical indexer arrays like the
    singleton trim does — previously only ``index_offset`` was decremented, so
    a later ``update_indexer`` resynced it to the stale physical width and the
    rejected draft columns fossilized inside the index."""
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()

    batch = _warm_qsa_row(6, 0).to_batch([0])
    assert batch.index_offset == 6

    trimmed = batch.trim(2)

    assert trimmed == 2
    assert batch.offset.tolist() == [4]
    assert batch.index_offset == 4
    assert batch.index_keys.shape[1] == 4
    assert batch.index_position_ids.shape[-1] == 4

    # The next indexer update must resync against the trimmed length, not the
    # stale physical width.
    batch.update_indexer(
        mx.zeros((1, 1, 4), dtype=mx.float32),
        mx.array([[4]], dtype=mx.int32),
    )
    assert batch.index_offset == 5
    assert batch.index_keys.shape[1] == 5
    assert batch.index_position_ids.shape[-1] == 5


def _make_bound_qwen4_language_model(config):
    from mlx_vlm.models.qwen4_exp.language import LanguageModel, Qwen4ExpMTPModule

    class MTPOwner:
        pass

    model = LanguageModel(config.text_config, config)
    owner = MTPOwner()
    owner.mtp = Qwen4ExpMTPModule(config.text_config)
    model.bind_mtp_owner(owner)
    return model, owner


def _assert_qwen4_lightning_mtp_hidden_width(model, text_config):
    expected_width = text_config.hc_count * text_config.hidden_size
    output = model(
        mx.array([[2, 3, 4]], dtype=mx.int32),
        cache=model.make_cache(),
        return_hidden=True,
    )
    hidden = output.hidden_states[-1]
    logits, head_hidden = model.mtp_forward(
        hidden[:, -1:],
        mx.array([[7]], dtype=mx.uint32),
        model.make_mtp_cache(),
        return_hidden=True,
        logits_keep=1,
    )
    mx.eval(hidden, logits, head_hidden)

    assert hidden.shape == (1, 3, expected_width)
    assert logits.shape == (1, 1, text_config.vocab_size)
    assert head_hidden.shape == (1, 1, expected_width)


def test_qwen4_lightning_mtp_isolated_from_dense_qwen35_runtime_patch():
    """Qwen3.5 patching must preserve resident and later Qwen4 MTP models."""
    from omlx.patches.mlx_vlm_mtp import apply_mlx_vlm_mtp_runtime_patch

    config = _tiny_config()
    resident_model, resident_owner = _make_bound_qwen4_language_model(config)
    _assert_qwen4_lightning_mtp_hidden_width(resident_model, config.text_config)

    apply_mlx_vlm_mtp_runtime_patch()
    _assert_qwen4_lightning_mtp_hidden_width(resident_model, config.text_config)

    later_model, later_owner = _make_bound_qwen4_language_model(config)
    _assert_qwen4_lightning_mtp_hidden_width(later_model, config.text_config)

    assert resident_owner.mtp is not None
    assert later_owner.mtp is not None


def _disk_ple(tmp_path, *, shards, rows, dims, bits=None, dtype=mx.bfloat16):
    """Write a sharded PLE table (affine-packed when ``bits`` is set, else dense) and open it from disk."""
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import DiskBackedShardedEmbedding

    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    tensors, dense_rows = {}, []
    for shard_index in range(shards):
        dense = (mx.random.normal((rows, dims)) * (shard_index + 1)).astype(dtype)
        base = f"{prefix}.shard_{shard_index}"
        if bits is None:
            tensors[f"{base}.weight"] = dense
            dense_rows.append(dense)
        else:
            weight, scales, biases = mx.quantize(
                dense, group_size=32, bits=bits, mode="affine"
            )
            (
                tensors[f"{base}.weight"],
                tensors[f"{base}.scales"],
                tensors[f"{base}.biases"],
            ) = (weight, scales, biases)
            dense_rows.append(
                mx.dequantize(
                    weight, scales, biases, group_size=32, bits=bits, mode="affine"
                ).astype(dtype)
            )
    mx.eval(*tensors.values(), *dense_rows)
    filename = "model-00001-of-00001.safetensors"
    mx.save_safetensors(str(tmp_path / filename), tensors, metadata={"format": "mlx"})
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: filename for key in tensors}}), encoding="utf-8"
    )
    table = mx.concatenate(dense_rows)
    embedding = DiskBackedShardedEmbedding(tmp_path, prefix, (rows,) * shards, dims=dims)
    # Converted checkpoints store the shared scale in the checkpoint dtype.
    embedding.weight_scale = mx.ones((1,), dtype=dtype)
    return embedding, table


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("bits", [None, 4, 5])
def test_disk_backed_ple_gathers_a_chunk_with_one_upload_per_tensor(
    tmp_path, bits, dtype
):
    """A chunk's rows are assembled on the host and uploaded once per tensor, not once per shard."""
    embedding, table = _disk_ple(
        tmp_path, shards=3, rows=8, dims=64, bits=bits, dtype=dtype
    )
    mx.random.seed(11)
    indices = mx.random.randint(0, 24, (2, 40)).astype(mx.int32)
    mx.eval(indices)
    values = embedding(indices)
    mx.eval(values)
    expected = mx.take(table, indices.reshape(-1), axis=0).reshape(2, 40, 64)
    assert values.dtype == dtype
    assert mx.array_equal(values, expected).item()
    assert embedding.rows_read == 80
    assert embedding.last_touched_shards == (0, 1, 2)
    assert embedding.last_uploads == (1 if bits is None else 3)
    embedding.close()


def test_disk_backed_ple_rejects_out_of_range_indices(tmp_path):
    embedding, _ = _disk_ple(tmp_path, shards=2, rows=4, dims=32, bits=4)
    with pytest.raises(IndexError):
        embedding(mx.array([[1, 8]], dtype=mx.int32))
    embedding.close()


def test_disk_backed_ple_prefetch_serves_the_matching_call(tmp_path):
    """A prefetched chunk is assembled off the main thread and consumed by the next call with the same indices."""
    embedding, table = _disk_ple(tmp_path, shards=3, rows=8, dims=64, bits=5)
    first = mx.array([[3, 17, 5, 22, 3, 9]], dtype=mx.int32)
    other = mx.array([[1, 2]], dtype=mx.int32)
    embedding.prefetch(first)
    # The prefill loops announce chunk k+1 before chunk k gathers: both must stay pending until consumed.
    embedding.prefetch(other)
    values = embedding(first)
    mx.eval(values)
    assert embedding.last_prefetch_hit is True
    values_other = embedding(other)
    mx.eval(values_other)
    assert embedding.last_prefetch_hit is True
    assert mx.array_equal(
        values_other, mx.take(table, other.reshape(-1), axis=0)[None]
    ).item()
    assert embedding(other) is not None and embedding.last_prefetch_hit is False
    values = embedding(first)
    mx.eval(values)
    assert embedding.last_prefetch_hit is False
    assert mx.array_equal(
        values, mx.take(table, first.reshape(-1), axis=0)[None]
    ).item()
    values = embedding(other)
    mx.eval(values)
    assert embedding.last_prefetch_hit is False
    assert mx.array_equal(
        values, mx.take(table, other.reshape(-1), axis=0)[None]
    ).item()
    embedding.close()


def test_prompt_loop_prefetches_the_next_chunk(monkeypatch):
    """While a chunk runs, the model is told the next chunk and the chunk it follows."""
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_lm.generate import PromptProcessingBatch

    seen, forwards = [], []

    class Model:
        def __call__(self, tokens, cache=None):
            forwards.append(tokens.tolist()[0])

        def prefetch_ple(self, next_ids, current_ids):
            seen.append((next_ids.tolist()[0], current_ids.tolist()[0]))

    batch = PromptProcessingBatch(Model(), uids=[0], caches=[[]], prefill_step_size=4)
    batch.prompt([list(range(10, 20))])
    assert forwards == [[10, 11, 12, 13], [14, 15, 16, 17], [18, 19]]
    assert seen == [([14, 15, 16, 17], [10, 11, 12, 13]), ([18, 19], [14, 15, 16, 17])]


def test_prompt_loop_without_a_prefetch_hook_is_unchanged():
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_lm.generate import PromptProcessingBatch

    forwards = []

    class Model:
        def __call__(self, tokens, cache=None):
            forwards.append(tokens.shape[1])

    PromptProcessingBatch(Model(), uids=[0], caches=[[]], prefill_step_size=3).prompt(
        [list(range(7))]
    )
    assert forwards == [3, 3, 1]


def test_ngram_prefetch_computes_the_next_chunks_indices():
    """prefetch(next, tail of current) hashes exactly the rows the next real call will gather."""
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpNGramEmbedding

    config = _tiny_config()
    config = getattr(config, "text_config", config)
    embedding = Qwen4ExpNGramEmbedding(config, config.ple_embed_dim, 1, 0)
    inner = embedding.ngram_embedding
    seen = {}

    class Recorder:
        def __call__(self, indices):
            seen["call"] = indices
            return inner(indices)

        def prefetch(self, indices):
            seen["prefetch"] = indices

    embedding.ngram_embedding = Recorder()
    from mlx_vlm.models.cache import ArraysCache

    cache = ArraysCache(4)
    chunk1 = mx.array([[5, 9, 2, 7, 1, 4, 4, 8]], dtype=mx.int64)
    chunk2 = mx.array([[3, 3, 6, 1, 9]], dtype=mx.int64)
    mx.eval(embedding(chunk1, cache))
    embedding.prefetch(chunk2, chunk1[:, -embedding.context_len :])
    mx.eval(embedding(chunk2, cache))
    assert seen["prefetch"].shape == seen["call"].shape
    assert mx.array_equal(seen["prefetch"], seen["call"]).item()


@pytest.mark.parametrize("previous", [None, [[7, 0], [0, 0], [3, 9]]])
def test_host_ngram_indices_match_the_device_hash(previous):
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpNGramEmbedding

    config = _tiny_config()
    config = getattr(config, "text_config", config)
    embedding = Qwen4ExpNGramEmbedding(config, config.ple_embed_dim, 1, 0)
    eos = embedding.eos_token_id
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, config.vocab_size, size=(3, 9))
    tokens[0, 2] = tokens[1, 0] = tokens[2, 7] = tokens[2, 8] = eos
    tokens[0, -1] = config.vocab_size - 1
    context = (
        np.full((3, embedding.context_len), eos)
        if previous is None
        else np.asarray(previous)
    )
    history = np.concatenate([context, tokens], axis=1).astype(np.int64)
    for length in (1, 3, tokens.shape[1]):
        device = embedding._ngram_indices(mx.array(history), length)
        host = embedding._host_ngram_indices(history, length)
        assert host.dtype == np.int64 and host.shape == tuple(device.shape)
        assert np.array_equal(host, np.array(device))


@pytest.mark.parametrize(("bits", "dtype"), [(5, mx.bfloat16), (None, mx.bfloat16), (None, mx.float16)])
def test_disk_backed_ple_small_gathers_copy_the_same_rows(tmp_path, bits, dtype):
    embedding, table = _disk_ple(tmp_path, shards=3, rows=8, dims=64, bits=bits, dtype=dtype)
    host = np.array([3, 17, 5, 22, 3, 9, 0, 23], dtype=np.int64)
    plan = embedding._plan(host)
    small = embedding._assemble_small(host, plan)
    reference = embedding._assemble(host, plan)
    assert small is not None and small.keys() == reference.keys()
    for family in small:
        assert small[family].dtype == reference[family].dtype
        assert np.array_equal(small[family], reference[family])
    values = embedding.gather_host(host, (2, 4))
    assert mx.array_equal(values, mx.take(table, mx.array(host), axis=0).reshape(2, 4, 64)).item()
    embedding.close()


def test_disk_backed_ple_gather_host_matches_the_indexed_call(tmp_path):
    embedding, table = _disk_ple(tmp_path, shards=3, rows=8, dims=64, bits=5)
    indices = np.array([[3, 17, 5], [22, 3, 9]], dtype=np.int64)
    embedding.prefetch(mx.array(indices))
    values = embedding.gather_host(indices.reshape(-1), indices.shape)
    mx.eval(values)
    assert embedding.last_prefetch_hit is True
    assert values.shape == (2, 3, 64)
    assert mx.array_equal(values, embedding(mx.array(indices))).item()
    assert embedding.last_prefetch_hit is False
    with pytest.raises(IndexError):
        embedding.gather_host(np.array([24], dtype=np.int64), (1,))
    with pytest.raises(IndexError):
        embedding.gather_host(np.array([-1], dtype=np.int64), (1,))
    embedding.close()


def test_tiny_model_forward_is_unchanged_with_host_hashed_ple():
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    config = _tiny_config()
    model = LanguageModel(config.text_config, config)
    mx.eval(model.parameters())
    ple = next(layer.ple for layer in model.model.layers if getattr(layer, "ple", None) is not None)
    embedding = ple.ple_embedding
    inner = embedding.ngram_embedding
    used = []

    class HostTable:
        def gather_host(self, host, shape):
            used.append(host.size)
            return inner(mx.array(host).reshape(shape), embedding._head_row_ranges)

    outputs = []
    for table in (inner, HostTable()):
        embedding.ngram_embedding = table
        cache = model.make_cache()
        steps = [model(mx.array([[2, 3, 4]], dtype=mx.int32), cache=cache).logits]
        for token in (5, 6, 7):
            steps.append(model(mx.array([[token]], dtype=mx.int32), cache=cache).logits)
        mx.eval(steps)
        outputs.append(steps)
    assert len(used) == 4
    for a, b in zip(*outputs):
        assert mx.array_equal(a, b).item()


def test_ple_gathers_ahead_only_with_a_prefetching_table():
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    config = _tiny_config()
    model = LanguageModel(config.text_config, config)
    assert model.ple_gathers_ahead() is False
    ple = next(
        layer.ple
        for layer in model.model.layers
        if getattr(layer, "ple", None) is not None
    )
    ple.ple_embedding.ngram_embedding.prefetch = lambda indices: None
    assert model.ple_gathers_ahead() is True


def test_prompt_lookahead_keeps_the_schedulers_mrope_hook(monkeypatch):
    """The scheduler wraps prompt() to set mRoPE deltas first; the lookahead loop must run under it, not over it."""
    import omlx.scheduler as scheduler  # installs the wrapper

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_lm.generate import PromptProcessingBatch

    order = []
    monkeypatch.setattr(
        scheduler, "_prepare_mrope_prompt", lambda self: order.append("before")
    )

    class Model:
        def __call__(self, tokens, cache=None):
            order.append(("forward", tokens.shape[1]))

        def prefetch_ple(self, next_ids, current_ids):
            order.append(("prefetch", next_ids.shape[1]))

    PromptProcessingBatch(Model(), uids=[0], caches=[[]], prefill_step_size=4).prompt(
        [list(range(6))]
    )
    assert order == ["before", ("prefetch", 2), ("forward", 4), ("forward", 2)]


def test_disk_ple_cancels_displaced_queued_prefetches(tmp_path, monkeypatch):
    from threading import Event

    embedding, _ = _disk_ple(tmp_path, shards=3, rows=8, dims=64, bits=4)
    entered, release = Event(), Event()
    assemble = embedding._assemble

    def paused_assemble(host, plan):
        entered.set()
        assert release.wait(10)
        return assemble(host, plan)

    monkeypatch.setattr(embedding, "_assemble", paused_assemble)
    futures = []
    try:
        for index in range(10):
            embedding.prefetch(mx.array([[index]], dtype=mx.int32))
            futures.append(list(embedding._pending.values())[-1][1])
            if index == 0:
                assert entered.wait(10)
        assert len(embedding._pending) == 2
        assert futures[0].running()
        assert all(future.cancelled() for future in futures[1:8])
        assert sum(not future.done() for future in futures) == 3
    finally:
        release.set()
        embedding.close()


def test_disk_ple_close_drains_displaced_running_read(tmp_path, monkeypatch):
    from threading import Event, Thread

    embedding, _ = _disk_ple(tmp_path, shards=3, rows=8, dims=64, bits=4)
    entered, release, closing, closed = Event(), Event(), Event(), Event()
    assemble = embedding._assemble
    shutdown = embedding._prefetch_executor.shutdown
    readers = list(embedding._readers.values())
    errors = []

    def paused_assemble(host, plan):
        entered.set()
        assert release.wait(10)
        return assemble(host, plan)

    def observed_shutdown(*args, **kwargs):
        closing.set()
        return shutdown(*args, **kwargs)

    def close():
        try:
            embedding.close()
        except Exception as exc:
            errors.append(exc)
        finally:
            closed.set()

    monkeypatch.setattr(embedding, "_assemble", paused_assemble)
    monkeypatch.setattr(embedding._prefetch_executor, "shutdown", observed_shutdown)
    thread = Thread(target=close)
    try:
        embedding.prefetch(mx.array([[1]], dtype=mx.int32))
        active = next(iter(embedding._pending.values()))[1]
        assert entered.wait(10)
        embedding.prefetch(mx.array([[2]], dtype=mx.int32))
        embedding.prefetch(mx.array([[3]], dtype=mx.int32))
        assert all(future is not active for _, future in embedding._pending.values())
        thread.start()
        assert closing.wait(10)
        assert not closed.is_set()
        assert all(reader._mapping is not None for reader in readers)
    finally:
        release.set()
        if thread.ident is not None:
            thread.join(timeout=10)
        else:
            embedding.close()
    assert closed.is_set() and not errors
    assert active.result(timeout=10)
    assert all(reader._mapping is None for reader in readers)
    assert not embedding._pending
    embedding.prefetch(mx.array([[4]], dtype=mx.int32))
    assert not embedding._pending
    embedding.close()


def test_mtp_batched_positions_match_for_identical_rows():
    config = _tiny_config().text_config
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache, Qwen4ExpMTPModule
    import mlx.nn as nn

    mx.random.seed(17)
    head = Qwen4ExpMTPModule(config)
    head.eval()
    embed = nn.Embedding(config.vocab_size, config.hidden_size)
    hidden = mx.repeat(
        mx.random.normal((1, 5, config.hidden_size * config.hc_count)), 2, axis=0
    )
    tokens = mx.array([[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]])
    cache = [QSAKVCache()]
    for _ in range(2):
        output, _ = head(hidden, tokens, embed, cache)
        mx.eval(output)
        assert mx.allclose(output[0], output[1], atol=1e-6).item()
    assert cache[0].offset == 10


@pytest.fixture
def _depthwise_conv_state(monkeypatch):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import language

    monkeypatch.setitem(language._DEPTHWISE_CONV_STATE, "enabled", True)
    monkeypatch.setitem(language._DEPTHWISE_CONV_STATE, "validated", False)
    return language


def _depthwise_conv(channels, taps=4, dilation=3, dtype=mx.bfloat16, bias=False):
    conv = nn.Conv1d(
        channels,
        channels,
        kernel_size=taps,
        dilation=dilation,
        groups=channels,
        bias=bias,
    )
    conv.weight = (mx.random.normal(conv.weight.shape) * 0.3).astype(dtype)
    if bias:
        conv.bias = mx.random.normal((channels,)).astype(dtype)
    return conv


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("dilation,taps", [(3, 4), (1, 4), (2, 3)])
def test_ple_depthwise_conv_kernel_is_bit_equal_to_conv1d(
    _depthwise_conv_state, dtype, dilation, taps
):
    language = _depthwise_conv_state
    mx.random.seed(dilation * 10 + taps)
    conv = _depthwise_conv(320, taps=taps, dilation=dilation, dtype=dtype)
    for batch, rows in ((1, 1), (1, 7), (2, 33), (1, 517)):
        x = mx.random.normal((batch, rows + (taps - 1) * dilation, 320)).astype(dtype)
        got = language._depthwise_conv1d(conv, x)
        ref = conv(x)
        mx.eval(got, ref)
        assert got.shape == ref.shape and got.dtype == ref.dtype
        view = {mx.float32: mx.uint32}.get(dtype, mx.uint16)
        assert mx.array_equal(got.view(view), ref.view(view)).item()
    assert language._DEPTHWISE_CONV_STATE["validated"]


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_ple_depthwise_conv_one_pipeline_serves_every_length(
    _depthwise_conv_state, monkeypatch
):
    language = _depthwise_conv_state
    names = []
    real = mx.fast.metal_kernel

    def spy(*args, **kwargs):
        names.append(kwargs.get("name"))
        return real(*args, **kwargs)

    monkeypatch.setattr(language.mx.fast, "metal_kernel", spy)
    monkeypatch.setitem(language._DEPTHWISE_CONV_STATE, "kernel", None)
    conv = _depthwise_conv(64)
    for rows in (5, 9, 100):
        mx.eval(
            language._depthwise_conv1d(conv, mx.ones((1, rows + 9, 64), mx.bfloat16))
        )
    assert names == ["omlx_qwen4_depthwise_conv1d"]


def test_ple_depthwise_conv_unsupported_layouts_use_conv1d(
    _depthwise_conv_state, monkeypatch
):
    language = _depthwise_conv_state
    calls = []
    monkeypatch.setattr(
        language.mx.fast,
        "metal_kernel",
        lambda *a, **k: calls.append(k) or (_ for _ in ()).throw(AssertionError),
    )
    monkeypatch.setitem(language._DEPTHWISE_CONV_STATE, "kernel", None)
    x = mx.ones((1, 12, 64), mx.bfloat16)
    grouped = nn.Conv1d(64, 64, kernel_size=4, dilation=3, groups=32, bias=False)
    grouped.weight = grouped.weight.astype(mx.bfloat16)
    with_bias = _depthwise_conv(64, bias=True)
    padded = _depthwise_conv(64)
    padded.padding = 1
    mixed_dtype = _depthwise_conv(64, dtype=mx.float32)
    for conv in (grouped, with_bias, padded, mixed_dtype):
        mx.eval(language._depthwise_conv1d(conv, x))
    monkeypatch.setitem(language._DEPTHWISE_CONV_STATE, "enabled", False)
    mx.eval(language._depthwise_conv1d(_depthwise_conv(64), x))
    assert calls == []


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_ple_depthwise_conv_validation_mismatch_disables_kernel(
    _depthwise_conv_state, monkeypatch
):
    language = _depthwise_conv_state

    class Wrong:
        def __call__(self, inputs, **kwargs):
            return [mx.zeros(kwargs["output_shapes"][0], kwargs["output_dtypes"][0])]

    monkeypatch.setitem(language._DEPTHWISE_CONV_STATE, "kernel", Wrong())
    conv = _depthwise_conv(64)
    x = mx.random.normal((1, 20, 64)).astype(mx.bfloat16)
    out = language._depthwise_conv1d(conv, x)
    assert mx.array_equal(out, conv(x)).item()
    assert language._DEPTHWISE_CONV_STATE["enabled"] is False
    assert language._DEPTHWISE_CONV_STATE["validated"] is False


def test_qwen4_resident_ple_fuses_format_shards_exactly():
    """U31: format shards join into one FormatEmbedding, unequal rows and
    all, read by the format's own names."""
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import ShardedEmbedding

    from omlx.formats import testing
    from omlx.formats.linear import FormatEmbedding
    from tests.test_format_embedding import RowReader, _packed

    mx.random.seed(45)
    # Five shards over nine rows: 2, 2, 2, 2 and 1.
    embedding = ShardedEmbedding((2, 2, 2, 2, 1), 8)
    reader = RowReader()
    rows = _packed()
    with testing.verified("qwen4_exp"):
        shards, start = [], 0
        for size in embedding.shard_sizes:
            shards.append(
                FormatEmbedding(
                    reader,
                    4,
                    8,
                    8,
                    {name: v[start : start + size] for name, v in rows.items()},
                )
            )
            start += size
        embedding.shards = shards
        indices = mx.array([[8, 0, 5, 3]], dtype=mx.int32)
        want = embedding(indices)
        mx.eval(want)

        assert embedding.fuse_quantized_shards() is True
        fused = embedding.fused
        assert type(fused) is FormatEmbedding and fused.fmt is reader
        assert (fused.num_embeddings, fused.dims) == (9, 8)
        assert embedding.shards == []
        assert mx.array_equal(fused(indices), want).item()
        assert mx.array_equal(fused["codes"], rows["codes"]).item()

        # A shard that still holds a load's placeholder is refused.
        pending = ShardedEmbedding((2, 2, 2, 2, 1), 8)
        pending.shards = []
        start = 0
        for size in pending.shard_sizes:
            pending.shards.append(
                FormatEmbedding(
                    reader,
                    4,
                    8,
                    8,
                    {
                        name: mx.zeros_like(v[start : start + size])
                        for name, v in rows.items()
                    },
                    placeholders=True,
                )
            )
            start += size
        with pytest.raises(ValueError, match="placeholder"):
            pending.fuse_quantized_shards()

        # Shards of different readers do not join.
        other = ShardedEmbedding((2, 2, 2, 2, 1), 8)
        other.shards = []
        start = 0
        for index, size in enumerate(other.shard_sizes):
            other.shards.append(
                FormatEmbedding(
                    RowReader() if index == 0 else reader,
                    4,
                    8,
                    8,
                    {name: v[start : start + size] for name, v in rows.items()},
                )
            )
            start += size
        assert other.fuse_quantized_shards() is False


def test_qwen4_resident_format_ple_uses_droppable_load_sources():
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from types import SimpleNamespace

    from mlx_vlm.models.qwen4_exp.language import ShardedEmbedding

    from omlx.formats import testing
    from omlx.formats.linear import FormatEmbedding

    rows, dims = (5, 7), 64
    layers = []
    for index, count in enumerate(rows):
        mx.random.seed(50 + index)
        w = mx.random.normal((count, dims)).astype(mx.float32)
        packed = mx.quantize(w, group_size=64, bits=4)
        with testing.verified("qwen4_exp"):
            layers.append(
                FormatEmbedding(
                    "affine",
                    4,
                    64,
                    dims,
                    dict(zip(("weight", "scales", "biases"), packed)),
                )
            )
    embedding = ShardedEmbedding(rows, dims)
    embedding.shards = list(layers)
    calls = []
    provided = []

    def load_sources():
        calls.append(1)
        provided.extend(
            SimpleNamespace(
                weight=layer["weight"],
                scales=layer["scales"] + 1,
                biases=layer["biases"] + 1,
            )
            for layer in layers
        )
        return provided

    with testing.verified("qwen4_exp"):
        assert embedding.fuse_quantized_shards(load_sources) is True
    assert len(calls) == 1
    fused = embedding.fused
    for name in fused._tensors:
        expected = mx.concatenate(
            [getattr(source, name) for source in provided], axis=0
        )
        assert mx.array_equal(fused[name], expected).item()
    shard_scales = mx.concatenate([layer["scales"] for layer in layers], axis=0)
    assert not mx.array_equal(fused["scales"], shard_scales).item()


def test_qwen4_resident_format_ple_falls_back_on_row_count_mismatch():
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from types import SimpleNamespace

    from mlx_vlm.models.qwen4_exp.language import ShardedEmbedding

    from omlx.formats import testing
    from omlx.formats.linear import FormatEmbedding

    rows, dims = (5, 7), 64
    layers = []
    for index, count in enumerate(rows):
        mx.random.seed(70 + index)
        w = mx.random.normal((count, dims)).astype(mx.float32)
        packed = mx.quantize(w, group_size=64, bits=4)
        with testing.verified("qwen4_exp"):
            layers.append(
                FormatEmbedding(
                    "affine",
                    4,
                    64,
                    dims,
                    dict(zip(("weight", "scales", "biases"), packed)),
                )
            )
    embedding = ShardedEmbedding(rows, dims)
    embedding.shards = list(layers)

    def swapped():
        # The sources hold one another's rows: the join must fall back.
        return [
            SimpleNamespace(**{name: layers[1][name] for name in layers[1]._tensors}),
            SimpleNamespace(**{name: layers[0][name] for name in layers[0]._tensors}),
        ]

    with testing.verified("qwen4_exp"):
        assert embedding.fuse_quantized_shards(swapped) is True
    for name in embedding.fused._tensors:
        expected = mx.concatenate([layer[name] for layer in layers], axis=0)
        assert mx.array_equal(embedding.fused[name], expected).item()

    embedding = ShardedEmbedding(rows, dims)
    embedding.shards = list(layers)

    def truncated():
        return [
            (
                SimpleNamespace(
                    weight=layer["weight"],
                    scales=layer["scales"][:3],
                    biases=layer["biases"],
                )
                if index == 0
                else SimpleNamespace(**{name: layer[name] for name in layer._tensors})
            )
            for index, layer in enumerate(layers)
        ]

    with testing.verified("qwen4_exp"):
        assert embedding.fuse_quantized_shards(truncated) is True
    for name in embedding.fused._tensors:
        expected = mx.concatenate([layer[name] for layer in layers], axis=0)
        assert mx.array_equal(embedding.fused[name], expected).item()

    embedding = ShardedEmbedding(rows, dims)
    embedding.shards = list(layers)

    def narrowed():
        # Same rows, another trailing width: a trailing-axis mismatch.
        return [
            (
                SimpleNamespace(
                    weight=layer["weight"],
                    scales=mx.concatenate([layer["scales"], layer["scales"]], axis=1),
                    biases=layer["biases"],
                )
                if index == 0
                else SimpleNamespace(**{name: layer[name] for name in layer._tensors})
            )
            for index, layer in enumerate(layers)
        ]

    with testing.verified("qwen4_exp"):
        assert embedding.fuse_quantized_shards(narrowed) is True
    for name in embedding.fused._tensors:
        expected = mx.concatenate([layer[name] for layer in layers], axis=0)
        assert mx.array_equal(embedding.fused[name], expected).item()


def test_qwen4_resident_format_ple_falls_back_on_mismatched_sources():
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from types import SimpleNamespace

    from mlx_vlm.models.qwen4_exp.language import ShardedEmbedding

    from omlx.formats import testing
    from omlx.formats.linear import FormatEmbedding

    rows, dims = (5, 7), 64
    layers = []
    for index, count in enumerate(rows):
        mx.random.seed(60 + index)
        w = mx.random.normal((count, dims)).astype(mx.float32)
        packed = mx.quantize(w, group_size=64, bits=4)
        with testing.verified("qwen4_exp"):
            layers.append(
                FormatEmbedding(
                    "affine",
                    4,
                    64,
                    dims,
                    dict(zip(("weight", "scales", "biases"), packed)),
                )
            )
    embedding = ShardedEmbedding(rows, dims)
    embedding.shards = list(layers)

    def load_sources():
        return [
            SimpleNamespace(
                weight=layer["weight"],
                scales=layer["scales"].astype(mx.float16),
                biases=layer["biases"],
            )
            for layer in layers
        ]

    with testing.verified("qwen4_exp"):
        assert embedding.fuse_quantized_shards(load_sources) is True
    for name in embedding.fused._tensors:
        expected = mx.concatenate([layer[name] for layer in layers], axis=0)
        assert mx.array_equal(embedding.fused[name], expected).item()


def test_uniform_affine_layout_rejects_non_uint32_weight():
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from types import SimpleNamespace

    from mlx_vlm.models.qwen4_exp.language import ShardedEmbedding

    embedding = ShardedEmbedding((8, 8), 8)
    embedding.shards = [
        SimpleNamespace(
            mode="affine",
            bits=4,
            group_size=32,
            weight=mx.zeros((8, 1), dtype=mx.float32),
            scales=mx.zeros((8, 1), dtype=mx.bfloat16),
            biases=mx.zeros((8, 1), dtype=mx.bfloat16),
        )
        for _ in range(2)
    ]
    assert embedding._uniform_affine_layout() is False


def test_qwen4_windowed_ple_refuses_unfilled_format_shard(monkeypatch):
    from omlx import formats
    from omlx.formats import linear as formats_linear
    from omlx.formats import testing

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import language as vendored_language

    formats.load()
    monkeypatch.setattr(formats, "_FORMATS", dict(formats._FORMATS))
    dims, rows = 32, 4
    tensors = {
        "weight": mx.zeros((rows, dims * 4 // 32), mx.uint32),
        "scales": mx.ones((rows, dims // 32), mx.bfloat16),
        "biases": mx.zeros((rows, dims // 32), mx.bfloat16),
    }
    with testing.verified("qwen4_exp"):
        shards = [
            formats_linear.FormatEmbedding(
                "affine", 4, 32, dims, dict(tensors), placeholders=True
            )
            for _ in range(2)
        ]
    table = vendored_language.ShardedEmbedding((rows, rows), dims)
    table.shards = shards
    assert table._uniform_affine_layout() == (4, 1)
    assert (
        table._windowed_lookup(
            mx.array([[0, rows]]), ((0, rows), (rows, 2 * rows))
        )
        is None
    )
    with pytest.raises(ValueError, match="placeholder"):
        table(mx.array([[0, rows]]), ((0, rows), (rows, 2 * rows)))


def test_qwen4_resident_format_ple_fuses_outside_load(monkeypatch):
    from omlx import formats
    from omlx.formats import linear as formats_linear
    from omlx.formats import testing
    from tests.test_format_embedding import RowReader

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import language as vendored_language

    formats.load()
    monkeypatch.setattr(formats, "_FORMATS", dict(formats._FORMATS))
    if "embedding_test" not in formats._FORMATS:
        formats.register(RowReader())
    dims, rows = 8, 4
    tensors = {
        "codes": mx.zeros((rows, dims), mx.float32),
        "offset": mx.ones((rows, 1), mx.float32),
    }
    with testing.verified("qwen4_exp"):
        shards = [
            formats_linear.FormatEmbedding(
                "embedding_test", 8, 1, dims, dict(tensors)
            )
            for _ in range(2)
        ]
    table = vendored_language.ShardedEmbedding((rows, rows), dims)
    table.shards = shards
    assert table.fuse_quantized_shards() is True


def test_qwen4_resident_affine_ple_refuses_unfilled_later_shard(monkeypatch):
    from omlx import formats
    from omlx.formats import linear as formats_linear
    from omlx.formats import testing

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import language as vendored_language

    formats.load()
    monkeypatch.setattr(formats, "_FORMATS", dict(formats._FORMATS))
    dims, rows = 32, 4
    loaded_tensors = {
        "weight": mx.zeros((rows, dims * 4 // 32), mx.uint32),
        "scales": mx.ones((rows, dims // 32), mx.bfloat16),
        "biases": mx.zeros((rows, dims // 32), mx.bfloat16),
    }
    placeholder_tensors = {
        "weight": mx.zeros((rows, dims * 4 // 32), mx.uint32),
        "scales": mx.ones((rows, dims // 32), mx.float32),
        "biases": mx.zeros((rows, dims // 32), mx.float32),
    }
    with testing.verified("qwen4_exp"):
        shards = [
            formats_linear.FormatEmbedding(
                "affine", 4, 32, dims, loaded_tensors, placeholders=False
            ),
            formats_linear.FormatEmbedding(
                "affine", 4, 32, dims, placeholder_tensors, placeholders=True
            ),
        ]
    table = vendored_language.ShardedEmbedding((rows, rows), dims)
    table.shards = shards
    with pytest.raises(ValueError, match="placeholder"):
        table.fuse_quantized_shards()


def test_qwen4_resident_format_ple_rejects_mismatched_bias_dtype(monkeypatch):
    from omlx import formats
    from omlx.formats import linear as formats_linear
    from omlx.formats import testing
    from tests.test_format_embedding import RowReader

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import language as vendored_language

    formats.load()
    monkeypatch.setattr(formats, "_FORMATS", dict(formats._FORMATS))
    if "embedding_test" not in formats._FORMATS:
        formats.register(RowReader())
    dims, rows = 8, 4
    tensors = {
        "codes": mx.zeros((rows, dims), mx.float32),
        "offset": mx.ones((rows, 1), mx.float32),
    }
    with testing.verified("qwen4_exp"):
        bad = [
            formats_linear.FormatEmbedding(
                "embedding_test",
                8,
                1,
                dims,
                dict(tensors),
                bias=mx.zeros((rows,), mx.float16),
            ),
            formats_linear.FormatEmbedding(
                "embedding_test",
                8,
                1,
                dims,
                dict(tensors),
                bias=mx.zeros((rows,), mx.bfloat16),
            ),
        ]
        good = [
            formats_linear.FormatEmbedding(
                "embedding_test",
                8,
                1,
                dims,
                dict(tensors),
                bias=mx.ones((rows,), mx.float16),
            )
            for _ in range(2)
        ]
    bad_table = vendored_language.ShardedEmbedding((rows, rows), dims)
    bad_table.shards = bad
    assert bad_table.fuse_quantized_shards() is False

    good_table = vendored_language.ShardedEmbedding((rows, rows), dims)
    good_table.shards = good
    assert good_table.fuse_quantized_shards() is True
    assert good_table.fused["bias"].dtype == mx.float16
    assert good_table.fused["bias"].shape == (2 * rows,)


def test_qwen4_resident_ple_fusion_passes_checkpoint_check(
    tmp_path, monkeypatch
):
    import json

    from omlx import formats
    from omlx.formats import testing
    from omlx.patches import format_load
    from tests.test_format_embedding import RowReader

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import language as vendored_language

    formats.load()
    monkeypatch.setattr(formats, "_FORMATS", dict(formats._FORMATS))
    format_load.apply_format_load_patch()
    if "embedding_test" not in formats._FORMATS:
        formats.register(RowReader())
    config = {
        "model_type": "qwen4_exp",
        "omlx_quant_formats": {"embedding_test": {}},
        "quantization": {
            "table.shards.0": {"mode": "embedding_test"},
            "table.shards.1": {"mode": "embedding_test"},
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    dims, rows = 8, 4
    with testing.verified("qwen4_exp"), format_load.loading(tmp_path) as checkpoint:
        table = vendored_language.ShardedEmbedding((rows, rows), dims)
        shards = []
        for _ in range(2):
            shard = nn.Embedding(rows, dims)
            shard.set_dtype(mx.float32)
            built = shard.to_quantized(
                group_size=1, bits=8, mode="embedding_test"
            )
            built["codes"] = mx.zeros((rows, dims), mx.float32)
            built["offset"] = mx.ones((rows, 1), mx.float32)
            shards.append(built)
        table.shards = shards

        class Holder(nn.Module):
            def __init__(self, held):
                super().__init__()
                self.table = held

        holder = Holder(table)
        assert table.fuse_quantized_shards() is True
        checkpoint.check(holder)
    assert type(table.fused).__name__ == "FormatEmbedding"


def test_qwen4_resident_ple_fusion_defers_unfilled_active_load_to_format_refused_error(
    tmp_path, monkeypatch
):
    import json

    from omlx import formats
    from omlx.formats import testing
    from omlx.patches import format_load
    from tests.test_format_embedding import RowReader

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import language as vendored_language

    formats.load()
    monkeypatch.setattr(formats, "_FORMATS", dict(formats._FORMATS))
    format_load.apply_format_load_patch()
    if "embedding_test" not in formats._FORMATS:
        formats.register(RowReader())
    config = {
        "model_type": "qwen4_exp",
        "omlx_quant_formats": {"embedding_test": {}},
        "quantization": {
            "table.shards.0": {"mode": "embedding_test"},
            "table.shards.1": {"mode": "embedding_test"},
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    dims, rows = 8, 4
    with testing.verified("qwen4_exp"), format_load.loading(tmp_path) as checkpoint:
        table = vendored_language.ShardedEmbedding((rows, rows), dims)
        shards = []
        for idx in range(2):
            shard = nn.Embedding(rows, dims)
            shard.set_dtype(mx.float32)
            built = shard.to_quantized(
                group_size=1, bits=8, mode="embedding_test"
            )
            built["codes"] = mx.zeros((rows, dims), mx.float32)
            if idx == 0:
                built["offset"] = mx.ones((rows, 1), mx.float32)
            shards.append(built)
        table.shards = shards

        class Holder(nn.Module):
            def __init__(self, held):
                super().__init__()
                self.table = held

        holder = Holder(table)
        assert table.fuse_quantized_shards() is False
        assert getattr(table, "fused", None) is None and len(table.shards) == 2
        with pytest.raises(formats.FormatRefusedError) as refused:
            checkpoint.check(holder)
        assert "table.shards.1" in refused.value.reason
        assert "offset" in refused.value.reason


def test_qwen4_resident_ple_fusion_top_level_affine_mode_checks_and_refuses_sharding(
    tmp_path, monkeypatch
):
    import json

    from omlx import formats
    from omlx.formats import testing
    from omlx.patches import format_load

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import language as vendored_language

    formats.load()
    monkeypatch.setattr(formats, "_FORMATS", dict(formats._FORMATS))
    format_load.apply_format_load_patch()
    config = {
        "model_type": "qwen4_exp",
        "quantization": {"mode": "affine", "group_size": 32, "bits": 4},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    dims, rows = 32, 4
    with testing.verified("qwen4_exp"), format_load.loading(tmp_path) as checkpoint:
        table = vendored_language.ShardedEmbedding((rows, rows), dims)
        shards = []
        for _ in range(2):
            shard = nn.Embedding(rows, dims)
            shard.set_dtype(mx.bfloat16)
            built = shard.to_quantized(group_size=32, bits=4, mode="affine")
            built["weight"] = mx.zeros((rows, dims * 4 // 32), mx.uint32)
            built["scales"] = mx.ones((rows, dims // 32), mx.bfloat16)
            built["biases"] = mx.zeros((rows, dims // 32), mx.bfloat16)
            shards.append(built)
        table.shards = shards

        class Holder(nn.Module):
            def __init__(self, held):
                super().__init__()
                self.table = held

        holder = Holder(table)
        assert table.fuse_quantized_shards() is True
        checkpoint.check(holder)
    assert type(table.fused).__name__ == "FormatEmbedding"
    with pytest.raises(formats.FormatRefusedError) as refused:
        holder._omlx_refuse_sharding()
    assert refused.value.mode == "affine"


def test_qwen4_windowed_ple_rebinds_recast_shards(monkeypatch):
    from omlx import formats
    from omlx.formats import linear as formats_linear
    from omlx.formats import testing

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import language as vendored_language

    formats.load()
    monkeypatch.setattr(formats, "_FORMATS", dict(formats._FORMATS))
    mx.random.seed(41)
    dims, rows = 64, 4
    shards = []
    with testing.verified("qwen4_exp"):
        for _ in range(2):
            dense = nn.Embedding(rows, dims)
            dense.set_dtype(mx.bfloat16)
            stock = dense.to_quantized(group_size=32, bits=4)
            tensors = {name: stock[name] for name in ("weight", "scales", "biases")}
            shards.append(
                formats_linear.FormatEmbedding("affine", 4, 32, dims, tensors)
            )
    table = vendored_language.ShardedEmbedding((rows, rows), dims)
    table.shards = shards
    indices = mx.array([[1, rows + 2]])
    ranges = ((0, rows), (rows, 2 * rows))

    def _expected():
        full = mx.concatenate(
            [
                mx.dequantize(
                    shard.weight,
                    shard.scales,
                    shard.biases,
                    group_size=32,
                    bits=4,
                )
                for shard in shards
            ],
            axis=0,
        )
        return full[indices]

    before = table._windowed_lookup(indices, ranges)
    expected_bf16 = _expected()
    assert before is not None and before.dtype == mx.bfloat16
    assert mx.array_equal(
        before.view(mx.uint16), expected_bf16.view(mx.uint16)
    ).item()
    weight_before = [shard.weight for shard in shards]
    for shard in shards:
        shard.set_dtype(mx.float16)
    assert all(shard.weight is orig for shard, orig in zip(shards, weight_before))
    after = table._windowed_lookup(indices, ranges)
    expected_fp16 = _expected()
    assert after is not None and after.dtype == mx.float16
    assert not mx.array_equal(
        before.view(mx.uint16), expected_fp16.view(mx.uint16)
    ).item()
    assert mx.array_equal(
        after.view(mx.uint16), expected_fp16.view(mx.uint16)
    ).item()


def test_qwen4_resident_ple_fusion_preserves_eval_and_no_grad(monkeypatch):
    from omlx import formats
    from omlx.formats import linear as formats_linear
    from omlx.formats import testing

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import language as vendored_language

    formats.load()
    monkeypatch.setattr(formats, "_FORMATS", dict(formats._FORMATS))
    dims, rows = 32, 4
    shards = []
    with testing.verified("qwen4_exp"):
        for _ in range(2):
            stock = nn.Embedding(rows, dims).to_quantized(group_size=32, bits=4)
            tensors = {name: stock[name] for name in ("weight", "scales", "biases")}
            shard = formats_linear.FormatEmbedding("affine", 4, 32, dims, tensors)
            shard.eval()
            shard.unfreeze(keys=["scales"], recurse=False)
            shards.append(shard)
    table = vendored_language.ShardedEmbedding((rows, rows), dims)
    table.shards = shards
    assert table.fuse_quantized_shards() is True
    assert table.fused.training is False
    assert table.fused._no_grad == {"weight", "biases"}

_FP8_ROWS = [[1.0, -0.5, 0.25, -2.0], [0.125, 3.0, -1.5, 0.0]]


def test_disk_ple_fp8_rows_decode_to_bf16():
    """SSD reader: raw F8_E4M3 rows decode via from_fp8 (caller scales)."""
    import numpy as np

    cls = qwen4_language._SafeTensorMMap
    codes = np.asarray(mx.to_fp8(mx.array(_FP8_ROWS, dtype=mx.bfloat16)))
    assert codes.dtype == np.uint8
    out = cls.to_mx(codes, "F8_E4M3")
    expected = mx.from_fp8(mx.array(codes), dtype=mx.bfloat16)
    mx.eval(out, expected)
    assert out.dtype == mx.bfloat16
    assert mx.array_equal(out, expected).item()
    assert out.tolist() == _FP8_ROWS
    bf16_codes = np.array([[0x3F80, 0xBF80]], dtype=np.uint16)
    bf = cls.to_mx(bf16_codes, "BF16")
    assert bf.dtype == mx.bfloat16
    assert float(bf[0, 0].item()) == 1.0
    assert float(bf[0, 1].item()) == -1.0


def test_disk_backed_fp8_ple_reads_and_scales_rows(tmp_path):
    """SSD PLE on an FP8 graft: F8_E4M3 shards are read from the mmap, decoded
    with from_fp8, and scaled once by the shared weight_scale."""
    import numpy as np

    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    runtime = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding"
    rows = {
        f"{runtime}.shards.0.weight": _FP8_ROWS,
        f"{runtime}.shards.1.weight": [[-1.0, 0.5, 2.0, -0.25], [4.0, -3.0, 0.0, 1.5]],
    }
    header, payload = {}, b""
    for key, values in rows.items():
        data = np.asarray(mx.to_fp8(mx.array(values, dtype=mx.bfloat16))).tobytes()
        header[key] = {
            "dtype": "F8_E4M3",
            "shape": [2, 4],
            "data_offsets": [len(payload), len(payload) + len(data)],
        }
        payload += data
    blob = json.dumps(header).encode()
    blob += b" " * ((-len(blob)) % 8)
    filename = "model-ple-fp8-00000-of-00001.safetensors"
    (tmp_path / filename).write_bytes(len(blob).to_bytes(8, "little") + blob + payload)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(rows, filename)}), encoding="utf-8"
    )

    embedding = qwen4_language.DiskBackedShardedEmbedding(
        tmp_path, prefix, (2, 2), dims=4
    )
    try:
        embedding.weight_scale = mx.array([0.5], dtype=mx.bfloat16)
        values = embedding(mx.array([[3, 0]], dtype=mx.int32))
        mx.eval(values)
        assert values.dtype == mx.bfloat16
        assert values.tolist() == [[[2.0, -1.5, 0.0, 0.75], [0.5, -0.25, 0.125, -1.0]]]
        assert embedding.last_touched_shards == (0, 1)
        assert embedding.rows_read == 2
    finally:
        embedding.close()


def test_sharded_embedding_applies_shared_fp8_scale_after_decode():
    """Resident PLE: uint8 shard values decode via from_fp8, then weight_scale."""
    cls = qwen4_language.ShardedEmbedding
    codes = mx.to_fp8(mx.array(_FP8_ROWS, dtype=mx.bfloat16))

    class _Shard:
        def __call__(self, indices):
            return mx.take(codes, indices, axis=0)

    embed = cls.__new__(cls)
    embed.shards = [_Shard()]
    embed.shard_offsets = [0, 2]
    embed.dims = 4
    embed.weight_scale = mx.array([0.5], dtype=mx.bfloat16)
    indices = mx.array([1, 0])
    out = embed(indices)
    expected = (
        mx.from_fp8(mx.take(codes, indices, axis=0), dtype=mx.bfloat16)
        * embed.weight_scale
    )
    mx.eval(out, expected)
    assert out.dtype == mx.bfloat16
    assert mx.array_equal(out, expected).item()


def test_qwen4_disarms_row_exact_but_keeps_the_wide_copy_window():
    """Rule 33: qwen4_exp verify rows take batched routes, so the model no
    longer opts into row-exact arithmetic; the context-copy drafter keeps its
    15-token window through its own marker."""
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    language, owner = _make_bound_qwen4_language_model(_tiny_config())
    model = SimpleNamespace(language_model=language, mtp=owner.mtp)
    assert bg._row_exact_verify(model) is False
    assert bg._wide_copy_window(model) is True
