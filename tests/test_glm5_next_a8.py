# SPDX-License-Identifier: Apache-2.0
"""Tests for GLM-5.3-Flash INT8-activation (A8) prefill routing."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.cluster import inference_worker
from omlx.cluster.deployment import ClusterDeployment, ClusterHost
from omlx.cluster.launch import build_mlx_launch_argv
from omlx.cluster.performance import ExecutionSettings, execution_profile
from omlx.cluster.planner import PipelineAssignment
from omlx.custom_kernels.quant_matmul import fast as quant_fast
from omlx.model_settings import a8_prefill_fast_on, oq_a8_model_supported
from omlx.patches.deepseek_v41.a8 import _PLAN
from omlx.patches.glm5_next_mlx_lm import apply_glm5_next_mlx_lm_patch
from omlx.patches.mlx_vlm_glm5_next_compat import a8 as glm5_a8
from omlx.patches.qwen35_oq_a8 import _ACT_MODE_G64, _ACT_MODE_ROW
from tests.test_cluster_pipeline_compat import _GLM5_NEXT_TEXT


def _build_quantized_glm5(num_layers: int = 8, start_idx: int = 0):
    assert apply_glm5_next_mlx_lm_patch()
    from mlx_lm.models import glm5_next

    text = dict(_GLM5_NEXT_TEXT)
    text["num_hidden_layers"] = num_layers
    text["layer_types"] = [
        "deepseek_sparse_attention" if i % 2 == 1 else "linear_attention"
        for i in range(num_layers)
    ]
    text["mlp_layer_types"] = [
        "dense" if i < 1 else "sparse" for i in range(num_layers)
    ]
    text["indexer_types"] = ["full"] * num_layers
    text["first_k_dense_replace"] = 1
    args = glm5_next.ModelArgs.from_dict(
        {"model_type": "glm5_next", "text_config": text}
    )
    mx.random.seed(13)
    model = glm5_next.Model(args)
    nn.quantize(
        model,
        64,
        4,
        class_predicate=lambda path, mod: hasattr(mod, "to_quantized")
        and getattr(mod, "weight", None) is not None
        and mod.weight.shape[-1] % 64 == 0,
    )
    # Cast scales/biases to bfloat16 to match real checkpoints
    for _, mod in model.named_modules():
        for attr in ("scales", "biases"):
            val = getattr(mod, attr, None)
            if isinstance(val, mx.array) and val.dtype == mx.float32:
                setattr(mod, attr, val.astype(mx.bfloat16))
    if start_idx:
        model.language_model.model.start_idx = start_idx
    mx.eval(model.parameters())
    return model


def test_model_settings_supports_glm5_next_and_fast_flag():
    assert oq_a8_model_supported("glm5_next") is True
    assert oq_a8_model_supported("glm5_next_text") is True
    assert a8_prefill_fast_on(None) is False
    assert a8_prefill_fast_on(SimpleNamespace(a8_prefill_fast=False)) is False
    assert a8_prefill_fast_on(SimpleNamespace(a8_prefill_fast=True)) is True


def test_cluster_a8_prefill_fast_cli_and_settings_round_trip():
    default = execution_profile("balanced")
    assert default.a8_prefill is False
    assert default.a8_prefill_fast is False

    fast = replace(default, a8_prefill=True, a8_prefill_fast=True)
    rebuilt = ExecutionSettings.from_dict(fast.to_dict())
    assert rebuilt.a8_prefill is True
    assert rebuilt.a8_prefill_fast is True

    parser = inference_worker.build_parser()
    base = [
        "--model",
        "/tmp/m",
        "--backend",
        "ring",
        "--port",
        "8000",
        "--deployment-id",
        "d1",
        "--plan-hash",
        "h1",
        "--plan",
        "/tmp/p.json",
    ]
    parsed = parser.parse_args([*base, "--a8-prefill", "--a8-prefill-fast"])
    exec_cfg = inference_worker._execution_settings(parsed)
    assert exec_cfg.a8_prefill is True
    assert exec_cfg.a8_prefill_fast is True

    dep = ClusterDeployment(
        deployment_id="dep-1",
        model="org/model",
        backend="ring",
        hosts=(
            ClusterHost("local", "127.0.0.1", ("10.0.0.1",)),
            ClusterHost("peer", "user@peer.local", ("10.0.0.2",)),
        ),
        assignments=(
            PipelineAssignment("local", 0, 4, 8, 4, 1, 1, 16),
            PipelineAssignment("peer", 1, 0, 4, 4, 1, 1, 16),
        ),
        plan_hash="b" * 64,
        execution=fast,
    )
    argv = build_mlx_launch_argv(
        dep,
        hostfile=Path("/tmp/hosts.json"),
        api_port=8000,
        collective_port=18000,
        state_dir="/tmp/state",
    )
    assert "--a8-prefill" in argv
    assert "--a8-prefill-fast" in argv


@pytest.mark.skipif(
    not quant_fast.oq_a8_available(),
    reason="native A8 quant_matmul extension is not built",
)
def test_glm5_next_a8_tag_accurate_vs_fast_and_skips_indexer():
    # Accurate default: every layer uses GS64 group scales; indexer projections skipped.
    model_acc = _build_quantized_glm5(num_layers=8, start_idx=0)
    tagged = glm5_a8.tag(model_acc, min_tokens=128, row_scales_after=None)
    assert tagged > 0
    for layer in model_acc.language_model.model.layers:
        for name, mod in layer.named_modules():
            if name.endswith(glm5_a8._INDEXER):
                assert getattr(mod, _PLAN, None) is None
            plan_tag = getattr(mod, _PLAN, None)
            if plan_tag is not None:
                assert plan_tag[0].act_mode == _ACT_MODE_G64
        switch = getattr(getattr(layer, "mlp", None), "switch_mlp", None)
        if switch is not None:
            assert getattr(switch, glm5_a8._ROUTED) == (128, True)

    # Fast mode (row_scales_after=6): global layers 0..5 GS64, layers 6..7 per-row.
    model_fast = _build_quantized_glm5(num_layers=8, start_idx=0)
    glm5_a8.tag(model_fast, min_tokens=128, row_scales_after=6)
    for idx, layer in enumerate(model_fast.language_model.model.layers):
        expect_g64 = idx < 6
        expect_mode = _ACT_MODE_G64 if expect_g64 else _ACT_MODE_ROW
        for _, mod in layer.named_modules():
            plan_tag = getattr(mod, _PLAN, None)
            if plan_tag is not None:
                assert plan_tag[0].act_mode == expect_mode
        switch = getattr(getattr(layer, "mlp", None), "switch_mlp", None)
        if switch is not None:
            assert getattr(switch, glm5_a8._ROUTED) == (128, expect_g64)

    # Pipeline stage starting at global layer 23: all layers >= 6 use per-row in fast mode.
    model_stage = _build_quantized_glm5(num_layers=2, start_idx=23)
    glm5_a8.tag(model_stage, min_tokens=128, row_scales_after=6)
    for layer in model_stage.language_model.model.layers:
        switch = getattr(getattr(layer, "mlp", None), "switch_mlp", None)
        if switch is not None:
            assert getattr(switch, glm5_a8._ROUTED) == (128, False)


@pytest.mark.skipif(
    not quant_fast.oq_a8_available(),
    reason="native A8 quant_matmul extension is not built",
)
def test_glm5_next_a8_prefill_matches_a16_closely_and_untagged_is_unchanged():
    model_ref = _build_quantized_glm5(num_layers=4, start_idx=0)
    model_acc = _build_quantized_glm5(num_layers=4, start_idx=0)
    model_fast = _build_quantized_glm5(num_layers=4, start_idx=0)

    glm5_a8.tag(model_acc, min_tokens=128, row_scales_after=None)
    glm5_a8.tag(model_fast, min_tokens=128, row_scales_after=2)

    mx.random.seed(99)
    tokens = mx.random.randint(0, 1024, (1, 160))
    # Embed tokens in bf16 to match real checkpoints
    for m in (model_ref, model_acc, model_fast):
        ew = m.language_model.model.embed_tokens
        if hasattr(ew, "weight") and ew.weight.dtype == mx.float32:
            ew.weight = ew.weight.astype(mx.bfloat16)

    y_ref = model_ref(tokens, cache=model_ref.make_cache())
    y_acc = model_acc(tokens, cache=model_acc.make_cache())
    y_fast = model_fast(tokens, cache=model_fast.make_cache())
    mx.eval(y_ref, y_acc, y_fast)

    assert mx.isfinite(y_acc).all().item()
    assert mx.isfinite(y_fast).all().item()
    rel_acc = (
        mx.linalg.norm((y_acc - y_ref).astype(mx.float32))
        / mx.linalg.norm(y_ref.astype(mx.float32))
    ).item()
    rel_fast = (
        mx.linalg.norm((y_fast - y_ref).astype(mx.float32))
        / mx.linalg.norm(y_ref.astype(mx.float32))
    ).item()
    assert rel_acc < 0.10, f"accurate A8 relative error too large: {rel_acc}"
    assert rel_fast < 0.15, f"fast A8 relative error too large: {rel_fast}"


@pytest.mark.skipif(
    not quant_fast.oq_a8_available(),
    reason="native A8 quant_matmul extension is not built",
)
def test_glm5_next_a8_dense_handles_non_contiguous_last_axis_slice():
    """Regression: KDA passes proj[..., a:b] slices to f_b_proj / g_b_proj."""
    from omlx.patches.deepseek_v41.a8 import tag_dense_a8

    mx.random.seed(7)
    big = mx.random.normal((1, 256, 512)).astype(mx.bfloat16)
    x_slice = big[..., 128:256]
    lin = nn.Linear(128, 256, bias=False).to_quantized(group_size=64, bits=8)
    lin.scales = lin.scales.astype(mx.bfloat16)
    lin.biases = lin.biases.astype(mx.bfloat16)
    tag_dense_a8(
        SimpleNamespace(
            layers=[SimpleNamespace(named_modules=lambda: [("f_b_proj", lin)])]
        ),
        128,
        group_scales=True,
    )
    y_ref = lin(x_slice)
    y_a8 = glm5_a8.dense(lin, x_slice)
    mx.eval(y_ref, y_a8)
    rel = (
        mx.linalg.norm((y_a8 - y_ref).astype(mx.float32))
        / mx.linalg.norm(y_ref.astype(mx.float32))
    ).item()
    assert rel < 0.02, f"non-contiguous slice corrupted A8 output: rel={rel}"
