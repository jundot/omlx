# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5 / NemoChonk stages must reproduce the oMLX contract fixture."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

_import = importlib.import_module
families = _import("omlx_cuda_helper.families")
mistral_large5 = _import("omlx_cuda_helper.families.mistral_large5")
load_stage = _import("omlx_cuda_helper.families.mistral_large5.stage").load_stage

FIXTURE = Path(__file__).parents[3] / "tests/fixtures/prefill_contract/mistral_large5"
pytestmark = pytest.mark.skipif(
    not FIXTURE.exists(), reason="the oMLX contract fixture is not next to this tree"
)


def _case():
    meta = json.loads((FIXTURE / "meta.json").read_text())
    data = np.load(FIXTURE / "case.npz")
    arrays = {name: (data[name], dtype) for name, dtype, _, _ in meta["manifest"]}
    return meta, arrays


def _group(arrays, tag):
    return {n[len(tag) :]: v for n, v in arrays.items() if n.startswith(tag)}


def _replay(bounds):
    meta, arrays = _case()
    k, sizes, skip = meta["layers"], meta["sizes"], meta["prefix_chunks"]
    assert meta["contract"] == mistral_large5.CONTRACT
    assert all(a >= mistral_large5.FIRST_STAGE_MIN for a in bounds[1:-1])
    stages = [
        load_stage(FIXTURE / "model", first, last)
        for first, last in zip(bounds, bounds[1:])
    ]
    for stage in stages:
        stage.drop_layer()
        stage.add_layer()
    jobs = [stage.new_job(min(stage.last, k) - stage.first) for stage in stages]
    for stage, job in zip(stages, jobs):
        stage.enable_kernels()
        stage.load_prefix(job, _group(arrays, "p:"))
    tokens = np.asarray(meta["ids"], dtype=np.int32)[sum(sizes[:skip]) :]
    start = 0
    for index, size in enumerate(sizes[skip:]):
        boundary, state = {}, {}
        for stage, job in zip(stages, jobs):
            boundary, own = stage.run(
                job,
                start=start,
                tokens=tokens[start : start + size],
                boundary=boundary or None,
                inputs=_group(arrays, f"in{index}:"),
                following=0,
                capture=None,
            )
            assert all(
                stage.first <= int(name.split(".")[0]) < stage.last for name in own
            )
            state.update(own)
        start += size
        yield index, boundary, state


@pytest.mark.parametrize(
    "bounds",
    [(0, 3), (0, 1, 3), (0, 2, 3), (0, 5)],
    ids=["one-stage", "cut-1", "cut-2", "more-held-than-used"],
)
def test_stages_reproduce_the_contract_fixture(bounds):
    meta, arrays = _case()
    for index, boundary, state in _replay(bounds):
        for tag, got in ((f"b{index}:", boundary), (f"s{index}:", state)):
            want = _group(arrays, tag)
            assert sorted(got) == sorted(want), tag
            for name, (data, dtype) in got.items():
                expected, expected_dtype = want[name]
                assert (dtype, data.dtype, data.shape) == (
                    expected_dtype,
                    expected.dtype,
                    expected.shape,
                ), (
                    tag + name
                )
                if data.dtype.kind == "f":
                    np.testing.assert_allclose(
                        data,
                        expected,
                        rtol=meta["rtol"],
                        atol=meta["atol"],
                        err_msg=tag + name,
                    )
                else:
                    np.testing.assert_array_equal(data, expected, err_msg=tag + name)


@pytest.mark.parametrize("cut", [2, 3, 4])
def test_two_stages_match_one_stage(cut):
    meta, _ = _case()
    ids = np.asarray(meta["ids"], dtype=np.int32)
    sizes = meta["sizes"]
    chunks = []
    start = 0
    for size in sizes:
        chunks.append(ids[start : start + size])
        start += size

    def run(bounds):
        stages = [
            load_stage(FIXTURE / "model", first, last)
            for first, last in zip(bounds, bounds[1:])
        ]
        jobs = [stage.new_job(stage.last - stage.first) for stage in stages]
        for tokens in chunks:
            boundary = None
            state = {}
            for stage, job in zip(stages, jobs):
                boundary, own = stage.run(
                    job,
                    start=0,
                    tokens=tokens,
                    boundary=boundary,
                    inputs={},
                    following=0,
                    capture=None,
                )
                state.update(own)
        return boundary, state

    whole_boundary, whole_state = run((0, 5))
    split_boundary, split_state = run((0, cut, 5))
    assert sorted(split_boundary) == sorted(whole_boundary)
    for name, got in split_boundary.items():
        want = whole_boundary[name][0]
        if want.dtype.kind == "f":
            np.testing.assert_allclose(got[0], want, rtol=1e-5, atol=1e-5, err_msg=name)
        else:
            np.testing.assert_array_equal(got[0], want, err_msg=name)
    assert sorted(split_state) == sorted(whole_state)
    for name, got in split_state.items():
        want = whole_state[name][0]
        if want.dtype.kind == "f":
            np.testing.assert_allclose(got[0], want, rtol=1e-5, atol=1e-5, err_msg=name)
        else:
            np.testing.assert_array_equal(got[0], want, err_msg=name)


def test_plan_counts_only_what_a_stage_loads():
    meta, _ = _case()
    stored = mx.load(str(FIXTURE / "model" / "model.safetensors"))
    shared, layers = mistral_large5.plan(FIXTURE / "model")
    assert families.contracts()["mistral_large5"] == mistral_large5.CONTRACT
    assert len(layers) == meta["model_layers"]
    assert shared == stored["language_model.model.embed_tokens.weight"].nbytes
    prefix = "language_model.model.layers."
    for index, size in enumerate(layers):
        expected = sum(
            value.nbytes
            for name, value in stored.items()
            if name.startswith(f"{prefix}{index}.")
        )
        assert size == expected
    assert not mistral_large5.resident("language_model.lm_head.weight")
    assert not mistral_large5.resident("language_model.model.norm.weight")
    assert not mistral_large5.resident(
        "language_model.model.wide_residual_readout.read_logit"
    )
    assert not mistral_large5.resident("language_model.mtp.layers.0.x")


def test_stage_omits_unneeded_shared_topk_and_matches_its_reference(tmp_path):
    import shutil

    from omlx_cuda_helper.families.mistral_large5 import model as mistral_model

    source = FIXTURE / "model"
    shutil.copy(source / "model.safetensors", tmp_path / "model.safetensors")
    config = json.loads((source / "config.json").read_text())
    # All full-attention layers own their indexer: the next full layer above
    # a cut at 3 does not need a shared top-k array.
    config["text_config"]["index_topk_pattern"] = ["D", "D", "F", "F", "D"]
    (tmp_path / "config.json").write_text(json.dumps(config))
    meta, _ = _case()
    tokens = np.asarray(meta["ids"][:9], dtype=np.int32)
    stage = load_stage(tmp_path, 0, 3)
    boundary, _ = stage.run(
        stage.new_job(3),
        start=0,
        tokens=tokens,
        boundary=None,
        inputs={},
        following=0,
        capture=None,
    )
    assert "topk" not in boundary

    # A chunk longer than the micro-chunk size takes the batched sparse path
    # with 128-row groups; it must match the 16-row reference exactly.
    long_tokens = np.random.default_rng(5).integers(3, 58, 130).astype(np.int32)
    stage = load_stage(FIXTURE / "model", 0, 3)
    first_boundary, first_state = stage.run(
        stage.new_job(3),
        start=0,
        tokens=long_tokens,
        boundary=None,
        inputs={},
        following=0,
        capture=None,
    )
    original = mistral_model._SPARSE_MQA_BATCH_ROWS
    mistral_model._SPARSE_MQA_BATCH_ROWS = 16
    try:
        stage = load_stage(FIXTURE / "model", 0, 3)
        second_boundary, second_state = stage.run(
            stage.new_job(3),
            start=0,
            tokens=long_tokens,
            boundary=None,
            inputs={},
            following=0,
            capture=None,
        )
    finally:
        mistral_model._SPARSE_MQA_BATCH_ROWS = original
    np.testing.assert_allclose(
        first_boundary["h"][0], second_boundary["h"][0], rtol=1e-5, atol=1e-5
    )
    for name in first_state:
        a, b = first_state[name][0], second_state[name][0]
        if a.dtype.kind == "f":
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5, err_msg=name)
        else:
            np.testing.assert_array_equal(a, b, err_msg=name)


def test_compiled_hot_ops_match_their_reference():
    from omlx_cuda_helper.families.mistral_large5.model import (
        _clamped_relu2,
        _gdp_gates,
        _wide_read2,
        _wide_write,
    )

    mx.random.seed(2)
    streams = mx.random.normal((1, 17, 3, 32)).astype(mx.bfloat16)
    update = mx.random.normal((1, 17, 32)).astype(mx.bfloat16)
    logit = mx.random.normal((3,)).astype(mx.float32)
    weight = mx.random.normal((32,)).astype(mx.bfloat16)
    read1, read2 = _wide_read2(streams, logit, weight, logit * 0.5, weight, 1e-5)
    mixed = _wide_write(streams, update, logit, logit * 0.25, 0.1)
    x = (mx.random.normal((32, 1, 64)) * 8).astype(mx.bfloat16)
    clamped = _clamped_relu2(x, 16.0)
    decay = mx.random.normal((1, 17, 4)).astype(mx.float32)
    beta_logits = mx.random.normal((1, 17, 4, 3)).astype(mx.float32)
    a_log = mx.random.normal((4,)).astype(mx.float32)
    dt_bias = mx.random.normal((4,)).astype(mx.float32)
    g, beta = _gdp_gates(decay, beta_logits, a_log, dt_bias, -1.0)
    # Reference chains, written out without the compiled helpers.
    factors = mx.sigmoid(logit.astype(mx.float32)).astype(mx.bfloat16)
    mix = mx.sum(
        streams.astype(mx.float32) * factors.astype(mx.float32)[None, None, :, None],
        axis=-2,
    ).astype(mx.bfloat16)
    want_read = mx.fast.rms_norm(mix, weight, 1e-5)
    want_mixed = (
        streams.astype(mx.float32)
        * (1 - 0.1 * mx.sigmoid(-(logit * 0.25).astype(mx.float32)))[
            None, None, :, None
        ]
        + update.astype(mx.float32)[:, :, None, :]
        * (2 * mx.sigmoid(logit.astype(mx.float32)))[None, None, :, None]
    ).astype(mx.bfloat16)
    relu = mx.maximum((16 * mx.tanh(x.astype(mx.float32) / 16)).astype(mx.bfloat16), 0)
    want_clamped = relu * relu
    want_log_decay = mx.maximum(
        -mx.exp(a_log.astype(mx.float32))
        * mx.log1p(mx.exp(decay + dt_bias.astype(mx.float32))),
        -1.0,
    )
    mx.eval(read1, read2, mixed, clamped, g, beta)
    assert mx.allclose(
        read1.astype(mx.float32), want_read.astype(mx.float32), rtol=1e-5, atol=1e-5
    ).item()
    assert mx.allclose(
        mixed.astype(mx.float32), want_mixed.astype(mx.float32), rtol=1e-5, atol=1e-5
    ).item()
    assert mx.allclose(
        clamped.astype(mx.float32),
        want_clamped.astype(mx.float32),
        rtol=1e-5,
        atol=1e-5,
    ).item()
    assert mx.allclose(g, mx.exp(want_log_decay), rtol=1e-5, atol=1e-5).item()
    assert mx.allclose(
        beta, mx.sigmoid(beta_logits.astype(mx.float32)), rtol=1e-5, atol=1e-5
    ).item()


def test_gdp_recurrence_pads_the_value_dim_to_the_fused_kernel():
    from omlx_cuda_helper.families.mistral_large5.model import _gdp_recurrence

    mx.random.seed(4)
    batch, length, heads, steps, key_dim, value_dim = 1, 4, 2, 3, 128, 64
    q = mx.random.normal((batch, length, heads, key_dim)).astype(mx.bfloat16)
    k = (mx.random.normal((batch, length, heads, steps, key_dim)) * 0.05).astype(
        mx.bfloat16
    )
    v = (mx.random.normal((batch, length, heads, steps, value_dim)) * 0.05).astype(
        mx.bfloat16
    )
    g = (0.8 + 0.1 * mx.random.uniform(shape=(batch, length, heads))).astype(mx.float32)
    beta = (0.2 + 0.5 * mx.random.uniform(shape=(batch, length, heads, steps))).astype(
        mx.float32
    )
    y, state = _gdp_recurrence(q, k, v, g, beta)
    mx.eval(y, state)
    # Reference recurrence, written out per token and Householder step.
    scale = key_dim**-0.5
    qf = q.astype(mx.float32)
    qf = qf * mx.rsqrt(mx.sum(qf * qf, axis=-1, keepdims=True) + 1e-6) * scale
    kf = k.astype(mx.float32)
    kf = kf * mx.rsqrt(mx.sum(kf * kf, axis=-1, keepdims=True) + 1e-6)
    vf = v.astype(mx.float32)
    s = mx.zeros((batch, heads, value_dim, key_dim), dtype=mx.float32)
    ys = []
    for t in range(length):
        s = s * g[:, t, :, None, None]
        for m in range(steps):
            pred = mx.sum(s * kf[:, t, :, m, None, :], axis=-1)
            delta = beta[:, t, :, m, None] * (vf[:, t, :, m] - pred)
            s = s + delta[:, :, :, None] * kf[:, t, :, m, None, :]
        ys.append(mx.sum(s * qf[:, t, :, None, :], axis=-1))
    want_y = mx.stack(ys, axis=1)
    assert y.shape == (batch, length, heads, value_dim)
    assert state.shape == (batch, heads, value_dim, key_dim)
    assert float(mx.max(mx.abs(y.astype(mx.float32) - want_y))) < 2e-3
    assert float(mx.max(mx.abs(state - s))) < 2e-3


def test_indexer_row_budget_batches_and_concatenates(monkeypatch):
    from omlx_cuda_helper.families.mistral_large5 import model as mistral_model

    tokens = np.random.default_rng(5).integers(3, 58, 130).astype(np.int32)
    stage = load_stage(FIXTURE / "model", 0, 3)
    reference_boundary, reference_state = stage.run(
        stage.new_job(3),
        start=0,
        tokens=tokens,
        boundary=None,
        inputs={},
        following=0,
        capture=None,
    )
    # 64 rows of the fixture's 2-head x 130-key bf16/fp32 score buffer per
    # call, so the 130 query rows split into 64 + 64 + 2.
    monkeypatch.setattr(mistral_model, "_INDEXER_DOT_BYTES", 6 * 64 * 130 * 2)
    stage = load_stage(FIXTURE / "model", 0, 3)
    split_boundary, split_state = stage.run(
        stage.new_job(3),
        start=0,
        tokens=tokens,
        boundary=None,
        inputs={},
        following=0,
        capture=None,
    )
    np.testing.assert_allclose(
        split_boundary["h"][0],
        reference_boundary["h"][0],
        rtol=1e-5,
        atol=1e-5,
    )
    for name in reference_state:
        a, b = reference_state[name][0], split_state[name][0]
        if a.dtype.kind == "f":
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5, err_msg=name)
        else:
            np.testing.assert_array_equal(a, b, err_msg=name)


def test_compiled_ops_fall_back_when_compile_is_unavailable(monkeypatch):
    from omlx_cuda_helper.families.mistral_large5 import model as mistral_model

    def raw(x):
        return x + 1

    def boom(*args, **kwargs):
        raise RuntimeError("no compile")

    monkeypatch.setattr(mistral_model.mx, "compile", boom)
    x = mx.array([1.0, 2.0])
    helper = mistral_model._Compiled(raw)
    y = helper(x)
    mx.eval(y)
    np.testing.assert_allclose(np.asarray(y), np.asarray(x + 1), rtol=1e-5, atol=1e-5)
    assert helper._failed

    def failing_compiled(*args, **kwargs):
        return lambda value: (_ for _ in ()).throw(RuntimeError("backend"))

    monkeypatch.setattr(mistral_model.mx, "compile", failing_compiled)
    helper = mistral_model._Compiled(raw)
    y = helper(x)
    mx.eval(y)
    np.testing.assert_allclose(np.asarray(y), np.asarray(x + 1), rtol=1e-5, atol=1e-5)
    assert helper._failed


def test_needs_shared_topk_follows_the_first_full_layer():
    assert not mistral_large5.needs_shared_topk(
        mistral_large5.layer_specs(
            {
                "layer_types": ["full_attention"],
                "ffn_layer_types": ["none"],
                "index_topk": 4,
                "index_topk_pattern": ["F"],
            }
        ),
        1,
    )
    assert mistral_large5.needs_shared_topk(
        mistral_large5.layer_specs(
            {
                "layer_types": ["full_attention"],
                "ffn_layer_types": ["none"],
                "index_topk": 4,
                "index_topk_pattern": ["S"],
            }
        ),
        0,
    )
    assert not mistral_large5.needs_shared_topk(
        mistral_large5.layer_specs(
            {
                "layer_types": ["linear_attention"],
                "ffn_layer_types": ["dense"],
                "index_topk": 4,
            }
        ),
        0,
    )


def test_layer_specs_parse_the_nemochonk_pattern():
    text = {
        "hybrid_layer_pattern": (
            "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        ),
        "index_topk": 2048,
    }
    specs = mistral_large5.layer_specs(text)
    assert len(specs) == 40
    assert sum(spec[0] == "full_attention" for spec in specs) == 8
    assert sum(spec[1] == "moe" for spec in specs) == 28
    assert sum(spec[1] == "dense" for spec in specs) == 4
    assert sum(spec[1] == "none" for spec in specs) == 8
    assert all(spec[2] and spec[3] for spec in specs if spec[0] == "full_attention")


def test_plan_adds_only_the_dense_growth_of_two_dimensional_linears(tmp_path):
    layer = "language_model.model.layers.0"
    arrays = {
        f"{layer}.self_attn.wqkv_gate.weight": mx.zeros((16, 8), mx.uint32),
        f"{layer}.self_attn.wqkv_gate.scales": mx.zeros((16, 2), mx.bfloat16),
        f"{layer}.self_attn.wqkv_gate.biases": mx.zeros((16, 2), mx.bfloat16),
        f"{layer}.mlp.switch_mlp.w1.weight": mx.zeros((4, 8, 8), mx.uint32),
        f"{layer}.mlp.switch_mlp.w1.scales": mx.zeros((4, 8, 2), mx.uint8),
        "language_model.model.embed_tokens.weight": mx.zeros((4, 8), mx.bfloat16),
    }
    mx.save_safetensors(str(tmp_path / "model.safetensors"), arrays)
    config = {
        "model_type": "mistral_large5",
        "text_config": {"num_hidden_layers": 1},
        "quantization": {
            "group_size": 32,
            "bits": 4,
            "mode": "affine",
            f"{layer}.mlp.switch_mlp.w1": {
                "group_size": 32,
                "bits": 4,
                "mode": "mxfp4",
            },
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    shared, layers = mistral_large5.plan(tmp_path)
    stored = sum(a.nbytes for a in arrays.values())
    embed = arrays["language_model.model.embed_tokens.weight"].nbytes
    assert shared == embed
    dense_linear = 16 * 64 * 2
    packed_linear = sum(a.nbytes for name, a in arrays.items() if "wqkv_gate" in name)
    assert layers[0] == stored - embed + dense_linear - packed_linear
