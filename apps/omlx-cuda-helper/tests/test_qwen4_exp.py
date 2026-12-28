# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8 Flash-Next stages must reproduce the oMLX contract fixture."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from omlx_cuda_helper import checkpoint, families, oqh  # noqa: E402
from omlx_cuda_helper.families import qwen4_exp  # noqa: E402
from omlx_cuda_helper.families.deepseek_v41 import layers as deepseek_v41  # noqa: E402
from omlx_cuda_helper.families.glm5_next import model as glm5_next  # noqa: E402
from omlx_cuda_helper.families.inkling2 import layers as inkling2  # noqa: E402
from omlx_cuda_helper.families.minimax_m3_vl import stage as minimax_m3_vl  # noqa: E402
from omlx_cuda_helper.families.qwen4_exp import kernels  # noqa: E402
from omlx_cuda_helper.families.qwen4_exp.attention import Attention  # noqa: E402
from omlx_cuda_helper.families.qwen4_exp.layers import (  # noqa: E402
    GatedDeltaNet,
    HyperConnection,
    MoE,
)
from omlx_cuda_helper.families.qwen4_exp.ops import Weights  # noqa: E402
from omlx_cuda_helper.families.qwen4_exp.stage import load_stage  # noqa: E402

# Recorded by tests/fixtures/record_prefill_contract.py in the oMLX tree.
FIXTURE = Path(__file__).parents[3] / "tests/fixtures/prefill_contract/qwen4_exp"
needs_fixture = pytest.mark.skipif(
    not FIXTURE.exists(), reason="the oMLX contract fixture is not next to this tree"
)


def _case():
    meta = json.loads((FIXTURE / "meta.json").read_text())
    data = np.load(FIXTURE / "case.npz")
    arrays = {name: (data[name], dtype) for name, dtype, _, _ in meta["manifest"]}
    return meta, arrays


def _group(arrays, tag):
    return {n[len(tag) :]: v for n, v in arrays.items() if n.startswith(tag)}


@needs_fixture
@pytest.mark.parametrize(
    ("bounds", "mrope_prefix"),
    [((0, 3), False), ((0, 2, 3), False), ((0, 4), False), ((0, 3), True)],
    ids=["one-stage", "two-stages", "fewer-layers-than-held", "mrope-prefix"],
)
def test_stages_reproduce_the_contract_fixture(bounds, mrope_prefix):
    meta, arrays = _case()
    if mrope_prefix:
        # A host cache that decoded sends its QSA positions as MRoPE [3, 1, n].
        for name, (data, dtype) in list(arrays.items()):
            if name.startswith("p:") and name.endswith(".ip"):
                arrays[name] = (np.broadcast_to(data, (3, *data.shape)).copy(), dtype)
    k, sizes, skip = meta["layers"], meta["sizes"], meta["prefix_chunks"]
    assert meta["contract"] == qwen4_exp.CONTRACT
    assert all(a >= qwen4_exp.FIRST_STAGE_MIN for a in bounds[1:-1])
    stages = [
        load_stage(FIXTURE / "model", first, last)
        for first, last in zip(bounds, bounds[1:])
    ]
    for stage in stages:
        # A layer loaded again after a long prompt runs as at the first load.
        stage.drop_layer()
        stage.add_layer()
    jobs = [s.new_job(min(s.last, k) - s.first) for s in stages]
    for stage in stages:
        # On CUDA the replay then runs through the self-checked kernels.
        stage.enable_kernels()
    for stage, job in zip(stages, jobs):
        stage.load_prefix(job, _group(arrays, "p:"))

    tokens = np.asarray(meta["ids"], dtype=np.int32)[sum(sizes[:skip]) :]
    start = 0
    for index, size in enumerate(sizes[skip:]):
        boundary, state = None, {}
        for stage, job in zip(stages, jobs):
            boundary, own = stage.run(
                job,
                start=start,
                tokens=tokens[start : start + size],
                boundary=boundary,
                inputs=_group(arrays, f"in{index}:"),
                following=0,
                capture=None,
            )
            assert all(stage.first <= int(n.split(".")[0]) < stage.last for n in own)
            state.update(own)
        start += size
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


@needs_fixture
def test_plan_counts_only_what_a_stage_loads():
    shared, layers = qwen4_exp.plan(FIXTURE / "model")
    assert len(layers) == 4 and min(layers) > 0
    # The embedding is shared; the output head, the mixer and the PLE table
    # stay on the host.
    assert shared == 64 * 32 * 4
    assert not qwen4_exp.resident(
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight"
    )


def test_plan_counts_the_trellis_linears_a_stage_unpacks(tmp_path):
    layer = "language_model.model.layers.0"
    arrays = {}
    for prefix, lead in (
        (f"{layer}.linear_attn.out_proj", ()),
        (f"{layer}.mlp.switch_mlp.gate_up_proj", (4,)),
        (f"{layer}.mlp.shared_expert.gate_up_proj", ()),
    ):
        arrays[f"{prefix}.tq_words"] = mx.zeros((*lead, 256, 32), mx.uint32)
        arrays[f"{prefix}.tq_rscale"] = mx.zeros((*lead, 256), mx.float32)
        arrays[f"{prefix}.tq_isign"] = mx.zeros((4, 4), mx.uint32)
        arrays[f"{prefix}.tq_osign"] = mx.zeros((*lead, 2, 4), mx.uint32)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), arrays)
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 1}))
    index = checkpoint.tensors(tmp_path)
    growth = checkpoint.trellis_growth(index, f"{layer}.linear_attn.out_proj.tq_words")
    files = checkpoint.memory_plan(tmp_path, qwen4_exp.resident)[1]
    assert qwen4_exp.plan(tmp_path)[1] == [files[0] + growth]


@pytest.mark.skipif(not kernels.available(), reason="CUDA kernels")
@pytest.mark.parametrize("bits", (2, 3, 4, 5, 6))
def test_kernels_pass_their_self_checks_on_the_checkpoint_geometry(bits):
    # Qwen3.8 Flash-Next shapes with random bf16 weights: a kernel that fails
    # its check would only log a warning and leave the slow path in place.
    text = {
        "hidden_size": 2560,
        "hc_count": 4,
        "rms_norm_eps": 1e-6,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "indexer_n_heads": 4,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 1e7},
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "output_gate_type": "sigmoid",
        "num_experts_per_tok": 10,
        "moe_intermediate_size": 640,
    }
    shapes = {
        "self_attn.q_proj.weight": (12288, 2560),
        "self_attn.k_proj.weight": (512, 2560),
        "self_attn.v_proj.weight": (512, 2560),
        "self_attn.o_proj.weight": (2560, 6144),
        "self_attn.q_norm.weight": (256,),
        "self_attn.k_norm.weight": (256,),
        "self_attn.indexer.index_qk_proj.weight": (640, 2560),
        "self_attn.indexer.q_layernorm.weight": (128,),
        "self_attn.indexer.k_layernorm.weight": (128,),
        "hc.hc_norm.weight": (10240,),
        "hc.input_mix_weight_down.weight": (320, 10240),
        "hc.input_mix_weight_up.weight": (10240, 320),
        "hc.block_inject_weight.weight": (4, 10240),
        "gdn.in_proj_qkv.weight": (10240, 2560),
        "gdn.in_proj_z.weight": (6144, 2560),
        "gdn.in_proj_a.weight": (48, 2560),
        "gdn.in_proj_b.weight": (48, 2560),
        "gdn.out_proj.weight": (2560, 6144),
        "gdn.conv1d.weight": (10240, 4, 1),
        "gdn.A_log": (48,),
        "gdn.dt_bias": (48,),
        "gdn.norm.weight": (128,),
    }
    mx.random.seed(0)
    arrays = {
        name: (0.02 * mx.random.normal(shape)).astype(mx.bfloat16)
        for name, shape in shapes.items()
    }
    weights = Weights(arrays, {}, "")
    attention = Attention(weights.at("self_attn"), text)
    attention.enable_kernels()
    connection = HyperConnection(weights.at("hc"), text)
    connection.enable_kernels()
    linear = GatedDeltaNet(weights.at("gdn"), text)
    linear.enable_kernels()
    # Eight experts of the checkpoint's widths in groups of 64.
    bank = {"router": (8, 2560), "shared_expert_gate": (1, 2560)}
    bank.update({f"shared_expert.{n}_proj": (640, 2560) for n in ("gate", "up")})
    bank["shared_expert.down_proj"] = (2560, 640)
    for name, shape in (("gate", (8, 640, 2560)), ("up", (8, 640, 2560))):
        bank[f"switch_mlp.{name}_proj"] = shape
    bank["switch_mlp.down_proj"] = (8, 2560, 640)
    arrays = {}
    for name, shape in bank.items():
        dense = (0.02 * mx.random.normal(shape)).astype(mx.bfloat16)
        if name.startswith("switch_mlp"):
            packed = mx.quantize(dense, group_size=64, bits=bits)
            for part, value in zip(("weight", "scales", "biases"), packed):
                arrays[f"{name}.{part}"] = value
        else:
            arrays[f"{name}.weight"] = dense
    arrays["gate.weight"] = arrays.pop("router.weight")
    config = {"quantization": {"group_size": 64, "bits": bits, "mode": "affine"}}
    moe = MoE(Weights(arrays, config, ""), text)
    moe.enable_kernels()
    assert attention.fused_prep and attention.selection is not None
    assert attention.kernel is not None
    assert connection.fused and connection.write is kernels.hc_write
    assert linear.fused and linear.recurrence is kernels.gated_delta
    assert moe.expert_kernel


@pytest.mark.skipif(not kernels.available(), reason="CUDA kernels")
@pytest.mark.parametrize(
    "bits, group, limit", [(2, 0, None), (3, 0, 2.0), (5, 128, None)]
)
def test_the_oqh_expert_kernel_matches_the_rebuilt_experts(bits, group, limit):
    experts, k, inner, tokens, top = 8, 512, 128, 256, 4
    key = mx.random.key(bits)

    def bank(n, width):
        w = mx.random.randint(0, 2**31, (experts, n, width * bits // 32), key=key)
        w = w.astype(mx.uint32)
        if not group:
            s = mx.random.uniform(0.01, 0.02, (experts, n), key=key)
            return w, s.astype(mx.bfloat16), None, {"bits": bits, "group_size": 0}
        groups = (experts, n, width // group)
        s = mx.random.uniform(0.01, 0.02, groups, key=key).astype(mx.bfloat16)
        b = (mx.random.normal(groups, key=key) * 0.05).astype(mx.bfloat16)
        return w, s, b, {"bits": bits, "group_size": group}

    gate_up, down = bank(2 * inner, k), bank(k, inner)
    assert kernels.expert_gemm_fits(gate_up, k, True)
    assert kernels.expert_gemm_fits(down, inner, True)
    x = mx.random.normal((tokens, k), key=key).astype(mx.bfloat16)
    ids = mx.sort(mx.random.randint(0, experts, (tokens * top,), key=key))
    ids = ids.astype(mx.uint32)
    src = mx.random.randint(0, tokens, (tokens * top,), key=key).astype(mx.uint32)
    offsets = kernels.expert_offsets(ids, experts)
    act = kernels.expert_gemm(
        x, gate_up, offsets, src, 2 if limit is None else 3, limit
    )
    both = oqh.bank_gather(x[src][:, None], gate_up, ids)[:, 0].astype(mx.float32)
    gate, up = both[:, :inner], both[:, inner:]
    if limit is not None:
        gate, up = mx.minimum(gate, limit), mx.clip(up, -limit, limit)
    want = (gate / (1 + mx.exp(-gate))) * up
    hidden = act.astype(mx.bfloat16)
    y = kernels.expert_gemm(hidden, down, offsets)
    want_y = oqh.bank_gather(hidden[:, None], down, ids)[:, 0]
    # Only the order of the float32 sums differs from the rebuilt experts.
    for got, ref in ((act, want), (y, want_y)):
        got, ref = got.astype(mx.float32), ref.astype(mx.float32)
        assert (mx.linalg.norm(got - ref) / mx.linalg.norm(ref)).item() < 1e-3


@pytest.mark.skipif(not kernels.available(), reason="CUDA kernels")
@pytest.mark.parametrize("bits", (2, 3, 4, 5, 6))
def test_the_expert_gather_gives_the_bits_of_the_mlx_gather(bits, monkeypatch):
    keys = mx.random.split(mx.random.key(bits), 2)
    quant = {"group_size": 64, "bits": bits}
    dense = (0.02 * mx.random.normal((8, 256, 512), key=keys[0])).astype(mx.bfloat16)
    bank = (*mx.quantize(dense, **quant), quant)
    experts = mx.array([0] * 3 + [2] * 400 + [7] * 9, dtype=mx.uint32)
    x = mx.random.normal((412, 1, 512), key=keys[1]).astype(mx.bfloat16)
    want = kernels.mlx_gather(x, bank, experts)
    assert kernels._gather_matches(bits)
    with monkeypatch.context() as patched:
        patched.setattr(kernels, "mlx_gather", None)
        got = kernels.gather_experts(x, bank, experts)
    assert mx.array_equal(got, want).item()
    monkeypatch.setattr(kernels, "expert_gemm", None)
    few = kernels.gather_experts(x[:7], bank, experts[:7])
    assert mx.array_equal(few, kernels.mlx_gather(x[:7], bank, experts[:7])).item()
    monkeypatch.setattr(kernels, "_gather_matches", lambda bits: False)
    assert mx.array_equal(kernels.gather_experts(x, bank, experts), want).item()


def test_every_family_sends_packed_experts_to_the_expert_kernel(monkeypatch):
    quant = {"group_size": 64, "bits": 5, "mode": "affine"}
    dense = mx.random.normal((2, 128, 64)).astype(mx.bfloat16)
    packed = mx.quantize(dense, group_size=64, bits=5)
    weights = dict(zip(("b.weight", "b.scales", "b.biases"), packed))
    quantized = SimpleNamespace(quantized={"b": quant})
    banks = [
        glm5_next.ExpertBank.load(weights, "b", lambda name: quant),
        minimax_m3_vl._Bank(weights, "b", {"quantization": quant}),
        deepseek_v41.ExpertBank(weights, "b", quantized),
        inkling2.Experts.Bank(weights, "b", quant),
    ]
    out = mx.ones((9, 128), mx.bfloat16)
    monkeypatch.setattr(kernels, "available", lambda: True)
    monkeypatch.setattr(kernels, "_gather_matches", lambda bits: True)
    monkeypatch.setattr(kernels, "expert_gemm", lambda x, bank, offsets: out)
    monkeypatch.setattr(kernels, "mlx_gather", None)
    experts = mx.array([0] * 4 + [1] * 5, dtype=mx.uint32)
    for bank in banks:
        got = bank(mx.ones((9, 1, 64), mx.bfloat16), experts)
        assert mx.array_equal(got, out[:, None])


def test_qwen4_moe_shares_the_qwen4_exp_family():
    assert families.FAMILIES["qwen4_moe"] == families.FAMILIES["qwen4_exp"]
