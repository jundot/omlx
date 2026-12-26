# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 stages must reproduce the oMLX contract fixture."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from omlx_cuda_helper import (  # noqa: E402
    checkpoint,
    families,
    oqh,
    tensors,
    trellis,
)
from omlx_cuda_helper.families import qwen3_5  # noqa: E402
from omlx_cuda_helper.families.muse_glimmer import layers as muse_glimmer  # noqa: E402
from omlx_cuda_helper.families.qwen3_5 import layers as qwen3_5_layers  # noqa: E402
from omlx_cuda_helper.families.qwen3_5.stage import load_stage  # noqa: E402

# Recorded by tests/fixtures/record_prefill_contract.py in the oMLX tree.
FIXTURE = Path(__file__).parents[3] / "tests/fixtures/prefill_contract/qwen3_5"
pytestmark = pytest.mark.skipif(
    not FIXTURE.exists(), reason="the oMLX contract fixture is not next to this tree"
)


def _case(fixture=FIXTURE):
    meta = json.loads((fixture / "meta.json").read_text())
    data = np.load(fixture / "case.npz")
    arrays = {name: (data[name], dtype) for name, dtype, _, _ in meta["manifest"]}
    return meta, arrays


def _group(arrays, tag):
    return {n[len(tag) :]: v for n, v in arrays.items() if n.startswith(tag)}


def _replay(bounds, capture=None, model=None, fixture=FIXTURE):
    """The fixture's chunks through stages cut at ``bounds``.

    Yields each chunk's index, the boundary at the end of every stage (by
    its last layer), the state of the whole chain and what the stages
    captured for ``capture``. Only the first stage gets the host's inputs.
    """
    meta, arrays = _case(fixture)
    k, sizes, skip = meta["layers"], meta["sizes"], meta["prefix_chunks"]
    family, model = meta["family"], model or fixture / "model"
    assert meta["contract"] == families.contracts()[family]
    assert all(a >= families.planner(family).FIRST_STAGE_MIN for a in bounds[1:-1])
    load = families.stage_module(family).load_stage
    stages = [load(model, first, last) for first, last in zip(bounds, bounds[1:])]
    for stage in stages:
        # A layer loaded again after a long prompt runs as at the first load.
        stage.drop_layer()
        stage.add_layer()
    jobs = [s.new_job(min(s.last, k) - s.first) for s in stages]
    for stage, job in zip(stages, jobs):
        # On CUDA the replay then runs through the self-checked kernels.
        stage.enable_kernels()
        stage.load_prefix(job, _group(arrays, "p:"))
    tokens = np.asarray(meta["ids"], dtype=np.int32)[sum(sizes[:skip]) :]
    start = 0
    for index, size in enumerate(sizes[skip:]):
        boundary, cuts, state, captured = None, {}, {}, {}
        for stage, job in zip(stages, jobs):
            inputs = {} if boundary else _group(arrays, f"in{index}:")
            boundary, own = stage.run(
                job,
                start=start,
                tokens=tokens[start : start + size],
                boundary=boundary,
                inputs=inputs,
                following=0,
                capture=capture,
            )
            assert all(stage.first <= int(n.split(".")[0]) < stage.last for n in own)
            state.update(own)
            captured.update({n: boundary.pop(n) for n in list(boundary) if "." in n})
            cuts[min(stage.last, k)] = boundary
        start += size
        yield index, cuts, state, captured


@pytest.mark.parametrize(
    "bounds",
    [(0, 5), (0, 1, 5), (0, 2, 5), (0, 3, 5), (0, 4, 5), (0, 6)],
    ids=["one-stage", "cut-1", "cut-2", "cut-3", "cut-4", "fewer-layers-than-held"],
)
@pytest.mark.parametrize("family", ["qwen3_5", "muse_glimmer"])
def test_stages_reproduce_the_contract_fixture(bounds, family):
    fixture = FIXTURE.with_name(family)
    meta, arrays = _case(fixture)
    for index, cuts, state, _ in _replay(bounds, fixture=fixture):
        boundary = cuts[meta["layers"]]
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
                np.testing.assert_allclose(
                    data,
                    expected,
                    rtol=meta["rtol"],
                    atol=meta["atol"],
                    err_msg=tag + name,
                )


@pytest.mark.skipif(not mx.cuda.is_available(), reason="a GPU load runs on CUDA")
def test_weights_loaded_into_the_gpu_pool_give_the_same_stages(monkeypatch):
    monkeypatch.setattr(tensors, "weights_on_gpu", True)
    test_stages_reproduce_the_contract_fixture((0, 2, 5), "qwen3_5")


_MIXED = {
    "mxfp4": {"group_size": 32, "bits": 4, "mode": "mxfp4"},
    "mxfp8": {"group_size": 32, "bits": 8, "mode": "mxfp8"},
    "nvfp4": {"group_size": 16, "bits": 4, "mode": "nvfp4"},
}


def _quantized(folder, bits, mode=None):
    """The fixture model with its linears in affine ``bits``, group 32, and its
    full-attention q_proj and GDN in_proj_qkv in ``_MIXED[mode]``."""
    folder.mkdir()
    weights = mx.load(str(FIXTURE / "model/model.safetensors"))
    config = json.loads((FIXTURE / "model/config.json").read_text())
    config["quantization"] = {"group_size": 32, "bits": bits, "mode": "affine"}
    for name in [n for n in weights if "_proj" in n and n.endswith(".weight")]:
        base = name.removesuffix(".weight")
        quant = {"group_size": 32, "bits": bits, "mode": "affine"}
        if mode and base.endswith(("self_attn.q_proj", "linear_attn.in_proj_qkv")):
            quant = config["quantization"][base] = _MIXED[mode]
        # The floating point modes have no biases.
        parts = mx.quantize(weights[name].astype(mx.bfloat16), **quant)
        for suffix, part in zip(("weight", "scales", "biases"), parts):
            weights[f"{base}.{suffix}"] = part
    mx.save_safetensors(str(folder / "model.safetensors"), weights)
    (folder / "config.json").write_text(json.dumps(config))
    return folder


def _linears(obj, depth=4):
    """The ``Linear`` layers reachable from *obj*."""
    if isinstance(obj, tensors.Linear):
        return [obj]
    if depth == 0:
        return []
    if isinstance(obj, (list, tuple)):
        return [x for item in obj for x in _linears(item, depth - 1)]
    if hasattr(obj, "__dict__"):
        return [x for v in vars(obj).values() for x in _linears(v, depth - 1)]
    return []


@pytest.mark.parametrize("bits", [8, 5])
def test_packed_weights_give_the_same_stages(tmp_path, monkeypatch, bits):
    model = _quantized(tmp_path / "model", bits)

    def hidden():
        return [
            np.array(tensors.from_host(cuts[5]["h"]).astype(mx.float32))
            for _, cuts, _, _ in _replay((0, 2, 5), model=model)
        ]

    unpacked = hidden()
    monkeypatch.setattr(tensors, "packed_weights", True)
    for want, got in zip(unpacked, hidden()):
        assert np.linalg.norm(got - want) / np.linalg.norm(want) < 3e-2
    files = checkpoint.memory_plan(model, qwen3_5.resident)[1]
    assert qwen3_5.plan(model, True)[1] == files
    stage = load_stage(model, 0, 5)
    assert {lin.quant[2]["bits"] for lin in _linears(stage) if lin.quant} == {bits}


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("mode", list(_MIXED))
def test_the_plan_counts_what_a_mixed_stage_holds(tmp_path, monkeypatch, mode, packed):
    model = _quantized(tmp_path / "model", 8, mode)
    monkeypatch.setattr(tensors, "packed_weights", packed)
    files = checkpoint.memory_plan(model, qwen3_5.resident)[1]
    planned = qwen3_5.plan(model, packed)[1]
    index = checkpoint.tensors(model)
    for i, layer in enumerate(load_stage(model, 0, 6).layers):
        # The floating point modes stay dense; the affine linears follow the stage.
        floating = layer.mixer.qkv if layer.linear else layer.mixer.q_proj
        assert floating.quant is None and (layer.down.quant is not None) is packed
        assert floating.dtype == layer.down.dtype == mx.bfloat16
        # Every linear of a layer, and nothing else, is named *_proj*.
        on_file = sum(
            t.nbytes
            for name, t in index.items()
            if checkpoint.layer_of(name) == i and "_proj" in name
        )
        linears = {id(lin): lin for lin in _linears(layer)}.values()
        held = sum(p.nbytes for lin in linears for p in lin.parameters())
        assert planned[i] - files[i] == held - on_file


def test_a_stage_returns_the_layers_a_block_drafter_reads():
    # The window starts at job row 8, inside the second chunk (rows 6..12).
    # Layer 5 is past the job's layers.
    chunks = list(_replay((0, 2, 5), {"layers": [1, 4, 5], "from": 8}))
    assert [sorted(c[3]) for c in chunks] == [[], ["cap.1", "cap.4"]]
    _, cuts, _, captured = chunks[1]
    for layer in (1, 4):
        got, dtype = captured[f"cap.{layer}"]
        want, want_dtype = cuts[layer + 1]["h"]
        assert dtype == want_dtype
        np.testing.assert_array_equal(got, want[:, 2:])


def test_a_repeated_kernel_self_check_still_compares_with_plain_ops(monkeypatch):
    attention = load_stage(FIXTURE / "model", 3, 4).layers[0].mixer

    def wrong(queries, keys, values, scale, mask):
        return mx.ones_like(queries)

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", wrong)
    # As an earlier self-check had left fused attention in use.
    attention.fused = True
    attention.enable_kernels()
    assert attention.fused is False


@pytest.mark.skipif(not mx.cuda.is_available(), reason="the kernel runs on CUDA")
def test_the_sliding_window_kernel_matches_its_reference():
    text = {
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "rms_norm_eps": 1e-5,
        "qk_scale_factor": 3.87,
        "layer_rope_theta": [500000.0],
        "layer_types": ["sliding_attention"],
        "sliding_window": 2048,
    }
    names = ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")
    weights = {f"{name}.weight": mx.zeros((1, 1), mx.bfloat16) for name in names}
    attention = muse_glimmer.Attention(qwen3_5_layers.Weights(weights, {}, ""), text, 0)
    attention.enable_kernels()
    assert attention.windowed and attention.fused


def test_plan_counts_only_what_a_stage_loads():
    shared, layers = qwen3_5.plan(FIXTURE / "model")
    assert len(layers) == 6 and min(layers) > 0
    # The embedding is shared; the output head and the final norm stay on
    # the host.
    assert shared == 64 * 32 * 4
    assert not qwen3_5.resident("language_model.mtp.layers.0.mlp.up_proj.weight")
    # A Hugging Face checkpoint needs the host's conversion first.
    with pytest.raises(ValueError, match="MLX layout"):
        qwen3_5.check_layout({"model.language_model.layers.0.mlp.up_proj.weight": 0})


def _pack(codes: np.ndarray, bits: int) -> np.ndarray:
    """Codes [rows, k] in MLX affine packing: one little-endian bit stream a row."""
    words = np.zeros((codes.shape[0], codes.shape[1] * bits // 32), np.uint64)
    for j in range(codes.shape[1]):
        word, shift = divmod(bits * j, 32)
        words[:, word] |= codes[:, j].astype(np.uint64) << shift
        if shift + bits > 32:
            words[:, word + 1] |= codes[:, j].astype(np.uint64) >> (32 - shift)
    return (words & 0xFFFFFFFF).astype(np.uint32)


def _bf16(a: np.ndarray) -> mx.array:
    return mx.array(a.astype(np.float32)).astype(mx.bfloat16)


@pytest.mark.skipif(not mx.cuda.is_available(), reason="oQh kernels run on CUDA")
@pytest.mark.parametrize(
    "bits, group, block", [(3, 0, 256), (6, 0, 128), (4, 128, 256)]
)
def test_an_oqh_linear_equals_its_weight_rotated_back(bits, group, block):
    rng = np.random.default_rng(bits)
    n, k = 64, 512
    codes = rng.integers(0, 2**bits, (n, k))
    signs = rng.choice([-1.0, 1.0], k)
    prefix = "layers.0.mlp.down_proj"
    weights = {
        f"{prefix}.weight": mx.array(_pack(codes, bits)),
        f"{prefix}.oqh_signs": _bf16(signs.reshape(-1, block)),
    }
    if group:
        scales = np.array(
            _bf16(rng.uniform(0.01, 0.02, (n, k // group))).astype(mx.float32)
        )
        biases = np.array(
            _bf16(rng.normal(0, 0.05, (n, k // group))).astype(mx.float32)
        )
        rotated = codes * scales.repeat(group, 1) + biases.repeat(group, 1)
        weights[f"{prefix}.oqh_scales"] = _bf16(scales)
        weights[f"{prefix}.oqh_biases"] = _bf16(biases)
    else:
        rscale = np.array(_bf16(rng.uniform(0.01, 0.02, n)).astype(mx.float32))
        rotated = rscale[:, None] * (codes - (2**bits - 1) / 2)
        weights[f"{prefix}.rscale"] = _bf16(rscale)
    # x is rotated as x diag(signs) H / sqrt(b) per block, so the plain weight
    # is W H / sqrt(b) diag(signs).
    hadamard = np.ones((1, 1))
    while hadamard.shape[0] < block:
        hadamard = np.block([[hadamard, hadamard], [hadamard, -hadamard]])
    blocks = np.kron(np.eye(k // block), hadamard / np.sqrt(block))
    plain = rotated @ blocks * signs
    x = rng.normal(0, 1, (8, k))
    got = np.array(tensors.Linear(weights, prefix, None)(_bf16(x)).astype(mx.float32))
    want = x @ plain.T
    assert np.linalg.norm(got - want) / np.linalg.norm(want) < 1e-2


@pytest.mark.skipif(not mx.cuda.is_available(), reason="oQh kernels run on CUDA")
def test_the_oqh_rotation_keeps_the_host_butterfly_order():
    # The host rotates in float32 from bit 0 up and rounds once: equal bits.
    signs = _bf16(np.random.default_rng(0).choice([-1.0, 1.0], 1024))
    for block in (128, 256):
        for dtype in (mx.bfloat16, mx.float32):
            x = (mx.random.normal((64, 1024), key=mx.random.key(block)) * 3).astype(
                dtype
            )
            got = oqh.rotate(x, signs, block, dtype=mx.bfloat16)
            want = oqh.reference_rotate(x, signs, block, mx.bfloat16)
            assert mx.array_equal(got, want).item()


def test_the_next_conv_window_does_not_hold_the_chunk():
    mixer = load_stage(FIXTURE / "model", 0, 1).layers[0].mixer
    qkv = mx.random.normal((1, 8192, mixer.taps.shape[0])).astype(mx.bfloat16)
    mx.eval(qkv)
    mx.synchronize()
    before = mx.get_active_memory()
    *outputs, window = mixer.prework(qkv, None)
    mx.eval(*outputs, window)
    del outputs
    mx.synchronize()
    assert mx.get_active_memory() - before < qkv.nbytes // 16


_U32 = np.uint64(0xFFFFFFFF)
_SYAV = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
_STEP = (
    (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423),
    (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37),
)


def _fine(wf, t, bits):
    u = np.uint64
    if bits == 2:
        return (wf[:, t >> 2] >> u(2 * (t & 3))) & u(0x03030303)
    if bits == 4:
        return (wf[:, t >> 1] >> u(4 * (t & 1))) & u(0x0F0F0F0F)
    a, b, c = (wf[:, 3 * (t >> 3) + i] for i in range(3))
    m7, m3 = u(0x07070707), u(0x03030303)
    return [
        a & m7,
        (a >> u(3)) & m7,
        b & m7,
        (b >> u(3)) & m7,
        c & m7,
        (c >> u(3)) & m7,
        ((a >> u(6)) & m3) | ((b >> u(4)) & u(0x04040404)),
        ((b >> u(7)) & u(0x01010101)) | ((c >> u(5)) & u(0x06060606)),
    ][t & 7]


def _tiles(words, code):
    s, u = trellis.SPEC[code], np.uint64
    w = words.reshape(-1, s["W"]).astype(np.uint64)
    ring = w if s["kind"] == "syav" else w[:, : 2 * s["KS"]]
    q = np.zeros((len(w), 64), np.uint64)
    for t in range(64):
        b = ((t + 1) * s["KS"] - 32) % (32 * ring.shape[1])
        hi, lo = ring[:, b >> 5], ring[:, ((b >> 5) + 1) % ring.shape[1]]
        x = ((hi << u(b & 31)) | (lo >> u(32 - (b & 31)))) & _U32
        if s["kind"] == "syav":
            r = (x * u(_SYAV[t & 3])) & _U32
            q[:, t] = ((r & u(0x87878787)) * u(0x11) + r) & _U32
            continue
        x &= u((1 << s["L"]) - 1)
        a, nib = (x * u(_STEP[0][t & 3])) & _U32, u(0x0F0F0F0F)
        c = (a & nib) + ((a >> u(4)) & nib)
        if s["NN"] == 3:
            c += ((x * u(_STEP[1][t & 3])) & _U32) & nib
        fine = _fine(w[:, 2 * s["KS"] :], t, s["F"])
        q[:, t] = (c * u(s["SC"]) + fine * u(s["DELTA"])) & _U32
    return q.astype(np.uint32).view(np.uint8).reshape(-1, 16, 16)


def _kernel_order(words, code, n, k):
    s = trellis.SPEC[code]
    if s["kind"] == "step":
        fine, coarse = 2 * s["F"], s["KS"] // 2
        groups = [
            [2 * s["KS"] + fine * g + i for i in range(fine)]
            + [coarse * g + i for i in range(coarse)]
            for g in range(4)
        ]
    else:
        groups = [[s["W"] // 4 * g + i for i in range(s["W"] // 4)] for g in range(4)]
    order = [x for g in groups for x in g[:4]] + [x for g in groups for x in g[4:]]
    w = words.reshape(n // 16, k // 16, s["W"])[..., order]
    parts = [w[:, c : c + 32] for c in range(0, k // 16, 32)]
    parts = [
        p.reshape(n // 16, -1, s["W"] // 4, 4).transpose(0, 2, 1, 3) for p in parts
    ]
    return np.concatenate([p.reshape(n // 16, -1) for p in parts], 1).reshape(n, -1)


def _hadamard(b):
    h = np.ones((1, 1))
    while len(h) < b:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(b)


def _signs(bits):
    return 1.0 - 2.0 * np.unpackbits(bits.view(np.uint8), bitorder="little")


def _bits(rng, n):
    return rng.integers(0, 2**32, n // 32, dtype=np.uint64).astype(np.uint32)


def _trellis_matrix(rng, code, n, k, rot, isign=None):
    words = rng.integers(
        0, 2**32, n * k * trellis.SPEC[code]["W"] // 256, dtype=np.uint64
    ).astype(np.uint32)
    q = _tiles(words, code).reshape(n // 16, k // 16, 16, 16).transpose(0, 2, 1, 3)
    rscale = rng.uniform(0.5, 1.5, n).astype(np.float32) * 0.002
    isign = _bits(rng, k).reshape(k // rot, -1) if isign is None else isign
    osign = _bits(rng, n).reshape(n // 128, 4)
    w = (q.reshape(n, k) - trellis.CENTRE[code]) * rscale[:, None].astype(np.float64)
    w = (w.reshape(-1, rot) @ _hadamard(rot)).reshape(n, k) * _signs(isign)
    w = (_hadamard(128) @ w.reshape(n // 128, 128, k)).reshape(n, k)
    stored = {
        "tq_words": _kernel_order(words, code, n, k),
        "tq_rscale": rscale,
        "tq_isign": isign,
        "tq_osign": osign,
    }
    return stored, w * _signs(osign)[:, None]


def _rel(got, want):
    return np.linalg.norm(got - want) / np.linalg.norm(want)


@pytest.mark.skipif(not mx.cuda.is_available(), reason="trellis kernels run on CUDA")
@pytest.mark.parametrize(
    "code, k, rot",
    [(code, 2048, 1024) for code in sorted(trellis.SPEC)]
    + [("t3", 640, 128), ("t4", 2304, 256)],
)
def test_a_trellis_linear_equals_its_decoded_weights(monkeypatch, code, k, rot):
    rng = np.random.default_rng(len(code))
    stored, plain = _trellis_matrix(rng, code, 256, k, rot)
    weights = {f"p.{name}": mx.array(v) for name, v in stored.items()}
    x = _bf16(rng.normal(0, 1, (300, k)))
    want = np.array(x.astype(mx.float32)) @ plain.T
    for packed in (False, True):
        monkeypatch.setattr(tensors, "packed_weights", packed)
        linear = tensors.Linear(weights, "p", None)
        assert (linear.trellis is not None) is packed
        assert _rel(np.array(linear(x).astype(mx.float32)), want) < 5e-3


@pytest.mark.skipif(not mx.cuda.is_available(), reason="trellis kernels run on CUDA")
def test_the_trellis_rotation_keeps_the_host_butterfly_order():
    bits = _bits(np.random.default_rng(0), 4096)
    signs = _bf16(_signs(bits))
    x = (mx.random.normal((64, 4096), key=mx.random.key(0)) * 3).astype(mx.bfloat16)
    for block in (512, 2048, 4096):
        got, _ = trellis.rotate(x, mx.array(bits), block)
        want = oqh.reference_rotate(x, signs, block, mx.float16)
        assert mx.array_equal(got, want).item()


def _bf16_np(a):
    return np.array(_bf16(a).astype(mx.float32)).astype(np.float64)


@pytest.mark.skipif(not mx.cuda.is_available(), reason="trellis kernels run on CUDA")
@pytest.mark.parametrize(
    "case, inner",
    [
        ("down-weighted-with-shared", 512),
        ("input-weighted-clamped", 2304),
        ("unweighted", 640),
    ],
)
def test_routed_trellis_experts_equal_their_decoded_weights(case, inner):
    rng = np.random.default_rng(7)
    count, hidden, k, m = 4, 512, 2, 200
    signs = _bits(rng, hidden).reshape(1, -1)
    weights, plain = {}, {}
    for name, code, n, width, isign in (
        ("gu", "t3", 2 * inner, hidden, signs),
        ("dn", "t3", hidden, inner, None),
    ):
        rot = min(width & -width, 4096)
        mats = [_trellis_matrix(rng, code, n, width, rot, isign) for _ in range(count)]
        for part in mats[0][0]:
            weights[f"{name}.{part}"] = mx.array(np.stack([s[part] for s, _ in mats]))
        if isign is not None:
            weights[f"{name}.tq_isign"] = mx.array(isign)
        plain[name] = [w for _, w in mats]
    for name, n, width, isign in (
        ("sgu", 2 * inner, hidden, signs),
        ("sdn", hidden, inner, None),
    ):
        rot = min(width & -width, 4096)
        stored, plain[name] = _trellis_matrix(rng, "t4", n, width, rot, isign)
        weights.update({f"{name}.{part}": mx.array(v) for part, v in stored.items()})
    limit = 2.0 if case == "input-weighted-clamped" else None
    shared = case == "down-weighted-with-shared"
    routed = trellis.Routed(
        trellis.load_experts(weights, "gu"),
        trellis.load_experts(weights, "dn"),
        limit=limit,
        weight_input=case == "input-weighted-clamped",
        shared=(
            (trellis.Matrix(weights, "sgu"), trellis.Matrix(weights, "sdn"))
            if shared
            else None
        ),
    )
    x = _bf16_np(rng.normal(0, 1, (m, hidden)))
    chosen = np.stack([rng.choice(count, k, replace=False) for _ in range(m)])
    scores = _bf16_np(rng.uniform(0.1, 0.9, (m, k)))
    gate = rng.uniform(0.2, 0.8, m).astype(np.float32)
    weighted = case != "unweighted"
    y, inverse = routed(
        _bf16(x),
        mx.array(chosen),
        mx.array(scores.astype(np.float32)) if weighted else None,
        mx.array(gate) if shared else None,
    )
    want = []
    for t in range(m):
        pairs = [
            (plain["gu"][e], plain["dn"][e], scores[t, j])
            for j, e in enumerate(chosen[t])
        ]
        if shared:
            pairs.append((plain["sgu"], plain["sdn"], float(gate[t])))
        for w_gu, w_dn, w in pairs:
            w = w if weighted else 1.0
            both = _bf16_np(x[t] @ w_gu.T)
            g, u = both[:inner], both[inner:]
            if limit is not None:
                g, u = np.minimum(g, limit), np.clip(u, -limit, limit)
            act = g / (1 + np.exp(-g)) * u
            if limit is not None:
                act = _bf16_np(act * w)
            out = act @ w_dn.T
            want.append(out if limit is not None else out * w)
    kk = k + shared
    got = np.array(y.astype(mx.float32))[np.array(inverse)].reshape(m, kk, hidden)
    want = np.array(want).reshape(m, kk, hidden)
    assert _rel(got, want) < 5e-3
    if weighted:
        residual = _bf16_np(rng.normal(0, 1, (m, hidden)))
        total = trellis.combine(y, inverse, kk, _bf16(residual))
        assert _rel(np.array(total.astype(mx.float32)), residual + want.sum(1)) < 5e-3
