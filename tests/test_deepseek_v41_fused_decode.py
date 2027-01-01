"""Fused single-token decode (decode_fused) against the unfused DeepSeek V4.1 block.

A five-layer model at the fused kernels' shapes (dim 1024, eight 512-wide heads, MXFP8
attention and shared-expert projections, MXFP4 routed experts, an MXFP8-exact bf16 wo_a, the
checkpoint's parameter dtypes) runs every decode layer with the fused path on and off from the
same input. The fused kernels only change accumulation orders the DeepSeek reference leaves
free, so each layer's output must agree to rounding noise. build(fmt="affine") gives the
projections the affine layouts of oQ2-oQ3 exports instead, and build(fmt="oqh") the same with
oQh routed experts.
"""

import sys
import zlib
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.generate import BatchGenerator

from omlx.custom_kernels.oqh import fast as oqh_fast
from omlx.oqh import format as oqh_format
from omlx.oqh.modules import OqhSwitchLinear
from omlx.oqh.trellis import TrellisExperts, TrellisLinear, install
from omlx.patches.deepseek_v41 import decode_fused, decode_layer, decode_nax, head
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.draft_sampling import (
    _sums,
    nucleus_floors,
    sample_block,
    settle_block,
)
from omlx.patches.deepseek_v41.dspark import proposal_hidden
from omlx.patches.deepseek_v41.language import Block, Compressor, Indexer, LanguageModel
from omlx.patches.deepseek_v41.moe_offload import ExpertOffloadPlan, OffloadedExpert
from omlx.patches.deepseek_v41.mtp import ConfidenceCut
from omlx.patches.deepseek_v41.quantization import QuantizedProjection, pack_activation
from omlx.patches.mlx_lm_mtp import batch_generator, batch_policy, context_copy, fused_batch
from omlx.utils.sampling import apply_top_p, make_sampler
from tests.test_deepseek_v41 import run_two_ranks
from tests.test_oqh import (
    _quantize,
    _rel,
    _sign_bits,
    _trellis_experts,
    _trellis_linear,
    _trellis_matrix,
)

_NEEDS_OQH = pytest.mark.skipif(not oqh_fast.has_native(), reason="oQh kernels not built")

pytestmark = pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="fused decode kernels are Metal-only"
)


def config():
    return ModelConfig(
        vocab_size=64,
        dim=1024,
        moe_inter_dim=256,
        n_layers=5,
        n_heads=8,
        q_lora_rank=256,
        head_dim=512,
        rope_head_dim=64,
        o_groups=2,
        o_lora_rank=256,
        index_n_heads=8,
        index_head_dim=128,
        index_topk=3,
        n_routed_experts=8,
        n_activated_experts=2,
        window_size=4,
        dtype="bf16",
        expert_dtype=None,
        n_mtp_layers=0,
        max_seq_len=64,
        max_batch_size=1,
        candidate_source_layer=3,
        candidate_block_size=2,
        candidate_topk_blocks=2,
        index_source_layers=(1, 3, 4),
    )


_FP32 = ("hc_", "attn_sink", "gate.bias", "compressor.")


# Every width oQ2-oQ3 exports use: affine attention projections of mixed widths, 2-bit w1 / w3
# and 3-bit w2 routed experts (oQ2.5e), 8-bit shared experts.
_AFFINE_BITS = {"wq_a": 8, "wkv": 4, "wq_b": 4, "wo_b": 6, "w1": 2, "w3": 2, "w2": 3, "shared_experts": 8}


def _oqh_experts(weight, bits, key, row_parallel):
    n_exp, rows, cols = weight.shape
    block = oqh_format.block_for(cols, row_parallel)
    signs = mx.array(oqh_format.make_signs(key, cols)).astype(mx.float32)
    m = OqhSwitchLinear(cols, rows, n_exp, bits, block)
    m.update(_quantize(weight, bits, signs, block))
    m.oqh_signs = signs.reshape(-1, block).astype(mx.bfloat16)
    return m


@lru_cache(maxsize=None)
def _parameter(seed, name, shape):
    rng = np.random.default_rng(seed + zlib.crc32(name.encode()))
    data = rng.normal(0, 0.03, shape).astype(np.float32)
    if "norm.weight" in name:
        data += 1
    if "weights_proj.weight" in name:
        data = np.abs(data)
    dtype = mx.float32 if any(key in name for key in _FP32) else mx.bfloat16
    return mx.array(data).astype(dtype)


@pytest.fixture(scope="module", autouse=True)
def _release_parameters():
    yield
    _parameter.cache_clear()


def _trellis(model, seed):
    c, rng = model._config, np.random.default_rng(seed)
    for layer in model.layers:
        att, ffn = layer.attn, layer.ffn
        signs = {"in": _sign_bits(rng, c.dim), "post": _sign_bits(rng, c.dim)}
        for owner, name, role in [
            (att, "wq_a", "in"), (att, "wkv", "in"), (att, "wq_b", None), (att, "wo_b", None),
            (att.get("compressor"), "wkv", None), (att.get("compressor"), "wgate", None),
            (att.get("indexer"), "wq_b", None), (att.get("indexer"), "wk", None),
            (ffn.shared_experts, "w1", "post"), (ffn.shared_experts, "w3", "post"),
            (ffn.shared_experts, "w2", None),
        ]:
            if owner is not None and name in owner:
                setattr(owner, name, _trellis_linear(rng, *owner[name].weight.shape, signs.get(role)))
        weights = {}
        for proj, n, k, isign in [
            ("gate_up_proj", 2 * c.moe_inter_dim, c.dim, signs["post"]),
            ("down_proj", c.dim, c.moe_inter_dim, None),
        ]:
            tensors = _trellis_experts(rng, "t4", n, k, isign)[0]
            weights.update({f"e.{proj}.{t}": mx.array(v) for t, v in tensors.items()})
        ffn.experts = TrellisExperts(ffn.experts, "e", weights)
    install(model)
    mx.eval(model.parameters())
    return model


def build(seed=4121, fmt="mxfp", **overrides):
    model = LanguageModel(replace(config(), **overrides))
    model.load_weights(
        [(name, _parameter(seed, name, value.shape)) for name, value in tree_flatten(model.parameters())],
        strict=True,
    )

    def quantized(weight, bits, mode):
        if fmt == "oqh" and role in ("w1", "w3", "w2"):
            return _oqh_experts(weight, _AFFINE_BITS[role], role.replace("w3", "w1"), role == "w2")
        if fmt in ("affine", "oqh"):
            bits = _AFFINE_BITS[role]
            packed, scales, biases = mx.quantize(weight.astype(mx.bfloat16), group_size=64, bits=bits)
            return QuantizedProjection(packed, scales, bits, "affine", biases=biases, group_size=64)
        packed, scales = mx.quantize(weight.astype(mx.bfloat16), group_size=32, bits=bits, mode=mode)[:2]
        return QuantizedProjection(packed, scales, bits, mode)

    for layer in model.layers:
        att, ffn = layer.attn, layer.ffn
        # convert.py dequantizes the FP8 checkpoint's wo_a to bf16: exactly MXFP8 values
        packed, scales = mx.quantize(att.wo_a.weight, group_size=32, bits=8, mode="mxfp8")[:2]
        att.wo_a.weight = mx.dequantize(packed, scales, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
        if fmt == "trellis":
            continue
        for name in ("wq_a", "wkv", "wq_b", "wo_b"):
            role = name
            setattr(att, name, quantized(getattr(att, name).weight, 8, "mxfp8"))
        for name in ("w1", "w2", "w3"):
            role = name
            setattr(ffn.experts, name, quantized(getattr(ffn.experts, name).weight, 4, "mxfp4"))
            role = "shared_experts"
            setattr(ffn.shared_experts, name, quantized(getattr(ffn.shared_experts, name).weight, 8, "mxfp8"))
    if fmt == "trellis":
        return _trellis(model, seed)
    mx.eval(model.parameters())
    return model


def verify_exact(model):
    """Decode on the verify blocks' kernels, as configure_mtp(True) sets it up."""
    for layer in model.layers:
        object.__setattr__(layer, "_omlx_verify_exact", True)
    return model


@pytest.fixture(scope="module")
def shared_build():
    """Cache build() per arguments. Only for tests that read weights through kernels:
    no forward pass, no attribute writes, nothing replaced."""
    models = {}

    def get(fmt="mxfp", **overrides):
        key = (fmt, *sorted(overrides.items()))
        if key not in models:
            models[key] = build(fmt=fmt, **overrides)
        return models[key]

    return get


# 384 is a tensor-parallel expert slice: its down projection ends in a part-lane step.
@pytest.mark.parametrize(
    "fmt,tiles,inter",
    [
        ("mxfp", False, 384),
        ("affine", False, 256),
        ("affine", True, 384),
        pytest.param("oqh", False, 256, marks=_NEEDS_OQH),
        pytest.param("oqh", True, 256, marks=_NEEDS_OQH),
        ("trellis", False, 256),
    ],
)
def test_fused_decode_matches_unfused_block(monkeypatch, fmt, tiles, inter):
    model = build(fmt=fmt, moe_inter_dim=inter)
    model = verify_exact(model) if tiles else model
    c = model._config
    decode_fused._window_idx.cache_clear()
    assert all(decode_fused.supported(layer, c) for layer in model.layers)
    calls = {"fused": 0}
    real = decode_fused.decode_block

    def counted(*args, **kwargs):
        calls["fused"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(decode_fused, "decode_block", counted)
    supported, fused_on = decode_fused.supported, [False]
    monkeypatch.setattr(decode_fused, "supported", lambda layer, c: fused_on[0] and supported(layer, c))
    ids = np.random.default_rng(3).integers(3, 60, 24).tolist()
    caches = []
    for _ in range(2):
        cache = model.make_cache()
        mx.eval(model(mx.array([ids[:17]]), cache=cache))
        caches.append(cache)
    # The fused pass feeds every layer the unfused layer's input, so rounding differences do
    # not compound through the layers (on this random model a one-ulp change per embedding row
    # moves the logits by 30-50%).
    unfused, worst = [], 0.0
    block_call = Block.__call__

    def layer_by_layer(self, h, pre, *args, **kwargs):
        nonlocal worst
        if not fused_on[0]:
            unfused.append((h, pre, block_call(self, h, pre, *args, **kwargs)))
            return unfused[-1][2]
        h, pre, (expected, _) = unfused.pop(0)
        out = block_call(self, h, pre, *args, **kwargs)
        ref = np.asarray(expected.astype(mx.float32))
        worst = max(worst, float(np.abs(np.asarray(out[0].astype(mx.float32)) - ref).max() / np.abs(ref).max()))
        return out

    monkeypatch.setattr(Block, "__call__", layer_by_layer)
    for token in ids[17:23]:
        for fused_on[0], cache in ((False, caches[0]), (True, caches[1])):
            mx.eval(model(mx.array([[token]]), cache=cache))
        assert not unfused
    assert calls["fused"] == 6 * c.n_layers
    # Full-window steps at six positions share one cached window index array.
    assert decode_fused._window_idx.cache_info().currsize == 1
    # Free-order rounding moves a layer's output by up to ~2.5% of its largest value (2-8 bit
    # affine maps); a wrong layout or kernel selection gives O(1) errors.
    assert worst < 0.05, worst


def test_fused_decode_rejects_unsupported_layouts():
    model = build()
    c = model._config
    layer = model.layers[1]
    assert decode_fused.supported(layer, c)
    att = model.layers[2].attn
    packed, scales = mx.quantize(
        mx.dequantize(att.wq_b.weight, att.wq_b.scales, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16),
        group_size=32, bits=4, mode="mxfp4",
    )
    att.wq_b = QuantizedProjection(packed, scales, 4, "mxfp4")
    assert not decode_fused.supported(model.layers[2], c)
    other = model.layers[3].attn
    scaled = (other.wo_a.weight.astype(mx.float32) * 1.01).astype(mx.bfloat16)   # off the FP8 grid
    assert not mx.array_equal(scaled, other.wo_a.weight).item()
    other.wo_a.weight = scaled
    assert not decode_fused.supported(model.layers[3], c)


def test_fused_blocks_hold_wo_a_once_as_mxfp8():
    model = build()
    c = model._config
    ids = mx.array([np.random.default_rng(5).integers(3, 60, 17).tolist()])
    ref = model(ids, cache=model.make_cache())
    mx.eval(ref)
    mx.random.seed(7)
    draw = mx.random.uniform(shape=(4,))
    mx.random.seed(7)
    size = sum(layer.attn.wo_a.weight.nbytes for layer in model.layers)
    assert all(decode_fused.supported(layer, c) for layer in model.layers)
    packed = sum(
        layer.attn.wo_a.weight.nbytes + layer.attn.wo_a.scales.nbytes
        for layer in model.layers
    )
    assert model.repacked_bytes == size - packed > 0
    assert mx.array_equal(mx.random.uniform(shape=(4,)), draw).item()
    assert all(layer.attn.wo_a.mode == "mxfp8" for layer in model.layers)
    assert mx.array_equal(model(ids, cache=model.make_cache()), ref).item()


def test_offloaded_trellis_experts_decode_like_resident_ones(tmp_path):
    model = verify_exact(build(fmt="trellis"))
    c, entries, tensors = model._config, {}, {}
    prefixes = [f"language_model.layers.{i}.ffn.experts" for i in range(c.n_layers)]
    for prefix, layer in zip(prefixes, model.layers):
        entries.update({f"{prefix}.{p}": {"code": "t4"} for p in ("gate_up_proj", "down_proj")})
        tensors.update({f"{prefix}.{k}": v for k, v in tree_flatten(layer.ffn.experts.parameters())})
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    record = {"version": oqh_format.TRELLIS_VERSION, "tensors": entries}
    raw = {"model_type": "deepseek_v41", "omlx_deepseek_v41": {"version": 1}, oqh_format.CONFIG_KEY: record}

    def decode():
        cache = model.make_cache()
        mx.eval(model(mx.arange(3, 13)[None], cache=cache))
        rows = [model(mx.array([[5]]), cache=cache), model(mx.array([[6, 7, 8]]), cache=cache, n_confirmed=1)]
        mx.eval(rows)
        return rows

    resident = decode()
    plan = ExpertOffloadPlan(tmp_path, raw, {k: "model.safetensors" for k in tensors}, c, 0.5)
    try:
        for prefix, layer in zip(prefixes, model.layers):
            layer.ffn.experts, slots = plan.bind(layer.ffn.experts, prefix)
            layer.ffn.reset_projection_state()
            layer.reset_projection_state()
        assert decode_fused.supported(model.layers[0], c)
        for got, want in zip(decode(), resident):
            assert mx.array_equal(got, want)
        assert slots.misses > 0
    finally:
        plan.close()


def test_offloaded_experts_decode_on_the_unfused_path(tmp_path):
    model = build()
    c = model._config
    specs, tensors = {}, {}
    for i, layer in enumerate(model.layers):
        prefix = f"language_model.layers.{i}.ffn.experts"
        specs.update({f"{prefix}.{proj}": dict(bits=4, mode="mxfp4") for proj in ("w1", "w2", "w3")})
        tensors.update({f"{prefix}.{k}": v for k, v in tree_flatten(layer.ffn.experts.parameters())})
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    raw = {"omlx_deepseek_v41": {"version": 1, "quantized_modules": specs}}
    plan = ExpertOffloadPlan(tmp_path, raw, {k: "model.safetensors" for k in tensors}, c, 0.5)
    try:
        for i, layer in enumerate(model.layers):
            layer.ffn.experts = OffloadedExpert(layer.ffn.experts, plan, f"language_model.layers.{i}.ffn.experts")
        assert not decode_fused.supported(model.layers[0], c)
        # Requests then verify one by one, so the batch policy must not cap their depth.
        assert model.mtp_shared_verify_rows() == 0
        cache = model.make_cache()
        mx.eval(model(mx.array([[1, 2]]), cache=cache))
        assert mx.isfinite(model(mx.array([[3]]), cache=cache)).all().item()
    finally:
        plan.close()


@pytest.mark.parametrize("batch", [8, 12, 16])
def test_batched_index_queries_match_each_request_alone(batch):
    """At the checkpoint's sizes, where MLX takes qmm from 12 rows of a quantized projection."""
    c = replace(config(), dim=5120, q_lora_rank=1280, index_n_heads=32)
    idx = Indexer(c, 0)
    rng = np.random.default_rng(5)
    for name in ("wq_b", "weights_proj"):
        weight = mx.array(rng.normal(0, 0.03, getattr(idx, name).weight.shape), mx.bfloat16)
        packed, scales, biases = mx.quantize(weight, group_size=64, bits=4)
        setattr(idx, name, QuantizedProjection(packed, scales, 4, "affine", biases=biases, group_size=64, quantize_input=True))
    x, qr = (mx.array(rng.normal(size=(1, batch, n)), mx.bfloat16) for n in (c.dim, c.q_lora_rank))
    positions = [9 + r * r % 7 for r in range(batch)]
    q, w = decode_fused._index_queries(idx, x, qr, positions)
    for r, p in enumerate(positions):
        alone = decode_fused._index_queries(idx, x[:, r : r + 1], qr[:, r : r + 1], range(p, p + 1))
        assert mx.array_equal(q[:, r : r + 1], alone[0]).item() and mx.array_equal(w[:, r : r + 1], alone[1]).item()


@pytest.mark.parametrize(
    "lengths,fmt",
    [
        pytest.param([12, 18, 15], "mxfp", id="irregular-mxfp"),
        pytest.param([12, 15, 18], "affine", id="stepped-affine"),
        pytest.param([(12, 18, 15)[r % 3] for r in range(17)], "affine", id="two-chunks-affine"),
    ],
)
def test_batched_decode_matches_single_requests(monkeypatch, lengths, fmt):
    """On the row kernels (below decode_moe.MMA_MIN_BATCH requests without the drafter), B
    single-token requests through decode_block_nb give each request the logits it gets
    decoding alone (per-request arithmetic is the single-request kernels')."""
    from omlx.patches.deepseek_v41 import decode_moe
    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache

    batch = len(lengths)
    monkeypatch.setattr(decode_moe, "use_mma", lambda nb: False)
    # Affine batches always run on matrix tiles; so do MXFP8 ones once the drafter verifies.
    model = verify_exact(build(fmt=fmt)) if fmt == "affine" else build(fmt=fmt)
    batches = []
    real = decode_fused.decode_block_nb

    def counted(*args, **kwargs):
        batches.append(args[1].shape[0])
        assert 1 <= batches[-1] <= decode_fused.MAX_BATCH
        return real(*args, **kwargs)

    monkeypatch.setattr(decode_fused, "decode_block_nb", counted)
    real_attention = decode_fused.batched_attention
    attention = {"batched": 0}

    def counted_attention(*args, **kwargs):
        out = real_attention(*args, **kwargs)
        attention["batched"] += out is not None
        return out

    monkeypatch.setattr(decode_fused, "batched_attention", counted_attention)
    rng = np.random.default_rng(11)
    prompts = [rng.integers(3, 60, n).tolist() for n in lengths]
    singles, rows = [], []
    for p in prompts:
        for target in (singles, rows):
            cache = model.make_cache()
            mx.eval(model(mx.array([p[:-1]]), cache=cache))
            target.append(cache)
    batched = [DeepseekV41Cache.merge([rows[r][i] for r in range(batch)]) for i in range(len(rows[0]))]
    for item in batched:
        item.prepare(lengths=[4] * batch)
    tokens = [p[-1] for p in prompts]
    for step in range(2):
        expected = [np.asarray(model(mx.array([[t]]), cache=c_)[0, -1].astype(mx.float32)) for t, c_ in zip(tokens, singles)]
        got = np.asarray(model(mx.array([[t] for t in tokens]), cache=batched)[:, -1].astype(mx.float32))
        for r in range(batch):
            np.testing.assert_allclose(got[r], expected[r], rtol=0, atol=1e-6 * np.abs(expected[r]).max())
            for i, (item, single) in enumerate(zip(batched, singles[r])):
                row = item.extract(r)
                assert row.size() == single.size()
                assert row._ds41_buffers is rows[r][i]._ds41_buffers
        assert all(item.lengths.tolist() == [3 - step] * batch for item in batched)
        tokens = [int(e.argmax()) for e in expected]
    chunks = [min(decode_fused.MAX_BATCH, batch - start)
              for start in range(0, batch, decode_fused.MAX_BATCH)]
    assert batches == [n for n in chunks for _ in model.layers] * 2
    assert attention["batched"] == len(batches)   # windows are full: request-batched attention


def test_batched_attention_reads_each_requests_selected_rows():
    """window_attention_bq hands the kernels each query's selected compressed rows. With
    requests that hold their own arrays (one has no rows), several queries of one request,
    different selection widths and slots without a row (-1, or past the request's rows),
    every query gets split_attention's result bit for bit."""
    rng = np.random.default_rng(7)
    w, h, d, rd = 4, 8, 512, 64
    c = SimpleNamespace(window_size=w, n_heads=h, head_dim=d, rope_head_dim=rd)
    att = SimpleNamespace(attn_sink=mx.array(rng.normal(0, 1, h).astype(np.float32)))

    def normal(*shape):
        return mx.array(rng.normal(0, 1, shape).astype(np.float32)).astype(mx.bfloat16)

    kvs = [pack_activation(normal(1, n, d), bits=4, group_size=16, e4m3_scale=True) for n in (9, 5, 0, 12)]
    # (request, rows): request 0 has rows 0..8, request 2 has none.
    queries = [(0, [5, 9]), (0, [0, 3, 8]), (0, [-1, 2, 7]), (1, [1, 4]), (2, []), (3, [-1, -1, 11])]
    parts = [(kvs[r], mx.array(ids, mx.int32).reshape(1, 1, -1)) for r, ids in queries]
    b_n = len(queries)
    q = normal(b_n, h * d)
    win = pack_activation(normal(b_n, w, d))
    cos, sin = (mx.array(rng.normal(0, 1, (b_n, rd // 2)).astype(np.float32)) for _ in range(2))
    got = decode_fused.window_attention_bq(att, q, win, parts, {}, cos, sin, c)
    wi = mx.arange(w, dtype=mx.int32).reshape(1, 1, w)
    for b, (kv, ids) in enumerate(parts):
        alone = decode_fused.split_attention(q[b], win[b : b + 1], kv, wi, ids, att.attn_sink, cos[b], sin[b], c)
        assert mx.array_equal(got[b], alone).item(), b


def _aq(rng, nb, k):
    from omlx.patches.deepseek_v41.quantization import quantize_activation

    x = mx.array(rng.normal(0, 1, (nb, k)).astype(np.float32)).astype(mx.bfloat16)
    return quantize_activation(x).astype(mx.float32)


@pytest.mark.parametrize("nb", [4, 5, 8])
def test_batched_fp8_mma_projection_within_fp32_summation_of_exact(
    monkeypatch, shared_build, nb
):
    """Batched projections run on simdgroup matrices from decode_moe.MMA_MIN_BATCH vectors.
    Every product is exact (fp8 weight x act_quant activation), so each output must equal
    the float64 dot product up to fp32 summation rounding (K * 2^-24 * sum|w x|) plus the
    bf16 rounding."""
    names = []
    real_kernel = decode_layer.kernel
    monkeypatch.setattr(decode_nax, "nax_enabled", lambda: False)
    monkeypatch.setattr(decode_layer, "kernel", lambda name, *f: (names.append(name), real_kernel(name, *f))[1])
    att = shared_build().layers[0].attn
    k = att.wq_a.weight.shape[1] * 4
    x = _aq(np.random.default_rng(nb), nb, k)
    ya, yb = decode_fused.gemv_fp8_nb(x, att.wq_a, att.wkv)
    assert names == ["gemv_fp8_mma"]
    X = np.asarray(x).astype(np.float64)
    for proj, y in ((att.wq_a, ya), (att.wkv, yb)):
        W = mx.dequantize(proj.weight, proj.scales, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.float32)
        W = np.asarray(W).astype(np.float64)
        exact = X @ W.T
        bound = k * 2.0**-24 * (np.abs(X) @ np.abs(W).T)
        got = np.asarray(y.astype(mx.float32)).astype(np.float64)
        top = np.maximum(np.abs(got), np.abs(exact))
        half_ulp = 2.0 ** (np.floor(np.log2(np.maximum(top, 2.0**-126))) - 8)
        assert np.all(np.abs(got - exact) <= bound + half_ulp)


@pytest.mark.parametrize("nb", [4, 13])
def test_batched_mma_kernels_match_rows_kernels(monkeypatch, shared_build, nb):
    """Each simdgroup-matrix kernel (wq_b+RoPE, wo_a+act_quant, MoE shared expert) agrees with
    its fp8_rows_nb counterpart up to summation rounding; MoE routing is untouched."""
    from omlx.patches.deepseek_v41 import decode_layer as DL, decode_moe

    model = shared_build()
    c = model._config
    blk = model.layers[0]
    att = blk.attn
    rng = np.random.default_rng(31 + nb)
    nq, rows = c.n_heads * c.head_dim, c.o_groups * c.o_lora_rank
    qrq = _aq(rng, nb, c.q_lora_rank)
    cos = mx.array(rng.normal(0, 1, (nb, c.rope_head_dim // 2)).astype(np.float32))
    sin = mx.array(rng.normal(0, 1, (nb, c.rope_head_dim // 2)).astype(np.float32))
    ks = decode_fused._mma_split(nq // 8, c.q_lora_rank // 32)
    tmpl = [("N", nq), ("K", c.q_lora_rank), ("HD", c.head_dim), ("RD", c.rope_head_dim), ("NB", nb)]
    q_mma = DL.kernel("wqb_rope_mma", (decode_moe.MXFP8,))(
        inputs=[qrq, att.wq_b.weight, att.wq_b.scales, decode_moe._biases(att.wq_b), cos, sin], template=tmpl + [("KS", ks)],
        grid=(nq // 8 * ks * 32, 1, 1), threadgroup=(ks * 32, 1, 1),
        output_shapes=[(nb * nq,)], output_dtypes=[mx.bfloat16])[0]
    q_rows = DL.kernel("wqb_rope_nb", (decode_moe.MXFP8,))(
        inputs=[qrq, att.wq_b.weight, att.wq_b.scales, decode_moe._biases(att.wq_b), cos, sin], template=tmpl,
        grid=(nq // 8 * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(nb * nq,)], output_dtypes=[mx.bfloat16])[0]
    np.testing.assert_allclose(q_mma.astype(mx.float32), q_rows.astype(mx.float32), rtol=2**-6, atol=1e-6)
    oq = _aq(rng, nb, nq)
    wq, ws = decode_fused._woa_mxfp8(att)
    tmpl = [("R", c.o_lora_rank), ("K", nq // c.o_groups), ("G", c.o_groups), ("NB", nb)]
    y_mma = DL.kernel("woa_mma")(
        inputs=[oq, wq, ws], template=tmpl + [("KS", 2)], grid=(rows // 32 * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(nb * rows,)], output_dtypes=[mx.float32])[0]
    y_rows = DL.kernel("woa_nb")(
        inputs=[oq, wq, ws], template=tmpl, grid=(rows // 32 * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(nb * rows,)], output_dtypes=[mx.float32])[0]
    assert np.mean(np.asarray(y_mma) == np.asarray(y_rows)) > 0.99   # act_quant can flip a step at a rounding tie
    x = mx.array(rng.normal(0, 1, (nb, c.dim)).astype(np.float32)).astype(mx.bfloat16)
    out_mma, idx_mma, _ = decode_moe.fused_decode_moe_nb(blk.ffn, x, c)
    monkeypatch.setattr(decode_moe, "use_mma", lambda nb: False)
    out_rows, idx_rows, _ = decode_moe.fused_decode_moe_nb(blk.ffn, x, c)
    np.testing.assert_array_equal(idx_mma, idx_rows)
    np.testing.assert_allclose(out_mma.astype(mx.float32), out_rows.astype(mx.float32), rtol=2**-6, atol=1e-5)


@pytest.mark.parametrize("fmt", ["mxfp", "affine"])
def test_second_column_tile_matches_an_eight_vector_tile(shared_build, fmt):
    """Matrix-tile kernels run vectors 8..15 as a second column tile: every vector gets bit
    for bit what an 8-vector call gives it, so a request's rows do not depend on where they
    sit in a batch (batched decode and shared verify rely on it)."""
    from omlx.patches.deepseek_v41 import decode_moe

    model = shared_build(fmt=fmt)
    c = model._config
    blk = model.layers[0]
    att = blk.attn
    rng = np.random.default_rng(43)
    x = _aq(rng, 16, c.dim)
    halves = (slice(0, 8), slice(8, 16))
    wide = decode_fused.gemv_fp8_nb(x, att.wq_a, att.wkv, mma=True)
    for half in halves:
        part = decode_fused.gemv_fp8_nb(x[half], att.wq_a, att.wkv, mma=True)
        assert all(mx.array_equal(w[half], p).item() for w, p in zip(wide, part))
    qrq = _aq(rng, 16, c.q_lora_rank)
    cos = mx.array(rng.normal(0, 1, (16, c.rope_head_dim // 2)).astype(np.float32))
    sin = mx.array(rng.normal(0, 1, (16, c.rope_head_dim // 2)).astype(np.float32))
    wide = decode_fused.wqb_rope_nb(att, qrq, cos, sin, c, True)
    for half in halves:
        assert mx.array_equal(wide[half], decode_fused.wqb_rope_nb(att, qrq[half], cos[half], sin[half], c, True)).item()
    oq = _aq(rng, 16, c.n_heads * c.head_dim)
    wide = decode_fused.woa_nb(att, oq, c, True)
    for half in halves:
        assert mx.array_equal(wide[half], decode_fused.woa_nb(att, oq[half], c, True)).item()
    h = mx.array(rng.normal(0, 1, (16, c.dim)).astype(np.float32)).astype(mx.bfloat16)
    wide = decode_moe.fused_decode_moe_nb(blk.ffn, h, c, mma=True)[0]
    for half in halves:
        assert mx.array_equal(wide[half], decode_moe.fused_decode_moe_nb(blk.ffn, h[half], c, mma=True)[0]).item()


def test_small_batches_keep_rows_kernels(monkeypatch, shared_build):
    """Below MMA_MIN_BATCH the fp8_rows_nb kernels stay in use (faster there)."""
    from omlx.patches.deepseek_v41 import decode_layer, decode_moe

    names = []
    real_kernel = decode_layer.kernel
    monkeypatch.setattr(decode_layer, "kernel", lambda name, *f: (names.append(name), real_kernel(name, *f))[1])
    att = shared_build().layers[0].attn
    decode_fused.gemv_fp8_nb(_aq(np.random.default_rng(3), decode_moe.MMA_MIN_BATCH - 1, att.wq_a.weight.shape[1] * 4), att.wq_a, att.wkv)
    assert names == ["gemv_fp8_nb"]


@pytest.mark.parametrize("bits", [2, 4])
def test_affine_codes_read_in_place_are_exact(bits):
    """affine_codes_lane leaves 2- and 4-bit codes masked in place (code j * 2^(bits j)); times
    aff_unit(j) = 2^-(bits j) each is its code exactly, at every lane position, so the rows
    kernels' products q * (x * unit) equal code * x bit for bit."""
    from omlx.patches.deepseek_v41 import decode_moe

    n = 16 if bits == 2 else 8
    source = f"""
        const uint i = thread_position_in_grid.x;
        float q[{n}];
        affine_codes_lane<{bits}>(reinterpret_cast<const device uchar*>(words + i), q);
        for (int j = 0; j < {n}; ++j) out[i * {n} + j] = q[j] * aff_unit<{bits}>(j);
    """
    kernel = mx.fast.metal_kernel(name=f"v41_test_affine_in_place_{bits}", input_names=["words"],
                                  output_names=["out"], source=source, header=decode_moe._HEADER)
    rng = np.random.default_rng(bits)
    codes = rng.integers(0, 1 << bits, (64, n))
    codes[0], codes[1] = 0, (1 << bits) - 1   # all-zero and all-max words
    words = np.array([sum(int(c) << (bits * j) for j, c in enumerate(row)) for row in codes], np.uint32)
    out = kernel(inputs=[mx.array(words)], grid=(64, 1, 1), threadgroup=(64, 1, 1),
                 output_shapes=[(64 * n,)], output_dtypes=[mx.float32])[0]
    np.testing.assert_array_equal(np.asarray(out).reshape(64, n), codes.astype(np.float32))


def test_paired_weight_decoders_are_exact():
    """fp8_decode4 / fp4_decode8 give every E4M3 / E2M1 code its value times 2^-8 / 2^-14
    (E4M3FN NaN codes 0x7F / 0xFF read as 480, like the e4m3() helper; weights never hold them)."""
    from omlx.patches.deepseek_v41 import decode_moe

    source = r"""
        const uint i = thread_position_in_grid.x;
        float v[8];
        fp8_decode4(words8[i], v);
        for (int j = 0; j < 4; ++j) out8[i * 4 + j] = v[j] * 256.0f;
        if (i < 2) {
            fp4_decode8(words4[i], v);
            for (int j = 0; j < 8; ++j) out4[i * 8 + j] = v[j] * 16384.0f;
        }
    """
    kernel = mx.fast.metal_kernel(name="v41_test_weight_decoders", input_names=["words8", "words4"],
                                  output_names=["out8", "out4"], source=source, header=decode_moe._HEADER)
    codes = np.arange(256, dtype=np.uint8)
    words8 = codes.view(np.uint32)                                   # code 4i + j at bits 8j of word i
    words4 = np.array([sum(n << (4 * j) for j, n in enumerate(range(8 * w, 8 * w + 8))) for w in range(2)], np.uint32)
    out8, out4 = kernel(inputs=[mx.array(words8), mx.array(words4)], grid=(64, 1, 1), threadgroup=(64, 1, 1),
                        output_shapes=[(256,), (16,)], output_dtypes=[mx.float32, mx.float32])
    c = codes.astype(np.int64)
    e, m = (c >> 3) & 15, c & 7
    e4m3 = np.where(e == 0, m * 2.0**-9, 2.0 ** (e - 7.0) * (1 + m / 8)) * np.where(c & 128, -1, 1)
    e2m1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
    np.testing.assert_array_equal(np.asarray(out8), e4m3.astype(np.float32))
    np.testing.assert_array_equal(np.asarray(out4), e2m1.astype(np.float32))
    assert np.array_equal(np.signbit(np.asarray(out8)), codes >= 128)
    assert np.array_equal(np.signbit(np.asarray(out4)), np.arange(16) >= 8)


@pytest.mark.parametrize("fmt", ["mxfp", "affine", pytest.param("oqh", marks=_NEEDS_OQH)])
@pytest.mark.parametrize("nb", [3, 16])
def test_batched_moe_matches_single_token_moe(monkeypatch, shared_build, nb, fmt):
    """Without matrix tiles, each token of the batched MoE gets the single-token kernels'
    output, routing indices and weights bit for bit, also when tokens share experts: the
    routed kernels then dispatch every token of a row block together (see _UP_NB)."""
    from omlx.patches.deepseek_v41 import decode_moe

    monkeypatch.setattr(decode_moe, "use_mma", lambda nb: False)
    model = shared_build(fmt=fmt, n_routed_experts=16, n_activated_experts=4)   # >2 slots: their sum order shows
    c = model._config
    rng = np.random.default_rng(23 + nb)
    x = rng.normal(0, 1, (nb, c.dim)).astype(np.float32)
    x[nb // 2:] = x[: nb - nb // 2] + rng.normal(0, 0.05, (nb - nb // 2, c.dim))   # neighbours share experts
    x = mx.array(x).astype(mx.bfloat16)
    shared = 0
    for layer in model.layers:
        out, idx, w = decode_moe.fused_decode_moe_nb(layer.ffn, x, c)
        for r in range(nb):
            single, single_idx, single_w = decode_moe.fused_decode_moe(layer.ffn, x[r].reshape(1, 1, -1), c)
            assert mx.array_equal(out[r], single.reshape(-1)).item()
            assert mx.array_equal(idx[r], single_idx).item() and mx.array_equal(w[r], single_w).item()
        shared += len(np.unique(np.asarray(idx))) < nb * c.n_activated_experts
    assert shared


@pytest.mark.parametrize("batch", [2, 8, 13])
def test_batched_engram_projects_each_request_like_a_single_request(batch):
    """Batched decode feeds Engram one row per request. Each row gets the one-row arithmetic
    (mxfp8_gemv_each, as when the request decodes alone); a B-row quantized_matmul rounds its
    fp32 sums differently, which made a request's tokens depend on its batch."""
    from test_deepseek_v41 import tiny

    from omlx.patches.deepseek_v41.engram import Engram

    c = tiny(
        dim=512,   # wkv output 2560 wide: there MLX's B-row kernel rounds differently
        engram_layer_ids=(1,),
        engram_num_embeddings=(97,),
        engram_vocab_size=5,
        engram_max_ngram_size=4,
        engram_n_heads=8,
        engram_head_dim=256,
        engram_compressed_vocab_size=64,
    )
    engram = Engram(c, 0)
    rng = np.random.default_rng(19)   # draws whose B-row projection differs in a few elements
    engram.embed.weight = mx.array(rng.normal(0, 1, engram.embed.weight.shape).astype(np.float32)).astype(mx.bfloat16)
    weight = mx.array(rng.normal(0, 0.02, engram.wkv.weight.shape).astype(np.float32)).astype(mx.bfloat16)
    packed, scales = mx.quantize(weight, group_size=32, bits=8, mode="mxfp8")[:2]
    engram.wkv = QuantizedProjection(packed, scales, 8, "mxfp8")
    ids = rng.integers(0, 97, (batch, 1, 3 * 8))
    ids[-1] = ids[0]   # requests can share an n-gram: their rows must stay one per request
    # Engram computes in fp32 and returns h's dtype: fp32 h keeps every projection bit visible.
    h = mx.array(rng.normal(0, 1, (batch, 1, c.hc_mult, c.dim)).astype(np.float32))
    batched = engram(h, ids)
    single = mx.concatenate([engram(h[r : r + 1], ids[r : r + 1]) for r in range(batch)])
    assert mx.array_equal(batched, single).item()
    block_h, block_ids = h.reshape(1, batch, c.hc_mult, c.dim), ids.reshape(1, batch, -1)
    block = engram(block_h, block_ids, verify=True)
    assert mx.array_equal(block.reshape(single.shape), single).item()
    h = h.astype(mx.bfloat16)
    fused, by_ops = engram(h, ids), engram(h, ids, mx.zeros((batch, 1), mx.bool_))
    np.testing.assert_allclose(fused.astype(mx.float32), by_ops.astype(mx.float32), rtol=2**-7, atol=1e-6)
    assert mx.array_equal(fused[1:2], engram(h[1:2], ids[1:2])).item()


@pytest.mark.parametrize(
    "rows,accepted,prompt_length,fmt",
    [
        pytest.param(3, 2, 11, "mxfp", id="full-window-3-2-mxfp"),
        pytest.param(6, 3, 11, "mxfp", id="full-window-6-3-mxfp"),
        pytest.param(2, 0, 11, "affine", id="full-window-2-0-affine"),
        pytest.param(2, 0, 2, "mxfp", id="filling-window-2-0-mxfp"),
        pytest.param(6, 3, 2, "affine", id="filling-window-6-3-affine"),
        pytest.param(6, 3, 11, "trellis", id="full-window-6-3-trellis"),
    ],
)
def test_verify_block_matches_token_by_token_decode(monkeypatch, rows, accepted, prompt_length, fmt):
    """An MTP verify block through the fused kernels gives every token bit for bit the
    logits of decoding it alone, and after a partial rollback the cache continues exactly
    like one that decoded only the accepted tokens."""
    model = verify_exact(build(fmt=fmt, vocab_size=4096))   # the vocab head kernel (per-row exact) needs >= 4096 rows
    calls = []
    real = decode_fused.decode_block_verify

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(decode_fused, "decode_block_verify", counted)
    blocks = []
    real_block = decode_fused.compress_index_block
    monkeypatch.setattr(decode_fused, "compress_index_block", lambda *a: (blocks.append(1), real_block(*a))[1])
    rng = np.random.default_rng(29 + rows)
    prompt = rng.integers(3, 60, prompt_length).tolist()
    tokens = rng.integers(3, 60, rows + 1).tolist()   # confirmed token, drafts, next step
    sequential, verified, accepted_only = (model.make_cache() for _ in range(3))
    for cache in (sequential, verified, accepted_only):
        mx.eval(model(mx.array([prompt]), cache=cache))
    expected = [model(mx.array([[t]]), cache=sequential)[0, -1] for t in tokens[:rows]]
    got = model(mx.array([tokens[:rows]]), cache=verified, n_confirmed=1)
    for j in range(rows):
        assert mx.array_equal(got[0, j], expected[j]).item(), f"row {j}"
    assert len(calls) == model._config.n_layers
    # A full window with enough index keys runs the compressor and indexer once per block.
    assert len(blocks) == (4 if prompt_length == 11 else 0)
    assert model.mtp_partial_rollback(verified, accepted, rows - 1)
    for t in tokens[: accepted + 1]:
        mx.eval(model(mx.array([[t]]), cache=accepted_only))
    assert verified[0].size() == accepted_only[0].size()
    nxt = mx.array([[tokens[accepted + 1]]])
    assert mx.array_equal(model(nxt, cache=verified), model(nxt, cache=accepted_only)).item()


@pytest.mark.parametrize("fmt", ["affine", "trellis"])
def test_a_wide_verify_rolls_back_to_every_accepted_count(fmt):
    model = verify_exact(_dspark_build(fmt))
    assert model._omlx_mtp_wide_copy_rows >= 24
    rng = np.random.default_rng(43)
    prompt, block, other = (rng.integers(3, 60, n).tolist() for n in (11, 25, 25))

    def verified(tokens, kept):
        cache = model.make_cache()
        mx.eval(model(mx.array([prompt]), cache=cache))
        logits, hidden = model(mx.array([tokens]), cache=cache, return_hidden=True, n_confirmed=1)
        assert model.mtp_partial_rollback(cache, kept - 1, len(tokens) - 1)
        held = [value for item in cache for value in item.cache]
        return [logits[:, :kept], hidden[:, :kept], *held, model(mx.array([block[kept : kept + 1]]), cache=cache)]

    for kept in range(1, 25):
        same = block[:kept] + other[kept:24]
        for got, want in zip(verified(block[:24], kept), verified(same, kept), strict=True):
            assert got is want is None or mx.array_equal(got, want), kept


@pytest.mark.parametrize("fmt", ["mxfp", "trellis", "oqh"])
@pytest.mark.parametrize("n_heads", [8, 32])
@pytest.mark.parametrize("lengths", [(3, 1), (2, 3, 1), (1, 1)])
def test_requests_verified_together_match_their_batched_decode(lengths, fmt, n_heads):
    model = verify_exact(build(fmt=fmt, n_heads=n_heads, vocab_size=4096, dspark_target_layer_ids=(2, 3, 4)))
    rng = np.random.default_rng(37)
    # Requests with a full window and ones still filling it; different positions.
    prompts = [rng.integers(3, 60, (11, 2, 11)[r]).tolist() for r in range(len(lengths))]
    blocks = [rng.integers(3, 60, n).tolist() for n in lengths]
    widest = max(lengths)

    def prefilled(which=None):
        caches = []
        for prompt in prompts if which is None else [prompts[which]]:
            cache = model.make_cache()
            mx.eval(model(mx.array([prompt]), cache=cache))
            caches.append(cache)
        return caches

    def decode(rows, tokens):
        merged = [DeepseekV41Cache.merge([rc[i] for rc in rows]) for i in range(len(rows[0]))]
        logits = model(mx.array([[t] for t in tokens]), cache=merged)[:, -1]
        mx.eval(logits)
        return logits, [[item.extract(r) for item in merged] for r in range(len(rows))]

    # The reference batch decodes every request at every column; a request whose block is
    # over gets a filler token there, which no other row's arithmetic sees.
    sequential, together = prefilled(), prefilled()
    accepted_only, spare = prefilled(), prefilled(0)
    expected = []
    for j in range(widest):
        logits, sequential = decode(sequential, [b[j] if j < len(b) else 3 for b in blocks])
        expected.append(logits)
    assert model.mtp_verify_rows_ok(together, list(lengths))
    logits, hidden, together = model.mtp_verify_rows([mx.array(b) for b in blocks], together)
    for r, n in enumerate(lengths):
        assert logits[r].shape[:2] == (1, n)
        assert hidden[r].shape == (1, n, 3 * model._config.dim)
        for j in range(n):
            assert mx.array_equal(logits[r][0, j], expected[j][r]).item(), f"request {r} row {j}"
    # Reject each request's last draft, if it has one.
    kept = [max(1, n - 1) for n in lengths]
    for cache, n, keep in zip(together, lengths, kept):
        assert model.mtp_partial_rollback(cache, keep - 1, n - 1)
    # Caches that decoded only the kept tokens, always next to a second row so that every
    # step is a batched decode.
    for j in range(max(kept)):
        live = [r for r, keep in enumerate(kept) if j < keep]
        _, rows = decode([accepted_only[r] for r in live] + spare, [blocks[r][j] for r in live] + [3])
        for r, row in zip(live, rows):
            accepted_only[r] = row
        spare = rows[-1:]
    assert all(a[0].size() == b[0].size() for a, b in zip(together, accepted_only))
    nxt = [7] * len(lengths)
    assert mx.array_equal(decode(together, nxt)[0], decode(accepted_only, nxt)[0]).item()


def test_mtp_generation_matches_greedy_with_fused_kernels(monkeypatch):
    """DSpark speculation over the fused decode kernels reproduces greedy decoding token for
    token (verify blocks are token-exact, rejected drafts roll back exactly)."""
    from mlx_lm.generate import BatchGenerator

    from omlx.patches.mlx_lm_mtp import batch_generator

    batch_generator.apply()
    model = build(
        vocab_size=4096,
        preserve_mtp=True,
        n_mtp_layers=1,
        dspark_block_size=3,
        dspark_noise_token_id=2,
        dspark_target_layer_ids=(2, 3, 4),
        dspark_markov_rank=32,
    )
    prompt = [3, 4, 5, 6, 7, 8, 9, 10, 11]
    model.configure_mtp(True, 3)
    expected, cache = [], model.make_cache()
    # The generator prefills prompt[:-1] in steps of 4; other prefill chunks round differently.
    for s in range(0, len(prompt) - 1, 4):
        model(mx.array([prompt[s : min(s + 4, len(prompt) - 1)]]), cache=cache)
    ids = mx.array([prompt[-1:]])
    for _ in range(12):
        token = int(mx.argmax(model(ids, cache=cache)[0, -1]).item())
        expected.append(token)
        ids = mx.array([[token]])
    calls = []
    real = decode_fused.decode_block_verify

    def counted(*args, **kwargs):
        calls.append(args[1].shape[1])
        return real(*args, **kwargs)

    monkeypatch.setattr(decode_fused, "decode_block_verify", counted)
    generator = BatchGenerator(model, max_tokens=12, prefill_step_size=4, sampler=lambda logits: mx.argmax(logits, -1))
    result = []
    try:
        generator.insert([prompt])
        for _ in range(96):
            _, responses = generator.next()
            result.extend(response.token for response in responses)
            if len(result) >= 12:
                break
    finally:
        generator.close()
    assert calls and max(calls) > 1, "verify blocks must take the fused path"
    assert result[:12] == expected


@pytest.mark.parametrize("after_block", [False, True])
def test_wide_context_copies_keep_greedy_output(monkeypatch, after_block):
    batch_generator.apply()
    model = build(
        vocab_size=4096,
        preserve_mtp=True,
        n_mtp_layers=1,
        dspark_block_size=3,
        dspark_noise_token_id=2,
        dspark_target_layer_ids=(2, 3, 4),
        dspark_markov_rank=32,
    )
    prompt = [3, 4, 5, 6, 7, 8, 9, 10, 11]
    monkeypatch.setattr(type(model), "_omlx_mtp_copies_follow_block", True)
    model.configure_mtp(True, 3)
    total = 72
    expected, cache = [], model.make_cache()
    for s in range(0, len(prompt) - 1, 4):
        model(mx.array([prompt[s : min(s + 4, len(prompt) - 1)]]), cache=cache)
    ids = mx.array([prompt[-1:]])
    for _ in range(total):
        token = int(mx.argmax(model(ids, cache=cache)[0, -1]).item())
        expected.append(token)
        ids = mx.array([[token]])
    flips = [0, 1, 7, context_copy.MAX_COPY - 1, context_copy.MAX_COPY]
    accepted = []

    def copy(done, width):
        copied = list(expected[done : done + width])
        wrong = flips[len(accepted) % len(flips)]
        if wrong < len(copied):
            copied[wrong] ^= 1
        return copied

    def propose(self, limit, wide_limit=None):
        if after_block:
            return []
        width = min(limit if wide_limit is None else wide_limit, context_copy.MAX_COPY)
        copied = copy(len(self._ids) - len(prompt), width)
        return copied if len(copied) >= 2 else []

    def follow(self, drafts, limit):
        return copy(len(self._ids) - len(prompt) + len(drafts), limit)

    read_block = batch_generator._read_block_depth

    def read_right_block(state, sizer, sync):
        if after_block and state.context_copy is not None:
            done = len(state.context_copy._ids) - len(prompt)
            right = expected[done : done + state.drafts.shape[0]]
            if len(right) == state.drafts.shape[0]:
                state.drafts = mx.array(right, dtype=mx.uint32)
        return read_block(state, sizer, sync)

    monkeypatch.setattr(batch_generator, "_read_block_depth", read_right_block)
    monkeypatch.setattr(context_copy.ContextCopy, "propose", propose)
    monkeypatch.setattr(context_copy.ContextCopy, "follow", follow)
    monkeypatch.setattr(
        context_copy.ContextCopy,
        "observe",
        lambda self, count, drafted: accepted.append(count),
    )
    rows = []
    real = decode_fused.decode_block_verify

    def counted(*args, **kwargs):
        rows.append(args[1].shape[1])
        return real(*args, **kwargs)

    monkeypatch.setattr(decode_fused, "decode_block_verify", counted)
    generator = BatchGenerator(
        model,
        max_tokens=total,
        prefill_step_size=4,
        sampler=lambda logits: mx.argmax(logits, -1),
    )
    result = []
    try:
        generator.insert([prompt])
        for _ in range(8 * total):
            _, responses = generator.next()
            result.extend(response.token for response in responses)
            if len(result) >= total:
                break
    finally:
        generator.close()
    assert result[:total] == expected
    assert max(rows) == context_copy.MAX_COPY + 1, "a wide copy verifies 16 rows"
    assert set(flips[:3] if after_block else flips) <= set(accepted)


@pytest.mark.parametrize("uneven", [False, True, "overfull"], ids=["keep-rule", "uneven-blocks", "overfull"])
@pytest.mark.parametrize(
    ("count", "align"),
    [(2, 0), pytest.param(2, 8, id="2-boundary-aligned"), pytest.param(5, 0, id="5-capped-depth"), (6, 0)],
)
def test_mtp_generation_of_several_requests_verifies_them_together(monkeypatch, count, align, uneven):
    batch_generator.apply()
    # Affine projections run on matrix tiles alone and in a batch, so each request's greedy
    # tokens are its single-request ones (batched MXFP8 rows round like batched decode).
    model = _dspark_build()
    prompts = [[3 + r + j for j in range(9)] for r in range(0, 9 * count, 9)]
    model.configure_mtp(True, 3)
    # A fixed depth keeps the batch policy from timing-based parking.
    model._omlx_mtp_depth_fixed = True
    expected = []
    for prompt in prompts:
        tokens, cache = [], model.make_cache()
        for s in range(0, len(prompt) - 1, 4):
            model(mx.array([prompt[s : min(s + 4, len(prompt) - 1)]]), cache=cache)
        ids = mx.array([prompt[-1:]])
        for _ in range(8):
            token = int(mx.argmax(model(ids, cache=cache)[0, -1]).item())
            tokens.append(token)
            ids = mx.array([[token]])
        expected.append(tokens)
    together = []
    real = type(model).mtp_verify_rows

    widths = []

    def counted(self, blocks, row_caches):
        together.append(len(blocks))
        widths.append([int(block.shape[0]) for block in blocks])
        return real(self, blocks, row_caches)

    monkeypatch.setattr(type(model), "mtp_verify_rows", counted)
    if uneven == "overfull":
        # Every request brings its whole block, as requests do that drafted apart: five
        # blocks of four rows exceed the forward and are trimmed to share it.
        monkeypatch.setattr(
            type(model),
            "dspark_draft_keep",
            lambda self, top, room, **kwargs: mx.array([top.shape[-1]] * top.shape[0]),
        )
    elif uneven:
        # Every other request verifies its whole block, the rest only their confirmed token.
        monkeypatch.setattr(
            type(model),
            "dspark_draft_keep",
            lambda self, top, room, **kwargs: mx.array(
                [top.shape[-1] * (r % 2 == 0) for r in range(top.shape[0])]
            ),
        )
    model._omlx_mtp_commit_align = align
    anchored = []
    real_jobs = batch_generator._dspark_draft_jobs

    def drafted(jobs, **kwargs):
        anchored.extend(int(state.next_main[0]) == int(committed[-1]) for _, state, _, committed, _ in jobs)
        return real_jobs(jobs, **kwargs)

    monkeypatch.setattr(batch_generator, "_dspark_draft_jobs", drafted)
    generator = BatchGenerator(
        model, max_tokens=8, prefill_step_size=4, prefill_batch_size=count,
        sampler=lambda logits: mx.argmax(logits, -1),
    )
    result = {}
    try:
        uids = generator.insert(prompts)
        for _ in range(96):
            _, responses = generator.next()
            for response in responses:
                result.setdefault(response.uid, []).append(response.token)
            if all(len(result.get(uid, [])) >= 8 for uid in uids):
                break
    finally:
        generator.close()
    assert together and max(together) == count, "the requests must verify in one forward"
    assert all(sum(rows) <= 16 for rows in widths)
    if uneven == "overfull":
        assert all(len(rows) == count for rows in widths[1:]), "no request is split off"
        assert count < 5 or any(sum(rows) == 16 for rows in widths)
    else:
        # The first verify takes blocks drafted apart, trimmed to fit; later ones are ranked.
        assert any(len(set(rows)) > 1 for rows in widths[1:]) == uneven
    assert anchored and all(anchored)
    for uid, want in zip(uids, expected):
        assert result[uid][:8] == want


def _dspark_build(fmt="affine", **overrides):
    return build(
        fmt=fmt,
        vocab_size=4096,
        preserve_mtp=True,
        n_mtp_layers=1,
        dspark_block_size=3,
        dspark_noise_token_id=2,
        dspark_target_layer_ids=(2, 3, 4),
        dspark_markov_rank=32,
        **overrides,
    )


@pytest.mark.parametrize("fmt", ["affine", "mxfp"])
@pytest.mark.parametrize("batch", [3, 17])
def test_batched_decode_returns_each_requests_draft_inputs(fmt, batch):
    model = verify_exact(_dspark_build(fmt))
    rng = np.random.default_rng(5)
    prompts = [rng.integers(3, 60, 13 + r).tolist() for r in range(batch)]
    singles, rows, plain_rows = [], [], []
    for p in prompts:
        for target in (singles, rows, plain_rows):
            cache = model.make_cache()
            mx.eval(model(mx.array([p[:-1]]), cache=cache))
            target.append(cache)

    def merged(caches):
        return [DeepseekV41Cache.merge([caches[r][i] for r in range(batch)]) for i in range(len(caches[0]))]

    batched, plain = merged(rows), merged(plain_rows)
    tokens = mx.array([[p[-1]] for p in prompts])
    logits, hidden = model(tokens, cache=batched, return_hidden=True)
    assert mx.array_equal(logits, model(tokens, cache=plain))
    for r, (p, cache) in enumerate(zip(prompts, singles)):
        want_logits, want_hidden = model(mx.array([[p[-1]]]), cache=cache, return_hidden=True)
        if fmt == "affine":
            assert mx.array_equal(logits[r], want_logits[0])
            assert mx.array_equal(hidden[r], want_hidden[0])
        else:
            for got, want in ((logits[r], want_logits[0]), (hidden[r], want_hidden[0])):
                got, want = np.asarray(got.astype(mx.float32)), np.asarray(want.astype(mx.float32))
                np.testing.assert_allclose(got, want, rtol=0, atol=1e-6 * np.abs(want).max())
        assert batched[0].extract(r).size() == cache[0].size()


def _release_drafter(**overrides):
    model = _dspark_build("mxfp", **overrides)
    for stage in model.mtp:
        att, ffn = stage.attn, stage.ffn
        packed, scales = mx.quantize(att.wo_a.weight, group_size=32, bits=8, mode="mxfp8")[:2]
        att.wo_a.weight = mx.dequantize(packed, scales, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
        for owner, names, bits, mode in (
            (att, ("wq_a", "wkv", "wq_b", "wo_b"), 8, "mxfp8"),
            (ffn.experts, ("w1", "w2", "w3"), 4, "mxfp4"),
            (ffn.shared_experts, ("w1", "w2", "w3"), 8, "mxfp8"),
        ):
            for name in names:
                packed, scales = mx.quantize(getattr(owner, name).weight, group_size=32, bits=bits, mode=mode)[:2]
                setattr(owner, name, QuantizedProjection(packed, scales, bits, mode))
    mx.eval(model.parameters())
    return model


def test_dspark_stages_run_on_the_decode_kernels(monkeypatch):
    model = _release_drafter()
    c = model._config
    rng = np.random.default_rng(11)
    taps = len(c.dspark_target_layer_ids) * c.dim
    caches = []
    for _ in range(2):
        cache = model.make_mtp_cache()
        rows = rng.normal(0, 0.5, (1, c.window_size + 3, taps)).astype(np.float32)
        model.dspark_append_context(mx.array(rows).astype(mx.bfloat16), cache)
        caches.append(cache)
    anchors = mx.array([[5], [9]])
    calls = {"fused": 0}
    real = decode_fused.draft_block_nb

    def counted(*args, **kwargs):
        calls["fused"] += 1
        return real(*args, **kwargs)

    def drafts():
        return [
            proposal_hidden(model, anchors[:n], [[cache[s] for cache in caches[:n]] for s in range(len(model.mtp))])
            for n in (1, 2)
        ]

    monkeypatch.setattr(decode_fused, "draft_block_nb", counted)
    fused = drafts()
    assert calls["fused"] == 2 * len(model.mtp)
    monkeypatch.setattr(decode_fused, "supported", lambda blk, c: False)
    for got, want in zip(fused, drafts()):
        got, want = np.asarray(got.astype(mx.float32)), np.asarray(want.astype(mx.float32))
        assert np.sqrt(np.mean((got - want) ** 2) / np.mean(want**2)) < 0.05


@pytest.mark.parametrize("accepted", [0, 2, 3])
def test_a_block_queued_before_the_accept_count_is_known_matches(accepted):
    model = _release_drafter(dspark_n_routed_experts=16, dspark_n_activated_experts=1)
    c = model._config
    rng = np.random.default_rng(12)
    taps = len(c.dspark_target_layer_ids) * c.dim
    rows = mx.array(rng.normal(0, 0.5, (1, c.window_size + 9, taps)).astype(np.float32)).astype(mx.bfloat16)
    queued, plain = model.make_mtp_cache(), model.make_mtp_cache()
    for cache in (queued, plain):
        model.dspark_append_context(rows[:, :-4], cache)
    verified, anchor, count = rows[:, -4:], mx.array([7]), accepted + 1
    build = model.dspark_prepare_block(None, verified, mx.array([accepted]), anchor, 3, 3, queued)
    got = build()
    model.dspark_commit_block(queued, count)
    want, _ = model.dspark_forward(verified[:, :count], anchor[None], plain, draft_length=3)
    assert mx.allclose(got, want, rtol=1e-2, atol=1e-2)
    for ring, other in zip(queued, plain):
        assert ring.offset == other.offset
        assert mx.allclose(ring.keys, other.keys, rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize("start", [5, 40])
@pytest.mark.parametrize("rows", [1, 3, 4, 7])
def test_a_verify_takes_the_layer_started_before_its_length_was_known(monkeypatch, start, rows):
    if not decode_nax.nax_enabled():
        pytest.skip("NAX GPU required")
    model = _release_drafter()
    model.configure_mtp(True, 3)
    ids = mx.arange(3, 3 + start)[None]
    window, drafts = mx.array([[7, 8, 9, 10, 11, 12, 13]]), mx.array([8, 9, 10], mx.uint32)
    runs, blocks = [], []
    verify = decode_fused.decode_block_verify
    monkeypatch.setattr(decode_fused, "decode_block_verify", lambda blk, *args: blocks.append(blk) or verify(blk, *args))
    for early in (False, True):
        cache = model.make_cache()
        mx.eval(model(ids, cache=cache), [item.state for item in cache])
        if early:
            model.dspark_expect(cache, 7, drafts)
        blocks.clear()
        verified, _ = model(window[:, :rows], cache=cache, return_hidden=True, n_confirmed=1)
        assert any(blk is model.layers[0] for blk in blocks) != (early and rows <= 4)
        model.mtp_partial_rollback(cache, 0, rows - 1)
        runs.append([verified, model(window[:, 1:2], cache=cache)])
    for plain, early in zip(*runs):
        assert mx.array_equal(plain, early)


def test_a_started_layer_is_dropped_when_other_tokens_follow():
    model = _release_drafter()
    model.configure_mtp(True, 3)
    cache = model.make_cache()
    mx.eval(model(mx.arange(3, 43)[None], cache=cache))
    model.dspark_expect(cache, 7, mx.array([8, 9], mx.uint32))
    item = cache[0].extract(0)
    assert model._take_first_layer(np.array([7, 9]), item) is None
    model.dspark_expect(cache, 7, mx.array([8, 9], mx.uint32))
    mx.eval(model(mx.array([[5]]), cache=cache))
    assert model._take_first_layer(np.array([7, 8]), cache[0].extract(0)) is None


def _draw(logits, temperature, cut, embed, weight, confidence=None, sure=None, top_p=1.0):
    markov = SimpleNamespace(embed=SimpleNamespace(weight=embed), head=SimpleNamespace(weight=weight))
    confidence = mx.zeros((embed.shape[1],)) if confidence is None else confidence
    sure = mx.zeros((logits.shape[0],)) if sure is None else sure
    return sample_block(markov, sure, confidence, logits, mx.array([9]), temperature, top_p, cut)


def _nucleus(scores, top_p):
    return apply_top_p(scores - mx.logsumexp(scores, axis=-1, keepdims=True), top_p)


@pytest.mark.parametrize("top_p", [0.1, 0.5, 0.8, 0.95, 0.999])
def test_a_nucleus_floor_keeps_what_top_p_sampling_keeps(top_p):
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 1, (6, 4096)).astype(np.float32)
    falls = np.log(1 + rng.permuted(np.tile(np.arange(4096), (6, 1)), axis=1)).astype(np.float32)
    rows = [noise[0] * 3, noise[1] * 0.2, np.round(noise[2] * 4) / 2, -falls[3] * 1.3 + noise[3], np.zeros(4096), noise[5] * 9]
    logits = mx.array(np.stack(rows).astype(np.float32))
    open_floors = mx.full((16,), -mx.inf)
    floors, exact = nucleus_floors(logits, _sums(logits, open_floors, mx.array(1.0)), top_p)
    kept, want = logits >= floors[:6, None], _nucleus(logits, top_p) > -mx.inf
    assert exact[:1].item() and exact[2:4].all().item() and exact[5:6].item()
    for row in range(6):
        if exact[row].item():
            assert mx.array_equal(kept[row], want[row])
        else:
            assert (kept[row] >= want[row]).all().item()
    assert not exact[4].item()
    flat = mx.full((4096,), -np.log(4096))
    assert settle_block(logits[3:5], mx.array([1]), [flat], 1.0, top_p)[-1].item() == 0
    assert settle_block(logits[2:4], mx.array([1]), [flat], 1.0, top_p)[-1].item() == 1


@pytest.mark.parametrize("temperature,top_p", [(0.0, 1.0), (0.6, 1.0), (1.0, 1.0), (1.0, 0.8), (0.6, 0.95)])
def test_block_draws_follow_the_biased_logits(temperature, top_p):
    rng = np.random.default_rng(4)
    embed, weight = (mx.array(rng.normal(0, s, (1024, 256)).astype(np.float32)).astype(mx.bfloat16) for s in (1, 0.2))
    confidence, sure = (mx.array(rng.normal(0, 0.1, n).astype(np.float32)) for n in (256, 2))
    logits, counts, draws = mx.array(rng.normal(0, 2, (2, 1024)).astype(np.float32)), np.zeros(1024), 3000
    mx.random.seed(3)
    for _ in range(draws if temperature else 1):
        drafts, densities, trust = _draw(logits, temperature, 0.0, embed, weight, confidence, sure, top_p)
        counts[int(drafts[0].item())] += 1
    previous = 9
    for row, draft in enumerate(drafts.tolist()):
        want = logits[row] + embed[previous].astype(mx.float32) @ weight.astype(mx.float32).T
        highest = mx.softmax(want).max().item()
        head = (sure[row] + embed[previous].astype(mx.float32) @ confidence).item()
        odds = (2 * head + np.log(highest / (1 - highest))) / 3
        assert trust[row].item() == pytest.approx(1 / (1 + np.exp(-odds)), abs=1e-3)
        if temperature:
            density = (_nucleus(want, top_p) if top_p < 1 else want) / temperature
            assert mx.allclose(densities[row], density - mx.logsumexp(density), atol=1e-2)
        else:
            assert mx.argmax(want).item() == draft
        previous = draft
    if temperature:
        expected = np.exp(np.asarray(densities[0]))
        noise = np.sqrt(2 / np.pi * expected * (1 - expected) / draws).sum() / 2
        assert 0.5 * np.abs(counts / draws - expected).sum() < 1.3 * noise


def test_a_block_cut_by_its_confidences_keeps_the_law_of_the_target(monkeypatch):
    rng = np.random.default_rng(8)
    embed, weight = (mx.array(rng.normal(0, 0.4, (1024, 32)).astype(np.float32)).astype(mx.bfloat16) for _ in range(2))
    logits, sure = mx.full((2, 1024), -50.0), mx.array([0.4, 0.0])
    logits[:, :3] = mx.array([[1.1, 0.4, -0.9], [0.2, 0.9, -0.6]])
    first, second = rng.dirichlet(np.ones(3)), rng.dirichlet(np.ones(3), 3)
    law, kept, cut = np.zeros((3, 3)), set(), ConfidenceCut(0.3, 2)

    def draw(*uniform):
        monkeypatch.setattr(mx.random, "uniform", lambda shape: mx.array(uniform))
        drafts, densities, trust = _draw(logits, 1.0, 0.3, embed, weight, sure=sure)
        return drafts.tolist(), [np.exp(np.asarray(row)[:3], dtype=np.float64) for row in densities], trust.tolist()

    def settled(one, two, q, depth):
        joint, reach = np.zeros((3, 3)), min(1, first[one] / q[0][one])
        left = np.maximum(first - q[0], 0)
        if depth == 2:
            both = min(1, reach * second[one, two] / q[1][two])
            after = np.maximum(reach * second[one] - q[1], 0)
            only = (1 - both) * after.sum() / (after.sum() + 1 - reach)
            joint[one, two] += both
            joint[one] += only * after / after.sum()
            none = 1 - both - only
        else:
            joint[one] += reach * second[one]
            none = 1 - reach
        return joint + none * (left / left.sum())[:, None] * second

    def middle(q, token):
        return q[:token].sum() + q[token] / 2

    for one in range(3):
        for two in range(3):
            q = draw(0.0, 0.0)[1][0]
            q = [q, draw(middle(q, one), 0.0)[1][1]]
            drafts, densities, trust = draw(middle(q[0], one), middle(q[1], two))
            assert drafts == [one, two]
            depth = cut.choose(trust)
            kept.add(depth)
            law += densities[0][one] * densities[1][two] * settled(one, two, densities, depth)
    assert kept == {1, 2}
    np.testing.assert_allclose(law, first[:, None] * second, atol=1e-5)


@pytest.mark.parametrize("top_p", [1.0, 0.7])
def test_a_settled_block_keeps_the_law_of_the_target(top_p):
    rng, draws = np.random.default_rng(6), 6000
    target = [rng.dirichlet(np.ones(3)), rng.dirichlet(np.ones(3), 3), rng.dirichlet(np.ones(3))]
    rows = [target[0], *target[1], target[2]]
    if top_p < 1:
        sampled = [np.exp(np.asarray(_nucleus(mx.log(mx.array(law))[None], top_p)[0])) for law in rows]
        sampled = [law / law.sum() for law in sampled]
        assert any((law == 0).any() for law in sampled)
    else:
        sampled = rows
    drafted = [rng.dirichlet(np.ones(3) * 3), rng.dirichlet(np.ones(3) * 3, 3)]

    def row(law):
        return mx.concatenate([mx.log(mx.array(law.astype(np.float32))), mx.full((1021,), -mx.inf)])

    want = 0.0
    for one in range(3):
        reach = min(1, sampled[0][one] / drafted[0][one])
        want += drafted[0][one] * reach
        want += drafted[0][one] * np.minimum(reach * sampled[1 + one], drafted[1][one]).sum()
    law, kept, packets = np.zeros((3, 3)), 0, []
    mx.random.seed(2)
    for _ in range(draws):
        one = rng.choice(3, p=drafted[0])
        two = rng.choice(3, p=drafted[1][one])
        logits = mx.stack([row(target[0]), row(target[1][one]), row(target[2])])
        densities = [row(drafted[0]), row(drafted[1][one])]
        packets.append(settle_block(logits, mx.array([one, two]), densities, 1.0, top_p))
        mx.async_eval(packets[-1])
    for packet in packets:
        count, one, two, token, *same, valid = packet.tolist()
        assert same == [token, token] and valid == 1
        kept += count
        if count == 0:
            law[token] += sampled[1 + token]
        else:
            law[one, two if count == 2 else token] += 1
    assert kept / draws == pytest.approx(want, abs=0.03)
    assert 0.5 * np.abs(law / draws - sampled[0][:, None] * np.stack(sampled[1:4])).sum() < 0.03


def test_block_draws_drop_the_bias_once_a_block_is_unlikely_to_hold():
    embed = mx.ones((1024, 256), mx.bfloat16)
    weight = embed * mx.arange(1024)[:, None].astype(mx.bfloat16)
    logits = mx.zeros((2, 1024))
    biased, plain = (_draw(logits, 1.0, cut, embed, weight)[1][1] for cut in (0.0, 1.0))
    assert mx.allclose(plain, mx.full((1024,), -np.log(1024)), atol=1e-4)
    assert biased.max().item() > plain.max().item() + 1


@pytest.mark.parametrize("drafts", [True, False])
def test_no_step_launches_a_kernel_that_loading_did_not_compile(monkeypatch, drafts):
    for name, module in list(sys.modules.items()):
        if name.startswith(("omlx.patches.deepseek_v41.", "omlx.custom_kernels.trellis.")):
            for value in list(vars(module).values()):
                if hasattr(value, "cache_clear"):
                    value.cache_clear()
    launched, metal_kernel = set(), mx.fast.metal_kernel

    def recorded(**spec):
        kernel = metal_kernel(**spec)

        def launch(**call):
            inputs = [(a.dtype, a.size < 8) for a in call["inputs"]]
            launched.add((spec["name"], str(call.get("template")), str(inputs)))
            return kernel(**call)

        return launch

    monkeypatch.setattr(mx.fast, "metal_kernel", recorded)
    model = _release_drafter(index_n_heads=16)
    model._config.dspark_block_size = 5
    model.configure_mtp(drafts, 5)
    model.compile_step_kernels()
    ids, caches = mx.arange(3, 23)[None], [model.make_cache() for _ in range(3)]
    for cache in caches:
        mx.eval(model._omlx_prefill(ids, cache=cache), [item.state for item in cache])
    compiled = set(launched)
    launched.clear()
    merged = [DeepseekV41Cache.merge(rows) for rows in zip(*caches)]
    mx.eval(model(ids[:, :3].T, cache=merged))
    if drafts:
        for rows in (500, 2, 5, 13):
            logits, hidden = model(mx.tile(ids, 25)[:, :rows], cache=caches[0], return_hidden=True, n_confirmed=1)
            model.mtp_partial_rollback(caches[0], 0, rows - 1)
        mx.eval(model.mtp_verify_rows(ids[:, :8].reshape(2, 4), caches[1:])[0])
        rings = model.make_mtp_cache()
        model.dspark_append_context(hidden, rings)
        for depth in (1, 3, 5):
            block = model.dspark_prepare_block(None, hidden, ids[0, :1], ids[0, :1], 12, depth, rings)()
            for top_p in (1.0, 0.9) if decode_nax.nax_enabled() else ():
                tokens, densities, trust = model.dspark_sample_block(block, ids[0, :1], 0.7, top_p, 0.3)
                mx.eval(trust, model.dspark_settle_block(logits[0, : depth + 1], tokens, densities, 0.7, top_p))
            mx.eval(block)
        mx.eval(model.dspark_hidden_rows([hidden[:, :2]] * 3, [ids[:, :1]] * 3, [rings] * 3, draft_length=3))
    assert launched and launched <= compiled


def test_requests_activate_drafting_in_one_forward(monkeypatch):
    batch_generator.apply()
    model = _dspark_build()
    prompts = [[3 + r + j for j in range(9)] for r in range(0, 18, 9)]
    model.configure_mtp(True, 3)
    model._omlx_mtp_depth_fixed = True
    expected = []
    for prompt in prompts:
        tokens, cache = [], model.make_cache()
        for s in range(0, len(prompt) - 1, 4):
            model(mx.array([prompt[s : min(s + 4, len(prompt) - 1)]]), cache=cache)
        ids = mx.array([prompt[-1:]])
        for _ in range(16):
            token = int(mx.argmax(model(ids, cache=cache)[0, -1]).item())
            tokens.append(token)
            ids = mx.array([[token]])
        expected.append(tokens)
    activations = []
    real = batch_generator._initial_batch_forward

    def counted(gen_batch):
        shared = real(gen_batch)
        activations.append((len(gen_batch.uids), shared is not None))
        return shared

    monkeypatch.setattr(batch_generator, "_initial_batch_forward", counted)
    steps = []

    def needs_standard(self):
        steps.append(1)
        return len(steps) % 4 == 0

    monkeypatch.setattr(batch_policy.BatchPolicy, "needs_standard", needs_standard)
    generator = BatchGenerator(
        model, max_tokens=16, prefill_step_size=4, prefill_batch_size=2,
        sampler=lambda logits: mx.argmax(logits, -1),
    )
    result = {}
    try:
        uids = generator.insert(prompts)
        for _ in range(96):
            _, responses = generator.next()
            for response in responses:
                result.setdefault(response.uid, []).append(response.token)
            if all(len(result.get(uid, [])) >= 16 for uid in uids):
                break
    finally:
        generator.close()
    full = [shared for rows, shared in activations if rows == 2]
    assert len(full) >= 2 and all(full), activations
    for uid, want in zip(uids, expected):
        assert result[uid][:16] == want


@pytest.mark.parametrize("ragged", [True, False], ids=["ragged", "equal-width"])
def test_requests_verified_together_settle_in_one_readback(ragged):
    vocab = 64

    def peaked(*tokens):
        return mx.stack([mx.zeros((vocab,)).at[t].add(30.0) for t in tokens])

    def request(sampler, drafts, *targets):
        row = SimpleNamespace(samplers=[sampler], fallback_sampler=None, logits_processors=None)
        state = SimpleNamespace(
            drafts=mx.array(drafts, dtype=mx.uint32),
            draft_accept_lps=[batch_generator._logprobs(peaked(t)[0]) for t in drafts],
        )
        return row, state, peaked(*targets)[None]

    requests = [
        request(make_sampler(temp=0.8, top_k=4), [5, 6], 5, 6, 7),
        request(make_sampler(temp=0.8, top_k=4), [], 9),
        request(make_sampler(temp=0.0), [11], 11, 12),
        request(make_sampler(temp=0.8), [5], 5, 8),
    ]
    host = SimpleNamespace(mtp_shared_verify_rows=lambda: 16, mtp_verify_rows_ragged=ragged)
    rows, states, logits = (list(part) for part in zip(*requests))
    greedy, stochastic = fused_batch._resolve_together(SimpleNamespace(model=host), rows, states, logits)
    if not ragged:
        # An equal-width host keeps each request's own acceptance readback.
        assert greedy == [None] * 4 and stochastic == [None] * 4
        return
    assert greedy == [None, None, [1, 11, 12, 11], None]
    assert stochastic[0][:3] == [2, 5, 6] and stochastic[0][5] == 7
    assert stochastic[1] == [9]
    assert stochastic[3][:2] == [1, 5] and stochastic[3][3] == 8


def test_requests_share_a_verify_forward_with_context_copies(monkeypatch):
    batch_generator.apply()
    model = _dspark_build()
    prompts = [[3 + r + j for j in range(9)] for r in range(0, 27, 9)]
    model.configure_mtp(True, 3)
    model._omlx_mtp_depth_fixed = True
    total = 40
    expected = []
    for prompt in prompts:
        tokens, cache = [], model.make_cache()
        for s in range(0, len(prompt) - 1, 4):
            model(mx.array([prompt[s : min(s + 4, len(prompt) - 1)]]), cache=cache)
        ids = mx.array([prompt[-1:]])
        for _ in range(total):
            token = int(mx.argmax(model(ids, cache=cache)[0, -1]).item())
            tokens.append(token)
            ids = mx.array([[token]])
        expected.append(tokens)
    copiers = {tuple(prompt): want for prompt, want in zip(prompts[:2], expected)}
    calls = [0]

    def propose(self, limit, wide_limit=None):
        want = copiers.get(tuple(self._ids[:9]))
        if want is None:
            return []
        done = len(self._ids) - 9
        width = min(limit if wide_limit is None else wide_limit, context_copy.MAX_COPY)
        copied = list(want[done : done + width])
        calls[0] += 1
        wrong = (0, 2, 5, 99)[calls[0] % 4]
        if wrong < len(copied):
            copied[wrong] ^= 1
        return copied if len(copied) >= 2 else []

    monkeypatch.setattr(context_copy.ContextCopy, "propose", propose)
    monkeypatch.setattr(context_copy.ContextCopy, "observe", lambda self, count, drafted: None)
    widths = []
    real = type(model).mtp_verify_rows

    def counted(self, blocks, row_caches):
        widths.append([int(block.shape[0]) for block in blocks])
        return real(self, blocks, row_caches)

    monkeypatch.setattr(type(model), "mtp_verify_rows", counted)
    generator = BatchGenerator(
        model, max_tokens=total, prefill_step_size=4, prefill_batch_size=3,
        sampler=lambda logits: mx.argmax(logits, -1),
    )
    result = {}
    try:
        uids = generator.insert(prompts)
        for _ in range(12 * total):
            _, responses = generator.next()
            for response in responses:
                result.setdefault(response.uid, []).append(response.token)
            if all(len(result.get(uid, [])) >= total for uid in uids):
                break
    finally:
        generator.close()
    for uid, want in zip(uids, expected):
        assert result[uid][:total] == want
    assert all(sum(rows) <= decode_fused.MAX_BATCH for rows in widths)
    together = [rows for rows in widths if len(rows) == 3]
    assert together, "the three requests must verify in one forward"
    assert max(max(rows) for rows in together) > 3 + 1, "a copy takes more rows than a DSpark block"


# Two pipeline ranks run batched Lightning MTP for two requests (rank 0 holds the head and
# the DSpark target layers, rank 1 replays its cycles).
_CLUSTER_MTP_BATCH_RANK = """
import json
import sys

import mlx.core as mx

group = mx.distributed.init(backend="ring", strict=True)
sys.path.insert(0, sys.argv[1])
import test_deepseek_v41_fused_decode as t
from mlx_lm.generate import BatchGenerator
from omlx.cluster.control_plane import RankControlPlane
from omlx.cluster.mtp_sync import ClusterMtpSync
from omlx.cluster.planner import PipelineAssignment, install_unequal_pipeline_plan
from omlx.patches.mlx_lm_mtp import batch_generator

batch_generator.apply()
port, rank, limit = int(sys.argv[2]), group.rank(), 12
prompts = [[3 + r + j for j in range(9)] for r in range(0, 18, 9)]

def model():
    return t.build(fmt="affine", vocab_size=4096, preserve_mtp=True, n_mtp_layers=1, dspark_block_size=3,
                   dspark_noise_token_id=2, dspark_target_layer_ids=(3, 4), dspark_markov_rank=32)

full = model()
expected = []
for prompt in prompts:
    tokens, cache = [], full.make_cache()
    full(mx.array([prompt[:-1]]), cache=cache)
    ids = mx.array([prompt[-1:]])
    for _ in range(limit):
        token = int(mx.argmax(full(ids, cache=cache)[0, -1]).item())
        tokens.append(token)
        ids = mx.array([[token]])
    expected.append(tokens)

stage = model()
plan = (PipelineAssignment("a", 0, 3, 5, 1, 0, 0, 1), PipelineAssignment("b", 1, 0, 3, 1, 0, 0, 1))
with install_unequal_pipeline_plan(plan):
    stage.pipeline(group)
stage.configure_mtp(True, 2, verify_only=rank != 0)
together, accepted = [], []
real = type(stage).mtp_verify_rows
def counted(self, inputs, row_caches):
    together.append(len(inputs))
    return real(self, inputs, row_caches)
type(stage).mtp_verify_rows = counted
share_result = ClusterMtpSync.share_cycle_result
def recorded(self, *a):
    out = share_result(self, *a)
    accepted.append(out[0])
    return out
ClusterMtpSync.share_cycle_result = recorded

def oracle_drafts(jobs, room=None):
    # Rank 0 drafts each request's true next tokens, with a wrong last draft every third
    # position, so cycles accept and reject.
    for row, state, _, _, _ in jobs:
        i = uids.index(state.uid)
        done = len(row.tokens[0]) - len(prompts[i]) + len(state.queue)
        ids = (expected[i][done : done + state.depth] + [0] * state.depth)[: state.depth]
        if done % 3 == 0:
            ids[-1] = (ids[-1] + 1) % 4096
        state.drafts = mx.array(ids, dtype=mx.uint32)
        state.draft_lps, state.draft_accept_lps = [], []
if rank == 0:
    batch_generator._dspark_draft_jobs = oracle_drafts

with RankControlPlane(rank=rank, world_size=2, host="127.0.0.1", port=port, token="v41-mtp-batch") as plane:
    stage._omlx_cluster_mtp = ClusterMtpSync(rank=rank, control_plane=plane)
    gen = BatchGenerator(stage, max_tokens=limit, prefill_batch_size=len(prompts),
                         sampler=lambda logits: mx.argmax(logits, -1))
    result = {}
    try:
        uids = gen.insert(prompts)
        for _ in range(8 * limit):
            _, responses = gen.next()
            for response in responses:
                result.setdefault(response.uid, []).append(response.token)
            if all(len(result.get(uid, [])) >= limit for uid in uids):
                break
    finally:
        gen.close()
assert [result[uid][:limit] for uid in uids] == expected, (result, expected)
assert together and max(together) == len(prompts), together
assert max(accepted) > 0 and min(accepted) < max(accepted), accepted
print(json.dumps({"rank": rank, "ok": True, "together": len(together)}), flush=True)
"""


@pytest.mark.slow
def test_cluster_mtp_verifies_several_requests_together(tmp_path):
    """Pipeline ranks verify two requests' DSpark blocks in one forward, and each request
    reproduces its own greedy tokens."""
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    run_two_ranks(tmp_path, _CLUSTER_MTP_BATCH_RANK, Path(__file__).parent, port)

# One rank of the cluster decode test below.
_CLUSTER_DECODE_RANK = """
import json
import sys

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

group = mx.distributed.init(backend="ring", strict=True)
sys.path.insert(0, sys.argv[1])
import test_deepseek_v41_fused_decode as t
from omlx.cluster.planner import PipelineAssignment, install_unequal_pipeline_plan
from omlx.patches.deepseek_v41 import decode_fused, decode_moe
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.language import Block
from omlx.patches.deepseek_v41.loading import tensor_slice
from omlx.patches.deepseek_v41.quantization import QuantizedProjection

rng = np.random.default_rng(11)
prompts = [rng.integers(3, 60, 13 + 2 * r).tolist() for r in range(2)]
x = mx.array(rng.normal(0, 1, (2, 1024)).astype(np.float32)).astype(mx.bfloat16)

def prefill(model):
    rows = []
    for p in prompts:
        cache = model.make_cache()
        mx.eval(model(mx.array([p[:-1]]), cache=cache))
        rows.append(cache)
    return rows

def merged(rows):
    return [DeepseekV41Cache.merge(list(pair)) for pair in zip(*rows)]

# Tensor parallel. Layer 0 sees the same embeddings and KV on every rank, so
# its summed attention output and a MoE fed the same input differ from one
# process only by the summation order. Later layers amplify that rounding on
# this random model.
sums, fused = [], {"decode_block": 0, "decode_block_nb": 0}
real_sum = Block.sum_ranks

def record(self, value):
    out = real_sum(self, value)
    if self.attn._layer == 0:
        sums.append(out.astype(mx.float32).reshape(-1))
    return out

Block.sum_ranks = record
for name in fused:
    def counted(*args, _real=getattr(decode_fused, name), _name=name):
        fused[_name] += 1
        return _real(*args)
    setattr(decode_fused, name, counted)

def tensor_run(model):
    sums.clear()
    singles, batched = prefill(model), merged(prefill(model))
    for token in range(3, 6):
        for cache in singles:
            mx.eval(model(mx.array([[token]]), cache=cache))
        mx.eval(model(mx.array([[token], [token + 1]]), cache=batched))
    block, c = model.layers[0], model._config
    one = decode_moe.fused_decode_moe(block.ffn, x[:1].reshape(1, 1, -1), c)[0]
    both = decode_moe.fused_decode_moe_nb(block.ffn, x, c)[0]
    # Each block sums its attention output, then its MoE output.
    return mx.concatenate(sums[0::2]), block.sum_ranks(one), block.sum_ranks(both)

# 384-wide slices, as 2304-wide experts split over two ranks: not a multiple of 256.
full = t.build(n_heads=16, moe_inter_dim=768)
reference = tensor_run(full)
model = t.build(n_heads=8, o_groups=1, moe_inter_dim=384)
model.load_weights(
    [(k, tensor_slice(k, v, group.rank(), group.size())) for k, v in tree_flatten(full.parameters())],
    strict=True,
)
for block in model.layers:
    block._tensor_group = group
fused = dict.fromkeys(fused, 0)
got = tensor_run(model)
assert fused["decode_block"] and fused["decode_block_nb"], fused
for r, g in zip(reference, got):
    error = (mx.abs(g - r).max() / mx.abs(r.astype(mx.float32)).max()).item()
    assert error < 0.02, error

# Pipeline. Layer 4's MXFP4 wo_b is a layout the fused kernels do not cover,
# so only rank 0's stage [3, 5) lacks fused decode.
def mixed():
    model = t.build()
    att = model.layers[4].attn
    weight = mx.dequantize(
        att.wo_b.weight, att.wo_b.scales, None, group_size=32, bits=8, mode="mxfp8"
    )
    packed, scales = mx.quantize(weight, group_size=32, bits=4, mode="mxfp4")
    att.wo_b = QuantizedProjection(packed, scales, 4, "mxfp4")
    return model

def pipeline_run(model):
    batched = merged(prefill(model))
    outs = []
    for token in range(3, 6):
        outs.append(model(mx.array([[token], [token + 1]]), cache=batched))
        mx.eval(outs[-1])
    return outs

reference = pipeline_run(mixed())
model = mixed()
plan = (
    PipelineAssignment("a", 0, 3, 5, 1, 0, 0, 1),
    PipelineAssignment("b", 1, 0, 3, 1, 0, 0, 1),
)
with install_unequal_pipeline_plan(plan):
    model.pipeline(group)
assert all(mx.array_equal(r, g).item() for r, g in zip(reference, pipeline_run(model)))
print(json.dumps({"rank": group.rank(), "ok": True}), flush=True)
"""


# Two real ranks on one GPU: a rank can hit the Metal timeout on a busy runner.
@pytest.mark.slow
def test_cluster_decode_matches_single_process(tmp_path):
    # Ranks sum their partial outputs, and pipeline stages agree on batched
    # decode even when only one stage's layers support it.
    run_two_ranks(tmp_path, _CLUSTER_DECODE_RANK, Path(__file__).parent)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("gs", [32, 64])
def test_nax_affine_exactness_and_row_invariance(bits, gs):
    if not decode_nax.nax_enabled():
        pytest.skip("NAX GPU required")
    rng = np.random.default_rng(bits * 1000 + gs)
    n, k = 128, 256
    w_raw = mx.array(rng.normal(0, 0.05, (n, k)).astype(np.float32)).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(w_raw, group_size=gs, bits=bits)
    proj = QuantizedProjection(wq, sc, bits, "affine", biases=bi, group_size=gs)
    x = _aq(rng, 16, k).astype(mx.bfloat16)
    wide, _ = decode_nax.gemv_pair_nax(x, proj)
    for sl in (slice(0, 1), slice(0, 6), slice(8, 16)):
        sub, _ = decode_nax.gemv_pair_nax(x[sl], proj)
        assert mx.array_equal(wide[sl], sub).item()
    ref = mx.stack([decode_fused.gemv_fp8(x[r].astype(mx.float32), proj)[0] for r in range(16)])
    np.testing.assert_allclose(wide.astype(mx.float32), ref.astype(mx.float32), rtol=2**-6, atol=1e-5)


def test_nax_head_bf16_matches_reference_and_is_row_invariant():
    if not decode_nax.nax_enabled():
        pytest.skip("NAX GPU required")
    rng = np.random.default_rng(77)
    n, k = 4096, 256
    w = mx.array(rng.normal(0, 0.05, (n, k)).astype(np.float32)).astype(mx.bfloat16)
    x = mx.array(rng.normal(0, 1.0, (16, k)).astype(np.float32)).astype(mx.bfloat16)
    wide = head.project_logits(x, w)
    assert wide.dtype == mx.float32
    ref = x.astype(mx.float32) @ w.astype(mx.float32).T
    np.testing.assert_allclose(wide, ref, rtol=1e-4, atol=1e-4)
    for n_sub in (1, 4, 8):
        sub = head.project_logits(x[:n_sub], w)
        assert mx.array_equal(wide[:n_sub], sub).item(), f"row invariance failed at {n_sub}"


def test_packed_head_keeps_every_bf16_value():
    if not decode_nax.nax_enabled():
        pytest.skip("NAX GPU required")
    rng = np.random.default_rng(5)
    values = rng.normal(0, 0.05, (4096, 256)).astype(np.float32)
    values[rng.random(values.shape) < 5e-4] *= 1e-6
    values[17, 3], values[4095, 255] = 0.0, -1e-30
    w = mx.array(values).astype(mx.bfloat16)
    packed = head.PackedHead.pack(w)
    x = mx.array(rng.normal(0, 1.0, (16, 256)).astype(np.float32)).astype(mx.bfloat16)
    np.testing.assert_allclose(packed(x), head.project_logits(x, w), rtol=1e-5, atol=1e-5)
    for rows in (1, 5):
        assert mx.array_equal(packed(x)[:rows], packed(x[:rows])).item()
    columns = mx.eye(256, dtype=mx.bfloat16)
    assert mx.array_equal(packed(columns), w.astype(mx.float32).T).item()
    assert mx.allclose(packed(columns, draft=True), w.astype(mx.float32).T, rtol=1 / 16, atol=1e-4).item()


def test_nax_sparse_attention_matches_reference_and_is_row_invariant(monkeypatch):
    if not decode_nax.nax_enabled():
        pytest.skip("NAX GPU required")
    h, d, rd, w, cc = 64, 512, 64, 128, 256
    c = SimpleNamespace(n_heads=h, head_dim=d, rope_head_dim=rd, window_size=w)
    rng = np.random.default_rng(1234)
    q16 = mx.array(rng.normal(0, 0.3, (16, h * d)).astype(np.float32)).astype(mx.bfloat16)
    win = pack_activation(mx.array(rng.normal(0, 0.3, (4, w + 4, d)).astype(np.float32)).astype(mx.bfloat16))
    pool = pack_activation(
        mx.array(rng.normal(0, 0.3, (4, cc, d)).astype(np.float32)).astype(mx.bfloat16),
        bits=4, group_size=16, e4m3_scale=True,
    )
    sink = mx.array(rng.normal(-1.0, 0.5, (h,)).astype(np.float32))
    cos = mx.array(rng.normal(0, 1.0, (16, rd // 2)).astype(np.float32))
    sin = mx.array(rng.normal(0, 1.0, (16, rd // 2)).astype(np.float32))
    att = SimpleNamespace(attn_sink=sink)
    ci = [mx.array(rng.integers(0, cc, (1, 1, cc), dtype=np.int32)) for _ in range(16)]
    parts = [(pool[r // 4 : r // 4 + 1], ci[r]) for r in range(16)]
    win_offs = [(r // 4) * (w + 4) + (r % 4) + 1 for r in range(16)]

    y_nax16 = decode_fused.window_attention_bq(att, q16, win, parts, {}, cos, sin, c, win_offs=win_offs)
    monkeypatch.setattr(decode_nax, "nax_enabled", lambda: False)
    y_ref16 = decode_fused.window_attention_bq(att, q16, win, parts, {}, cos, sin, c, win_offs=win_offs)
    mx.eval(y_nax16, y_ref16)
    monkeypatch.undo()
    diff = mx.abs(y_nax16.astype(mx.float32) - y_ref16.astype(mx.float32))
    mx.eval(diff)
    assert float(mx.mean(diff).item()) < 5e-4

    y_nax4 = decode_fused.window_attention_bq(att, q16[:4], win[:1], parts[:4], {}, cos[:4], sin[:4], c, win_offs=[1, 2, 3, 4])
    y_split0 = decode_fused.split_attention(
        q16[0], win[0:1, 1 : 1 + w], pool[0:1], mx.arange(w, dtype=mx.int32)[None, None], ci[0], sink, cos[0], sin[0], c
    )
    mx.eval(y_nax4, y_split0)
    assert mx.array_equal(y_nax16[:4], y_nax4).item()
    assert mx.array_equal(y_nax16[0], y_split0).item()

    wi_part = mx.array(([-1] * 110 + list(range(18))), mx.int32)[None, None]
    win_part = win[0:1, :18]
    empty_pool = mx.zeros((1, 0, d // 2 + d // 16), mx.uint8)
    empty_ci = mx.zeros((1, 1, 0), mx.int32)
    y_part_nax = decode_fused.split_attention(q16[0], win_part, empty_pool, wi_part, empty_ci, sink, cos[0], sin[0], c)
    monkeypatch.setattr(decode_nax, "nax_enabled", lambda: False)
    y_part_ref = decode_fused.split_attention(q16[0], win_part, empty_pool, wi_part, empty_ci, sink, cos[0], sin[0], c)
    mx.eval(y_part_nax, y_part_ref)
    assert float(mx.mean(mx.abs(y_part_nax.astype(mx.float32) - y_part_ref.astype(mx.float32))).item()) < 5e-4


@pytest.mark.parametrize(
    "index_topk,prefill_len",
    [
        pytest.param(16, 8, id="below-block-index-ok"),
        pytest.param(3, 12, id="above-block-index-ok"),
    ],
)
def test_quantized_compressor_indexer_row_invariance(index_topk, prefill_len):
    model = verify_exact(
        build(
            fmt="affine",
            vocab_size=4096,
            index_n_heads=32,
            index_topk=index_topk,
            dspark_target_layer_ids=(2, 3, 4),
        )
    )
    c = model._config
    for layer in model.layers:
        att = layer.attn
        if hasattr(att, "compressor"):
            for name in ("wkv", "wgate"):
                if hasattr(att.compressor, name):
                    w = getattr(att.compressor, name).weight.astype(mx.bfloat16)
                    packed, scales, biases = mx.quantize(w, group_size=64, bits=8)
                    setattr(
                        att.compressor,
                        name,
                        QuantizedProjection(packed, scales, 8, "affine", biases=biases, group_size=64, quantize_input=False),
                    )
        if hasattr(att, "indexer"):
            for name, qin in (("wq_b", True), ("wk", False), ("weights_proj", False)):
                if hasattr(att.indexer, name):
                    w = getattr(att.indexer, name).weight.astype(mx.bfloat16)
                    packed, scales, biases = mx.quantize(w, group_size=64, bits=8)
                    setattr(
                        att.indexer,
                        name,
                        QuantizedProjection(packed, scales, 8, "affine", biases=biases, group_size=64, quantize_input=qin),
                    )
    mx.eval(model.parameters())

    rng = np.random.default_rng(2026 + index_topk)
    b_n, r_n = 8, 3
    prompts = [rng.integers(3, 60, prefill_len).tolist() for _ in range(b_n)]
    steps = [rng.integers(3, 60, r_n).tolist() for _ in range(b_n)]

    def make_prefilled(p):
        cache = model.make_cache()
        mx.eval(model(mx.array([p]), cache=cache))
        return cache

    solo_caches = [make_prefilled(prompts[r]) for r in range(2)]
    solo_logits = [[] for _ in range(2)]
    for r in range(2):
        for j in range(r_n):
            lg = model(mx.array([[steps[r][j]]]), cache=solo_caches[r])[0, -1]
            mx.eval(lg)
            solo_logits[r].append(lg)

    batch_rows = [make_prefilled(prompts[r]) for r in range(b_n)]
    batch_cache = [DeepseekV41Cache.merge([batch_rows[r][li] for r in range(b_n)]) for li in range(c.n_layers)]
    for item in batch_cache:
        item.prepare(lengths=[16] * b_n)
    for j in range(r_n):
        lg_b = model(mx.array([[steps[r][j]] for r in range(b_n)]), cache=batch_cache)[:, -1]
        mx.eval(lg_b)
        for r in range(2):
            assert mx.array_equal(lg_b[r], solo_logits[r][j]).item(), f"batch8 vs solo step {j} req {r}"
    for r in range(2):
        for li in range(c.n_layers):
            rb = batch_cache[li].extract(r)
            for slot in (1, 2, 3, 4, 5):
                a, b = solo_caches[r][li][slot], rb[slot]
                if a is not None or b is not None:
                    assert mx.array_equal(a, b).item(), f"cache slot {slot} layer {li} req {r}"

    ver_solo = make_prefilled(prompts[0])
    lg_vs = model(mx.array([steps[0]]), cache=ver_solo, n_confirmed=1)[0]
    mx.eval(lg_vs)
    for j in range(r_n):
        assert mx.array_equal(lg_vs[j], solo_logits[0][j]).item(), f"verify solo vs decode_block step {j}"

    ver_bat = [make_prefilled(prompts[r]) for r in range(2)]
    lg_vb, _, _ = model.mtp_verify_rows([mx.array(steps[0]), mx.array(steps[1])], ver_bat)
    mx.eval(lg_vb)
    for r in range(2):
        for j in range(r_n):
            assert mx.array_equal(lg_vb[r][0, j], solo_logits[r][j]).item(), f"verify_nb vs solo step {j} req {r}"


def test_nax_compress_and_index_wk_respect_quantize_input():
    if not decode_nax.nax_enabled():
        pytest.skip("NAX GPU required")

    rng = np.random.default_rng(99)

    def make_qproj(n_out, k_in, qin):
        w = mx.array(rng.normal(0, 0.05, (n_out, k_in)).astype(np.float32)).astype(mx.bfloat16)
        packed, scales, biases = mx.quantize(w, group_size=64, bits=8)
        return QuantizedProjection(packed, scales, 8, "affine", biases=biases, group_size=64, quantize_input=qin)

    x = mx.array(rng.normal(0, 1.0, (1, 4, 512)).astype(np.float32)).astype(mx.bfloat16)
    x_np = np.asarray(x.astype(mx.float32)).copy()
    x_np[:, :, 0] = 400.0
    x = mx.array(x_np).astype(mx.bfloat16)

    c = replace(config(), dim=512, head_dim=128, index_head_dim=128)
    for ratio in (1, 2):
        comp = Compressor(c, ratio)
        comp.wkv = make_qproj(128, 512, True)
        if ratio > 1:
            comp.wgate = make_qproj(128, 512, False)
        proj = decode_fused._compress_proj_nax(comp, x)
        assert proj is not None
        ref_kv = comp.wkv(x if ratio == 1 else x.astype(mx.float32))
        mx.eval(proj[0], ref_kv)
        np.testing.assert_allclose(
            np.asarray(proj[0].astype(mx.float32)),
            np.asarray(ref_kv.astype(mx.float32)),
            rtol=2e-2,
            atol=1e-2,
        )
        if ratio > 1:
            ref_g = comp.wgate(x.astype(mx.float32))
            mx.eval(proj[1], ref_g)
            np.testing.assert_allclose(
                np.asarray(proj[1].astype(mx.float32)),
                np.asarray(ref_g.astype(mx.float32)),
                rtol=2e-2,
                atol=1e-2,
            )

    idx = Indexer(replace(c, kv_source_layers=(0,)), 0)
    idx.wk = make_qproj(128, 128, True)
    lat = mx.array(x_np[:, :, :128]).astype(mx.bfloat16)
    got_wk = decode_fused._index_wk(idx, lat)
    ref_wk = idx.wk(lat)
    mx.eval(got_wk, ref_wk)
    np.testing.assert_allclose(
        np.asarray(got_wk.astype(mx.float32)),
        np.asarray(ref_wk.astype(mx.float32)),
        rtol=2e-2,
        atol=1e-2,
    )


@pytest.mark.parametrize("code,k", [("t6", 1280), ("t6", 2048), ("t6", 8192), ("t4", 2048), ("t2", 2048)])
def test_trellis_projection_rows_match_one_token_decode(code, k):
    if not decode_nax.nax_enabled():
        pytest.skip("NAX GPU required")
    tensors, dense = _trellis_matrix(np.random.default_rng(11), code, 256, k)
    proj = TrellisLinear("p", {f"p.{n}": mx.array(v) for n, v in tensors.items()})
    x = mx.random.normal((20, k)).astype(mx.bfloat16)
    rows = mx.concatenate([decode_fused._trellis_proj(proj, x[i : i + 1], True) for i in range(20)])
    assert _rel(rows, x.astype(mx.float32) @ mx.array(dense.astype(np.float32)).T) < 0.01
    for m in (*range(2, 17), 20):
        assert mx.array_equal(decode_fused._trellis_proj(proj, x[:m], True), rows[:m]).item(), m


def test_hyper_connection_step_adds_contributions_in_order():
    mx.random.seed(37)
    c = SimpleNamespace(hc_mult=4, dim=256)
    h = mx.random.normal((3, 4 * 256)).astype(mx.bfloat16)
    coef = mx.random.normal((3, 24))
    parts = (3 * mx.random.normal((3, 7, 256))).astype(mx.bfloat16)
    total = mx.zeros((3, 256))
    for j in range(7):
        total = total + parts[:, j]
    want = decode_fused._expand((h, coef, total.astype(mx.bfloat16), None), c)
    got = decode_fused._expand((h, coef, None, parts), c)
    assert all(mx.array_equal(a, b).item() for a, b in zip(got, want))


@pytest.mark.parametrize("rows", [1, 7, 16])
def test_trellis_rope_rows_match_a_rope_launch_behind_the_projection(rows):
    if not decode_nax.nax_enabled():
        pytest.skip("NAX GPU required")
    tensors = _trellis_matrix(np.random.default_rng(5), "t6", 1024, 1280)[0]
    proj = TrellisLinear("p", {f"p.{n}": mx.array(v) for n, v in tensors.items()})
    x = mx.random.normal((rows, 1280)).astype(mx.bfloat16)
    cos, sin = mx.random.normal((rows, 32)), mx.random.normal((rows, 32))
    want = decode_fused.rope_activation(proj.nax_rows(x).reshape(1, rows, 2, 512), cos, sin)
    assert mx.array_equal(proj.nax_rope_rows(x, cos, sin, 512), want.reshape(rows, -1)).item()


def test_trellis_nax_verify_exact_and_woa_bf16():
    if not decode_nax.nax_enabled():
        pytest.skip("NAX GPU required")

    model = verify_exact(build(fmt="trellis", vocab_size=4096, dspark_target_layer_ids=(2, 3, 4)))
    c = model._config
    att = model.layers[0].attn
    wq, ws = decode_fused._woa_mxfp8(att)
    rng = np.random.default_rng(7)
    oq = mx.array(rng.normal(0, 0.5, (16, c.n_heads * c.head_dim)).astype(np.float32)).astype(mx.bfloat16)
    y16 = decode_nax.woa_nax(oq, wq, ws, c, quantize=False)
    y1 = decode_nax.woa_nax(oq[:1], wq, ws, c, quantize=False)
    y6 = decode_nax.woa_nax(oq[:6], wq, ws, c, quantize=False)
    rows = c.o_groups * c.o_lora_rank
    k = c.n_heads * c.head_dim // c.o_groups
    ref1 = decode_layer.kernel("woa_bf16_nb")(
        inputs=[oq[:1], wq, ws],
        template=[("R", c.o_lora_rank), ("K", k), ("G", c.o_groups), ("NB", 1)],
        grid=(rows // 32 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, rows)],
        output_dtypes=[mx.bfloat16],
    )[0]
    mx.eval(y16, y1, y6, ref1)
    assert mx.array_equal(y16[:1], y1).item()
    assert mx.array_equal(y16[:6], y6).item()
    np.testing.assert_allclose(
        np.asarray(y1.astype(mx.float32)),
        np.asarray(ref1.astype(mx.float32)),
        rtol=2e-2,
        atol=2e-2,
    )

    prompt = [3, 5, 7, 9, 11, 13, 15, 17]
    block_ids = [21, 23, 25, 27, 29, 31]

    def prefill():
        cache = model.make_cache()
        mx.eval(model(mx.array([prompt]), cache=cache))
        return cache

    # Invariant: prefill all caches before solo decode lazily converts layers[1..].attn.wo_a to MXFP8.
    c_seq, c_ver, c_b0, c_b1 = (prefill() for _ in range(4))
    solo = [model(mx.array([[t]]), cache=c_seq)[0, -1] for t in block_ids]
    mx.eval(*solo)
    solo_all = mx.stack(solo)

    ver_lg = model(mx.array([block_ids]), cache=c_ver, n_confirmed=1)[0]
    mx.eval(ver_lg)
    assert mx.array_equal(ver_lg, solo_all).item()

    b2_lg, _, _ = model.mtp_verify_rows([mx.array(block_ids)] * 2, [c_b0, c_b1])
    mx.eval(b2_lg)
    assert mx.array_equal(b2_lg[0][0], solo_all).item()
    assert mx.array_equal(b2_lg[1][0], solo_all).item()


@pytest.mark.parametrize("offset", [0.0, 1_000_000.0])
@pytest.mark.parametrize("seed", [0, 7])
def test_shared_min_p_verification_matches_per_request_raw_logits(offset, seed):
    # A common offset can round a cutoff differently after log-softmax. The
    # shared readback must retain the per-request path's raw-logit support.
    vocab = 2 * batch_generator._MIN_P_CANDIDATES + 1
    sampler = make_sampler(temp=0.8, min_p=0.95)
    assert batch_generator._min_p_eligible(sampler, vocab)
    raw = mx.full((2, vocab), offset - 40.0, mx.float32)
    raw[:, 5], raw[:, 6] = offset, offset - 0.0625
    lp = batch_generator._logprobs(raw)
    drafts = mx.array([5], mx.uint32)
    draft_lps = [mx.full((vocab,), -float("inf"))]
    draft_lps[0][5] = 0.0
    mx.random.seed(seed)
    packet = batch_generator._verify_stochastic(sampler, lp, drafts, draft_lps, rows=raw)
    expected = batch_generator._settled_verify(packet.tolist(), sampler, lp, drafts, draft_lps)

    row = SimpleNamespace(samplers=[sampler], fallback_sampler=None, logits_processors=None)
    state = SimpleNamespace(drafts=drafts, draft_accept_lps=draft_lps)
    host = SimpleNamespace(mtp_shared_verify_rows=lambda: 16, mtp_verify_rows_ragged=True)
    mx.random.seed(seed)
    greedy, stochastic = fused_batch._resolve_together(
        SimpleNamespace(model=host), [row], [state], [raw[None]]
    )
    assert greedy == [None]
    assert stochastic == [expected]
