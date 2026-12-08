# SPDX-License-Identifier: Apache-2.0
"""Qwen4 dense-arm attention through ``attn_fused``'s kernels.

A decode row, and every row of a row-exact Lightning MTP verify window, below
the QSA block budget must keep the bits of the MLX path (grouped one-row
projections, q/k RMS norms, mlx-vlm's MRoPE kernel, MLX's vector SDPA on the
row's own plan, the sigmoid gate, ``o_proj``) and leave the same cache. Real
attention shapes (2560 hidden, 24/2 heads of 256, a 4x128 indexer, 2048-token
budget), synthetic 6-bit weights. The kernels are also checked in FP32, where
a BF16 output could hide a different summation order.
"""

from __future__ import annotations

import dataclasses
import importlib

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.formats import testing
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
from omlx.patches.qwen35_yarn import apply_qwen35_yarn_patch

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")

compat.apply_mlx_vlm_qwen4_exp_compat_patch()
language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
attn_fused = importlib.import_module("mlx_vlm.models.qwen4_exp.attn_fused")
qwen4_exp = importlib.import_module("mlx_vlm.models.qwen4_exp")

from omlx.patches import qwen35_verify_qmm  # noqa: E402
from omlx.patches.mlx_vlm_mtp import qwen35_verify_linear  # noqa: E402
from omlx.patches.qwen35_verify_sdpa_split import (  # noqa: E402
    apply_qwen35_verify_sdpa_split_patch,
)

qwen35_verify_qmm.apply_verify_qmm_patch()
qwen35_verify_linear.apply()
apply_qwen35_verify_sdpa_split_patch()
apply_qwen35_yarn_patch()
q35_language = importlib.import_module("mlx_vlm.models.qwen3_5.language")
q35_verifier = importlib.import_module("mlx_vlm.models.qwen3_5.speculative_verifier")

requires_kernels = pytest.mark.skipif(
    attn_fused._gpu_class() != "d", reason="MLX's vector SDPA plan is transcribed for 'd' GPUs"
)


def _float_cache_sdpa(queries, keys, values, cache, scale, mask, sinks=None):
    """mlx-vlm's SDPA helper for a float KV cache."""
    return mx.fast.scaled_dot_product_attention(
        queries, keys, values, scale=scale, mask=mask, sinks=sinks
    )


@pytest.fixture(autouse=True)
def _stock_sdpa_helper(monkeypatch):
    # Other suites install SDPA wrappers around fakes into these module
    # globals and leave them behind; pin the stock float-cache behavior.
    monkeypatch.setattr(q35_language, "scaled_dot_product_attention", _float_cache_sdpa)
    monkeypatch.setattr(
        q35_verifier, "scaled_dot_product_attention", _float_cache_sdpa, raising=False
    )


_CONFIG = qwen4_exp.TextConfig(
    model_type="qwen4_exp_text",
    hidden_size=2560,
    num_hidden_layers=4,
    num_attention_heads=24,
    num_key_value_heads=2,
    head_dim=256,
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
    max_position_embeddings=262144,
    hc_count=2,
    hc_lowrank=8,
    layer_types=["linear_attention"] * 3 + ["full_attention"],
    ple_layer_ids=[],
    ple_embed_dim=32,
    ple_conv_kernel_size=3,
    ngram_size=3,
    heads_per_ngram=2,
    ngram_vocab_size_base=17,
    make_ngram_vocab_size_divisible_by=4,
    split_ngram_parts=4,
    indexer_n_heads=4,
    indexer_kv_heads=1,
    indexer_head_dim=128,
    indexer_budget=2048,
    indexer_compress_ratio=4,
    eos_token_id=1,
    rope_parameters={
        "type": "default",
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10_000_000,
    },
)


# Static YaRN at factor 4: the MLX path runs mlx-vlm's eager MRoPE.
_YARN_CONFIG = dataclasses.replace(
    _CONFIG,
    rope_parameters={
        **_CONFIG.rope_parameters,
        "type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 262144,
    },
)


def _attention(seed: int, config=_CONFIG, bits: int | None = 6):
    mx.random.seed(seed)
    attn = language.Qwen4ExpAttention(config)
    for _, module in attn.named_modules():
        if isinstance(module, nn.Linear):
            fan_in = module.weight.shape[1]
            module.weight = (mx.random.normal(module.weight.shape) * fan_in**-0.5).astype(
                mx.bfloat16
            )
    for norm in (attn.q_norm, attn.k_norm, attn.indexer.q_layernorm, attn.indexer.k_layernorm):
        norm.weight = (mx.random.normal(norm.weight.shape) * 0.1).astype(mx.bfloat16)
    if bits is not None:
        nn.quantize(
            attn, group_size=64, bits=bits, class_predicate=lambda _, m: isinstance(m, nn.Linear)
        )
    for _, module in attn.named_modules():
        if isinstance(module, nn.QuantizedLinear):
            module.scales = module.scales.astype(mx.bfloat16)
            module.biases = module.biases.astype(mx.bfloat16)
    mx.eval(attn.parameters())
    return attn


def _positions(start: int, length: int) -> mx.array:
    seq = mx.arange(start, start + length, dtype=mx.int32)[None]
    return mx.broadcast_to(seq[None], (3, 1, length))


def _prefill(attn, tokens: int, seed: int):
    cache = language.QSAKVCache()
    if tokens:
        mx.random.seed(seed)
        x = mx.random.normal((1, tokens, _CONFIG.hidden_size)).astype(mx.bfloat16)
        attn(x, mask="causal", cache=cache, position_ids=_positions(0, tokens))
        mx.eval([a for a in cache.state if a is not None])
    return cache


def _step(attn, cache, x):
    """One served call: a decode row, or a row-exact verify window."""
    rows = x.shape[1]
    if rows == 1:
        out = attn(x, mask=None, cache=cache, position_ids=_positions(cache.offset, 1))
        mx.eval(out)
        return out
    qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=True)
    try:
        out = attn(
            x,
            mask="causal",
            cache=cache,
            position_ids=_positions(cache.offset, rows),
            target_verify=True,
        )
        mx.eval(out)
    finally:
        qwen35_verify_qmm.set_verify_qmm_armed(False)
    return out


def _state(cache):
    arrays = [
        cache.keys[..., : cache.offset, :],
        cache.values[..., : cache.offset, :],
        cache.index_keys,
        cache.index_position_ids,
    ]
    copies = [mx.array(a) for a in arrays]
    mx.eval(copies)
    return copies


def _bit_equal(a: mx.array, b: mx.array) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and mx.array_equal(a, b).item()


def _prefill_chunked(attn, tokens: int, seed: int, chunk: int = 4096):
    cache = language.QSAKVCache()
    mx.random.seed(seed)
    done = 0
    while done < tokens:
        size = min(chunk, tokens - done)
        x = mx.random.normal((1, size, _CONFIG.hidden_size)).astype(mx.bfloat16)
        attn(x, mask="causal", cache=cache, position_ids=_positions(done, size))
        mx.eval([a for a in cache.state if a is not None])
        done += size
    return cache


def _assert_fused_equals_mlx(monkeypatch, attn, cache, rows, seeds):
    """Each call through the kernels equals the MLX path: output and cache."""
    prologues = []
    prologue = attn._fused_prologue

    def counting(*args, **kwargs):
        prologues.append(args[0].shape[1])
        return prologue(*args, **kwargs)

    for seed in seeds:
        mx.random.seed(seed + rows)
        x = (mx.random.normal((1, rows, _CONFIG.hidden_size)) * 0.5).astype(mx.bfloat16)

        monkeypatch.setattr(attn, "_fused_prologue", counting)
        got = _step(attn, cache, x)
        got_state = _state(cache)
        cache.trim(rows)

        monkeypatch.setattr(attn_fused, "_DISABLED", True)
        want = _step(attn, cache, x)
        want_state = _state(cache)
        cache.trim(rows)
        monkeypatch.setattr(attn_fused, "_DISABLED", False)

        assert _bit_equal(got, want)
        for a, b in zip(got_state, want_state):
            assert _bit_equal(a, b)
    return prologues


# 0: the first token; 700: one-pass rows; 1016/1023: windows ending on and
# rows sitting right below MLX's two-pass switch at 1024 keys (a decode at
# 1023 sees 1024 keys); 1500: two-pass rows; 2043: the last window (eight
# rows) the indexer still leaves dense.
@requires_kernels
@pytest.mark.parametrize("context", [0, 700, 1016, 1023, 1500, 2043])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 8, 16])
def test_dense_rows_equal_mlx_path(monkeypatch, context, rows):
    attn = _attention(seed=3)
    cache = _prefill(attn, context, seed=4)
    prologues = _assert_fused_equals_mlx(monkeypatch, attn, cache, rows, (11, 12))
    # The fused dense gate is the measured-faster route at <2K (decision 5)
    # and serves decode and verify windows alike.
    dense = context + rows <= 2043 + 8
    if dense and attn_fused.row_plan(context + 1, context + rows) is not None:
        assert prologues == [rows, rows]


@requires_kernels
@pytest.mark.parametrize("context", [0, 700, 1500])
@pytest.mark.parametrize("rows", [1, 4, 16])
def test_bf16_rows_equal_mlx_path(monkeypatch, context, rows):
    attn = _attention(seed=3, bits=None)
    cache = _prefill(attn, context, seed=4)
    assert _assert_fused_equals_mlx(monkeypatch, attn, cache, rows, (11,)) == [rows]


# Past the block budget: a decode row (_masked_decode) and a row-exact verify
# window (_row_exact_masked_verify) keep the indexer's selection and the
# selected-keys SDPA around the fused projections, norms and MRoPE.
@requires_kernels
@pytest.mark.parametrize("context", [2060, 24000])
def test_masked_rows_equal_mlx_path(monkeypatch, context):
    attn = _attention(seed=7)
    cache = _prefill_chunked(attn, context, seed=8)
    for rows in (1, 2, 4, 8, 16):
        prologues = _assert_fused_equals_mlx(monkeypatch, attn, cache, rows, (13,))
        # Rule 33: the fused prologue serves one-row decode only; verify
        # windows take the batched attention route (still equal to MLX's).
        assert prologues == ([rows] if rows == 1 else [])


@requires_kernels
@pytest.mark.parametrize("context", [0, 1023, 1500, 2043])
@pytest.mark.parametrize("rows", [1, 4, 16])
def test_yarn_dense_rows_equal_mlx_path(monkeypatch, context, rows):
    attn = _attention(seed=3, config=_YARN_CONFIG)
    assert attn.rotary_emb.attention_scaling > 1
    cache = _prefill(attn, context, seed=4)
    prologues = _assert_fused_equals_mlx(monkeypatch, attn, cache, rows, (11,))
    if context + rows <= 2043 + 8 and attn_fused.row_plan(context + 1, context + rows):
        assert prologues == [rows]


@requires_kernels
def test_yarn_masked_rows_equal_mlx_path(monkeypatch):
    attn = _attention(seed=7, config=_YARN_CONFIG)
    cache = _prefill_chunked(attn, 2060, seed=8)
    for rows in (1, 4, 16):
        prologues = _assert_fused_equals_mlx(monkeypatch, attn, cache, rows, (13,))
        assert prologues == ([rows] if rows == 1 else [])


def test_fused_verify_rollback_then_decode_matches_mlx(monkeypatch):
    """Accept one draft of a four-row window, roll the rest back, decode on."""
    attn = _attention(seed=5)
    cache = _prefill(attn, 100, seed=6)
    reference = _prefill(attn, 100, seed=6)
    mx.random.seed(21)
    window = (mx.random.normal((1, 4, _CONFIG.hidden_size)) * 0.5).astype(mx.bfloat16)
    follow = (mx.random.normal((1, 3, _CONFIG.hidden_size)) * 0.5).astype(mx.bfloat16)

    verified = _step(attn, cache, window)
    cache.trim(3)  # rows 1..3 rejected
    resumed = [_step(attn, cache, follow[:, i : i + 1]) for i in range(3)]

    monkeypatch.setattr(attn_fused, "_DISABLED", True)
    expected = _step(attn, reference, window[:, :1])
    expected_resumed = [_step(attn, reference, follow[:, i : i + 1]) for i in range(3)]

    assert _bit_equal(verified[:, :1], expected)
    for got, want in zip(resumed, expected_resumed):
        assert _bit_equal(got, want)
    for got, want in zip(_state(cache), _state(reference)):
        assert _bit_equal(got, want)


def _mlx_sdpa_gate(queries, keys, values, gate, scale):
    """MLX's path: one vector SDPA per causal row, then the sigmoid gate."""
    _, heads, rows, head_dim = queries.shape
    total = keys.shape[2]
    outs = [
        mx.fast.scaled_dot_product_attention(
            queries[:, :, r : r + 1],
            keys[..., : total - rows + r + 1, :],
            values[..., : total - rows + r + 1, :],
            scale=scale,
        )
        for r in range(rows)
    ]
    out = mx.concatenate(outs, axis=2).transpose(0, 2, 1, 3).reshape(rows, -1)
    return out * mx.sigmoid(gate)


# FP32 end to end: every accumulation order shows in the output. Key counts
# cover one pass (1..1023, partial last chain groups) and two passes (1024+).
@requires_kernels
@pytest.mark.parametrize("keys", [1, 5, 33, 130, 1000, 1023, 1024, 1027, 1500, 2051])
@pytest.mark.parametrize("rows", [1, 3, 4, 8, 16])
@pytest.mark.parametrize("spread", [1.0, 6.0])
def test_fp32_sdpa_gate_matches_mlx(keys, rows, spread):
    if keys < rows:
        pytest.skip("fewer keys than rows")
    plan = attn_fused.row_plan(keys - rows + 1, keys)
    if plan is None:
        pytest.skip("rows straddle a plan boundary")
    mx.random.seed(keys * 16 + rows)
    capacity = 2304
    key_buffer = mx.random.normal((1, 2, capacity, 256)) * spread
    value_buffer = mx.random.normal((1, 2, capacity, 256))
    queries = mx.random.normal((1, 24, rows, 256))
    gate = mx.random.normal((rows, 24 * 256)) * 4
    k = key_buffer[..., :keys, :]
    v = value_buffer[..., :keys, :]
    assert attn_fused.ready(mx.float32, 24, 2, 256, 64, 3)
    got = attn_fused.dense_sdpa_gate(queries, k, v, mx.sigmoid(gate), 0.0625, plan)
    want = _mlx_sdpa_gate(queries, k, v, gate, 0.0625)
    assert _bit_equal(got, want)


@pytest.mark.parametrize(
    "rows,pos_ndim,config,dtype",
    [
        (1, 3, _CONFIG, mx.bfloat16),
        (300, 2, _CONFIG, mx.float32),
        (16, 3, _YARN_CONFIG, mx.float32),
        (4, 2, _YARN_CONFIG, mx.bfloat16),
    ],
    ids=["default-bf16", "default-fp32", "yarn-fp32", "yarn-bf16"],
)
def test_prep_matches_norms_and_mrope(rows, pos_ndim, config, dtype):
    attn = _attention(seed=9, config=config)
    mx.random.seed(rows + pos_ndim)
    q_proj = (mx.random.normal((rows, 24 * 512)) * 4).astype(dtype)
    k_proj = (mx.random.normal((rows, 2 * 256)) * 4).astype(dtype)
    start = 40000 + rows
    if pos_ndim == 3:
        # Vision-token planes: one t position and an h/w grid.
        index = mx.arange(rows, dtype=mx.int32)
        positions = (start + mx.stack([0 * index, index // 4, index % 4]))[:, None]
    else:
        positions = _positions(start, rows)[0]
    rotary = attn.rotary_emb

    queries = attn.q_norm(q_proj.reshape(1, rows, 24, 2, 256)[:, :, :, 0]).transpose(0, 2, 1, 3)
    keys = attn.k_norm(k_proj.reshape(1, rows, 2, 256)).transpose(0, 2, 1, 3)
    want_q, want_k = rotary.apply_rotary(queries, keys, positions, unsqueeze_dim=1)

    assert attn_fused.prep_ready(dtype, 24, 2, 256, rotary.dim, pos_ndim)
    got_q, got_k = attn_fused.prep_qk(
        q_proj,
        k_proj,
        attn.q_norm._scale(),
        attn.k_norm._scale(),
        attn.q_norm.eps,
        positions,
        rotary.inv_freq,
        rotary.position_selector,
        heads=24,
        kv_heads=2,
        rotary_dim=rotary.dim,
        rope_scale=rotary.attention_scaling,
    )
    assert _bit_equal(got_q, want_q)
    assert _bit_equal(got_k, want_k)


@pytest.mark.parametrize("config", [_CONFIG, _YARN_CONFIG], ids=["default", "yarn"])
def test_gathered_prefill_prep_matches_mlx_path(monkeypatch, config):
    """Prefill chunks before, across and past the QSA budget take the q/k
    norms and MRoPE from ``prep_qk``: outputs and cache equal the MLX ops'."""
    # A 256-token budget keeps the same three chunk routes at an eighth of the length.
    config = dataclasses.replace(config, indexer_budget=256)
    attn = _attention(seed=5, config=config)
    rows = []
    prep = attn._prep_qk

    def counting(*args):
        rows.append(args[0].shape[0])
        return prep(*args)

    monkeypatch.setattr(attn, "_prep_qk", counting)

    def prefill():
        cache = language.QSAKVCache()
        mx.random.seed(21)
        outs, done = [], 0
        for size in (192, 192, 96):
            x = (mx.random.normal((1, size, config.hidden_size)) * 0.5).astype(
                mx.bfloat16
            )
            out = attn(
                x, mask="causal", cache=cache, position_ids=_positions(done, size)
            )
            mx.eval(out)
            outs.append(out)
            done += size
        return outs, _state(cache)

    got, got_state = prefill()
    assert rows == [192, 192, 96]
    monkeypatch.setattr(attn_fused, "_DISABLED", True)
    want, want_state = prefill()
    assert all(_bit_equal(g, w) for g, w in zip(got, want))
    assert all(_bit_equal(g, w) for g, w in zip(got_state, want_state))


@pytest.mark.parametrize("context", [100, 3000], ids=["dense", "past-budget"])
@pytest.mark.parametrize("positions", ["mrope", "none"])
def test_decode_prep_matches_mlx_path(monkeypatch, context, positions):
    """A decode row below and past the QSA budget, with text MRoPE positions
    (the masked path past the budget) or none (gathered QSA decode): output and
    cache equal the MLX path's."""
    attn = _attention(seed=7)
    cache = _prefill_chunked(attn, context, seed=3)

    def step(x):
        if positions == "mrope":
            return _step(attn, cache, x)
        out = attn(x, mask=None, cache=cache, position_ids=None)
        mx.eval(out)
        return out

    for seed in range(3):
        mx.random.seed(seed)
        x = (mx.random.normal((1, 1, _CONFIG.hidden_size)) * 0.5).astype(mx.bfloat16)
        got = step(x)
        got_state = _state(cache)
        cache.trim(1)
        monkeypatch.setattr(attn_fused, "_DISABLED", True)
        want = step(x)
        want_state = _state(cache)
        cache.trim(1)
        monkeypatch.setattr(attn_fused, "_DISABLED", False)
        assert _bit_equal(got, want)
        assert all(_bit_equal(g, w) for g, w in zip(got_state, want_state))


@requires_kernels
@pytest.mark.parametrize("rows", [1, 3, 8])
@testing.verified("qwen4_exp")
def test_format_attention_projections_fuse_and_match_the_generic_path(
    monkeypatch, rows
):
    from omlx import formats
    from omlx.formats.linear import FormatLinear
    from tests.test_formats_kernels import _toy
    from tests.test_formats_linear import _ToyFormat

    formats.load()
    face = dataclasses.replace(_toy("attention_rows"), dtypes=(mx.bfloat16,))
    monkeypatch.setitem(formats._FORMATS, "toy", _ToyFormat(face))
    attn = _attention(seed=147)
    for i, (owner, name) in enumerate(
        (
            (attn, "q_proj"),
            (attn, "k_proj"),
            (attn, "v_proj"),
            (attn.indexer, "index_qk_proj"),
            (attn, "o_proj"),
        )
    ):
        projection = owner[name]
        n, groups = projection.scales.shape
        k = groups * projection.group_size
        mx.random.seed(194 + i)
        codes = mx.random.randint(126, 131, (n, k)).astype(mx.uint8)
        scales = mx.full((n,), 2.0**-6)
        owner[name] = FormatLinear(
            "toy", 8, 1, k, {"codes": codes, "group_scales": scales}
        )

    tiled = language.row_exact_qmv.quantized_linears_tiled
    observed = []

    def record(projections, x, *tile):
        out = tiled(projections, x, *tile)
        if out is not None:
            observed.append(tuple(id(p) for p in projections))
        return out

    monkeypatch.setattr(language.row_exact_qmv, "quantized_linears_tiled", record)
    cache = _prefill(attn, 0, seed=2)
    prologues = _assert_fused_equals_mlx(monkeypatch, attn, cache, rows, (19,))
    assert prologues == [rows]
    # The four projections take the grouped plan's launch (no tiled call);
    # o_proj keeps its single-plan tiled call.
    assert observed == [(id(attn.o_proj),)]


@requires_kernels
@testing.verified("qwen4_exp")
def test_format_attention_fused_output_fallback_stays_row_exact(monkeypatch):
    """When o_proj is a FormatLinear without an exact dot face for the output
    tile, multi-row _fused_output falls back to row_exact_qmv.quantized_linear
    (one-row calls per row), not a multi-row matmul."""
    from omlx import formats
    from omlx.formats.linear import FormatLinear
    from tests.test_formats_linear import _ToyFormat

    formats.load()
    monkeypatch.setitem(formats._FORMATS, "toy", _ToyFormat(None))
    attn = _attention(seed=151)
    projection = attn.o_proj
    n, groups = projection.scales.shape
    k = groups * projection.group_size
    mx.random.seed(201)
    codes = mx.random.randint(126, 131, (n, k)).astype(mx.uint8)
    scales = mx.full((n,), 2.0**-6)
    attn.o_proj = FormatLinear(
        "toy", 8, 1, k, {"codes": codes, "group_scales": scales}
    )

    output = (mx.random.normal((1, 3, k)) * 0.5).astype(mx.bfloat16)
    serial = mx.concatenate([attn.o_proj(output[:, r : r + 1]) for r in range(3)], 1)
    mx.eval(output, serial)

    ql_calls = []
    real_ql = language.row_exact_qmv.quantized_linear

    def spy_ql(linear, x):
        ql_calls.append((linear, tuple(x.shape)))
        return real_ql(linear, x)

    seen_rows = []
    real_call = FormatLinear.__call__

    def spy_call(self, x):
        if self is attn.o_proj:
            seen_rows.append(x.shape[1])
        return real_call(self, x)

    monkeypatch.setattr(language.row_exact_qmv, "quantized_linear", spy_ql)
    monkeypatch.setattr(FormatLinear, "__call__", spy_call)

    got = attn._fused_output(output, 3)
    mx.eval(got)
    assert ql_calls == [(attn.o_proj, (1, 3, k))]
    assert seen_rows == [1, 1, 1]
    assert _bit_equal(got, serial)

    one = attn._fused_output(output[:, :1], 1)
    mx.eval(one)
    assert _bit_equal(one, serial[:, :1])


@requires_kernels
def test_a_fused_decode_looks_up_the_group_plan_once(monkeypatch):
    from omlx.patches import row_exact_qmv

    attn = _attention(3)
    cache = _prefill(attn, 700, 4)
    assert attn_fused.row_plan(701, 701) is not None
    groups = []
    launches = []
    real_plan = row_exact_qmv._group_plan
    real_launch = row_exact_qmv._launch_group

    def planning(linears, *args, **kwargs):
        plan = real_plan(linears, *args, **kwargs)
        if linears and linears[0] is attn.q_proj:
            groups.append(plan)
        return plan

    def launching(plan, *args, **kwargs):
        launches.append(plan)
        return real_launch(plan, *args, **kwargs)

    monkeypatch.setattr(row_exact_qmv, "_group_plan", planning)
    monkeypatch.setattr(row_exact_qmv, "_launch_group", launching)
    mx.random.seed(15)
    x = (mx.random.normal((1, 1, _CONFIG.hidden_size)) * 0.5).astype(
        mx.bfloat16
    )
    _step(attn, cache, x)
    assert len(groups) == 1
    assert groups[0] in launches
