"""Affine4 numerics, native dispatch, and packed cache lifecycle."""

import functools
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.base import create_causal_mask
from mlx_lm.models.cache import KVCache
from mlx_vlm.turboquant import TurboQuantMSEState

import omlx.affine4 as affine4
from omlx.affine4 import (
    Affine4Codec,
    Affine4KVCache,
    Affine8Codec,
    Affine8KVCache,
    BatchAffine4KVCache,
    BatchAffine8KVCache,
)
from omlx.patches import turboquant_attention
from omlx.patches.mlx_lm_mtp.draft_tree import TreeLayout
from omlx.patches.mlx_lm_mtp.packed_rows import KeptPath, RowLayout
from omlx.scheduler import Scheduler
from omlx.utils import gpu_timing


def random(shape, dtype=mx.float16, seed=0):
    return mx.random.normal(shape, key=mx.random.key(seed)).astype(dtype)


def close(actual, expected, atol=2e-3, rtol=3e-3):
    mx.eval(actual, expected)
    np.testing.assert_allclose(
        np.array(actual.astype(mx.float32)),
        np.array(expected.astype(mx.float32)),
        atol=atol,
        rtol=rtol,
    )


@functools.cache
def _tensor_ops_launches() -> bool:
    """Whether this system builds the TensorOps attention kernel."""
    if not affine4._tensor_ops_available():
        return False
    probe = Affine4KVCache()
    keys = random((1, 2, 257, 64))
    probe.update_and_fetch(keys, keys)
    q = random((1, 8, 1, 64), seed=2)
    return affine4._native_attention(probe, q, *probe.state, 0.125, None) is not None


def require_tensor_ops():
    if not _tensor_ops_launches():
        pytest.skip("Metal TensorOps attention is unavailable")


def dense(cache, queries, mask=None, sinks=None, states=None):
    keys, values = cache.dequantize(*(states or (None, None)))
    return mx.fast.scaled_dot_product_attention(
        queries.astype(mx.float32),
        keys,
        values,
        scale=queries.shape[-1] ** -0.5,
        mask=mask,
        sinks=None if sinks is None else sinks.astype(mx.float32),
    ).astype(queries.dtype)


@pytest.mark.parametrize(
    "dim,codec_class,max_error",
    [
        (1, Affine4Codec, 0.03),
        (63, Affine4Codec, 0.03),
        (64, Affine4Codec, 0.03),
        (63, Affine8Codec, 2e-4),
        (256, Affine8Codec, 2e-4),
    ],
)
def test_codec_orthogonal_and_quantization(dim, codec_class, max_error):
    codec = codec_class(dim, seed=17)
    vectors = random((2, 3, 5, dim), mx.float32)
    if codec.rotation is not None:
        rotation = np.array(codec.rotation)
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(dim), atol=5e-7)
    close(codec._rotate_inverse(codec._rotate_forward(vectors)), vectors, 8e-3, 3e-3)
    state = codec.quantize(vectors)
    assert isinstance(state, TurboQuantMSEState)
    values_per_word = 32 // codec.bits
    assert state.indices.shape == (
        2,
        3,
        5,
        (dim + values_per_word - 1) // values_per_word,
    )
    assert state.indices.dtype == mx.uint32
    assert state.norms.dtype == mx.float32
    error = mx.mean(mx.square(codec.dequantize(state) - vectors)).item()
    assert error < max_error
    other = codec_class(dim, seed=17).quantize(vectors)
    assert mx.array_equal(state.indices, other.indices).item()


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
@pytest.mark.parametrize("magnitude", [0, 1e-8, 1000, 1e6])
@pytest.mark.parametrize("cache_class", [Affine4KVCache, Affine8KVCache])
def test_finite_scale_range(dtype, magnitude, cache_class):
    if dtype == mx.float16 and magnitude > 65504:
        pytest.skip("Magnitude exceeds the input dtype")
    vectors = mx.full((1, 2, 5, 64), magnitude, dtype=dtype)
    cache = cache_class(seed=4)
    cache.update_and_fetch(vectors, vectors)
    decoded, _ = cache.dequantize()
    assert mx.all(mx.isfinite(decoded)).item()
    if mx.max(mx.abs(vectors)).item():
        assert mx.max(mx.abs(decoded)).item() > magnitude / 2
    else:
        assert mx.all(decoded == 0).item()


@pytest.mark.parametrize("shape", [(1, 1, 1, 32), (2, 3, 7, 64), (1, 1, 2, 512)])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("cache_class", [Affine4KVCache, Affine8KVCache])
def test_actual_fused_quantize_matches_portable(shape, dtype, cache_class):
    if not mx.metal.is_available():
        pytest.skip("Fused quantization requires Metal")
    cache = cache_class(seed=13)
    keys, values = random(shape, dtype), random(shape, dtype, 1)
    cache._ensure_codecs(keys, values)
    ks, vs = cache._try_fused_kv_quantize(keys, values)
    assert ks is not None, "Eligible fused quantization unexpectedly fell back"
    for codec, source, state in (
        (cache.key_codec, keys, ks),
        (cache.value_codec, values, vs),
    ):
        reference = codec.quantize(source)
        close(state.norms, reference.norms, 1e-6, 2e-6)
        close(codec.dequantize(state), codec.dequantize(reference), 2e-5, 2e-5)


@pytest.mark.parametrize(
    "mask_kind,shape,dtype",
    [
        ("none", (1, 2, 3, 63, 79), mx.float16),
        ("causal", (2, 2, 4, 80, 96), mx.bfloat16),
        ("head", (2, 3, 17, 64, 64), mx.float32),
        ("broadcast", (1, 2, 3, 63, 79), mx.bfloat16),
        ("false", (2, 2, 4, 80, 96), mx.float32),
        ("infinity", (2, 3, 17, 64, 64), mx.float16),
        ("additive", (1, 2, 3, 63, 79), mx.float32),
    ],
)
def test_portable_attention_masks_sinks_and_dimensions(
    monkeypatch, mask_kind, shape, dtype
):
    monkeypatch.setattr(affine4, "_tensor_ops_available", lambda: False)
    batch, heads, rows, dk, dv = shape
    tokens = 23
    cache = Affine4KVCache()
    states = cache.update_and_fetch(
        random((batch, heads, tokens, dk), dtype),
        random((batch, heads, tokens, dv), dtype, 1),
    )
    q = random((batch, heads * 3, rows, dk), dtype, 2)
    mask = None
    if mask_kind == "causal":
        mask = "causal"
    elif mask_kind == "head":
        mask = random((batch, heads * 3, rows, tokens)) > 0
    elif mask_kind == "broadcast":
        mask = mx.arange(tokens)[None, None, None, :] >= 8
    elif mask_kind == "false":
        mask = mx.zeros((rows, tokens), mx.bool_)
    elif mask_kind == "infinity":
        mask = mx.full((rows, tokens), -float("inf"))
    elif mask_kind == "additive":
        mask = random((rows, tokens), mx.float32) * 0.3
    sinks = random((heads * 3,), dtype, 8)
    for sink in (None, sinks):
        actual = cache.attention(q, *states, scale=dk**-0.5, mask=mask, sinks=sink)
        assert actual.dtype == dtype
        close(
            actual,
            dense(cache, q, mask, sink),
            atol=8e-3 if dtype == mx.bfloat16 else 3e-3,
        )


@pytest.mark.parametrize(
    "batch,heads,repeats,rows,dim,tokens,dtype,cache_class,with_sinks",
    [
        (1, 1, 1, 1, 32, 257, mx.float16, Affine4KVCache, False),
        (1, 2, 3, 1, 64, 260, mx.bfloat16, Affine8KVCache, False),
        (2, 3, 4, 2, 96, 257, mx.float16, Affine8KVCache, False),
        (2, 2, 2, 4, 128, 513, mx.bfloat16, Affine4KVCache, False),
        (1, 2, 8, 4, 256, 1025, mx.float16, Affine4KVCache, False),
        (1, 2, 8, 4, 256, 150000, mx.bfloat16, Affine8KVCache, False),
        (1, 1, 32, 1, 256, 150000, mx.bfloat16, Affine4KVCache, False),
        (1, 1, 4, 1, 512, 259, mx.float16, Affine8KVCache, False),
        (1, 4, 8, 4, 512, 1025, mx.bfloat16, Affine4KVCache, True),
        (1, 4, 6, 8, 256, 1025, mx.bfloat16, Affine8KVCache, False),
        (1, 8, 8, 1, 64, 1025, mx.bfloat16, Affine8KVCache, True),
        # Over 16 rows per KV head run as 16-row chunks, which can split a
        # query head's positions and end with a partial chunk.
        (1, 4, 8, 3, 128, 1025, mx.bfloat16, Affine8KVCache, True),
        (1, 4, 8, 5, 128, 2049, mx.bfloat16, Affine8KVCache, True),
        (2, 2, 3, 7, 64, 700, mx.float16, Affine4KVCache, True),
        (1, 4, 8, 6, 128, 2049, mx.bfloat16, Affine8KVCache, True),
        (2, 4, 8, 8, 128, 1025, mx.float16, Affine4KVCache, True),
        (1, 2, 3, 39, 256, 1500, mx.bfloat16, Affine8KVCache, True),
        (1, 2, 4, 48, 128, 1500, mx.bfloat16, Affine4KVCache, False),
    ],
)
def test_actual_native_matches_portable(
    monkeypatch,
    batch,
    heads,
    repeats,
    rows,
    dim,
    tokens,
    dtype,
    cache_class,
    with_sinks,
):
    require_tensor_ops()
    cache = cache_class()
    cache.update_and_fetch(
        random((batch, heads, tokens, dim), dtype),
        random((batch, heads, tokens, dim), dtype, 1),
    )
    q = random((batch, heads * repeats, rows, dim), dtype, 2)
    mask = "causal" if rows > 1 else None
    # Large sinks take most of the softmax mass, so a dropped sink fails.
    sinks = mx.linspace(4, 9, heads * repeats) if with_sinks else None
    native = affine4._native_attention(cache, q, *cache.state, dim**-0.5, mask, sinks)
    assert native is not None, "Eligible native attention unexpectedly fell back"
    monkeypatch.setattr(affine4, "_tensor_ops_available", lambda: False)
    monkeypatch.setattr(affine4, "_simd_lanes_as_assumed", lambda: False)
    portable = cache.attention(q, scale=dim**-0.5, mask=mask, sinks=sinks)
    close(native, portable, atol=6e-3 if dtype == mx.bfloat16 else 2e-3)


def _rows_kernel_launches(monkeypatch, verdict):
    require_tensor_ops()
    if not affine4.is_nax_available():
        pytest.skip("The rows kernel needs the tensor unit")
    launches = []
    kernel_for = affine4._mpp_attention_kernel

    def recording(*geometry):
        launches.append(geometry)
        return kernel_for(*geometry)

    monkeypatch.setattr(affine4, "_mpp_attention_kernel", recording)
    monkeypatch.setattr(affine4, "_rows_lanes_as_assumed", lambda dim, bits: True)
    monkeypatch.setattr(affine4, "faster_on_this_gpu", lambda *args: verdict)
    return launches


@pytest.mark.parametrize(
    "cache_class,heads,repeats,rows,dim,tokens,with_sinks",
    [
        (Affine8KVCache, 2, 16, 1, 128, 1000, False),
        (Affine8KVCache, 2, 16, 9, 128, 4100, True),
        (Affine4KVCache, 2, 16, 3, 128, 1500, False),
        (Affine4KVCache, 3, 4, 2, 96, 257, True),
        (Affine8KVCache, 2, 3, 48, 64, 700, False),
    ],
)
def test_rows_kernel_matches_dense_attention(
    monkeypatch, cache_class, heads, repeats, rows, dim, tokens, with_sinks
):
    launches = _rows_kernel_launches(monkeypatch, True)
    cache = cache_class()
    cache.update_and_fetch(
        random((1, heads, tokens, dim), mx.bfloat16),
        random((1, heads, tokens, dim), mx.bfloat16, 1),
    )
    q = random((1, heads * repeats, rows, dim), mx.bfloat16, 2)
    mask = "causal" if rows > 1 else None
    sinks = mx.linspace(4, 9, heads * repeats) if with_sinks else None
    out = affine4._native_attention(cache, q, *cache.state, dim**-0.5, mask, sinks)
    row_groups = -(-repeats * rows // 16)
    assert launches == [
        (dim, repeats, rows, 16, row_groups, 16, 1, heads, cache.key_codec.bits, True)
    ]
    close(out, dense(cache, q, mask, sinks), atol=6e-3)


@pytest.mark.parametrize("cache_class", [BatchAffine4KVCache, BatchAffine8KVCache])
def test_rows_kernel_batch_padding_mask_and_row_ends(monkeypatch, cache_class):
    launches = _rows_kernel_launches(monkeypatch, True)
    cache = cache_class([37, 0])
    cache.update_and_fetch(random((2, 2, 260, 64)), random((2, 2, 260, 64), seed=1))
    mask = cache.make_mask(7) & (mx.arange(267) % 3 != 0)
    cache.update_and_fetch(random((2, 2, 7, 64), seed=3), random((2, 2, 7, 64), seed=4))
    q = random((2, 6, 7, 64), seed=2)
    out = affine4._native_attention(cache, q, *cache.state, 0.125, mask)
    close(out, dense(cache, q, mask))

    ragged = cache_class([0, 0, 0])
    q = _ragged(ragged, 2, 128, 700, 5, [0, 4, 2], 1)
    out = affine4._native_attention(ragged, q, *ragged.state, 128**-0.5, None)
    close(out, _row_reference(ragged, q, ragged._row_ends), atol=4e-3, rtol=4e-3)
    assert [launch[-1] for launch in launches] == [True, True]


def test_rows_kernel_runs_only_where_timed_faster(monkeypatch):
    launches = _rows_kernel_launches(monkeypatch, False)
    cache = Affine8KVCache()
    cache.update_and_fetch(
        random((1, 2, 1000, 128), mx.bfloat16),
        random((1, 2, 1000, 128), mx.bfloat16, 1),
    )
    q = random((1, 32, 3, 128), mx.bfloat16, 2)
    out = affine4._native_attention(cache, q, *cache.state, 128**-0.5, "causal")
    assert launches == [(128, 16, 3, 16, 3, 16, 4, 2, 8, False)]
    close(out, dense(cache, q, "causal"), atol=6e-3)

    def untimed(*args):
        raise AssertionError("wide heads keep the chunked kernel without a timing")

    monkeypatch.setattr(affine4, "faster_on_this_gpu", untimed)
    wide = Affine8KVCache()
    wide.update_and_fetch(
        random((1, 2, 300, 256), mx.bfloat16), random((1, 2, 300, 256), mx.bfloat16, 1)
    )
    q = random((1, 16, 1, 256), mx.bfloat16, 2)
    assert affine4._native_attention(wide, q, *wide.state, 0.0625, None) is not None
    assert launches[-1] == (256, 8, 1, 8, 1, 8, 4, 2, 8, False)


@pytest.mark.parametrize("cache_class", [BatchAffine4KVCache, BatchAffine8KVCache])
@pytest.mark.parametrize("rows", [1, 5])
def test_rows_kernel_left_padding_without_an_array_mask(monkeypatch, cache_class, rows):
    launches = _rows_kernel_launches(monkeypatch, True)
    cache = cache_class([37, 300])
    cache.update_and_fetch(random((2, 2, 700, 64)), random((2, 2, 700, 64), seed=1))
    cache.update_and_fetch(
        random((2, 2, rows, 64), seed=3), random((2, 2, rows, 64), seed=4)
    )
    q = random((2, 6, rows, 64), seed=2)
    mask = "causal" if rows > 1 else None
    out = affine4._native_attention(cache, q, *cache.state, 0.125, mask)
    assert [launch[-1] for launch in launches] == [True]
    padded = create_causal_mask(rows, offset=700, left_padding=cache.left_padding)
    close(out, dense(cache, q, padded), 4e-3, 4e-3)


@pytest.mark.parametrize("cache_class", [Affine4KVCache, Affine8KVCache])
def test_rows_kernel_large_queries_and_value_scales(monkeypatch, cache_class):
    launches = _rows_kernel_launches(monkeypatch, True)
    keys = random((1, 2, 1000, 128), mx.bfloat16)
    cache = cache_class()
    cache.update_and_fetch(keys, random((1, 2, 1000, 128), mx.bfloat16, 1))
    q = mx.full((1, 32, 3, 128), 1e6, mx.bfloat16)
    out = affine4._native_attention(cache, q, *cache.state, 128**-0.5, "causal")
    close(out, dense(cache, q, "causal"), atol=0.02)

    large = cache_class()
    large.update_and_fetch(keys, random((1, 2, 1000, 128), mx.bfloat16, 1) * 1e30)
    q = random((1, 32, 3, 128), mx.bfloat16, 2)
    out = affine4._native_attention(large, q, *large.state, 128**-0.5, "causal")
    assert [launch[-1] for launch in launches] == [True, True]
    close(out, dense(large, q, "causal"), atol=6e27, rtol=3e-3)


@pytest.mark.parametrize(
    "broken,repeats,kernels",
    [
        ("_MPP_ROWS_SOURCE", 5, [True, False, False, False]),
        ("_MPP_ATTENTION_SOURCE", 7, [True, False, True, True]),
    ],
)
def test_kernel_that_cannot_compile_leaves_the_other_kernel(
    monkeypatch, broken, repeats, kernels
):
    launches = _rows_kernel_launches(monkeypatch, None)
    monkeypatch.setattr(affine4, "faster_on_this_gpu", gpu_timing.faster_on_this_gpu)
    monkeypatch.setattr(affine4, "_NATIVE_LAUNCHABLE", {})
    monkeypatch.setattr(affine4, broken, "undefined_symbol;")
    cache = Affine8KVCache()
    cache.update_and_fetch(
        random((1, 3, 700, 96), mx.bfloat16), random((1, 3, 700, 96), mx.bfloat16, 1)
    )
    q = random((1, 3 * repeats, 2, 96), mx.bfloat16, 2)
    expected = dense(cache, q, "causal")

    def no_dequantize(*args, **kwargs):
        raise AssertionError("attention dequantized the whole cache")

    monkeypatch.setattr(Affine4Codec, "dequantize_rotated", no_dequantize)
    for _ in range(2):
        close(cache.attention(q, scale=96**-0.5, mask="causal"), expected, atol=6e-3)
    assert [launch[-1] for launch in launches] == kernels


@pytest.mark.parametrize(
    "cache_class,dim,shift,kernels",
    [
        (Affine8KVCache, 128, 0, [True, True]),
        (Affine4KVCache, 96, 0, [True, True]),
        (Affine8KVCache, 128, 1, [True, False]),
    ],
)
def test_rows_kernel_runs_only_with_the_lane_layout_it_assumes(
    monkeypatch, cache_class, dim, shift, kernels
):
    checked = affine4._rows_lanes_as_assumed.__wrapped__
    launches = _rows_kernel_launches(monkeypatch, True)
    kernel_for = affine4._mpp_attention_kernel

    def shifted(*geometry):
        kernel = kernel_for(*geometry)

        def launch(**kwargs):
            owned, *rest = kernel(**kwargs)
            if ("LaneLayout", True) in kwargs["template"]:
                owned = mx.roll(owned, shift, axis=0)
            return [owned, *rest]

        return launch

    monkeypatch.setattr(affine4, "_mpp_attention_kernel", shifted)
    monkeypatch.setattr(affine4, "_rows_lanes_as_assumed", checked)
    cache = cache_class()
    cache.update_and_fetch(
        random((1, 2, 1000, dim), mx.bfloat16),
        random((1, 2, 1000, dim), mx.bfloat16, 1),
    )
    q = random((1, 8, 3, dim), mx.bfloat16, 2)
    out = affine4._native_attention(cache, q, *cache.state, dim**-0.5, "causal")
    assert [launch[-1] for launch in launches] == kernels
    close(out, dense(cache, q, "causal"), atol=6e-3)


@pytest.mark.parametrize(
    "cache_class,codec_class,packed_code,decoded_code,tokens",
    [
        (Affine4KVCache, Affine4Codec, 0x88888888, -8.0, 24576),
        (Affine4KVCache, Affine4Codec, 0x88888888, -8.0, 24832),
        (Affine8KVCache, Affine8Codec, 0x80808080, -128.0, 1536),
        (Affine8KVCache, Affine8Codec, 0x80808080, -128.0, 1537),
    ],
)
def test_native_long_uniform_attention_stays_finite(
    cache_class, codec_class, packed_code, decoded_code, tokens
):
    require_tensor_ops()
    heads, dim = 64, 32
    cache = cache_class()
    cache.key_codec = codec_class(dim, 0)
    cache.value_codec = codec_class(dim, 1)
    scales = mx.ones((1, heads, tokens))
    packed_width = dim // cache.key_codec.values_per_word
    keys = TurboQuantMSEState(
        scales, mx.zeros((1, heads, tokens, packed_width), mx.uint32)
    )
    values = TurboQuantMSEState(
        scales,
        mx.full((1, heads, tokens, packed_width), packed_code, mx.uint32),
    )
    queries = mx.zeros((1, heads, 1, dim), mx.bfloat16)
    output = affine4._native_attention(cache, queries, keys, values, dim**-0.5, None)
    assert output is not None
    assert mx.all(mx.isfinite(output)).item()
    expected = cache.value_codec._rotate_inverse(
        mx.full(queries.shape, decoded_code)
    )
    close(output, expected.astype(queries.dtype), atol=0.02)


@pytest.mark.parametrize(
    "dim,repeats,rows,mask,force_fused,cache_class",
    [
        (72, 4, 33, "causal", True, Affine8KVCache),
        (96, 4, 33, "causal", True, Affine4KVCache),
        (256, 6, 5, "causal", True, Affine4KVCache),
        (256, 6, 6, "causal", None, Affine8KVCache),
        (80, 4, 8, "causal", None, Affine8KVCache),
        (80, 4, 9, None, True, Affine4KVCache),
    ],
)
def test_bf16_prefill_forces_fused_sdpa_only_where_supported(
    monkeypatch, dim, repeats, rows, mask, force_fused, cache_class
):
    if not mx.metal.is_available():
        pytest.skip("Fused prefill requires Metal")
    cache = cache_class()
    cache.update_and_fetch(
        random((1, 2, 513, dim), mx.bfloat16),
        random((1, 2, 513, dim), mx.bfloat16, 1),
    )
    queries = random((1, 2 * repeats, rows, dim), mx.bfloat16, 2)
    # Keep decode-sized rows off the TensorOps kernel.
    monkeypatch.setattr(affine4, "_tensor_ops_available", lambda: False)
    original = mx.fast.scaled_dot_product_attention
    calls = []

    def capture(q, k, v, **kwargs):
        calls.append((q.dtype, k.dtype, kwargs.get("force_fused")))
        return original(q, k, v, **kwargs)

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", capture)
    output = cache.attention(queries, scale=dim**-0.5, mask=mask)
    assert calls == [(mx.bfloat16, mx.bfloat16, force_fused)]
    close(output, dense(cache, queries, mask), atol=8e-3, rtol=8e-3)


def test_final_layer_prefill_output_stays_lazy(monkeypatch):
    if not mx.metal.is_available():
        pytest.skip("Fused prefill requires Metal")
    dim = 128
    cache = Affine8KVCache()
    cache.update_and_fetch(
        random((1, 2, 513, dim), mx.bfloat16),
        random((1, 2, 513, dim), mx.bfloat16, 1),
    )
    queries = random((1, 16, 64, dim), mx.bfloat16, 2)
    eager = cache.attention(queries, scale=dim**-0.5, mask="causal")
    evaluations = []
    original = mx.eval

    def count(*args, **kwargs):
        evaluations.append(len(args))
        return original(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", count)
    cache.final_layer = True
    lazy = cache.attention(queries, scale=dim**-0.5, mask="causal")
    assert evaluations == []
    assert mx.array_equal(lazy, eager).item()


@pytest.mark.parametrize(
    "heads,tokens,rows,evaluated",
    [(2, 100, 9, []), (4, 255, 1, []), (5, 255, 1, [1, 1])],
)
def test_attention_stays_lazy_up_to_one_mebibyte_of_unpacked_kv(
    monkeypatch, heads, tokens, rows, evaluated
):
    dim = 128
    cache = Affine8KVCache()
    cache.update_and_fetch(
        random((1, heads, tokens, dim), mx.bfloat16),
        random((1, heads, tokens, dim), mx.bfloat16, 1),
    )
    queries = random((1, heads * 16, rows, dim), mx.bfloat16, 2)
    mask = "causal" if rows > 1 else None
    expected = dense(cache, queries, mask)
    cache.attention(queries, scale=dim**-0.5, mask=mask)
    evaluations = []
    original = mx.eval

    def count(*args, **kwargs):
        evaluations.append(len(args))
        return original(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", count)
    output = cache.attention(queries, scale=dim**-0.5, mask=mask)
    assert evaluations == evaluated
    monkeypatch.undo()
    close(output, expected, atol=8e-3, rtol=8e-3)


@pytest.mark.parametrize(
    "dim,repeats,rows,mask,force_fused,cache_class",
    [
        (128, 8, 33, "causal", True, Affine8KVCache),
        (64, 4, 33, None, True, Affine4KVCache),
        (80, 4, 8, "causal", None, Affine8KVCache),
    ],
)
def test_bf16_prefill_with_sinks_keeps_sinks(
    monkeypatch, dim, repeats, rows, mask, force_fused, cache_class
):
    # Models with attention sinks used to skip this branch and dequantize the whole
    # cache to fp32 per chunk; the portable fallback inside it also dropped the sinks.
    if not mx.metal.is_available():
        pytest.skip("Fused prefill requires Metal")
    cache = cache_class()
    cache.update_and_fetch(
        random((1, 2, 513, dim), mx.bfloat16),
        random((1, 2, 513, dim), mx.bfloat16, 1),
    )
    queries = random((1, 2 * repeats, rows, dim), mx.bfloat16, 2)
    # Large sinks take most of the softmax mass, so a dropped sink fails.
    sinks = mx.linspace(4, 9, 2 * repeats)
    monkeypatch.setattr(affine4, "_tensor_ops_available", lambda: False)
    monkeypatch.setattr(affine4, "_simd_lanes_as_assumed", lambda: False)
    original = mx.fast.scaled_dot_product_attention
    calls = []

    def capture(q, k, v, **kwargs):
        calls.append(
            (
                q.dtype,
                k.dtype,
                kwargs.get("force_fused"),
                kwargs.get("sinks") is not None,
            )
        )
        return original(q, k, v, **kwargs)

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", capture)
    output = cache.attention(queries, scale=dim**-0.5, mask=mask, sinks=sinks)
    assert calls == [(mx.bfloat16, mx.bfloat16, force_fused, True)]
    close(output, dense(cache, queries, mask, sinks), atol=8e-3, rtol=8e-3)


@pytest.mark.parametrize("cache_class", [BatchAffine4KVCache, BatchAffine8KVCache])
def test_unpadded_batch_keeps_string_mask(cache_class):
    cache = cache_class([0, 0])
    assert cache._attention_mask("causal", 5, 40) == "causal"
    assert cache._attention_mask(None, 5, 40) is None
    padded = cache_class([3, 0])
    assert isinstance(padded._attention_mask("causal", 5, 40), mx.array)


@pytest.mark.parametrize("magnitude", [60000, 1e6])
@pytest.mark.parametrize("cache_class", [Affine4KVCache, Affine8KVCache])
def test_native_large_queries(magnitude, cache_class):
    require_tensor_ops()
    cache = cache_class()
    cache.update_and_fetch(random((1, 2, 257, 64)), random((1, 2, 257, 64), seed=1))
    q = mx.full((1, 8, 1, 64), magnitude, mx.bfloat16)
    output = affine4._native_attention(cache, q, *cache.state, 0.125, None)
    assert output is not None
    close(output, dense(cache, q), atol=0.02)


def test_supplied_strided_states():
    require_tensor_ops()
    cache = Affine4KVCache()
    cache.update_and_fetch(random((1, 2, 520, 64)), random((1, 2, 520, 64), seed=1))
    states = tuple(
        TurboQuantMSEState(s.norms[:, :, ::2], s.indices[:, :, ::2, :])
        for s in cache.state
    )
    q = random((1, 8, 1, 64), seed=2)
    close(cache.attention(q, *states, scale=0.125), dense(cache, q, states=states))


def test_from_cache_trim_and_batch_lifecycle():
    singles = []
    for length in (3, 7, 0):
        raw = KVCache()
        if length:
            raw.update_and_fetch(random((1, 2, length, 63)), random((1, 2, length, 79)))
        singles.append(Affine4KVCache.from_cache(raw, seed=11))
    clone = Affine4KVCache.from_cache(singles[1], seed=11)
    assert clone.trim(2) == 2
    assert singles[1].offset == 7
    batch = singles[0].merge(singles)
    assert type(batch) is BatchAffine4KVCache
    for i, single in enumerate(singles):
        extracted = batch.extract(i)
        assert type(extracted) is Affine4KVCache
        assert extracted.offset == single.offset
        if single.offset:
            close(extracted.dequantize()[0], single.dequantize()[0], 0, 0)
    batch.filter(mx.array([0, 2]))
    batch.update_and_fetch(random((2, 2, 1, 63)), random((2, 2, 1, 79)))
    assert batch.extract(0).offset == 4
    batch.extend(BatchAffine4KVCache.merge([clone]))
    assert batch.extract(2).offset == 5


@pytest.mark.parametrize("rows", [1, 3, 7])
def test_batch_native_standard_mask_and_padding(monkeypatch, rows):
    require_tensor_ops()
    cache = BatchAffine4KVCache([37, 0])
    cache.update_and_fetch(random((2, 2, 260, 64)), random((2, 2, 260, 64), seed=1))
    mask = cache.make_mask(rows)
    assert mask is None or isinstance(mask, mx.array) or mask == "causal"
    cache.update_and_fetch(random((2, 2, rows, 64)), random((2, 2, rows, 64), seed=3))
    q = random((2, 6, rows, 64), seed=2)
    native = affine4._native_attention(cache, q, *cache.state, 0.125, mask)
    assert native is not None
    monkeypatch.setattr(affine4, "_tensor_ops_available", lambda: False)
    close(native, cache.attention(q, scale=0.125, mask=mask))
    arbitrary = mask & (mx.arange(260 + rows) % 3 != 0)
    close(cache.attention(q, scale=0.125, mask=arbitrary), dense(cache, q, arbitrary))


@pytest.mark.parametrize("cache_class", [BatchAffine4KVCache, BatchAffine8KVCache])
@pytest.mark.parametrize("rows", [1, 3])
def test_left_padded_batch_verify_uses_affine_attention(monkeypatch, cache_class, rows):
    """Batched decode and MTP verify must not dequantize the whole history."""
    pads = [0, 250, 590]
    cache = cache_class(pads)
    cache.update_and_fetch(random((3, 2, 600, 64)), random((3, 2, 600, 64), seed=1))
    keys, values = cache.update_and_fetch(
        random((3, 2, rows, 64), seed=3), random((3, 2, rows, 64), seed=4)
    )
    q = random((3, 6, rows, 64), seed=2)
    mask = create_causal_mask(rows, offset=600, left_padding=cache.left_padding)
    expected = dense(cache, q, mask)

    def no_dequantize(*args, **kwargs):
        raise AssertionError("affine verify dequantized the full history")

    monkeypatch.setattr(cache, "dequantize", no_dequantize)
    out = turboquant_attention._left_padded_batch_attention(
        cache, q, keys, values, 0.125, mask
    )
    assert out is not None
    close(out, expected, 4e-3, 4e-3)


@pytest.mark.parametrize("rows", [1, 3, 16, 22])
def test_affine8_without_tensor_ops_keeps_history_packed(monkeypatch, rows):
    if not mx.metal.is_available():
        pytest.skip("This path uses Metal simdgroup matrices")
    cache = BatchAffine8KVCache([0, 0, 0])
    q = _ragged(cache, 2, 128, 2100, 5, [0, 4, 2], rows)
    expected = _row_reference(cache, q, cache._row_ends, causal=rows > 1)
    monkeypatch.setattr(affine4, "_tensor_ops_available", lambda: False)

    def no_unpack(*args, **kwargs):
        raise AssertionError("affine8 materialized the full key or value bank")

    monkeypatch.setattr(Affine8Codec, "dequantize_rotated", no_unpack)
    mask = "causal" if rows > 1 else None
    close(cache.attention(q, scale=128**-0.5, mask=mask), expected, 4e-3, 4e-3)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("rows", [5, 48])
def test_affine8_simd_strided_codes_mask_and_sinks(dtype, rows):
    if not mx.metal.is_available() or not affine4._simd_lanes_as_assumed():
        pytest.skip("Requires the 8x8 simdgroup matrix layout")
    cache = Affine8KVCache()
    q = random((1, 32, rows, 128), dtype, 9)
    cache.update_and_fetch(
        random((1, 2, 2049, 128), dtype),
        random((1, 2, 2049, 128), dtype, 1),
    )
    keys, values = map(cache._unwrap, cache.state)
    mask = mx.broadcast_to(mx.arange(2049) % 3 != 1, (rows, 2049))
    sinks = mx.linspace(4, 9, 32)
    k, v = cache.dequantize()
    expected = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32), k, v, scale=128**-0.5, mask=mask, sinks=sinks
    )

    def strided(state):
        codes = mx.stack([state.indices, mx.zeros_like(state.indices)], axis=-1)
        codes = codes.reshape(*state.indices.shape[:-1], -1)[..., ::2]
        return TurboQuantMSEState(norms=state.norms, indices=codes)

    out = affine4._native_attention(
        cache, q, strided(keys), strided(values), 128**-0.5, mask, sinks, simd=True
    )
    assert out is not None
    close(out, expected, 4e-3, 4e-3)


@pytest.mark.parametrize("hidden", [False, True])
def test_affine8_packed_verify_without_tensor_ops(monkeypatch, hidden):
    if not mx.metal.is_available():
        pytest.skip("Metal is unavailable")

    def spread(*args):
        raise AssertionError("Packed verification expanded into a masked block")

    monkeypatch.setattr(affine4, "_tensor_ops_available", lambda: False)
    cache = BatchAffine8KVCache([0, 17])
    shape = (2, 2, 545, 128)
    cache.update_and_fetch(random(shape, seed=1), random(shape, seed=2))
    q = random((5, 32, 1, 128), mx.bfloat16, 3)
    spans = mx.array(
        [
            [17, 544, 1, 2 if hidden else 0],
            [0, 545, 0, 0],
            [0, 543, 0, 6 if hidden else 0],
            [17, 513, 1, 4 if hidden else 0],
            [17, 512, 1, 0],
        ],
        dtype=mx.int32,
    )
    keys, values = cache.dequantize()
    banks = spans[:, 2]
    want = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32),
        keys[banks],
        values[banks],
        scale=128**-0.5,
        mask=RowLayout.seen(spans, shape[2])[:, None, None, :],
    )
    got = cache.attend_rows(
        q, *cache.state, 128**-0.5, spans, SimpleNamespace(spread=spread)
    )
    close(got, want, 4e-3, 4e-3)


def test_affine8_simd_falls_back_on_unknown_lane_layout(monkeypatch):
    cache = Affine8KVCache()
    cache.update_and_fetch(random((1, 2, 513, 128)), random((1, 2, 513, 128), seed=1))
    q = random((1, 32, 1, 128), seed=2)
    k, v = cache.dequantize()
    ref = mx.fast.scaled_dot_product_attention(q.astype(mx.float32), k, v, scale=0.1)
    monkeypatch.setattr(affine4, "_tensor_ops_available", lambda: False)
    monkeypatch.setattr(affine4, "_simd_lanes_as_assumed", lambda: False)
    close(cache.attention(q, scale=0.1), ref)


@pytest.mark.parametrize(
    "requests,tokens,packed", [(1, 512, False), (1, 513, True), (3, 200, False)]
)
def test_affine8_without_tensor_ops_packs_rows_past_the_lazy_unpack(
    monkeypatch, requests, tokens, packed
):
    if not mx.metal.is_available() or not affine4._simd_lanes_as_assumed():
        pytest.skip("Requires the 8x8 simdgroup matrix layout")
    monkeypatch.setattr(affine4, "_NATIVE_LAUNCHABLE", {"a failed launch": False})
    monkeypatch.setattr(affine4, "_MPP_ATTENTION_SOURCE", "undefined_symbol;")
    monkeypatch.setattr(affine4, "is_nax_available", lambda: False)
    uncached = affine4._mpp_attention_kernel.__wrapped__
    monkeypatch.setattr(affine4, "_mpp_attention_kernel", uncached)
    unpacked = []
    dequantize = Affine8Codec.dequantize_rotated

    def recording(*args):
        unpacked.append(1)
        return dequantize(*args)

    cache = BatchAffine8KVCache([0] * requests)
    shape = (requests, 2, tokens, 128)
    cache.update_and_fetch(random(shape), random(shape, seed=1))
    q = random((requests, 32, 1, 128), mx.bfloat16, 2)
    want = dense(cache, q)
    monkeypatch.setattr(Affine8Codec, "dequantize_rotated", recording)
    close(cache.attention(q, scale=128**-0.5), want, 4e-3, 4e-3)
    assert bool(unpacked) != packed
    assert cache.attends_rows() == packed


def test_first_native_compile_failure_uses_portable_attention(monkeypatch):
    """Systems without TensorOps fail the first launch, not the request."""
    if not affine4._tensor_ops_available():
        pytest.skip("Native lazy failures require Metal")
    cache = Affine4KVCache()
    keys = random((1, 2, 257, 64))
    cache.update_and_fetch(keys, random((1, 2, 257, 64), seed=1))
    monkeypatch.setattr(affine4, "_NATIVE_LAUNCHABLE", {})
    kernel = mx.fast.metal_kernel(
        name="affine4_bad_attention",
        input_names=["x"],
        output_names=["y"],
        source="undefined_symbol;",
    )

    def launch(**kwargs):
        return tuple(
            kernel(
                inputs=[keys],
                output_shapes=[shape],
                output_dtypes=[mx.float32],
                grid=(1, 1, 1),
                threadgroup=(1, 1, 1),
            )[0]
            for shape in kwargs["output_shapes"]
        )

    monkeypatch.setattr(affine4, "_mpp_attention_kernel", lambda *args: launch)
    q = random((1, 8, 1, 64), seed=2)
    close(cache.attention(q, scale=0.125), dense(cache, q))
    assert False in affine4._NATIVE_LAUNCHABLE.values()


def test_first_native_command_buffer_error_propagates(monkeypatch):
    """A GPU fault during the launch check is not a missing kernel."""
    if not affine4._tensor_ops_available():
        pytest.skip("Native lazy failures require Metal")
    cache = Affine4KVCache()
    keys = random((1, 2, 257, 64))
    cache.update_and_fetch(keys, keys)
    q = random((1, 8, 1, 64), seed=2)
    mx.eval(cache.state, q)
    monkeypatch.setattr(affine4, "_NATIVE_LAUNCHABLE", {})
    real_eval = mx.eval
    calls = []

    def failing_once(*args):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("[METAL] Command buffer execution failed: test")
        return real_eval(*args)

    monkeypatch.setattr(affine4.mx, "eval", failing_once)
    with pytest.raises(RuntimeError, match="Command buffer execution failed"):
        cache.attention(q, scale=0.125)
    assert not affine4._NATIVE_LAUNCHABLE


@pytest.mark.parametrize(
    "dim,shape,dtype,codec_class",
    [
        (1, (), mx.float32, Affine4Codec),
        (7, (3,), mx.bfloat16, Affine8Codec),
        (63, (2, 3, 9), mx.float32, Affine8Codec),
        (80, (), mx.bfloat16, Affine4Codec),
        (128, (3,), mx.float32, Affine4Codec),
        (257, (2, 3, 9), mx.bfloat16, Affine8Codec),
    ],
)
def test_fused_rotated_dequantize_arbitrary_dimensions(
    dim, shape, dtype, codec_class
):
    if not mx.metal.is_available():
        pytest.skip("Fused unpack requires Metal")
    codec = codec_class(dim)
    state = codec.quantize(random((*shape, dim), mx.float32))
    reference = codec._codes(state) * state.norms[..., None]
    close(codec.dequantize_rotated(state, dtype), reference.astype(dtype), 0, 0)
    signature = (
        (dim, max(1, len(shape)), mx.float32, dtype)
        if codec.bits == 4
        else (dim, codec.bits, max(1, len(shape)), mx.float32, dtype)
    )
    assert affine4._DEQUANTIZE_LAUNCHABLE[signature] is True


def test_fused_rotated_dequantize_strides():
    codec = Affine4Codec(79)
    state = codec.quantize(random((2, 3, 19, 79)))
    indices = mx.stack((state.indices, mx.zeros_like(state.indices)), axis=-1)
    indices = indices.reshape(2, 3, 19, -1)[..., ::2]
    state = TurboQuantMSEState(state.norms[:, ::2, ::3], indices[:, ::2, ::3])
    close(
        codec.dequantize_rotated(state),
        codec._codes(state) * state.norms[..., None],
        0,
        0,
    )


def test_cpu_stream_uses_portable_operations(monkeypatch):
    def no_metal(*args, **kwargs):
        pytest.fail("CPU execution invoked a Metal kernel")

    monkeypatch.setattr(mx.fast, "metal_kernel", no_metal)
    monkeypatch.setattr(affine4, "_fused_quantize_kernel", no_metal)
    monkeypatch.setattr(affine4, "_dequantize_rotated_kernel", no_metal)
    monkeypatch.setattr(affine4, "_mpp_attention_kernel", no_metal)
    with mx.stream(mx.cpu):
        cache = Affine4KVCache()
        cache.update_and_fetch(random((1, 2, 257, 64)), random((1, 2, 257, 79)))
        queries = random((1, 6, 1, 64))
        close(cache.attention(queries, scale=0.125), dense(cache, queries))
        assert mx.all(mx.isfinite(cache.dequantize()[1])).item()


@pytest.mark.parametrize(
    "mask_kind,batched,with_sinks",
    [
        ("none", False, True),
        ("causal", True, False),
        ("head", False, False),
        ("broadcast", True, True),
        ("tokens", False, True),
        ("false", True, False),
        ("infinity", False, False),
        ("additive", True, True),
    ],
)
def test_bounded_prefill_preserves_masks_and_sinks(
    monkeypatch, mask_kind, batched, with_sinks
):
    cache = BatchAffine4KVCache([3, 0]) if batched else Affine4KVCache()
    cache.update_and_fetch(random((2, 2, 23, 63)), random((2, 2, 23, 79)))
    q = random((2, 6, 7, 63), seed=2)
    masks = {
        "none": None,
        "causal": "causal",
        "head": random((2, 6, 7, 23), seed=3) > 0,
        "broadcast": mx.arange(23)[None, None, None, :] >= 8,
        "tokens": mx.arange(23) >= 8,
        "false": mx.zeros((7, 23), mx.bool_),
        "infinity": mx.full((7, 23), -float("inf")),
        "additive": random((2, 6, 7, 23), mx.float32, seed=4),
    }
    mask = masks[mask_kind]
    sinks = random((6,), mx.float32, seed=5) if with_sinks else None
    expected = cache.attention(q, scale=63**-0.5, mask=mask, sinks=sinks)
    mx.eval(expected)
    monkeypatch.setattr(affine4, "_MAX_SCORE_ELEMENTS", 2 * 6 * 23 * 3)
    original = mx.fast.scaled_dot_product_attention
    query_lengths = []

    def record(queries, *args, **kwargs):
        query_lengths.append(queries.shape[-2])
        return original(queries, *args, **kwargs)

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", record)
    close(cache.attention(q, scale=63**-0.5, mask=mask, sinks=sinks), expected, 3e-3)
    assert query_lengths == [3, 3, 1]


@pytest.mark.parametrize(
    "cache_class,rows", [(Affine4KVCache, 16), (Affine8KVCache, 1)]
)
def test_portable_attention_peak_is_bounded_across_layers(
    monkeypatch, cache_class, rows
):
    if not mx.metal.is_available():
        pytest.skip("Peak allocation tracking requires Metal")
    monkeypatch.setattr(affine4, "_tensor_ops_available", lambda: False)
    monkeypatch.setattr(affine4, "_simd_lanes_as_assumed", lambda: False)
    source = cache_class()
    source.update_and_fetch(
        random((1, 4, 8192, 128), mx.bfloat16),
        random((1, 4, 8192, 128), mx.bfloat16, seed=1),
    )
    mx.eval(source.state)
    caches = [cache_class.from_state(source.state, source.meta_state) for _ in range(16)]
    output = random((1, 16, rows, 128), mx.bfloat16, seed=2)
    mx.eval(output, *[part for cache in caches for state in cache.state for part in state])
    mx.synchronize()
    mx.clear_cache()
    baseline = mx.get_active_memory()
    mx.reset_peak_memory()
    for cache in caches:
        output = cache.attention(
            output,
            scale=128**-0.5,
            mask="causal" if rows > 1 else None,
        )
    mx.eval(output)
    temporary = mx.get_peak_memory() - baseline
    assert temporary < 80 * 1024**2, (
        f"{cache_class.__name__} allocated {temporary / 1024**2:.1f} MiB "
        f"for {rows}-row attention"
    )
    assert mx.all(mx.isfinite(output)).item()


def test_bounded_prefill_peak_memory():
    if not mx.metal.is_available():
        pytest.skip("Peak allocation tracking requires Metal")
    cache = Affine4KVCache()
    cache.update_and_fetch(
        random((1, 4, 32768, 256)), random((1, 4, 32768, 256), seed=1)
    )
    queries = random((1, 24, 256, 256), seed=2)
    mx.eval(queries, cache.state)
    mx.synchronize()
    mx.clear_cache()
    baseline = mx.get_active_memory()
    mx.reset_peak_memory()
    output = cache.attention(queries, scale=256**-0.5, mask="causal")
    mx.eval(output)
    temporary = mx.get_peak_memory() - baseline
    assert temporary < 600 * 1024**2, f"Prefill allocated {temporary / 1024**2:.1f} MiB"
    assert mx.all(mx.isfinite(output)).item()


def test_batch_left_padding_is_read_from_the_device_once_per_assignment(monkeypatch):
    reads = []
    real_any = mx.any
    monkeypatch.setattr(mx, "any", lambda *a, **k: reads.append(1) or real_any(*a, **k))
    cache = BatchAffine8KVCache([0, 0])

    for _ in range(3):
        assert cache._attention_mask(None, 1, 16) is None
    assert len(reads) == 1

    cache.left_padding += mx.array([3, 0])
    mask = cache._attention_mask(None, 1, 16)
    assert len(reads) == 2
    assert mask[:, 0, 0, :].tolist() == [[False] * 3 + [True] * 13, [True] * 16]


def _row_reference(cache, queries, ends, causal=False):
    """Dense fp32 attention of each row over its own first ``ends[b]`` columns."""
    keys, values = cache.dequantize()
    return mx.concatenate(
        [
            mx.fast.scaled_dot_product_attention(
                queries[b : b + 1].astype(mx.float32),
                keys[b : b + 1, :, :end],
                values[b : b + 1, :, :end],
                scale=queries.shape[-1] ** -0.5,
                mask="causal" if causal else None,
            )
            for b, end in enumerate(ends)
        ]
    )


def _ragged(cache, heads, dim, prefix, block, drops, appended):
    """Append ``prefix`` and a verify ``block``, trim ``drops``, then append."""
    rows = len(drops)
    for length, seed in ((prefix, 0), (block, 2)):
        cache.update_and_fetch(
            random((rows, heads, length, dim), mx.bfloat16, seed),
            random((rows, heads, length, dim), mx.bfloat16, seed + 1),
        )
    cache.trim_rows(drops)
    cache.update_and_fetch(
        random((rows, heads, appended, dim), mx.bfloat16, 4),
        random((rows, heads, appended, dim), mx.bfloat16, 5),
    )
    return random((rows, heads * 6, appended, dim), mx.bfloat16, 6)


@pytest.mark.parametrize("cache_class", [BatchAffine4KVCache, BatchAffine8KVCache])
@pytest.mark.parametrize("dim,heads", [(64, 2), (256, 4)])
def test_trim_rows_then_unmasked_decode_stops_at_row_ends(cache_class, dim, heads):
    require_tensor_ops()
    cache = cache_class([0, 0, 0])
    q = _ragged(cache, heads, dim, 700, 5, [0, 4, 2], 1)
    assert cache._row_ends == [706, 702, 704]
    out = affine4._native_attention(cache, q, *cache.state, dim**-0.5, None)
    assert out is not None
    close(out, _row_reference(cache, q, cache._row_ends), atol=4e-3, rtol=4e-3)


@pytest.mark.parametrize("tokens,native", [(100, True), (700, False)])
@pytest.mark.parametrize("rows", [1, 4])
def test_trim_rows_then_attention_without_native_kernel(
    tokens, native, rows, monkeypatch
):
    if not native:
        monkeypatch.setattr(affine4, "_tensor_ops_available", lambda: False)
    cache = BatchAffine8KVCache([0, 0, 0])
    q = _ragged(cache, 4, 256, tokens, 5, [0, 4, 2], rows)
    out = cache.attention(q, scale=256**-0.5, mask="causal" if rows > 1 else None)
    ref = _row_reference(cache, q, cache._row_ends, causal=rows > 1)
    close(out, ref, atol=4e-3, rtol=4e-3)


def test_trim_rows_then_causal_verify_block():
    require_tensor_ops()
    cache = BatchAffine8KVCache([0, 0])
    for length, seed in ((600, 0), (3, 2)):
        cache.update_and_fetch(
            random((2, 4, length, 256), mx.bfloat16, seed),
            random((2, 4, length, 256), mx.bfloat16, seed + 1),
        )
    cache.trim_rows([2, 0])
    mask = cache.make_mask(4)
    cache.update_and_fetch(
        random((2, 4, 4, 256), mx.bfloat16, 4), random((2, 4, 4, 256), mx.bfloat16, 5)
    )
    q = random((2, 24, 4, 256), mx.bfloat16, 6)
    ref = _row_reference(cache, q, cache._row_ends, causal=True)
    for m in ("causal", mask):
        out = affine4._native_attention(cache, q, *cache.state, 256**-0.5, m)
        assert out is not None
        close(out, ref, atol=4e-3, rtol=4e-3)


def test_trim_rows_keeps_each_row_through_filter_and_extend():
    def kv(rows, length, seed):
        shape = (rows, 2, length, 32)
        return random(shape, seed=seed), random(shape, seed=seed + 100)

    singles, references = [], []
    for row, length in enumerate((5, 9, 7)):
        keys, values = kv(1, length, row)
        for target in (singles, references):
            cache = Affine8KVCache()
            cache.update_and_fetch(keys, values)
            target.append(cache)
    batch = Affine8KVCache.merge(singles)
    for cycle, drops in enumerate(([3, 0, 2], [1, 1, 1], [0, 3, 1], [2, 0, 0])):
        keys, values = kv(3, 4, 10 + cycle)
        batch.update_and_fetch(keys, values)
        batch.trim_rows(drops)
        for row, drop in enumerate(drops):
            references[row].update_and_fetch(
                keys[row : row + 1, :, : 4 - drop], values[row : row + 1, :, : 4 - drop]
            )

    def same(row, reference):
        return all(
            mx.array_equal(got.norms, want.norms).item()
            and mx.array_equal(got.indices, want.indices).item()
            for got, want in zip(batch.extract(row).state, reference.state)
        )

    assert batch._row_ends is not None
    assert all(same(row, reference) for row, reference in enumerate(references))
    batch.filter([2, 0])
    assert same(0, references[2]) and same(1, references[0])
    joiner = Affine8KVCache()
    joiner.update_and_fetch(*kv(1, 6, 7))
    batch.extend(Affine8KVCache.merge([joiner]))
    assert batch._row_ends is None
    assert same(0, references[2]) and same(1, references[0]) and same(2, joiner)


@pytest.mark.parametrize("cache_class", [Affine4KVCache, Affine8KVCache])
@pytest.mark.parametrize("kernel", ["rows", "chunks", None])
def test_packed_rows_match_a_masked_block(monkeypatch, cache_class, kernel):
    if kernel:
        launches = _rows_kernel_launches(monkeypatch, kernel == "rows")
    else:
        monkeypatch.setattr(affine4, "_tensor_ops_available", lambda: False)
    heads, dim, cap = 2, 128, 5

    def kv(rows, length, seed):
        shape = (rows, heads, length, dim)
        return random(shape, mx.bfloat16, seed), random(shape, mx.bfloat16, seed + 1)

    def batch_of(*lengths):
        singles = [cache_class() for _ in lengths]
        for seed, (single, length) in enumerate(zip(singles, lengths)):
            single.update_and_fetch(*kv(1, length, 2 * seed))
        return cache_class.merge(singles)

    def step(counts, kept, seed):
        layout = RowLayout(
            mx.array([row for row, n in enumerate(counts) for _ in range(n)]),
            mx.array([depth for n in counts for depth in range(n)]),
            len(counts),
            cap,
        )
        keys, values = kv(len(counts), cap, seed)
        queries = random((len(counts), 32, cap, dim), mx.bfloat16, seed + 2)
        mask = masked.make_mask(cap)
        states = masked.update_and_fetch(keys, values)
        want = masked.attention(queries, *states, dim**-0.5, mask)
        masked.trim_rows([cap - count for count in kept])

        spans = layout.spans(*packed.open_rows(cap), None)
        rows = [layout.pack(x.transpose(0, 2, 1, 3)) for x in (keys, values, queries)]
        states = packed.append_rows(*rows[:2], layout)
        got = packed.attend_rows(
            rows[2][:, :, None], *states, dim**-0.5, spans, layout
        )
        close(got[:, :, 0], layout.pack(want.transpose(0, 2, 1, 3)), 4e-3, 4e-3)
        packed.commit_rows(kept)
        assert packed.offset.tolist() == masked.offset.tolist()
        assert packed._ends() == masked._ends()
        for row in range(len(counts)):
            pairs = zip(packed.extract(row).state, masked.extract(row).state)
            for state, reference in pairs:
                assert mx.array_equal(state.norms, reference.norms).item()
                assert mx.array_equal(state.indices, reference.indices).item()

    packed, masked = (batch_of(190, 150, 183) for _ in range(2))
    assert packed.keys.norms.shape[2] == 256
    for seed in range(14):
        step([5, 1, 4], [5, 1, 2], 10 * seed)
    assert packed._ends() == [260, 204, 218]
    for batch in (packed, masked):
        batch.filter([1, 2])
    step([2, 5], [1, 5], 201)
    for batch in (packed, masked):
        batch.extend(batch_of(400))
    step([1, 4, 5], [1, 2, 5], 211)
    step([3, 3, 2], [2, 2, 2], 221)
    if kernel:
        warps = 1 if kernel == "rows" else 4
        geometry = (dim, 16, 1, 16, 1, 16, warps, heads, cache_class.bits)
        single_rows = {launch for launch in launches if launch[2] == 1}
        assert single_rows == {(*geometry, kernel == "rows")}


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("cache_class", [Affine4KVCache, Affine8KVCache])
@pytest.mark.parametrize("kernel", ["rows", "chunks", None])
def test_tree_rows_match_their_paths_as_chains(
    monkeypatch, cache_class, kernel, batched
):
    if kernel:
        _rows_kernel_launches(monkeypatch, kernel == "rows")
    else:
        monkeypatch.setattr(affine4, "_tensor_ops_available", lambda: False)
    dim, parents = 128, [-1, 0, 0, 1, 2, 1, 4, 3, 6, 0, 8, 5, 10, 7, 12, 9]
    paths = []
    for row, parent in enumerate(parents):
        paths.append([*(paths[parent] if row else []), row])
    layout = TreeLayout(
        mx.array([len(path) - 1 for path in paths], dtype=mx.int32),
        mx.array([sum(1 << r for r in p) for p in paths], dtype=mx.uint32),
    )
    queries = random((1, 32, 16, dim), mx.bfloat16, 1)
    keys, values = (random((1, 2, 16, dim), mx.bfloat16, seed) for seed in (2, 3))
    keys = keys + 0.5 * queries[:, ::16]

    def history(length):
        cache = cache_class()
        cache.update_and_fetch(
            *(random((1, 2, length, dim), mx.bfloat16, seed) for seed in (4, 5))
        )
        return cache

    for length in (304, 314, 320):
        cache = history(length)
        if batched:
            cache = cache_class.merge([cache])
        spans = layout.spans(*cache.open_rows(16), None)
        rows = [x[0].swapaxes(0, 1) for x in (keys, values, queries)]
        states = cache.append_rows(*rows[:2], layout)
        got = cache.attend_rows(rows[2][:, :, None], *states, dim**-0.5, spans, layout)
        for row, path in enumerate(paths):
            chain, at = history(length), mx.array(path)
            states = chain.update_and_fetch(keys[:, :, at], values[:, :, at])
            want = chain.attention(queries[:, :, at], *states, dim**-0.5, "causal")
            close(got[row, :, 0], want[0, :, -1], 6e-3, 6e-3)

        cache.commit_rows([len(paths[13])], KeptPath(paths[13]))
        kept = cache.extract(0) if batched else cache
        chain, at = history(length), mx.array(paths[13])
        chain.update_and_fetch(keys[:, :, at], values[:, :, at])
        assert kept.offset == chain.offset
        for state, reference in zip(kept.state, chain.state):
            assert mx.array_equal(state.norms, reference.norms).item()
            assert mx.array_equal(state.indices, reference.indices).item()


@pytest.mark.parametrize("rows", [False, True])
def test_unseen_values_cannot_change_packed_attention(monkeypatch, rows):
    _rows_kernel_launches(monkeypatch, rows)
    queries = random((2, 32, 1, 128), mx.bfloat16, 1)
    keys = random((1, 2, 256, 128), mx.bfloat16, 2)
    values = random(keys.shape, mx.bfloat16, 3)
    spans = mx.array([[0, 253, 0, 0], [0, 256, 0, 2]], dtype=mx.int32)

    def attend(v):
        cache = Affine8KVCache()
        cache.update_and_fetch(keys, v)
        return affine4._native_attention(
            cache, queries, *cache.state, 128**-0.5, None, spans=spans
        )

    expected = attend(values)
    changed = mx.where(mx.arange(256)[:, None] == 254, values * 103, values)
    assert mx.array_equal(attend(changed), expected)


@pytest.mark.parametrize("end", [12, 1021, 2048])
def test_packed_greedy_matches_contiguous_path(monkeypatch, end):
    from omlx.patches.mlx_lm_mtp import packed_rows

    _rows_kernel_launches(monkeypatch, True)
    tree = TreeLayout(mx.array([0, 1, 1, 2]), mx.array([1, 3, 5, 13], mx.uint32))
    q = random((16, 32, 1, 128), mx.bfloat16, 7)
    k, v = (random((1, 2, end + 16, 128), mx.bfloat16, seed) for seed in [8, 9])
    v[:, :, end + 1] *= 100

    def last(branch):
        cache = Affine8KVCache()
        cache.update_and_fetch(k[:, :, :end], v[:, :, :end])
        layout = packed_rows.PathRows(16, tree if branch else None)
        ids = mx.arange(16) if branch else mx.array([0, 2, 3] + [0] * 13)
        cache.open_rows(16)
        keys, values = cache.append_rows(
            *(mx.take(x[0], end + ids, axis=1).swapaxes(0, 1) for x in (k, v)), layout
        )
        spans = layout.spans((0,), (end,), None)
        out = cache.attend_path(q[ids], keys, values, 128**-0.5, spans, layout)
        return out[3 if branch else 2]

    assert mx.array_equal(last(True), last(False))


@pytest.mark.parametrize("cache_class", [Affine4KVCache, Affine8KVCache])
def test_scheduler_reserves_affine_prefill_capacity(monkeypatch, cache_class):
    monkeypatch.setattr(Scheduler, "_prefill_peak_target", lambda self: 0)
    scheduler = SimpleNamespace(_stream=mx.default_stream(mx.default_device()))
    cache, ref = cache_class(), cache_class()
    first = random((1, 2, 3, 128), seed=1), random((1, 2, 3, 128), seed=2)
    cache.update_and_fetch(*first)
    ref.update_and_fetch(*first)
    previous = cache.state
    assert Scheduler._reserve_prefill_capacity(scheduler, [cache], 16384) == 1
    assert cache.state is not previous
    keys = cache.keys
    for i, start in enumerate([*range(3, 16384, 2048), 16384]):
        n = 1 if start == 16384 else min(2048, 16384 - start)
        chunk = random((1, 2, n, 128), seed=10 + i), random((1, 2, n, 128), seed=50 + i)
        cache.update_and_fetch(*chunk)
        ref.update_and_fetch(*chunk)
    assert cache.keys is keys
    for got, want in zip(cache.state, ref.state):
        for a, b in zip(got, want):
            assert mx.array_equal(a, b)
