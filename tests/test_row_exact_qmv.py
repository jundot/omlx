# SPDX-License-Identifier: Apache-2.0
"""Row-exact verify projections: every row equals a one-row decode call.

Lightning MTP greedy output matches MTP-off output only if each verify row's
quantized projection has the serial step's bits; stock multi-row kernels
(qmv_wide, qmm) do not.
"""

from __future__ import annotations

import inspect

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches import live_rows, qwen35_verify_qmm, row_exact_gemv, row_exact_qmv

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")


@pytest.fixture(autouse=True)
def disarm():
    row_exact_qmv._UNROLLED_VERDICTS.clear()
    yield
    qwen35_verify_qmm.set_verify_qmm_armed(False)
    row_exact_qmv._UNROLLED_VERDICTS.clear()


def _linear(k, n, bits, group_size, seed):
    mx.random.seed(seed)
    linear = nn.QuantizedLinear(k, n, bias=False, group_size=group_size, bits=bits)
    weight = (mx.random.normal((n, k)) * 0.05).astype(mx.bfloat16)
    linear.weight, linear.scales, linear.biases = mx.quantize(
        weight, group_size=group_size, bits=bits
    )
    return linear


def _serial(linear, x):
    return mx.concatenate([linear(x[:, r : r + 1]) for r in range(x.shape[1])], axis=1)


def _bit_equal(a, b):
    return mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()


# (K, N, bits, group_size): Qwen4 oQ5e projections (qmv_fast), the non-fast
# qmv arm (K off the qmv_fast block), partial output tiles (N % 8) and N < 8,
# other widths, and K = 256 (mod 512) at 6/8 bits, where MLX's qmv_fast block
# is 256 wide (512 at 4/5 bits).
SHAPES = [
    (3, 6144, 2560, 5, 128),
    (3, 2560, 16384, 8, 64),
    (8, 2560, 16384, 8, 64),
    (8, 640, 2560, 8, 128),
    (16, 2560, 1, 8, 64),
    (3, 2560, 12, 6, 64),
    (8, 320, 1024, 6, 64),
    (16, 2560, 1024, 4, 64),
    (3, 2560, 1024, 5, 32),
    (8, 768, 1024, 8, 64),
    (16, 1280, 1024, 6, 64),
    # oQ2/oQ3 layers: 2-bit qmv_fast reads one pack per thread, 3-bit packs
    # eight values in three bytes; K = 768 takes 3-bit's non-fast arm.
    (3, 3072, 1024, 2, 64),
    (8, 640, 2560, 2, 128),
    (16, 1536, 1024, 3, 64),
    (3, 768, 520, 3, 32),
]


@pytest.mark.parametrize("rows, k, n, bits, group_size", SHAPES)
def test_rows_equal_one_row_quantized_matmul(rows, k, n, bits, group_size):
    linear = _linear(k, n, bits, group_size, seed=k + n + rows)
    x = mx.random.normal((1, rows, k)).astype(mx.bfloat16)
    assert _bit_equal(row_exact_qmv.quantized_linear(linear, x), _serial(linear, x))


# Inkling 2 dense projections: in_proj (N >= 4096), k_proj, o_proj (K = 3072)
# and a partial last column tile (N % 4).
@pytest.mark.parametrize(
    "n,k,dtype",
    [
        (8600, 2304, mx.bfloat16),
        (1056, 2304, mx.float16),
        (2304, 3072, mx.bfloat16),
        (4098, 2304, mx.float16),
    ],
)
def test_dense_rows_equal_one_row_matmul(n, k, dtype):
    mx.random.seed(n)
    weight = (mx.random.normal((n, k)) * 0.02).astype(dtype)
    # A row slice, as the looped in_proj passes project it.
    for w in (weight, weight[n // 4 : n // 2]):
        for rows in (2, 4, 5, 9, row_exact_gemv.MAX_ROWS):
            x = mx.random.normal((1, rows, k)).astype(dtype)
            serial = mx.concatenate([x[:, r : r + 1] @ w.T for r in range(rows)], axis=1)
            assert _bit_equal(row_exact_gemv.linear(w, x), serial)


@pytest.mark.parametrize(
    "n,k,dtype", [(4096, 3072, mx.bfloat16), (4098, 2304, mx.float16)]
)
def test_float32_rows_over_half_weight_equal_one_row_matmul(n, k, dtype):
    mx.random.seed(n)
    weight = (mx.random.normal((n, k)) * 0.02).astype(dtype)
    for rows in (1, 2, 5, 9, row_exact_gemv.MAX_ROWS):
        x = mx.random.normal((1, rows, k)) * 3
        serial = mx.concatenate(
            [x[:, r : r + 1] @ weight.T for r in range(rows)], axis=1
        )
        out = row_exact_gemv.linear(weight, x)
        assert out.dtype == mx.float32
        assert _bit_equal(out, serial)


@pytest.mark.parametrize(
    "dtype,bits,k,n",
    [
        (mx.float16, 4, 512, 8),
        (mx.bfloat16, 4, 640, 12),
        (mx.bfloat16, 5, 512, 12),
        (mx.float16, 5, 640, 8),
        (mx.float16, 6, 512, 12),
        (mx.bfloat16, 6, 640, 8),
    ],
)
def test_bias_sum_widens_inputs_before_accumulation(dtype, bits, k, n):
    linear = nn.QuantizedLinear(k, n, bias=False, group_size=64, bits=bits)
    linear.weight = mx.zeros((n, k * bits // 32), dtype=mx.uint32)
    linear.scales = mx.ones((n, k // 64), dtype=dtype)
    linear.biases = mx.ones((n, k // 64), dtype=dtype)
    denominator = 2048 if dtype == mx.float16 else 256
    # Adding the first two terms in the input dtype loses the small term.
    row = [1, 1 / denominator, -1, 0] * (k // 4)
    x = mx.array([[row, row, row]], dtype=dtype)
    expected = mx.full((1, 3, n), k / (4 * denominator), dtype=dtype)
    assert _bit_equal(_serial(linear, x), expected)
    assert _bit_equal(row_exact_qmv.quantized_linear(linear, x), expected)


@pytest.mark.parametrize(
    "k, sizes, bits, group_size, rows",
    [
        (2560, [10240, 6144, 48, 48], 6, 64, 2),
        (2560, [12288, 512, 512], 6, 64, 4),
        (2560, [640, 640], 8, 128, 2),
        (640, [2560, 1, 12], 8, 128, 4),
    ],
)
def test_grouped_rows_equal_one_row_quantized_matmul(k, sizes, bits, group_size, rows):
    linears = [_linear(k, n, bits, group_size, seed=i + k) for i, n in enumerate(sizes)]
    x = mx.random.normal((1, rows, k)).astype(mx.bfloat16)
    outputs = row_exact_qmv.quantized_linears(linears, x)
    assert len(outputs) == len(linears)
    for linear, output in zip(linears, outputs):
        assert _bit_equal(output, _serial(linear, x))


@pytest.mark.parametrize(
    "rows,dtype,grouped",
    [
        (5, mx.bfloat16, False),
        (7, mx.float16, False),
        (5, mx.float16, True),
        (7, mx.bfloat16, True),
    ],
)
def test_partial_shared_row_tiles_equal_serial(rows, dtype, grouped, monkeypatch):
    n_shared = 8 * row_exact_qmv._SHARED_ROWS_MIN_TILES
    monkeypatch.setattr(row_exact_qmv, "_PADDED_ROWS_MIN_WEIGHT_BYTES", n_shared * 2560)
    linears = [_linear(2560, n, 8, 64, seed=rows + n) for n in (n_shared, 16)]
    for linear in linears:
        linear.scales = linear.scales.astype(dtype)
        linear.biases = linear.biases.astype(dtype)
    x = mx.random.normal((1, rows, 2560)).astype(dtype)
    if grouped:
        assert row_exact_qmv._group_plan(linears, x, rows) is not None
        outputs = row_exact_qmv.quantized_linears(linears, x)
    else:
        linears[0]["bias"] = mx.random.normal((n_shared,)).astype(dtype)
        outputs = [row_exact_qmv.quantized_linear(linears[0], x)]
    for linear, output in zip(linears, outputs):
        expected = _serial(linear, x)
        assert output.shape == expected.shape and output.dtype == dtype
        assert _bit_equal(output, expected)


def test_partial_row_tile_plan_reads_current_weights():
    linear = _linear(2560, 65536, 8, 64, seed=7)
    x = mx.random.normal((1, 7, 2560)).astype(mx.bfloat16)
    first = row_exact_qmv.quantized_linear(linear, x)
    mx.eval(first)
    linear.weight, linear.scales, linear.biases = mx.quantize(
        (mx.random.normal((65536, 2560)) * 0.05).astype(mx.bfloat16),
        group_size=64,
        bits=8,
    )
    current = row_exact_qmv.quantized_linear(linear, x)
    assert _bit_equal(current, _serial(linear, x))
    assert not _bit_equal(first, current)


def test_row_exact_arming_routes_multi_row_quantized_linear():
    qwen35_verify_qmm.apply_verify_qmm_patch()
    linear = _linear(2560, 6144, 6, 64, seed=3)
    x = mx.random.normal((1, 4, 2560)).astype(mx.bfloat16)
    reference = _serial(linear, x)
    qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=True)
    routed = linear(x)
    qwen35_verify_qmm.set_verify_qmm_armed(False)
    assert _bit_equal(routed, reference)


def _quantized(k, n, bits, group_size, dtype, seed):
    mx.random.seed(seed)
    weight = (mx.random.normal((n, k)) * 0.05).astype(dtype)
    return mx.quantize(weight, group_size=group_size, bits=bits)


# FP32 rows expose the unrounded accumulations that a BF16 output hides.
@pytest.mark.parametrize(
    "k, n, bits, group_size, dtype, rps",
    [
        (2560, 16480, 6, 64, mx.bfloat16, 1),
        (2560, 16480, 6, 64, mx.float32, 4),
        (6144, 2560, 5, 128, mx.float32, 2),
        (2560, 1024, 4, 64, mx.bfloat16, 2),
        (1024, 520, 8, 32, mx.float32, 1),
        (768, 1024, 8, 64, mx.float32, 4),
        (2560, 1024, 2, 64, mx.bfloat16, 4),
        (3072, 2048, 3, 64, mx.float32, 1),
    ],
)
def test_one_row_qmv_equals_quantized_matmul(k, n, bits, group_size, dtype, rps):
    weight, scales, biases = _quantized(k, n, bits, group_size, dtype, 5 + rps)
    x = mx.random.normal((1, 1, k)).astype(dtype)
    launch = row_exact_qmv.one_row_qmv(
        weight, scales, biases, bits, group_size, "affine", dtype, rps
    )
    expected = mx.quantized_matmul(
        x, weight, scales, biases, transpose=True, group_size=group_size, bits=bits
    )
    observed = launch(x)
    assert observed.shape == expected.shape and observed.dtype == dtype
    view = mx.uint32 if dtype == mx.float32 else mx.uint16
    assert mx.array_equal(observed.view(view), expected.view(view)).item()


@pytest.mark.parametrize(
    "k, n, rps",
    [
        (640, 2560, 1),  # stock runs qmv, not qmv_fast (K off the 256 block)
        (2560, 1, 1),  # the two-column tile does not divide N
        (2560, 40, 8),  # the 16-column tile does not divide N
    ],
)
def test_one_row_qmv_declines_unsupported_layouts(k, n, rps):
    weight, scales, biases = _quantized(k, n, 8, 64, mx.bfloat16, 1)
    assert (
        row_exact_qmv.one_row_qmv(weight, scales, biases, 8, 64, "affine", mx.bfloat16, rps)
        is None
    )


@pytest.mark.parametrize(
    "dtype,rps", [(mx.float16, 1), (mx.bfloat16, 2), (mx.float32, 1)]
)
def test_one_row_qmv_partial_outputs_equal_quantized_matmul(dtype, rps):
    weight, scales, biases = _quantized(512, 12, 4, 64, dtype, 5)
    x = mx.random.normal((1, 1, 512)).astype(dtype)
    launch = row_exact_qmv.one_row_qmv(
        weight, scales, biases, 4, 64, "affine", dtype, rps
    )
    assert launch is not None
    expected = mx.quantized_matmul(x, weight, scales, biases, group_size=64, bits=4)
    view = mx.uint32 if dtype == mx.float32 else mx.uint16
    assert mx.array_equal(launch(x).view(view), expected.view(view)).item()


# Every (columns per simdgroup, rows per threadgroup) tile gives each row the
# one-row bits, so retuning the geometry cannot change a verify row.
@pytest.mark.parametrize(
    "k, n, bits, group_size, dtype, rows",
    [
        (2560, 16480, 6, 64, mx.bfloat16, 4),
        (6144, 2560, 5, 128, mx.float32, 9),
        (2560, 1024, 8, 64, mx.float32, 4),
        (2560, 1024, 2, 64, mx.bfloat16, 3),
        (3072, 2048, 3, 64, mx.float32, 3),
    ],
)
def test_rows_qmv_every_geometry_equals_one_row_quantized_matmul(
    k, n, bits, group_size, dtype, rows
):
    weight, scales, biases = _quantized(k, n, bits, group_size, dtype, k + rows)
    x = mx.random.normal((1, rows, k)).astype(dtype)
    expected = mx.concatenate(
        [
            mx.quantized_matmul(
                x[:, r : r + 1], weight, scales, biases, transpose=True,
                group_size=group_size, bits=bits,
            )
            for r in range(rows)
        ],
        axis=1,
    )
    view = mx.uint32 if dtype == mx.float32 else mx.uint16
    for rps in (1, 2, 4):
        for per_group in (d for d in (1, 2, 3, 4) if rows % d == 0):
            launch = row_exact_qmv.rows_qmv(
                weight, scales, biases, bits, group_size, "affine", dtype,
                lambda _, g=(rps, per_group): g,
            )
            observed = launch(x)
            assert observed.shape == expected.shape and observed.dtype == dtype
            assert mx.array_equal(observed.view(view), expected.view(view)).item(), (
                rps,
                per_group,
            )


# The unrolled tile keeps the rolled tile's per-accumulator order, so every
# tile inside its register envelope gives each row the one-row bits (at the
# DeltaNet verify shapes and bit widths, and past the 4-row blocks).
@pytest.mark.parametrize(
    "k, n, bits, group_size, dtype, rows",
    [
        (2560, 16480, 6, 64, mx.float32, 6),
        (2560, 1040, 8, 64, mx.bfloat16, 8),
        (6144, 2560, 5, 128, mx.float32, 4),
        (2560, 1024, 4, 64, mx.bfloat16, 5),
    ],
)
def test_unrolled_rows_qmv_tiles_equal_one_row_quantized_matmul(
    k, n, bits, group_size, dtype, rows
):
    weight, scales, biases = _quantized(k, n, bits, group_size, dtype, k + n + rows)
    x = mx.random.normal((1, rows, k)).astype(dtype)
    expected = mx.concatenate(
        [
            mx.quantized_matmul(
                x[:, r : r + 1], weight, scales, biases, transpose=True,
                group_size=group_size, bits=bits,
            )
            for r in range(rows)
        ],
        axis=1,
    )
    view = mx.uint32 if dtype == mx.float32 else mx.uint16
    tiles = [
        (rps, per_group)
        for rps in (1, 2, 4, 8)
        for per_group in range(1, rows + 1)
        if rows % per_group == 0 and row_exact_qmv.unrolled_tile_ok(bits, rps, per_group)
    ]
    for tile in tiles:
        launch = row_exact_qmv.rows_qmv(
            weight, scales, biases, bits, group_size, "affine", dtype,
            lambda _, g=tile: g, unrolled=True,
        )
        observed = launch(x)
        assert observed.shape == expected.shape and observed.dtype == dtype
        assert mx.array_equal(observed.view(view), expected.view(view)).item(), tile


# Tiles past the envelope compiled to wrong bits (5-bit 8x4, 4-bit 2x8).
@pytest.mark.parametrize("k, n, bits, group_size, tile", [
    (6144, 2560, 5, 128, (8, 4)),
    (2560, 1024, 4, 64, (2, 8)),
])
def test_unrolled_rows_qmv_refuses_tiles_past_the_register_envelope(
    k, n, bits, group_size, tile
):
    weight, scales, biases = _quantized(k, n, bits, group_size, mx.bfloat16, 3)
    launch = row_exact_qmv.rows_qmv(
        weight, scales, biases, bits, group_size, "affine", mx.bfloat16,
        lambda _: tile, unrolled=True,
    )
    with pytest.raises(ValueError):
        launch(mx.zeros((1, 8, k), dtype=mx.bfloat16))


def _miscompiled(factory):
    """``factory`` whose unrolled kernels return every output off by one, as a
    GPU whose compiler gets the unrolled tile wrong would."""
    signature = inspect.signature(factory)

    def make(*args, **kwargs):
        kernel = factory(*args, **kwargs)
        if not signature.bind(*args, **kwargs).arguments.get("unrolled", False):
            return kernel
        return lambda **kw: [y + 1 for y in kernel(**kw)]

    return make


# A GPU that computes an unrolled tile wrong (an M3 Ultra did at 4-bit gs64)
# must still get one-row bits: the first launch of each shape is checked and
# falls back to the rolled tile.
def test_rows_qmv_falls_back_when_this_gpu_gets_the_unrolled_tile_wrong(monkeypatch):
    k, n, bits, group_size, rows = 2560, 1024, 4, 64, 4
    weight, scales, biases = _quantized(k, n, bits, group_size, mx.bfloat16, 5)
    x = mx.random.normal((1, rows, k)).astype(mx.bfloat16)
    expected = mx.concatenate(
        [
            mx.quantized_matmul(
                x[:, r : r + 1], weight, scales, biases, transpose=True,
                group_size=group_size, bits=bits,
            )
            for r in range(rows)
        ],
        axis=1,
    )
    monkeypatch.setattr(row_exact_qmv, "_kernel", _miscompiled(row_exact_qmv._kernel))
    launch = row_exact_qmv.rows_qmv(
        weight, scales, biases, bits, group_size, "affine", mx.bfloat16,
        lambda _: (2, 2), unrolled=True,
    )
    assert _bit_equal(launch(x), expected)
    assert list(row_exact_qmv._UNROLLED_VERDICTS.values()) == [False]


def test_grouped_tiles_fall_back_when_this_gpu_gets_the_unrolled_tile_wrong(monkeypatch):
    linears = [_linear(2560, n, 4, 64, seed) for seed, n in enumerate((1024, 512))]
    x = mx.random.normal((1, 4, 2560)).astype(mx.bfloat16)
    monkeypatch.setattr(row_exact_qmv, "_group_kernel", _miscompiled(row_exact_qmv._group_kernel))
    outputs = row_exact_qmv.quantized_linears_tiled(linears, x, 2, 4, True)
    for linear, observed in zip(linears, outputs):
        assert _bit_equal(observed, _serial(linear, x))
    assert list(row_exact_qmv._UNROLLED_VERDICTS.values()) == [False]


def test_shared_row_plan_unrolls_and_falls_back_when_miscompiled(monkeypatch):
    n_shared = 8 * row_exact_qmv._SHARED_ROWS_MIN_TILES
    linear = _linear(2048, n_shared, 6, 64, seed=11)
    x = mx.random.normal((1, 4, 2048)).astype(mx.bfloat16)
    expected = _serial(linear, x)
    assert _bit_equal(row_exact_qmv.quantized_linear(linear, x), expected)
    assert list(row_exact_qmv._UNROLLED_VERDICTS.values()) == [True]

    row_exact_qmv._UNROLLED_VERDICTS.clear()
    linear2 = _linear(2048, n_shared, 6, 64, seed=12)
    expected2 = _serial(linear2, x)
    monkeypatch.setattr(row_exact_qmv, "_kernel", _miscompiled(row_exact_qmv._kernel))
    assert _bit_equal(row_exact_qmv.quantized_linear(linear2, x), expected2)
    assert list(row_exact_qmv._UNROLLED_VERDICTS.values()) == [False]


def _live(count):
    return mx.array([count], dtype=mx.uint32)


@pytest.mark.parametrize("live", [1, 2, 4, 5, 8])
@pytest.mark.parametrize("k, n, bits", [(2560, 16384, 8), (2560, 1024, 4)])
def test_live_window_rows_equal_one_row_quantized_matmul(live, k, n, bits):
    linear = _linear(k, n, bits, 64, seed=live + n)
    x = mx.random.normal((1, 8, k)).astype(mx.bfloat16)
    with live_rows.window(_live(live), 8):
        got = row_exact_qmv.quantized_linear(linear, x)
    assert _bit_equal(got[:, :live], _serial(linear, x[:, :live]))


def test_live_window_of_another_size_or_paused_runs_every_row():
    linear = _linear(2560, 1024, 8, 64, seed=3)
    x = mx.random.normal((1, 8, 2560)).astype(mx.bfloat16)
    want = _serial(linear, x)
    with live_rows.window(_live(2), 4):
        assert not live_rows.active(8)
        assert _bit_equal(row_exact_qmv.quantized_linear(linear, x), want)
    with live_rows.window(_live(2), 8), live_rows.paused():
        assert _bit_equal(row_exact_qmv.quantized_linear(linear, x), want)
    assert not live_rows.active(8)


@pytest.mark.parametrize("rows", range(5, 17))
def test_q8_vocab_shares_one_weight_pass_across_all_rows(rows, monkeypatch):
    k, n = 2560, 2048
    monkeypatch.setattr(row_exact_qmv, "_PADDED_ROWS_MIN_WEIGHT_BYTES", n * k)
    linear = _linear(k, n, 8, 64, seed=rows)
    x = mx.random.normal((1, rows, k)).astype(mx.bfloat16)
    got = row_exact_qmv.quantized_linear(linear, x)
    assert _bit_equal(got, _serial(linear, x))
    plan = row_exact_qmv._plan(linear, x, rows)
    assert dict(plan.template)["ROWS"] == rows
    assert plan.grid[1] == plan.threadgroup[1]
    assert plan.padding == 0


@pytest.mark.parametrize("live", [1, 4, 5, 10, 13])
def test_q8_vocab_live_rows_match_serial_after_weight_change(live, monkeypatch):
    k, n, rows = 2560, 2048, 13
    monkeypatch.setattr(row_exact_qmv, "_PADDED_ROWS_MIN_WEIGHT_BYTES", n * k)
    linear = _linear(k, n, 8, 64, seed=17)
    x = mx.random.normal((1, rows, k)).astype(mx.bfloat16)
    old = row_exact_qmv.quantized_linear(linear, x)
    mx.eval(old)
    other = _linear(k, n, 8, 64, seed=18)
    linear.weight, linear.scales, linear.biases = (
        other.weight,
        other.scales,
        other.biases,
    )
    linear["bias"] = mx.random.normal((n,)).astype(mx.bfloat16)
    with live_rows.window(_live(live), rows):
        got = row_exact_qmv.quantized_linear(linear, x)
    assert _bit_equal(got[:, :live], _serial(linear, x[:, :live]))
    assert not _bit_equal(got[:, :live], old[:, :live])


def test_q8_vocab_falls_back_on_bad_compilation(monkeypatch):
    k, n, rows = 2560, 2048, 16
    monkeypatch.setattr(row_exact_qmv, "_PADDED_ROWS_MIN_WEIGHT_BYTES", n * k)
    linear = _linear(k, n, 8, 64, seed=81)
    x = mx.random.normal((1, rows, k)).astype(mx.bfloat16)
    real = row_exact_qmv._staged_vocab_kernel()

    def corrupt(**launch):
        return [real(**launch)[0] + 1]

    monkeypatch.setattr(row_exact_qmv, "_staged_vocab_kernel", lambda: corrupt)
    got = row_exact_qmv.quantized_linear(linear, x)
    assert _bit_equal(got, _serial(linear, x))
    assert False in row_exact_qmv._UNROLLED_VERDICTS.values()


@pytest.mark.parametrize("device_failure", [False, True])
def test_q8_vocab_only_recovers_from_compile_errors(monkeypatch, device_failure):
    k, n, rows = 2560, 2048, 12
    monkeypatch.setattr(row_exact_qmv, "_PADDED_ROWS_MIN_WEIGHT_BYTES", n * k)
    linear = _linear(k, n, 8, 64, seed=95)
    x = mx.random.normal((1, rows, k)).astype(mx.bfloat16)

    def failed(**launch):
        if device_failure:
            raise RuntimeError("Command buffer execution failed")
        raise RuntimeError("[metal::Device] Unable to build metal library from source")

    monkeypatch.setattr(row_exact_qmv, "_staged_vocab_kernel", lambda: failed)
    if device_failure:
        with pytest.raises(RuntimeError, match="Command buffer execution failed"):
            row_exact_qmv.quantized_linear(linear, x)
    else:
        assert _bit_equal(row_exact_qmv.quantized_linear(linear, x), _serial(linear, x))
