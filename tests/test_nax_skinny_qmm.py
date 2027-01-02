# SPDX-License-Identifier: Apache-2.0
"""Tests for the skinny (9..48 row) kernel on MLX-layout weights and its verify route."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.custom_kernels import nax_skinny_qmm as nsq
from omlx.custom_kernels.nax import is_nax_available
from omlx.patches import qwen35_verify_qmm as vq

needs_nax = pytest.mark.skipif(not is_nax_available(), reason="needs an M5 (NAX) GPU")


def _weights(K: int, N: int, bits: int, dtype, seed: int, group_size: int = 64):
    w = (mx.random.normal((N, K), key=mx.random.key(seed)) * 0.02).astype(dtype)
    wq, scales, biases = mx.quantize(w, group_size=group_size, bits=bits)
    return wq, scales.astype(dtype), biases.astype(dtype)


def _rows(M: int, K: int, dtype, seed: int) -> mx.array:
    return (mx.random.normal((M, K), key=mx.random.key(seed)) * 0.1).astype(dtype)


def _max_rel(y: mx.array, ref: mx.array) -> float:
    return (mx.abs(y.astype(mx.float32) - ref).max() / mx.abs(ref).max()).item()


@needs_nax
@pytest.mark.parametrize("bits", nsq.BITS)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("group_size", [64, 128])
def test_matches_reference_at_every_row_count(bits, dtype, group_size):
    K, N = 1024, 384
    wq, s, b = _weights(K, N, bits, dtype, seed=bits, group_size=group_size)
    x = _rows(nsq.MAX_ROWS, K, dtype, seed=4)
    truth = x.astype(mx.float32) @ (
        mx.dequantize(wq, s, b, group_size=group_size, bits=bits).astype(mx.float32).T
    )
    stock = mx.quantized_matmul(
        x, wq, s, b, transpose=True, group_size=group_size, bits=bits
    )
    full = nsq.skinny_qmm(x, wq, s, b, K, N, bits=bits)
    assert full.shape == (nsq.MAX_ROWS, N) and full.dtype == dtype
    assert _max_rel(full, truth) <= 1.25 * _max_rel(stock, truth) + 1e-4
    # Rows keep their bits at every row count, across 16-row fragment edges.
    for M in (4, 5, 6, 7, 8, 9, 16, 17, 33):
        part = nsq.skinny_qmm(x[:M], wq, s, b, K, N, bits=bits)
        assert mx.array_equal(part, full[:M]).item(), M


@needs_nax
@pytest.mark.parametrize("bits", nsq.BITS)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_group_128_batched_verify_matches_stock(bits, dtype):
    K, N = 1024, 2048
    w, scales, biases = _weights(K, N, bits, dtype, seed=31, group_size=128)
    x = _rows(18, K, dtype, seed=32)
    stock = mx.quantized_matmul(
        x.reshape(2, 9, K), w, scales, biases, transpose=True, group_size=128, bits=bits
    )
    actual = nsq.skinny_qmm(x, w, scales, biases, K, N, bits=bits)
    assert mx.array_equal(actual.reshape(2, 9, N), stock).item()


@needs_nax
def test_group_128_shared_launch_preserves_stock_projections(monkeypatch):
    monkeypatch.setattr(nsq, "gpu_cores", lambda: 20)
    K, dtype = 6656, mx.bfloat16
    linears = []
    for seed, N in enumerate((2048, 256, 256, 2048)):
        layer = nn.QuantizedLinear(K, N, bias=False, group_size=128, bits=4)
        layer.weight, layer.scales, layer.biases = _weights(K, N, 4, dtype, seed, 128)
        linears.append(layer)
    x = _rows(18, K, dtype, seed=13).reshape(2, 9, K)
    stock = [layer(x) for layer in linears]
    assert not vq._sharing_a_tensor_launch(linears, 18, dtype)
    vq.set_verify_qmm_armed(True)
    try:
        for rows in (16, 33):
            assert not vq._sharing_a_tensor_launch(linears, rows, dtype)
        assert vq._sharing_a_tensor_launch(linears, 18, dtype) == [0, 1, 2, 3]
        for actual, expected in zip(vq.project(x, *linears), stock, strict=True):
            assert mx.array_equal(actual, expected).item()
        linears[1].group_size = 64
        assert not vq._sharing_a_tensor_launch(linears, 18, dtype)
    finally:
        vq.set_verify_qmm_armed(False)


def test_route_takes_only_supported_9_to_48_row_calls(monkeypatch):
    monkeypatch.setattr(vq, "is_nax_available", lambda: True)
    bf16 = mx.bfloat16
    for bits in nsq.BITS:
        assert vq._verify_route(48, 6144, 5120, bits, 64, bf16) == "skinny"
    for M in (8, 49):
        assert vq._verify_route(M, 6144, 5120, 8, 64, bf16) != "skinny"
    # 9..16 rows replace mma only; narrower outputs keep stock's exact-code path.
    assert not vq.skinny_eligible(16, 4096, 1024, 4, 64, bf16)
    assert vq.skinny_eligible(17, 4096, 1024, 4, 64, bf16)
    for rows in range(9, 17):
        assert vq._verify_route(rows, 512, 4096, 4, 128, bf16) == "mma"
        assert vq._verify_route(rows, 512, 4096, 4, 64, bf16) == "skinny"
    for rows in (17, 18, 27, 32):
        assert vq._verify_route(rows, 6656, 256, 4, 128, bf16) == "skinny"
        assert vq._verify_route(rows, 6656, 2048, 4, 128, bf16) == "skinny"
        assert vq._verify_route(rows, 19968, 6656, 4, 128, bf16) is None
        assert vq._verify_route(rows, 6656, 19968, 4, 128, bf16) is None
    assert not vq.skinny_eligible(33, 6656, 4096, 4, 128, bf16)
    assert not vq.skinny_eligible(33, 6656, 19968, 4, 128, bf16)
    for args in (
        (18, 4096, 6656, 4, 128, bf16),
        (18, 1152, 1056, 4, 128, bf16),
        (17, 4096, 512, 4, 64, bf16),
        (17, 6144, 5120, 3, 64, bf16),
        (17, 6144, 5120, 5, 32, bf16),
        (17, 6144, 5120, 5, 64, mx.float32),
    ):
        assert not vq.skinny_eligible(*args), args
    monkeypatch.setattr(vq, "is_nax_available", lambda: False)
    assert not vq.skinny_eligible(17, 6144, 5120, 5, 64, bf16)


def test_verify_rows_take_stock_qmv_nax(monkeypatch):
    monkeypatch.setattr(vq, "is_nax_available", lambda: True)
    bf16 = mx.bfloat16
    for bits in nsq.BITS:
        for K, N in ((17408, 5120), (5120, 17408), (6144, 5120), (5120, 248320)):
            for M in range(6, 17):
                assert vq._verify_route(M, K, N, bits, 64, bf16) is None, (M, K, N)
            assert vq._verify_route(17, K, N, bits, 64, bf16) == "skinny", (K, N)


@needs_nax
def test_armed_quantized_linear_takes_the_skinny_route(monkeypatch):
    assert vq.apply_verify_qmm_patch()
    K, N = 1024, 1024
    linear = nn.QuantizedLinear(K, N, bias=False, group_size=64, bits=5)
    linear.weight, linear.scales, linear.biases = _weights(K, N, 5, mx.bfloat16, seed=7)
    x = _rows(34, K, mx.bfloat16, seed=8).reshape(2, 17, K)
    stock = linear(x)
    calls = []
    real = nsq.skinny_qmm

    def spy(x2, *args, **kwargs):
        calls.append(int(x2.shape[0]))
        return real(x2, *args, **kwargs)

    monkeypatch.setattr(nsq, "skinny_qmm", spy)
    vq.set_verify_qmm_armed(True)
    try:
        routed = linear(x)
        linear(x.astype(mx.float16))  # scales in another dtype: the route declines
    finally:
        vq.set_verify_qmm_armed(False)
    assert calls == [34]
    assert mx.allclose(routed, stock, atol=2e-2, rtol=2e-2).item()


def _linear(width: int, outputs: int, bits: int, dtype, seed: int):
    linear = nn.QuantizedLinear(width, outputs, bias=False, group_size=64, bits=bits)
    linear.weight, linear.scales, linear.biases = _weights(
        width, outputs, bits, dtype, seed
    )
    return linear


@needs_nax
def test_narrow_projections_of_one_input_share_a_launch(monkeypatch):
    bf16 = mx.bfloat16
    shapes = [(4096, 5), (256, 4), (256, 6), (4096, 4)]
    linears = [_linear(1024, n, b, bf16, seed=i) for i, (n, b) in enumerate(shapes)]
    x = _rows(20, 1024, bf16, seed=9)
    launches = []
    real = nsq.multiply
    monkeypatch.setattr(
        nsq, "multiply", lambda *args: launches.append(len(args[1])) or real(*args)
    )
    vq.set_verify_qmm_armed(True)
    try:
        outs = vq.project(x.reshape(2, 10, 1024), *linears)
        vq.project(x.reshape(2, 10, 1024), linears[0], linears[3])
    finally:
        vq.set_verify_qmm_armed(False)
    assert launches == [4]
    prompt = _rows(100, 1024, bf16, seed=10)
    alone = vq.project(prompt[None], *linears)
    assert launches == [4, 2]
    for linear, out in zip(linears, alone):
        assert mx.allclose(out, linear(prompt[None]), atol=2e-2, rtol=2e-2).item()
    for linear, out in zip(linears, outs):
        weight = mx.dequantize(
            linear.weight, linear.scales, linear.biases, group_size=64, bits=linear.bits
        )
        truth = x.astype(mx.float32) @ weight.astype(mx.float32).T
        assert _max_rel(out.reshape(20, -1), truth) < 0.01


@pytest.mark.parametrize(
    "cores,parts",
    [
        (80, {4096: 8, 6656: 5, 8192: 4, 12352: 3, 19968: 2}),
        (40, {2048: 8, 4096: 4, 6656: 5, 8192: 2, 19968: 2}),
    ],
)
def test_the_split_fills_the_last_wave(monkeypatch, cores, parts):
    monkeypatch.setattr(nsq, "gpu_cores", lambda: cores)
    nsq.split.cache_clear()
    try:
        assert {columns: nsq.split(columns) for columns in parts} == parts
    finally:
        nsq.split.cache_clear()


def test_timed_wide_shapes_leave_sg8_for_the_skinny_kernel(monkeypatch):
    bf16 = mx.bfloat16
    gate = _linear(4096, 4096, 4, bf16, seed=11)
    up = _linear(4096, 4096, 4, bf16, seed=12)
    narrow = _linear(4096, 1024, 4, bf16, seed=13)
    timed = []

    def win(kind, layers, dtype, tensor, sg8):
        timed.append((kind, len(layers)))
        return True

    monkeypatch.setattr(vq, "_tensor_wins", win)
    monkeypatch.setattr(vq, "_TENSOR_ROUTES", {})
    monkeypatch.setattr(vq, "is_nax_available", lambda: True)
    monkeypatch.setattr(vq, "_m1_route", lambda *args: None)
    routes = [vq.tensor_rows_route(gate, M, bf16) for M in (3, 4, 6, 8, 9)]
    assert routes == [False, True, True, True, False]
    assert timed == [("verify_linear", 1)]
    assert not vq.tensor_rows_route(gate, 8, mx.float16)
    assert not vq.tensor_rows_route(narrow, 8, bf16)
    assert not vq.tensor_rows_route(_linear(1024, 4096, 4, bf16, seed=14), 8, bf16)
    assert not vq.tensor_rows_route(_linear(4096, 4096, 8, bf16, seed=15), 8, bf16)
    assert len(timed) == 1
    vq.set_verify_qmm_armed(True)
    try:
        eight = mx.zeros((1, 8, 4096), dtype=bf16)
        assert not vq.sg8_swiglu_eligible(gate, up, eight)
        assert not vq.sg8_group_eligible([gate, narrow], eight)
        assert not vq.tensor_rows_route(narrow, 8, bf16)
    finally:
        vq.set_verify_qmm_armed(False)
    assert timed[1:] == [("verify_swiglu", 2), ("verify_group", 2)]
    coarse = _linear(4096, 4096, 4, bf16, seed=11)
    coarse.group_size = 128
    assert not vq.tensor_rows_route(coarse, 8, bf16)
    assert vq.tensor_rows_route(gate, 8, bf16)
    monkeypatch.setattr(vq, "_TENSOR_ROUTES", {})
    monkeypatch.setattr(vq, "_tensor_wins", lambda *args: False)
    vq.set_verify_qmm_armed(True)
    try:
        assert vq.sg8_swiglu_eligible(gate, up, eight)
    finally:
        vq.set_verify_qmm_armed(False)
    failed = []

    def fail(*args):
        failed.append(args[0])
        raise RuntimeError("kernel did not compile")

    monkeypatch.setattr(vq, "_TENSOR_ROUTES", {})
    monkeypatch.setattr(vq, "_tensor_wins", fail)
    assert not vq.tensor_rows_route(gate, 8, bf16)
    assert not vq.tensor_rows_route(gate, 8, bf16)
    assert failed == ["verify_linear"]
    monkeypatch.setattr(vq, "is_nax_available", lambda: False)
    monkeypatch.setattr(vq, "_TENSOR_ROUTES", {})
    assert not vq.tensor_rows_route(gate, 8, bf16)


@needs_nax
def test_armed_five_row_call_follows_the_timing(monkeypatch):
    assert vq.apply_verify_qmm_patch()
    linear = _linear(4096, 4096, 4, mx.bfloat16, seed=15)
    x = _rows(17, 4096, mx.bfloat16, seed=16)
    calls = []
    real = nsq.skinny_qmm

    def spy(x2, *args, **kwargs):
        calls.append(int(x2.shape[0]))
        return real(x2, *args, **kwargs)

    assert isinstance(vq.tensor_rows_route(linear, 8, mx.bfloat16), bool)
    assert isinstance(vq._tensor_swiglu(linear, linear, 8, mx.bfloat16), bool)
    assert isinstance(vq._tensor_group([linear, linear], 8, mx.bfloat16), bool)
    monkeypatch.setattr(nsq, "skinny_qmm", spy)
    vq.set_verify_qmm_armed(True)
    try:
        monkeypatch.setattr(vq, "_tensor_wins", lambda *args: False)
        monkeypatch.setattr(vq, "_TENSOR_ROUTES", {})
        stock = linear(x[:5].reshape(1, 5, 4096))
        assert calls == []
        monkeypatch.setattr(vq, "_tensor_wins", lambda *args: True)
        monkeypatch.setattr(vq, "_TENSOR_ROUTES", {})
        routed = linear(x[:5].reshape(1, 5, 4096))
        seventeen = linear(x.reshape(1, 17, 4096))
    finally:
        vq.set_verify_qmm_armed(False)
    assert calls == [5, 17]
    assert mx.array_equal(routed[0], seventeen[0, :5]).item()
    assert mx.allclose(routed, stock, atol=2e-2, rtol=2e-2).item()


@needs_nax
def test_load_times_the_affine_projections_beside_other_modes(monkeypatch):
    coded = nn.QuantizedLinear(256, 256, bias=False, group_size=32, mode="mxfp4")
    linear = _linear(4096, 4096, 4, mx.bfloat16, seed=17)
    timed = []
    monkeypatch.setattr(
        vq, "tensor_rows_route", lambda layer, *args: timed.append(layer.mode)
    )
    model = nn.Module()
    model.layers = [coded, linear]
    vq.choose_routes(nn.Module(), model)
    assert timed == ["affine"]


@needs_nax
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("K,N", [(6656, 19968), (19968, 6656)])
def test_interleaved_verify_matches_stock(dtype, K, N):
    weights = _weights(K, N, 4, dtype, seed=57, group_size=128)
    packed = nsq.interleave_q4(*weights)
    for rows in (1, 2, 6, 9, 16, 17, 18, 32, 33, 64, 65, 148):
        x = _rows(rows, K, dtype, seed=rows)
        stock = mx.quantized_matmul(x, *weights, transpose=True, group_size=128, bits=4)
        actual = nsq.interleaved_qmm(x, packed)
        assert mx.array_equal(actual, stock).item()


@needs_nax
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_interleaved_round_trip(dtype):
    weights = _weights(6656, 2048, 4, dtype, seed=77, group_size=128)
    restored = nsq.restore_q4(*nsq.interleave_q4(*weights))
    for expected, actual in zip(weights, restored):
        assert mx.array_equal(expected, actual).item()


@needs_nax
def test_prefill_shares_only_narrow_group_64_keys_and_values(monkeypatch):
    monkeypatch.setattr(nsq, "gpu_cores", lambda: 20)
    dtype = mx.bfloat16
    layers = []
    for seed, (columns, bits, group) in enumerate(
        [(2048, 4, 128), (256, 5, 64), (256, 6, 64), (2048, 4, 128)]
    ):
        layer = nn.QuantizedLinear(1024, columns, bias=False, group_size=group, bits=bits)
        layer.weight, layer.scales, layer.biases = _weights(
            1024, columns, bits, dtype, seed, group
        )
        layers.append(layer)
    x = _rows(148, 1024, dtype, seed=7)
    expected = nsq.multiply(x, layers[1:3])
    actual = vq.project(x[None], *layers)[1:3]
    for result, reference in zip(actual, expected, strict=True):
        assert mx.array_equal(result[0], reference).item()
