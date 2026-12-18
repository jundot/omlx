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
def test_matches_reference_at_every_row_count(bits, dtype):
    K, N = 1024, 384
    wq, s, b = _weights(K, N, bits, dtype, seed=bits)
    x = _rows(nsq.MAX_ROWS, K, dtype, seed=4)
    truth = x.astype(mx.float32) @ (
        mx.dequantize(wq, s, b, group_size=64, bits=bits).astype(mx.float32).T
    )
    stock = mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=64, bits=bits)
    full = nsq.skinny_qmm(x, wq, s, b, K, N, bits=bits)
    assert full.shape == (nsq.MAX_ROWS, N) and full.dtype == dtype
    assert _max_rel(full, truth) <= 1.25 * _max_rel(stock, truth) + 1e-4
    # Rows keep their bits at every row count, across 16-row fragment edges.
    for M in (4, 5, 6, 7, 8, 9, 16, 17, 33):
        part = nsq.skinny_qmm(x[:M], wq, s, b, K, N, bits=bits)
        assert mx.array_equal(part, full[:M]).item(), M


@needs_nax
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_q8_group_128_matches_reference_at_verify_rows(dtype):
    K, N = 1024, 384
    wq, s, b = _weights(K, N, 8, dtype, seed=128, group_size=128)
    x = _rows(nsq.MAX_ROWS, K, dtype, seed=5)
    truth = x.astype(mx.float32) @ (
        mx.dequantize(wq, s, b, group_size=128, bits=8).astype(mx.float32).T
    )
    stock = mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=128, bits=8)
    full = nsq.skinny_qmm(x, wq, s, b, K, N, bits=8, group_size=128)
    assert full.shape == (nsq.MAX_ROWS, N) and full.dtype == dtype
    assert _max_rel(full, truth) <= 1.25 * _max_rel(stock, truth) + 1e-4
    for M in (4, 6, 8, 16, 33):
        part = nsq.skinny_qmm(x[:M], wq, s, b, K, N, bits=8, group_size=128)
        assert mx.array_equal(part, full[:M]).item(), M


@needs_nax
@pytest.mark.parametrize("group_size", [64, 128])
def test_wide_q8_verify_keeps_identical_rows_across_batches(group_size, monkeypatch):
    assert vq.apply_verify_qmm_patch()
    K, N = 512, 65536
    linear = nn.QuantizedLinear(K, N, bias=False, group_size=group_size, bits=8)
    linear.weight, linear.scales, linear.biases = _weights(
        K, N, 8, mx.bfloat16, seed=21, group_size=group_size
    )
    x = _rows(16, K, mx.bfloat16, seed=22).reshape(2, 8, K)
    stock = linear(x)
    calls = []
    real = nsq.skinny_qmm

    def spy(x2, *args, **kwargs):
        calls.append((x2.shape[0], kwargs["group_size"]))
        return real(x2, *args, **kwargs)

    monkeypatch.setattr(nsq, "skinny_qmm", spy)
    vq.set_verify_qmm_armed(True)
    try:
        single = linear(x[:1])
        batched = linear(x)
    finally:
        vq.set_verify_qmm_armed(False)
    assert calls == [(8, group_size), (16, group_size)]
    assert mx.array_equal(single, batched[:1]).item()
    assert mx.allclose(batched, stock, atol=2e-2, rtol=2e-2).item()


def test_route_takes_only_supported_9_to_48_row_calls(monkeypatch):
    monkeypatch.setattr(vq, "is_nax_available", lambda: True)
    bf16 = mx.bfloat16
    for bits in nsq.BITS:
        for M in (9, 48):
            assert vq._verify_route(M, 6144, 5120, bits, 64, bf16) == "skinny"
    for bits in (4, 5, 6):
        for M in (8, 49):
            assert vq._verify_route(M, 6144, 5120, bits, 64, bf16) != "skinny"
    # 8-bit routes M=7..48 on gs=64 and M=9..16 (M=6..16 on wide lm_head) on gs=128.
    for M in (7, 8, 16):
        assert vq._verify_route(M, 2048, 8192, 8, 64, bf16) == "skinny"
    assert vq._verify_route(6, 2048, 8192, 8, 64, bf16) != "skinny"
    assert vq._verify_route(49, 6144, 5120, 8, 64, bf16) != "skinny"
    assert vq._verify_route(4, 2048, 248320, 8, 128, bf16) == "vk"
    for M in (6, 7, 8, 16):
        assert vq._verify_route(M, 2048, 248320, 8, 128, bf16) == "skinny"
    assert vq._verify_route(17, 2048, 248320, 8, 128, bf16) is None
    assert vq._verify_route(8, 2048, 6144, 8, 128, bf16) != "skinny"
    for M in (9, 16):
        assert vq._verify_route(M, 2048, 6144, 8, 128, bf16) == "skinny"
    assert nsq.split(248320, 8, group_size=128) == 8
    assert nsq.split(248320, 8, group_size=64) == 4
    # 9..16 rows replace mma only; narrower outputs keep stock's exact-code path.
    assert not vq.skinny_eligible(16, 4096, 1024, 4, 64, bf16)
    assert vq.skinny_eligible(17, 4096, 1024, 4, 64, bf16)
    for args in (
        (17, 4096, 512, 4, 64, bf16),
        (17, 6144, 5120, 3, 64, bf16),
        (17, 6144, 5120, 5, 128, bf16),
        (17, 6144, 5120, 5, 64, mx.float32),
        (8, 2112, 8192, 8, 128, bf16),
    ):
        assert not vq.skinny_eligible(*args), args
    monkeypatch.setattr(vq, "is_nax_available", lambda: False)
    assert not vq.skinny_eligible(17, 6144, 5120, 5, 64, bf16)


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
def test_armed_eight_row_call_follows_the_timing(monkeypatch):
    assert vq.apply_verify_qmm_patch()
    linear = _linear(4096, 4096, 4, mx.bfloat16, seed=15)
    x = _rows(16, 4096, mx.bfloat16, seed=16)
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
        sg8 = linear(x[:8].reshape(1, 8, 4096))
        assert calls == []
        monkeypatch.setattr(vq, "_tensor_wins", lambda *args: True)
        monkeypatch.setattr(vq, "_TENSOR_ROUTES", {})
        routed = linear(x[:8].reshape(1, 8, 4096))
        sixteen = linear(x.reshape(1, 16, 4096))
    finally:
        vq.set_verify_qmm_armed(False)
    assert calls == [8, 16]
    assert mx.array_equal(routed[0], sixteen[0, :8]).item()
    assert mx.allclose(routed, sg8, atol=2e-2, rtol=2e-2).item()
