# SPDX-License-Identifier: Apache-2.0
"""Decode SDPA (decode_fast) matches mx.fast.scaled_dot_product_attention."""

import pytest
import mlx.core as mx

fast = pytest.importorskip("omlx.custom_kernels.attention.fast")

@pytest.mark.skipif(
    not fast.NATIVE_AVAILABLE, reason="native extension not built"
)
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize(
    "B,H,Hkv,qL,kL,D,V",
    [
        (1, 8, 1, 1, 512, 128, 128),
        (1, 8, 1, 1, 4096, 128, 128),
        (1, 8, 1, 4, 2048, 128, 128),  # causal, gqa*qL = 32 (limit)
        (1, 4, 4, 1, 1024, 64, 64),  # MHA
        (2, 8, 2, 1, 1500, 96, 96),  # odd kL, head 96
        (1, 8, 1, 1, 777, 128, 128),  # odd kL 1-pass
        (1, 16, 2, 1, 16384, 128, 128),
        # Large heads need the full 1024-thread pipeline in both passes.
        (1, 8, 1, 1, 512, 192, 128),
        (1, 8, 1, 4, 2048, 192, 128),
        (1, 8, 1, 1, 512, 256, 256),
        (1, 8, 1, 4, 2048, 256, 256),
    ],
)
def test_matches_mx_fast(dtype, B, H, Hkv, qL, kL, D, V):
    mx.random.seed(0)
    q = mx.random.normal((B, H, qL, D)).astype(dtype)
    k = mx.random.normal((B, Hkv, kL, D)).astype(dtype)
    v = mx.random.normal((B, Hkv, kL, V)).astype(dtype)
    scale = 1.0 / (D ** 0.5)
    causal = qL > 1
    assert fast._ext.sdpa_decode_supported(q, k, v)
    out = fast._ext.sdpa_decode(q, k, v, scale, causal)
    if causal:
        mask = mx.triu(mx.full((qL, kL), float("-inf")), k=kL - qL + 1)
        mask = mask.astype(dtype)
    else:
        mask = None
    # mlx: at D >= 192 the vector SDPA kernel asks for more threads than M1/M2 allow
    ref = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=scale, mask=mask, stream=mx.cpu
    )
    mx.eval(out, ref)
    tol = 1e-5 if dtype == mx.float32 else 5e-3
    assert mx.allclose(out, ref, atol=tol, rtol=tol).item()


def test_wrapper_falls_back_for_long_query():
    q = mx.random.normal((1, 4, 16, 64))  # qL=16 > 8: not decode mode
    k = mx.random.normal((1, 4, 64, 64))
    v = mx.random.normal((1, 4, 64, 64))
    out = fast.sdpa_decode(q, k, v, 0.125)
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
    mx.eval(out, ref)
    assert mx.allclose(out, ref, atol=1e-5, rtol=1e-5).item()
