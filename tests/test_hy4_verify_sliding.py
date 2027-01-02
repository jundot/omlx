# SPDX-License-Identifier: Apache-2.0
"""Compare short sliding verification against the installed MLX SDPA path."""

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from omlx.custom_kernels.nax import is_nax_available  # noqa: E402
from omlx.patches.hy_v4 import layers, verify_dispatch  # noqa: E402


@pytest.mark.parametrize("rows", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("full_window", [False, True])
def test_sliding_values_match_stock_with_mask_and_sinks(monkeypatch, rows, full_window):
    if not is_nax_available():
        pytest.skip("needs M5 tensor units")

    with mx.stream(mx.gpu):
        mx.random.seed(2049 + rows)
        keys = 512 if full_window else 511 + rows

        def normal(shape):
            return (mx.random.normal(shape) * 0.33).astype(mx.bfloat16)

        q = normal((1, 64, rows, 512))
        q_pe = normal((1, 64, rows, 64))
        latent = normal((1, 1, keys, 512))
        k_pe = normal((1, 1, keys, 64))
        sinks = normal((64,))
        columns = mx.arange(keys)[None, :]
        row_end = mx.arange(keys - rows, keys)[:, None]
        mask = (columns >= (row_end - 511)) & (columns != 7) & (columns != 21)
        attention = SimpleNamespace(
            kind="sliding",
            embed_q=lambda value: value,
            unembed_out=lambda value: value,
            scale=256**-0.5,
        )
        inputs = attention, q, q_pe, latent, k_pe, None, mask[None, None], sinks
        monkeypatch.setattr(verify_dispatch, "eligible", lambda _: False)
        expected = layers.Attention._verify(*inputs)

        called = []
        original = layers._sliding_shared_values

        def shared(*args):
            called.append(True)
            return original(*args)

        monkeypatch.setattr(layers, "_sliding_shared_values", shared)
        monkeypatch.setattr(verify_dispatch, "eligible", lambda _: True)
        actual = layers.Attention._verify(*inputs)

        assert called == [True]
        assert mx.array_equal(expected.view(mx.uint16), actual.view(mx.uint16)).item()


@pytest.mark.parametrize("cursor", [139, 512])
@pytest.mark.parametrize("rows,accepted", [(2, 1), (4, 1), (6, 4), (8, 4)])
def test_sliding_append_and_undo_use_the_stock_layout(cursor, rows, accepted):
    if not mx.metal.is_available():
        pytest.skip("needs Metal")

    from mlx_lm.models.cache import RotatingKVCache

    from omlx.cache._rotating_subclass import PrefillReadyRotatingKVCache
    from omlx.patches.hy_v4.verify_layers import _append, _sliding_layout
    from omlx.patches.mlx_lm_mtp import cache_rollback

    cache_rollback.apply()
    window = PrefillReadyRotatingKVCache(512)
    baseline = RotatingKVCache(512)
    mx.random.seed(813 + rows + cursor)

    def normal(count, dims):
        return mx.random.normal((1, 1, count, dims)).astype(mx.bfloat16)

    keys, values = normal(512, 512), normal(512, 64)
    new_keys, new_values = normal(rows, 512), normal(rows, 64)
    for item in (window, baseline):
        item.keys, item.values, item.offset, item._idx = keys, values, 4096, cursor
    assert _sliding_layout(window) == (4096, cursor, 512)

    def compare():
        assert (window.offset, window._idx) == (baseline.offset, baseline._idx)
        for a, b in zip((window.keys, window.values), (baseline.keys, baseline.values)):
            assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()

    start = mx.array([(cursor + 1) % 512], dtype=mx.uint32)
    baseline.update_and_fetch(new_keys, new_values)
    cache_rollback.set_undo_armed(True)
    try:
        cache_rollback.stage_functional_rotating_update(
            window, new_keys, new_values, decode_consistent=False
        )
    finally:
        cache_rollback.set_undo_armed(False)
    window.keys, window.values = _append(keys, values, new_keys, new_values, start)
    window.offset += rows
    window._idx = window.keys.shape[2]
    compare()

    assert window.trim(rows - accepted) == rows - accepted
    baseline.keys, baseline.values, baseline.offset, baseline._idx = (
        keys,
        values,
        4096,
        cursor,
    )
    baseline.update_and_fetch(new_keys[:, :, :accepted], new_values[:, :, :accepted])
    compare()


@pytest.mark.parametrize(
    ("b", "h", "length", "kn", "window", "dtype", "with_sinks"),
    [
        (1, 4, 17, 17, 512, mx.bfloat16, True),
        (1, 8, 128, 640, 512, mx.bfloat16, True),
        (1, 4, 100, 300, 64, mx.bfloat16, True),
        (1, 4, 33, 544, 512, mx.float16, True),
        (1, 4, 33, 544, 512, mx.bfloat16, False),
    ],
)
def test_swa_nax_split_matches_sdpa(b, h, length, kn, window, dtype, with_sinks):
    from omlx.patches.hy_v4.swa_nax import available, swa_attention_nax_split

    if not available():
        pytest.skip("M5 NAX GPU required")
    mx.random.seed(0)
    q_nope = mx.random.normal((b, h, length, 192), dtype=dtype)
    q_pe = mx.random.normal((b, h, length, 64), dtype=dtype)
    k_nope = mx.random.normal((b, h, kn, 192), dtype=dtype)
    k_pe = mx.random.normal((b, 1, kn, 64), dtype=dtype)
    v = mx.random.normal((b, h, kn, 256), dtype=dtype)
    sinks = (
        (mx.random.normal((h,), dtype=mx.float32) * 0.5).astype(dtype)
        if with_sinks
        else None
    )
    q = mx.concatenate([q_nope, q_pe], axis=-1)
    k = mx.concatenate([k_nope, mx.broadcast_to(k_pe, (b, h, kn, 64))], axis=-1)
    rows = mx.arange(kn - length, kn)[:, None]
    cols = mx.arange(kn)[None, :]
    mask = (cols <= rows) & ((rows - cols) < window)
    ref = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=256**-0.5, mask=mask, sinks=sinks
    )
    got = swa_attention_nax_split(
        q_nope, q_pe, k_nope, k_pe, v, 256**-0.5, window, sinks=sinks
    )
    assert got is not None
    mx.eval(ref, got)
    assert not mx.isnan(got).any().item()
    assert not mx.isinf(got).any().item()
    diff = mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))
    assert float(diff.max().item()) < (0.03 if dtype == mx.bfloat16 else 0.01)
    assert float(diff.mean().item()) < (0.002 if dtype == mx.bfloat16 else 0.0005)


def test_swa_nax_split_batched_left_padding():
    from omlx.patches.hy_v4.swa_nax import available, swa_attention_nax_split

    if not available():
        pytest.skip("M5 NAX GPU required")
    mx.random.seed(11)
    b, h, length, kn, window = 4, 8, 96, 608, 512
    q_nope = (mx.random.normal((b, h, length, 192)) * 0.3).astype(mx.bfloat16)
    q_pe = (mx.random.normal((b, h, length, 64)) * 0.3).astype(mx.bfloat16)
    k_nope = (mx.random.normal((b, h, kn, 192)) * 0.3).astype(mx.bfloat16)
    k_pe = (mx.random.normal((b, 1, kn, 64)) * 0.3).astype(mx.bfloat16)
    v = (mx.random.normal((b, h, kn, 256)) * 0.3).astype(mx.bfloat16)
    sinks = (mx.random.normal((h,)) * 0.5).astype(mx.float32)
    left_padding = mx.array([-40, 0, 520, 560], dtype=mx.int32)

    q = mx.concatenate([q_nope, q_pe], axis=-1)
    k = mx.concatenate([k_nope, mx.broadcast_to(k_pe, (b, h, kn, 64))], axis=-1)
    rows = mx.arange(kn - length, kn)[None, None, :, None]
    cols = mx.arange(kn)[None, None, None, :]
    lp = mx.maximum(left_padding, 0)[:, None, None, None]
    mask = (cols <= rows) & ((rows - cols) < window) & (cols >= lp)
    ref = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=256**-0.5, mask=mask, sinks=sinks.astype(mx.bfloat16)
    )
    got = swa_attention_nax_split(
        q_nope,
        q_pe,
        k_nope,
        k_pe,
        v,
        256**-0.5,
        window,
        sinks=sinks,
        left_padding=left_padding,
    )
    assert got is not None
    mx.eval(ref, got)
    assert not mx.isnan(got).any().item()
    assert not mx.isinf(got).any().item()
    q_abs = mx.arange(kn - length, kn)[None, None, :, None]
    valid_q = q_abs >= lp
    diff = mx.where(
        valid_q, mx.abs(ref.astype(mx.float32) - got.astype(mx.float32)), 0.0
    )
    assert float(diff.max().item()) < 0.03
    assert float(diff.mean().item()) < 0.002


def test_swa_nax_guards_and_cpu_device():
    from omlx.patches.hy_v4 import swa_nax

    q_nope = mx.zeros((1, 4, 32, 192), dtype=mx.bfloat16)
    q_pe = mx.zeros((1, 4, 32, 64), dtype=mx.bfloat16)
    k_nope = mx.zeros((1, 4, 32, 192), dtype=mx.bfloat16)
    k_pe = mx.zeros((1, 1, 32, 64), dtype=mx.bfloat16)
    v = mx.zeros((1, 4, 32, 256), dtype=mx.bfloat16)

    swa_nax.available.cache_clear()
    orig = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        assert (
            swa_nax.swa_attention_nax_split(
                q_nope, q_pe, k_nope, k_pe, v, 256**-0.5, 512
            )
            is None
        )
        cpu_avail = swa_nax.available()
    finally:
        mx.set_default_device(orig)

    if not swa_nax.available():
        pytest.skip("M5 NAX GPU required")
    assert cpu_avail is True
    for kw in (
        {"sinks": mx.zeros((2,))},
        {"left_padding": mx.zeros((2,), dtype=mx.int32)},
        {"q_offset": 1},
    ):
        assert (
            swa_nax.swa_attention_nax_split(
                q_nope, q_pe, k_nope, k_pe, v, 256**-0.5, 512, **kw
            )
            is None
        )


def test_swa_nax_prefill_integration_and_fallbacks(monkeypatch):
    from mlx_lm.models.cache import BatchRotatingKVCache, RotatingKVCache
    from mlx_lm.models.mla import MultiLinear

    from omlx.patches.hy_v4 import swa_nax
    from omlx.patches.mlx_lm_mtp import cache_rollback

    if not swa_nax.available():
        pytest.skip("M5 NAX GPU required")
    cache_rollback.apply()
    mx.random.seed(7)
    h, rank, window = 4, 64, 512
    embed_q = MultiLinear(192, rank, h)
    unembed_out = MultiLinear(rank, 256, h)
    embed_q.weight = embed_q.weight.astype(mx.bfloat16)
    unembed_out.weight = unembed_out.weight.astype(mx.bfloat16)
    sinks_f32 = (mx.random.normal((h,)) * 0.5).astype(mx.float32)
    attn = SimpleNamespace(
        kind="sliding",
        window=window,
        num_heads=h,
        v_head_dim=256,
        scale=256**-0.5,
        embed_q=embed_q,
        unembed_out=unembed_out,
        learnable_sink_param=sinks_f32,
    )

    c0 = RotatingKVCache(max_size=window, keep=0)
    c1 = RotatingKVCache(max_size=window, keep=0)
    c0.update_and_fetch(
        (mx.random.normal((1, 1, 550, rank)) * 0.2).astype(mx.bfloat16),
        (mx.random.normal((1, 1, 550, 64)) * 0.2).astype(mx.bfloat16),
    )
    c1.update_and_fetch(
        (mx.random.normal((1, 1, 120, rank)) * 0.2).astype(mx.bfloat16),
        (mx.random.normal((1, 1, 120, 64)) * 0.2).astype(mx.bfloat16),
    )
    bc = BatchRotatingKVCache.merge([c0, c1])
    bc.update_and_fetch(
        (mx.random.normal((2, 1, 1, rank)) * 0.2).astype(mx.bfloat16),
        (mx.random.normal((2, 1, 1, 64)) * 0.2).astype(mx.bfloat16),
    )
    length = 64
    mask = bc.make_mask(length, window_size=window, return_array=True)
    latent, k_pe = bc.update_and_fetch(
        (mx.random.normal((2, 1, length, rank)) * 0.2).astype(mx.bfloat16),
        (mx.random.normal((2, 1, length, 64)) * 0.2).astype(mx.bfloat16),
    )
    q_nope = (mx.random.normal((2, h, length, 192)) * 0.2).astype(mx.bfloat16)
    q_pe = (mx.random.normal((2, h, length, 64)) * 0.2).astype(mx.bfloat16)
    sinks_bf16 = sinks_f32.astype(mx.bfloat16)

    got = layers.Attention._prefill(
        attn, q_nope, q_pe, latent, k_pe, None, mask, sinks_bf16, kv_cache=bc
    )
    with monkeypatch.context() as mp:
        mp.setattr(swa_nax, "available", lambda: False)
        ref = layers.Attention._prefill(
            attn, q_nope, q_pe, latent, k_pe, None, mask, sinks_bf16, kv_cache=bc
        )
    mx.eval(got, ref)
    diff = mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))
    assert float(diff.max().item()) < 0.03
    assert float(diff.mean().item()) < 0.002

    bc._lengths = mx.array([580, 185], dtype=mx.int32)
    monkeypatch.setattr(
        swa_nax,
        "swa_attention_nax_split",
        lambda *a, **kw: pytest.fail("must bypass swa_nax when _lengths is set"),
    )
    fallback = layers.Attention._prefill(
        attn, q_nope, q_pe, latent, k_pe, None, mask, sinks_bf16, kv_cache=bc
    )
    mx.eval(fallback)
    assert fallback.shape == (2, h, length, 256)
