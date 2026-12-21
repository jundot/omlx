import mlx.core as mx
import pytest

from omlx.model_settings import qsa_quant_params, validate_kv_compression_settings
from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch


@pytest.fixture(scope="module", autouse=True)
def _apply_qwen4_patch():
    apply_mlx_vlm_qwen4_exp_compat_patch()


def test_nvfp4_model_settings_and_params():
    validate_kv_compression_settings("nvfp4", 4)
    assert qsa_quant_params("nvfp4", 4) == (16, 4, "nvfp4")
    assert qsa_quant_params("affine8", 8) == (64, 8, "affine")
    with pytest.raises(ValueError):
        validate_kv_compression_settings("nvfp4", 8)


def test_quantize_nvfp4_qat_round_trip():
    from mlx_vlm.models.qwen4_exp import qsa_nax

    mx.random.seed(7)
    x = mx.random.normal((1, 2, 32, 256)).astype(mx.bfloat16)
    w, s = qsa_nax.quantize_nvfp4_qat(x)
    mx.eval(w, s)

    assert w.shape == (1, 2, 32, 32)
    assert w.dtype == mx.uint32
    assert s.shape == (1, 2, 32, 16)
    assert s.dtype == mx.uint8

    dq = mx.dequantize(w, s, None, group_size=16, bits=4, mode="nvfp4", dtype=mx.bfloat16)
    mx.eval(dq)
    err = mx.abs(dq.astype(mx.float32) - x.astype(mx.float32))
    assert float(err.mean()) < 0.1
    assert bool(mx.all(mx.isfinite(dq)))


def test_gather_dequant_nvfp4_matches_reference():
    from mlx_vlm.models.qwen4_exp import qsa_fast, qsa_nax

    mx.random.seed(11)
    x = mx.random.normal((1, 2, 128, 256)).astype(mx.bfloat16)
    w, s = qsa_nax.quantize_nvfp4_qat(x)
    idx = mx.array([[0, 5, 17, 63, 127, 4]], dtype=mx.int32)
    got = qsa_fast._gather_dequant_nvfp4_kv_rows((w, s), idx, out_dtype=mx.bfloat16)
    ref = mx.dequantize(
        w[:, :, idx[0], :],
        s[:, :, idx[0], :],
        None,
        group_size=16,
        bits=4,
        mode="nvfp4",
        dtype=mx.bfloat16,
    )
    mx.eval(got, ref)
    assert bool(mx.array_equal(got, ref))


def test_decode_nvfp4_kernel_matches_sdpa():
    from mlx_vlm.models.qwen4_exp import qsa_fast, qsa_nax

    mx.random.seed(13)
    B, KH, T, D, QH = 1, 2, 2560, 256, 16
    k = mx.random.normal((B, KH, T, D)).astype(mx.bfloat16)
    v = mx.random.normal((B, KH, T, D)).astype(mx.bfloat16)
    kw, ks = qsa_nax.quantize_nvfp4_qat(k)
    vw, vs = qsa_nax.quantize_nvfp4_qat(v)
    q = mx.random.normal((1, QH, 1, D)).astype(mx.bfloat16)
    sel = mx.arange(0, 2048, dtype=mx.int32)[None]

    got = qsa_fast._decode_qsa_sdpa_nvfp4(q, (kw, ks), (vw, vs), sel, D**-0.5)
    assert got is not None
    kd = mx.dequantize(kw[:, :, :2048, :], ks[:, :, :2048, :], None, group_size=16, bits=4, mode="nvfp4", dtype=mx.bfloat16)
    vd = mx.dequantize(vw[:, :, :2048, :], vs[:, :, :2048, :], None, group_size=16, bits=4, mode="nvfp4", dtype=mx.bfloat16)
    ref = mx.fast.scaled_dot_product_attention(q, kd, vd, scale=D**-0.5)
    mx.eval(got, ref)
    diff = mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))
    assert float(diff.mean()) < 1e-3
    assert float(diff.max()) < 5e-3


def test_prefill_nax_nvfp4_kernel_matches_sdpa():
    from mlx_vlm.models.qwen4_exp import qsa_fast, qsa_nax

    if not qsa_nax.nax_available():
        pytest.skip("NAX GPU required")

    mx.random.seed(17)
    B, KH, T, D, QH = 1, 2, 2560, 256, 16
    k = mx.random.normal((B, KH, T, D)).astype(mx.bfloat16)
    v = mx.random.normal((B, KH, T, D)).astype(mx.bfloat16)
    kw, ks = qsa_nax.quantize_nvfp4_qat(k)
    vw, vs = qsa_nax.quantize_nvfp4_qat(v)
    q = mx.random.normal((1, QH, 32, D)).astype(mx.bfloat16)
    sel_blk = mx.broadcast_to(mx.arange(0, 512, dtype=mx.int32)[None, None, :], (1, 32, 512))

    got = qsa_fast._nax_sparse_gqa_attention_nvfp4(q, (kw, ks), (vw, vs), sel_blk, q_offset=2048)
    assert got is not None
    kd = mx.dequantize(kw[:, :, :2049, :], ks[:, :, :2049, :], None, group_size=16, bits=4, mode="nvfp4", dtype=mx.bfloat16)
    vd = mx.dequantize(vw[:, :, :2049, :], vs[:, :, :2049, :], None, group_size=16, bits=4, mode="nvfp4", dtype=mx.bfloat16)
    ref0 = mx.fast.scaled_dot_product_attention(q[:, :, :1, :], kd, vd, scale=D**-0.5).transpose(0, 2, 1, 3)
    mx.eval(got, ref0)
    diff = mx.abs(got[:, :1, :, :].astype(mx.float32) - ref0.astype(mx.float32))
    assert float(diff.mean()) < 1e-3
    assert float(diff.max()) < 5e-3


def test_qsa_quantized_cache_nvfp4_update_and_nbytes():
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache, QSAQuantizedKVCache

    cache = QSAQuantizedKVCache(group_size=16, bits=4, mode="nvfp4")
    k = mx.random.normal((1, 2, 16, 256)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, 16, 256)).astype(mx.bfloat16)
    qk, qv = cache.update_and_fetch(k, v)
    mx.eval(qk[0], qk[1], qv[0], qv[1])
    assert len(qk) == 2 and len(qv) == 2
    assert cache.mode == "nvfp4"
    # Per token across 2 KV heads, D=256: K+V = 2 * 2 * (32*4 + 16) = 576 bytes/token
    # (note: cache buffer pre-allocates step=8192, so check allocated bytes / capacity)
    assert cache.keys[0].shape[-1] == 32 and cache.keys[1].shape[-1] == 16
    cap = cache.keys[0].shape[2]
    assert cache.nbytes == cap * 576

    bf16 = QSAKVCache()
    bf16.update_and_fetch(k, v)
    q = bf16.to_quantized(group_size=16, bits=4, mode="nvfp4")
    assert isinstance(q, QSAQuantizedKVCache) and q.mode == "nvfp4"
    assert len(q.keys) == 2 and q.offset == 16


def test_quantize_kv_nvfp4_fused_bit_exact_with_transposed_views():
    from mlx_vlm.models.qwen4_exp import qsa_nax

    mx.random.seed(23)
    k_bshd = mx.random.normal((1, 128, 2, 256)).astype(mx.bfloat16)
    v_bshd = mx.random.normal((1, 128, 2, 256)).astype(mx.bfloat16)
    k = k_bshd.transpose(0, 2, 1, 3)
    v = v_bshd.transpose(0, 2, 1, 3)

    fkw, fks, fvw, fvs = qsa_nax.quantize_kv_nvfp4_fused(k, v)
    rkw, rks = qsa_nax.quantize_nvfp4_qat(k)
    rvw, rvs = qsa_nax.quantize_nvfp4_qat(v)
    mx.eval(fkw, fks, fvw, fvs, rkw, rks, rvw, rvs)

    assert bool(mx.array_equal(fkw, rkw))
    assert bool(mx.array_equal(fks, rks))
    assert bool(mx.array_equal(fvw, rvw))
    assert bool(mx.array_equal(fvs, rvs))
