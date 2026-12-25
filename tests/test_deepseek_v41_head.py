import mlx.core as mx
import numpy as np
import pytest

from omlx.patches.deepseek_v41.head import project_argmax, project_logits


@pytest.mark.parametrize("length", [1, 3, 5, 8])
@pytest.mark.parametrize("width", [256, 264, 5120])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_bf16_head_fp32_accumulation_and_repeatability(width, dtype, length):
    mx.random.seed(190)
    weight = (mx.random.normal((4099, width)) * 0.05).astype(mx.bfloat16)
    x = mx.random.normal((1, length, width)).astype(dtype)
    actual = project_logits(x, weight)
    repeated = project_logits(x, weight)
    mx.eval(actual, repeated)
    assert actual.dtype == mx.float32
    assert actual.shape == (1, length, 4099)
    reference = (
        np.asarray(x.astype(mx.float32)).astype(np.float64)
        @ np.asarray(weight.astype(mx.float32)).astype(np.float64).T
    )
    np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=5e-5)
    np.testing.assert_array_equal(actual, repeated)


@pytest.mark.parametrize("shape", [(1, 3, 256), (2, 1, 256), (8, 1, 256), (2, 4, 256)])
def test_multi_token_head_retains_full_logits(shape):
    mx.random.seed(192)
    weight = mx.random.normal((4099, shape[-1])).astype(mx.bfloat16)
    x = mx.random.normal(shape)
    actual = project_logits(x, weight)
    reference = x @ weight.astype(mx.float32).T
    assert actual.shape == (*shape[:-1], 4099)
    np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=5e-5)
    independent = mx.concatenate(
        [project_logits(row[None], weight) for row in x.reshape(-1, shape[-1])], axis=0
    ).reshape(actual.shape)
    np.testing.assert_array_equal(actual, independent)


@pytest.mark.parametrize("length", [1, 4, 6, 7, 8, 12, 16])
@pytest.mark.parametrize("width", [256, 264, 5120])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_project_argmax_parity_and_batch_invariance(length, width, dtype):
    mx.random.seed(2026)
    vocab = 4099
    weight = (mx.random.normal((vocab, width)) * 0.05).astype(mx.bfloat16)
    x = mx.random.normal((1, length, width)).astype(dtype)
    idx, max_val = project_argmax(x, weight, return_max=True)
    idx_only = project_argmax(x, weight)
    logits_ref = project_logits(x, weight)
    ref_idx = mx.argmax(logits_ref, axis=-1).astype(mx.uint32)
    ref_max = mx.max(logits_ref, axis=-1)
    mx.eval(idx, max_val, idx_only, ref_idx, ref_max)
    assert idx.dtype == mx.uint32
    assert idx.shape == (1, length)
    assert max_val.shape == (1, length)
    np.testing.assert_array_equal(idx, idx_only)
    np.testing.assert_array_equal(idx, ref_idx)
    np.testing.assert_allclose(max_val, ref_max, rtol=1e-5, atol=1e-5)
    # Batch invariance: each row in an NQ-row call must be bitwise identical to NQ=1.
    singles = mx.concatenate(
        [project_argmax(x[:, j : j + 1, :], weight) for j in range(length)], axis=1
    )
    mx.eval(singles)
    np.testing.assert_array_equal(idx, singles)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_project_argmax_exact_tie_breaks_lowest_index(dtype):
    # Construct identical winning rows across multiple TGs/stripes to verify strict
    # lowest-index tie-breaking matching mx.argmax.
    vocab, width = 2000, 256
    w_np = np.zeros((vocab, width), dtype=np.float32)
    w_np[37, :] = 1.0
    w_np[513, :] = 1.0
    w_np[1999, :] = 1.0
    w_np[12, :] = 0.5
    weight = mx.array(w_np).astype(mx.bfloat16)
    x = mx.ones((1, 8, width), dtype=dtype)
    idx, vals = project_argmax(x, weight, return_max=True)
    mx.eval(idx, vals)
    np.testing.assert_array_equal(np.asarray(idx), np.full((1, 8), 37, dtype=np.uint32))
    np.testing.assert_allclose(np.asarray(vals), np.full((1, 8), 256.0, dtype=np.float32))


def test_project_argmax_multi_stripe_large_vocab():
    # Exercises STRIPES=4 (NSG=8, R=4 -> 128 rows/TG) and STRIPES=2 (NSG=4, R=4 -> 64 rows/TG).
    mx.random.seed(707)
    vocab, width = 18000, 256
    weight = (mx.random.normal((vocab, width)) * 0.05).astype(mx.bfloat16)
    for nq in (1, 6, 8, 10):
        x = mx.random.normal((1, nq, width)).astype(mx.bfloat16)
        idx = project_argmax(x, weight)
        ref = mx.argmax(project_logits(x, weight), axis=-1).astype(mx.uint32)
        mx.eval(idx, ref)
        np.testing.assert_array_equal(idx, ref)
