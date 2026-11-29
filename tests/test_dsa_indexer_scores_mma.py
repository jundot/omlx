"""Bit-exactness tests for the DSA indexer score kernels.

dsa_indexer_scores_mma (zero-per-head-barrier from-scratch simdgroup GEMM,
~1.37x over Steel on M2 Ultra) must be BIT-IDENTICAL to the Steel
dsa_indexer_scores for every configuration it serves: bf16, H=64, D=128,
weights [B, L, H], non-causal, mask_ratio 0 or the fused pooled-ratio mask,
across tile-aligned and unaligned M/N (the boundary-kernel path) and
chunked-prefill mask offsets.
"""

import mlx.core as mx
import numpy as np
import pytest

from omlx.custom_kernels.sparse_index import fast as glm_fast

_MASK_FOLD_AVAILABLE = (
    glm_fast.is_native_available()
    and glm_fast._EXT_MASK_FOLD
    and glm_fast.has_symbol("dsa_indexer_scores")
    and glm_fast.has_symbol("dsa_topk_indices")
)
_MMA_SCORE_AVAILABLE = (
    glm_fast.is_native_available()
    and glm_fast._EXT_MASK_FOLD
    and glm_fast._EXT_MMA_SCORE
    and glm_fast.has_symbol("dsa_indexer_scores")
    and glm_fast.has_symbol("dsa_indexer_scores_mma")
)


def _reference_mask(L, P, ratio, q_offset):
    """PoolingCache.make_mask semantics for a pooled-ratio mask."""
    rows = mx.arange(L)[:, None]
    cols = mx.arange(P)[None, :]
    return cols < ((q_offset + rows + 1) // ratio)


def _bit_equal(a, b):
    mx.eval(a, b)
    return bool(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)))


@pytest.mark.skipif(
    not _MASK_FOLD_AVAILABLE,
    reason="fold-aware glm_moe_dsa native extension not built",
)
@pytest.mark.parametrize(
    "L,P,dtype",
    [
        (1, 513, mx.bfloat16),
        (63, 575, mx.bfloat16),
        (65, 577, mx.bfloat16),
        (127, 639, mx.bfloat16),
        (65, 577, mx.float16),
    ],
)
def test_unaligned_tail_matches_zero_padded_reference(L, P, dtype):
    """Partial M/N tiles must match the old aligned kernel domain exactly."""
    mx.random.seed(19)
    H, D = 64, 128
    q = mx.random.normal((1, H, L, D)).astype(dtype)
    pooled = mx.random.normal((1, 1, P, D)).astype(dtype)
    weights = mx.random.normal((1, L, H)).astype(dtype)

    actual = glm_fast.dsa_indexer_scores(q, pooled, weights, causal=False)

    padded_l = ((L + 63) // 64) * 64
    padded_p = ((P + 63) // 64) * 64
    padded_q = mx.pad(q, ((0, 0), (0, 0), (0, padded_l - L), (0, 0)))
    padded_pool = mx.pad(
        pooled,
        ((0, 0), (0, 0), (0, padded_p - P), (0, 0)),
    )
    padded_weights = mx.pad(
        weights, ((0, 0), (0, padded_l - L), (0, 0))
    )
    reference = glm_fast.dsa_indexer_scores(
        padded_q,
        padded_pool,
        padded_weights,
        causal=False,
    )[:, :, :L, :P]

    assert actual.shape == (1, 1, L, P)
    assert _bit_equal(actual, reference)

    indices = glm_fast.dsa_topk_indices(actual, 512, bucketed=False)
    mx.eval(indices)
    assert indices.shape == (1, 1, L, 512)
    assert bool(mx.all(indices < P).item())


@pytest.mark.skipif(
    not _MASK_FOLD_AVAILABLE,
    reason="fold-aware glm_moe_dsa native extension not built",
)
@pytest.mark.parametrize(
    "L,P,ratio,q_offset,dtype",
    [
        (128, 1088, 4, 256, mx.bfloat16),
        (64, 2048, 4, 0, mx.bfloat16),
        (128, 2560, 128, 1024, mx.bfloat16),
        (128, 1088, 4, 256, mx.float16),
        (65, 577, 4, 256, mx.bfloat16),
    ],
)
def test_fused_mask_bit_identical(L, P, ratio, q_offset, dtype):
    mx.random.seed(42)
    H, D = 64, 128
    q = mx.random.normal((1, H, L, D)).astype(dtype)
    pooled = mx.random.normal((1, P, D)).astype(dtype)
    weights = mx.random.normal((1, L, H)).astype(dtype)

    mask = _reference_mask(L, P, ratio, q_offset)
    ref = glm_fast.dsa_indexer_scores(q, pooled[:, None], weights, causal=False)
    ref = mx.where(mask[None, None], ref, mx.finfo(ref.dtype).min)
    fused = glm_fast.dsa_indexer_scores(
        q,
        pooled[:, None],
        weights,
        causal=False,
        mask_ratio=ratio,
        mask_q_offset=q_offset,
    )

    assert fused.shape == ref.shape
    assert _bit_equal(fused, ref), "fused mask output differs bitwise from reference"

    k = min(512, P)
    idx_ref = glm_fast.dsa_topk_indices(ref, k, bucketed=False)
    idx_fused = glm_fast.dsa_topk_indices(fused, k, bucketed=False)
    mx.eval(idx_ref, idx_fused)
    assert bool(mx.array_equal(idx_ref, idx_fused)), "top-k indices differ"


@pytest.mark.skipif(
    not _MASK_FOLD_AVAILABLE,
    reason="fold-aware glm_moe_dsa native extension not built",
)
def test_mask_ratio_zero_matches_unmasked():
    mx.random.seed(7)
    H, D, L, P = 64, 128, 64, 512
    q = mx.random.normal((1, H, L, D)).astype(mx.bfloat16)
    pooled = mx.random.normal((1, P, D)).astype(mx.bfloat16)
    weights = mx.random.normal((1, L, H)).astype(mx.bfloat16)

    plain = glm_fast.dsa_indexer_scores(q, pooled[:, None], weights, causal=False)
    zero_ratio = glm_fast.dsa_indexer_scores(
        q, pooled[:, None], weights, causal=False, mask_ratio=0, mask_q_offset=0
    )
    assert _bit_equal(plain, zero_ratio)


def _inputs(M, N, seed=42):
    mx.random.seed(seed)
    q = mx.random.uniform(-0.5, 0.5, (1, 64, M, 128)).astype(mx.bfloat16)
    k = mx.random.uniform(-0.5, 0.5, (1, 1, N, 128)).astype(mx.bfloat16)
    w = mx.random.uniform(-0.5, 0.5, (1, M, 64)).astype(mx.bfloat16)
    mx.eval(q, k, w)
    return q, k, w


@pytest.mark.parametrize(
    "M,N,mask_ratio,mask_q_offset",
    [
        # aligned (interior kernel only)
        (128, 512, 4, 0),
        (256, 1024, 4, 0),
        (64, 64, 4, 0),
        (512, 4096, 4, 4096),
        # unaligned M and/or N (boundary kernel active) — production N is
        # NOT tile-aligned (observed live: N=11999)
        (895, 1999, 4, 4096),
        (947, 1007, 4, 0),
        (512, 1999, 4, 2048),
        (64, 65, 4, 0),
        # mask modes
        (256, 1024, 0, 0),
        (256, 1024, 1, 0),
    ],
)
@pytest.mark.skipif(
    not _MMA_SCORE_AVAILABLE,
    reason="glm_moe_dsa native extension with the MMA score kernel not built",
)
def test_mma_scores_bit_exact_vs_steel(M, N, mask_ratio, mask_q_offset):
    q, k, w = _inputs(M, N)
    ref = glm_fast.dsa_indexer_scores(
        q,
        k,
        w,
        causal=False,
        mask_ratio=mask_ratio,
        mask_q_offset=mask_q_offset,
    )
    got = glm_fast.dsa_indexer_scores_mma(
        q, k, w, mask_ratio=mask_ratio, mask_q_offset=mask_q_offset
    )
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert _bit_equal(ref, got)


@pytest.mark.skipif(
    not _MMA_SCORE_AVAILABLE,
    reason="glm_moe_dsa native extension with the MMA score kernel not built",
)
def test_mma_scores_second_seed():
    q, k, w = _inputs(256, 1024, seed=7)
    ref = glm_fast.dsa_indexer_scores(
        q, k, w, causal=False, mask_ratio=4, mask_q_offset=0
    )
    got = glm_fast.dsa_indexer_scores_mma(q, k, w, mask_ratio=4, mask_q_offset=0)
    assert _bit_equal(ref, got)


@pytest.mark.skipif(
    not _MMA_SCORE_AVAILABLE,
    reason="glm_moe_dsa native extension with the MMA score kernel not built",
)
def test_mma_scores_batched():
    # B > 1 exercises the per-batch base-pointer arithmetic (tgpig.z), which
    # the B=1 matrix above never touches.
    mx.random.seed(13)
    q = mx.random.uniform(-0.5, 0.5, (3, 64, 895, 128)).astype(mx.bfloat16)
    k = mx.random.uniform(-0.5, 0.5, (3, 1, 1999, 128)).astype(mx.bfloat16)
    w = mx.random.uniform(-0.5, 0.5, (3, 895, 64)).astype(mx.bfloat16)
    mx.eval(q, k, w)
    ref = glm_fast.dsa_indexer_scores(
        q, k, w, causal=False, mask_ratio=4, mask_q_offset=4096
    )
    got = glm_fast.dsa_indexer_scores_mma(
        q, k, w, mask_ratio=4, mask_q_offset=4096
    )
    assert _bit_equal(ref, got)


@pytest.mark.skipif(
    not _MMA_SCORE_AVAILABLE,
    reason="glm_moe_dsa native extension with the MMA score kernel not built",
)
def test_mma_scores_rejects_unsupported_configs():
    # fp16 (kernel is bf16-only)
    q, k, w = _inputs(128, 512)
    with pytest.raises(Exception):
        glm_fast.dsa_indexer_scores_mma(
            q.astype(mx.float16), k.astype(mx.float16), w.astype(mx.float16)
        )
    # H != 64 (the GLM caller's H=32 must never land here)
    mx.random.seed(0)
    q32 = mx.random.uniform(-0.5, 0.5, (1, 32, 128, 128)).astype(mx.bfloat16)
    w32 = mx.random.uniform(-0.5, 0.5, (1, 128, 32)).astype(mx.bfloat16)
    with pytest.raises(Exception):
        glm_fast.dsa_indexer_scores_mma(q32, k, w32)
    # weights rank 4 (LH layout only)
    with pytest.raises(Exception):
        glm_fast.dsa_indexer_scores_mma(q, k, w[..., None])


@pytest.mark.skipif(
    not _MMA_SCORE_AVAILABLE,
    reason="glm_moe_dsa native extension with the MMA score kernel not built",
)
def test_mma_topk_selection_matches_steel():
    # end-of-pipeline check: identical scores must give identical indices
    q, k, w = _inputs(512, 4096)
    ref = glm_fast.dsa_indexer_scores(
        q, k, w, causal=False, mask_ratio=4, mask_q_offset=4096
    )
    got = glm_fast.dsa_indexer_scores_mma(
        q, k, w, mask_ratio=4, mask_q_offset=4096
    )
    idx_ref = glm_fast.dsa_topk_indices(ref, 512)
    idx_got = glm_fast.dsa_topk_indices(got, 512)
    mx.eval(idx_ref, idx_got)
    assert bool(mx.array_equal(idx_ref, idx_got))


def _metal_topk_available() -> bool:
    if not mx.metal.is_available():
        return False
    if not glm_fast.is_native_available() or not glm_fast.has_symbol(
        "dsa_topk_indices"
    ):
        return False
    try:
        scores = mx.zeros((1, 1, 1, 57345), dtype=mx.float16)
        mx.eval(glm_fast.dsa_topk_indices(scores, 512, bucketed=False))
        return True
    except (RuntimeError, ValueError):
        return False


_RAW_SCORE_BITS = (
    0x0000,  # +0.0
    0x8000,  # -0.0
    0x3C00,
    0xBC00,
    0x7BFF,
    0xFBFF,
    0x7C00,
    0xFC00,
    0x7E00,
    0xFE00,
    0x7C01,
    0xFC01,
)


def _scores_and_bits(shape, dtype, seed, mode):
    rng = np.random.default_rng(seed)
    if mode == "raw_bits":
        patterns = np.array(_RAW_SCORE_BITS, dtype=np.uint16)
        bits = patterns[rng.integers(0, len(patterns), size=shape)]
        scores = mx.array(bits, dtype=mx.uint16).view(dtype)
        mx.eval(scores)
        return scores, bits
    if mode == "random":
        vals = rng.standard_normal(shape).astype(np.float32)
    elif mode == "ties":
        vals = np.round(rng.standard_normal(shape).astype(np.float32) * 4.0) / 4.0
    elif mode == "equal":
        vals = np.full(shape, 0.5, dtype=np.float32)
    elif mode == "concentrated":
        centers = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25], dtype=np.float32)
        vals = centers[rng.integers(0, len(centers), size=shape)]
        vals = vals + (rng.standard_normal(shape) * 0.01).astype(np.float32)
    elif mode == "nan":
        vals = rng.standard_normal(shape).astype(np.float32)
        vals[rng.random(shape) < 0.1] = np.nan
    elif mode == "neg_inf_tails":
        vals = rng.standard_normal(shape).astype(np.float32)
        tail = shape[-1] // 4
        vals[..., shape[-1] - tail :] = -np.inf
    else:
        raise ValueError(mode)
    scores = mx.array(vals, dtype=dtype)
    mx.eval(scores)
    return scores, np.array(scores.view(mx.uint16))


def _ordered_key_16(bits):
    bits = bits.astype(np.uint32)
    sign = (bits & 0x8000) != 0
    return np.where(sign, (~bits) & 0xFFFF, bits | 0x8000).astype(np.uint32)


def _reference_topk(bits, topk, causal=False):
    """Indices the radix selector emits, from raw uint16 score bits."""
    batch_count, _, length, key_count = bits.shape
    out = np.zeros((batch_count, 1, length, topk), dtype=np.uint32)
    for b in range(batch_count):
        for q in range(length):
            limit = key_count
            if causal:
                limit = min(key_count, max(0, key_count - length + q + 1))
            if limit <= topk:
                out[b, 0, q, : min(topk, limit)] = np.arange(min(topk, limit))
                continue
            keys = _ordered_key_16(bits[b, 0, q, :limit])
            hist_hi = np.bincount(keys >> 8, minlength=256)
            greater = 0
            threshold_hi = 0
            for hi in range(255, -1, -1):
                count = int(hist_hi[hi])
                if greater + count >= topk:
                    threshold_hi = hi
                    break
                greater += count
            in_bucket = (keys >> 8) == threshold_hi
            hist_lo = np.bincount(keys[in_bucket] & 0xFF, minlength=256)
            threshold_lo = 0
            for lo in range(255, -1, -1):
                count = int(hist_lo[lo])
                if greater + count >= topk:
                    threshold_lo = lo
                    break
                greater += count
            threshold = (threshold_hi << 8) | threshold_lo
            greater_idx = np.flatnonzero(keys > threshold)
            tie_idx = np.flatnonzero(keys == threshold)
            out[b, 0, q] = np.concatenate((greater_idx, tie_idx))[:topk]
    return out


def test_reference_topk_orders_signed_bits_and_prefix():
    row = np.array([0x0000, 0x8000, 0x7E00, 0xFE00, 0x3C00, 0xBC00], dtype=np.uint16)
    bits = np.tile(row, (1, 1, 2, 1))
    np.testing.assert_array_equal(
        _reference_topk(bits, 5)[0, 0], [[0, 1, 2, 4, 5], [0, 1, 2, 4, 5]]
    )
    np.testing.assert_array_equal(
        _reference_topk(bits, 5, causal=True)[0, 0],
        [[0, 1, 2, 3, 4], [0, 1, 2, 4, 5]],
    )


@pytest.mark.skipif(
    not _metal_topk_available(),
    reason="Metal or DSA top-k native kernel unavailable",
)
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize(
    "batch,key_count,topk,length,causal",
    [
        (1, 32768, 512, 1, False),  # four blocks
        (1, 40960, 512, 1, False),  # five blocks
        (1, 49152, 512, 1, False),  # six blocks
        (2, 49152, 512, 1, False),
        (1, 57345, 512, 2, False),
        (1, 65536, 2048, 2, False),
        (2, 65536, 512, 2, True),
        (2, 49152, 512, 1, True),
        (1, 131072, 512, 8, False),  # eight rows, at the row cap
        (1, 131072, 2048, 1, False),
        (8, 32768, 512, 1, False),  # too few keys for eight rows
        (16, 32768, 512, 1, False),
        (1, 57345, 512, 9, True),  # nine rows keep the existing kernel
    ],
)
@pytest.mark.parametrize(
    "mode",
    ["random", "ties", "equal", "nan", "neg_inf_tails", "concentrated", "raw_bits"],
)
def test_dsa_topk_indices_metal_matches_reference(
    dtype, batch, key_count, topk, length, causal, mode
):
    seed = (key_count * 13 + topk * 7 + length * 3 + int(causal)) % 100000
    scores, bits = _scores_and_bits((batch, 1, length, key_count), dtype, seed, mode)
    out = glm_fast.dsa_topk_indices(
        scores, topk, bucketed=False, causal_valid_prefix=causal
    )
    mx.eval(out)
    np.testing.assert_array_equal(
        np.array(out), _reference_topk(bits, topk, causal=causal)
    )
