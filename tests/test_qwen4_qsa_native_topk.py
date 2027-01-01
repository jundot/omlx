"""Lossless native Qwen4 QSA FP32 top-512 regression tests."""

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib

import mlx.core as mx
import numpy as np
import pytest

from omlx.custom_kernels.sparse_index import fast
from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch

apply_mlx_vlm_qwen4_exp_compat_patch()
qsa_fast = importlib.import_module("mlx_vlm.models.qwen4_exp.qsa_fast")

TOPK = 512


def _native_available() -> bool:
    return fast.is_native_available() and fast.has_symbol("qsa_topk_indices")


def _reference_indices(scores: mx.array) -> mx.array:
    return mx.argpartition(scores, kth=-TOPK, axis=-1)[..., -TOPK:]


def _sorted_sets(indices: mx.array) -> mx.array:
    return mx.sort(indices.astype(mx.int32), axis=-1)


@pytest.mark.skipif(
    not _native_available(),
    reason="native Qwen4 QSA top-k ABI is unavailable",
)
@pytest.mark.parametrize("blocks", [12_500, 25_000])
def test_qwen4_qsa_topk_matches_argpartition_at_50k_100k_equivalent(blocks):
    """50K/100K tokens at Qwen4's four-token compression ratio.

    The prefill caller skips its sort, so rows must come back ascending.
    """
    rng = np.random.default_rng(41 + blocks)
    scores = rng.standard_normal((1, 4, blocks), dtype=np.float32)
    actual = fast.qsa_topk_indices(mx.array(scores))
    expected = _reference_indices(mx.array(scores))
    mx.eval(actual, expected)

    assert actual.shape == (1, 4, TOPK)
    assert actual.dtype == mx.uint32
    assert mx.array_equal(actual.astype(mx.int32), _sorted_sets(expected)).item()


@pytest.mark.skipif(
    not _native_available(),
    reason="native Qwen4 QSA top-k ABI is unavailable",
)
def test_qwen4_qsa_topk_cutoff_ties_match_argpartition_membership():
    """MLX keeps the highest indices when a tie crosses the top-k cutoff."""
    scores = np.full((1, 1, 2048), -4.0, dtype=np.float32)
    tie_indices = np.arange(200, 1600, dtype=np.int32)
    strict_indices = np.concatenate(
        (
            np.arange(0, 73, dtype=np.int32),
            np.arange(1800, 1887, dtype=np.int32),
        )
    )
    scores[0, 0, tie_indices] = np.float32(0.5)
    scores[0, 0, strict_indices] = np.float32(1.0)

    actual = fast.qsa_topk_indices(mx.array(scores))
    reference = _reference_indices(mx.array(scores))
    mx.eval(actual, reference)

    tie_budget = TOPK - strict_indices.size
    expected = np.sort(np.concatenate((strict_indices, tie_indices[-tie_budget:])))
    actual_set = np.sort(np.asarray(actual, dtype=np.uint32)[0, 0])
    reference_set = np.sort(np.asarray(reference, dtype=np.uint32)[0, 0])
    np.testing.assert_array_equal(actual_set, expected)
    np.testing.assert_array_equal(actual_set, reference_set)


@pytest.mark.skipif(
    not _native_available(),
    reason="native Qwen4 QSA top-k ABI is unavailable",
)
def test_qwen4_qsa_topk_treats_signed_zero_as_one_numeric_tie():
    scores = np.empty((1, 1, 1024), dtype=np.float32)
    scores[..., ::2] = np.float32(-0.0)
    scores[..., 1::2] = np.float32(0.0)
    actual = fast.qsa_topk_indices(mx.array(scores))
    reference = _reference_indices(mx.array(scores))
    mx.eval(actual, reference)
    assert mx.array_equal(_sorted_sets(actual), _sorted_sets(reference)).item()


@pytest.mark.skipif(
    not _native_available(),
    reason="native Qwen4 QSA top-k ABI is unavailable",
)
@pytest.mark.parametrize("sentinel", [float("-inf"), np.finfo(np.float32).min])
def test_qwen4_qsa_topk_matches_causal_sentinel_rows(sentinel):
    """Sentinels sort below valid ties and keep MLX's tie membership."""
    blocks = 2048
    valid_counts = (257, 513, 617, 1025, 1537)
    scores = np.full((1, len(valid_counts), blocks), sentinel, dtype=np.float32)
    # Exact zero bands exercise QSA's ReLU ties at the same time as the mask.
    for row, valid in enumerate(valid_counts):
        scores[0, row, :valid] = np.float32(0.0)

    actual = fast.qsa_topk_indices(mx.array(scores))
    reference = _reference_indices(mx.array(scores))
    mx.eval(actual, reference)

    assert mx.array_equal(_sorted_sets(actual), _sorted_sets(reference)).item()
    actual_np = np.asarray(actual, dtype=np.uint32)[0]
    for row, valid in enumerate(valid_counts):
        if valid >= TOPK:
            assert np.all(actual_np[row] < valid)
            expected = np.arange(valid - TOPK, valid, dtype=np.uint32)
        else:
            # The ranked branch is discarded by QSA's canonical short-row
            # selection, but the native primitive itself still matches MLX:
            # every valid zero plus the highest-index sentinel ties.
            expected = np.concatenate(
                (
                    np.arange(valid, dtype=np.uint32),
                    np.arange(blocks - (TOPK - valid), blocks, dtype=np.uint32),
                )
            )
        np.testing.assert_array_equal(np.sort(actual_np[row]), expected)


@pytest.mark.skipif(
    not _native_available(),
    reason="native Qwen4 QSA top-k ABI is unavailable",
)
@pytest.mark.parametrize(
    ("scores", "topk"),
    [
        (mx.zeros((2, 1, 512), dtype=mx.float32), 512),
        (mx.zeros((1, 512), dtype=mx.float32), 512),
        (mx.zeros((1, 1, 512), dtype=mx.float16), 512),
        (mx.zeros((1, 1, 511), dtype=mx.float32), 512),
        (mx.zeros((1, 1, 512), dtype=mx.float32), 256),
    ],
)
def test_qwen4_qsa_topk_fails_closed_outside_fixed_contract(scores, topk):
    with pytest.raises(ValueError, match="qsa_topk_indices"):
        fast.qsa_topk_indices(scores, topk)


@pytest.mark.parametrize("blocks", [16_384, 40_961, 262_144])
@pytest.mark.parametrize("kind", ["normal", "ties", "masked", "constant", "clustered"])
def test_qwen4_qsa_prompt_selection_matches_argpartition(monkeypatch, blocks, kind):
    monkeypatch.setattr(qsa_fast, "_NATIVE_QSA_TOPK_DISABLED", True)
    rng = np.random.default_rng(blocks)
    scores = np.maximum(rng.standard_normal((1, 12, blocks), dtype=np.float32), 0)
    if kind == "ties":
        scores = np.round(scores * 3) / 3
    elif kind == "masked":
        scores[..., 520:] = np.finfo(np.float32).min
    elif kind == "constant":
        scores[:] = 1
    elif kind == "clustered":
        scores[..., -600:] += 9
    scores = mx.array(scores)
    actual = qsa_fast._native_topk_indices(scores, TOPK)
    assert mx.array_equal(actual, _sorted_sets(_reference_indices(scores))).item()
