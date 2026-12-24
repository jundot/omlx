# SPDX-License-Identifier: Apache-2.0
"""Tests for omlx.patches.sensenova_loop_sinkhorn."""

import mlx.core as mx
import pytest

from omlx.patches import sensenova_loop_sinkhorn as patch

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="fused kernel needs Metal"
)


def reference(logits, iterations):
    logits = logits.astype(mx.float32)
    for _ in range(iterations):
        logits = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        logits = logits - mx.logsumexp(logits, axis=-2, keepdims=True)
    return mx.exp(logits)


# The patch reaches a model module through ``type(model).__init__.__globals__``,
# so the names it replaces have to live in the module that defines the class.
sinkhorn = reference
_ROUTE_CACHE = {}
_MERGE = []


class _Routed:
    def __init__(self):
        pass


def _restore():
    globals()["sinkhorn"] = reference
    globals().pop("_OMLX_SINKHORN_PATCHED", None)


@pytest.fixture
def patched():
    assert patch.apply(_Routed())
    yield
    _restore()


@pytest.mark.parametrize("n", [1, 3, 255, 257, 1000])
def test_patched_sinkhorn_matches_reference(patched, n):
    logits = mx.random.uniform(shape=(n, 2, 2), low=-8.3, high=11.0)
    got = sinkhorn(logits, 20)
    assert got.shape == logits.shape
    assert float(mx.max(mx.abs(got - reference(logits, 20)))) < 1e-6


def test_falls_back_for_other_matrix_sizes(patched):
    logits = mx.random.uniform(shape=(3, 4, 4), low=-1.0, high=1.0)
    assert float(mx.max(mx.abs(sinkhorn(logits, 20) - reference(logits, 20)))) == 0.0


def test_apply_is_idempotent():
    assert patch.apply(_Routed())
    installed = sinkhorn
    try:
        assert patch.apply(_Routed())
        assert sinkhorn is installed
    finally:
        _restore()


def test_apply_ignores_other_models():
    class Foreign:
        pass

    assert patch.apply(Foreign()) is False
