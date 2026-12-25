"""Checkpoint-free Metal numerical and sparse-addressing gates."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from omlx.patches.deepseek_v41 import (
    activation,
    decode_fused,
    decode_layer,
    hyper_connection,
    kernels,
    routing,
)
from omlx.patches.deepseek_v41.gemv import mxfp8_gemv
from omlx.patches.deepseek_v41.kernels import (
    packed_index_scores,
    packed_sparse_attention,
)
from omlx.patches.deepseek_v41.language import candidate_block_ids, sparse_attention
from omlx.patches.deepseek_v41.quantization import (
    pack_activation,
    quantize_activation,
    unpack_activation,
)


@pytest.mark.parametrize(
    "dtype,dim,length,count",
    [
        (mx.float32, 32, 1, 0),
        (mx.float32, 512, 1, 513),
        (mx.float32, 96, 3, 37),
        (mx.float32, 1024, 1, 17),
        (mx.float16, 128, 1, 17),
        (mx.float16, 512, 7, 129),
        (mx.bfloat16, 64, 1, 17),
        (mx.bfloat16, 256, 1, 17),
        (mx.bfloat16, 512, 1, 513),
        (mx.bfloat16, 96, 1, 17),
    ],
)
def test_packed_attention_split_and_mask(dtype, dim, length, count):
    rng = np.random.default_rng(71)
    q = mx.array(rng.normal(size=(1, length, 5, dim)).astype(np.float32)).astype(dtype)
    window = pack_activation(mx.array(rng.normal(size=(1, 17, dim)).astype(np.float32)))
    pooled = pack_activation(
        mx.array(rng.normal(size=(1, 541, dim)).astype(np.float32)), 4, 16, True
    )
    wi = mx.array(rng.integers(-3, 17, size=(1, length, 19)), mx.int32)
    ci = mx.array(rng.integers(-3, 541, size=(1, length, count)), mx.int32)
    sinks = mx.array([-10000, -3, 0, 4, 10000], mx.float32)
    actual = packed_sparse_attention(q, window, pooled, wi, ci, sinks, dim**-0.5)
    selected = mx.concatenate(
        [
            unpack_activation(window, dtype=mx.float32)[0][mx.maximum(wi[0], 0)][None],
            unpack_activation(pooled, 4, 16, True, mx.float32)[0][mx.maximum(ci[0], 0)][
                None
            ],
        ],
        -2,
    )
    expected = sparse_attention(
        q, selected, mx.concatenate([wi, ci], -1), sinks, dim**-0.5
    )
    tolerance = (
        3e-6 if dtype == mx.float32 else (0.002 if dtype == mx.float16 else 0.016)
    )
    np.testing.assert_allclose(
        actual.astype(mx.float32),
        expected.astype(mx.float32),
        atol=tolerance,
        rtol=tolerance,
    )
    assert mx.all(mx.isfinite(actual)).item()


def test_attention_empty_and_all_masked():
    q = mx.ones((1, 2, 3, 32))
    w, p = mx.zeros((1, 0, 33), mx.uint8), mx.zeros((1, 0, 18), mx.uint8)
    empty = mx.zeros((1, 2, 0), mx.int32)
    sinks = mx.array([-10000, 0, 10000], mx.float32)
    np.testing.assert_array_equal(
        packed_sparse_attention(q, w, p, empty, empty, sinks, 1), 0
    )
    invalid = mx.full((1, 2, 257), -1, mx.int32)
    np.testing.assert_array_equal(
        packed_sparse_attention(q, w, p, invalid, empty, sinks, 1), 0
    )


@pytest.mark.parametrize(
    "dim,heads,length,restricted,dtype",
    [
        (32, 8, 1, False, mx.bfloat16),
        (32, 8, 1, True, mx.float32),
        (96, 9, 2, False, mx.float32),
        (96, 9, 2, True, mx.bfloat16),
        (128, 128, 3, False, mx.float16),
        (128, 128, 3, True, mx.bfloat16),
        (96, 33, 3, False, mx.bfloat16),
        (96, 33, 3, True, mx.float16),
        (32, 32, 2, False, mx.float32),
    ],
)
def test_index_scores_packed_candidates_and_causal(
    dim, heads, length, restricted, dtype
):
    rng = np.random.default_rng(14)
    n = 137
    q = mx.array(rng.normal(size=(1, length, heads, dim)).astype(np.float32)).astype(
        dtype
    )
    keys = pack_activation(mx.array(rng.normal(size=(1, n, dim)).astype(np.float32)), 4)
    weights = mx.array(rng.normal(size=(1, length, heads)).astype(np.float32)) / heads
    candidates = None
    if restricted:
        candidates = mx.array(
            np.tile([-1, 0, 2, 70, 132, 132, 136, 137], (1, length, 1)), mx.int32
        )
    actual = packed_index_scores(q, keys, weights, 263, 2, candidates)
    expanded = unpack_activation(keys, 4, dtype=mx.float32)
    # DeepSeek-V4.1-Flash-1017 Indexer rounding points, in the activation dtype R:
    # R(q.k), R(relu(.) * w), then an fp32 head sum stored as R.
    rnd = lambda v: v.astype(dtype).astype(mx.float32)
    terms = rnd(
        mx.maximum(rnd(mx.einsum("bshd,btd->bsht", q.astype(mx.float32), expanded)), 0)
        * weights[..., None]
    )
    expected, magnitude = rnd(mx.sum(terms, -2)), mx.sum(mx.abs(terms), -2)
    valid = mx.arange(n) < ((263 + mx.arange(length) + 1) // 2)[:, None]
    expected = mx.where(valid, expected, -float("inf"))
    if candidates is not None:
        expected = mx.take_along_axis(expected, mx.clip(candidates, 0, n - 1), -1)
        expected = mx.where(
            (candidates >= 0) & (candidates < n), expected, -float("inf")
        )
        magnitude = mx.take_along_axis(magnitude, mx.clip(candidates, 0, n - 1), -1)
    # Free orders (the q.k dot and the head sum) can move each R rounding by one ulp.
    eps = float(np.finfo(np.float32).eps) if dtype == mx.float32 else (
        2.0**-10 if dtype == mx.float16 else 2.0**-7
    )
    actual, expected = np.asarray(actual), np.asarray(expected)
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    np.testing.assert_array_less(
        np.abs(actual - expected)[finite],
        (2 * eps * np.asarray(magnitude) + 3e-5)[finite],
    )


def test_candidate_block_ids_preserve_latest_and_partial_blocks():
    scores = mx.array(
        [
            [
                [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, -float("inf")],
                [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            ]
        ]
    )
    lengths = mx.array([[[8], [9]]])
    ids = candidate_block_ids(scores, lengths, 2, 4)
    np.testing.assert_array_equal(ids, [[[0, 1], [0, 2]]])
    # All unavailable blocks must remain invalid even if the budget covers all.
    ids = candidate_block_ids(
        mx.full((1, 1, 9), -float("inf")), mx.array([[[0]]]), 4, 4
    )
    np.testing.assert_array_equal(ids, -1)


def test_empty_index_cache_with_explicit_candidates():
    q = mx.ones((1, 2, 8, 32))
    keys = mx.zeros((1, 0, 17), mx.uint8)
    weights = mx.ones((1, 2, 8))
    candidates = mx.array([[[-1, 0], [1, -1]]])
    actual = packed_index_scores(q, keys, weights, 0, 2, candidates)
    np.testing.assert_array_equal(actual, -float("inf"))


def test_noncontiguous_index_inputs():
    mx.random.seed(25)
    q = mx.random.normal((1, 6, 8, 32))[:, ::2]
    keys = pack_activation(mx.random.normal((1, 40, 32)), 4)[:, ::2]
    weights = mx.random.normal((1, 6, 8))[:, ::2]
    candidates = mx.broadcast_to(mx.arange(12)[None, None], (1, 3, 12))
    actual = packed_index_scores(q, keys, weights, 40, 1, candidates)
    expanded = unpack_activation(keys, 4, dtype=mx.float32)
    expected = mx.sum(
        mx.maximum(mx.einsum("bshd,btd->bsht", q.astype(mx.float32), expanded), 0)
        * weights[..., None],
        -2,
    )[..., :12]
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize(
    "count,width",
    [(0, 33), (7, 9001), (512, 5003), (2048, 5003), (3000, 5003), (50, 17)],
)
def test_tile_topk_matches_score_order(count, width):
    from omlx.patches.deepseek_v41.kernels import _tile_topk

    rng = np.random.default_rng(122)
    data = rng.normal(size=(1, 3, width)).astype(np.float32)
    data[0, 0, :5] = -np.inf
    values, ids = _tile_topk(mx.array(data), count, offset=71)
    mx.eval(values, ids)
    k = min(count, width)
    expected = np.sort(np.argsort(-data, axis=-1)[..., :k] + 71, axis=-1)
    np.testing.assert_array_equal(np.sort(np.asarray(ids), axis=-1), expected)
    np.testing.assert_array_equal(
        values, np.take_along_axis(data, np.asarray(ids) - 71, -1)
    )


def test_tile_topk_ties_use_absolute_ids():
    from omlx.patches.deepseek_v41.kernels import _tile_topk

    ids = mx.arange(5003, dtype=mx.int32)[::-1][None, None]
    scores = mx.zeros(ids.shape)
    _, chosen = _tile_topk(scores, 512, ids=ids)
    np.testing.assert_array_equal(mx.sort(chosen, axis=-1), np.arange(512)[None, None])


@pytest.mark.parametrize(
    "dim,heads,start,ratio,dtype",
    [
        (32, 3, 0, 4, mx.float32),
        (128, 8, 399, 2, mx.bfloat16),
        (96, 9, 91, 3, mx.bfloat16),
    ],
)
def test_streamed_index_and_candidate_blocks_match_full_scores(
    dim, heads, start, ratio, dtype
):
    from omlx.patches.deepseek_v41.kernels import packed_index_topk

    mx.random.seed(105)
    length, width = 19, 203
    q = mx.random.normal((1, length, heads, dim)).astype(dtype)
    keys = pack_activation(mx.random.normal((1, width, dim)), 4)
    weights = mx.random.normal((1, length, heads))
    scores = packed_index_scores(q, keys, weights, start, ratio)
    expected_order = mx.argsort(-scores, axis=-1)[..., :17].astype(mx.int32)
    expected = mx.sort(
        mx.where(
            mx.take_along_axis(scores, expected_order, -1) > -float("inf"),
            expected_order,
            -1,
        ),
        axis=-1,
    )
    lengths = (mx.arange(start + 1, start + length + 1) // ratio)[None, :, None]
    expected_blocks = mx.sort(candidate_block_ids(scores, lengths, 7, 8), axis=-1)
    actual, blocks = packed_index_topk(
        q,
        keys,
        weights,
        start,
        ratio,
        17,
        block_count=7,
        block_size=8,
        chunk_size=61,
        query_chunk_size=5,
    )
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(blocks, expected_blocks)


def test_streamed_index_empty_and_forced_recent_block():
    from omlx.patches.deepseek_v41.kernels import packed_index_topk

    q = mx.zeros((1, 5, 8, 32))
    weights = mx.ones((1, 5, 8))
    empty = mx.zeros((1, 0, 17), mx.uint8)
    ids, blocks = packed_index_topk(
        q, empty, weights, 0, 2, 512, block_count=2048, block_size=8
    )
    assert ids.shape == blocks.shape == (1, 5, 0)
    keys = pack_activation(mx.ones((1, 53, 32)), 4)
    ids, blocks = packed_index_topk(
        q,
        keys,
        weights,
        37,
        1,
        3,
        block_count=1,
        block_size=8,
        chunk_size=17,
        query_chunk_size=2,
    )
    np.testing.assert_array_equal(ids, np.broadcast_to(np.arange(3), (1, 5, 3)))
    np.testing.assert_array_equal(blocks, ((np.arange(38, 43) - 1) // 8)[None, :, None])


def test_streaming_bounds_scoring_and_skips_future_chunks(monkeypatch):
    from omlx.patches.deepseek_v41 import kernels

    calls = []
    original = kernels.packed_index_scores

    def tracked(q, keys, weights, start, ratio, **kwargs):
        if keys.shape[1]:
            calls.append((q.shape[1], keys.shape[1], start, kwargs.get("key_start", 0)))
        return original(q, keys, weights, start, ratio, **kwargs)

    monkeypatch.setattr(kernels, "packed_index_scores", tracked)
    q = mx.ones((1, 19, 8, 32))
    keys = pack_activation(mx.ones((1, 1000, 32)), 4)
    ids, _ = kernels.packed_index_topk(
        q, keys, mx.ones((1, 19, 8)), 0, 2, 17, chunk_size=5, query_chunk_size=4
    )
    mx.eval(ids)
    assert calls
    assert all(queries <= 4 and width <= 5 for queries, width, _, _ in calls)
    assert all(
        first + width <= (start + queries) // 2
        for queries, width, start, first in calls
    )
    # The first query has no completed compressed row; output size stays fixed.
    np.testing.assert_array_equal(ids[0, 0], -1)
    assert ids.shape == (1, 19, 17)


@pytest.mark.parametrize(
    "left_size,right_size,count",
    [(512, 513, 512), (5, 2, 7), (0, 33, 17), (2048, 13, 2048)],
)
def test_sorted_merge_ties_padding_and_uneven_runs(left_size, right_size, count):
    from omlx.patches.deepseek_v41.kernels import _merge_topk

    rng = np.random.default_rng(577)
    values = rng.integers(-3, 4, (1, 3, left_size + right_size)).astype(np.float32)
    values[..., -2:] = -np.inf
    ids = rng.integers(0, 17, values.shape).astype(np.int32)
    order = np.lexsort((ids, -values), axis=-1)
    expected = (
        np.take_along_axis(values, order, -1)[..., :count],
        np.take_along_axis(ids, order, -1)[..., :count],
    )
    runs = []
    for part in (slice(None, left_size), slice(left_size, None)):
        v, i = values[..., part], ids[..., part]
        local_order = np.lexsort((i, -v), axis=-1)
        runs.append(
            (
                mx.array(np.take_along_axis(v, local_order, -1)),
                mx.array(np.take_along_axis(i, local_order, -1)),
            )
        )
    actual = _merge_topk(*runs, count)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("block,count", [(3, 17), (8, 2048), (2, 3000), (1, 512)])
def test_fused_candidate_selection_matches_block_maxima(block, count):
    from omlx.patches.deepseek_v41.kernels import _tile_topk

    width, length, start, ratio = 10003, 3, 100, 2
    rng = np.random.default_rng(302)
    data = rng.normal(size=(1, length, width)).astype(np.float32)
    data[..., -3:] = -np.inf
    scores = mx.array(data)
    expected = candidate_block_ids(
        scores,
        (mx.arange(start + 1, start + length + 1) // ratio)[None, :, None],
        count,
        block,
    )
    values, ids = _tile_topk(
        scores, count, block_size=block, force_latest=True, start=start, ratio=ratio
    )
    actual = mx.sort(mx.where(values > -float("inf"), ids, -1), axis=-1)
    np.testing.assert_array_equal(actual, mx.sort(expected, axis=-1))


@pytest.mark.parametrize("length", [1, 9])
def test_streaming_drains_async_work_before_return(monkeypatch, length):
    from omlx.patches.deepseek_v41.kernels import packed_index_topk

    pending, submissions = set(), []
    evaluate, submit = mx.eval, mx.async_eval

    def tracked_eval(*arrays):
        result = evaluate(*arrays)
        pending.difference_update(id(a) for a in arrays)
        return result

    def tracked_submit(*arrays):
        assert not pending, "Previous batch must be drained before the next submission"
        result = submit(*arrays)
        pending.update(id(a) for a in arrays)
        submissions.append(len(arrays))
        return result

    q = mx.ones((1, length, 8, 32))
    keys = pack_activation(mx.ones((1, 137, 32)), 4)
    weights = mx.ones((1, length, 8))
    mx.eval(q, keys, weights)
    monkeypatch.setattr(mx, "eval", tracked_eval)
    monkeypatch.setattr(mx, "async_eval", tracked_submit)
    packed_index_topk(
        q,
        keys,
        weights,
        128,
        1,
        17,
        block_count=3,
        block_size=8,
        chunk_size=32,
        query_chunk_size=4,
    )
    assert len(submissions) > 1
    assert not pending


@pytest.mark.parametrize("count,runs", [(7, 3), (17, 5), (512, 9), (513, 5), (2048, 3)])
def test_multiway_merge_exact_rank_with_duplicate_ids(count, runs):
    from omlx.patches.deepseek_v41.kernels import _merge_topk

    rng = np.random.default_rng(779)
    values = rng.integers(-2, 3, (1, 2, runs, count)).astype(np.float32)
    values[:, 0, -1] = -np.inf
    ids = rng.integers(0, 37, values.shape).astype(np.int32)
    order = np.lexsort((ids, -values), axis=-1)
    values = np.take_along_axis(values, order, -1)
    ids = np.take_along_axis(ids, order, -1)
    arrays = (mx.array(values.reshape(1, 2, -1)), mx.array(ids.reshape(1, 2, -1)))
    actual = _merge_topk(arrays, arrays, count, runs=runs)
    fanin = 4 if count <= 512 else 2
    expected_values, expected_ids = [], []
    for first in range(0, runs, fanin):
        v = values[:, :, first : first + fanin].reshape(1, 2, -1)
        i = ids[:, :, first : first + fanin].reshape(1, 2, -1)
        chosen = np.lexsort((i, -v), axis=-1)[..., :count]
        expected_values.append(np.take_along_axis(v, chosen, -1))
        expected_ids.append(np.take_along_axis(i, chosen, -1))
    np.testing.assert_array_equal(actual[0], np.concatenate(expected_values, axis=-1))
    np.testing.assert_array_equal(actual[1], np.concatenate(expected_ids, axis=-1))


@pytest.mark.parametrize("length", [1, 4, 65, 512])
def test_single_tile_index_stays_lazy_and_matches_streaming(monkeypatch, length):
    from omlx.patches.deepseek_v41.kernels import packed_index_topk

    mx.random.seed(106)
    q = mx.random.normal((1, length, 8, 32))
    keys = pack_activation(mx.random.normal((1, 137, 32)), 4)
    weights = mx.random.normal((1, length, 8))
    args = (q, keys, weights, 128, 1, 17)
    expected = packed_index_topk(*args, block_count=3, block_size=8, chunk_size=32)
    mx.eval(expected)

    def unexpected_submission(*arrays):
        raise AssertionError("A single bounded tile must remain lazy")

    with monkeypatch.context() as patch:
        patch.setattr(mx, "eval", unexpected_submission)
        patch.setattr(mx, "async_eval", unexpected_submission)
        actual = packed_index_topk(*args, block_count=3, block_size=8)
    for result, reference in zip(actual, expected):
        np.testing.assert_array_equal(result, reference)


@pytest.mark.parametrize("length", [1, 16, 512])
@pytest.mark.parametrize("iters", [1, 2, 20])
@pytest.mark.parametrize("eps", [1e-6, 1e-3])
def test_sinkhorn_fused_exact(length, iters, eps):
    from omlx.patches.deepseek_v41.hyper_connection import (
        sinkhorn,
        sinkhorn_reference,
    )

    mx.random.seed(108)
    values = mx.random.normal((1, length, 4, 4)) * 20
    comb = mx.softmax(values, -1) + eps
    np.testing.assert_array_equal(
        sinkhorn(comb, eps, iters), sinkhorn_reference(comb, eps, iters)
    )
    zeros = mx.zeros_like(comb)
    np.testing.assert_array_equal(
        sinkhorn(zeros, eps, iters), sinkhorn_reference(zeros, eps, iters)
    )


def test_kernel_templates_do_not_depend_on_token_counts(monkeypatch):
    """Each distinct template compiles a new Metal pipeline. Selection counts,
    tile counts and row counts change with prompt length and causal key count,
    so they must reach the kernels as runtime data."""
    templates = {}

    def record(module, factory):
        make = getattr(module, factory)

        def wrapped(*args, **kwargs):
            kernel = make(*args, **kwargs)
            key = (module.__name__, factory, args, tuple(sorted(kwargs.items())))

            def call(**call_kwargs):
                templates.setdefault(key, set()).add(tuple(call_kwargs["template"]))
                return kernel(**call_kwargs)

            return call

        monkeypatch.setattr(module, factory, wrapped)

    record(kernels, "_topk_kernel")
    record(kernels, "_topk_merge_kernel")
    record(activation, "_kernel")
    record(hyper_connection, "_sinkhorn_kernel")
    record(hyper_connection, "_post_kernel")
    record(routing, "_kernel")

    mx.random.seed(509)
    for count in (100, 101, 129):
        # Two 1024-wide tiles: one tile sort, then one grouped merge.
        values, ids = kernels._tile_topk(mx.random.normal((1, 2, 1500)), count)
        assert values.shape == ids.shape == (1, 2, count)
    for rows in (1, 3, 7):
        x = mx.random.normal((1, rows, 128)).astype(mx.bfloat16)
        activation.quantize_fp8_activation(x)
        activation.quantize_swiglu_activation(x, x, None, mx.bfloat16, 0.0)
        activation.quantize_paired_swiglu_activation(
            mx.concatenate([x, x], -1), None, mx.bfloat16, 0.0
        )
        comb = mx.softmax(mx.random.normal((1, rows, 4, 4)), -1)
        hyper_connection.sinkhorn(comb, 1e-6, 20)
        hyper_connection.fused_hc_post(
            x,
            mx.random.normal((1, rows, 4, 128)).astype(mx.bfloat16),
            mx.ones((1, rows, 4)),
            comb,
        )
        routed = mx.random.normal((6 * rows, 1, 128)).astype(mx.bfloat16)
        inverse = mx.arange(6 * rows, dtype=mx.uint32)
        assert routing.combine_sorted_experts(routed, inverse, x) is not None

    assert len(templates) == 8
    assert {key: len(seen) for key, seen in templates.items() if len(seen) != 1} == {}


def test_batched_decode_templates_do_not_depend_on_positions(monkeypatch):
    """The selected index count and block count grow with the position until
    index_topk. They reach the batched decode attention kernels as meta, so each
    kernel keeps one template, and every meta row carries the batch-wide slice
    strides. The compressed-row buffer holds the selected rows only, so it stops
    growing with the context. Only launches are inspected, so this runs without
    Metal."""
    templates = {}

    def fake_kernel(name, formats=()):
        def launch(**kw):
            templates.setdefault(name, set()).add(tuple(kw["template"]))
            if name == "attn_scores_bq":
                meta, ci = np.array(kw["inputs"][5]), kw["inputs"][4]
                assert (meta[:, 6] == ci.shape[1]).all()
                assert (meta[:, 7] == kw["grid"][1]).all()
                assert kw["inputs"][2].shape[0] == meta[:, 1].sum()
            shapes = zip(kw["output_shapes"], kw["output_dtypes"])
            return [mx.zeros(s, t) for s, t in shapes]

        return launch

    monkeypatch.setattr(decode_layer, "kernel", fake_kernel)
    w, h, d, rd = 128, 8, 512, 64
    c = SimpleNamespace(window_size=w, n_heads=h, head_dim=d, rope_head_dim=rd)
    with mx.stream(mx.cpu):
        for position in range(128, 2200, 64):
            # Requests at different positions select different index counts.
            rows = [(p + 1) // 4 for p in (position, position + 7, 3 * position)]
            parts = [
                (
                    mx.zeros((1, n, d // 2 + d // 16), mx.uint8),
                    mx.zeros((1, 1, min(512, n)), mx.int32),
                )
                for n in rows
            ]
            decode_fused.window_attention_bq(
                SimpleNamespace(attn_sink=mx.zeros((h,))),
                mx.zeros((3, h * d), mx.bfloat16),
                mx.zeros((3, w, d + d // 32), mx.uint8),
                parts,
                {},
                mx.zeros((3, rd // 2)),
                mx.zeros((3, rd // 2)),
                c,
            )

    assert {name: len(seen) for name, seen in templates.items()} == {
        "attn_scores_bq": 1,
        "attn_pv_merge_bq": 1,
    }


@pytest.mark.parametrize(
    "n,k,dtype",
    [
        (1280, 5120, mx.bfloat16),
        (1280, 5120, mx.float16),
        (5120, 2304, mx.bfloat16),
        (32768, 1280, mx.bfloat16),
    ],
)
def test_mxfp8_gemv_matches_quantized_matmul(n, k, dtype):
    mx.random.seed(n + k)
    weight, scales = mx.quantize(
        mx.random.normal((n, k)) * 0.02, group_size=32, bits=8, mode="mxfp8"
    )
    for rows in (1, 2, 4, 5):
        x = mx.random.normal((1, rows, k)).astype(dtype)
        actual = mxfp8_gemv(x, weight, scales)
        # Wide or short single rows and two-row blocks stay on MLX's kernels.
        if (rows == 1 and (n > 8192 or k < 4096)) or rows == 2:
            assert actual is None
            continue
        expected = mx.quantized_matmul(
            x, weight, scales, group_size=32, bits=8, mode="mxfp8"
        )
        np.testing.assert_array_equal(
            actual.astype(mx.float32), expected.astype(mx.float32)
        )
    # Rows spread over a batch axis are separate MLX GEMVs.
    assert mxfp8_gemv(mx.zeros((5, 1, k), dtype), weight, scales) is None


@pytest.mark.parametrize("width,distinct", [(4096, 0), (70000, 0), (9000, 3)])
def test_radix_selection_matches_tile_selection(width, distinct):
    rng = np.random.default_rng(width)
    if distinct:
        # Few distinct scores overflow the gathered threshold bin.
        data = rng.integers(0, distinct, (1, 3, width)).astype(np.float32)
    else:
        data = rng.normal(size=(1, 3, width)).astype(np.float32)
    data[0, 0, :700] = -np.inf
    data[0, 1, ::3] = 0.0
    data[0, 1, 1::3] = -0.0
    scores = mx.array(data)
    for count in (1, 512, 2048):
        _, expected = kernels._tile_topk(scores, count)
        actual = kernels._radix_topk(scores, count)
        np.testing.assert_array_equal(
            np.sort(np.asarray(actual), -1), np.sort(np.asarray(expected), -1)
        )


@pytest.mark.parametrize("width,distinct", [(7, 0), (2048, 0), (4096, 4), (9000, 0)])
def test_index_select_matches_selection_pipelines(width, distinct):
    """Decode / verify selection: the tile top-k + sort pipeline (packed_index_topk) and the
    argsort pipeline over candidates (Indexer), ties to the lower position, -inf as -1."""
    rng = np.random.default_rng(width + distinct)
    if distinct:
        data = rng.integers(0, distinct, (1, 4, width)).astype(np.float32)
    else:
        data = rng.normal(size=(1, 4, width)).astype(np.float32)
    data[0, 0, : width * 4 // 5] = -np.inf   # fewer finite scores than selected
    data[0, 1, ::3] = 0.0
    data[0, 1, 1::3] = -0.0
    scores = mx.array(data)
    candidates = np.sort(rng.choice(10 * width, width, replace=False)).astype(np.int32)
    candidates = mx.array(np.broadcast_to(candidates, (1, 4, width)).copy())
    for count in (1, 512, 2048):
        c = min(count, width)
        values, ids = kernels._tile_topk(scores, c)
        expected = mx.sort(mx.where(values > -float("inf"), ids, -1), axis=-1)
        if c < count:
            expected = mx.concatenate([mx.full((1, 4, count - c), -1, mx.int32), expected], -1)
        assert mx.array_equal(kernels.index_select(scores, count), expected).item()
        order = mx.argsort(-scores, axis=-1)[..., :c].astype(mx.int32)
        valid = mx.take_along_axis(scores, order, axis=-1) > -float("inf")
        expected = mx.sort(mx.where(valid, mx.take_along_axis(candidates, order, -1), -1), axis=-1)
        assert mx.array_equal(kernels.index_select(scores, c, candidates), expected).item()


def test_deep_prefill_index_selection_matches_full_scores():
    mx.random.seed(4401)
    start, length, ratio = 16384, 37, 4
    q = mx.random.normal((1, length, 8, 64)).astype(mx.bfloat16)
    keys = pack_activation(mx.random.normal((1, 4200, 64)), 4)
    weights = mx.random.normal((1, length, 8))
    scores = packed_index_scores(q, keys, weights, start, ratio)
    order = mx.argsort(-scores, axis=-1)[..., :512].astype(mx.int32)
    valid = mx.take_along_axis(scores, order, -1) > -float("inf")
    expected = mx.sort(mx.where(valid, order, -1), axis=-1)
    actual, blocks = kernels.packed_index_topk(q, keys, weights, start, ratio, 512)
    np.testing.assert_array_equal(actual, expected)
    assert blocks.shape == (1, length, 0)


@pytest.mark.parametrize(
    "ratio,tied,width,length",
    [
        (2, False, 4103, 37),
        (2, True, 4103, 37),
        (1, False, 65539, 257),  # More than one 64 MiB score group.
    ],
)
def test_deep_prefill_candidate_source_matches_full_scores(
    monkeypatch, ratio, tied, width, length
):
    """Radix source selection shares scores with exact candidate-block selection."""
    mx.random.seed(7103)
    start = (width - 7) * ratio - 1
    q = quantize_activation(
        mx.random.normal((1, length, 32, 128)).astype(mx.bfloat16), bits=4
    )
    keys = pack_activation(mx.random.normal((1, width, 128)).astype(mx.bfloat16), 4)
    weights = mx.zeros((1, length, 32)) if tied else mx.random.normal((1, length, 32))
    scores = packed_index_scores(q, keys, weights, start, ratio)
    order = mx.argsort(-scores, axis=-1)[..., :512].astype(mx.int32)
    valid = mx.take_along_axis(scores, order, -1) > -float("inf")
    expected = mx.sort(mx.where(valid, order, -1), -1)
    lengths = (mx.arange(start + 1, start + length + 1) // ratio)[None, :, None]
    expected_blocks = mx.sort(candidate_block_ids(scores, lengths, 512, 8), -1)
    calls = []
    original = kernels._radix_topk

    def tracked(scores, count):
        calls.append(scores.nbytes)
        return original(scores, count)

    monkeypatch.setattr(kernels, "_radix_topk", tracked)
    actual, blocks = kernels.packed_index_topk(
        q, keys, weights, start, ratio, 512, block_count=512, block_size=8
    )
    assert calls and max(calls) <= 64 << 20
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(blocks, expected_blocks)


@pytest.mark.skipif(not kernels.nax_indexer_available(), reason="needs M5 tensor units")
@pytest.mark.parametrize("key_start", [0, 40])
def test_nax_index_scores_match_reference_rounding(monkeypatch, key_start):
    """Prefill source-key scores on the tensor units keep the reference rounding
    points and the causal mask, also for a key slice that starts late."""
    rng = np.random.default_rng(16)
    length, heads, dim, n, start, ratio = 70, 32, 128, 300, 263, 2
    q = quantize_activation(
        mx.array(rng.normal(size=(1, length, heads, dim)).astype(np.float32)).astype(
            mx.bfloat16
        ),
        bits=4,
    )
    keys = pack_activation(mx.array(rng.normal(size=(1, n, dim)).astype(np.float32)), 4)
    weights = mx.array(rng.normal(size=(1, length, heads)).astype(np.float32)) / heads
    calls = []
    original = kernels._nax_index_scores
    monkeypatch.setattr(
        kernels, "_nax_index_scores", lambda *a: calls.append(1) or original(*a)
    )
    part = keys[:, key_start:]
    actual = packed_index_scores(q, part, weights, start, ratio, key_start=key_start)
    assert calls
    expanded = unpack_activation(part, 4, dtype=mx.float32)
    rnd = lambda v: v.astype(mx.bfloat16).astype(mx.float32)  # noqa: E731
    terms = rnd(
        mx.maximum(rnd(mx.einsum("bshd,btd->bsht", q.astype(mx.float32), expanded)), 0)
        * weights[..., None]
    )
    expected, magnitude = rnd(mx.sum(terms, -2)), mx.sum(mx.abs(terms), -2)
    rows = mx.arange(n - key_start) + key_start
    valid = rows < ((start + mx.arange(length) + 1) // ratio)[:, None]
    expected = np.asarray(mx.where(valid, expected, -float("inf")))
    actual = np.asarray(actual)
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    np.testing.assert_array_less(
        np.abs(actual - expected)[finite],
        (2 * 2.0**-7 * np.asarray(magnitude) + 3e-5)[finite],
    )


@pytest.mark.parametrize("heads", [8, 32])   # 32: the head-split MMA tiles DeepSeek-V4.1 runs
@pytest.mark.parametrize("restricted", [False, True])
def test_row_batched_index_matches_each_request_alone(heads, restricted):
    """packed_index_scores_rows / index_select_rows: each decode request's row (own keys,
    position, width, count; widths above and below the count, repeated positions) gets the
    scores and indices packed_index_scores / index_select give that request alone."""
    from omlx.patches.deepseek_v41.kernels import index_select, index_select_rows, packed_index_scores_rows

    rng = np.random.default_rng(23)
    dim, count, ratio = 128, 24, 2
    lengths = [57, 9, 300, 57, 130]
    positions = [2 * n - 1 for n in lengths]
    positions[3] = positions[0]
    q = quantize_activation(mx.array(rng.normal(size=(1, len(lengths), heads, dim)), mx.bfloat16), bits=4)
    w = mx.array(rng.normal(size=(1, len(lengths), heads)).astype(np.float32)) / heads
    keys = [pack_activation(mx.array(rng.normal(size=(1, n, dim)).astype(np.float32)), 4) for n in lengths]
    # Scores tie across rows whose keys repeat: the selection must still take the lower position.
    keys[3] = mx.concatenate([keys[3][:, :20], keys[3][:, :20], keys[3][:, 40:]], 1)
    if restricted:
        cand = [np.sort(rng.choice(n, size=min(n, 40), replace=False)) for n in lengths]
        cand[1] = np.concatenate([[-1, -1], cand[1]])   # leading -1 slots, as candidate blocks give
        widths = [len(x) for x in cand]
        rows = [mx.array(x, mx.int32).reshape(1, 1, -1) for x in cand]
        candidates = mx.array(np.stack([np.pad(x, (0, max(widths) - len(x)), constant_values=-1) for x in cand]),
                              mx.int32)[None]
    else:
        widths = [min(n, (p + 1) // ratio) for n, p in zip(lengths, positions)]
        rows = [None] * len(lengths)
        candidates = None
    counts = [min(count, n) for n in (widths if restricted else lengths)]
    scores = packed_index_scores_rows(q, keys, w, positions, ratio, widths, candidates)
    ids = index_select_rows(scores, widths, counts, candidates)
    for r, (k, p, n, c, cr) in enumerate(zip(keys, positions, widths, counts, rows)):
        alone = packed_index_scores(q[:, r : r + 1], k if restricted else k[:, :n], w[:, r : r + 1], p, ratio, cr)
        assert mx.array_equal(scores[:, r : r + 1, :n], alone).item()
        assert mx.array_equal(ids[r], index_select(alone, c, cr)).item()


@pytest.mark.parametrize("rows", [1, 6, 16])
@pytest.mark.parametrize("width,distinct", [(4096, 0), (16384, 0), (9000, 3)])
def test_splitk_index_select_matches_single_tg_and_reference(monkeypatch, rows, width, distinct):
    """Split-K multi-TG _index_select_splitk must stay lazy and match the single-TG kernel
    bit-for-bit across all-inf, sparse finite, -0/+0 ties, heavy tie storms (overflowing
    CAP=2048), count > CAP, and explicit candidates."""
    rng = np.random.default_rng(1000 + rows * 31 + width + distinct)
    if distinct:
        data = rng.integers(0, distinct, (1, rows, width)).astype(np.float32)
    else:
        data = rng.normal(size=(1, rows, width)).astype(np.float32)
    if rows >= 6:
        data[0, 0, :] = -np.inf                           # tf == 0
        data[0, 1, : width - 17] = -np.inf                # tf < k (sparse finite)
        data[0, 2, ::3] = 0.0                             # -0.0 == +0.0 tie-break
        data[0, 2, 1::3] = -0.0
    else:
        data[0, 0, ::4] = -np.inf
        data[0, 0, 1::5] = 0.0
        data[0, 0, 2::5] = -0.0
    scores = mx.array(data)
    candidates = np.sort(rng.choice(4 * width, width, replace=False)).astype(np.int32)
    candidates = mx.array(np.broadcast_to(candidates, (1, rows, width)).copy())
    mx.eval(scores, candidates)

    for count in (1, 512, 2048, 2500):
        def unexpected_eval(*_args):
            raise AssertionError("Split-K index_select must remain lazy")

        with monkeypatch.context() as patch:
            patch.setattr(mx, "eval", unexpected_eval)
            patch.setattr(mx, "async_eval", unexpected_eval)
            got = kernels._index_select_splitk(scores, count)
            got_cand = kernels._index_select_splitk(scores, count, candidates)
        single = kernels._index_select_kernel()(
            inputs=[scores, mx.zeros((8,), mx.int32), mx.array([width, count, 0, 0, 0, 0, 0, 0], mx.uint32)],
            template=[("CAND", False)],
            grid=(1024 * rows, 1, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(1, rows, count)],
            output_dtypes=[mx.int32],
        )[0]
        single_cand = kernels._index_select_kernel()(
            inputs=[scores, candidates, mx.array([width, count, 0, 0, 0, 0, 0, 0], mx.uint32)],
            template=[("CAND", True)],
            grid=(1024 * rows, 1, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(1, rows, count)],
            output_dtypes=[mx.int32],
        )[0]
        assert mx.array_equal(got, single).item(), (rows, width, distinct, count)
        assert mx.array_equal(got_cand, single_cand).item(), (rows, width, distinct, count)


@pytest.mark.parametrize("length", [1, 6, 16])
def test_splitk_packed_index_topk_verify_batch_1_to_16(monkeypatch, length):
    """Verify batches R = 1..16 at long context use single-tile index_select and _block_max
    lazily and match full argsort + candidate_block_ids bit-for-bit."""
    mx.random.seed(6700 + length)
    width, ratio = 4200, 2
    start = width * ratio - 1
    q = quantize_activation(
        mx.random.normal((1, length, 8, 64)).astype(mx.bfloat16), bits=4
    )
    keys = pack_activation(mx.random.normal((1, width, 64)).astype(mx.bfloat16), 4)
    weights = mx.random.normal((1, length, 8))
    mx.eval(q, keys, weights)

    scores = packed_index_scores(q, keys, weights, start, ratio)
    order = mx.argsort(-scores, axis=-1)[..., :512].astype(mx.int32)
    valid = mx.take_along_axis(scores, order, -1) > -float("inf")
    expected_ids = mx.sort(mx.where(valid, order, -1), axis=-1)
    lengths = (mx.arange(start + 1, start + length + 1) // ratio)[None, :, None]
    expected_blocks = mx.sort(candidate_block_ids(scores, lengths, 128, 8), -1)
    mx.eval(expected_ids, expected_blocks)

    def unexpected_eval(*_args):
        raise AssertionError("Single-tile verify packed_index_topk must remain lazy")

    with monkeypatch.context() as patch:
        patch.setattr(mx, "eval", unexpected_eval)
        patch.setattr(mx, "async_eval", unexpected_eval)
        actual_ids, actual_blocks = kernels.packed_index_topk(
            q, keys, weights, start, ratio, 512, block_count=128, block_size=8
        )
    assert mx.array_equal(actual_ids, expected_ids).item()
    assert mx.array_equal(actual_blocks, expected_blocks).item()


def test_splitk_templates_do_not_depend_on_width_count_or_splits(monkeypatch):
    """Split-K top-k passes width, count, and split count via runtime meta, so each stage
    compiles once, and auto-dispatch triggers only for ((rows >= 8 and n >= 32768) or n >= 65536)."""
    templates = {}
    single_calls = []

    def fake_kernels():
        def make(name):
            def launch(**kw):
                templates.setdefault(name, set()).add(tuple(kw.get("template", ())))
                return [mx.zeros(s, t) for s, t in zip(kw["output_shapes"], kw["output_dtypes"])]

            return launch

        return tuple(make(n) for n in ("hist", "thresh", "gather", "final"))

    def fake_single(rows=False):
        def launch(**kw):
            single_calls.append((kw["output_shapes"][0][1], int(kw["inputs"][2][0].item())))
            return [mx.zeros(s, t) for s, t in zip(kw["output_shapes"], kw["output_dtypes"])]

        return launch

    monkeypatch.setattr(kernels, "_index_select_splitk_kernels", fake_kernels)
    monkeypatch.setattr(kernels, "_index_select_kernel", fake_single)
    with mx.stream(mx.cpu):
        # Below threshold: stay on fast 2-pass single-TG kernel.
        for rows, width, count in ((1, 16384, 512), (6, 50000, 2048)):
            kernels.index_select(mx.zeros((1, rows, width), mx.float32), count)
        # Above threshold: dispatch Split-K multi-TG kernel.
        for rows, width, count in ((8, 32768, 2048), (16, 50000, 1024), (1, 65536, 512)):
            kernels.index_select(mx.zeros((1, rows, width), mx.float32), count)
    assert single_calls == [(1, 16384), (6, 50000)]
    assert {k: len(v) for k, v in templates.items()} == {
        "hist": 1,
        "thresh": 1,
        "gather": 1,
        "final": 1,
    }
