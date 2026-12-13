# SPDX-License-Identifier: Apache-2.0
"""Padded Qwen3.5 batches served per row by the batch-1 attention routes."""

from __future__ import annotations

import contextlib
import copy
import importlib
import random
import types

import mlx.core as mx
import pytest

q35 = pytest.importorskip("mlx_vlm.models.qwen3_5.language")
from mlx_lm.models.cache import BatchKVCache  # noqa: E402
from mlx_vlm.models.qwen3_5.config import TextConfig  # noqa: E402
from mlx_vlm.speculative import cache_state  # noqa: E402

from omlx.patches import qwen35_deferred_realign as dr  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402
from omlx.patches.mlx_lm_mtp import fused_batch  # noqa: E402
from omlx.patches.turboquant_attention import (  # noqa: E402
    apply_turboquant_attention_patch,
)
from omlx.patches.vlm_batch_kv_capacity import (  # noqa: E402
    apply_batch_kv_capacity_patch,
)
from omlx.turboquant_kv import quantized_cache_class  # noqa: E402

DTYPE = mx.bfloat16
Q_HEADS, KV_HEADS, D = 12, 2, 256
SCALE = D**-0.5
# Below 1024 keys every GPU uses the one-pass plan; above 8192 every GPU uses
# a two-pass plan, so these rows never share a ragged-kernel plan.
SHORT, LONG = 600, 9000


def _fresh_seams(monkeypatch):
    from omlx.patches import qwen35_padded_row_attention as mod
    from omlx.patches import qwen35_verify_sdpa_split as split

    for name in (
        "_qwen3_5_left_padded_attention",
        "_create_qwen3_5_attention_mask",
        "_set_qwen3_5_decode_left_padding",
    ):
        monkeypatch.setattr(q35, name, getattr(q35, name))
    monkeypatch.setattr(mod, "_PATCHED", False)
    monkeypatch.setattr(split, "_PATCHED", False, raising=False)
    monkeypatch.setattr(q35, "_omlx_verify_attention", False, raising=False)
    monkeypatch.setattr(q35, "_omlx_tq_target_verify_patched", False, raising=False)
    return mod, split


@pytest.fixture
def patched(monkeypatch):
    mod, split = _fresh_seams(monkeypatch)
    # The seams a served Qwen3.5 model already has: the bounded padded-verify
    # kernel (MTP runtime) and the batch-1 verify split.
    from omlx.patches.mlx_vlm_mtp import qwen35_verify_attention

    qwen35_verify_attention.apply(q35)
    split.apply_qwen35_verify_sdpa_split_patch()
    original = q35._qwen3_5_left_padded_attention
    calls = []

    def spy(*args, **kwargs):
        calls.append(kwargs.get("cache"))
        return original(*args, **kwargs)

    monkeypatch.setattr(q35, "_qwen3_5_left_padded_attention", spy)
    assert mod.apply_qwen35_padded_row_attention_patch()
    return types.SimpleNamespace(mod=mod, original=original, calls=calls)


def _layers():
    # Two full-attention layers around one linear layer, like the hybrid stack.
    return [
        types.SimpleNamespace(is_linear=False),
        types.SimpleNamespace(is_linear=True),
        types.SimpleNamespace(is_linear=False),
    ]


def _step(lengths, length, seed=0):
    """Caches for two full-attention layers, filled to len - length, then one step."""
    mx.random.seed(seed)
    total = max(lengths)
    caches = [BatchKVCache([total - n for n in lengths]), None, BatchKVCache([total - n for n in lengths])]
    batch = len(lengths)
    k = mx.random.normal((batch, KV_HEADS, total - length, D)).astype(DTYPE)
    v = mx.random.normal((batch, KV_HEADS, total - length, D)).astype(DTYPE)
    for c in (caches[0], caches[2]):
        c.update_and_fetch(k, v)
    h = mx.zeros((batch, length, 8), dtype=DTYPE)
    mask = q35._create_qwen3_5_attention_mask(h, caches[0])
    decode_pads = (
        getattr(caches[0], "_qwen3_5_decode_left_padding", None)
        if isinstance(mask, str) and mask == "left_padded_decode"
        else None
    )
    q35._set_qwen3_5_decode_left_padding(caches, _layers(), decode_pads)
    cache = caches[2]
    nk = mx.random.normal((batch, KV_HEADS, length, D)).astype(DTYPE)
    nv = mx.random.normal((batch, KV_HEADS, length, D)).astype(DTYPE)
    keys, values = cache.update_and_fetch(nk, nv)
    queries = mx.random.normal((batch, Q_HEADS, length, D)).astype(DTYPE)
    attn_mask = None if isinstance(mask, str) and mask == "left_padded_decode" else mask
    return cache, queries, keys, values, attn_mask, [total - n for n in lengths]


def _solo(original, queries, keys, values, pads):
    """What each row gets as a lone request."""
    rows = []
    for i, p in enumerate(pads):
        q, k, v = queries[i : i + 1], keys[i : i + 1, :, p:, :], values[i : i + 1, :, p:, :]
        if queries.shape[2] == 1:
            rows.append(mx.fast.scaled_dot_product_attention(q, k, v, scale=SCALE))
        else:
            out = original(q, k, v, cache=None, scale=SCALE, mask="causal")
            rows.append(_loop(q, k, v) if out is None else out)
    return mx.concatenate(rows, axis=0)


def _loop(q, k, v):
    prefix = k.shape[2] - q.shape[2]
    return mx.concatenate(
        [
            mx.fast.scaled_dot_product_attention(
                q[:, :, i : i + 1], k[:, :, : prefix + i + 1], v[:, :, : prefix + i + 1], scale=SCALE
            )
            for i in range(q.shape[2])
        ],
        axis=2,
    )


def _call(queries, keys, values, cache, mask):
    return q35._qwen3_5_left_padded_attention(
        queries, keys, values, cache=cache, scale=SCALE, mask=mask
    )


def test_decode_rows_with_different_plans_match_solo(patched):
    cache, q, k, v, mask, pads = _step([SHORT, LONG], 1)
    out = _call(q, k, v, cache, mask)
    assert out is not None
    assert mx.array_equal(out, _solo(patched.original, q, k, v, pads)).item()
    assert cache not in patched.calls  # the batched original never ran


def test_decode_rows_sharing_a_plan_keep_the_ragged_kernel(patched):
    cache, q, k, v, mask, _ = _step([LONG - 200, LONG], 1)
    _call(q, k, v, cache, mask)
    assert cache in patched.calls


@pytest.mark.parametrize("length", [2, 4])
def test_long_verify_rows_match_solo(patched, length):
    cache, q, k, v, mask, pads = _step([SHORT + 3000, LONG], length)
    assert isinstance(mask, mx.array)
    out = _call(q, k, v, cache, mask)
    assert out is not None
    assert mx.array_equal(out, _solo(patched.original, q, k, v, pads)).item()
    assert cache not in patched.calls


def test_long_verify_rows_are_claimed_when_another_model_started_first(monkeypatch):
    # A non-Qwen VLM start installs the verify split and this patch before a
    # Qwen3.5 load applies the bounded verify kernel. Without the bounded
    # kernel inside both wrappers it returns None for these rows.
    from omlx.patches.mlx_vlm_mtp import qwen35_verify_attention

    mod, split = _fresh_seams(monkeypatch)
    split.apply_qwen35_verify_sdpa_split_patch()
    assert mod.apply_qwen35_padded_row_attention_patch()
    qwen35_verify_attention.apply(q35)
    cache, q, k, v, mask, _ = _step([SHORT + 3000, LONG], 4)
    assert _call(q, k, v, cache, mask) is not None


def test_short_verify_keeps_the_bounded_kernel(patched):
    cache, q, k, v, mask, _ = _step([SHORT, 4000], 4)
    _call(q, k, v, cache, mask)
    assert cache in patched.calls


def test_stale_verify_rows_are_ignored(patched):
    cache, q, k, v, mask, _ = _step([SHORT + 3000, LONG], 4)
    pads, idx, length, shape = getattr(cache, patched.mod._ROWS_ATTR)
    setattr(cache, patched.mod._ROWS_ATTR, (pads, idx - 1, length, shape))
    _call(q, k, v, cache, mask)
    assert cache in patched.calls


def test_unexpected_mask_is_delegated(patched):
    cache, q, k, v, _, _ = _step([SHORT + 3000, LONG], 4)
    odd = mx.ones((1, 1, 4, k.shape[2]), dtype=mx.bool_)
    _call(q, k, v, cache, odd)
    assert cache in patched.calls


def test_rows_are_cleared_when_the_next_forward_is_not_padded(patched):
    cache, *_ = _step([SHORT + 3000, LONG], 4)
    assert hasattr(cache, patched.mod._ROWS_ATTR)
    h = mx.zeros((2, 1, 8), dtype=DTYPE)
    caches = [cache, None, cache]
    q35._create_qwen3_5_attention_mask(h, cache)
    q35._set_qwen3_5_decode_left_padding(caches, _layers(), None)
    assert not hasattr(cache, patched.mod._ROWS_ATTR)



def _padded_causal(cache, length):
    """The mask a padded batch should have: left padding plus causal."""
    from mlx_lm.models.base import create_causal_mask

    return create_causal_mask(
        length, offset=cache._idx - length, left_padding=cache.left_padding
    )


def _reference(queries, keys, values, mask):
    """Plain float32 attention over the whole padded batch with its mask."""
    q = queries.astype(mx.float32)
    k = mx.repeat(keys.astype(mx.float32), Q_HEADS // KV_HEADS, axis=1)
    v = mx.repeat(values.astype(mx.float32), Q_HEADS // KV_HEADS, axis=1)
    scores = mx.where(mask, (q @ k.transpose(0, 1, 3, 2)) * SCALE, -mx.inf)
    return mx.softmax(scores, axis=-1) @ v


@pytest.mark.parametrize("length", [1, 4])
def test_rows_match_an_independent_masked_reference(patched, length):
    # Unlike _solo, this shares no slicing with the patch.
    cache, q, k, v, mask, _ = _step([SHORT, LONG], length)
    out = _call(q, k, v, cache, mask)
    assert out is not None and cache not in patched.calls
    ref = _reference(q, k, v, _padded_causal(cache, length))
    assert mx.allclose(out.astype(mx.float32), ref, atol=2e-2, rtol=2e-2).item()


def test_forwards_wider_than_a_verify_block_keep_their_path(patched):
    # A prefill chunk through the verifier is not a verify block.
    cache, q, k, v, mask, _ = _step([SHORT + 3000, LONG], patched.mod._MAX_VERIFY_WIDTH + 7)
    assert not hasattr(cache, patched.mod._ROWS_ATTR)
    _call(q, k, v, cache, mask)
    assert cache in patched.calls


def test_a_mask_that_hides_more_than_padding_is_not_claimed(patched, monkeypatch):
    from mlx_lm.models.base import create_causal_mask

    def stricter(h, cache):
        # Same shape as the padded causal mask, but row 1 may not see its
        # first real key: dropping the mask per row would change its output.
        mask = create_causal_mask(
            h.shape[1], offset=cache._idx, left_padding=cache.left_padding
        )
        first = int(cache.left_padding[1].item())
        return mask & ~(mx.arange(mask.shape[-1]) == first)[None, None, None, :]

    # Re-apply the hook over a mask creator that adds that restriction.
    monkeypatch.setattr(patched.mod, "_PATCHED", False)
    monkeypatch.setattr(q35, "_create_qwen3_5_attention_mask", stricter)
    monkeypatch.setattr(q35, "_qwen3_5_left_padded_attention", patched.original)
    assert patched.mod.apply_qwen35_padded_row_attention_patch()
    cache, *_ = _step([SHORT + 3000, LONG], 4)
    assert not hasattr(cache, patched.mod._ROWS_ATTR)


def _bank(lengths, seed=0):
    mx.random.seed(seed)
    total = max(lengths)
    cache = BatchKVCache([total - n for n in lengths])
    k = mx.random.normal((len(lengths), KV_HEADS, total, D)).astype(DTYPE)
    v = mx.random.normal((len(lengths), KV_HEADS, total, D)).astype(DTYPE)
    cache.update_and_fetch(k, v)
    return cache


def _pair(lengths):
    """A stock cache and a copy that defers its ragged rollbacks."""
    ref, exp = _bank(lengths), _bank(lengths)
    exp.__dict__[dr.MARK] = True
    return ref, exp


def _cycle(caches, block, accepted, seed):
    """One verify block, then the rollback an MTP commit runs."""
    mx.random.seed(seed)
    batch = caches[0].left_padding.size
    k = mx.random.normal((batch, KV_HEADS, block, D)).astype(DTYPE)
    v = mx.random.normal((batch, KV_HEADS, block, D)).astype(DTYPE)
    for c in caches:
        c.update_and_fetch(k, v)
        cache_state._trim_append_caches([c], [a + 1 for a in accepted], block)


def _live_rows(cache):
    """Each row's keys and values, read without a realignment."""
    tails = cache.__dict__.get(dr.TAIL) or [0] * cache.left_padding.size
    return [
        (cache._keys[r, :, p : cache._idx - t], cache._values[r, :, p : cache._idx - t])
        for r, (p, t) in enumerate(zip(cache.left_padding.tolist(), tails))
    ]


def _assert_same_rows(ref, exp):
    assert mx.array_equal(ref.offset, exp.offset).item()
    for (rk, rv), (ek, ev) in zip(_live_rows(ref), _live_rows(exp), strict=True):
        assert mx.array_equal(rk, ek).item() and mx.array_equal(rv, ev).item()


def test_ragged_rollbacks_defer_and_keep_rows_exact(patched):
    # Three rows past a bank-growth boundary, tails capped at _MAX_TAIL.
    ref, exp = _pair([300, 500, 700])
    rng = random.Random(7)
    saw_tail = grew_with_tails = False
    for step in range(40):
        block = rng.choice([3, 4, 5])
        width, had_tails = exp._logical_width(), dr.tails(exp) is not None
        _cycle([ref, exp], block, [rng.randrange(block) for _ in range(3)], step)
        saw_tail |= dr.tails(exp) is not None
        grew_with_tails |= had_tails and exp._logical_width() > width
        assert max(exp.__dict__.get(dr.TAIL) or [0]) <= dr._MAX_TAIL
        _assert_same_rows(ref, exp)
    assert saw_tail and grew_with_tails


@pytest.mark.parametrize("block,verify", [(1, True), (4, True), (4, False)])
def test_tail_attention_matches_the_realigned_cache(patched, block, verify):
    ref, exp = _pair([3000, 9000])
    layer2 = _pair([3000, 9000])[1]
    _cycle([ref, exp, layer2], 4, [3, 1], seed=11)
    assert dr.tails(exp) == [0, 2]
    mx.random.seed(21)
    q = mx.random.normal((2, Q_HEADS, block, D)).astype(DTYPE)
    nk = mx.random.normal((2, KV_HEADS, block, D)).astype(DTYPE)
    nv = mx.random.normal((2, KV_HEADS, block, D)).astype(DTYPE)
    outs = []
    for c, c2 in ((ref, ref), (exp, layer2)):
        with dr.verifying() if verify else contextlib.nullcontext():
            h = mx.zeros((2, block, 8), dtype=DTYPE)
            mask = q35._create_qwen3_5_attention_mask(h, c)
            decode = isinstance(mask, str)
            pads = c._qwen3_5_decode_left_padding if decode else None
            q35._set_qwen3_5_decode_left_padding([c, None, c2], _layers(), pads)
            keys, values = c.update_and_fetch(nk, nv)
            if verify:
                outs.append(_call(q, keys, values, c, None if decode else mask))
            else:
                # An ordinary forward runs masked SDPA over the whole bank.
                outs.append(
                    q35.scaled_dot_product_attention(
                        q, keys, values, cache=c, scale=SCALE, mask=mask
                    )
                )
    assert dr.tails(exp) == dr.tails(layer2) == ([0, 2] if verify else None)
    assert mx.array_equal(outs[0], outs[1]).item()


@pytest.mark.parametrize(
    "touch",
    [
        lambda c: c.filter([1]),
        lambda c: c.extend(_bank([5000], seed=2)),
        lambda c: c.extract(1).state[0],
        lambda c: c.state,
    ],
    ids=["filter", "extend", "extract", "state"],
)
def test_other_cache_access_realigns_first(patched, touch):
    ref, exp = _pair([3000, 9000])
    _cycle([ref, exp], 4, [3, 0], seed=1)
    assert dr.tails(exp) == [0, 3]
    a, b = touch(ref), touch(exp)
    assert dr.tails(exp) is None
    _assert_same_rows(ref, exp)
    if isinstance(a, mx.array):
        assert mx.array_equal(a, b).item()


@pytest.mark.parametrize(
    "deferred_tail,lengths",
    [(False, (37, 30)), (True, (37, 30)), (True, (33, 33))],
)
def test_mixed_quantized_batch_rolls_back_like_the_deepcopy(
    monkeypatch, deferred_tail, lengths
):
    """turboquant_skip_last: affine8 layers next to the plain last layer."""
    mod, _ = _fresh_seams(monkeypatch)
    apply_batch_kv_capacity_patch()
    apply_turboquant_attention_patch()
    mod.apply_qwen35_padded_row_attention_patch()
    language = q35.LanguageModel(
        TextConfig(
            model_type="qwen3_5",
            hidden_size=64,
            intermediate_size=128,
            linear_num_value_heads=2,
            linear_num_key_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            num_hidden_layers=4,
            num_attention_heads=4,
            rms_norm_eps=1e-6,
            vocab_size=100,
            num_key_value_heads=2,
            max_position_embeddings=4096,
            head_dim=64,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [2, 1, 1],
            },
            full_attention_interval=2,
        )
    )
    mx.eval(language.parameters())
    rows = []
    for n in lengths:
        row = language.make_cache()  # recurrent, attention, recurrent, attention
        row[1] = quantized_cache_class("affine8")(bits=8)
        tokens = mx.random.randint(0, 100, (1, n), key=mx.random.key(n))
        mx.eval(language.model(tokens, cache=row))
        rows.append(row)
    cache = bg._merge_row_caches(rows)
    depth = 3
    for cycle, accepted in enumerate(([3, 0], [0, 0], [0, 3], [1, 2])):
        block = mx.random.randint(0, 100, (2, depth + 1), key=mx.random.key(cycle))
        mx.eval(language.model(block, cache=cache))
        references = []
        for kept in accepted:
            view = copy.deepcopy(cache)
            for layer in (view[1], view[3]):
                layer.trim(depth - kept)
            references.append(view)
        if deferred_tail:
            cache[3].__dict__["_omlx_tail_ok"] = True
        # Select by type: reading ``keys`` on an instance realigns a deferred tail.
        attention = [
            c for c in fused_batch._cache_leaves(cache) if hasattr(type(c), "keys")
        ]
        with fused_batch._ragged_trim_rows(cache, accepted, depth):
            cache_state._trim_append_caches(
                attention, [a + 1 for a in accepted], depth + 1
            )
        fused_batch._align_mixed_rows_if_needed(cache)
        for width in (1, depth + 1):
            tokens = mx.random.randint(
                0, 100, (2, width), key=mx.random.key(100 + cycle)
            )
            out = language.model(tokens, cache=copy.deepcopy(cache))
            for row, view in enumerate(references):
                ref = language.model(tokens, cache=copy.deepcopy(view))
                assert mx.allclose(out[row], ref[row], atol=1e-4, rtol=1e-4).item(), (
                    cycle,
                    width,
                    row,
                )
        step = mx.random.randint(0, 100, (2, 1), key=mx.random.key(200 + cycle))
        mx.eval(language.model(step, cache=cache))



@pytest.mark.parametrize("leaves", [0, 1])
def test_decode_pads_left_on_a_later_layer_do_not_outlive_a_join(patched, leaves):
    # Pads stored on a layer's cache; a forward that
    # refreshes only the first full-attention layer leaves the rest stale
    # once the rows change. A join alone raised KeyError in the per-row
    # fallback; a row leaving as another joins keeps the count and would
    # read the wrong pads without raising.
    cache, q, k, v, mask, pads = _step([300, 500, 700], 1)
    cache._qwen3_5_decode_left_padding = list(pads)
    if leaves:
        cache.filter([0, 2])
    cache.extend(_bank([400]))
    mx.random.seed(3)
    batch = int(cache.left_padding.shape[0])
    assert batch == 4 - leaves
    assert cache._qwen3_5_decode_left_padding != cache.left_padding.tolist()
    kk = mx.random.normal((batch, KV_HEADS, 1, D)).astype(DTYPE)
    keys, values = cache.update_and_fetch(kk, kk)
    q = mx.random.normal((batch, Q_HEADS, 1, D)).astype(DTYPE)
    out = _call(q, keys, values, cache, None)
    assert out.shape[0] == batch
    assert not hasattr(cache, "_qwen3_5_decode_left_padding")


@pytest.mark.parametrize("seed", range(6))
def test_padded_batch_matches_solo_rows_through_batch_changes(patched, seed):
    """Rows join, leave, swap, are cancelled and roll back raggedly. After every
    event each layer's decode pads agree with its cache, and the padded batched
    attention of every row equals that row run alone."""
    rng = random.Random(seed)
    layers = 3
    lengths = [rng.choice([40, 300, 900, 2500]) for _ in range(3)]
    caches = []
    for layer in range(layers):
        c = _bank(lengths, seed=100 * seed + layer)
        c.__dict__[dr.MARK] = True
        caches.append(c)
    spec = [types.SimpleNamespace(is_linear=False)] * layers
    counter = [1000 * seed]

    def new_row(n):
        counter[0] += 1
        return [_bank([n], seed=counter[0] + layer) for layer in range(layers)]

    def step(length, verifier):
        n = int(caches[0].left_padding.shape[0])
        h = mx.zeros((n, length, 8), dtype=DTYPE)
        with dr.verifying() if length > 1 else contextlib.nullcontext():
            mask = q35._create_qwen3_5_attention_mask(h, caches[0])
            decode = isinstance(mask, str)
            if verifier:
                # mlx-vlm's verifier stores the pads on every layer's cache;
                # the qwen4_exp forward does not.
                pads = caches[0]._qwen3_5_decode_left_padding if decode else None
                q35._set_qwen3_5_decode_left_padding(caches, spec, pads)
            for layer, c in enumerate(caches):
                before = _live_rows(c)
                mx.random.seed(rng.randrange(10**6))
                nk = mx.random.normal((n, KV_HEADS, length, D)).astype(DTYPE)
                nv = mx.random.normal((n, KV_HEADS, length, D)).astype(DTYPE)
                q = mx.random.normal((n, Q_HEADS, length, D)).astype(DTYPE)
                keys, values = c.update_and_fetch(nk, nv)
                got = _call(q, keys, values, c, None if decode else mask)
                if got is None:
                    # No padding left: the model's ordinary attention.
                    got = q35.scaled_dot_product_attention(
                        q, keys, values, cache=c, scale=SCALE, mask=None if decode else mask
                    )
                pads_now = getattr(c, "_qwen3_5_decode_left_padding", None)
                assert pads_now is None or list(pads_now) == c.left_padding.tolist()
                rows = []
                for r, (bk, bv) in enumerate(before):
                    rk = mx.concatenate([bk[None], nk[r : r + 1]], axis=2)
                    rv = mx.concatenate([bv[None], nv[r : r + 1]], axis=2)
                    rows.append(
                        mx.fast.scaled_dot_product_attention(
                            q[r : r + 1], rk, rv, scale=SCALE
                        )
                        if length == 1
                        else _loop(q[r : r + 1], rk, rv)
                    )
                want = mx.concatenate(rows, axis=0)
                assert got.shape == want.shape
                assert mx.allclose(got, want, atol=3e-2, rtol=3e-2).item(), (layer, length)

    def leave(row):
        keep = [i for i in range(int(caches[0].left_padding.shape[0])) if i != row]
        for c in caches:
            c.filter(keep)

    def join():
        extra = new_row(rng.choice([40, 300, 900, 2500]))
        for c, e in zip(caches, extra):
            c.extend(e)

    for event_no in range(8):
        step(1, verifier=True)
        n = int(caches[0].left_padding.shape[0])
        event = rng.choice(["join", "leave", "swap", "cancel", "rollback", "rollback"])
        if event == "join" and n < 6:
            join()
        elif event in ("leave", "cancel") and n > 2:
            leave(rng.randrange(n))
        elif event == "swap":
            leave(rng.randrange(n))
            join()
        else:
            accepted = [rng.randrange(4) for _ in range(n)]
            for layer, c in enumerate(caches):
                _cycle([c], 4, accepted, seed=seed * 50 + event_no + layer)
        step(rng.choice([1, 1, 2]), verifier=False)


def _swapped_layer_pair(first_lengths, kept, joined, seed):
    """Two full-attention layers whose batch changed at the same count.

    The second layer keeps the pads stored before the swap, the way the
    qwen4_exp forward leaves every layer but the first.
    """
    layers = [_bank(first_lengths, seed=seed + n) for n in range(2)]
    stale = layers[1].left_padding.tolist()
    for n, c in enumerate(layers):
        c.__dict__[dr.MARK] = True
        c.filter(kept)
        c.extend(_bank([joined], seed=seed + 10 + n))
    layers[1]._qwen3_5_decode_left_padding = stale
    assert stale != layers[1].left_padding.tolist()
    assert len(stale) == layers[1].left_padding.size
    return layers


def _decode_step(layers, seed):
    batch = int(layers[0].left_padding.shape[0])
    mx.random.seed(seed)
    h = mx.zeros((batch, 1, 8), dtype=DTYPE)
    mask = q35._create_qwen3_5_attention_mask(h, layers[0])
    assert isinstance(mask, str)
    nk = mx.random.normal((batch, KV_HEADS, 1, D)).astype(DTYPE)
    q = mx.random.normal((batch, Q_HEADS, 1, D)).astype(DTYPE)
    rows = [_live_rows(layers[1])]
    keys, values = layers[1].update_and_fetch(nk, nk)
    return q, keys, values, rows[0], nk


def _solo_rows(q, before, nk):
    out = []
    for r, (bk, bv) in enumerate(before):
        rk = mx.concatenate([bk[None], nk[r : r + 1]], axis=2)
        rv = mx.concatenate([bv[None], nk[r : r + 1]], axis=2)
        out.append(mx.fast.scaled_dot_product_attention(q[r : r + 1], rk, rv, scale=SCALE))
    return mx.concatenate(out, axis=0)


def test_stale_decode_pads_do_not_reach_the_per_row_decode_path(patched):
    # Rows with different ragged-kernel plans take _decode_rows, which reads the
    # stored pads. After a swap at the same count they describe the old rows.
    layers = _swapped_layer_pair([SHORT, LONG], [1], SHORT + 100, seed=1)
    q, keys, values, before, nk = _decode_step(layers, seed=5)
    got = _call(q, keys, values, layers[1], None)
    want = _solo_rows(q, before, nk)
    assert mx.allclose(got, want, atol=3e-2, rtol=3e-2).item()


def test_stale_decode_pads_do_not_reach_the_tail_path(patched):
    # A layer with tails reads the stored pads before any fallback.
    layers = _swapped_layer_pair([SHORT, LONG], [1], SHORT + 100, seed=2)
    for c in layers:
        _cycle([c], 4, [3, 1], seed=9)
    assert dr.tails(layers[1]) is not None
    q, keys, values, before, nk = _decode_step(layers, seed=6)
    got = _call(q, keys, values, layers[1], None)
    want = _solo_rows(q, before, nk)
    assert mx.allclose(got, want, atol=3e-2, rtol=3e-2).item()


def test_mixed_quantized_batch_stays_unrealigned_past_max_tail(patched):
    ref_plain, exp_plain = _pair([300, 500])

    def make_q8_pair():
        rows = []
        for idx, length in enumerate((300, 500)):
            c = quantized_cache_class("affine8")(bits=8)
            mx.random.seed(10 + idx)
            k = mx.random.normal((1, KV_HEADS, length, D)).astype(DTYPE)
            v = mx.random.normal((1, KV_HEADS, length, D)).astype(DTYPE)
            c.update_and_fetch(k, v)
            rows.append(c)
        return bg._merge_row_caches([[r] for r in rows])[0]

    ref_q8, exp_q8 = make_q8_pair(), make_q8_pair()
    exp_cache = [exp_q8, exp_plain]
    ref_cache = [ref_q8, ref_plain]
    depth = 3
    max_tail = 0
    for cycle, accepted in enumerate(([3, 0],) * 5 + ([0, 3], [1, 2])):
        mx.random.seed(100 + cycle)
        nk = mx.random.normal((2, KV_HEADS, depth + 1, D)).astype(DTYPE)
        nv = mx.random.normal((2, KV_HEADS, depth + 1, D)).astype(DTYPE)
        for c in (*exp_cache, *ref_cache):
            c.update_and_fetch(nk, nv)
        with fused_batch._ragged_trim_rows(exp_cache, accepted, depth):
            cache_state._trim_append_caches(
                exp_cache, [a + 1 for a in accepted], depth + 1
            )
        assert not fused_batch._align_mixed_rows_if_needed(exp_cache), cycle
        tail = dr.tails(exp_plain)
        if tail:
            max_tail = max(max_tail, max(tail))
        with fused_batch._ragged_trim_rows(ref_cache, accepted, depth):
            cache_state._trim_append_caches(
                ref_cache, [a + 1 for a in accepted], depth + 1
            )
        fused_batch._align_mixed_rows(ref_cache)
        _assert_same_rows(ref_plain, exp_plain)
    assert max_tail > dr._MAX_TAIL
    ref_plain.filter([0, 1])
    exp_plain.filter([0, 1])
    assert dr.tails(exp_plain) is None
    _assert_same_rows(ref_plain, exp_plain)


def _qwen4_language():
    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    return importlib.import_module("mlx_vlm.models.qwen4_exp.language")


@pytest.mark.parametrize("in_place", [False, True])
def test_decode_pads_follow_left_padding_after_they_were_checked(patched, in_place):
    # Pads that matched once must still be dropped when left_padding moves,
    # whether that binds a new array or, like MLX ``+=``, rewrites the old one.
    cache = _qwen4_language().BatchQSAKVCache([400, 200, 0])
    mx.random.seed(0)

    def append(length):
        kk = mx.random.normal((3, KV_HEADS, length, D)).astype(DTYPE)
        return cache.update_and_fetch(kk, kk)

    append(700)
    cache._qwen3_5_decode_left_padding = [400, 200, 0]
    q = mx.random.normal((3, Q_HEADS, 1, D)).astype(DTYPE)
    keys, values = append(1)
    _call(q, keys, values, cache, None)

    if in_place:
        checked = cache.left_padding
        cache.kv_cache.left_padding += mx.array([3, 0, 5])
        assert cache.left_padding is checked
    else:
        cache.prepare(right_padding=[3, 0, 5])
        append(6)
        cache.finalize()

    keys, values = append(1)
    pads = cache.left_padding.tolist()
    assert pads == [403, 200, 5]
    got = _call(q, keys, values, cache, None)
    want = _solo(patched.original, q, keys, values, pads)
    assert mx.allclose(got, want, atol=3e-2, rtol=3e-2).item()


@pytest.mark.parametrize("leaves", [0, 1])
def test_qwen4_pads_left_by_a_realigning_layer_do_not_outlive_a_join(patched, leaves):
    """The path that stores pads past the first layer, with no hand-set state.

    Below the QSA block budget a decode step over ragged tails realigns inside
    each full-attention layer and rebuilds that layer's mask there.
    """
    from test_mlx_vlm_qwen4_exp_compat import _tiny_config

    language = _qwen4_language()
    config = _tiny_config("qwen_sparse_attention")
    text = config.text_config
    text.num_hidden_layers = 3
    text.layer_types = ["linear_attention"] + ["qwen_sparse_attention"] * 2
    text.ple_layer_ids = []
    text.indexer_budget = 4096
    mx.random.seed(0)
    model = language.LanguageModel(text, config)
    mx.eval(model.parameters())
    rng = random.Random(5)

    def tokens(rows, length):
        return [[rng.randrange(2, 64) for _ in range(length)] for _ in range(rows)]

    def batch_of(prompts):
        rows = []
        for prompt in prompts:
            cache = model.make_cache()
            mx.eval(model(mx.array([prompt]), cache=cache).logits)
            rows.append(cache)
        return [type(layer[0]).merge(list(layer)) for layer in zip(*rows)]

    def run(block, **kwargs):
        out = model(mx.array(block), cache=batch, **kwargs)
        mx.eval(out.logits)
        return out

    histories = [tokens(1, n)[0] for n in (21, 14, 17)]
    batch = batch_of(histories)
    block, accepted = tokens(3, 3), [2, 0, 1]
    out = run(block, return_hidden=True)
    model.rollback_speculative_cache(batch, out.gdn_states, accepted, 3)
    histories = [h + b[: a + 1] for h, b, a in zip(histories, block, accepted)]
    step = tokens(3, 1)
    run(step)
    histories = [h + t for h, t in zip(histories, step)]
    assert batch[2]._qwen3_5_decode_left_padding == batch[2].left_padding.tolist()

    if leaves:
        for cache in batch:
            cache.filter([0, 2])
        del histories[1]
    histories.append(tokens(1, 12)[0])
    for cache, extra in zip(batch, batch_of(histories[-1:])):
        cache.extend(extra)
    step = tokens(len(histories), 1)
    got = run(step).logits
    for row, (history, token) in enumerate(zip(histories, step)):
        want = model(mx.array([history + token]), cache=model.make_cache()).logits
        assert mx.allclose(got[row, -1], want[0, -1], atol=1e-4, rtol=1e-4).item(), row
