# SPDX-License-Identifier: Apache-2.0
"""Deferred realignment of ragged MTP rollbacks on qwen4_exp QSA batch caches.

A ragged rollback (rows accept different draft counts) used to roll the whole
K/V bank and raw indexer bank of every QSA layer (``prepare(right_padding)`` +
``finalize()``). ``BatchQSAKVCache.trim_right`` now records per-row tails
instead, the gathered batch arm reads them, and every other consumer realigns
first. These tests drive the rollback through mlx-vlm's own
``_trim_append_caches`` and compare against the stock roll.
"""

from __future__ import annotations

import random

import mlx.core as mx
import pytest
from mlx_vlm.speculative import cache_state

from omlx.patches import kv_roll
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
from omlx.patches import qwen35_deferred_realign as deferred
from omlx.patches import vlm_batch_kv_capacity
from test_qwen4_qsa_decode_gather import _language, _tiny_text_config

compat.apply_mlx_vlm_qwen4_exp_compat_patch()


def _stock_rollback(retained, window):
    """The stock vector rollback: trim, then roll the right padding left."""

    def apply(cache):
        keep = max(retained)
        if window - keep:
            cache.trim(window - keep)
        padding = [keep - value for value in retained]
        if any(padding):
            cache.prepare(right_padding=padding)
            cache.finalize()

    return apply


def _served_rollback(retained, window):
    """What the served path runs: mlx-vlm's trim/append rollback."""

    def apply(cache):
        cache_state._trim_append_caches([cache], retained, window)

    return apply


@pytest.fixture
def rolled(monkeypatch):
    """Bytes moved by bank rolls, per call, wherever the roll is imported."""

    moved = []
    original = kv_roll._roll_logical_prefix

    def counting(x, shifts, length, axis, max_shift=None):
        if max_shift != 0:
            moved.append(x.nbytes * length // x.shape[axis])
        return original(x, shifts, length, axis, max_shift=max_shift)

    language = _language()
    for module in (language, deferred, vlm_batch_kv_capacity):
        monkeypatch.setattr(module, "_roll_logical_prefix", counting)
    return moved


class _Pair:
    """One QSA layer and the same batch twice: deferred (served rollback)
    and reference (stock roll at every rollback)."""

    def __init__(
        self, monkeypatch, prefixes, seed=7, gathered=True, rolled=None, **config
    ):
        self.monkeypatch = monkeypatch
        # Bytes rolled on the deferred side: one entry per step or rollback.
        self.rolled = [] if rolled is None else rolled
        self.moved = []
        self.step_moved = []
        self.language = _language()
        monkeypatch.setattr(self.language, "_BATCH_ROW_BANKS_ENABLED", True)
        self.gathered = gathered
        self.config = _tiny_text_config(**config)
        self.attention = self.language.Qwen4ExpAttention(self.config)
        mx.eval(self.attention.parameters())
        mx.random.seed(seed)
        self.inputs = [
            mx.random.normal((1, n, self.config.hidden_size)) for n in prefixes
        ]
        self.fast = self.language.BatchQSAKVCache.merge(self.rows())
        self.reference = self.language.BatchQSAKVCache.merge(self.rows())

    def rows(self):
        rows = []
        for prefix in self.inputs:
            row = self.language.QSAKVCache()
            mx.eval(self.attention(prefix, mask="causal", cache=row))
            rows.append(row)
        return rows

    def forward(self, cache, x, target_verify):
        self.monkeypatch.setattr(
            self.language, "_GATHERED_BATCH_DISABLED", not self.gathered
        )
        mask = self.language._create_qwen3_5_attention_mask(x, cache)
        out = self.attention(x, mask=mask, cache=cache, target_verify=target_verify)
        mx.eval(out)
        return out

    def step(self, length=1):
        batch = int(self.fast.offset.shape[0])
        x = mx.random.normal((batch, length, self.config.hidden_size))
        before = len(self.rolled)
        actual = self.forward(self.fast, x, length > 1)
        self.moved.append(sum(self.rolled[before:]))
        self.step_moved.append(self.moved[-1])
        expected = self.forward(self.reference, x, length > 1)
        assert mx.array_equal(actual, expected).item()
        assert self.fast.offset.tolist() == self.reference.offset.tolist()

    def rollback(self, retained, window):
        before = len(self.rolled)
        _served_rollback(retained, window)(self.fast)
        self.moved.append(sum(self.rolled[before:]))
        _stock_rollback(retained, window)(self.reference)
        assert self.fast.offset.tolist() == self.reference.offset.tolist()

    def assert_same_rows(self):
        """Every row holds the same tokens (padding columns may differ)."""
        batch = int(self.fast.offset.shape[0])
        for row in range(batch):
            a, b = self.fast.extract(row), self.reference.extract(row)
            assert a.offset == b.offset
            for x, y in (
                (a.keys, b.keys),
                (a.values, b.values),
                (a.index_keys, b.index_keys),
                (a.index_position_ids, b.index_position_ids),
            ):
                assert mx.array_equal(x, y).item()


def test_ragged_rollback_moves_no_bank_bytes(monkeypatch, rolled):
    pair = _Pair(monkeypatch, prefixes=(30, 44))
    pair.step()
    pair.step(length=3)
    before = len(rolled)
    _served_rollback([3, 1], 3)(pair.fast)
    # The stock path rolls K, V, raw index keys and positions over the whole
    # padded width here; the deferred path records a tail instead.
    assert rolled[before:] == []
    assert pair.fast.ragged_tails() == [0, 2]
    _stock_rollback([3, 1], 3)(pair.reference)
    assert sum(rolled[before:]) > 0


def test_deferred_rollbacks_match_the_stock_roll_through_a_running_batch(
    monkeypatch, rolled
):
    rng = random.Random(3)
    pair = _Pair(monkeypatch, prefixes=(24, 37, 15), rolled=rolled)
    for _ in range(2):
        pair.step()
    cycles = deferred_cycles = 0
    for _ in range(24):
        window = rng.choice((2, 3, 4))
        pair.step(length=window)
        retained = [rng.randint(1, window) for _ in range(3)]
        pair.rollback(retained, window)
        if len(set(retained)) > 1:
            cycles += 1
            deferred_cycles += not pair.moved[-1]
        tails = pair.fast.ragged_tails()
        # Columns every row dropped come off the width; tails stay bounded.
        assert tails is None or (min(tails) == 0 and max(tails) <= deferred._MAX_TAIL)
        pair.step()
    assert cycles and deferred_cycles > cycles // 2
    # Decode and verify steps never realign: the gathered arm reads tails.
    assert not any(pair.step_moved)
    pair.assert_same_rows()


def test_rollback_right_after_a_merge_keeps_the_exact_width_bank(monkeypatch):
    # A merged batch holds an exact-width indexer bank (no spare capacity).
    pair = _Pair(monkeypatch, prefixes=(24, 37))
    assert not pair.fast._index_capacity_managed
    for retained in ([1, 2], [2, 1]):
        pair.rollback(retained, 2)
    # Both rows dropped a column: the width shrank and the tails cancelled.
    assert pair.fast.ragged_tails() is None
    assert pair.fast.index_keys.shape[1] == pair.fast.index_offset == pair.fast._idx
    pair.step()
    pair.step(length=3)
    pair.assert_same_rows()


def test_tails_survive_filter_extend_trim_and_state(monkeypatch):
    pair = _Pair(monkeypatch, prefixes=(24, 37, 15))
    pair.step()
    pair.step(length=3)
    pair.rollback([1, 3, 2], 3)
    assert pair.fast.ragged_tails() == [2, 0, 1]
    pair.step()
    # A plain trim keeps the tails; the next steps still match.
    pair.fast.trim(1)
    pair.reference.trim(1)
    pair.step()
    pair.step(length=2)
    pair.rollback([2, 1, 1], 2)
    # A filter realigns first, then drops the row.
    for cache in (pair.fast, pair.reference):
        cache.filter(mx.array([2, 0]))
    assert pair.fast.ragged_tails() is None
    pair.step()
    pair.step(length=3)
    pair.rollback([1, 3], 3)
    assert pair.fast.ragged_tails() == [2, 0]
    # A join realigns both sides.
    joiner = _Pair(monkeypatch, prefixes=(29,), seed=3)
    joiner.step(length=2)
    joiner.rollback([1], 2)
    pair.fast.extend(joiner.fast)
    pair.reference.extend(joiner.reference)
    assert pair.fast.ragged_tails() is None
    pair.step()
    pair.step(length=2)
    pair.rollback([1, 2, 2], 2)
    assert pair.fast.ragged_tails() == [1, 0, 0]
    # Reading the state realigns: callers see every row end at the width.
    pair.fast.state
    assert pair.fast.ragged_tails() is None
    pair.step()
    pair.assert_same_rows()


def test_other_arms_realign_and_rebuild_the_mask(monkeypatch, rolled):
    pair = _Pair(monkeypatch, prefixes=(24, 37, 15), rolled=rolled)
    pair.step()
    pair.step(length=3)
    pair.rollback([1, 3, 2], 3)
    assert pair.fast.ragged_tails() is not None and not pair.moved[-1]
    # The dense masked path does not read tails: it realigns once, with the
    # mask built for the realigned layout, and matches the stock roll.
    pair.gathered = False
    pair.step()
    assert pair.fast.ragged_tails() is None and pair.moved[-1]
    pair.step(length=3)
    pair.rollback([3, 2, 1], 3)
    pair.step(length=2)
    pair.assert_same_rows()


def test_rows_below_the_crossover_realign(monkeypatch):
    # Every row stays below the sparse crossover: the gathered arm declines,
    # so the dense path realigns before attending.
    pair = _Pair(monkeypatch, prefixes=(5, 3))
    pair.step(length=2)
    pair.rollback([1, 2], 2)
    assert pair.fast.ragged_tails() == [1, 0]
    pair.step()
    assert pair.fast.ragged_tails() is None
    pair.assert_same_rows()


def test_tails_past_the_limit_realign_in_one_roll(monkeypatch, rolled):
    pair = _Pair(monkeypatch, prefixes=(24, 37), rolled=rolled)
    rolls = 0
    for _ in range(deferred._MAX_TAIL + 1):
        pair.step(length=2)
        pair.rollback([1, 2], 2)
        rolls += bool(pair.moved[-1])
    # One realignment covers every deferred rollback so far.
    assert rolls == 1 and pair.fast.ragged_tails() is None
    pair.step()
    pair.assert_same_rows()


def test_served_shape_matches_the_stock_roll(monkeypatch, rolled):
    """ratio 4 / top-k 512 as served: native selection and attend kernels."""

    pair = _Pair(
        monkeypatch,
        prefixes=(2100, 2600),
        seed=5,
        budget=2048,
        ratio=4,
        max_positions=8192,
        rolled=rolled,
    )
    pair.step()
    for retained in ([2, 4], [4, 1], [3, 3], [1, 2]):
        pair.step(length=4)
        pair.rollback(retained, 4)
        pair.step()
    assert not any(pair.moved)
    pair.assert_same_rows()


def _fold(pair, sizes):
    """The MTP head's ragged fold: each row appends ``sizes[r]`` tokens of a
    right-padded block. The reference runs it as the stock
    ``prepare(right_padding)`` + forward + ``finalize()``; the deferred side
    appends the padded block and rolls each row's padding back."""

    width = max(sizes)
    padding = [width - size for size in sizes]
    batch = len(sizes)
    x = mx.random.normal((batch, width, pair.config.hidden_size))
    before = len(pair.rolled)
    actual = pair.forward(pair.fast, x, width > 1)
    pair.fast.trim_right(padding)
    pair.moved.append(sum(pair.rolled[before:]))
    pair.reference.prepare(right_padding=padding)
    expected = pair.forward(pair.reference, x, width > 1)
    pair.reference.finalize()
    for row, size in enumerate(sizes):
        assert mx.array_equal(actual[row, :size], expected[row, :size]).item()
    assert pair.fast.offset.tolist() == pair.reference.offset.tolist()


def test_head_folds_move_no_bank_bytes_and_match_the_stock_roll(
    monkeypatch, rolled
):
    """The batched MTP head folds ragged accepted histories every cycle."""

    rng = random.Random(5)
    pair = _Pair(monkeypatch, prefixes=(24, 37, 15), rolled=rolled)
    pair.step()
    folds = 0
    for _ in range(16):
        sizes = [rng.randint(1, 4) for _ in range(3)]
        _fold(pair, sizes)
        folds += len(set(sizes)) > 1
        tails = pair.fast.ragged_tails()
        assert tails is None or max(tails) <= deferred._MAX_TAIL
        pair.step()
    assert folds and not any(pair.moved)
    pair.assert_same_rows()


def _model_batch(model, prefixes):
    from mlx_vlm.models.cache import ArraysCache

    rows = []
    for prefix in prefixes:
        cache = model.make_cache()
        model(mx.array([prefix], dtype=mx.int32), cache=cache)
        rows.append(cache)
    merged = []
    for layer in zip(*rows):
        if isinstance(layer[0], ArraysCache):
            merged.append(type(layer[0]).merge(list(layer)))
        else:
            merged.append(_language().BatchQSAKVCache.merge(list(layer)))
    return merged


@pytest.mark.parametrize("gathered", [True, False])
def test_model_rollback_cycles_match_the_stock_roll(monkeypatch, rolled, gathered):
    """Full model: batched verify, ragged rollback through the model's own
    rollback hook, then decode and verify again; the logits match the stock
    roll at every step."""

    from test_mlx_vlm_qwen4_exp_compat import _tiny_config

    language = _language()
    monkeypatch.setattr(language, "_GATHERED_BATCH_DISABLED", not gathered)
    config = _tiny_config("qwen_sparse_attention")
    config.text_config.ple_layer_ids = []
    mx.random.seed(0)
    model = language.LanguageModel(config.text_config, config)
    mx.eval(model.parameters())
    rng = random.Random(11)
    prefixes = [
        [rng.randrange(2, 64) for _ in range(n)] for n in (21, 14)
    ]
    fast = _model_batch(model, prefixes)
    reference = _model_batch(model, prefixes)
    def run(cache, tokens, **kwargs):
        out = model(mx.array(tokens, dtype=mx.int32), cache=cache, **kwargs)
        mx.eval(out.logits)
        return out

    def rollback(cache, out, accepted, window, deferred_side):
        if deferred_side:
            model.rollback_speculative_cache(cache, out.gdn_states, accepted, window)
            return
        # Without ``trim_right`` mlx-vlm takes prepare + finalize (the roll).
        trim_right = language.BatchQSAKVCache.trim_right
        del language.BatchQSAKVCache.trim_right
        try:
            model.rollback_speculative_cache(cache, out.gdn_states, accepted, window)
        finally:
            language.BatchQSAKVCache.trim_right = trim_right

    deferred_rollbacks = 0
    for accepted in ([2, 0], [0, 1], [1, 2], [2, 2], [0, 2]):
        tokens = [[rng.randrange(2, 64) for _ in range(3)] for _ in range(2)]
        outs = [run(cache, tokens, return_hidden=True) for cache in (fast, reference)]
        assert mx.array_equal(outs[0].logits, outs[1].logits).item()
        before = len(rolled)
        rollback(fast, outs[0], accepted, 3, True)
        if len(set(accepted)) > 1 and not rolled[before:]:
            deferred_rollbacks += 1
        rollback(reference, outs[1], accepted, 3, False)
        step = [[rng.randrange(2, 64)] for _ in range(2)]
        a, b = run(fast, step), run(reference, step)
        assert mx.array_equal(a.logits, b.logits).item()
    if gathered:
        assert deferred_rollbacks == 4
