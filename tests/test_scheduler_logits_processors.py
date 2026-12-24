# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the logits_processors row contract (#934, #1823).

mlx-lm normalises every inserted row to a tuple (#1826) and reindexes rows on
``GenerationBatch.filter`` unconditionally (#1772), so empty and None slots no
longer crash ``GenerationBatch._step``. oMLX still pins:

1. **Caller-side**: the insert call site passes a per-row list, which the uid
   registry records as the row the request must run.
2. **Row realignment**: ``_patched_generation_batch_step`` rebuilds sampler
   and processor rows from the registry before the grammar-accept loop and
   the original step read them by position.
3. **Pattern matcher**: ``CACHE_CORRUPTION_PATTERNS`` includes
   ``"'NoneType' object is not iterable"`` so the scheduler recovers
   gracefully if a None slot ever sneaks through.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.generate import GenerationBatch, StopSequences

import omlx.scheduler as scheduler
from omlx.api.thinking import ThinkingBudgetProcessor
from omlx.exceptions import CACHE_CORRUPTION_PATTERNS, is_cache_corruption_error
from omlx.request import SamplingParams


class TestLogitsProcessorsCallShape:
    """Pin the caller-side contract: per-row list, never None."""

    def test_scheduler_source_uses_list_wrapper(self):
        """The insert call site must wrap logits_processors as a list.

        Source-level assertion; cheaper than spinning up a real engine.
        Catches accidental regressions where someone changes the
        ``per_row_lps = list(logits_processors) if logits_processors else []``
        line back to a raw passthrough.
        """
        from pathlib import Path

        scheduler_src = (
            Path(__file__).resolve().parents[1] / "omlx" / "scheduler.py"
        ).read_text()
        # The variable name and the wrapping pattern.
        assert (
            "per_row_lps = list(logits_processors) if logits_processors else []"
            in scheduler_src
        ), (
            "scheduler.py must wrap per-request logits_processors as a "
            "list before passing to BatchGenerator.insert. See #934."
        )
        assert "logits_processors=[per_row_lps]" in scheduler_src, (
            "scheduler.py must pass logits_processors=[per_row_lps] "
            "(per-row list, never None) to BatchGenerator.insert. See #934."
        )


class _RecordingMatcher:
    """xgrammar.GrammarMatcher stand-in with an explicit allow-set."""

    def __init__(self, allowed=None):
        self.allowed = allowed
        self.accepted = []

    def accept_token(self, token_id):
        if self.allowed is not None and token_id not in self.allowed:
            return False
        self.accepted.append(token_id)
        return True

    def rollback(self, count):
        del self.accepted[len(self.accepted) - count :]

    def is_terminated(self):
        return False


def _bare_grammar_processor(*, pending, allowed=None, vocab_size=64):
    """Build a GrammarConstraintProcessor via __new__, without xgrammar.

    ``__init__`` is the only part of the class that imports xgrammar, and CI
    does not install it (``.github/workflows/ci.yml`` installs ``.[mcp]``
    only), so the row-advance tests fill the instance state directly.
    """
    import numpy as np

    from omlx.api.grammar import GrammarConstraintProcessor

    proc = GrammarConstraintProcessor.__new__(GrammarConstraintProcessor)
    proc._matcher = _RecordingMatcher(allowed)
    proc._vocab_size = vocab_size
    proc._bitmask = np.full((1, (vocab_size + 31) // 32), -1, dtype=np.int32)
    proc._terminated = False
    proc._pending = pending
    proc._base = None
    proc._committed = 0
    proc._speculative = []
    return proc


class DfaMatcher:
    stop_token_ids = (0,)

    def __init__(self, transitions, terminal=()):
        self._transitions = transitions
        self._terminal = terminal
        self._path = [0]

    def accept_token(self, token_id):
        state = self._transitions.get(self._path[-1], {}).get(token_id)
        if state is None:
            return False
        self._path.append(state)
        return True

    def rollback(self, count):
        if count >= len(self._path):
            raise ValueError("rollback beyond the accepted tokens")
        del self._path[len(self._path) - count :]

    def is_terminated(self):
        return self._path[-1] in self._terminal

    def is_completed(self):
        return 0 in self._transitions.get(self._path[-1], {})

    def fill_next_token_bitmask(self, bitmask):
        words = bitmask.view(np.uint32)
        words[:] = 0
        for token_id in self._transitions.get(self._path[-1], {}):
            words[0, token_id // 32] |= np.uint32(1 << token_id % 32)


def _apply_bitmask(bitmask, logits, vocab_size):
    words = np.array(bitmask).view(np.uint32)[0]
    allowed = ((words[:, None] >> np.arange(32, dtype=np.uint32)) & 1).reshape(-1)
    return mx.where(mx.array(allowed[:vocab_size] == 1), logits, -mx.inf)


def dfa_processor(transitions, terminal=(), vocab_size=64):
    proc = _bare_grammar_processor(pending=False, vocab_size=vocab_size)
    proc._matcher = DfaMatcher(transitions, terminal)
    proc._apply_mask = _apply_bitmask
    return proc


def forced_dfa(tokens):
    return {i: {token: i + 1} for i, token in enumerate(tokens)}


def branchy_dfa(length=12):
    transitions = {0: {3: ("p", 1)}}
    for i in range(1, length - 1):
        transitions[("p", i)] = {3 + i: ("p", i + 1), 4 + i: ("f", i + 1)}
        transitions[("f", i + 1)] = {62: ("p", i + 2)}
    transitions[("p", length - 1)] = {2 + length: ("p", length)}
    return transitions


class Unreadable:
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, key):
        raise AssertionError("token history was read")


def _grammar_batch(logits_processors, next_tokens):
    """Minimal GenerationBatch stand-in for the row-advance chokepoint."""
    from types import SimpleNamespace

    return SimpleNamespace(
        model=object(),
        uids=list(range(len(logits_processors))),
        logits_processors=logits_processors,
        _token_context=[
            SimpleNamespace(tokens=mx.array([], dtype=mx.int32))
            for _ in logits_processors
        ],
        _next_tokens=next_tokens,
    )


class TestGrammarRowAdvance:
    """Pin the accept point: top of the next step, once per sampled token.

    Grammar rows used to be advanced immediately after the wrapped step
    dispatched the sampled tokens, which forced ``mx.eval`` on them before
    any of the host work that follows a step could overlap with the GPU.
    ``_omlx_advance_grammar_rows`` moves the read to the top of the next
    step, where the ids are needed anyway; these tests pin the placement and
    the ``pending`` bookkeeping that makes it exact.
    """

    def test_sampled_token_is_accepted_at_the_next_step(self):
        import mlx.core as mx

        import omlx.scheduler as scheduler

        proc = _bare_grammar_processor(pending=True)
        batch = _grammar_batch([[proc]], mx.array([7], dtype=mx.uint32))

        scheduler._omlx_advance_grammar_rows(batch)

        assert proc._matcher.accepted == [7]
        assert proc.pending is False

    def test_committed_history_is_not_read(self):
        proc = _bare_grammar_processor(pending=True)
        batch = _grammar_batch([[proc]], mx.array([7], dtype=mx.uint32))
        batch._token_context[0].tokens = Unreadable(4)
        proc.sync(Unreadable(4))

        for expected in ([7], [7, 7]):
            batch._token_context[0].tokens = Unreadable(4 + len(expected) - 1)
            scheduler._omlx_advance_grammar_rows(batch)
            proc._pending = True
            assert proc._matcher.accepted == expected

    def test_matcher_ahead_of_the_committed_history_is_rewound(self):
        proc = _bare_grammar_processor(pending=True)
        proc.sync(mx.array([1, 2], dtype=mx.int32))
        proc.sync(mx.array([1, 2, 5, 6], dtype=mx.int32))
        assert proc._matcher.accepted == [5, 6]

        batch = _grammar_batch([[proc]], mx.array([7], dtype=mx.uint32))
        batch._token_context[0].tokens = mx.array([1, 2, 5], dtype=mx.int32)
        scheduler._omlx_advance_grammar_rows(batch)

        assert proc._matcher.accepted == [5, 7]

    def test_verify_rows_are_masked_from_their_own_prefix(self):
        proc = dfa_processor({0: {10: 1}, 1: {11: 2, 12: 3}, 2: {13: 4}, 3: {14: 4}})
        logits = mx.zeros((64,))

        def allowed(prefix):
            row = np.array(proc(mx.array(prefix), logits))
            return {i for i in range(64) if row[i] != -np.inf}

        assert allowed([7]) == {10}
        assert allowed([7, 10]) == {11, 12}
        assert allowed([7, 10, 11]) == {13}
        assert allowed([7, 10, 12]) == {14}
        assert allowed([7, 10]) == {11, 12}

    def test_committed_stop_token_ends_history_reads(self):
        proc = dfa_processor({0: {10: 1}, 1: {0: 2}}, terminal=(2,))
        proc.sync(mx.array([7], dtype=mx.int32))
        proc.accept_token(10)
        proc.accept_token(0)
        assert proc._terminated

        logits = mx.zeros((64,))
        assert proc(Unreadable(9), logits) is logits
        proc.sync(Unreadable(12))

    def test_matcher_stops_at_a_token_the_grammar_rejects(self):
        proc = dfa_processor({0: {10: 1}, 1: {11: 2}, 2: {12: 3}})
        logits = mx.zeros((64,))

        def allowed(prefix):
            row = np.array(proc(mx.array(prefix), logits))
            return {i for i in range(64) if row[i] != -np.inf}

        allowed([7])
        assert allowed([7, 10, 99, 11]) == {11}
        assert allowed([7, 10, 11]) == {12}

    def test_speculative_stop_token_is_rolled_back(self):
        proc = dfa_processor({0: {10: 1}, 1: {0: 2, 11: 3}}, terminal=(2,))
        logits = mx.zeros((64,))

        def allowed(prefix):
            row = np.array(proc(mx.array(prefix), logits))
            return {i for i in range(64) if row[i] != -np.inf}

        assert allowed([7]) == {10}
        assert allowed([7, 10]) == {0, 11}
        allowed([7, 10, 0])
        assert proc._terminated
        assert allowed([7, 10, 11]) == set()
        assert not proc._terminated

    def test_priming_step_does_not_accept_the_prompt_token(self):
        """``GenerationBatch.__init__`` steps once with the prompt's last
        token in ``_next_tokens``; nothing was sampled yet, so the matcher
        must not see it. The guard is the processor's own ``pending`` flag,
        which ``extend()`` carries along with the row."""
        import mlx.core as mx

        import omlx.scheduler as scheduler

        proc = _bare_grammar_processor(pending=False)
        batch = _grammar_batch([[proc]], mx.array([7], dtype=mx.uint32))

        scheduler._omlx_advance_grammar_rows(batch)

        assert proc._matcher.accepted == []

    def test_only_grammar_rows_are_read(self):
        """A row without a grammar processor must not be touched, and a
        batch with no pending grammar row must not force an eval at all."""
        import mlx.core as mx

        import omlx.scheduler as scheduler

        def identity_processor(token_context, logits):
            return logits

        proc = _bare_grammar_processor(pending=True)
        batch = _grammar_batch(
            [[identity_processor], [proc]], mx.array([3, 9], dtype=mx.uint32)
        )

        scheduler._omlx_advance_grammar_rows(batch)

        assert proc._matcher.accepted == [9]

    def test_none_next_tokens_is_skipped(self):
        """``filter([])`` leaves ``_next_tokens`` as None (mlx-lm)."""
        import omlx.scheduler as scheduler

        proc = _bare_grammar_processor(pending=True)
        batch = _grammar_batch([[proc]], None)

        scheduler._omlx_advance_grammar_rows(batch)

        assert proc._matcher.accepted == []

    def test_row_count_mismatch_is_skipped(self):
        """Same defensive criterion as the row realignment: a token array
        that disagrees with ``uids`` cannot be attributed to rows."""
        import mlx.core as mx

        import omlx.scheduler as scheduler

        proc = _bare_grammar_processor(pending=True)
        batch = _grammar_batch([[proc]], mx.array([1, 2], dtype=mx.uint32))

        scheduler._omlx_advance_grammar_rows(batch)

        assert proc._matcher.accepted == []

    def test_advance_runs_before_the_wrapped_step(self, monkeypatch):
        """The accept must happen while ``_next_tokens`` still holds the
        previous samples — the original step promotes them to the model
        input on its first line."""
        import mlx.core as mx

        import omlx.scheduler as scheduler

        order = []

        def fake_original_step(self):
            order.append("step")
            return "stepped"

        monkeypatch.setattr(
            scheduler, "_original_generation_batch_step", fake_original_step
        )

        proc = _bare_grammar_processor(pending=True)
        original_accept = proc.accept_token

        def recording_accept(token_id):
            order.append("accept")
            original_accept(token_id)

        proc.accept_token = recording_accept

        batch = _grammar_batch([[proc]], mx.array([5], dtype=mx.uint32))
        assert scheduler._patched_generation_batch_step(batch) == "stepped"

        assert order == ["accept", "step"]
        assert proc._matcher.accepted == [5]

    def test_scheduler_source_orders_advance_between_realign_and_step(self):
        """Source-level guard on the call order inside the patched step.

        The advance reads ``logits_processors[e]`` as the row state for
        ``uids[e]``, which only holds after the realignment; and it must run
        before the original step, which consumes ``_next_tokens``.
        """
        from pathlib import Path

        scheduler_src = (
            Path(__file__).resolve().parents[1] / "omlx" / "scheduler.py"
        ).read_text()
        realign = scheduler_src.index("    _omlx_realign_generation_batch_rows(self)")
        advance = scheduler_src.index("    _omlx_advance_grammar_rows(self)")
        step = scheduler_src.index("return _original_generation_batch_step(self)")
        assert realign < advance < step, (
            "_omlx_advance_grammar_rows must run after the row realignment "
            "(it indexes logits_processors by row) and before the wrapped "
            "step (which promotes _next_tokens to the model input)."
        )


class TestCorruptionPatternRecovery:
    """Pin the recovery contract: 'not iterable' is a known corruption."""

    def test_not_iterable_pattern_in_list(self):
        assert "'NoneType' object is not iterable" in CACHE_CORRUPTION_PATTERNS

    def test_not_iterable_typeerror_recognized(self):
        """Raising the exact error mlx-lm produces should match recovery."""
        err = TypeError("'NoneType' object is not iterable")
        assert is_cache_corruption_error(err) is True

    def test_not_iterable_with_traceback_text(self):
        """Match should work even when the message has extra context
        (e.g., when re-raised with formatting)."""
        err = TypeError("in GenerationBatch._step: 'NoneType' object is not iterable")
        assert is_cache_corruption_error(err) is True


class TestRowRealignment:
    """Pin the uid-registry realignment (#1823).

    Stale or offset row slots left by batch extend/filter/split shift every
    row after them, so a request silently runs another request's — or no —
    sampler and logits processors. The #1799 normalisation makes the step
    crash-safe but cannot restore alignment; the chokepoint must realign
    the positional lists from the per-uid registry."""

    def test_patched_step_realigns_offset_rows_from_registry(self, monkeypatch):
        """The #1823 probe scenario: three processor slots for two uids.

        A stale leading slot (left by a finished request) offsets every row:
        the constrained request's processors sit in a slot nothing reads,
        and its row runs an empty one. Red before the registry realignment
        (the wrapped step sees the offset rows: uid 2 runs no processors);
        green after (uid 2's row runs its own sampler and processors).
        """
        from collections import OrderedDict

        import omlx.scheduler as scheduler

        monkeypatch.setattr(scheduler, "_uid_row_registry", OrderedDict())

        captured = {}

        def fake_original_step(self):
            captured["logits_processors"] = list(self.logits_processors)
            captured["samplers"] = list(self.samplers)
            return "stepped"

        monkeypatch.setattr(
            scheduler, "_original_generation_batch_step", fake_original_step
        )

        def budget_processor(token_context, logits):
            return logits

        def grammar_processor(token_context, logits):
            return logits

        sampler_uid2 = object()

        class FakeModel:
            pass

        class FakeBatch:
            model = FakeModel()
            uids = [1, 2]
            # Stale leading slot from a finished request: 3 slots, 2 uids.
            logits_processors = [[], [], [budget_processor, grammar_processor]]
            samplers = [None, None, sampler_uid2]
            _next_tokens = None

        # What the insert sites record: uid 1 is a plain request, uid 2 is
        # the constrained one (grammar + thinking budget).
        scheduler._register_uid_rows(FakeBatch.model, [1], [None], [[]])
        scheduler._register_uid_rows(
            FakeBatch.model,
            [2],
            [sampler_uid2],
            [[budget_processor, grammar_processor]],
        )

        batch = FakeBatch()
        result = scheduler._patched_generation_batch_step(batch)

        assert result == "stepped"
        # uid 2's row must run ITS processors and sampler, not the offset ones.
        assert captured["logits_processors"][1] == [
            budget_processor,
            grammar_processor,
        ]
        assert captured["samplers"][1] is sampler_uid2
        # Alignment restored: exactly one slot per uid.
        assert len(batch.logits_processors) == len(batch.uids)
        assert len(batch.samplers) == len(batch.uids)

    def test_first_step_reads_the_scores_of_the_prefill_once(self, monkeypatch):
        def model(tokens):
            return "forward"

        monkeypatch.setattr(
            scheduler,
            "_original_generation_batch_step",
            lambda batch: batch.model(None),
        )
        batch = SimpleNamespace(
            model=model, uids=[7], logits_processors=[[]], samplers=[None]
        )
        batch._next_tokens = None
        scheduler._register_uid_rows(model, [7], [None], [[]], "scores")
        steps = [scheduler._patched_generation_batch_step(batch) for _ in range(2)]
        assert steps == ["scores", "forward"]

    def test_registry_is_bounded(self):
        """A missed cleanup must never grow the registry unbounded."""
        from collections import OrderedDict

        import omlx.scheduler as scheduler

        registry = OrderedDict()
        original = scheduler._uid_row_registry
        scheduler._uid_row_registry = registry
        model = object()
        try:
            for uid in range(scheduler._UID_ROW_REGISTRY_MAX + 100):
                scheduler._register_uid_rows(model, [uid], [None], [[]])
            assert len(registry) == scheduler._UID_ROW_REGISTRY_MAX
            # Oldest entries evicted first.
            assert (id(model), 0) not in registry
            assert (id(model), scheduler._UID_ROW_REGISTRY_MAX + 99) in registry
        finally:
            scheduler._uid_row_registry = original

    def test_scheduler_source_registers_rows_at_insert(self):
        """Source-level guard: both insert sites must record what each uid
        is supposed to run, or the chokepoint has nothing to realign from."""
        from pathlib import Path

        scheduler_src = (
            Path(__file__).resolve().parents[1] / "omlx" / "scheduler.py"
        ).read_text()
        assert scheduler_src.count("_register_uid_rows(self.model, uids") >= 2, (
            "every batch_generator.insert call site must register the "
            "per-uid sampler and logits processors; the step chokepoint "
            "realigns rows from that registry. See #1823."
        )

    def test_unregistered_uid_keeps_current_row_and_short_slots_pad(self, monkeypatch):
        """Realignment must not invent state: a uid missing from the registry
        keeps its current row, and missing trailing slots pad to empty
        instead of raising."""
        from collections import OrderedDict

        import omlx.scheduler as scheduler

        monkeypatch.setattr(scheduler, "_uid_row_registry", OrderedDict())

        captured = {}

        def fake_original_step(self):
            captured["logits_processors"] = list(self.logits_processors)
            captured["samplers"] = list(self.samplers)
            return "stepped"

        monkeypatch.setattr(
            scheduler, "_original_generation_batch_step", fake_original_step
        )

        def legacy_processor(token_context, legacy_logits):
            return legacy_logits

        class FakeModel:
            pass

        class FakeBatch:
            model = FakeModel()
            uids = [7, 8]
            # uid 7 is not registered but carries a live row: keep it.
            # uid 8 has no slot at all (shorter list): pad to [].
            logits_processors = [[legacy_processor]]
            samplers = [None]
            _next_tokens = None

        batch = FakeBatch()
        result = scheduler._patched_generation_batch_step(batch)

        assert result == "stepped"
        assert captured["logits_processors"][0] == [legacy_processor]
        assert captured["logits_processors"][1] == []
        assert len(batch.samplers) == len(batch.uids)

    def test_same_uid_on_two_models_does_not_cross_contaminate(self, monkeypatch):
        """mlx-lm numbers uids per BatchGenerator instance, so two engines
        serving concurrently produce colliding uid values. The registry must
        key by model so engine A's realignment never installs engine B's
        sampler and processors."""
        from collections import OrderedDict

        import omlx.scheduler as scheduler

        monkeypatch.setattr(scheduler, "_uid_row_registry", OrderedDict())

        captured = {}

        def fake_original_step(self):
            captured[id(self.model)] = list(self.logits_processors)
            return "stepped"

        monkeypatch.setattr(
            scheduler, "_original_generation_batch_step", fake_original_step
        )

        def qwen_processor(token_context, logits):
            return logits

        def gemma_processor(token_context, logits):
            return logits

        class FakeModel:
            pass

        model_a, model_b = FakeModel(), FakeModel()
        # SAME uid value on both engines, different processors.
        scheduler._register_uid_rows(model_a, [7], [None], [[qwen_processor]])
        scheduler._register_uid_rows(model_b, [7], [None], [[gemma_processor]])

        def make_batch(model):
            class FakeBatch:
                pass

            b = FakeBatch()
            b.model = model
            b.uids = [7]
            b.logits_processors = [[]]
            b.samplers = [None]
            b._next_tokens = None
            return b

        scheduler._patched_generation_batch_step(make_batch(model_a))
        scheduler._patched_generation_batch_step(make_batch(model_b))

        assert captured[id(model_a)][0] == [qwen_processor]
        assert captured[id(model_b)][0] == [gemma_processor]

    def test_unregister_drops_the_row(self):
        """Completion cleanup must release the row so heavy processors are
        not pinned until FIFO eviction."""
        from collections import OrderedDict

        import omlx.scheduler as scheduler

        registry = OrderedDict()
        original = scheduler._uid_row_registry
        scheduler._uid_row_registry = registry
        model = object()
        try:
            scheduler._register_uid_rows(model, [3], [None], [[object()]])
            assert (id(model), 3) in registry
            scheduler._unregister_uid_row(model, 3)
            assert (id(model), 3) not in registry
            # Unregistering twice (or an unknown uid) is a no-op.
            scheduler._unregister_uid_row(model, 3)
        finally:
            scheduler._uid_row_registry = original

    def test_realigned_rows_rebuilds_in_uid_order(self):
        """Direct unit coverage of the pure rebuild: offset slots are
        replaced by the registered rows and the drift flag is set."""
        from collections import OrderedDict

        import omlx.scheduler as scheduler

        registry = OrderedDict()
        original = scheduler._uid_row_registry
        scheduler._uid_row_registry = registry
        model = object()
        proc = object()
        sampler = object()
        try:
            scheduler._register_uid_rows(model, [1], [None], [[]])
            scheduler._register_uid_rows(model, [2], [sampler], [[proc]])
            # The #1823 probe shape: a stale leading slot, 3 slots for 2 uids.
            samplers, lps, drift = scheduler._realigned_rows(
                model, [1, 2], [None, None, sampler], [[], [], [proc]]
            )
            assert drift is True
            assert samplers == [None, sampler]
            assert lps == [[], [proc]]
        finally:
            scheduler._uid_row_registry = original

    def test_realigned_rows_steady_state_reports_no_drift(self):
        """Feeding the rebuilt lists back in (the post-realignment state)
        must report no drift: the identity fast path short-circuits."""
        from collections import OrderedDict

        import omlx.scheduler as scheduler

        registry = OrderedDict()
        original = scheduler._uid_row_registry
        scheduler._uid_row_registry = registry
        model = object()
        proc = object()
        try:
            scheduler._register_uid_rows(model, [1], [None], [[proc]])
            samplers, lps, drift = scheduler._realigned_rows(model, [1], [], [])
            assert drift is True  # short slots on the first pass
            samplers, lps, drift = scheduler._realigned_rows(model, [1], samplers, lps)
            assert drift is False
            assert lps == [[proc]]
        finally:
            scheduler._uid_row_registry = original

    def test_realigned_rows_reports_sampler_only_drift(self):
        """A corrected sampler-only mismatch is still row-state drift."""
        from collections import OrderedDict

        import omlx.scheduler as scheduler

        registry = OrderedDict()
        original = scheduler._uid_row_registry
        scheduler._uid_row_registry = registry
        model = object()
        expected_sampler = object()
        wrong_sampler = object()
        try:
            scheduler._register_uid_rows(model, [1], [expected_sampler], [[]])
            samplers, lps, drift = scheduler._realigned_rows(
                model, [1], [wrong_sampler], [[]]
            )
            assert drift is True
            assert samplers == [expected_sampler]
            assert lps == [[]]
        finally:
            scheduler._uid_row_registry = original

    def test_realign_hook_rebuilds_rows_for_non_step_callers(self, monkeypatch):
        """Native MTP calls GenerationBatch.next before _step, so the shared
        hook must realign rows independently of the patched step wrapper."""
        from collections import OrderedDict

        import omlx.scheduler as scheduler

        monkeypatch.setattr(scheduler, "_uid_row_registry", OrderedDict())

        model = object()
        expected_sampler = object()
        scheduler._register_uid_rows(model, [1], [expected_sampler], [[]])

        batch = type("FakeBatch", (), {})()
        batch.model = model
        batch.uids = [1]
        batch.logits_processors = [[], []]
        batch.samplers = [None, expected_sampler]

        scheduler._omlx_realign_generation_batch_rows(batch)

        assert batch.samplers == [expected_sampler]
        assert batch.logits_processors == [[]]

    def test_model_scoped_clear_drops_only_that_model(self):
        """Reset/recovery/shutdown release by model: every row of the reset
        engine goes, every row of the other engine stays."""
        from collections import OrderedDict

        import omlx.scheduler as scheduler

        registry = OrderedDict()
        original = scheduler._uid_row_registry
        scheduler._uid_row_registry = registry
        model_a, model_b = object(), object()
        try:
            scheduler._register_uid_rows(model_a, [0, 1], [None, None], [[], []])
            scheduler._register_uid_rows(model_b, [0], [None], [[]])
            scheduler._unregister_uid_rows_for_model(model_a)
            assert (id(model_a), 0) not in registry
            assert (id(model_a), 1) not in registry
            assert (id(model_b), 0) in registry
            # Clearing an unknown model is a no-op.
            scheduler._unregister_uid_rows_for_model(object())
            assert (id(model_b), 0) in registry
        finally:
            scheduler._uid_row_registry = original

    def test_offset_rows_pass_through_without_registry(self, monkeypatch):
        """The pre-fix behavior, pinned through the fallback path: with
        nothing registered, the chokepoint cannot restore alignment, so the
        #1823 probe shape (three slots for two uids) reaches the step with
        uid 2 running no processors. This is the exact silent failure the
        registry realignment corrects in
        ``test_patched_step_realigns_offset_rows_from_registry``."""
        from collections import OrderedDict

        import omlx.scheduler as scheduler

        monkeypatch.setattr(scheduler, "_uid_row_registry", OrderedDict())

        captured = {}

        def fake_original_step(self):
            captured["logits_processors"] = list(self.logits_processors)
            return "stepped"

        monkeypatch.setattr(
            scheduler, "_original_generation_batch_step", fake_original_step
        )

        def grammar_processor(token_context, logits):
            return logits

        class FakeModel:
            pass

        class FakeBatch:
            model = FakeModel()
            uids = [1, 2]
            # Stale leading slot: uid 2's processors sit in slot 2, which the
            # two-uid loop never reads.
            logits_processors = [[], [], [grammar_processor]]
            samplers = [None, None, object()]
            _next_tokens = None

        scheduler._patched_generation_batch_step(FakeBatch())

        # Without registry rows the constrained request silently decodes
        # unconstrained — the pre-#1824 behavior.
        assert captured["logits_processors"][1] == []

    def test_drift_warning_is_rate_limited(self, monkeypatch, caplog):
        """One drift correction per window logs at WARNING; the rest go to
        DEBUG so a pathological merge pattern cannot flood the logs."""
        import logging
        from collections import OrderedDict

        import omlx.scheduler as scheduler

        monkeypatch.setattr(scheduler, "_uid_row_registry", OrderedDict())
        monkeypatch.setattr(scheduler, "_uid_row_drift_last_warning", float("-inf"))
        monkeypatch.setattr(
            scheduler, "_original_generation_batch_step", lambda self: "stepped"
        )

        def make_misaligned_batch():
            class FakeModel:
                pass

            class FakeBatch:
                pass

            batch = FakeBatch()
            batch.model = FakeModel()
            batch.uids = [1]
            # One stale slot too many: drift on every call.
            batch.logits_processors = [[], []]
            batch.samplers = [None, None]
            batch._next_tokens = None
            return batch

        with caplog.at_level(logging.DEBUG, logger=scheduler.logger.name):
            scheduler._patched_generation_batch_step(make_misaligned_batch())
            scheduler._patched_generation_batch_step(make_misaligned_batch())

        realign_levels = [
            record.levelno
            for record in caplog.records
            if "Realigned generation-batch row state" in record.getMessage()
        ]
        assert realign_levels == [logging.WARNING, logging.DEBUG]

    def test_tuple_row_matching_registry_list_is_not_drift(self, monkeypatch, caplog):
        """mlx-lm stores each row as a tuple; the registry keeps a list."""
        import logging
        from collections import OrderedDict

        import omlx.scheduler as scheduler

        monkeypatch.setattr(scheduler, "_uid_row_registry", OrderedDict())
        monkeypatch.setattr(scheduler, "_uid_row_drift_last_warning", float("-inf"))
        monkeypatch.setattr(
            scheduler, "_original_generation_batch_step", lambda self: "stepped"
        )

        def penalty_processor(token_context, logits):
            return logits

        class FakeModel:
            pass

        class FakeBatch:
            pass

        sampler = object()
        batch = FakeBatch()
        batch.model = FakeModel()
        batch.uids = [1]
        batch.logits_processors = [(penalty_processor,)]
        batch.samplers = [sampler]
        batch._next_tokens = None
        scheduler._register_uid_rows(batch.model, [1], [sampler], [[penalty_processor]])

        with caplog.at_level(logging.DEBUG, logger=scheduler.logger.name):
            scheduler._patched_generation_batch_step(batch)

        assert not [
            record
            for record in caplog.records
            if "Realigned generation-batch row state" in record.getMessage()
        ]


class TestRegistryCleanupPaths:
    """Every path that retires a uid — or the whole generator — must release
    its registry rows. A finished, aborted, or failed request that stays
    registered pins its (possibly heavy, stateful) processors until the FIFO
    backstop, and entries surviving a generator reset or engine unload are
    exactly the residue an ``id(model)`` recycle could later match.

    Structural AST checks: cheaper than spinning up a Scheduler per path,
    and immune to formatting churn (unlike substring counting)."""

    PER_UID_RELEASE_PATHS = [
        "_drain_pending_async_removes",
        "_do_abort_request",
        "_cleanup_finished",
    ]
    MODEL_WIDE_RELEASE_PATHS = [
        "fail_all_requests",
        "_recover_from_cache_error",
        "_recover_from_generation_overflow_error",
        "reset",
        "shutdown",
    ]

    @staticmethod
    def _called_names(func_name: str) -> set:
        import ast
        from pathlib import Path

        source = (
            Path(__file__).resolve().parents[1] / "omlx" / "scheduler.py"
        ).read_text()
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == func_name
            ):
                return {
                    (
                        call.func.id
                        if isinstance(call.func, ast.Name)
                        else getattr(call.func, "attr", None)
                    )
                    for call in ast.walk(node)
                    if isinstance(call, ast.Call)
                }
        raise AssertionError(f"{func_name} not found in scheduler.py")

    @pytest.mark.parametrize("func_name", PER_UID_RELEASE_PATHS)
    def test_per_uid_paths_release_the_row(self, func_name):
        assert "_unregister_uid_row" in self._called_names(func_name), (
            f"{func_name} retires a uid from the batch but does not release "
            "its registry row; the processors stay pinned until the FIFO "
            "backstop. See #1823."
        )

    @pytest.mark.parametrize("func_name", MODEL_WIDE_RELEASE_PATHS)
    def test_model_wide_paths_release_every_row(self, func_name):
        assert "_unregister_uid_rows_for_model" in self._called_names(func_name), (
            f"{func_name} clears the uid maps (or retires the generator) "
            "wholesale but leaves the registry rows behind; release by model "
            "so nothing survives a reset, recovery, or shutdown. See #1823."
        )


def test_presence_penalty_covers_every_generated_token_but_not_the_prompt():
    prompt, output = [5, 6], [1, 1, 2] + [3] * 300
    built = scheduler.Scheduler(MagicMock(), MagicMock(), scheduler.SchedulerConfig())
    _, processors = built._build_sampler_and_processors(
        SamplingParams(presence_penalty=0.5), SimpleNamespace(prompt_token_ids=prompt)
    )

    def lowered(history):
        logits = mx.full((1, 8), 20.0, dtype=mx.bfloat16)
        for processor in processors:
            logits = processor(mx.array(history), logits)
        return (20.0 - logits.astype(mx.float32)).tolist()

    assert lowered(prompt) == [[0.0] * 8]
    assert lowered(prompt + output) == [[0.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]]


class _RowScriptCache:
    def __init__(self, row_ids: list[int]):
        self.row_ids = list(row_ids)

    def filter(self, keep: list[int]) -> None:
        self.row_ids = [self.row_ids[idx] for idx in keep]

    def extend(self, other: _RowScriptCache) -> None:
        self.row_ids.extend(other.row_ids)

    def extract(self, idx: int) -> _RowScriptCache:
        return _RowScriptCache([self.row_ids[idx]])


class _ScriptedLogitsModel:
    def __init__(
        self,
        scripts: dict[int, list[int]],
        *,
        default_token: int = 10,
        vocab_size: int = 32,
    ):
        self._scripts = {k: list(v) for k, v in scripts.items()}
        self._cursors = {k: 0 for k in scripts}
        self._default_token = default_token
        self._vocab_size = vocab_size

    def __call__(self, inputs: mx.array, cache=None) -> mx.array:
        row_ids = cache[0].row_ids if cache else list(range(inputs.shape[0]))
        rows = []
        for row_id in row_ids:
            seq = self._scripts.get(row_id, [])
            pos = self._cursors.get(row_id, 0)
            target = seq[pos] if pos < len(seq) else self._default_token
            self._cursors[row_id] = pos + 1
            row = np.zeros(self._vocab_size, dtype=np.float32)
            row[target] = 10.0
            rows.append(row)
        return mx.array(np.stack(rows)[:, None, :])


class _RecordingBudgetProcessor(ThinkingBudgetProcessor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gpu_calls = 0
        self.host_calls = 0

    def __call__(self, tokens, logits):
        if isinstance(tokens, mx.array):
            self.gpu_calls += 1
        else:
            self.host_calls += 1
        return super().__call__(tokens, logits)


def _greedy(logprobs: mx.array) -> mx.array:
    return mx.argmax(logprobs, axis=-1)


def _make_generation_batch(
    model,
    uids: list[int],
    prompts: list[list[int]],
    logits_processors: list[list],
    max_tokens: list[int],
) -> GenerationBatch:
    return GenerationBatch(
        model=model,
        uids=list(uids),
        inputs=mx.array([p[-1] for p in prompts], dtype=mx.uint32),
        prompt_cache=[_RowScriptCache(uids)],
        tokens=[list(p[:-1]) for p in prompts],
        samplers=[None] * len(uids),
        fallback_sampler=_greedy,
        logits_processors=logits_processors,
        stop_sequences=[StopSequences(None) for _ in uids],
        max_tokens=list(max_tokens),
    )


class TestInertThinkingBudgetDeferral:
    """Pin inert ThinkingBudgetProcessor deferral in GenerationBatch._step."""

    THINK_START_ID = 1
    THINK_END_ID = 2

    def test_inert_to_active_transition_enforces_budget_and_context_parity(self):
        model = _ScriptedLogitsModel({1: [10] * 12})
        proc = _RecordingBudgetProcessor(
            think_end_token_ids=[self.THINK_END_ID],
            budget=4,
            think_start_token_ids=[self.THINK_START_ID],
            start_in_thinking=True,
        )
        batch = _make_generation_batch(
            model,
            uids=[1],
            prompts=[[5, 6, 7, self.THINK_START_ID]],
            logits_processors=[[proc]],
            max_tokens=[12],
        )
        assert proc.gpu_calls == 0
        assert proc.host_calls == 1
        assert batch._token_context[0].tokens.tolist() == batch.tokens[0]

        emitted = []
        gpu_calls_per_step = []
        for _ in range(6):
            before = proc.gpu_calls
            resps = batch.next()
            emitted.append(resps[0].token)
            gpu_calls_per_step.append(proc.gpu_calls - before)
            assert batch._token_context[0].tokens.tolist() == batch.tokens[0]

        assert emitted == [10, 10, 10, self.THINK_END_ID, 10, 10]
        assert gpu_calls_per_step == [0, 0, 1, 1, 0, 0]
        assert proc._done

    def test_natural_close_and_reentry_track_host_tokens_without_gpu_reads(self):
        model = _ScriptedLogitsModel(
            {
                1: [
                    10,
                    self.THINK_END_ID,
                    11,
                    self.THINK_START_ID,
                    12,
                    13,
                    14,
                    15,
                    16,
                ]
            }
        )
        proc = _RecordingBudgetProcessor(
            think_end_token_ids=[self.THINK_END_ID],
            budget=4,
            think_start_token_ids=[self.THINK_START_ID],
            start_in_thinking=True,
        )
        batch = _make_generation_batch(
            model,
            uids=[1],
            prompts=[[5, 6, self.THINK_START_ID]],
            logits_processors=[[proc]],
            max_tokens=[12],
        )
        assert proc.gpu_calls == 0

        emitted = []
        gpu_calls_per_step = []
        for _ in range(9):
            before = proc.gpu_calls
            resps = batch.next()
            emitted.append(resps[0].token)
            gpu_calls_per_step.append(proc.gpu_calls - before)
            assert batch._token_context[0].tokens.tolist() == batch.tokens[0]

        assert emitted == [
            10,
            self.THINK_END_ID,
            11,
            self.THINK_START_ID,
            12,
            13,
            14,
            self.THINK_END_ID,
            16,
        ]
        assert gpu_calls_per_step == [0, 0, 0, 0, 0, 0, 1, 1, 0]
        assert proc._done

    def test_mixed_rows_filter_and_extend_preserve_alignment(self):
        model = _ScriptedLogitsModel({1: [10] * 10, 2: [11] * 10, 3: [12] * 10})
        other_calls = []

        def active_proc(tokens, logits):
            other_calls.append(len(tokens))
            return logits

        proc1 = _RecordingBudgetProcessor(
            think_end_token_ids=[self.THINK_END_ID],
            budget=10,
            think_start_token_ids=[self.THINK_START_ID],
        )
        proc2 = _RecordingBudgetProcessor(
            think_end_token_ids=[self.THINK_END_ID],
            budget=4,
            think_start_token_ids=[self.THINK_START_ID],
        )
        batch = _make_generation_batch(
            model,
            uids=[1, 2],
            prompts=[[5, 6, self.THINK_START_ID], [7, 8, 9, self.THINK_START_ID]],
            logits_processors=[[active_proc, proc1], [proc2]],
            max_tokens=[2, 8],
        )
        assert [c.tokens.tolist() for c in batch._token_context] == batch.tokens
        assert proc1.gpu_calls == 0
        assert proc2.gpu_calls == 0

        emitted: dict[int, list[int]] = {1: [], 2: [], 3: []}
        for r in batch.next():
            emitted[r.uid].append(r.token)
        assert [c.tokens.tolist() for c in batch._token_context] == batch.tokens

        proc3 = _RecordingBudgetProcessor(
            think_end_token_ids=[self.THINK_END_ID],
            budget=3,
            think_start_token_ids=[self.THINK_START_ID],
        )
        extra = _make_generation_batch(
            model,
            uids=[3],
            prompts=[[20, self.THINK_START_ID]],
            logits_processors=[[proc3]],
            max_tokens=[6],
        )
        batch.extend(extra)
        assert [c.tokens.tolist() for c in batch._token_context] == batch.tokens

        for r in batch.next():
            emitted[r.uid].append(r.token)
        assert sorted(batch.uids) == [2, 3]
        assert [c.tokens.tolist() for c in batch._token_context] == batch.tokens

        for _ in range(4):
            for r in batch.next():
                emitted[r.uid].append(r.token)
            assert [c.tokens.tolist() for c in batch._token_context] == batch.tokens

        assert emitted[1] == [10, 10]
        assert emitted[2] == [11, 11, 11, self.THINK_END_ID, 11, 11]
        assert emitted[3] == [12, 12, self.THINK_END_ID, 12, 12]
        assert other_calls == [3, 4, 5]
        assert proc1.gpu_calls == 0
        assert proc2._done
        assert proc3._done

    def test_first_sent_preappended_tokens_preserves_natural_close(self):
        model = _ScriptedLogitsModel({1: [10, self.THINK_END_ID, 11, 12, 13, 14]})
        proc = _RecordingBudgetProcessor(
            think_end_token_ids=[self.THINK_END_ID],
            budget=4,
            think_start_token_ids=[self.THINK_START_ID],
            start_in_thinking=True,
        )
        batch = _make_generation_batch(
            model,
            uids=[1],
            prompts=[[5, 6, 7, self.THINK_START_ID]],
            logits_processors=[[proc]],
            max_tokens=[12],
        )
        first_token = int(batch._next_tokens[0].item())
        batch.tokens[0].append(first_token)
        batch._num_tokens[0] += 1
        emitted = [first_token]

        pre_len = len(batch.tokens[0])
        batch._step()
        del batch.tokens[0][pre_len:]
        assert batch._token_context[0].tokens.tolist() == batch.tokens[0]

        for _ in range(4):
            resps = batch.next()
            emitted.append(resps[0].token)
            assert batch._token_context[0].tokens.tolist() == batch.tokens[0]

        assert emitted == [10, self.THINK_END_ID, 11, 12, 13]
        assert proc._done
        assert proc._thinking_tokens == 2
        assert proc.gpu_calls == 0

    def test_prefill_prompt_logits_first_step_defers_inert_processor(self):
        model = _ScriptedLogitsModel({1: [10] * 8})
        proc = _RecordingBudgetProcessor(
            think_end_token_ids=[self.THINK_END_ID],
            budget=4,
            think_start_token_ids=[self.THINK_START_ID],
            start_in_thinking=True,
        )
        first_row = np.zeros((1, 1, 32), dtype=np.float32)
        first_row[0, 0, 9] = 10.0
        scheduler._register_uid_rows(
            model, [1], [None], [[proc]], mx.array(first_row)
        )
        try:
            batch = _make_generation_batch(
                model,
                uids=[1],
                prompts=[[5, 6, 7, self.THINK_START_ID]],
                logits_processors=[[proc]],
                max_tokens=[8],
            )
            assert model._cursors[1] == 0
            assert proc.gpu_calls == 0
            assert proc.host_calls == 1
            emitted = [batch.next()[0].token for _ in range(5)]
            assert emitted == [9, 10, 10, self.THINK_END_ID, 10]
            assert proc._done
        finally:
            scheduler._unregister_uid_row(model, 1)

    def test_exception_in_original_step_restores_logits_processors(self, monkeypatch):
        proc = ThinkingBudgetProcessor(
            think_end_token_ids=[self.THINK_END_ID],
            budget=100,
            think_start_token_ids=[self.THINK_START_ID],
        )
        orig_model = object()
        orig_lps = [[proc]]

        class FakeBatch:
            model = orig_model
            uids = [1]
            logits_processors = orig_lps
            samplers = [None]
            _next_tokens = None

        def exploding_step(self):
            assert self.logits_processors == [[]]
            assert self.model() == "scores"
            raise RuntimeError("boom")

        monkeypatch.setattr(
            scheduler, "_original_generation_batch_step", exploding_step
        )
        scheduler._register_uid_rows(orig_model, [1], [None], [[proc]], "scores")
        try:
            batch = FakeBatch()
            with pytest.raises(RuntimeError, match="boom"):
                scheduler._patched_generation_batch_step(batch)

            assert batch.model is orig_model
            assert batch.logits_processors == [[proc]]
        finally:
            scheduler._unregister_uid_row(orig_model, 1)
