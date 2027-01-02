# SPDX-License-Identifier: Apache-2.0
"""Tests for ThinkingBudgetProcessor logits processor."""

from unittest.mock import MagicMock

import pytest
from tokenizers import decoders

# Lazy-import mlx.core — tests skip gracefully if unavailable.
try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

from omlx import server
from omlx.adapter.output_parser import OutputParserFactory, detect_output_parser
from omlx.api.openai_models import ChatCompletionRequest
from omlx.api.thinking import ThinkingBudgetProcessor
from omlx.model_settings import ModelSettings
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_logits(vocab_size: int = 100):
    """Create a dummy logits tensor [1, vocab_size]."""
    return mx.zeros((1, vocab_size))


def _make_tokens(*token_ids: int):
    """Create a tokens tensor from a list of token IDs."""
    return mx.array(list(token_ids))


# ---------------------------------------------------------------------------
# ThinkingBudgetProcessor unit tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_MLX, reason="mlx not available")
class TestThinkingBudgetProcessor:
    """Unit tests for the ThinkingBudgetProcessor."""

    THINK_END_ID = 42  # Dummy </think> token ID
    THINK_START_ID = 41  # Dummy <think> token ID

    NEWLINE_ID = 99  # Dummy \n token ID

    def _make_processor(self, budget: int = 5, end_ids=None, trailing_ids=None):
        return ThinkingBudgetProcessor(
            think_end_token_ids=end_ids or [self.THINK_END_ID],
            budget=budget,
            think_start_token_ids=[self.THINK_START_ID],
            trailing_token_ids=trailing_ids,
        )

    # --- Budget enforcement ---

    def test_forces_end_token_when_budget_exceeded(self):
        """After budget tokens, logits should force the end-think token."""
        proc = self._make_processor(budget=3)

        # First call (first_call flag skips state update)
        logits = proc(_make_tokens(10), _make_logits())
        assert not proc._forcing

        # Simulate token generation: each call = one decode step
        logits = proc(_make_tokens(10, 20), _make_logits())
        assert not proc._forcing

        logits = proc(_make_tokens(10, 20, 30), _make_logits())
        # Budget=3, third token should trigger forcing
        assert proc._forcing or proc._done

        # The forced logits should have -inf everywhere except target
        target_logit = logits[0, self.THINK_END_ID].item()
        other_logit = logits[0, 0].item()
        assert target_logit == 0.0
        assert other_logit == float("-inf")

    def test_repeated_history_preserves_budget_and_forced_sequence(self):
        proc = self._make_processor(budget=3, end_ids=[50, 51], trailing_ids=[99])
        history = [10]
        for token in [20, 30, 50, 51, 99, 25]:
            logits = proc(_make_tokens(*history), _make_logits())
            state = proc.snapshot_state()
            repeated = proc(_make_tokens(*history), _make_logits())
            assert proc.snapshot_state() == state
            assert mx.array_equal(repeated, logits)
            if token in [50, 51, 99]:
                assert logits[0, token].item() == 0.0
                assert logits[0, 0].item() == float("-inf")
            history.append(token)
        assert proc._done

    def test_done_after_forced_sequence(self):
        """After forcing the close sequence, processor should become a no-op."""
        proc = self._make_processor(budget=1)

        # Call 1 (first_call): budget=1, forcing starts → forces THINK_END_ID
        forced_logits = proc(_make_tokens(10), _make_logits())
        assert proc._forcing
        assert forced_logits[0, self.THINK_END_ID].item() == 0.0

        # Call 2: force_sequence has only [THINK_END_ID], so the processor is done.
        logits = proc(_make_tokens(10, self.THINK_END_ID), _make_logits())
        assert proc._done
        assert not proc._forcing
        assert mx.array_equal(logits, _make_logits())

    def test_trailing_tokens_forced_after_end(self):
        """Trailing tokens (e.g. \\n) should be forced after </think>."""
        trailing = [self.NEWLINE_ID]
        proc = self._make_processor(budget=1, trailing_ids=trailing)
        # _force_sequence = [THINK_END_ID, NEWLINE_ID]

        # Call 1: budget hit, forces THINK_END_ID
        logits0 = proc(_make_tokens(10), _make_logits())
        assert logits0[0, self.THINK_END_ID].item() == 0.0

        # Call 2: _force_idx advances to 1, forces NEWLINE_ID
        logits1 = proc(_make_tokens(10, self.THINK_END_ID), _make_logits())
        assert proc._forcing
        assert logits1[0, self.NEWLINE_ID].item() == 0.0

        # Call 3: _force_idx advances to 2 == len([42, 99]) → done
        logits2 = proc(_make_tokens(10, self.THINK_END_ID, self.NEWLINE_ID), _make_logits())
        assert proc._done
        assert mx.array_equal(logits2, _make_logits())

    def test_natural_end_before_budget(self):
        """If model produces </think> naturally, processor becomes no-op."""
        proc = self._make_processor(budget=100)

        # First call
        proc(_make_tokens(10), _make_logits())

        # Second call — model naturally produced </think>
        proc(_make_tokens(10, self.THINK_END_ID), _make_logits())
        assert proc._done

        # Subsequent call should be no-op
        original = _make_logits()
        result = proc(_make_tokens(10, self.THINK_END_ID, 50), original)
        assert mx.array_equal(result, original)

    def test_first_call_skips_state_update(self):
        """First call should not check tokens[-1] for state transitions."""
        proc = self._make_processor(budget=100)

        # Simulate prompt ending with </think> token (shouldn't happen but edge case)
        proc(_make_tokens(self.THINK_END_ID), _make_logits())

        # Should still be in thinking mode (first call skipped state update)
        assert proc._in_thinking
        assert not proc._done

    # --- Multi-token end sequence ---

    def test_multi_token_forcing(self):
        """Multi-token </think> should be forced one token at a time."""
        end_ids = [50, 51, 52]  # e.g. "</" + "think" + ">"
        proc = self._make_processor(budget=1, end_ids=end_ids)

        # Call 1 (first_call): budget hit, forcing starts at _force_idx=0 → token 50
        logits0 = proc(_make_tokens(10), _make_logits())
        assert proc._forcing
        assert logits0[0, 50].item() == 0.0

        # Call 2: _update_state advances _force_idx to 1 → forces token 51
        logits1 = proc(_make_tokens(10, 50), _make_logits())
        assert proc._forcing
        assert logits1[0, 51].item() == 0.0

        # Call 3: _force_idx advances to 2 → forces token 52
        logits2 = proc(_make_tokens(10, 50, 51), _make_logits())
        assert proc._forcing
        assert logits2[0, 52].item() == 0.0

        # Call 4: _force_idx advances to 3 == len(end_ids), then becomes done.
        logits3 = proc(_make_tokens(10, 50, 51, 52), _make_logits())
        assert proc._done
        assert not proc._forcing
        assert mx.array_equal(logits3, _make_logits())

    def test_waits_for_utf8_completion_before_forcing(self):
        """Budget exhaustion waits until the current token piece is UTF-8 complete."""
        pieces = {
            20: b"\xe2",
            21: b"\x82",
            22: b"\xac",
        }
        proc = ThinkingBudgetProcessor(
            think_end_token_ids=[self.THINK_END_ID],
            budget=2,
            think_start_token_ids=[self.THINK_START_ID],
            token_to_piece=lambda token_id: pieces.get(token_id, "x"),
        )

        proc(_make_tokens(10), _make_logits())
        logits = proc(_make_tokens(10, 20), _make_logits())
        assert proc._waiting_utf8
        assert not proc._forcing
        assert mx.array_equal(logits, _make_logits())

        logits = proc(_make_tokens(10, 20, 21), _make_logits())
        assert proc._waiting_utf8
        assert not proc._forcing
        assert mx.array_equal(logits, _make_logits())

        logits = proc(_make_tokens(10, 20, 21, 22), _make_logits())
        assert proc._forcing
        assert logits[0, self.THINK_END_ID].item() == 0.0

    def test_multi_token_natural_detection(self):
        """Sliding window should detect multi-token </think> naturally."""
        end_ids = [50, 51]
        proc = self._make_processor(budget=100, end_ids=end_ids)

        proc(_make_tokens(10), _make_logits())  # First call

        # Generate tokens that match the end sequence
        proc(_make_tokens(10, 50), _make_logits())
        assert not proc._done

        proc(_make_tokens(10, 50, 51), _make_logits())
        assert proc._done

    # --- Edge cases ---

    def test_zero_budget(self):
        """Budget=0 should force on the very first thinking token."""
        proc = self._make_processor(budget=0)

        # First call — budget is 0, so _thinking_tokens (0) >= budget (0)
        logits = proc(_make_tokens(10), _make_logits())
        assert proc._forcing
        assert logits[0, self.THINK_END_ID].item() == 0.0

    def test_large_budget_no_forcing(self):
        """With a very large budget, no forcing should happen."""
        proc = self._make_processor(budget=10000)

        # Use token IDs 100+ to avoid colliding with THINK_END_ID (42) or THINK_START_ID (41)
        for i in range(50):
            proc(_make_tokens(*range(100, 100 + i + 1)), _make_logits())

        assert not proc._forcing
        assert not proc._done
        assert proc._in_thinking

    # --- Speculative draft skipping ---

    @pytest.mark.parametrize("positions", [1, 2, 4])
    def test_inert_for_holds_until_the_budget_is_in_reach(self, positions):
        """When inert_for(n) is true, the next n calls return their logits
        unchanged; the first window that reaches the budget does force."""
        proc = self._make_processor(budget=6)
        history = [10]
        proc(_make_tokens(*history), _make_logits())
        forced_once = False
        for step in range(8):
            inert = proc.inert_for(positions)
            state = proc.snapshot_state()
            probe = list(history)
            changed = False
            for k in range(positions):
                probe.append(100 + 10 * step + k)
                logits = _make_logits()
                out = proc(_make_tokens(*probe), logits)
                changed = changed or not mx.array_equal(out, logits).item()
            proc.restore_state(state)
            if inert:
                assert not changed, f"step {step}: inert_for({positions}) but forced"
            forced_once = forced_once or changed
            if changed:
                break
            history.append(100 + step)
            proc(_make_tokens(*history), _make_logits())
        assert forced_once

    def test_inert_after_close_until_a_reentry_could_reach_the_budget(self):
        proc = self._make_processor(budget=3)
        proc(_make_tokens(10), _make_logits())
        proc(_make_tokens(10, self.THINK_END_ID), _make_logits())
        assert proc._done
        assert proc.inert_for(2)
        assert not proc.inert_for(3)
        history = [10, self.THINK_END_ID]
        for token in (self.THINK_START_ID, 50):  # re-entry, then one more
            history.append(token)
            logits = _make_logits()
            assert mx.array_equal(proc(_make_tokens(*history), logits), logits).item()

    def test_done_without_start_ids_skips_token_reads(self):
        class CountingArray:
            def __init__(self, vals):
                self._vals = list(vals)
                self.reads = 0

            def __len__(self):
                return len(self._vals)

            def __getitem__(self, idx):
                self.reads += 1
                return mx.array(self._vals[idx])

        proc = ThinkingBudgetProcessor(
            think_end_token_ids=[self.THINK_END_ID],
            budget=1,
            think_start_token_ids=None,
            start_in_thinking=True,
        )
        toks = CountingArray([5, 6, 7, 1])
        logits = _make_logits()
        forced = proc(toks, logits)
        assert forced[0, self.THINK_END_ID].item() == 0.0
        assert toks.reads == 0

        toks._vals.append(self.THINK_END_ID)
        out = proc(toks, logits)
        assert mx.array_equal(out, logits)
        assert proc._done
        assert proc.inert_for(1)
        reads_after_close = toks.reads

        toks._vals.append(10)
        out = proc(toks, logits)
        assert out is logits
        assert toks.reads == reads_after_close

        idle = ThinkingBudgetProcessor(
            think_end_token_ids=[self.THINK_END_ID],
            budget=1,
            think_start_token_ids=None,
            start_in_thinking=False,
        )
        idle_toks = CountingArray([5, 6, 7])
        assert idle.inert_for(1)
        assert idle(idle_toks, logits) is logits
        idle_toks._vals.append(10)
        assert idle(idle_toks, logits) is logits
        assert idle_toks.reads == 0


# ---------------------------------------------------------------------------
# ModelSettings serialization
# ---------------------------------------------------------------------------


class TestModelSettingsThinkingBudget:
    """Test thinking_budget fields in ModelSettings."""

    def test_to_dict_includes_thinking_budget(self):
        settings = ModelSettings(thinking_budget_enabled=True, thinking_budget_tokens=4096)
        d = settings.to_dict()
        assert d["thinking_budget_enabled"] is True
        assert d["thinking_budget_tokens"] == 4096

    def test_from_dict_with_thinking_budget(self):
        data = {"thinking_budget_enabled": True, "thinking_budget_tokens": 2048}
        settings = ModelSettings.from_dict(data)
        assert settings.thinking_budget_enabled is True
        assert settings.thinking_budget_tokens == 2048

    def test_defaults(self):
        settings = ModelSettings()
        assert settings.thinking_budget_enabled is False
        assert settings.thinking_budget_tokens is None

    def test_to_dict_excludes_none(self):
        settings = ModelSettings()
        d = settings.to_dict()
        assert "thinking_budget_tokens" not in d


class TestParserBackedThinkingBudgetWiring:
    """Scheduler wiring for parsers that own reasoning protocol markers."""

    def _make_scheduler(self, factory, encode_map):
        scheduler = MagicMock(spec=Scheduler)
        scheduler._output_parser_factory = factory
        scheduler._xtc_special_tokens = set()
        scheduler._model_suppress_tokens = set()
        scheduler._get_think_token_id = Scheduler._get_think_token_id.__get__(
            scheduler, Scheduler
        )
        scheduler._get_output_parser_thinking_end_text = (
            Scheduler._get_output_parser_thinking_end_text.__get__(scheduler, Scheduler)
        )
        scheduler._get_output_parser_thinking_start_text = (
            Scheduler._get_output_parser_thinking_start_text.__get__(
                scheduler, Scheduler
            )
        )
        scheduler._encode_thinking_marker = Scheduler._encode_thinking_marker.__get__(
            scheduler, Scheduler
        )
        scheduler._resolve_output_parser_thinking_trailing_ids = (
            Scheduler._resolve_output_parser_thinking_trailing_ids.__get__(
                scheduler, Scheduler
            )
        )
        scheduler._resolve_think_end_token_ids = (
            Scheduler._resolve_think_end_token_ids.__get__(scheduler, Scheduler)
        )
        scheduler._detect_think_prefix_start_ids = (
            Scheduler._detect_think_prefix_start_ids.__get__(scheduler, Scheduler)
        )
        scheduler._resolve_think_close_pattern = MagicMock(return_value=(None, None))
        scheduler._build_sampler_and_processors = (
            Scheduler._build_sampler_and_processors.__get__(scheduler, Scheduler)
        )

        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda text, add_special_tokens=False: encode_map[
            text
        ]
        scheduler.tokenizer = tokenizer
        return scheduler

    def _make_request(self):
        request = Request(
            request_id="parser-thinking-budget",
            prompt="test",
            sampling_params=SamplingParams(thinking_budget=512),
            prompt_token_ids=[1, 2, 3],
            num_prompt_tokens=3,
        )
        request.needs_think_prefix = False
        return request

    @pytest.mark.parametrize("kind", ["k2_horizon", "legacy"])
    def test_prompt_markers_bind_request_budget(self, kind):
        pairs = tuple(
            (f"<ifm|{mode}>", f"</ifm|{mode}>")
            for mode in ("think", "think_fast", "think_faster")
        )
        ids = {text: 10 + i for i, text in enumerate(sum(pairs, ()))}
        factory = OutputParserFactory(
            kind=kind,
            create_session=MagicMock(),
            thinking_start_text=pairs[0][0],
            thinking_end_text=pairs[0][1],
            thinking_marker_pairs=pairs if kind == "k2_horizon" else (),
        )
        scheduler = self._make_scheduler(factory, {k: [v] for k, v in ids.items()})
        scheduler.tokenizer.convert_tokens_to_ids.side_effect = ids.get
        scheduler.tokenizer.think_start_id = ids[pairs[0][0]]
        scheduler.tokenizer.think_end_id = ids[pairs[0][1]]
        if kind == "k2_horizon":
            scheduler._resolve_think_end_token_ids = MagicMock(
                side_effect=AssertionError
            )
        requests = []
        for start, end in pairs if kind == "k2_horizon" else pairs[:1]:
            request = self._make_request()
            request.prompt_token_ids = [1, ids[start], 2]
            request.sampling_params.thinking_budget = 1
            request.needs_think_prefix = Scheduler._detect_needs_think_prefix(
                scheduler, request
            )
            assert request.needs_think_prefix
            requests.append((request, ids[end]))
        for request, end in reversed(requests):
            _, processors = scheduler._build_sampler_and_processors(
                request.sampling_params, request
            )
            budget = next(
                p for p in processors if isinstance(p, ThinkingBudgetProcessor)
            )
            logits = budget(request.prompt_token_ids, mx.zeros((1, 32)))
            assert mx.argmax(logits).item() == end
            request.prompt_token_ids.append(end)
            assert not Scheduler._detect_needs_think_prefix(scheduler, request)
        request.prompt_token_ids = []
        assert not Scheduler._detect_needs_think_prefix(scheduler, request)

    def test_gemma4_uses_parser_thinking_close_marker(self):
        factory = OutputParserFactory(
            kind="gemma4",
            create_session=MagicMock(),
            thinking_end_text="<channel|>",
        )
        scheduler = self._make_scheduler(factory, {"<channel|>": [101]})
        request = self._make_request()

        _, processors = scheduler._build_sampler_and_processors(
            request.sampling_params, request
        )

        budget_processors = [
            p for p in processors if isinstance(p, ThinkingBudgetProcessor)
        ]
        assert len(budget_processors) == 1
        assert budget_processors[0]._think_end_ids == [101]

    def test_parser_marker_ignores_none_tokenizer_think_end(self):
        factory = OutputParserFactory(
            kind="gemma4",
            create_session=MagicMock(),
            thinking_end_text="<channel|>",
        )
        scheduler = self._make_scheduler(factory, {"<channel|>": [101]})
        scheduler._resolve_think_close_pattern = (
            Scheduler._resolve_think_close_pattern.__get__(scheduler, Scheduler)
        )
        scheduler.tokenizer.think_end = None
        scheduler._get_chat_template_text = MagicMock(return_value="no close marker")
        request = self._make_request()

        _, processors = scheduler._build_sampler_and_processors(
            request.sampling_params, request
        )

        budget_processors = [
            p for p in processors if isinstance(p, ThinkingBudgetProcessor)
        ]
        assert len(budget_processors) == 1
        assert budget_processors[0]._think_end_ids == [101]

    def test_budget_waits_for_the_rest_of_a_split_emoji(self):
        scheduler = self._make_scheduler(None, {})
        scheduler._get_chat_template_text = MagicMock(return_value="no close marker")
        scheduler.tokenizer.backend_tokenizer.decoder = decoders.ByteLevel()
        scheduler.tokenizer.convert_ids_to_tokens.side_effect = {
            20: "ðŁ",
            21: "¤",
            22: "Ķ",
        }.__getitem__
        request = self._make_request()
        request.sampling_params.thinking_budget = 2
        request.needs_think_prefix = True
        request.think_end_token_id = 69
        _, processors = scheduler._build_sampler_and_processors(
            request.sampling_params, request
        )
        proc = next(p for p in processors if isinstance(p, ThinkingBudgetProcessor))

        proc(_make_tokens(10), _make_logits())
        for history in ((10, 20), (10, 20, 21)):
            logits = proc(_make_tokens(*history), _make_logits())
            assert mx.array_equal(logits, _make_logits())

        logits = proc(_make_tokens(10, 20, 21, 22), _make_logits())
        assert mx.argmax(logits).item() == 69

    def test_parser_start_marker_reopens_budget_without_tokenizer_start_id(self):
        factory = OutputParserFactory(
            kind="inkling",
            create_session=MagicMock(),
            thinking_start_text="<|content_thinking|>",
            thinking_end_text="<|end_message|>",
        )
        scheduler = self._make_scheduler(
            factory, {"<|content_thinking|>": [201], "<|end_message|>": [200]}
        )
        scheduler.tokenizer.think_start_id = None
        request = self._make_request()
        request.sampling_params.thinking_budget = 0

        _, processors = scheduler._build_sampler_and_processors(
            request.sampling_params, request
        )
        budget = next(p for p in processors if isinstance(p, ThinkingBudgetProcessor))
        tokens = list(request.prompt_token_ids)
        zeros = mx.zeros((1, 256))

        assert mx.argmax(budget(tokens, zeros)).item() == 200
        tokens.append(200)
        assert mx.argmax(budget(tokens, zeros)).item() == 0
        tokens.append(201)
        assert mx.argmax(budget(tokens, zeros)).item() == 200

    @pytest.mark.parametrize(
        ("recipient", "forced"),
        [(19669, [False, False, False, True]), (76976, [False] * 4)],
    )
    def test_muse_budget_counts_only_the_reasoning_channel(self, recipient, forced):
        ids = {
            "=self<|message|>": [19669, 200023],
            "<|eom|>": [200007],
            "<|start|>assistant to=user<|message|>": [200022, 140680, 328, 76976],
        }
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda text, **kwargs: ids.get(text, [1])
        factory = detect_output_parser(
            "muse-glimmer", tokenizer, {"model_type": "muse_glimmer"}
        )
        scheduler = self._make_scheduler(factory, ids)
        scheduler.tokenizer.think_start_id = None
        request = self._make_request()
        request.sampling_params.thinking_budget = 2
        _, processors = scheduler._build_sampler_and_processors(
            request.sampling_params, request
        )
        budget = next(p for p in processors if isinstance(p, ThinkingBudgetProcessor))

        tokens = list(request.prompt_token_ids)
        zeros = mx.zeros((1, 200100))
        budget(tokens, zeros)
        closes = []
        for token in [328, recipient, 200023, 7]:
            tokens.append(token)
            closes.append(mx.argmax(budget(tokens, zeros)).item() == 200007)
        assert closes == forced

    def test_harmony_uses_parser_thinking_close_and_final_header(self):
        final_header = "<|start|>assistant<|channel|>final<|message|>"
        factory = OutputParserFactory(
            kind="harmony",
            create_session=MagicMock(),
            thinking_end_text="<|end|>",
            thinking_end_trailing_text=final_header,
        )
        scheduler = self._make_scheduler(
            factory,
            {
                "<|end|>": [200],
                final_header: [201, 202, 203, 204, 205],
            },
        )
        request = self._make_request()
        request.is_harmony_model = True

        _, processors = scheduler._build_sampler_and_processors(
            request.sampling_params, request
        )

        budget_processors = [
            p for p in processors if isinstance(p, ThinkingBudgetProcessor)
        ]
        assert len(budget_processors) == 1
        assert budget_processors[0]._think_end_ids == [200]
        assert budget_processors[0]._force_sequence == [200, 201, 202, 203, 204, 205]


# ---------------------------------------------------------------------------
# _resolve_thinking_budget (server.py helper)
# ---------------------------------------------------------------------------


class TestResolveThinkingBudget:
    """Test the _resolve_thinking_budget helper function."""

    def _import_resolve(self):
        from omlx.server import _resolve_thinking_budget
        return _resolve_thinking_budget

    def test_request_override_takes_priority(self):
        resolve = self._import_resolve()
        req = MagicMock(spec=[])
        req.thinking_budget = 1024
        result = resolve(req, None)
        assert result == 1024

    def test_anthropic_budget_tokens(self):
        resolve = self._import_resolve()
        req = MagicMock(spec=[])
        thinking = MagicMock(spec=[])
        thinking.budget_tokens = 2048
        req.thinking = thinking
        result = resolve(req, None)
        assert result == 2048

    def test_returns_none_when_disabled(self):
        resolve = self._import_resolve()
        req = MagicMock(spec=[])
        result = resolve(req, None)
        assert result is None


class TestCompletionsThinkingBudget:
    """The /v1/completions surface carries thinking_budget like chat."""

    def test_completion_request_accepts_thinking_budget(self):
        from omlx.api.openai_models import CompletionRequest

        req = CompletionRequest(model="m", prompt="<think>\n", thinking_budget=300)
        assert req.thinking_budget == 300

    def test_completion_request_thinking_budget_defaults_to_none(self):
        from omlx.api.openai_models import CompletionRequest

        req = CompletionRequest(model="m", prompt="p")
        assert req.thinking_budget is None

    @pytest.mark.parametrize(
        "fields",
        [
            {"reasoning_effort": "no_think"},
            {"chat_template_kwargs": {"reasoning_effort": "off"}},
        ],
    )
    def test_model_budget_does_not_undo_an_off_effort(self, monkeypatch, fields):
        settings = ModelSettings(
            thinking_budget_enabled=True, thinking_budget_tokens=512
        )
        monkeypatch.setattr(
            server, "get_model_settings_for_request", lambda _: settings
        )
        request = ChatCompletionRequest(
            model="m", messages=[{"role": "user", "content": "hi"}], **fields
        )

        merged, _ = server._merge_chat_template_kwargs(request, settings)

        assert merged["enable_thinking"] is False

    def test_resolve_thinking_budget_reads_completion_request(self):
        from omlx.api.openai_models import CompletionRequest
        from omlx.server import _resolve_thinking_budget

        req = CompletionRequest(model="m", prompt="p", thinking_budget=128)
        assert _resolve_thinking_budget(req, None) == 128

    @staticmethod
    def _engine_call_passes_budget(handler_name: str, engine_method: str) -> bool:
        """True when ``handler_name`` threads a ``thinking_budget`` resolved from
        ``_resolve_thinking_budget`` into ``<obj>.<engine_method>(...)``.

        Accepts both wirings: the inline ``thinking_budget=_resolve_thinking_budget(...)``
        keyword and the ``**gen_kwargs`` dict-unpack pattern the chat path uses
        (#1844), where the handler sets ``gen_kwargs["thinking_budget"]`` from the
        resolved value and unpacks the dict into the engine call.

        Structural AST check: immune to reformatting, wrappers, and comments,
        unlike substring counting."""
        import ast
        from pathlib import Path

        source = (
            Path(__file__).resolve().parents[1] / "omlx" / "server.py"
        ).read_text()

        def _is_resolve_call(value) -> bool:
            return (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and value.func.id == "_resolve_thinking_budget"
            )

        for node in ast.walk(ast.parse(source)):
            if not (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == handler_name
            ):
                continue

            # Locals bound directly to _resolve_thinking_budget(...), e.g.
            #     thinking_budget = _resolve_thinking_budget(request, request.model)
            resolved_locals = {
                t.id
                for n in ast.walk(node)
                if isinstance(n, ast.Assign) and _is_resolve_call(n.value)
                for t in n.targets
                if isinstance(t, ast.Name)
            }
            # Dicts that get a "thinking_budget" entry from the resolved value, e.g.
            #     gen_kwargs["thinking_budget"] = thinking_budget
            budget_dicts = set()
            for n in ast.walk(node):
                if not isinstance(n, ast.Assign):
                    continue
                for t in n.targets:
                    if (
                        isinstance(t, ast.Subscript)
                        and isinstance(t.value, ast.Name)
                        and isinstance(t.slice, ast.Constant)
                        and t.slice.value == "thinking_budget"
                        and (
                            _is_resolve_call(n.value)
                            or (
                                isinstance(n.value, ast.Name)
                                and n.value.id in resolved_locals
                            )
                        )
                    ):
                        budget_dicts.add(t.value.id)

            for call in ast.walk(node):
                if not isinstance(call, ast.Call):
                    continue
                func = call.func
                if not (isinstance(func, ast.Attribute) and func.attr == engine_method):
                    continue
                for keyword in call.keywords:
                    # inline: engine.generate(..., thinking_budget=_resolve_thinking_budget(...))
                    if keyword.arg == "thinking_budget" and _is_resolve_call(keyword.value):
                        return True
                    # dict-unpack: engine.generate(..., **gen_kwargs)
                    if (
                        keyword.arg is None
                        and isinstance(keyword.value, ast.Name)
                        and keyword.value.id in budget_dicts
                    ):
                        return True
                return False
            return False
        raise AssertionError(f"{handler_name} not found in server.py")

    def test_non_streaming_completion_path_resolves_the_budget(self):
        """The field alone is useless if the handler stops threading it to
        the engine — which was the original bug. See #1825."""
        assert self._engine_call_passes_budget("create_completion", "generate"), (
            "/v1/completions (non-streaming) must pass "
            "thinking_budget=_resolve_thinking_budget(...) to engine.generate; "
            "dropping it silently disables the budget again. See #1825."
        )

    def test_streaming_completion_path_resolves_the_budget(self):
        assert self._engine_call_passes_budget("stream_completion", "stream_generate"), (
            "/v1/completions (streaming) must pass "
            "thinking_budget=_resolve_thinking_budget(...) to "
            "engine.stream_generate; dropping it silently disables the "
            "budget again. See #1825."
        )

    def test_negative_thinking_budget_is_rejected_on_completions(self):
        """A negative budget has no semantics anywhere in the enforcement
        chain; reject it at the API boundary instead of accepting it
        silently."""
        import pytest
        from pydantic import ValidationError

        from omlx.api.openai_models import CompletionRequest

        with pytest.raises(ValidationError):
            CompletionRequest(model="m", prompt="p", thinking_budget=-1)

    def test_negative_thinking_budget_is_rejected_on_chat(self):
        import pytest
        from pydantic import ValidationError

        from omlx.api.openai_models import ChatCompletionRequest

        with pytest.raises(ValidationError):
            ChatCompletionRequest(
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                thinking_budget=-1,
            )

    def test_zero_thinking_budget_is_accepted(self):
        """Zero is meaningful (thinking off), keep it valid."""
        from omlx.api.openai_models import CompletionRequest

        req = CompletionRequest(model="m", prompt="p", thinking_budget=0)
        assert req.thinking_budget == 0


class TestCompletionsStreamThinkPrefixParity:
    def test_synthetic_prefix_is_stripped(self):
        from omlx.server import _strip_synthetic_think_prefix

        assert (
            _strip_synthetic_think_prefix("<think></think>\n\nHi", "<think>")
            == "</think>\n\nHi"
        )

    def test_chunk_without_prefix_is_untouched(self):
        from omlx.server import _strip_synthetic_think_prefix

        assert _strip_synthetic_think_prefix("Hello", "<think>") == "Hello"

    def test_model_newline_after_opener_is_kept(self):
        from omlx.server import _strip_synthetic_think_prefix

        assert _strip_synthetic_think_prefix("<think>\ndata", "<think>") == "\ndata"

    def test_prompt_detection_uses_tokenizer_over_text_suffix(self):
        """A textual ``<think>`` suffix is not enough: completions should only
        strip when the engine would actually add the synthetic opener."""
        from omlx.api.thinking import prompt_opens_thinking

        class Tokenizer:
            think_start = "<think>"
            think_start_id = 41
            think_end_id = 42

            def encode(self, prompt, add_special_tokens=False):
                return [10, 11, 12]

        opens, tag = prompt_opens_thinking(Tokenizer(), "literal <think>\n")

        assert (opens, tag) == (False, "<think>")

    def test_prompt_detection_handles_tokenized_template_suffix(self):
        """Mirror Scheduler._detect_needs_think_prefix: a prompt can need the
        synthetic opener when the think-start token is in the final token tail,
        even if the raw text does not literally end with the tag string."""
        from omlx.api.thinking import prompt_opens_thinking

        class Tokenizer:
            think_start = "<think>"
            think_start_id = 41
            think_end_id = 42

            def encode(self, prompt, add_special_tokens=False):
                return [100, 41, 99]

        opens, tag = prompt_opens_thinking(Tokenizer(), "templated suffix")

        assert (opens, tag) == (True, "<think>")

    def test_prompt_detection_reuses_precomputed_prompt_ids(self):
        """The streaming presentation guard should use the same prompt ids as
        context validation instead of re-encoding with different tokenizer
        options."""
        from omlx.api.thinking import prompt_opens_thinking

        class Tokenizer:
            think_start = "<think>"
            think_start_id = 41
            think_end_id = 42

            def encode(self, prompt, add_special_tokens=False):
                raise AssertionError("prompt ids should already be available")

        opens, tag = prompt_opens_thinking(
            Tokenizer(), "templated suffix", prompt_token_ids=[100, 41, 99]
        )

        assert (opens, tag) == (True, "<think>")

    def test_prompt_detection_rejects_disabled_thinking_pattern(self):
        from omlx.api.thinking import prompt_opens_thinking

        class Tokenizer:
            think_start = "<think>"
            think_start_id = 41
            think_end_id = 42

            def encode(self, prompt, add_special_tokens=False):
                return [41, 42]

        opens, tag = prompt_opens_thinking(Tokenizer(), "<think></think>")

        assert (opens, tag) == (False, "<think>")

    def test_prompt_detection_rejects_multi_token_disabled_thinking_pattern(self):
        """Mirror the scheduler's encode(think_end) fallback: when the close
        marker is multi-token, seeing its first token after <think> still means
        the prompt disabled thinking."""
        from omlx.api.thinking import prompt_opens_thinking

        class Tokenizer:
            think_start = "<think>"
            think_start_id = 41
            think_end = "</think>"
            unk_token_id = 0

            def convert_tokens_to_ids(self, token):
                return self.unk_token_id

            def encode(self, prompt, add_special_tokens=False):
                if prompt == self.think_end:
                    return [42, 43]
                return [41, 42]

        opens, tag = prompt_opens_thinking(Tokenizer(), "<think></think>")

        assert (opens, tag) == (False, "<think>")

    def test_prompt_detection_rejects_text_suffix_when_think_id_is_unavailable(self):
        """If a tokenizer is present but cannot resolve the think-start id,
        mirror the scheduler and do not assume a synthetic opener exists."""
        from omlx.api.thinking import prompt_opens_thinking

        class Tokenizer:
            think_start = "<think>"
            unk_token_id = 0

            def convert_tokens_to_ids(self, token):
                return self.unk_token_id

            def encode(self, prompt, add_special_tokens=False):
                return [10, 11, 12]

        opens, tag = prompt_opens_thinking(Tokenizer(), "literal <think>\n")

        assert (opens, tag) == (False, "<think>")

    def test_prompt_detection_keeps_text_fallback_without_tokenizer(self):
        from omlx.api.thinking import prompt_opens_thinking

        assert prompt_opens_thinking(None, "literal <think>\n") == (True, "<think>")

    def test_stream_completion_wires_the_strip(self):
        """Structural guard: the streaming handler must call the strip
        helper, or the prefix leaks back on the first chunk."""
        import ast
        from pathlib import Path

        source = (
            Path(__file__).resolve().parents[1] / "omlx" / "server.py"
        ).read_text()
        for node in ast.walk(ast.parse(source)):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == "stream_completion"
            ):
                called = {
                    call.func.id
                    for call in ast.walk(node)
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                }
                assert "prompt_opens_thinking" in called, (
                    "stream_completion must use the tokenizer-backed prompt "
                    "detector so it only strips when the engine would add the "
                    "synthetic opener."
                )
                prompt_detector_calls = [
                    call
                    for call in ast.walk(node)
                    if (
                        isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Name)
                        and call.func.id == "prompt_opens_thinking"
                    )
                ]
                assert any(
                    keyword.arg == "prompt_token_ids"
                    for call in prompt_detector_calls
                    for keyword in call.keywords
                ), (
                    "stream_completion must pass the validation prompt ids "
                    "into prompt_opens_thinking so both paths use the same "
                    "tokenizer defaults."
                )
                assert "_strip_synthetic_think_prefix" in called, (
                    "stream_completion must strip the synthetic think opener "
                    "from the first chunk when the prompt opens the thinking "
                    "block; the non-streaming path never returns it. See #1825."
                )
                return
        raise AssertionError("stream_completion not found in server.py")

    def test_create_completion_threads_validation_prompt_ids_to_streaming(self):
        """The completion endpoint should reuse the prompt ids it already
        computed for context-window validation on the stream path."""
        import ast
        from pathlib import Path

        source = (
            Path(__file__).resolve().parents[1] / "omlx" / "server.py"
        ).read_text()
        for node in ast.walk(ast.parse(source)):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == "create_completion"
            ):
                stream_calls = [
                    call
                    for call in ast.walk(node)
                    if (
                        isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Name)
                        and call.func.id == "stream_completion"
                    )
                ]
                assert any(
                    keyword.arg == "prompt_token_ids"
                    for call in stream_calls
                    for keyword in call.keywords
                ), (
                    "create_completion must thread the validation prompt ids "
                    "to stream_completion instead of making the strip guard "
                    "re-encode the prompt."
                )
                return
        raise AssertionError("create_completion not found in server.py")


class TestResolveThinkClosePattern:
    ENCODE = {"\n": [198], "\n\n": [271]}

    def _make_scheduler(self, template_text):
        scheduler = MagicMock(spec=Scheduler)
        scheduler._resolve_think_close_pattern = (
            Scheduler._resolve_think_close_pattern.__get__(scheduler, Scheduler)
        )
        scheduler._get_chat_template_text = MagicMock(return_value=template_text)
        tokenizer = MagicMock()
        tokenizer.think_end = "</think>"
        tokenizer.encode = lambda text, add_special_tokens=False: self.ENCODE[text]
        scheduler.tokenizer = tokenizer
        return scheduler

    def test_qwen_template_skips_bare_history_literal(self):
        template = (
            "{%- if '</think>' in content %}\n"
            "{{- '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' }}\n"
            "{{- '<think>\\n\\n</think>\\n\\n' }}\n"
        )
        scheduler = self._make_scheduler(template)
        assert scheduler._resolve_think_close_pattern() == ([198], [271])

    def test_bare_close_template_still_resolves_bare(self):
        template = (
            "{%- set content = content.split('</think>')[-1] %}\n"
            "{{- '<think>' + reasoning + '</think>' + content }}\n"
        )
        scheduler = self._make_scheduler(template)
        assert scheduler._resolve_think_close_pattern() == (None, None)

    def test_parser_marker_is_used_instead_of_tokenizer_marker(self):
        template = "{{ '<channel|>' }} {{ '\\n<channel|>\\n\\n' }}"
        scheduler = self._make_scheduler(template)
        assert scheduler._resolve_think_close_pattern("<channel|>") == ([198], [271])


class TestSchedulerAdmissionConstants:
    """The remaining admission-path resolutions are fixed for a scheduler's
    lifetime: memoized once per instance, bit-identical on repeat calls."""

    def test_think_start_ids_memoized_per_instance(self):
        scheduler = MagicMock(spec=Scheduler)
        scheduler._resolve_think_start_token_ids = (
            Scheduler._resolve_think_start_token_ids.__get__(scheduler, Scheduler)
        )
        scheduler._resolve_think_start_token_ids_uncached = (
            Scheduler._resolve_think_start_token_ids_uncached.__get__(
                scheduler, Scheduler
            )
        )
        scheduler._get_output_parser_thinking_start_text = MagicMock(
            return_value=None
        )
        scheduler._get_think_token_id = MagicMock(
            side_effect=lambda key: 151665 if key == "think_start_id" else None
        )
        a = scheduler._resolve_think_start_token_ids()
        b = scheduler._resolve_think_start_token_ids()
        assert a == b == [151665]
        assert scheduler._get_output_parser_thinking_start_text.call_count == 1
        assert scheduler._get_think_token_id.call_count == 2

    def test_k2_marker_pairs_convert_once(self):
        scheduler = MagicMock(spec=Scheduler)
        scheduler._detect_needs_think_prefix = (
            Scheduler._detect_needs_think_prefix.__get__(scheduler, Scheduler)
        )
        factory = MagicMock()
        factory.kind = "k2_horizon"
        factory.thinking_marker_pairs = [("<a>", "</a>"), ("<b>", "</b>")]
        scheduler._output_parser_factory = factory
        tokenizer = MagicMock()
        tokenizer.convert_tokens_to_ids = MagicMock(
            side_effect=lambda s: {"<a>": 11, "</a>": 12, "<b>": 21, "</b>": 22}[s]
        )
        scheduler.tokenizer = tokenizer
        request = MagicMock()
        request.prompt_token_ids = []
        scheduler._detect_needs_think_prefix(request)
        calls_after_first = tokenizer.convert_tokens_to_ids.call_count
        scheduler._detect_needs_think_prefix(request)
        assert tokenizer.convert_tokens_to_ids.call_count == calls_after_first
        assert calls_after_first == 4  # two pairs, two ids each, once

    def test_stop_tokens_base_memoized_and_callers_get_copies(self):
        scheduler = MagicMock(spec=Scheduler)
        scheduler._get_stop_tokens = Scheduler._get_stop_tokens.__get__(
            scheduler, Scheduler
        )
        scheduler._get_stop_tokens_uncached = (
            Scheduler._get_stop_tokens_uncached.__get__(scheduler, Scheduler)
        )
        tokenizer = MagicMock()
        tokenizer.eos_token_id = 7
        tokenizer.eos_token_ids = None
        tokenizer.eot_token_id = None
        tokenizer.eot_token = None
        scheduler.tokenizer = tokenizer
        scheduler._generation_config_eos = {9}
        scheduler._output_parser_factory = None
        first = scheduler._get_stop_tokens()
        assert first == {7, 9}
        first.add(99)  # a caller's own request stop ids
        second = scheduler._get_stop_tokens()
        assert second == {7, 9}  # the shared base is untouched
        encode_calls = getattr(tokenizer.encode, "call_count", None)
        assert encode_calls in (0, None)

    def test_think_prefix_start_ids_resolve_once(self):
        scheduler = MagicMock(spec=Scheduler)
        scheduler._detect_needs_think_prefix = (
            Scheduler._detect_needs_think_prefix.__get__(scheduler, Scheduler)
        )
        scheduler._detect_think_prefix_start_ids = (
            Scheduler._detect_think_prefix_start_ids.__get__(scheduler, Scheduler)
        )
        scheduler._output_parser_factory = None
        scheduler._get_think_token_id = MagicMock(return_value=151665)
        scheduler._resolve_think_end_token_ids = MagicMock(return_value=[198])
        scheduler.tokenizer = MagicMock()
        request = MagicMock()
        request.prompt_token_ids = [151665, 10]
        scheduler._detect_needs_think_prefix(request)
        scheduler._detect_needs_think_prefix(request)
        assert scheduler._get_think_token_id.call_count == 1
