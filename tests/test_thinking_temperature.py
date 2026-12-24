# SPDX-License-Identifier: Apache-2.0
"""Tests for ThinkingTemperatureProcessor logits processor."""

from unittest.mock import MagicMock

import pytest

# Lazy-import mlx.core — tests skip gracefully if unavailable.
try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

from omlx.api.thinking import ThinkingTemperatureProcessor
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler


def _make_logits(vocab_size: int = 100):
    return mx.zeros((1, vocab_size))


def _hot_logits(vocab_size: int = 100):
    return mx.arange(vocab_size, dtype=mx.float32).reshape(1, vocab_size)


@pytest.mark.skipif(not HAS_MLX, reason="mlx not available")
class TestThinkingTemperatureProcessor:
    """Unit tests for the ThinkingTemperatureProcessor."""

    THINK_END_ID = 42
    THINK_START_ID = 41

    def _proc(self, temperature=0.6, thinking_temperature=0.9, **kw):
        kw.setdefault("think_start_token_ids", [self.THINK_START_ID])
        return ThinkingTemperatureProcessor(
            think_end_token_ids=[self.THINK_END_ID],
            temperature=temperature,
            thinking_temperature=thinking_temperature,
            **kw,
        )

    def test_scales_logits_in_thinking(self):
        p = self._proc()
        logits = _hot_logits()
        out = p(mx.array([1, 2, 3]), logits)
        expected = logits * (0.6 / 0.9)
        assert mx.allclose(out, expected).item()

    def test_no_scale_after_close(self):
        p = self._proc()
        logits = _hot_logits()
        p(mx.array([1]), logits)  # baseline prompt
        # Generate: tok 5 (in think), then the close token.
        p(mx.array([1, 5]), logits)
        out = p(mx.array([1, 5, self.THINK_END_ID]), logits)
        # Close consumed; the call that follows leaves logits untouched.
        out2 = p(mx.array([1, 5, self.THINK_END_ID, 7]), logits)
        assert out2 is logits

    def test_close_token_sampled_in_phase(self):
        # The position that emits the close marker is still in thinking.
        p = self._proc()
        logits = _hot_logits()
        out = p(mx.array([1, self.THINK_END_ID]), logits)
        expected = logits * (0.6 / 0.9)
        assert mx.allclose(out, expected).item()

    def test_multi_token_close(self):
        p = ThinkingTemperatureProcessor(
            think_end_token_ids=[42, 43],
            temperature=0.6,
            thinking_temperature=0.9,
        )
        logits = _hot_logits()
        p(mx.array([1]), logits)  # baseline prompt
        # Only a partial close sequence: still in thinking.
        out = p(mx.array([1, 42]), logits)
        assert mx.allclose(out, logits * (0.6 / 0.9)).item()
        # Completed close sequence: next position unscaled.
        p(mx.array([1, 42, 43]), logits)
        out2 = p(mx.array([1, 42, 43, 9]), logits)
        assert out2 is logits

    def test_prompt_tokens_skipped(self):
        # A close marker inside the prompt must not flip the phase.
        p = self._proc()
        logits = _hot_logits()
        out = p(mx.array([1, self.THINK_END_ID, 2, 3]), logits)
        assert mx.allclose(out, logits * (0.6 / 0.9)).item()

    def test_start_not_in_thinking(self):
        p = self._proc(start_in_thinking=False)
        logits = _hot_logits()
        out = p(mx.array([1, 2]), logits)
        assert out is logits
        # Model opens thinking itself.
        out = p(mx.array([1, 2, self.THINK_START_ID]), logits)
        assert mx.allclose(out, logits * (0.6 / 0.9)).item()

    def test_reentry_after_close(self):
        p = self._proc()
        logits = _hot_logits()
        p(mx.array([1, self.THINK_END_ID]), logits)
        out = p(mx.array([1, self.THINK_END_ID, self.THINK_START_ID]), logits)
        # Re-entered thinking: scaled again.
        out2 = p(
            mx.array([1, self.THINK_END_ID, self.THINK_START_ID, 4]), logits
        )
        assert mx.allclose(out2, logits * (0.6 / 0.9)).item()

    def test_multi_token_start(self):
        p = self._proc(start_in_thinking=False, think_start_token_ids=[40, 41])
        logits = _hot_logits()
        p(mx.array([1]), logits)  # baseline prompt
        assert p(mx.array([1, 40]), logits) is logits
        snap = p.snapshot_state()
        out = p(mx.array([1, 40, 41]), logits)
        assert mx.allclose(out, logits * (0.6 / 0.9)).item()
        # A rewind to mid-marker still completes the marker.
        p.restore_state(snap)
        out = p(mx.array([1, 40, 41]), logits)
        assert mx.allclose(out, logits * (0.6 / 0.9)).item()

    def test_logits_none_passthrough(self):
        # The spec-decode advance path calls processors with logits=None.
        p = self._proc()
        assert p(mx.array([1, 2]), None) is None
        # State still advanced: close consumed via None call.
        p(mx.array([1, 2, self.THINK_END_ID]), None)
        logits = _hot_logits()
        out = p(mx.array([1, 2, self.THINK_END_ID, 3]), logits)
        assert out is logits

    def test_zero_thinking_temperature_sharpens(self):
        p = self._proc(thinking_temperature=0.0)
        logits = _hot_logits()
        out = p(mx.array([1]), logits)
        assert mx.all(mx.isfinite(out)).item()
        assert float(mx.max(out).item()) > float(mx.max(logits).item()) * 100

    def test_inert_for(self):
        p = self._proc()
        assert not p.inert_for(8)
        p(mx.array([1]), _make_logits())  # baseline prompt
        p(mx.array([1, self.THINK_END_ID]), _make_logits())
        assert p.inert_for(8)

    def test_snapshot_restore(self):
        p = self._proc()
        logits = _hot_logits()
        p(mx.array([1]), logits)  # baseline prompt
        p(mx.array([1, 5]), logits)
        snap = p.snapshot_state()
        # Close thinking, then rewind to before the close.
        p(mx.array([1, 5, self.THINK_END_ID]), logits)
        assert p.inert_for(1)
        p.restore_state(snap)
        assert not p.inert_for(1)
        out = p(mx.array([1, 5]), logits)
        assert mx.allclose(out, logits * (0.6 / 0.9)).item()


@pytest.mark.skipif(not HAS_MLX, reason="mlx not available")
class TestThinkingTemperatureWiring:
    """Scheduler wiring: the processor attaches only when applicable."""

    THINK_END_ID = 42
    THINK_START_ID = 41

    def _make_scheduler(self):
        scheduler = MagicMock(spec=Scheduler)
        scheduler._output_parser_factory = None
        scheduler._xtc_special_tokens = set()
        scheduler._model_suppress_tokens = set()
        for name in (
            "_get_think_token_id",
            "_get_output_parser_thinking_end_text",
            "_get_output_parser_thinking_start_text",
            "_encode_thinking_marker",
            "_resolve_output_parser_thinking_trailing_ids",
            "_resolve_think_end_token_ids",
            "_resolve_think_close_pattern",
            "_build_sampler_and_processors",
        ):
            setattr(
                scheduler,
                name,
                getattr(Scheduler, name).__get__(scheduler, Scheduler),
            )
        tokenizer = MagicMock()
        tokenizer.think_start_id = self.THINK_START_ID
        tokenizer.think_end_id = self.THINK_END_ID
        scheduler.tokenizer = tokenizer
        scheduler._resolve_think_end_token_ids = MagicMock(
            return_value=[self.THINK_END_ID]
        )
        scheduler._resolve_think_close_pattern = MagicMock(
            return_value=(None, None)
        )
        return scheduler

    def _make_request(self, **params):
        request = Request(
            request_id="tt",
            prompt="test",
            sampling_params=SamplingParams(**params),
            prompt_token_ids=[1, 2, 3],
            num_prompt_tokens=3,
        )
        request.needs_think_prefix = True
        return request

    def _processors(self, scheduler, request):
        _, processors = scheduler._build_sampler_and_processors(
            request.sampling_params, request
        )
        return processors

    def test_attaches_when_set(self):
        scheduler = self._make_scheduler()
        request = self._make_request(thinking_temperature=0.9)
        procs = self._processors(scheduler, request)
        tt = [p for p in procs if isinstance(p, ThinkingTemperatureProcessor)]
        assert len(tt) == 1
        assert tt[0]._in_thinking

    def test_not_attached_when_unset(self):
        scheduler = self._make_scheduler()
        request = self._make_request()
        procs = self._processors(scheduler, request)
        assert not any(
            isinstance(p, ThinkingTemperatureProcessor) for p in procs
        )

    def test_not_attached_when_greedy(self):
        # temperature=0 means argmax; a phase temperature cannot apply.
        scheduler = self._make_scheduler()
        request = self._make_request(
            temperature=0.0, thinking_temperature=0.9
        )
        procs = self._processors(scheduler, request)
        assert not any(
            isinstance(p, ThinkingTemperatureProcessor) for p in procs
        )

    def test_budget_and_temperature_compose(self):
        from omlx.api.thinking import ThinkingBudgetProcessor

        scheduler = self._make_scheduler()
        request = self._make_request(
            thinking_budget=64, thinking_temperature=0.9
        )
        procs = self._processors(scheduler, request)
        kinds = {type(p) for p in procs}
        assert ThinkingBudgetProcessor in kinds
        assert ThinkingTemperatureProcessor in kinds
