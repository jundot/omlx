# SPDX-License-Identifier: Apache-2.0
"""Tests for periodic SSD checkpointing during long prefills."""

from __future__ import annotations

from omlx.scheduler import Request, SamplingParams, Scheduler
from test_scheduler_boundary_completion import (
    _assert_restored_matches_cold,
    _chunked_scheduler_rig,
)


def test_periodic_prefill_checkpoint_survives_metal_error(mock_tokenizer, tmp_path, monkeypatch):
    model, scheduler, prefix = _chunked_scheduler_rig(mock_tokenizer, tmp_path, "gdn")
    scheduler.config.chunked_prefill = False
    scheduler.config.prefill_step_size = 4
    scheduler.config.prefill_checkpoint_interval_tokens = 8

    prompt = [3 + (i * 5) % 11 for i in range(24)]
    calls = 0
    orig_call = type(model).__call__

    def fail_on_fourth_chunk(self_model, inputs, cache=None, **kwargs):
        nonlocal calls
        if self_model is model:
            calls += 1
            if calls == 4:
                raise RuntimeError(
                    "[METAL] Command buffer execution failed: Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)."
                )
        return orig_call(self_model, inputs, cache=cache, **kwargs)

    monkeypatch.setattr(type(model), "__call__", fail_on_fourth_chunk)
    try:
        req = Request("req-metal-err", list(prompt), SamplingParams(max_tokens=4))
        scheduler.add_request(req)
        step_out = scheduler.step()
        assert calls == 4
        assert any(o.finish_reason == "error" for o in step_out.outputs)

        table, _ = prefix.fetch_cache("probe-metal", prompt)
        assert table is not None and table.num_tokens == 8
        prefix.release_cache("probe-metal")

        monkeypatch.setattr(type(model), "__call__", orig_call)
        _assert_restored_matches_cold(model, scheduler, prefix, prompt, 8)
    finally:
        scheduler.shutdown()


def test_periodic_prefill_checkpoint_flushes_on_memory_abort(mock_tokenizer, tmp_path, monkeypatch):
    model, scheduler, prefix = _chunked_scheduler_rig(mock_tokenizer, tmp_path, "gdn")
    scheduler.config.chunked_prefill = False
    scheduler.config.prefill_step_size = 4
    scheduler.config.prefill_checkpoint_interval_tokens = 16

    prompt = [2 + (i * 7) % 11 for i in range(24)]
    orig_check = Scheduler._check_post_prefill_memory

    def abort_at_12(self, *, processed_tokens, **kwargs):
        if processed_tokens >= 12:
            raise RuntimeError("Hard memory limit reached during prefill")
        return orig_check(self, processed_tokens=processed_tokens, **kwargs)

    monkeypatch.setattr(Scheduler, "_check_post_prefill_memory", abort_at_12)
    try:
        req = Request("req-mem-abort", list(prompt), SamplingParams(max_tokens=4))
        scheduler.add_request(req)
        step_out = scheduler.step()
        assert any(o.finish_reason == "error" for o in step_out.outputs)

        table, _ = prefix.fetch_cache("probe-mem", prompt)
        assert table is not None and table.num_tokens == 12
        prefix.release_cache("probe-mem")
        _assert_restored_matches_cold(model, scheduler, prefix, prompt, 12)
    finally:
        scheduler.shutdown()


def test_periodic_prefill_checkpoint_preserves_final_store(mock_tokenizer, tmp_path):
    model, scheduler, prefix = _chunked_scheduler_rig(mock_tokenizer, tmp_path, "gdn")
    scheduler.config.chunked_prefill = False
    scheduler.config.prefill_step_size = 4
    scheduler.config.prefill_checkpoint_interval_tokens = 8

    prompt = [4 + (i * 3) % 11 for i in range(24)]
    try:
        req = Request("req-normal", list(prompt), SamplingParams(max_tokens=2))
        scheduler.add_request(req)
        for _ in range(20):
            scheduler.step()
            if "req-normal" not in scheduler.requests:
                break
        for future in list(scheduler._inflight_store_futures.values()):
            future.result(timeout=30)

        probe_prompt = list(prompt) + [1]
        table, _ = prefix.fetch_cache("probe-normal", probe_prompt)
        assert table is not None and table.num_tokens == 23
        prefix.release_cache("probe-normal")
        _assert_restored_matches_cold(model, scheduler, prefix, probe_prompt, 23)
    finally:
        scheduler.shutdown()
