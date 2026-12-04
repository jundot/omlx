# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the QSA-scoped deferred-logprob generation step."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx

from omlx.patches.mlx_lm_decode_commit import (
    _batch_uses_qsa,
    _is_qsa_cache,
    _step,
    apply_decode_commit_patch,
)


class _QsaCache:
    """Stand-in for a Qwen4 QSA cache (matches on ``reserve_index_capacity``)."""

    def reserve_index_capacity(self, tokens):
        pass


class _PlainCache:
    """Stand-in for a plain ``BatchKVCache``."""


def _fake_batch(caches=None):
    return SimpleNamespace(
        _next_tokens=mx.array([3]),
        _next_logprobs=[],
        _current_logprobs=[],
        model=lambda tokens, cache=None: mx.zeros((tokens.shape[0], 1, 8)),
        prompt_cache=[_QsaCache()] if caches is None else caches,
        logits_processors=[],
        uids=["a"],
        samplers=[None],
        fallback_sampler=lambda logprobs: mx.argmax(logprobs, axis=-1),
        _token_context=[],
        tokens=[[]],
    )


def test_patch_installs_on_generation_batch():
    from mlx_lm.generate import GenerationBatch

    assert apply_decode_commit_patch()
    assert GenerationBatch._omlx_decode_commit_patched is True
    # The scheduler installs the grammar/mRoPE wrapper around this step, so
    # the live attribute is the wrapper; the wrapper's saved original is ours.
    import omlx.scheduler as scheduler

    assert scheduler._original_generation_batch_step is _step
    assert GenerationBatch._step is scheduler._patched_generation_batch_step


def test_grammar_wrapper_still_calls_the_deferred_step(monkeypatch):
    """The scheduler wrapper must not be overwritten by the decode patch."""
    import omlx.scheduler as scheduler

    calls = []
    monkeypatch.setattr(
        scheduler,
        "_original_generation_batch_step",
        lambda b: calls.append(b) or ([1], []),
    )
    monkeypatch.setattr(scheduler, "_omlx_realign_generation_batch_rows", lambda b: None)
    monkeypatch.setattr(scheduler, "_omlx_advance_grammar_rows", lambda b: None)
    batch = SimpleNamespace(model=None, uids=[], _uid_rope_deltas=None)
    scheduler._patched_generation_batch_step(batch)
    assert calls == [batch]


def test_step_commits_sampled_token_only_on_qsa(monkeypatch):
    seen = []
    monkeypatch.setattr(mx, "async_eval", lambda *args: seen.append(args))

    batch = _fake_batch()
    tokens, _ = _step(batch)

    assert tokens == [3]
    assert batch.tokens == [[3]]
    # One commit: the sampled token and the (empty) processor context, with no
    # logprob list, so the logits reduction is not serialized into this step.
    assert len(seen) == 1
    assert len(seen[0]) == 2
    assert seen[0][0] is batch._next_tokens
    assert all(arg is not batch._next_logprobs for arg in seen[0])


def test_non_qsa_cache_keeps_the_stock_commit(monkeypatch):
    """Plain BatchKVCache batches must issue the exact stock async_eval."""
    seen = []
    monkeypatch.setattr(mx, "async_eval", lambda *args: seen.append(args))

    batch = _fake_batch(caches=[_PlainCache()])
    _step(batch)

    assert len(seen) == 1
    args = seen[0]
    assert len(args) == 3
    assert args[0] is batch._next_tokens
    assert args[1] is batch._next_logprobs
    assert args[2] == []


def test_qsa_detection_by_hook_and_by_class_name():
    assert _is_qsa_cache(_QsaCache())
    assert not _is_qsa_cache(_PlainCache())
    # The real caches are matched by name, including subclasses, and the
    # batched layer type that ``to_batch()`` swaps in for a second request.
    qsa = type("QSAKVCache", (), {})()
    batch_qsa = type("BatchQSAKVCache", (), {})()
    quantized = type("QSAQuantizedKVCache", (), {})()
    wrapped = type("Affine4QSAKVCache", (type("QSAKVCache", (), {}),), {})()
    assert _is_qsa_cache(qsa)
    assert _is_qsa_cache(batch_qsa)
    assert _is_qsa_cache(quantized)
    assert _is_qsa_cache(wrapped)


def test_qsa_detection_is_cached_and_revalidated_on_cache_swap(monkeypatch):
    """No rescan while the list is stable, recomputed when extend() swaps it."""
    import omlx.patches.mlx_lm_decode_commit as dc

    calls = []
    monkeypatch.setattr(dc, "_is_qsa_cache", lambda cache: calls.append(cache) or True)

    batch = _fake_batch(caches=[_PlainCache()])
    assert dc._batch_uses_qsa(batch) is True
    scanned = len(calls)
    assert scanned == 1

    # Same list, same length: cached, no scan.
    assert dc._batch_uses_qsa(batch) is True
    assert len(calls) == scanned

    # extend() replaces prompt_cache with a new list (batch of 2 ->
    # BatchQSAKVCache), so the answer must be recomputed.
    batch.prompt_cache = [_QsaCache(), _QsaCache()]
    assert dc._batch_uses_qsa(batch) is True
    assert len(calls) > scanned


def test_step_still_evaluates_returned_logprobs():
    provided = [mx.zeros((8,))]
    batch = _fake_batch()
    batch._next_logprobs = provided
    _, logprobs = _step(batch)
    assert logprobs is provided
    # mx.eval materialised the array before _step returned.
    assert logprobs[0].shape == (8,)


# --- batch equivalence -------------------------------------------------------

_VOCAB = 16


class _PeakedModel:
    """Deterministic [B, 1, V] logits with one clear peak per row."""

    def __call__(self, tokens, cache=None):
        targets = (tokens[:, 0] * 3 + 1) % _VOCAB
        idx = mx.arange(_VOCAB)[None, :]
        logits = -mx.abs(idx - targets[:, None]).astype(mx.float32)
        return logits[:, None, :]


def _batch(batch_size, qsa):
    return SimpleNamespace(
        _next_tokens=mx.array(list(range(1, batch_size + 1))),
        _next_logprobs=[],
        _current_logprobs=[],
        model=_PeakedModel(),
        prompt_cache=[_QsaCache()] if qsa else [_PlainCache()],
        logits_processors=[[] for _ in range(batch_size)],
        uids=[str(i) for i in range(batch_size)],
        samplers=[None] * batch_size,
        fallback_sampler=lambda logprobs: mx.argmax(logprobs, axis=-1),
        _token_context=[],
        tokens=[[] for _ in range(batch_size)],
    )


def _stock_step(self):
    """Upstream ``GenerationBatch._step`` body, for bit-exact comparison."""
    self._current_tokens = self._next_tokens
    self._current_logprobs = self._next_logprobs
    inputs = self._current_tokens
    logits = self.model(inputs[:, None], cache=self.prompt_cache)
    logits = logits[:, -1, :]
    token_context = []
    if any(self.logits_processors):
        processed_logits = []
        for e in range(len(self.uids)):
            sample_logits = logits[e : e + 1]
            processors = self.logits_processors[e] or ()
            if processors:
                context = self._token_context[e].update_and_fetch(inputs[e : e + 1])
                token_context.append(context)
                for processor in processors:
                    sample_logits = processor(context, sample_logits)
            processed_logits.append(sample_logits)
        logits = mx.concatenate(processed_logits, axis=0)
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    samplers = [
        self.fallback_sampler if s is None else s
        for s in (self.samplers or [None] * len(self.uids))
    ]
    if not samplers or all(s is samplers[0] for s in samplers):
        sampled = (samplers[0] if samplers else self.fallback_sampler)(logprobs)
    else:
        sampled = mx.concatenate(
            [s(logprobs[e : e + 1]) for e, s in enumerate(samplers)], axis=0
        )
    self._next_tokens = sampled
    self._next_logprobs = list(logprobs)
    mx.async_eval(self._next_tokens, self._next_logprobs, token_context)
    mx.eval(inputs, self._current_logprobs)
    inputs = inputs.tolist()
    for sti, ti in zip(self.tokens, inputs):
        sti.append(ti)
    return inputs, self._current_logprobs


def test_matches_stock_tokens_and_logprobs():
    for batch_size, qsa in ((1, True), (2, True), (2, False)):
        stock = _batch(batch_size, qsa)
        patched = _batch(batch_size, qsa)
        for _ in range(2):
            stock_tokens, stock_lp = _stock_step(stock)
            patched_tokens, patched_lp = _step(patched)

            assert patched_tokens == stock_tokens
            assert patched.tokens == stock.tokens
            assert mx.array_equal(patched._next_tokens, stock._next_tokens)
            assert mx.array_equal(patched._next_logprobs[0], stock._next_logprobs[0])
            if stock_lp:
                assert mx.array_equal(patched_lp[0], stock_lp[0])
                # top_logprobs=5 is an argsort over these logprobs.
                assert mx.array_equal(
                    mx.argsort(patched_lp[0], axis=-1)[..., -5:],
                    mx.argsort(stock_lp[0], axis=-1)[..., -5:],
                )
