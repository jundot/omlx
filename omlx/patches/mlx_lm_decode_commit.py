# SPDX-License-Identifier: Apache-2.0
"""Commit only the sampled token at the end of an mlx-lm generation step.

Stock ``GenerationBatch._step`` (run by ``BatchGenerator._next``) ends with::

    self._next_logprobs = list(logprobs)
    mx.async_eval(self._next_tokens, self._next_logprobs, token_context)

The logprobs are not needed until the *next* step, whose
``mx.eval(inputs, self._current_logprobs)`` already evaluates them. Committing
them here serializes the full logits reduction ahead of the next forward; on
the Qwen4 QSA path at 60k that measured ~65 ms per token, all of it in the
next step's graph build. Deferring the logprobs lets that eval absorb the
reduction instead.

Measured on Qwen4-35B-A3B (affine4 KV, 60k-token paged prefix cache, warm
40-token decode, wall clock per token, 8k / 32k / 60k):

    commit logprobs (stock)   16.6 / 17.4 / 83.7 ms   (60k ~12 tok/s)
    commit sampled token only 15.9 / 16.8 / 18.4 ms   (60k ~54 tok/s)

The sampled token still commits, so the GPU still starts as early as before;
only the logprob read is deferred by one step. Numerics are unchanged: the
returned ``_current_logprobs`` are evaluated by ``mx.eval`` before this step
returns, exactly as they were when the commit above ran. Greedy output is
bit-identical with and without this patch at 8k and 60k, and for batch size 2.

This is an oMLX-path workaround, not an upstream mlx-lm regression: stock
mlx-lm with a plain ``BatchKVCache`` (Qwen3-0.6B, 60k) shows no difference
between the two commits (31.4 vs 30.2 ms/token). The cost only appears with
oMLX's Qwen4 QSA gathered decode, so the patch stays downstream.
"""

import mlx.core as mx
from mlx_lm.generate import GenerationBatch


def _step(self):
    """``GenerationBatch._step`` with the logprob commit deferred one step."""
    self._current_tokens = self._next_tokens
    self._current_logprobs = self._next_logprobs
    inputs = self._current_tokens

    # Forward pass
    logits = self.model(inputs[:, None], cache=self.prompt_cache)
    logits = logits[:, -1, :]

    # Logits processors
    token_context = []
    if any(self.logits_processors):
        processed_logits = []
        for e in range(len(self.uids)):
            sample_logits = logits[e : e + 1]
            # Only sequences with processors need a context.
            processors = self.logits_processors[e] or ()
            if processors:
                context = self._token_context[e].update_and_fetch(inputs[e : e + 1])
                token_context.append(context)
                for processor in processors:
                    sample_logits = processor(context, sample_logits)
            processed_logits.append(sample_logits)
        logits = mx.concatenate(processed_logits, axis=0)

    # Normalize the logits
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    # One batched call when the batch shares a sampler.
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

    # Start the next token asynchronously. The logprobs stay lazy until the
    # next step's mx.eval; committing them here would pin a read of the KV bank
    # and force the next append to copy it.
    self._next_tokens = sampled
    self._next_logprobs = list(logprobs)
    mx.async_eval(self._next_tokens, token_context)

    # Eval the current tokens and current logprobs. After that also add
    # them to self.tokens so that it always represents the tokens contained
    # in the KV Cache.
    mx.eval(inputs, self._current_logprobs)
    inputs = inputs.tolist()
    for sti, ti in zip(self.tokens, inputs):
        sti.append(ti)
    return inputs, self._current_logprobs


def apply_decode_commit_patch() -> bool:
    """Install the deferred-logprob ``_step`` (idempotent)."""
    if getattr(GenerationBatch, "_omlx_decode_commit_patched", False):
        return True
    GenerationBatch._step = _step
    GenerationBatch._omlx_decode_commit_patched = True
    return True
