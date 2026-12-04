# SPDX-License-Identifier: Apache-2.0
"""Defer the per-step logprob commit, but only on Qwen4 QSA batches.

Stock ``GenerationBatch._step`` (run by ``BatchGenerator._next``) ends with::

    self._next_logprobs = list(logprobs)
    mx.async_eval(self._next_tokens, self._next_logprobs, token_context)

The logprobs are not needed until the *next* step, whose
``mx.eval(inputs, self._current_logprobs)`` already evaluates them. Committing
them here serializes the full logits reduction ahead of the next forward; on
the Qwen4 QSA gathered decode at 60k that measured ~65 ms per token, all of it
in the next step's graph build. Deferring the logprobs lets that eval absorb
the reduction instead.

Measured on Qwen4-35B-A3B (affine4 KV, 60k-token paged prefix cache, 41 warm
decode steps). Stock and patched steps toggled inside one process against one
loaded model, so both variants see the same KV state:

    60k        build     eval    total
    stock      220.5ms  65.9ms  298.7ms    3.3 tok/s
    patched     47.2ms   7.6ms   74.8ms   13.4 tok/s
    patched     72.0ms   5.8ms   97.1ms   10.3 tok/s   (repeat, drift)

    ms per token, 8k / 32k / 60k:
    commit logprobs (stock)   17.3 / 43.7 / 280.7
    commit sampled token only 16.1 / 18.5 /  78.2

Absolute 60k latency tracks whether the 23.5 GB PLE mmap is resident: with the
weights resident the same step measures ~18 ms patched vs ~84 ms stock (54 vs
12 tok/s); once those pages are evicted on a 32 GB machine the build phase
pays for the gathers and the pair moves to the numbers above. The ratio holds
either way, and 8k is unaffected.

The sampled token still commits, so the GPU still starts as early as before;
only the logprob read is deferred by one step. Numerics are unchanged: the
returned ``_current_logprobs`` are evaluated by ``mx.eval`` before this step
returns, exactly as they were when the commit above ran. Greedy output is
bit-identical with and without this patch at 8k and 60k, and for batch size 2.

The regression is specific to the Qwen4 QSA gathered decode, so the patch is
scoped to batches whose ``prompt_cache`` holds a QSA cache. A batch on a plain
``BatchKVCache`` keeps the *stock* commit: as a control, Qwen3-0.6B at 60k
measures 29.7 ms/token stock vs 31.5 ms with the logprobs deferred (~6%
slower). A plain cache concatenates on every append regardless, and there the
commit is what keeps the next step's build overlapped with the GPU. Detection
runs once per batch and is cached on the batch, so non-QSA models pay nothing
per step.
"""

import mlx.core as mx
from mlx_lm.generate import GenerationBatch

# Qwen4 QSA caches as exposed by mlx_vlm's ``qwen4_exp`` language module:
# ``QSAKVCache`` for a single row, ``BatchQSAKVCache`` once a second request
# joins the batch, and ``QSAQuantizedKVCache`` for the quantized path. Any
# wrapper or subclass keeps ``QSA`` in its name. oMLX's compat patch also adds
# ``reserve_index_capacity`` to every QSA cache, which catches wrappers that
# rename the class.
def _is_qsa_cache(cache) -> bool:
    """Whether ``cache`` is (or wraps) a Qwen4 QSA cache."""
    if any("QSA" in cls.__name__ for cls in type(cache).__mro__):
        return True
    return callable(getattr(cache, "reserve_index_capacity", None))


def _batch_uses_qsa(batch) -> bool:
    """Whether this batch decodes over a QSA cache.

    Cached on the batch and keyed by the cache list, because ``extend``
    mutates the same ``GenerationBatch`` and swaps in a new list: joining a
    second request turns ``QSAKVCache`` layers into ``BatchQSAKVCache``, so a
    bare boolean could go stale. The key check is two attribute reads, so the
    per-step cost stays O(1) and the scan only runs when the list changes.
    """
    caches = getattr(batch, "prompt_cache", None)
    key = (id(caches), len(caches) if caches is not None else -1)
    if getattr(batch, "_omlx_qsa_key", None) == key:
        return batch._omlx_qsa_batch
    flag = bool(caches) and any(_is_qsa_cache(cache) for cache in caches)
    batch._omlx_qsa_key = key
    batch._omlx_qsa_batch = flag
    return flag


def _step(self):
    """``GenerationBatch._step`` with the logprob commit deferred for QSA."""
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

    # Start the next token asynchronously. On a QSA cache the logprobs stay
    # lazy until the next step's mx.eval; committing them here would serialize
    # the logits reduction ahead of the next forward. Every other cache keeps
    # the stock call, where that overlap is what makes the commit worthwhile.
    self._next_tokens = sampled
    self._next_logprobs = list(logprobs)
    if _batch_uses_qsa(self):
        mx.async_eval(self._next_tokens, token_context)
    else:
        mx.async_eval(self._next_tokens, self._next_logprobs, token_context)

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
