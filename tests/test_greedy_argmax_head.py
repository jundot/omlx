# SPDX-License-Identifier: Apache-2.0
"""Tests for the T=1 greedy fused quantized lm_head argmax patch."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches import greedy_argmax_head as gah


class _ToyInner(nn.Module):
    def __init__(self, hidden_size: int = 512):
        super().__init__()
        self.embed = nn.Embedding(64, hidden_size)

    def __call__(self, inputs: mx.array, cache=None) -> mx.array:
        return (self.embed(inputs) * 8.0).astype(mx.bfloat16)


class _ToyModel(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int = 512,
        vocab_size: int = 64,
        bits: int = 4,
        tie_word_embeddings: bool = False,
        final_logit_softcapping: float | None = None,
    ):
        super().__init__()
        self.args = SimpleNamespace(
            tie_word_embeddings=tie_word_embeddings,
            final_logit_softcapping=final_logit_softcapping,
        )
        self.model = _ToyInner(hidden_size)
        base = nn.Linear(hidden_size, vocab_size, bias=False)
        q = nn.QuantizedLinear.from_linear(base, group_size=64, bits=bits, mode="affine")
        q.scales = q.scales.astype(mx.bfloat16)
        q.biases = q.biases.astype(mx.bfloat16)
        self.lm_head = q
        self.lm_head_calls = 0

    def __call__(self, inputs: mx.array, cache=None) -> mx.array:
        self.lm_head_calls += 1
        return self.lm_head(self.model(inputs, cache=cache))


def test_probe_rejects_ineligible_heads():
    if gah.optimized_affine_argmax is None:
        pytest.skip("mlx_vlm.models.quantized_verifier not installed")
    assert gah._probe_greedy_head(_ToyModel(tie_word_embeddings=True)) is None
    assert gah._probe_greedy_head(_ToyModel(final_logit_softcapping=30.0)) is None
    eligible = _ToyModel()
    assert gah._probe_greedy_head(eligible) == (eligible.model, eligible.lm_head)


def test_greedy_argmax_head_matches_exact_and_gates_on_logprobs_and_batch():
    if gah.optimized_affine_argmax is None:
        pytest.skip("mlx_vlm.models.quantized_verifier not installed")
    from mlx_lm.generate import GenerationBatch

    assert gah.apply_greedy_argmax_head_patch() is True
    mx.random.seed(7)
    model = _ToyModel(hidden_size=512, vocab_size=64, bits=4)
    mx.eval(model.parameters())

    def make_batch(*, skip_logprobs: bool, temp: float = 0.0, batch_size: int = 1):
        sampler = lambda lp: mx.argmax(lp, axis=-1)
        sampler.temp = temp
        b = SimpleNamespace(
            model=model,
            uids=list(range(batch_size)),
            prompt_cache=[],
            logits_processors=[[] for _ in range(batch_size)],
            samplers=[sampler] * batch_size,
            fallback_sampler=sampler,
            _next_tokens=mx.array([1] * batch_size, dtype=mx.uint32),
            _next_logprobs=[mx.zeros((64,), dtype=mx.float32)] * batch_size,
            tokens=[[0] for _ in range(batch_size)],
            _omlx_skip_logprobs=skip_logprobs,
        )
        return b

    ref_batch = make_batch(skip_logprobs=False)
    GenerationBatch._step(ref_batch)
    mx.eval(ref_batch._next_tokens)
    ref_next = int(ref_batch._next_tokens.tolist()[0])
    assert model.lm_head_calls == 1

    opt_batch = make_batch(skip_logprobs=True)
    GenerationBatch._step(opt_batch)
    mx.eval(opt_batch._next_tokens)
    opt_next = int(opt_batch._next_tokens.tolist()[0])
    assert opt_next == ref_next
    assert opt_batch._next_logprobs == [None]
    # Fused argmax path did not invoke outer __call__ / lm_head materialization.
    assert model.lm_head_calls == 1

    # Non-greedy or batch > 1 falls back to standard step.
    temp_batch = make_batch(skip_logprobs=True, temp=0.7)
    GenerationBatch._step(temp_batch)
    assert model.lm_head_calls == 2

    multi_batch = make_batch(skip_logprobs=True, batch_size=2)
    GenerationBatch._step(multi_batch)
    assert model.lm_head_calls == 3
