# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

from omlx.patches.hy_v4.language import LanguageModel


def test_dfly_slot_alignment():
    block = mx.arange(16).reshape(2, 8, 1).astype(mx.float32)
    previous = mx.array([2, 3])
    def embed(ids):
        return ids.reshape(-1, 1)

    draft = SimpleNamespace(
        cfg=SimpleNamespace(sample_from_anchor=False, enable_lm_head_fp32=False),
        correct=lambda emb, hidden, prev: hidden + emb(prev),
        correct_logits=lambda emb, hidden, prev, index, logits: (
            logits + emb(prev) + index
        ),
    )
    host = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=embed),
        dfly=draft,
        project=lambda hidden, **kwargs: hidden * 10,
    )
    step = LanguageModel.dspark_step_logits
    for index in range(7):
        actual = step(host, block, index, previous)
        assert mx.array_equal(actual, 10 * (block[:, index + 1] + embed(previous)))
    draft.cfg.sample_from_anchor = True
    for index in range(7):
        actual = step(host, block, index, previous)
        assert mx.array_equal(actual, block[:, index] * 10 + embed(previous) + index)


def test_draft_can_use_bf16_with_fp32_target():
    class Host:
        config = SimpleNamespace(tie_word_embeddings=False, enable_lm_head_fp32=True)
        lm_head = nn.Linear(8, 16, bias=False)
        model = SimpleNamespace(embed_tokens=None)
        dfly = SimpleNamespace(
            cfg=SimpleNamespace(sample_from_anchor=True, enable_lm_head_fp32=False),
            correct_logits=lambda *args: args[-1],
        )
        project = LanguageModel.project

    host = Host()
    host.lm_head.weight = host.lm_head.weight.astype(mx.bfloat16)
    block = mx.ones((1, 2, 8), dtype=mx.bfloat16)
    logits = LanguageModel.dspark_step_logits(host, block, 0, mx.array([1]))
    assert logits.dtype == mx.bfloat16
    assert host.project(block[:, 0]).dtype == mx.float32
