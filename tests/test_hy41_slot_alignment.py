# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches.deepseek_v4 import verify_qmv
from omlx.patches.hy_v4 import verify_dispatch
from omlx.patches.hy_v4.dfly import DFlyLogitCorrection, DFlyModel
from omlx.patches.hy_v4.language import LanguageModel, _dfly_block


def test_dfly_slot_alignment():
    block = mx.arange(16).reshape(2, 8, 1).astype(mx.float32)
    previous = mx.array([2, 3])

    def embed(ids):
        return ids.reshape(-1, 1)

    draft = SimpleNamespace(
        cfg=SimpleNamespace(
            sample_from_anchor=False,
            enable_lm_head_fp32=False,
            enable_hidden_correction=True,
            enable_logit_correction=False,
            has_own_lm_head=False,
        ),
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
    draft.cfg.enable_hidden_correction = False
    draft.cfg.enable_logit_correction = True
    draft.cfg.sample_from_anchor = True
    for index in range(7):
        actual = step(host, block, index, previous)
        assert mx.array_equal(actual, block[:, index] * 10 + embed(previous) + index)

    # The slot origin and the correction operation are independent.
    draft.cfg.sample_from_anchor = False
    assert mx.array_equal(
        step(host, block, 0, previous), 10 * block[:, 1] + embed(previous)
    )
    draft.cfg.sample_from_anchor = True
    draft.cfg.enable_logit_correction = False
    draft.cfg.enable_hidden_correction = True
    assert mx.array_equal(
        step(host, block, 0, previous), 10 * (block[:, 0] + embed(previous))
    )


@pytest.mark.parametrize(
    "private, depth, fp32", [(False, 7, False), (True, 4, False), (False, 4, None)]
)
def test_base_logits_keep_one_row_arithmetic(monkeypatch, private, depth, fp32):
    monkeypatch.setattr(verify_dispatch, "_supported_gpu", lambda **kwargs: True)
    cfg = SimpleNamespace(
        block_size=8,
        sample_from_anchor=True,
        kv_layers=[0],
        index_layers=[0],
        has_own_lm_head=private,
        enable_lm_head_fp32=fp32,
        enable_hidden_correction=False,
        enable_logit_correction=True,
        logit_correction_intermediate_size=64,
        logit_correction_rank=16,
        logit_correction_num_slots=7,
    )
    head = nn.Linear(128, 4096, bias=False)
    head.weight = head.weight.astype(mx.bfloat16)
    rows = mx.random.normal((1, depth, 128)).astype(mx.bfloat16)
    args = SimpleNamespace(hidden_size=128, vocab_size=4096, rms_norm_eps=1e-6)
    correction = DFlyLogitCorrection(args, cfg)
    correction.slot_scale = mx.arange(1, 8).astype(mx.bfloat16)
    correction.set_dtype(mx.bfloat16)
    draft = SimpleNamespace(
        cfg=cfg,
        block_hidden=lambda *args: rows[:, : args[-1]],
        logit_correction=correction,
    )
    draft.correct_logits = DFlyModel.correct_logits.__get__(draft)
    keys = mx.zeros((1, 1, 2060, 1))
    cache = [SimpleNamespace(offset=2060, keys=keys, values=keys)]
    topk = mx.broadcast_to(mx.arange(2048), (1, 1, 8, 2048))
    host = SimpleNamespace(
        dfly=draft,
        training=False,
        _dfly_cache=cache,
        config=SimpleNamespace(tie_word_embeddings=False, enable_lm_head_fp32=True),
        model=SimpleNamespace(embed_tokens=lambda ids: head.weight[ids]),
        layers=[SimpleNamespace(self_attn=SimpleNamespace(_captured_topk=topk))],
        _position_delta=SimpleNamespace(value=None),
    )
    host.project = LanguageModel.project.__get__(host)
    (draft if private else host).lm_head = head
    widths = []
    gemv = verify_qmv.exact_verify_gemv

    def record(module, inputs):
        widths.append(inputs.shape[0])
        return gemv(module, inputs)

    monkeypatch.setattr(verify_qmv, "exact_verify_gemv", record)
    anchor = mx.array([3])
    hidden = mx.zeros((1, 8, 128), dtype=mx.bfloat16)
    prepared = LanguageModel.dspark_prepare_block(
        host, cache, hidden, mx.array([4]), anchor, 7, depth
    )
    cache[0].offset -= 3
    regular, _ = LanguageModel.dspark_forward(
        host, hidden[:, :5], anchor, draft_length=depth
    )
    if mx.default_device() != mx.gpu:
        assert prepared is None
        assert not widths and mx.array_equal(regular, rows)
        return
    assert prepared is not None
    if fp32 is None:
        for block in (regular, prepared()):
            logits = LanguageModel.dspark_step_logits(host, block, 0, anchor)
            assert logits.dtype == mx.float32
            expected = LanguageModel.dspark_step_logits(host, rows, 0, anchor)
            assert mx.array_equal(logits, expected)
        assert not widths
        return
    for block in (regular, prepared()):
        mx.async_eval(block)
        assert isinstance(block, tuple)
        previous = anchor
        for i in range(depth):
            expected = LanguageModel.dspark_step_logits(host, rows, i, previous)
            actual = LanguageModel.dspark_step_logits(host, block, i, previous)
            assert mx.array_equal(block[1][:, i], head(rows[:, i]))
            assert mx.array_equal(actual, expected)
            previous = mx.argmax(actual, axis=-1)
    assert widths == [min(depth, 6)] * 2


@pytest.mark.parametrize(
    "architecture, batched, verify",
    [
        ("applegpu_g15d", True, False),
        ("applegpu_g17d", True, True),
        ("applegpu_g17s", True, True),
        ("unknown", False, False),
    ],
)
def test_draft_projection_is_independent_of_verify(
    monkeypatch, architecture, batched, verify
):
    cfg = SimpleNamespace(
        block_size=8,
        sample_from_anchor=True,
        enable_logit_correction=True,
        enable_hidden_correction=False,
        enable_lm_head_fp32=False,
        has_own_lm_head=True,
    )
    rows = mx.ones((1, 3, 128), dtype=mx.bfloat16)
    head = nn.Linear(128, 4096, bias=False)
    head.set_dtype(mx.bfloat16)
    host = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=None),
        training=False,
        dfly=SimpleNamespace(cfg=cfg, lm_head=head, block_hidden=lambda *args: rows),
    )
    monkeypatch.setattr(mx, "device_info", lambda: {"architecture": architecture})
    verify_dispatch._supported_gpu.cache_clear()
    try:
        assert verify_dispatch._supported_gpu() is verify
        result = _dfly_block(host, None, None, 0, [], 3)
        if batched and mx.default_device() == mx.gpu:
            assert isinstance(result, tuple)
            assert mx.array_equal(result[1][:, 0], head(rows[:, 0]))
        else:
            assert result is rows
    finally:
        verify_dispatch._supported_gpu.cache_clear()


def test_draft_can_use_bf16_with_fp32_target():
    class Host:
        config = SimpleNamespace(tie_word_embeddings=False, enable_lm_head_fp32=True)
        lm_head = nn.Linear(8, 16, bias=False)
        model = SimpleNamespace(embed_tokens=None)
        dfly = SimpleNamespace(
            cfg=SimpleNamespace(
                sample_from_anchor=True,
                enable_lm_head_fp32=False,
                enable_hidden_correction=False,
                enable_logit_correction=True,
                has_own_lm_head=False,
            ),
            correct_logits=lambda *args: args[-1],
        )
        project = LanguageModel.project

    host = Host()
    host.lm_head.weight = host.lm_head.weight.astype(mx.bfloat16)
    block = mx.ones((1, 2, 8), dtype=mx.bfloat16)
    logits = LanguageModel.dspark_step_logits(host, block, 0, mx.array([1]))
    assert logits.dtype == mx.bfloat16
    assert host.project(block[:, 0]).dtype == mx.float32


def test_private_head_does_not_use_target_projection():
    cfg = SimpleNamespace(
        sample_from_anchor=True,
        has_own_lm_head=True,
        enable_lm_head_fp32=False,
        enable_hidden_correction=False,
        enable_logit_correction=False,
    )
    draft = SimpleNamespace(cfg=cfg, lm_head=nn.Linear(2, 3, bias=False))
    draft.lm_head.weight = mx.ones((3, 2))
    host = SimpleNamespace(dfly=draft, model=SimpleNamespace(embed_tokens=None))
    result = LanguageModel.dspark_step_logits(
        host, mx.ones((1, 1, 2)), 0, mx.array([0])
    )
    assert mx.array_equal(result, mx.full((1, 3), 2.0))


@pytest.mark.parametrize("layer", [0, 1])
def test_seven_slot_preparation_matches_rolled_back_forward(monkeypatch, layer):
    from omlx.patches.hy_v4 import language

    monkeypatch.setattr(language.verify_dispatch, "_supported_gpu", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    cfg = SimpleNamespace(
        block_size=8,
        sample_from_anchor=True,
        enable_logit_correction=False,
        kv_layers=[layer],
        index_layers=[layer],
    )
    keys = mx.arange(2060).reshape(1, 1, -1, 1)
    # A sliding first layer's ring cursor is not the sparse history length.
    cache = [SimpleNamespace(offset=2060, _idx=1024)] * layer
    cache.append(SimpleNamespace(offset=2060, keys=keys, values=keys))
    topk = mx.broadcast_to(mx.arange(12, 2060), (1, 1, 8, 2048))
    hidden = mx.arange(8).reshape(1, 8, 1).astype(mx.bfloat16)
    anchor = mx.array([3])

    def capture(embed, h, token, start, histories, width):
        return width, h, token, mx.array(start).reshape(-1), *histories[0]

    host = SimpleNamespace(
        dfly=SimpleNamespace(cfg=cfg, block_hidden=capture),
        training=False,
        config=SimpleNamespace(dspark_block_size=7),
        _dfly_cache=cache,
        layers=[None] * layer
        + [SimpleNamespace(self_attn=SimpleNamespace(_captured_topk=topk))],
        _position_delta=SimpleNamespace(value=None),
        model=SimpleNamespace(embed_tokens=None),
    )
    prepare = LanguageModel.dspark_prepare_block
    assert prepare(host, cache, hidden, mx.array([4]), anchor, 7, 8) is None
    for depth in (1, 5, 7):
        for row in (0, 4, 7):
            cache[layer].offset = 2060
            prepared = prepare(host, cache, hidden, mx.array([row]), anchor, 7, depth)
            assert prepared is not None
            cache[layer].offset -= 7 - row
            regular, _ = LanguageModel.dspark_forward(
                host, hidden[:, : row + 1], anchor, draft_length=depth
            )
            fast = prepared()
            assert fast[0] == regular[0] == depth
            assert fast[3].item() == regular[3].item() == 2060 - 7 + row
            for actual, expected in zip(fast[1:], regular[1:]):
                assert mx.array_equal(actual, expected)
