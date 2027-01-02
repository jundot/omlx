# SPDX-License-Identifier: Apache-2.0
import importlib

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_map
from mlx_vlm.speculative.cache_state import start_speculative_cache
from test_mlx_lm_mtp_patch import _adapter, generate

import omlx.patches.mlx_lm_mtp as mlx_lm_mtp
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch
from omlx.patches.qwen35_gdn_prework import apply_qwen35_gdn_prework_patch
from omlx.patches.qwen35_verify_qmm import set_verify_qmm_armed

apply_mlx_vlm_qwen4_exp_compat_patch()
qwen4_exp = importlib.import_module("mlx_vlm.models.qwen4_exp")
language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


@pytest.fixture(scope="module")
def model():
    apply_qwen35_gdn_prework_patch()
    text = qwen4_exp.TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=256,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_value_heads=32,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_experts=8,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=64,
        moe_intermediate_size=64,
        rms_norm_eps=1e-6,
        vocab_size=128,
        max_position_embeddings=512,
        hc_count=4,
        hc_lowrank=64,
        layer_types=["linear_attention"] * 3 + ["full_attention", "linear_attention"],
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=64,
        indexer_compress_ratio=4,
        eos_token_id=1,
        output_gate_type="sigmoid",
        rope_parameters={
            "rope_type": "default",
            "mrope_section": [6, 5, 5],
            "rope_theta": 10_000,
            "partial_rotary_factor": 1.0,
        },
    )
    config = qwen4_exp.ModelConfig(
        text_config=text,
        vision_config=None,
        model_type="qwen4_exp",
        image_token_id=120,
        video_token_id=121,
        vision_start_token_id=118,
        vision_end_token_id=119,
        vocab_size=128,
    )
    mx.random.seed(3)
    lm = language.LanguageModel(text, config)
    lm.update(
        tree_map(
            lambda x: (
                x.astype(mx.bfloat16) if mx.issubdtype(x.dtype, mx.floating) else x
            ),
            lm.parameters(),
        )
    )
    nn.quantize(
        lm,
        group_size=64,
        bits=8,
        class_predicate=lambda path, m: (
            isinstance(m, nn.Linear)
            and m.weight.shape[-1] % 64 == 0
            and "ple" not in path
        ),
    )
    lm.eval()
    mx.eval(lm.parameters())
    return lm


def _arrays(cache):
    out = []
    for c in cache:
        if isinstance(c, language.ArraysCache):
            out += [x for x in c.cache if x is not None]
        else:
            out += [c.keys[..., : c.offset, :], c.values[..., : c.offset, :]]
    return out


def _same(a, b):
    mx.eval(a, b)
    return len(a) == len(b) and all(
        x.dtype == y.dtype and mx.array_equal(x, y).item() for x, y in zip(a, b)
    )


def _verify(lm, tokens, cache):
    set_verify_qmm_armed(True, row_exact=True)
    try:
        return lm(tokens, cache=cache).logits
    finally:
        set_verify_qmm_armed(False)


def _prefilled(lm):
    cache = lm.make_cache()
    mx.eval(lm(mx.array([[5, 9, 11, 20, 7, 33, 41, 2, 90, 13]]), cache=cache).logits)
    return cache


@pytest.mark.parametrize(
    "rows, accepted", [(2, 0), (2, 1), (4, 0), (4, 1), (4, 2), (4, 3)]
)
def test_front_equals_the_verify_after_the_host_commit(
    model, monkeypatch, rows, accepted
):
    window = mx.array([[17, 23, 31, 44]])[:, :rows]
    following = mx.array([[50, 61]])

    plain = _prefilled(model)
    transaction = start_speculative_cache(plain, rows)
    mx.eval(_verify(model, window, plain))
    model.rollback_speculative_cache(plain, transaction, accepted, rows)
    committed = [mx.array(x) for x in _arrays(plain)]
    transaction = start_speculative_cache(plain, 2)
    want = _verify(model, following, plain)
    mx.eval(want)
    model.rollback_speculative_cache(plain, transaction, 0, 2)

    cache = _prefilled(model)
    transaction = start_speculative_cache(cache, rows)
    _verify(model, window, cache)
    set_verify_qmm_armed(True, row_exact=True)
    try:
        front = model.mtp_verify_front(following, cache, mx.array([accepted]))
    finally:
        set_verify_qmm_armed(False)
    assert front is not None and len(front.caches) == 3
    model.rollback_speculative_cache(cache, transaction, accepted, rows)
    assert _same(_arrays(cache), committed)
    model.mtp_adopt_front(front, cache)
    assert _same(_arrays(cache), committed)

    transaction = start_speculative_cache(cache, 2)
    token = model.mtp_resume_front(front)
    try:
        ran = []
        layer = language.Qwen4ExpDecoderLayer
        run = layer.__call__
        monkeypatch.setattr(
            layer,
            "__call__",
            lambda self, *a, **k: ran.append(self) or run(self, *a, **k),
        )
        got = _verify(model, following, cache)
    finally:
        model.mtp_clear_front(token)
    assert ran == list(model.model.layers[3:])
    assert _same([got], [want])
    model.rollback_speculative_cache(cache, transaction, 0, 2)
    assert _same(_arrays(cache), _arrays(plain))


def test_a_front_is_ignored_when_the_cache_moved_on(model):
    cache = _prefilled(model)
    transaction = start_speculative_cache(cache, 2)
    _verify(model, mx.array([[17, 23]]), cache)
    front = model.mtp_verify_front(mx.array([[50, 61]]), cache, mx.array([1]))
    model.rollback_speculative_cache(cache, transaction, 1, 2)
    start_speculative_cache(cache, 2)
    assert not front.resumes(cache, 2)
    model.mtp_adopt_front(front, cache)
    start_speculative_cache(cache, 2)
    assert front.resumes(cache, 2)
    assert not front.resumes(cache, 3)


def test_offloaded_experts_get_no_front(model, monkeypatch):
    cache = _prefilled(model)
    start_speculative_cache(cache, 2)
    _verify(model, mx.array([[17, 23]]), cache)
    switch = type(model.model.layers[0].mlp.switch_mlp)
    monkeypatch.setattr(language, "OffloadSwitchGLU", switch)
    assert model.mtp_verify_front(mx.array([[50, 61]]), cache, mx.array([1])) is None


@pytest.mark.parametrize("depth, fixed", [(1, True), (2, False)])
def test_only_fixed_depth_one_resumes_fronts_and_keeps_greedy_output(
    model, monkeypatch, depth, fixed
):
    monkeypatch.setattr(mlx_lm_mtp, "_MTP_ACTIVE", True)
    monkeypatch.setattr(mlx_lm_mtp, "_MTP_DEPTH", depth)
    monkeypatch.setattr(mlx_lm_mtp, "_MTP_DEPTH_FIXED", fixed)
    monkeypatch.setattr(bg, "_COARSE_MIN_VOCAB", 1)

    class Owner:
        mtp = language.Qwen4ExpMTPModule(model.args)

    owner = Owner()
    owner.mtp.update(tree_map(lambda x: x.astype(mx.bfloat16), owner.mtp.parameters()))
    owner.mtp.eval()
    model.bind_mtp_owner(owner)
    adapter = _adapter(model)
    prompt = [5, 9, 11, 20, 7, 33, 41, 2, 90, 13]
    model._omlx_mtp_decode_enabled = False
    expected = generate(adapter, [prompt], [40])[0][0]
    model._omlx_mtp_decode_enabled = True

    script = [(t + (i % 3 == 0)) % 128 for i, t in enumerate(expected)] + [0] * 8
    draft_next = bg._chain_next_drafts

    def scripted(batch, state, hidden, committed, *args, row=None, **kwargs):
        draft_next(batch, state, hidden, committed, *args, row=row, **kwargs)
        kept = row if row is not None else committed.shape[0] - 1
        first = batch._num_tokens[0] + 1 + kept
        width = state.drafts.shape[0]
        state.drafts = mx.take(
            mx.array(script, dtype=mx.uint32), first + mx.arange(width)
        )

    resumed, uncommitted = [], []
    install = language._VerifyFront.install
    cycle = bg._run_verify_cycle_chain

    def traced(batch, state, **kwargs):
        cycle(batch, state, **kwargs)
        uncommitted.append(state.mtp_cache[0].offset - state.hist_offset)

    monkeypatch.setattr(bg, "_run_verify_cycle_chain", traced)
    monkeypatch.setattr(bg, "_chain_next_drafts", scripted)
    monkeypatch.setattr(
        language._VerifyFront,
        "install",
        lambda front, cache: resumed.append(front) or install(front, cache),
    )
    assert generate(adapter, [prompt], [40])[0][0] == expected
    assert bool(resumed) == fixed
    if fixed:
        assert set(uncommitted) == {0}
