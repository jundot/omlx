# SPDX-License-Identifier: Apache-2.0
import importlib
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_map
from mlx_vlm.speculative.cache_state import start_speculative_cache
from test_mlx_lm_mtp_patch import _adapter, generate
from test_mlx_vlm_qwen4_exp_compat import _disk_ple

import omlx.patches.mlx_lm_mtp as mlx_lm_mtp
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch
from omlx.patches.qwen35_gdn_prework import apply_qwen35_gdn_prework_patch
from omlx.patches.qwen35_verify_qmm import set_verify_qmm_armed
from omlx.utils.sampling import make_sampler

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
        vocab_size=256,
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
            # The indexer shares the attention RoPE. Keep its rotary width
            # below the 32-wide index head when the sparse bank first fills.
            "mrope_section": [3, 3, 2],
            "rope_theta": 10_000,
            "partial_rotary_factor": 0.25,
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
        vocab_size=256,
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
        elif isinstance(c, language.QSAQuantizedKVCache):
            out.extend(a[..., : c.offset, :] for a in (*c.keys, *c.values))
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

    script = [(t + (i % 3 == 0)) % 256 for i, t in enumerate(expected)] + [0] * 8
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


@pytest.fixture
def adaptive_disk_head(model, tmp_path, monkeypatch):
    monkeypatch.setattr(mlx_lm_mtp, "_MTP_ACTIVE", True)
    monkeypatch.setattr(mlx_lm_mtp, "_MTP_DEPTH", 3)
    monkeypatch.setattr(mlx_lm_mtp, "_MTP_DEPTH_FIXED", False)
    monkeypatch.setattr(bg, "_COARSE_MIN_VOCAB", 1)
    mx.random.seed(3947)

    class Owner:
        mtp = language.Qwen4ExpMTPModule(model.args)

    owner = Owner()
    owner.mtp.update(tree_map(lambda x: x.astype(mx.bfloat16), owner.mtp.parameters()))
    owner.mtp.eval()
    model.bind_mtp_owner(owner)
    emb = model.model.layers[1].ple.ple_embedding
    old = emb.ngram_embedding
    table, _ = _disk_ple(
        tmp_path, shards=len(old.shard_sizes), rows=old.shard_sizes[0], dims=old.dims
    )
    try:
        assert table.shard_sizes == old.shard_sizes
        emb.ngram_embedding = table
        yield _adapter(model)
    finally:
        emb.ngram_embedding = old
        table.close()


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_adaptive_disk_drafts_keep_the_confirmed_prefix(
    adaptive_disk_head, model, monkeypatch, depth
):
    adapter = adaptive_disk_head
    prompt = [5, 9, 11, 20, 7, 33, 41, 2, 90, 13]
    model._omlx_mtp_decode_enabled = False
    expected = generate(adapter, [prompt], [40])[0][0]
    model._omlx_mtp_decode_enabled = True
    original = bg._run_verify_cycle_chain
    queue = bg._queue_lazy_cycle
    proposals, queued = [], []

    def record(batch, state, *args):
        proposal = queue(batch, state, *args)
        queued.append(proposal.base)
        assert proposal.front is None
        return proposal

    def cycle(batch, state, **kw):
        ctrl = state.controller
        ctrl._warmup.clear()
        ctrl.probe_left = 0
        ctrl.cur = depth
        pos = batch._num_tokens[0]
        targets = expected[pos : pos + depth]
        if len(targets) == depth and not state.copy_drafts:
            # Exercise a rejection at each position and a full acceptance.
            accept = len(proposals) % (depth + 1)
            if accept < depth:
                targets[accept] = (targets[accept] + 1) % 256
            state.drafts = mx.array(targets, dtype=mx.uint32)
            estimate = 0 if len(proposals) % 5 == 4 else accept
            if not proposals:
                estimate = depth  # First cycle rejects a predicted full window.
            confidence = mx.array(
                [0.99 if j < estimate else 0.01 for j in range(depth)]
            )
            state.draft_confidence = state.drafts, confidence
        original(batch, state, **kw)
        proposals.append(
            (state.hist_offset, state.mtp_cache[0].offset, state.drafts.tolist())
        )

    monkeypatch.setattr(bg, "_run_verify_cycle_chain", cycle)
    monkeypatch.setattr(bg, "_queue_lazy_cycle", record)
    with monkeypatch.context() as ref:
        ref.setattr(bg, "_lazy_cycle_ready", lambda *_: False)
        ref.setattr(bg, "_can_predict_prefix", lambda *_: False)
        assert generate(adapter, [prompt], [40])[0][0] == expected
    want = list(proposals)
    proposals.clear()
    assert generate(adapter, [prompt], [40])[0][0] == expected
    assert queued
    assert proposals == want


def test_adaptive_disk_drafts_discard_the_uncommitted_head(
    adaptive_disk_head, model, monkeypatch
):
    adapter = adaptive_disk_head
    prompt = [5, 9, 11, 20, 7, 33, 41, 2, 90, 13]
    model._omlx_mtp_decode_enabled = False
    expected = generate(adapter, [prompt], [21])[0][0]
    model._omlx_mtp_decode_enabled = True
    run = bg._run_verify_cycle_chain
    discard = bg._discard_lazy_cycle
    offsets = []
    injected = False

    def limit(batch, state, **kw):
        nonlocal injected
        if not injected:
            injected = True
            state.controller._warmup.clear()
            state.controller.cur = 3
            pos = batch._num_tokens[0]
            tokens = expected[pos : pos + 3]
            tokens[1] = (tokens[1] + 1) % 256
            state.drafts = mx.array(tokens, dtype=mx.uint32)
            state.draft_confidence = state.drafts, mx.array([0.99, 0.01, 0.75])
        return run(batch, state, **kw)

    def cancel(state, lazy):
        discard(state, lazy)
        offsets.append((state.mtp_cache[0].offset, lazy.base))

    monkeypatch.setattr(adapter, "mtp_clamp_accept", lambda *_: 0, raising=False)
    monkeypatch.setattr(bg, "_run_verify_cycle_chain", limit)
    monkeypatch.setattr(bg, "_discard_lazy_cycle", cancel)
    assert generate(adapter, [prompt], [21])[0][0] == expected
    assert offsets and all(actual == base for actual, base in offsets)


def test_draft_winner_tracks_the_exact_candidate_argmax():
    n = bg._COARSE_GREEDY_CANDIDATES
    ids = mx.arange(n - 1, -1, -1, dtype=mx.int32)[None]
    for values in (
        [1.0] * n,
        [0.0] * 62 + [7.5, 0.5, 7.5] + [0.0] * (n - 65),
        [-1000.0] * (n - 1) + [1000.0],
        [float("nan")] + [3.0] * (n - 1),
        [3.0] * (n - 2) + [float("nan")] * 2,
        [0.0] * (n - 4) + [float("inf")] * 4,
    ):
        logits = mx.array([values], dtype=mx.float32)
        actual, probability = bg._draft_winner()(
            inputs=[ids, logits],
            template=[("N", n)],
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(1,), (1,)],
            output_dtypes=[mx.uint32, mx.float32],
        )
        assert actual.item() == mx.take(ids, mx.argmax(logits)).item()
        if mx.all(mx.isfinite(logits)).item():
            expected = mx.max(mx.softmax(logits, axis=-1)).item()
            assert abs(probability.item() - expected) < 1e-6
        else:
            assert probability.item() == 0


def test_draft_prefix_forecast_accounts_for_first_mismatch():
    assert bg._likely_prefix(mx.array([0.01, 0.99, 0.99])) == 0
    assert bg._likely_prefix(mx.array([0.99, 0.05, 0.99])) == 1
    assert bg._likely_prefix(mx.array([0.99, 0.98, 0.05])) == 2
    assert bg._likely_prefix(mx.array([0.99, 0.98, 0.97])) == 3


@pytest.mark.parametrize("index_only", [False, True])
def test_aborted_prefix_prediction_restores_head_offset(monkeypatch, index_only):
    cache = language.QSAKVCache()
    states = mx.ones((1, 1, 2, 16))
    keys = mx.ones((1, 2, 16))
    cache.update_and_fetch(states, states)
    cache.update_indexer(keys, mx.array([[0, 1]]))
    state = bg._MtpState(
        uid=1,
        mtp_cache=[cache],
        hist_offset=2,
        drafts=mx.array([7], dtype=mx.uint32),
        controller=bg._DepthController(3),
    )
    state.draft_confidence = state.drafts, mx.array([0.99])

    def fail(batch, drafted, *args, **kwargs):
        temporary = drafted.mtp_cache[0]
        temporary.update_indexer(keys, mx.array([[2, 3]]))
        temporary.pooled_indexer_keys(2, lambda x: x, lambda x, pos: x)
        assert temporary._pooled_index_offset == 2
        if not index_only:
            temporary.update_and_fetch(states, states)
        raise RuntimeError("interrupted draft")

    monkeypatch.setattr(bg, "_chain_next_drafts", fail)
    with pytest.raises(RuntimeError, match="interrupted draft"):
        bg._queue_lazy_cycle(
            None,
            state,
            mx.zeros((1, 2, 16)),
            mx.array([1]),
            mx.array([1]),
            mx.array([8]),
            1,
        )
    assert cache.offset == cache._index_offset == state.hist_offset == 2
    assert cache._pooled_index_offset == 1
    assert cache.index_position_ids.tolist() == [[0, 1]]


def test_changing_depth_keeps_each_real_draft_and_qsa_prefix(
    adaptive_disk_head, model, monkeypatch
):
    model._omlx_mtp_decode_enabled = True
    prompt = [5, 9, 11, 20, 7, 33, 41, 2, 90, 13]
    run = bg._run_verify_cycle_chain
    queue = bg._queue_lazy_cycle
    records, queued = [], []

    def record(*args):
        proposal = queue(*args)
        if proposal is not None:
            queued.append(proposal.predicted)
        return proposal

    def cycle(batch, state, **kwargs):
        # Keep actual proposals, including the tail built after host confirmation.
        ctrl = state.controller
        ctrl._warmup.clear()
        ctrl.probe_left = 0
        ctrl.cur = (1, 3, 1, 1, 2, 3)[len(records) % 6]
        run(batch, state, **kwargs)
        length = state.hist_offset
        cache = state.mtp_cache[0]
        keys, values, index, positions = cache.state
        records.append(
            (
                state.drafts.tolist(),
                length,
                cache.offset,
                cache._index_offset,
                keys[:, :, :length].tolist(),
                values[:, :, :length].tolist(),
                index[:, :length].tolist(),
                positions[..., :length].tolist(),
            )
        )

    monkeypatch.setattr(bg, "_queue_lazy_cycle", record)
    monkeypatch.setattr(bg, "_run_verify_cycle_chain", cycle)
    with monkeypatch.context() as ref:
        ref.setattr(bg, "_can_predict_prefix", lambda *_: False)
        expected = generate(adaptive_disk_head, [prompt], [32])[0][0]
    assert not queued
    first = list(records)
    records.clear()
    assert generate(adaptive_disk_head, [prompt], [32])[0][0] == expected
    assert queued and len(records) >= 6
    assert records == first


def test_adaptive_prefix_prediction_respects_current_request(
    adaptive_disk_head, monkeypatch
):
    batch = SimpleNamespace(
        model=adaptive_disk_head,
        uids=[3],
        max_tokens=[40],
        _num_tokens=[2],
        tokens=[[2, 8, 12]],
        samplers=[None],
        fallback_sampler=None,
        logits_processors=[[]],
    )
    ctrl = bg._DepthController(3)
    ctrl._warmup.clear()
    ctrl.probe_left = 0
    ctrl.cur = 1
    state = bg._MtpState(
        uid=3,
        controller=ctrl,
        mtp_cache=[language.QSAKVCache()],
        drafts=mx.array([33], dtype=mx.uint32),
    )
    state.draft_confidence = state.drafts, mx.array([0.99])

    def ready():
        return bg._lazy_cycle_ready(batch, state, object(), 1)

    assert ready()
    for obj, key, value in (
        (state, "shares_rows", True),
        (state, "batch_rows", 2),
        (state, "verifies_alone", False),
        (state, "copy_drafts", True),
        (state, "drafts", mx.array([33], dtype=mx.uint32)),
        (state, "draft_confidence", (state.drafts, mx.array([0.6, 0.9]))),
        (ctrl, "probe_left", 1),
        (batch, "uids", [4]),
        (batch, "max_tokens", [4]),
        (batch, "samplers", [SimpleNamespace(temp=0.8)]),
        (batch, "logits_processors", [[object()]]),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, value)
            assert not ready(), key
    monkeypatch.setattr(batch.model, "_omlx_mtp_commit_align", 4, raising=False)
    assert not ready()


def _segmented_forward(lm, window, caches, selector=None, **kwargs):
    set_verify_qmm_armed(True, row_exact=True)
    try:
        if selector is None:
            return lm(window, cache=caches, return_hidden=True, **kwargs)
        with lm.mtp_verify_segments(selector):
            return lm(window, cache=caches, return_hidden=True, **kwargs)
    finally:
        set_verify_qmm_armed(False)


def _same_prefix(lm, left, right):
    assert _same(_arrays(left), _arrays(right))
    a, b = (cache[lm.model.fa_idx] for cache in (left, right))
    assert (a.offset, a._index_offset, a._pooled_index_offset) == (
        b.offset,
        b._index_offset,
        b._pooled_index_offset,
    )
    assert _same(list(a.state[2:]), list(b.state[2:]))
    if a._pooled_index_offset:
        assert _same(
            [a._pooled_index_keys[:, : a._pooled_index_offset]],
            [b._pooled_index_keys[:, : b._pooled_index_offset]],
        )


@pytest.mark.parametrize("keep, accepted", [(1, 0), (1, 1), (2, 2)])
def test_ple_suffix_matches_the_same_short_verify(
    model, adaptive_disk_head, monkeypatch, keep, accepted
):
    window = mx.array([[17, 23, 31, 44]])
    reference, split = _prefilled(model), _prefilled(model)
    expected = _segmented_forward(model, window[:, : keep + 1], reference)
    if expected.gdn_states is not None:
        model.rollback_speculative_cache(
            reference, expected.gdn_states, accepted, keep + 1
        )

    widths = []
    layer = language.Qwen4ExpDecoderLayer
    run = layer.__call__

    def record(self, x, *args, **kwargs):
        widths.append(x.shape[1])
        return run(self, x, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(layer, "__call__", record)
        got = _segmented_forward(model, window, split, lambda: keep)
    assert widths == [4, 4] + [keep + 1] * 3
    assert _same(
        [got.logits, *got.hidden_states], [expected.logits, *expected.hidden_states]
    )
    model.rollback_speculative_cache(split, got.gdn_states, accepted, keep + 1)
    _same_prefix(model, split, reference)
    following = mx.array([[50, 61]])
    a, b = (_segmented_forward(model, following, c) for c in (reference, split))
    assert _same([a.logits], [b.logits])
    for caches, out in ((reference, a), (split, b)):
        model.rollback_speculative_cache(caches, out.gdn_states, 0, 2)
    _same_prefix(model, split, reference)


@pytest.mark.parametrize("layer_index", [1, 3])
def test_interrupted_ple_verify_restores_both_segments(
    model, adaptive_disk_head, monkeypatch, layer_index
):
    cache, reference = _prefilled(model), _prefilled(model)
    layer = language.Qwen4ExpDecoderLayer
    run = layer.__call__

    def interrupt(self, *args, **kwargs):
        result = run(self, *args, **kwargs)
        if self is model.model.layers[layer_index]:
            raise RuntimeError("interrupted verify")
        return result

    with monkeypatch.context() as mp:
        mp.setattr(layer, "__call__", interrupt)
        with pytest.raises(RuntimeError, match="interrupted verify"):
            _segmented_forward(model, mx.array([[2, 9, 13, 21]]), cache, lambda: 1)
    assert not any(getattr(c, "is_speculating", False) for c in cache)
    assert cache[1]._qwen4_exp_ple_speculative_state is None
    _same_prefix(model, cache, reference)


def test_adaptive_pruning_across_the_sparse_attention_boundary(
    adaptive_disk_head, model, monkeypatch
):
    prompt = [5, 9, 11, 20, 7, 33, 41, 2, 90, 13]
    model._omlx_mtp_decode_enabled = False
    expected = generate(adaptive_disk_head, [prompt], [80])[0][0]
    model._omlx_mtp_decode_enabled = True
    monkeypatch.setattr(bg._DepthController, "should_exit", lambda self: False)
    run = bg._run_verify_cycle_chain
    projections = bg._call_backbone_captured
    seen = []
    dropped = []
    signals = [(0.01, 0.9, 0.9), (0.99, 0.01, 0.9), (0.99, 0.99, 0.01), (0.99,) * 3]

    def record(*args, **kwargs):
        result = projections(*args, **kwargs)
        seen.append((args[1].shape[1], result[0].shape[1]))
        return result

    def vary(batch, state, **kwargs):
        ctrl = state.controller
        ctrl._warmup.clear()
        ctrl.probe_left, ctrl.cur = 0, 3
        ctrl.t = {0: 14.0, 1: 18.0, 2: 21.0, 3: 24.0}
        ctrl.t_age = dict.fromkeys(ctrl.t, 0.0)
        if state.drafts.size == 3 and not state.copy_drafts:
            scores = mx.array(signals[len(dropped) % len(signals)])
            state.draft_confidence = (state.drafts, scores)
        run(batch, state, **kwargs)
        dropped.append(state.stats.skipped_drafts)

    monkeypatch.setattr(bg, "_run_verify_cycle_chain", vary)
    monkeypatch.setattr(bg, "_call_backbone_captured", record)
    assert generate(adaptive_disk_head, [prompt], [80])[0][0] == expected
    assert {(4, 4), (4, 3), (4, 2)} <= set(seen)
    assert dropped[-1] == sum(requested - kept for requested, kept in seen)


def test_ple_masked_verify_keeps_all_rows(model, adaptive_disk_head, monkeypatch):
    ref, trial = _prefilled(model), _prefilled(model)
    window = mx.array([[3, 5, 7, 9]])
    monkeypatch.setattr(
        language.q35_language,
        "_create_qwen3_5_ssm_mask",
        lambda x, cache: mx.ones(x.shape[:2], dtype=mx.bool_),
    )
    expected = _segmented_forward(model, window, ref)
    got = _segmented_forward(model, window, trial, lambda: pytest.fail("masked"))
    assert _same([expected.logits], [got.logits])
    for cache, out in ((ref, expected), (trial, got)):
        model.rollback_speculative_cache(cache, out.gdn_states, 2, 4)
    _same_prefix(model, trial, ref)


def test_ple_abort_while_selecting_width(model, adaptive_disk_head):
    ref, trial = _prefilled(model), _prefilled(model)
    window = mx.array([[3, 5, 7, 9]])

    def fail():
        raise ArithmeticError("interrupted between segments")

    with pytest.raises(ArithmeticError, match="between segments"):
        _segmented_forward(model, window, trial, fail)
    _same_prefix(model, trial, ref)
    assert not any(getattr(c, "is_speculating", False) for c in trial)
    assert trial[1]._qwen4_exp_ple_speculative_state is None


@pytest.mark.parametrize("quantized", [False, True])
def test_ple_abort_between_qsa_index_and_kv(
    model, adaptive_disk_head, monkeypatch, quantized
):
    ref, trial = _prefilled(model), _prefilled(model)
    window = mx.array([[3, 5, 7, 9]])
    index = model.model.fa_idx
    if quantized:
        for cache in (ref, trial):
            cache[index] = cache[index].to_quantized()
    cache_type = type(trial[index])
    update = cache_type.update_indexer

    def interrupt(self, *args, **kwargs):
        update(self, *args, **kwargs)
        raise ArithmeticError("index updated before K/V")

    with monkeypatch.context() as mp:
        mp.setattr(cache_type, "update_indexer", interrupt)
        with pytest.raises(ArithmeticError, match="index updated"):
            _segmented_forward(model, window, trial, lambda: 1)
    _same_prefix(model, trial, ref)
    a, b = (_segmented_forward(model, window, cache) for cache in (ref, trial))
    assert _same([a.logits], [b.logits])
    for cache, out in ((ref, a), (trial, b)):
        model.rollback_speculative_cache(cache, out.gdn_states, 2, 4)
    _same_prefix(model, trial, ref)


def test_ple_suffix_with_explicit_positions(model, adaptive_disk_head):
    ref, trial = _prefilled(model), _prefilled(model)
    window = mx.array([[17, 23, 31, 44]])
    positions = mx.array([[[10, 11, 12, 13]], [[20, 21, 22, 23]], [[1, 2, 3, 4]]])
    expected = _segmented_forward(
        model, window[:, :2], ref, position_ids=positions[..., :2]
    )
    got = _segmented_forward(model, window, trial, lambda: 1, position_ids=positions)
    assert _same(
        [expected.logits, *expected.hidden_states], [got.logits, *got.hidden_states]
    )
    for cache, out in ((ref, expected), (trial, got)):
        model.rollback_speculative_cache(cache, out.gdn_states, 1, 2)
    _same_prefix(model, trial, ref)


@pytest.mark.parametrize("top_k, seed", [(20, 127), (3, 53), (32, 414)])
def test_prepared_candidates_do_not_consume_a_draw(
    adaptive_disk_head, model, monkeypatch, top_k, seed
):
    model._omlx_mtp_decode_enabled = True
    prompt = [5, 9, 11, 20, 7, 33, 41, 2, 90, 13]
    run = bg._run_verify_cycle_chain
    queue = bg._queue_lazy_cycle
    discard = bg._discard_lazy_cycle
    proposed, discarded = [], []
    # Construct any quantized copies before resetting either request's RNG.
    assert bg._coarse_draft_head(adaptive_disk_head) is not None
    monkeypatch.setattr(bg._DepthController, "should_exit", lambda self: False)

    def predict(*args, **kwargs):
        result = queue(*args, **kwargs)
        if result is not None:
            proposed.append(result.predicted)
        return result

    def drop(*args, **kwargs):
        discarded.append(True)
        return discard(*args, **kwargs)

    def measure():
        snapshots = []

        def step(batch, state, **kwargs):
            ctrl = state.controller
            ctrl._warmup.clear()
            ctrl.probe_left = 0
            ctrl.cur = (3, 3, 1, 2, 1, 2, 3)[len(snapshots) % 7]
            ctrl.t = {0: 14.0, 1: 18.0, 2: 21.0, 3: 24.0}
            ctrl.t_age = dict.fromkeys(ctrl.t, 0.0)
            run(batch, state, **kwargs)
            cache = state.mtp_cache[0]
            length = state.hist_offset
            keys, values, index, positions = cache.state
            q = state.draft_accept_lps
            rows = [
                state.drafts,
                state.next_main,
                keys[:, :, :length],
                values[:, :, :length],
                index[:, :length],
                positions[..., :length],
            ]
            if isinstance(q, bg.SparseDraftQ):
                rows.extend((q.ids, q.logq))
            mx.eval(rows)
            snapshots.append((length, cache.offset, cache._index_offset, rows))

        sampler = make_sampler(temp=1.0, top_k=top_k, top_p=0.95)
        with monkeypatch.context() as mp:
            mp.setattr(bg, "_run_verify_cycle_chain", step)
            mx.random.seed(seed)
            outputs, _ = generate(
                adaptive_disk_head, [prompt], [80], samplers=[sampler]
            )
            following = mx.random.uniform(shape=(7,)).tolist()
        return outputs[0], following, snapshots

    monkeypatch.setattr(bg, "_queue_lazy_cycle", predict)
    monkeypatch.setattr(bg, "_discard_lazy_cycle", drop)
    with monkeypatch.context() as mp:
        mp.setattr(bg, "_lazy_cycle_ready", lambda *_: False)
        mp.setattr(bg._SampleTail, "guarded", lambda self: self.drafts.size)
        expected, after, history = measure()
    assert not proposed
    monkeypatch.setattr(bg._SampleTail, "choose", lambda self: self.drafts.size - 1)
    actual, sampled_after, sampled_history = measure()
    assert 0 < len(discarded) < len(proposed)
    assert (actual, sampled_after) == (expected, after)
    assert len(sampled_history) == len(history)
    for reference, sample in zip(history, sampled_history):
        assert sample[:3] == reference[:3]
        assert _same(sample[3], reference[3])


def test_aborted_sampled_projection_restores_history(
    model, adaptive_disk_head, monkeypatch
):
    model._omlx_mtp_decode_enabled = True
    prompt = [5, 9, 11, 20, 7, 33, 41, 2, 90, 13]
    chain = bg._chain_next_drafts
    run = bg._run_verify_cycle_chain
    pending = []

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted candidate draw")

    def interrupt(batch, state, *args, **kwargs):
        if kwargs.get("prepared_head") is not None:
            pending.append((state, state.hist_offset))
            with monkeypatch.context() as mp:
                mp.setattr(bg, "_sample_candidates_fused", fail)
                return chain(batch, state, *args, **kwargs)
        return chain(batch, state, *args, **kwargs)

    def step(batch, state, **kwargs):
        ctrl = state.controller
        ctrl._warmup.clear()
        ctrl.probe_left = 0
        ctrl.cur = 3
        return run(batch, state, **kwargs)

    monkeypatch.setattr(bg, "_chain_next_drafts", interrupt)
    monkeypatch.setattr(bg, "_run_verify_cycle_chain", step)
    monkeypatch.setattr(bg._DepthController, "should_exit", lambda self: False)
    sampler = make_sampler(temp=1.0, top_k=20, top_p=0.95)
    mx.random.seed(127)
    with pytest.raises(RuntimeError, match="interrupted candidate draw"):
        generate(adaptive_disk_head, [prompt], [80], samplers=[sampler])
    [(state, base)] = pending
    cache = state.mtp_cache[0]
    assert cache.offset == cache._index_offset == state.hist_offset == base


@pytest.mark.parametrize("predicted", [True, False])
def test_second_draft_after_two_complete_verifications(
    model, adaptive_disk_head, monkeypatch, predicted
):
    prompt = [5, 9, 11, 20, 7, 33, 41, 2, 90, 13]
    model._omlx_mtp_decode_enabled = False
    expected = generate(adaptive_disk_head, [prompt], [40])[0][0]
    model._omlx_mtp_decode_enabled = True
    run = bg._run_verify_cycle_chain
    following = []

    def step(batch, state, **kwargs):
        ctrl = state.controller
        ctrl._warmup.clear()
        ctrl.cur, ctrl.probe_left = 1, 0
        ctrl.t = {0: 14.0, 1: 18.0, 2: 21.0, 3: 24.0}
        ctrl.t_age = dict.fromkeys(ctrl.t, 0.0)
        pos = batch._num_tokens[0]
        accepted = len(following) % 3 != 2
        if len(following) == 8:
            assert state.drafts.size == 2
            state.draft_confidence = state.drafts, mx.ones((2,))
        elif len(following) < 8 and not state.copy_drafts and pos < len(expected):
            target = (expected[pos] + int(not accepted)) % 256
            state.drafts = mx.array([target], dtype=mx.uint32)
            state.draft_confidence = (
                state.drafts,
                mx.array([0.99 if predicted == accepted else 0.01]),
            )
        run(batch, state, **kwargs)
        following.append(state.drafts.size)

    monkeypatch.setattr(bg._DepthController, "should_exit", lambda self: False)
    monkeypatch.setattr(bg, "_run_verify_cycle_chain", step)
    assert generate(adaptive_disk_head, [prompt], [40])[0][0] == expected
    assert len(following) > 8
    assert following[:6] == [1, 2, 1, 1, 2, 1]


def test_interrupted_second_draft_restores_qsa_index(
    model, adaptive_disk_head, monkeypatch
):
    prompt = [5, 9, 11, 20, 7, 33, 41, 2, 90, 13]
    model._omlx_mtp_decode_enabled = False
    expected = generate(adaptive_disk_head, [prompt], [20])[0][0]
    model._omlx_mtp_decode_enabled = True
    run = bg._run_verify_cycle_chain
    update = language.QSAKVCache.update_indexer
    saved = []

    def step(batch, state, **kwargs):
        ctrl = state.controller
        ctrl._warmup.clear()
        ctrl.cur, ctrl.probe_left = 1, 0
        ctrl.previous_complete = True
        ctrl.t = {0: 14.0, 1: 18.0, 2: 21.0, 3: 24.0}
        ctrl.t_age = dict.fromkeys(ctrl.t, 0.0)
        pos = batch._num_tokens[0]
        state.drafts = mx.array([expected[pos]], dtype=mx.uint32)
        state.draft_confidence = (state.drafts, mx.array([0.99]))
        cache = state.mtp_cache[0]
        base = state.hist_offset

        def interrupt(self, *args, **kw):
            result = update(self, *args, **kw)
            if self is cache and cache.offset == base + 2:
                saved.append((state, base))
                raise RuntimeError("interrupted second draft")
            return result

        with monkeypatch.context() as mp:
            mp.setattr(language.QSAKVCache, "update_indexer", interrupt)
            return run(batch, state, **kwargs)

    monkeypatch.setattr(bg, "_lazy_cycle_ready", lambda *_: False)
    monkeypatch.setattr(bg, "_run_verify_cycle_chain", step)
    with pytest.raises(RuntimeError, match="interrupted second draft"):
        generate(adaptive_disk_head, [prompt], [20])
    [(state, base)] = saved
    cache = state.mtp_cache[0]
    assert cache.offset == cache._index_offset == state.hist_offset == base


def _sampled_verify_run(model, head, monkeypatch, stop_tokens=None, depth=2):
    model._omlx_mtp_decode_enabled = True
    run = bg._run_verify_cycle_chain
    prompt = [5, 9, 11, 20, 7, 33, 41, 2, 90, 13]

    def step(batch, state, **kwargs):
        ctrl = state.controller
        ctrl._warmup.clear()
        ctrl.probe_left, ctrl.cur = 0, depth
        ctrl.t = {0: 14.0, 1: 18.0, 2: 21.0, 3: 24.0}
        ctrl.t_age = dict.fromkeys(ctrl.t, 0.0)
        run(batch, state, **kwargs)

    sampler = make_sampler(temp=1.0, top_k=20, top_p=0.95)
    with monkeypatch.context() as mp:
        mp.setattr(bg._DepthController, "should_exit", lambda *_: False)
        mp.setattr(bg, "_run_verify_cycle_chain", step)
        mp.setattr(bg._SampleTail, "choose", lambda self: self.drafts.size - 1)
        # These seeds exercise full acceptance at the requested depth.
        mp.setattr(head, "_omlx_mtp_depth_seed", None, raising=False)
        mx.random.seed(22 if depth == 3 else 16)
        output, terminal = generate(
            head, [prompt], [96], samplers=[sampler], stop_tokens=stop_tokens
        )
        return (
            output[0],
            terminal[0].finish_reason,
            mx.random.uniform(shape=(5,)).tolist(),
        )


@pytest.mark.parametrize("position", [0, 1])
def test_delayed_bonus_honors_stop_inside_accepted_drafts(
    model, adaptive_disk_head, monkeypatch, position
):
    assert bg._coarse_draft_head(adaptive_disk_head, greedy=False) is not None
    call = bg._sample_last_row
    positions = []

    def record(batch, *args):
        positions.append(batch._num_tokens[0])
        return call(batch, *args)

    def fail(*args, **kwargs):
        pytest.fail("unexpected bonus or cache rebuild at a stop")

    monkeypatch.setattr(bg, "_reconcile_mtp_to_standard", fail)
    with monkeypatch.context() as mp:
        mp.setattr(bg, "_sample_last_row", record)
        tokens, _, _ = _sampled_verify_run(model, adaptive_disk_head, mp)
    assert positions
    end = positions[0] + position + 1
    stop = [tokens[:end]]
    with monkeypatch.context() as mp:
        mp.setattr(bg._SampleTail, "guarded", lambda self: self.drafts.size)
        expected = _sampled_verify_run(model, adaptive_disk_head, mp, stop)
    monkeypatch.setattr(bg, "_sample_last_row", fail)
    actual = _sampled_verify_run(model, adaptive_disk_head, monkeypatch, stop)
    assert actual == expected
    assert actual[:2] == (stop[0], "stop")


@pytest.mark.parametrize(
    "depth, stage",
    [
        (2, "mid_commit"),
        (3, "mid_commit"),
        (2, "after_forward"),
        (3, "after_forward"),
        (2, "device"),
        (2, "oom"),
        (3, "persistent"),
    ],
)
def test_delayed_bonus_failure_preserves_confirmed_tokens(
    model, adaptive_disk_head, monkeypatch, depth, stage
):
    assert bg._coarse_draft_head(adaptive_disk_head, greedy=False) is not None

    def generate_once():
        return _sampled_verify_run(model, adaptive_disk_head, monkeypatch, depth=depth)

    expected = generate_once()
    original = bg._sample_last_row
    backbone = bg._call_backbone
    entries, forwards = [], []

    def no_history(*args):
        pytest.fail("a single verify failure must not re-prefill the prompt")

    def trigger(batch, state, tx, width, *args):
        if entries or width != depth:
            return original(batch, state, tx, width, *args)
        index = batch._num_tokens[0]
        accepted = state.drafts.tolist()
        assert expected[0][index : index + width] == accepted
        entries.append((index, accepted, batch.tokens[0][-1]))

        def interrupt(*args):
            assert not tx.suffix.active
            if stage == "device":
                raise RuntimeError("Command buffer execution failed")
            if stage == "oom":
                raise RuntimeError("Insufficient Memory")
            raise ValueError("interrupted prefix commit")

        def forward(model, inputs, cache, **kwargs):
            result = backbone(model, inputs, cache, **kwargs)
            forwards.append(inputs.tolist()[0])
            if stage == "persistent" or (
                stage == "after_forward" and len(forwards) == 1
            ):
                raise RuntimeError("interrupted final row")
            return result

        with monkeypatch.context() as mp:
            if stage not in ("after_forward", "persistent"):
                mp.setattr(tx.prefix, "commit", interrupt)
            mp.setattr(bg, "_call_backbone", forward)
            return original(batch, state, tx, width, *args)

    monkeypatch.setattr(bg, "_rebuild_singleton_cache", no_history)
    monkeypatch.setattr(bg, "_sample_last_row", trigger)
    fatal = {
        "device": "Command buffer execution failed",
        "oom": "Insufficient Memory",
        "persistent": "interrupted final row",
    }
    if stage in fatal:
        with pytest.raises(RuntimeError, match=fatal[stage]):
            generate_once()
        assert entries
        assert len(forwards) == (2 if stage == "persistent" else 0)
        return

    actual = generate_once()
    [(index, accepted, anchor)] = entries
    assert actual[0][index : index + depth] == accepted
    assert forwards[-1] == [anchor, *accepted]
    assert len(forwards) == (2 if stage == "after_forward" else 1)
    assert actual == expected


@pytest.mark.parametrize("keep, fatal", [(0, False), (1, False), (0, True)])
def test_delayed_bonus_failure_after_rejection(
    model, adaptive_disk_head, monkeypatch, keep, fatal
):
    assert bg._coarse_draft_head(adaptive_disk_head, greedy=False) is not None
    expected = _sampled_verify_run(model, adaptive_disk_head, monkeypatch)
    previous = language._VerifySegments.commit
    sample = bg._sample_last_row

    def full_accept(*args):
        # A full delayed window also commits one fewer input than the
        # number of drafts. Only inject on an actual rejection here.
        with monkeypatch.context() as mp:
            mp.setattr(language._VerifySegments, "commit", previous)
            return sample(*args)

    interrupted, replayed = [], []
    backbone = bg._call_backbone

    def forward(model, inputs, cache, **kwargs):
        if interrupted and not replayed:
            replayed.append(inputs.tolist()[0])
        return backbone(model, inputs, cache, **kwargs)

    def fail(self, accepted):
        # Two drafts, with the last hidden row deferred. Fail only after
        # the suffix has committed, so the two segments disagree.
        if not interrupted and self.suffix.length == 2 and list(accepted) == [keep]:
            self.suffix.commit([keep + 1])
            interrupted.append(True)
            if fatal:
                raise RuntimeError("Command buffer execution failed")
            raise ValueError("partial commit after rejection")
        return previous(self, accepted)

    def no_history(*args):
        pytest.fail("unexpected full prompt rebuild")

    monkeypatch.setattr(bg, "_call_backbone", forward)
    monkeypatch.setattr(bg, "_sample_last_row", full_accept)
    monkeypatch.setattr(language._VerifySegments, "commit", fail)
    monkeypatch.setattr(bg, "_rebuild_singleton_cache", no_history)
    if fatal:
        with pytest.raises(RuntimeError, match="Command buffer execution failed"):
            _sampled_verify_run(model, adaptive_disk_head, monkeypatch)
        assert interrupted and not replayed
        return
    actual = _sampled_verify_run(model, adaptive_disk_head, monkeypatch)
    assert interrupted and len(replayed[0]) == keep + 1
    assert expected == actual


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("stage", ["suffix", "tail", "index"])
def test_ple_suffix_rewind_is_limited_to_last_verify(
    model, adaptive_disk_head, monkeypatch, quantized, stage, batched
):
    left, right = _prefilled(model), _prefilled(model)
    index = model.model.fa_idx
    # Include populated sparse attention blocks, in both KV formats.
    for cache in (left, right):
        mx.eval(model(mx.arange(62)[None], cache=cache).logits)
        if quantized:
            cache[index] = cache[index].to_quantized()
        if batched:
            cache[index] = cache[index].to_batch([0])

    indexer = model.model.layers[index].self_attn.indexer

    def pooled(caches):
        args = indexer.compress_ratio, indexer.k_layernorm, indexer._apply_rope
        if batched:
            return caches[index].row_pooled_indexer_keys(
                0, [0], *args, cache_tag=indexer
            )
        return caches[index].pooled_indexer_keys(*args, cache_tag=indexer)

    assert pooled(left).shape[1] > 0
    assert _same([pooled(left)], [pooled(right)])

    def check_prefix():
        assert _same([pooled(left)], [pooled(right)])
        if not batched:
            _same_prefix(model, left, right)
            return
        rows = []
        for caches in (left, right):
            row = caches.copy()
            row[index] = caches[index].extract(0)
            rows.append(row)
        _same_prefix(model, *rows)

    window = mx.array([[17, 23, 31, 44]])
    tx = _segmented_forward(model, window, right, lambda: 2).gdn_states
    if stage == "suffix":
        tx.suffix.commit([2])
    else:
        model.rollback_speculative_cache(right, tx, 2, 3)
        if stage == "index":
            kind = type(right[index])
            update = kind.update_indexer

            def fail(self, *args, **kwargs):
                update(self, *args, **kwargs)
                raise RuntimeError("interrupted final index")

            with monkeypatch.context() as mp:
                mp.setattr(kind, "update_indexer", fail)
                with pytest.raises(RuntimeError, match="interrupted final index"):
                    _segmented_forward(model, window[:, -1:], right)
        else:
            _segmented_forward(model, window[:, -1:], right)
    tx.rewind_window()
    check_prefix()
    with pytest.raises(RuntimeError, match="checkpoint"):
        tx.rewind_window()
    answers = []
    for cache in (left, right):
        r = _segmented_forward(model, window, cache)
        model.rollback_speculative_cache(cache, r.gdn_states, 3, 4)
        answers.append(r.logits)
    assert _same(answers[:1], answers[1:])
    check_prefix()


def test_ple_suffix_rewind_rejects_a_stale_generation(model, adaptive_disk_head):
    cache = _prefilled(model)
    x = mx.array([[17, 23, 31]])
    tx = _segmented_forward(model, x, cache, lambda: 1).gdn_states
    model.rollback_speculative_cache(cache, tx, 1, 2)
    next_tx = _segmented_forward(model, x, cache, lambda: 1).gdn_states
    with pytest.raises(RuntimeError, match="Stale recurrent"):
        tx.rewind_window()
    model.rollback_speculative_cache(cache, next_tx, 1, 2)
