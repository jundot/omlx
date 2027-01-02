"""Exercise CSA2 rollback and the shared DSpark generation loop."""

from dataclasses import replace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from test_deepseek_v41 import load_reference_weights, tiny

from omlx.oqh.trellis import TrellisExperts
from omlx.patches.deepseek_v41 import a8, language, mtp
from omlx.patches.deepseek_v41.language import LanguageModel
from omlx.patches.deepseek_v41.mtp import ConfidenceCut


def mtp_config(**kwargs):
    return tiny(
        preserve_mtp=True,
        n_mtp_layers=3,
        dspark_block_size=3,
        dspark_noise_token_id=2,
        dspark_target_layer_ids=(2, 3, 4),
        dspark_n_routed_experts=2,
        dspark_n_activated_experts=1,
        dspark_markov_rank=32,
        compress_ratios=(0, 2, 2, 1, 1, 0, 0, 0),
        **kwargs,
    )


# Packed cache slots as (bits, group_size): window KV, compressed KV, index keys.
_PACKED_SLOTS = {1: (8, 32), 2: (4, 16), 3: (4, 32)}


def _assert_packed_close(a, b, bits, group_size):
    """Packed KV of the verify block and of the shorter replay: equal scale
    bytes, and value codes equal or one step apart on at most 1% of the codes
    (the fp32 test weights round differently in GEMM and GEMV). Returns the
    number of codes that differ."""
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and a.dtype == b.dtype == np.uint8
    per_group = group_size * bits // 8
    nbytes = a.shape[-1] // (per_group + 1) * per_group
    np.testing.assert_array_equal(a[..., nbytes:], b[..., nbytes:])
    va, vb = a[..., :nbytes], b[..., :nbytes]
    if bits == 4:
        va = np.stack([va & 15, va >> 4], -1)
        vb = np.stack([vb & 15, vb >> 4], -1)
    sign = 0x80 if bits == 8 else 0x8
    np.testing.assert_array_equal(va & sign, vb & sign)
    step = np.abs((va & (sign - 1)).astype(np.int16) - (vb & (sign - 1)))
    assert step.max(initial=0) <= 1
    flips = int((step > 0).sum())
    assert flips <= max(1, va.size // 100)
    return flips


@pytest.mark.parametrize(
    "ratio,prefix,accepted",
    [
        (2, 1, 0),
        (2, 4, 2),
        (2, 5, 1),
        (2, 8, 1),
        (4, 1, 2),
        (4, 4, 1),
        (4, 5, 3),
        (4, 7, 0),
        (4, 7, 2),
        (4, 8, 0),
        (8, 1, 1),
        (8, 4, 0),
        (8, 5, 2),
        (8, 7, 0),
        (8, 8, 2),
    ],
)
def test_verify_rollback_restores_all_csa2_slots(prefix, accepted, ratio, monkeypatch):
    config = replace(mtp_config(), compress_ratios=(0, ratio, ratio, 1, 1, 0, 0, 0))
    model = LanguageModel(config)
    load_reference_weights(model)
    model.configure_mtp(True, 3)
    cache, expected = model.make_cache(), model.make_cache()
    prompt = mx.array([[3 + i % 20 for i in range(prefix)]])
    model(prompt, cache=cache)
    model(prompt, cache=expected)
    block = mx.array([[21, 22, 23, 24]])
    model(block, cache=cache, return_hidden=True, n_confirmed=1)

    def fail_replay(*args, **kwargs):
        raise AssertionError("Rollback must not execute the target backbone")

    with monkeypatch.context() as patch:
        patch.setattr(model, "_forward", fail_replay)
        assert model.mtp_partial_rollback(cache, accepted, 3)
    assert cache[0]._mtp_draft_stash is None
    model(block[:, : accepted + 1], cache=expected, return_hidden=True)
    flips = 0
    for actual, wanted in zip(cache, expected):
        assert actual.size() == wanted.size() == prefix + accepted + 1
        np.testing.assert_array_equal(actual.left_padding, wanted.left_padding)
        for slot, (a, b) in enumerate(zip(actual.cache, wanted.cache)):
            if slot in _PACKED_SLOTS:
                flips += _assert_packed_close(a, b, *_PACKED_SLOTS[slot])
            else:
                np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-5)
    following = mx.array([[25]])
    a = model(following, cache=cache)
    b = model(following, cache=expected)
    # One code step in the packed KV moves these logits by up to ~4e-2.
    np.testing.assert_allclose(a, b, atol=1e-6 if flips == 0 else 1e-1, rtol=1e-5)


def test_rollback_restores_engram_history(monkeypatch):
    from omlx.patches.deepseek_v41.language import LanguageModel

    model = LanguageModel(
        tiny(
            engram_layer_ids=(1,),
            engram_num_embeddings=(72,),
            engram_vocab_size=5,
            engram_max_ngram_size=4,
            engram_n_heads=2,
            engram_head_dim=32,
            engram_compressed_vocab_size=64,
        )
    )
    model.set_token_map(np.arange(64))
    cache, expected = model.make_cache(), model.make_cache()
    hashed, hasher = [], model._hasher
    monkeypatch.setattr(model, "_hasher", lambda ids, *rest: hashed.append(type(ids)) or hasher(ids, *rest))
    for state in (cache, expected):
        model(mx.array([[3, 4, 5, 6, 7]]), cache=state)
    model(mx.array([[8, 9, 10, 11]]), cache=cache, n_confirmed=1)
    assert model.mtp_partial_rollback(cache, 1, 3)
    model(mx.array([[8, 9]]), cache=expected)
    assert set(hashed) == {np.ndarray}, "a lazy slice would wait for all queued GPU work"
    np.testing.assert_array_equal(cache[0][6], expected[0][6])
    for a, b in zip(cache, expected):
        for x, y in zip(a.cache, b.cache):
            np.testing.assert_allclose(x, y, atol=1e-5)


def test_shared_batch_generator_activates_and_matches_greedy(monkeypatch):
    from mlx_lm.generate import BatchGenerator

    from omlx.patches.mlx_lm_mtp import batch_generator

    batch_generator.apply()
    model = LanguageModel(mtp_config())
    load_reference_weights(model)
    prompt = [3, 4, 5, 6, 7, 8, 9]
    expected, cache = [], model.make_cache()
    ids = mx.array([prompt])
    for _ in range(16):
        logits = model(ids, cache=cache)
        token = int(mx.argmax(logits[0, -1]).item())
        expected.append(token)
        ids = mx.array([[token]])
    model.configure_mtp(True, 3)
    calls = []
    original = type(model).dspark_forward

    def tracked(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(model), "dspark_forward", tracked)
    controllers = []
    original_factory = model.make_mtp_depth_controller

    def make_controller(depth):
        controller = original_factory(depth)
        controllers.append(controller)
        return controller

    monkeypatch.setattr(model, "make_mtp_depth_controller", make_controller)
    generator = BatchGenerator(
        model,
        max_tokens=16,
        prefill_step_size=3,
        sampler=lambda logits: mx.argmax(logits, -1),
    )
    result = []
    try:
        generator.insert([prompt])
        for _ in range(64):
            _, responses = generator.next()
            result.extend(response.token for response in responses)
            if len(result) == 16:
                break
    finally:
        generator.close()
    assert controllers, "The shared loop must use the model depth policy"
    assert calls, "The test must exercise actual DSpark proposal execution"
    assert result == expected


def test_mtp_load_flag_is_instance_owned(monkeypatch):
    from omlx.patches import mlx_lm_mtp
    from omlx.patches.deepseek_v41.language import LanguageModel

    monkeypatch.setattr(mlx_lm_mtp, "_MTP_ACTIVE", True)
    enabled = LanguageModel(mtp_config())
    monkeypatch.setattr(mlx_lm_mtp, "_MTP_ACTIVE", False)
    disabled = LanguageModel(mtp_config())
    assert enabled._omlx_dspark_decode_enabled
    assert not disabled._omlx_dspark_decode_enabled
    assert disabled.mtp  # Weight preservation is independent of execution.
    assert enabled._omlx_mtp_rowwise_unsupported


def test_v41_dspark_config_is_eligible():
    from omlx.utils.model_loading import _is_mtp_compatible

    assert _is_mtp_compatible(
        {"dspark_block_size": 5, "dspark_target_layer_ids": [37, 38, 39]},
        "deepseek_v41",
    )
    assert not _is_mtp_compatible({"n_mtp_layers": 0}, "deepseek_v41")


def test_acceptance_depth_is_independent_of_timing():
    from omlx.patches.deepseek_v41.mtp import AcceptanceDepthController

    a, b = AcceptanceDepthController(3), AcceptanceDepthController(3)
    depths = []
    for accepted in [0, 1, 2, 3, 1, 0, 1, 2, 3]:
        assert a.cur == b.cur
        used = a.cur
        a.observe(used, accepted, 0.01)
        b.observe(used, accepted, 100000, time_sample=False)
        assert a.cur == b.cur
        assert not a.should_exit() and not b.should_exit()
        depths.append(a.cur)
    assert depths == [1, 2, 3, 3, 2, 1, 2, 3, 3]


@pytest.mark.parametrize("cached_tokens", [0, 8])
@pytest.mark.parametrize("has_active_prompt", [False, True])
def test_second_request_prefix_preparation_preserves_dspark_owner(
    cached_tokens, has_active_prompt
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from omlx.models.vlm import VLMModelAdapter
    from omlx.patches.mlx_lm_mtp import prompt_priming

    model = LanguageModel(mtp_config())
    load_reference_weights(model)
    model.configure_mtp(True, 3)
    adapter = VLMModelAdapter(
        SimpleNamespace(
            config=SimpleNamespace(model_type="deepseek_v41"), language_model=model
        )
    )
    first_cache = model.make_cache()
    if has_active_prompt:
        model(mx.array([[3, 4, 5]]), cache=first_cache)
    before = getattr(model, "_omlx_mtp_prime_ctx", None)
    sidecar = Mock(block_size=8)
    assert not prompt_priming.prepare_prefix_context(
        adapter,
        request_id="second",
        prompt_tokens=list(range(3, 16)),
        cached_tokens=cached_tokens,
        prefix_cache=sidecar,
    )
    assert getattr(model, "_omlx_mtp_prime_ctx", None) is before
    assert getattr(model, "_omlx_mtp_prime_plan", None) is None
    sidecar.restore_mtp_prefix_snapshot.assert_not_called()
    if has_active_prompt:
        model(mx.array([[6]]), cache=first_cache, return_hidden=True)
        primed = prompt_priming.take_primed(adapter, first_cache, mx.array([6]))
        assert primed is not None
        assert primed[1] == 3

    # The second request captures its own uncached suffix at the restored offset.
    second_cache = model.make_cache()
    if cached_tokens:
        model(
            mx.array([list(range(3, 3 + cached_tokens))]),
            cache=second_cache,
            return_hidden=True,
        )
    model(mx.array([[20, 21]]), cache=second_cache)
    model(mx.array([[22]]), cache=second_cache, return_hidden=True)
    primed = prompt_priming.take_primed(adapter, second_cache, mx.array([22]))
    assert primed is not None
    assert primed[1] == cached_tokens + 2


def test_interleaved_prefills_keep_their_dspark_contexts():
    from types import SimpleNamespace

    from omlx.models.vlm import VLMModelAdapter
    from omlx.patches.mlx_lm_mtp import prompt_priming

    model = LanguageModel(mtp_config())
    load_reference_weights(model)
    model.configure_mtp(True, 3)
    adapter = VLMModelAdapter(
        SimpleNamespace(
            config=SimpleNamespace(model_type="deepseek_v41"), language_model=model
        )
    )
    caches = {name: model.make_cache() for name in "abc"}

    def insert(name, uid, tokens):
        # After insertion the first decode step feeds the final prompt token;
        # a prompt inserted whole is prefilled by the generator.
        prompt_priming.bind_uid(adapter, name, uid)
        cache = caches[name]
        scope = (
            prompt_priming.decode_scope(adapter, [uid])
            if len(tokens) == 1
            else prompt_priming.prefill_scope(adapter, [uid], [tokens], cache)
        )
        with scope:
            model(mx.array([tokens]), cache=cache)

    def activate(name, uid, token):
        cache = caches[name]
        model(mx.array([[token]]), cache=cache, return_hidden=True)
        primed = prompt_priming.take_primed(adapter, cache, mx.array([token]), uid=uid)
        return None if primed is None else primed[1]

    for name in "abc":
        prompt_priming.prepare_prefix_context(
            adapter,
            request_id=name,
            prompt_tokens=[1, 2, 3, 4],
            cached_tokens=0,
            prefix_cache=None,
        )
    # Scheduler chunks activate their request; insertion and activation of one
    # request happen after the other request has prefilled.
    for name, chunk in (("a", [3, 4]), ("b", [7, 8, 9]), ("a", [5])):
        prompt_priming.activate_request(adapter, name)
        model(mx.array([chunk]), cache=caches[name])
    insert("a", 0, [6])
    insert("b", 1, [10])
    # A short prompt is prefilled by the generator alone.
    insert("c", 2, [3, 4])
    assert [activate("a", 0, 11), activate("b", 1, 12), activate("c", 2, 5)] == [
        4,
        4,
        2,
    ]


def test_batch_activation_primes_each_row_from_its_offset():
    from types import SimpleNamespace

    from omlx.models.vlm import VLMModelAdapter
    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
    from omlx.patches.mlx_lm_mtp import prompt_priming

    model = LanguageModel(mtp_config())
    load_reference_weights(model)
    model.configure_mtp(True, 3)
    adapter = VLMModelAdapter(
        SimpleNamespace(
            config=SimpleNamespace(model_type="deepseek_v41"), language_model=model
        )
    )
    caches = {name: model.make_cache() for name in "ab"}
    for name in "ab":
        prompt_priming.prepare_prefix_context(
            adapter,
            request_id=name,
            prompt_tokens=[1, 2, 3, 4],
            cached_tokens=0,
            prefix_cache=None,
        )
    for name, chunk in (("a", [3, 4, 5]), ("b", [7, 8, 9, 10, 11])):
        prompt_priming.activate_request(adapter, name)
        model(mx.array([chunk]), cache=caches[name])
    for uid, (name, token) in enumerate((("a", 6), ("b", 12))):
        prompt_priming.bind_uid(adapter, name, uid)
        with prompt_priming.decode_scope(adapter, [uid]):
            model(mx.array([[token]]), cache=caches[name])
    for name, token in (("a", 13), ("b", 14)):
        model(mx.array([[token]]), cache=caches[name], return_hidden=True)
    offsets = [caches[name][0].size() for name in "ab"]
    batch = [
        DeepseekV41Cache.merge([caches["a"][i], caches["b"][i]])
        for i in range(len(caches["a"]))
    ]
    primed = [
        prompt_priming.take_primed(
            adapter, batch, mx.array([token]), uid=uid, cache_offset=offset
        )
        for uid, (token, offset) in enumerate(zip((13, 14), offsets))
    ]
    assert [p is not None and p[1] for p in primed] == [4, 6]


@pytest.mark.parametrize("prompts", [([3, 4, 5, 6], [7, 8, 9, 10]), ([3, 4, 5, 6, 7, 8], [9, 10]), ([3], [4, 5, 6], [7, 8])])
def test_dspark_stages_batched_across_requests_match_each_request(prompts):
    model = LanguageModel(mtp_config())
    load_reference_weights(model)
    hiddens = []
    for ids in prompts:
        _, hidden = model(mx.array([ids]), cache=model.make_cache(), return_dspark_hidden=True)
        hiddens.append(hidden)
    anchors = [mx.array([[11 + row]]) for row in range(len(prompts))]

    def two_cycles(propose):
        caches = [model.make_mtp_cache() for _ in prompts]
        first = propose(hiddens, caches)
        second = propose([hidden[:, -1:] for hidden in hiddens], caches)
        return first, second, caches

    single = two_cycles(
        lambda rows, caches: mx.concatenate(
            [
                model.dspark_forward(hidden, anchor, cache, draft_length=3)[1]
                for hidden, anchor, cache in zip(rows, anchors, caches)
            ],
            0,
        )
    )
    batched = two_cycles(
        lambda rows, caches: model.dspark_hidden_rows(rows, anchors, caches, draft_length=3)
    )
    for expected, actual in zip(single[:2], batched[:2]):
        assert actual.shape == expected.shape == (len(prompts), 3, expected.shape[-1])
        np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=2e-4)
    for expected, actual in zip(single[2], batched[2]):
        for ring, other in zip(expected, actual):
            assert other.offset == ring.offset
            np.testing.assert_allclose(other.keys, ring.keys, atol=1e-3, rtol=2e-4)


def test_draft_keep_reads_a_sampled_draft_differently_from_a_greedy_one():
    model = LanguageModel(mtp_config())
    unlikely = mx.log(mx.array((0.2, 0.999, 0.999)))
    assert model.dspark_draft_keep(mx.stack([unlikely, unlikely]), room=6, sampled=[False, True]).tolist() == [0, 3]
    sure = mx.log(mx.array((0.97,) * 5))
    assert model.dspark_draft_keep(mx.stack([sure, sure]), room=5, sampled=[False, True]).tolist() == [3, 2]


def test_draft_keep_shares_the_rows_of_a_forward_among_requests():
    model = LanguageModel(mtp_config())

    def keep(room, *blocks):
        return model.dspark_draft_keep(mx.log(mx.array(blocks)), room=room).tolist()

    sure, likely, unsure = (0.999,) * 3, (0.999, 0.9, 0.9), (0.2, 0.999, 0.999)
    assert keep(9, sure, likely, unsure) == [3, 3, 0]
    assert keep(4, sure, likely, unsure) == [3, 1, 0]
    assert keep(3, likely, sure) == [1, 2]
    assert keep(0, sure, likely) == [0, 0]
    assert sum(keep(4, sure, sure, sure)) == 4


def test_loading_warms_up_draft_stages_without_fused_kernels(monkeypatch):
    model, seen = LanguageModel(mtp_config()), []
    model.configure_mtp(True, 3)
    monkeypatch.setattr(mtp, "nax_enabled", lambda: True)
    monkeypatch.setattr(mtp, "sample_block", lambda *args: seen.append(args[3].shape))
    model._run_every_step(4, True)
    assert seen == [(3, 64)] * 2


def test_a_verify_never_takes_int8_activations(monkeypatch):
    model = LanguageModel(mtp_config(a8_prefill=True, a8_prefill_min_tokens=4))
    experts, asked, seen = TrellisExperts.__new__(TrellisExperts), [], []
    nn.Module.__init__(experts)

    def block(x, indices, weights, a8):
        asked.append(a8)
        return x

    def dense_pair(first, second, x):
        asked.append(a8._tokens(x, 4, x.dtype) > 0)

    for layer in model.layers:
        layer.ffn.experts = experts
        object.__setattr__(layer.ffn, "_trellis_block", block)
    monkeypatch.setattr(language, "dense_a8_pair", dense_pair)
    cache, ids = model.make_cache(), mx.arange(3, 11)[None]
    for verify in (False, True, False):
        model(ids, cache=cache, return_hidden=verify, n_confirmed=int(verify))
        seen.append(set(asked))
        asked.clear()
    assert seen == [{True}, {False}, {True}]


def test_confidence_cut_keeps_drafts_likely_to_all_be_accepted():
    cut = ConfidenceCut(0.8, 5)
    assert cut.reads
    assert cut.choose([0.99, 0.98, 0.97, 0.96, 0.95]) == 5
    assert cut.choose([0.95, 0.9, 0.9, 0.99, 0.99]) == 2
    assert cut.choose([0.5, 0.99, 0.99]) == 1
    assert cut.choose([1.0] * 9) == 5
    conf = [0.93, 0.91, 0.88, 0.97]
    assert len({ConfidenceCut(0.8, 5).choose(conf) for _ in range(8)}) == 1
