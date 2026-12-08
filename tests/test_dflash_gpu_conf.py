# SPDX-License-Identifier: Apache-2.0
"""Tests for fused Metal DFlash2 confidence, GPU-resident prefix length, and zero-sync mode."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel

from omlx.speculative import dflash as dd
from omlx.speculative.dflash import kernels, selection
from omlx.speculative.dflash.depth import (
    gpu_confidence_prefix_length,
    resolve_conf_batch_agg,
    resolve_conf_batch_ladder,
    resolve_conf_mode,
    resolve_conf_source,
    resolve_conf_sync_mode,
    resolve_min_conf,
    snap_conf_depth_to_ladder,
)


def _fused_selector_drafter(
    *,
    vocab: int = 128,
    hidden: int = 32,
    block: int = 8,
    seed: int = 7,
    **drafter_kwargs,
) -> dd.DFlashDrafter:
    mx.random.seed(seed)
    cfg = DFlash2Config.from_dict(
        {
            "model_type": "qwen3",
            "hidden_size": hidden,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096,
            "num_target_layers": 4,
            "sliding_window": 16,
            "layer_types": ["sliding_attention", "sliding_attention"],
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "tie_word_embeddings": False,
            "dflash_config": {
                "block_size": block,
                "conv_group_size": 8,
                "conv_kernel_size": 2,
                "mask_token_id": vocab - 1,
                "selector_rank": 32,
                "selector_top_k": 16,
                "target_layer_ids": [1, 3],
            },
        }
    )
    model = DFlash2DraftModel(cfg)
    params = {
        k: (mx.random.normal(v.shape) * 0.25).astype(mx.float32)
        for k, v in nn.utils.tree_flatten(model.parameters())
    }
    model.load_weights(list(params.items()), strict=False)
    embed = nn.Embedding(vocab, hidden)
    lm_head = nn.Linear(hidden, vocab, bias=False)
    language = SimpleNamespace(
        config={
            "text_config": {
                "hidden_size": hidden,
                "num_hidden_layers": 4,
                "vocab_size": vocab,
            }
        },
        model=SimpleNamespace(layers=[object()] * 4, embed_tokens=embed),
        lm_head=lm_head,
        rollback_speculative_cache=lambda *args, **kwargs: None,
    )
    model.bind(SimpleNamespace(language_model=language))
    mx.eval(model.parameters(), embed.parameters(), lm_head.parameters())
    return dd.DFlashDrafter(model, block_size=block, source_path="fused_test", **drafter_kwargs)


def test_env_resolvers_defaults_and_overrides(monkeypatch):
    for var in (
        "OMLX_DFLASH_MIN_CONF",
        "OMLX_DFLASH_CONF_MODE",
        "OMLX_DFLASH_CONF_SOURCE",
        "OMLX_DFLASH_CONF_BATCH_AGG",
        "OMLX_DFLASH_CONF_SYNC_MODE",
    ):
        monkeypatch.delenv(var, raising=False)
    assert resolve_min_conf() == 0.0
    assert resolve_conf_mode() == "per_step"
    assert resolve_conf_source() == "top16"
    assert resolve_conf_batch_agg() == "mean"
    assert resolve_conf_sync_mode() == "sync"

    monkeypatch.setenv("OMLX_DFLASH_MIN_CONF", "0.35")
    monkeypatch.setenv("OMLX_DFLASH_CONF_MODE", "cumulative")
    monkeypatch.setenv("OMLX_DFLASH_CONF_SOURCE", "full_lse")
    monkeypatch.setenv("OMLX_DFLASH_CONF_BATCH_AGG", "max")
    monkeypatch.setenv("OMLX_DFLASH_CONF_SYNC_MODE", "zero_sync")
    assert resolve_min_conf() == pytest.approx(0.35)
    assert resolve_conf_mode() == "cumulative"
    assert resolve_conf_source() == "full_lse"
    assert resolve_conf_batch_agg() == "max"
    assert resolve_conf_sync_mode() == "zero_sync"


def test_select_fused_with_conf_token_and_prob_parity():
    drafter = _fused_selector_drafter(vocab=128, hidden=32, block=8, seed=11)
    selector = drafter.model.candidate_selector
    batch, length, vocab = 3, 7, 128
    mx.random.seed(19)
    hidden = mx.random.normal((batch, length, 32)).astype(mx.float32)
    logits = (mx.random.normal((batch, length, vocab)) * 1.5).astype(mx.float32)
    anchors = mx.array([5, 19, 42], dtype=mx.int32)
    mx.eval(hidden, logits, anchors)
    assert selection.fused_select_eligible(selector, hidden)

    # 1. Exact token parity vs CandidateSelector.select and select_fused (greedy, both conf sources)
    expected_tokens = selector.select(hidden, logits, anchors, selection.greedy_proposals)
    samplers_greedy = [None, None, None]
    fused_base = selection.select_fused(selector, hidden, logits, anchors, samplers_greedy)
    for conf_src in ("top16", "full_lse"):
        fused_conf = selection.select_fused_with_conf(
            selector, hidden, logits, anchors, samplers_greedy, conf_source=conf_src
        )
        got_tokens = mx.concatenate([t for t, _, _ in fused_conf], axis=0)
        base_tokens = mx.concatenate([t for t, _ in fused_base], axis=0)
        assert got_tokens.tolist() == expected_tokens.tolist()
        assert got_tokens.tolist() == base_tokens.tolist()
        for _, lps, c in fused_conf:
            assert lps == []
            assert c.shape == (1, length)

    # 2. Exact full_lse numerical match vs explicit float32 softmax (with post_softcap too)
    for cap in (None, 30.0):
        res_lse = selection.select_fused_with_conf(
            selector,
            hidden,
            logits,
            anchors,
            samplers_greedy,
            post_softcap=cap,
            conf_source="full_lse",
        )
        got_confs = mx.concatenate([c for _, _, c in res_lse], axis=0)
        mx.eval(got_confs)

        # Compute exact reference per step using the same top-16 candidates + full-vocab tail
        cands = selection.top_k_indices(logits, selector.top_k).astype(mx.int32)
        unary = mx.take_along_axis(logits, cands, axis=-1)
        proj = selector.hidden_projection(hidden)
        s32 = (cap * mx.tanh(logits.astype(mx.float32) / cap)) if cap else logits.astype(mx.float32)
        u_tail = (cap * mx.tanh(unary.astype(mx.float32) / cap)) if cap else unary.astype(mx.float32)
        lse_all = mx.logsumexp(s32, axis=-1)
        prev = anchors
        ref_probs = []
        for p in range(length):
            edges = mx.sum(
                selector.predecessor_codebook(prev)[:, None]
                * proj[:, p, None]
                * selector.successor_codebook(cands[:, p]),
                axis=-1,
            )
            sc = unary[:, p] + edges
            if cap:
                sc = cap * mx.tanh(sc / cap)
            pick = mx.argmax(sc, axis=-1, keepdims=True)
            prev = mx.take_along_axis(cands[:, p], pick, axis=-1)[:, 0]
            top_s = mx.take_along_axis(sc, pick, axis=-1).squeeze(-1)
            m_ref = mx.maximum(mx.max(sc, axis=-1), lse_all[:, p])
            z_cand = mx.sum(mx.exp(sc - m_ref[:, None]), axis=-1)
            tail = mx.maximum(
                mx.exp(lse_all[:, p] - m_ref) - mx.sum(mx.exp(u_tail[:, p] - m_ref[:, None]), axis=-1),
                0.0,
            )
            ref_probs.append(mx.exp(top_s - m_ref) / mx.maximum(z_cand + tail, 1e-12))
        ref_mat = mx.stack(ref_probs, axis=1)
        mx.eval(ref_mat)
        assert mx.allclose(got_confs, ref_mat, atol=1e-4).item()

    # 3. Mixed greedy + stochastic batch runs in a single fused launch with matching logq confidence
    sampler_stoch = SimpleNamespace(temp=0.7, top_p=0.9, top_k=8, min_p=0.05)
    mixed = selection.select_fused_with_conf(
        selector,
        hidden,
        logits,
        anchors,
        [None, sampler_stoch, None],
        conf_source="full_lse",
    )
    assert mixed[0][1] == [] and mixed[2][1] == []
    tok_s, lps_s, conf_s = mixed[1]
    mx.eval(tok_s, lps_s.ids, lps_s.logq, conf_s)
    hit = lps_s.ids == tok_s.reshape(-1, 1)
    expected_prob = mx.exp(mx.sum(mx.where(hit, lps_s.logq, 0.0), axis=-1))
    assert mx.allclose(conf_s.reshape(-1), expected_prob, atol=1e-5).item()


def test_gpu_confidence_prefix_length_and_agg_modes():
    confs = mx.array(
        [
            [0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.90],
            [0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.90],
            [0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.90],
            [0.10, 0.80, 0.70, 0.60, 0.50, 0.40, 0.90],
        ],
        dtype=mx.float32,
    )
    # Row-0..2 are confident through pos 4 (>= 0.35), row-3 is uncertain at pos 0:
    # mean at pos 0..6 = [0.70, 0.80, 0.70, 0.60, 0.50, 0.40, 0.90] >= 0.35 -> 7
    assert int(gpu_confidence_prefix_length(confs, min_conf=0.35, batch_agg="mean").item()) == 7
    assert int(gpu_confidence_prefix_length(confs, min_conf=0.55, batch_agg="mean").item()) == 4
    # min collapses to min_drafts because pos 0 has 0.10 < 0.35
    assert int(gpu_confidence_prefix_length(confs, min_conf=0.35, batch_agg="min", min_drafts=1).item()) == 1
    assert int(gpu_confidence_prefix_length(confs, min_conf=0.35, batch_agg="min", min_drafts=0).item()) == 0
    assert int(gpu_confidence_prefix_length(confs, min_conf=0.85, batch_agg="max", min_drafts=0).item()) == 1

    # Cumulative mode check
    single = mx.array([[0.9, 0.8, 0.5, 0.9]], dtype=mx.float32)
    # cum = [0.9, 0.72, 0.36, 0.324] -> min_conf=0.35 keeps 3
    assert int(gpu_confidence_prefix_length(single, min_conf=0.35, mode="cumulative").item()) == 3

    # NaN / Inf sanitized to 0.0
    bad = mx.array([[0.9, float("nan"), 0.9]], dtype=mx.float32)
    assert int(gpu_confidence_prefix_length(bad, min_conf=0.35).item()) == 1


def test_c4_batch_mean_non_collapse_and_zero_sync_adaptation(monkeypatch):
    # High confidence on 3 rows, low on 1 row -> mean still > 0.35 so depth stays 7
    drafter_mean = _fused_selector_drafter(
        min_conf=0.35, conf_mode="per_step", conf_source="top16", conf_batch_agg="mean", conf_sync_mode="sync"
    )
    high = mx.full((1, 7), 0.90, dtype=mx.float32)
    low = mx.full((1, 7), 0.10, dtype=mx.float32)
    keep_mixed = drafter_mean._compute_conf_keep([high, high, high, low], min_drafts=1)
    mx.eval(keep_mixed)
    assert int(keep_mixed.item()) == 7

    # All 4 rows uncertain -> mean drops to 0.10 -> min_drafts=1
    keep_all_low = drafter_mean._compute_conf_keep([low, low, low, low], min_drafts=1)
    mx.eval(keep_all_low)
    assert int(keep_all_low.item()) == 1

    # Zero-sync EWMA adaptation and verify-before-sync invariant
    drafter_zs = _fused_selector_drafter(
        min_conf=0.35,
        conf_mode="per_step",
        conf_source="top16",
        conf_batch_agg="mean",
        conf_sync_mode="zero_sync",
    )
    states = [SimpleNamespace(uid=f"r{i}", drafts=mx.arange(7, dtype=mx.uint32), copy_drafts=False) for i in range(4)]

    class _NoSyncArray:
        def __init__(self, val: int):
            self.arr = mx.array([val], dtype=mx.int32)
            self.item_calls = 0

        def item(self):
            self.item_calls += 1
            return self.arr.item()

    # Cycle 0: unknown hint starts at max_avail=7; resolve_verify_depth MUST NOT call .item()
    a0 = _NoSyncArray(1)
    for s in states:
        s._conf_keep_arr = a0
    d0 = drafter_zs.resolve_verify_depth(states, min_drafts=1)
    assert d0 == 7
    assert a0.item_calls == 0

    # After verify sync completes, observe_completed_conf reads a0 once -> EWMA=1 -> hint drops to 1
    drafter_zs.observe_completed_conf(states)
    assert a0.item_calls == 1
    a1 = _NoSyncArray(7)
    for s in states:
        s._conf_keep_arr = a1
    d1 = drafter_zs.resolve_verify_depth(states, min_drafts=1)
    assert d1 == 1
    assert a1.item_calls == 0

    # Observe high confidence (7) -> EWMA moves from 1 to 4 -> next hint recovers up to 4
    drafter_zs.observe_completed_conf(states)
    a2 = _NoSyncArray(7)
    for s in states:
        s._conf_keep_arr = a2
    d2 = drafter_zs.resolve_verify_depth(states, min_drafts=1)
    assert d2 == 4
    assert a2.item_calls == 0


def test_default_min_conf_zero_does_not_invoke_select_conf_kernel(monkeypatch):
    drafter = _fused_selector_drafter(min_conf=0.0)

    def _boom():
        raise AssertionError("select_conf_kernel must not run when min_conf == 0.0")

    monkeypatch.setattr(kernels, "select_conf_kernel", _boom)
    drafter.seed("u0", [mx.random.normal((1, 3, 32)), mx.random.normal((1, 3, 32))])
    state = SimpleNamespace(uid="u0", depth=7, chain=True, copy_drafts=False)
    drafter.draft([(None, state, None, mx.array([1], dtype=mx.int32), None)])
    mx.eval(state.drafts)
    assert state.drafts.shape == (7,)
    assert state._conf_keep_arr is None
    assert drafter.resolve_verify_depth([state], min_drafts=0) is None


def test_conf_batch_ladder_snap_and_single_row_passthrough():
    assert resolve_conf_batch_ladder("") == ()
    assert resolve_conf_batch_ladder("1, 3, 7, 3") == (1, 3, 7)

    expected = {1: 1, 2: 3, 3: 3, 4: 3, 5: 7, 6: 7, 7: 7}
    for d, snapped in expected.items():
        assert snap_conf_depth_to_ladder(d, (1, 3, 7), floor=1, cap=7) == snapped

    drafter = _fused_selector_drafter(
        min_conf=0.35,
        conf_mode="cumulative",
        conf_source="top16",
        conf_batch_agg="mean",
        conf_sync_mode="sync",
        conf_batch_ladder="1,3,7",
    )
    single = [
        SimpleNamespace(
            uid="s0",
            drafts=mx.arange(7, dtype=mx.uint32),
            copy_drafts=False,
            _conf_keep_arr=mx.array([2], dtype=mx.int32),
        )
    ]
    assert drafter.resolve_verify_depth(single, min_drafts=0) == 2

    for raw_keep, snapped in ((1, 1), (2, 3), (4, 3), (5, 7)):
        keep_arr = mx.array([raw_keep], dtype=mx.int32)
        batch_states = [
            SimpleNamespace(
                uid=f"b{i}",
                drafts=mx.arange(7, dtype=mx.uint32),
                copy_drafts=False,
                _conf_keep_arr=keep_arr,
            )
            for i in range(4)
        ]
        assert drafter.resolve_verify_depth(batch_states, min_drafts=1) == snapped
