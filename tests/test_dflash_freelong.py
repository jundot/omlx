# SPDX-License-Identifier: Apache-2.0
"""Tests for FreeLong-Q4 long-context retrieval in DFlash drafting."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.cache import KVCache, QuantizedKVCache

from omlx.affine4 import Affine8KVCache, BatchAffine8KVCache
from omlx.patches.mlx_lm_mtp import packed_rows
from omlx.speculative.dflash.drafter import DFlashDrafter
from omlx.speculative.dflash.freelong import (
    RECENT_TOKENS,
    FreeLongController,
    Q4ContextStore,
    _resolve_queries,
    retrieval_spec,
    score_cached_keys,
    select_working_set,
)
from omlx.turboquant_kv import TurboQuantKVCache


class _StubAttn(nn.Module):
    def __init__(self, hidden: int = 128, n_heads: int = 4, head_dim: int = 32):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.qk_scale_factor = 1.0

    def __call__(self, x, mask=None, cache=None):
        return x


def _aligned_kv_cache(
    attn: _StubAttn,
    x_step: mx.array,
    ctrl: FreeLongController,
    prompt_len: int,
    needle_pos: int,
    n_kv: int = 2,
) -> KVCache:
    with ctrl.capture_queries():
        attn(x_step)
    assert ctrl._last_verify_q is not None
    q_cap, _ = ctrl._last_verify_q
    q0 = q_cap[0, 0:2, 0, :].mean(axis=0)
    q1 = q_cap[0, 2:4, 0, :].mean(axis=0)
    k_peak = mx.stack(
        [
            (q0 / (mx.linalg.norm(q0.astype(mx.float32)) + 1e-6)) * 40.0,
            (q1 / (mx.linalg.norm(q1.astype(mx.float32)) + 1e-6)) * 40.0,
        ],
        axis=0,
    ).astype(mx.bfloat16)[None, :, None, :]
    k = mx.zeros((1, n_kv, prompt_len, attn.head_dim), dtype=mx.bfloat16)
    k = mx.concatenate(
        [k[:, :, :needle_pos, :], k_peak, k[:, :, needle_pos + 1 :, :]],
        axis=2,
    )
    kv = KVCache()
    kv.update_and_fetch(k, mx.zeros_like(k))
    return kv


def test_q4_context_store_chunked_gather_and_append_after_gather():
    store = Q4ContextStore(bits=4, group_size=64)
    a = (mx.random.normal((1, 128, 256), key=mx.random.key(1)) * 0.2).astype(
        mx.bfloat16
    )
    b = (mx.random.normal((1, 128, 256), key=mx.random.key(2)) * 0.2).astype(
        mx.bfloat16
    )
    c = (mx.random.normal((1, 64, 256), key=mx.random.key(3)) * 0.2).astype(mx.bfloat16)
    assert store.append(a)
    assert store.append(b)
    assert store.total_len == 256
    assert store.bytes_used < (a.nbytes + b.nbytes) // 2

    # Cross-chunk gather preserves exact index order.
    idx = [200, 10, 255, 11, 127, 128]
    got = store.gather(idx)
    full = mx.concatenate([a, b], axis=1)
    ref = full[:, mx.array(idx, dtype=mx.int32), :]
    mx.eval(got, ref)
    assert got.shape == (1, len(idx), 256)
    assert got.dtype == mx.bfloat16
    rel = float(
        (
            mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max()
            / mx.abs(ref.astype(mx.float32)).max()
        ).item()
    )
    assert rel < 0.15

    # Appending after gather must retain all previously stored chunks.
    assert store.append(c)
    assert store.total_len == 320
    after = store.gather([10, 300])
    full3 = mx.concatenate([full, c], axis=1)
    ref3 = full3[:, mx.array([10, 300], dtype=mx.int32), :]
    mx.eval(after, ref3)
    rel3 = float(
        (
            mx.abs(after.astype(mx.float32) - ref3.astype(mx.float32)).max()
            / mx.abs(ref3.astype(mx.float32)).max()
        ).item()
    )
    assert rel3 < 0.15


@pytest.mark.parametrize("peak, offset", [(6071, 32), (5758, -32)])
def test_select_working_set_keeps_peak_margin(peak, offset):
    # A one-sided shoulder makes pure score mass end the span beside the peak.
    scores = np.zeros(8192, dtype=np.float32)
    scores[5755:6075] = 1 / 256
    if offset > 0:
        scores[5691:5755] = 1 / 512
    else:
        scores[6075:6139] = 1 / 512
    scores[peak] = 1 / 16

    # At W=1024 with four pending rows only one 384-row span fits.
    idxs, selected, _ = select_working_set(8192, scores, budget=1019)
    assert idxs is not None
    assert selected == peak
    assert len(idxs) <= 1019
    assert set(range(5755, 6075)).issubset(idxs)
    assert peak + offset in idxs


def test_select_working_set_near_rule_sink_and_post_rebuild():
    prompt_len = 8192
    budget = 1920

    # BOS sink and recent-512 peaks must not suppress a distant peak at 1200.
    scores = np.full((prompt_len,), 1e-4, dtype=np.float32)
    scores[0] = 0.50
    scores[prompt_len - 20] = 0.40
    scores[1200] = 0.08
    idxs, peak, best = select_working_set(prompt_len, scores, budget=budget)
    assert idxs is not None
    assert peak == 1200
    assert best == pytest.approx(0.08)
    assert len(idxs) <= budget
    assert idxs[-RECENT_TOKENS:] == list(range(prompt_len - RECENT_TOKENS, prompt_len))
    assert 1200 in idxs

    # Causal end-of-block peak (body 5755..5950, peak at 5946) shifts span left to keep 5755.
    causal_scores = np.full((prompt_len,), 1e-4, dtype=np.float32)
    causal_scores[5755:5950] = 0.005
    causal_scores[5946] = 0.06
    # A 1,024-token ring with four pending rows has room for one source span.
    for available in (budget, 1023 - 4):
        c_idxs, c_peak, _ = select_working_set(
            prompt_len, causal_scores, budget=available
        )
        assert c_idxs is not None
        assert c_peak == 5946
        assert len(c_idxs) <= available
        assert set(range(5755, 5950)).issubset(c_idxs)

    # Peak in [prompt_len - budget, prompt_len - RECENT_TOKENS) triggers near-rule before rebuild,
    # but still retrieves when check_near=False (after a prior rebuild evicted it).
    near_scores = np.full((prompt_len,), 1e-4, dtype=np.float32)
    near_scores[prompt_len - 1000] = 0.09
    near_idxs, near_peak, _ = select_working_set(
        prompt_len, near_scores, budget=budget, check_near=True
    )
    assert near_idxs is None
    assert near_peak == prompt_len - 1000

    post_idxs, post_peak, _ = select_working_set(
        prompt_len, near_scores, budget=budget, check_near=False
    )
    assert post_idxs is not None
    assert post_peak == prompt_len - 1000
    assert (prompt_len - 1000) in post_idxs

    # Diffuse scores below SCORE_GATE skip rebuild.
    flat_scores = np.full((prompt_len,), 0.002, dtype=np.float32)
    flat_idxs, _, _ = select_working_set(prompt_len, flat_scores, budget=budget)
    assert flat_idxs is None


def test_score_cached_keys_all_cache_types_and_bounds():
    prompt_len = 1024
    n_heads = 32
    n_kv = 2
    head_dim = 128
    needle_pos = 180

    k = (
        mx.random.normal((1, n_kv, prompt_len, head_dim), key=mx.random.key(7)) * 0.1
    ).astype(mx.bfloat16)
    v = mx.zeros_like(k)
    direction = mx.ones((head_dim,), dtype=mx.bfloat16) * (head_dim**-0.5) * 4.0
    k = mx.concatenate(
        [
            k[:, :, :needle_pos, :],
            mx.broadcast_to(direction[None, None, None, :], (1, n_kv, 1, head_dim)),
            k[:, :, needle_pos + 1 :, :],
        ],
        axis=2,
    )
    q = mx.broadcast_to(direction[None, None, None, :], (1, n_heads, 4, head_dim))
    mx.eval(k, v, q)

    plain = KVCache()
    plain.update_and_fetch(k, v)

    qkv = QuantizedKVCache(group_size=64, bits=8)
    qkv.update_and_fetch(k, v)

    aff8 = Affine8KVCache(seed=13)
    aff8.update_and_fetch(k, v)

    tq4 = TurboQuantKVCache(bits=4.0, seed=13)
    tq4.update_and_fetch(k, v)

    for cache in (plain, qkv, aff8, tq4):
        scores = score_cached_keys(
            [q],
            cache,
            row_idx=0,
            prompt_len=prompt_len,
            heads=(8, 11, 28, 2),
            n_heads=n_heads,
        )
        assert scores is not None
        assert scores.shape == (prompt_len,)
        assert int(np.argmax(scores)) == needle_pos
        # Out-of-bounds row_idx or prompt_len returns None cleanly.
        assert (
            score_cached_keys(
                [q],
                cache,
                row_idx=-1,
                prompt_len=prompt_len,
                heads=(8, 11, 28, 2),
                n_heads=n_heads,
            )
            is None
        )
        assert (
            score_cached_keys(
                [q],
                cache,
                row_idx=1,
                prompt_len=prompt_len,
                heads=(8, 11, 28, 2),
                n_heads=n_heads,
            )
            is None
        )
        assert (
            score_cached_keys(
                [q],
                cache,
                row_idx=0,
                prompt_len=prompt_len + 64,
                heads=(8, 11, 28, 2),
                n_heads=n_heads,
            )
            is None
        )

    # Deferred-realign BatchKVCache must read _keys without calling .keys property.
    realign_called = False

    class _DeferredBatchCache:
        def __init__(self, bank):
            self._keys = bank
            self._rows = 1
            self.left_padding = mx.array([0], dtype=mx.int32)

        @property
        def keys(self):
            nonlocal realign_called
            realign_called = True
            raise AssertionError(".keys getter must not be called")

    deferred = _DeferredBatchCache(k)
    d_scores = score_cached_keys(
        [q],
        deferred,
        row_idx=0,
        prompt_len=prompt_len,
        heads=(8, 11, 28, 2),
        n_heads=n_heads,
    )
    assert not realign_called
    assert d_scores is not None and int(np.argmax(d_scores)) == needle_pos


def test_batched_affine8_cache_with_left_padding_scores_each_row():
    n_heads = 32
    n_kv = 2
    head_dim = 128
    # Row 0: prompt_len=768 (left_padding=256); row 1: prompt_len=1024 (pad=0).
    needle0, needle1 = 120, 410
    d0 = mx.ones((head_dim,), dtype=mx.bfloat16) * (head_dim**-0.5) * 4.0
    d1 = -d0

    k0 = mx.zeros((1, n_kv, 768, head_dim), dtype=mx.bfloat16)
    k0 = mx.concatenate(
        [
            k0[:, :, :needle0, :],
            mx.broadcast_to(d0[None, None, None, :], (1, n_kv, 1, head_dim)),
            k0[:, :, needle0 + 1 :, :],
        ],
        axis=2,
    )
    k1 = mx.zeros((1, n_kv, 1024, head_dim), dtype=mx.bfloat16)
    k1 = mx.concatenate(
        [
            k1[:, :, :needle1, :],
            mx.broadcast_to(d1[None, None, None, :], (1, n_kv, 1, head_dim)),
            k1[:, :, needle1 + 1 :, :],
        ],
        axis=2,
    )
    c0 = Affine8KVCache(seed=13)
    c0.update_and_fetch(k0, mx.zeros_like(k0))
    c1 = Affine8KVCache(seed=13)
    c1.update_and_fetch(k1, mx.zeros_like(k1))
    merged = BatchAffine8KVCache.merge([c0, c1])

    q0 = mx.broadcast_to(d0[None, None, None, :], (1, n_heads, 4, head_dim))
    q1 = mx.broadcast_to(d1[None, None, None, :], (1, n_heads, 4, head_dim))
    s0 = score_cached_keys(
        [q0], merged, row_idx=0, prompt_len=768, heads=(8, 11, 28, 2), n_heads=n_heads
    )
    s1 = score_cached_keys(
        [q1], merged, row_idx=1, prompt_len=1024, heads=(8, 11, 28, 2), n_heads=n_heads
    )
    assert s0 is not None and int(np.argmax(s0)) == needle0
    assert s1 is not None and int(np.argmax(s1)) == needle1


def test_retrieval_spec_matches_calibrated_models_only():
    layers = [SimpleNamespace(self_attn=_StubAttn()) for _ in range(52)]
    glimmer = SimpleNamespace(
        language_model=SimpleNamespace(
            model_type="muse_glimmer_text",
            model=SimpleNamespace(layers=layers),
        )
    )
    assert retrieval_spec(glimmer) == (27, (8, 11, 28, 2))
    unknown = SimpleNamespace(
        language_model=SimpleNamespace(
            model_type="other_model",
            model=SimpleNamespace(layers=layers),
        )
    )
    assert retrieval_spec(unknown) is None


def test_controller_resume_base_pos_marker_no_prompt_dup_and_detach():
    base_pos = 256
    suffix_len = 4096
    prompt_len = base_pos + suffix_len
    needle_pos = 900
    marker_val = 3.5

    layers = [SimpleNamespace(self_attn=_StubAttn(128, 4, 32)) for _ in range(4)]
    target = SimpleNamespace(model=SimpleNamespace(layers=layers))
    ctrl = FreeLongController(target, layer_idx=2, heads=(0, 1, 2, 3), window=2048)

    # Short prompt is not captured.
    ctrl.start_request("short", 1024)
    assert not ctrl.is_capturing("short")

    # Partial prefix hit (start=256) with a planted marker at needle_pos - base_pos.
    ctrl.start_request("req", prompt_len + 1, start=base_pos)
    assert ctrl.is_capturing("req")
    for offset in range(0, suffix_len, 1024):
        chunk = mx.zeros((1, 1024, 128), dtype=mx.bfloat16)
        if offset <= needle_pos - base_pos < offset + 1024:
            rel = needle_pos - base_pos - offset
            marker = mx.full((1, 1, 128), marker_val, dtype=mx.bfloat16)
            chunk = mx.concatenate(
                [chunk[:, :rel, :], marker, chunk[:, rel + 1 :, :]], axis=1
            )
        ctrl.append_request("req", chunk, base_pos + offset)
        # Simulated pause/resume calling start_request again must keep prior chunks.
        ctrl.start_request("req", prompt_len + 1, start=base_pos + offset + 1024)

    ctrl.bind_uid("req", uid=3)
    assert ctrl.has_active_rows()

    kv = _aligned_kv_cache(
        layers[2].self_attn,
        mx.ones((1, 4, 128), dtype=mx.bfloat16),
        ctrl,
        prompt_len,
        needle_pos,
    )
    # History holds 1000 prompt rows + only 2 post-prompt generated rows (history_end=prompt_len+2).
    prompt_hist = mx.full((1, 1000, 128), -2.0, dtype=mx.bfloat16)
    gen_hist = mx.full((1, 2, 128), 1.5, dtype=mx.bfloat16)
    gen_batch = SimpleNamespace(uids=[3], prompt_cache=[None, None, kv, None])

    ctrl.record_committed(3, count=4, row_idx=0)
    assert ctrl.wants_score(3)
    rebuilt = ctrl.maybe_rebuild(
        3,
        gen_batch,
        history=[prompt_hist, gen_hist],
        ring_slots=2047,
        pending_len=4,
        history_end=prompt_len + 2,
    )
    assert rebuilt is not None
    mx.eval(rebuilt)
    # Planted marker at needle_pos - base_pos was gathered accurately into rebuilt.
    assert float(mx.max(rebuilt).item()) == pytest.approx(marker_val, abs=0.25)
    # Only the 2 generated rows (1.5) were appended; prompt_hist (-2.0) was NOT duplicated.
    assert float(mx.min(rebuilt).item()) >= -0.1
    assert float(mx.mean(rebuilt[0, -2:, :]).item()) == pytest.approx(1.5, abs=0.1)

    # Immediate cooldown suppresses scoring; release_request drops uid immediately.
    assert not ctrl.wants_score(3)
    ctrl.release_request("req", uid=3)
    assert not ctrl.has_active_rows()

    ctrl.detach()
    assert layers[2].self_attn._omlx_freelong_heads is None


def test_packed_layout_and_tree_layout_query_capture():
    layers = [SimpleNamespace(self_attn=_StubAttn(128, 4, 32)) for _ in range(4)]
    target = SimpleNamespace(model=SimpleNamespace(layers=layers))
    ctrl = FreeLongController(target, layer_idx=2, heads=(0, 1, 2, 3), window=2048)

    for rid, uid in (("r0", 10), ("r1", 11)):
        ctrl.start_request(rid, 3072)
        for s in range(0, 3072, 1024):
            ctrl.append_request(rid, mx.zeros((1, 1024, 128), dtype=mx.bfloat16), s)
        ctrl.bind_uid(rid, uid)

    # Packed verify with B=2: req 0 has 3 rows (+1), req 1 has 4 rows (-1).
    layout = packed_rows.RowLayout(
        mx.array([0, 0, 0, 1, 1, 1, 1], dtype=mx.int32),
        mx.array([0, 1, 2, 0, 1, 2, 3], dtype=mx.int32),
        requests=2,
        cap=4,
    )
    x_packed = mx.concatenate(
        [
            mx.ones((1, 3, 128), dtype=mx.bfloat16),
            -mx.ones((1, 4, 128), dtype=mx.bfloat16),
        ],
        axis=1,
    )
    with packed_rows.window(layout), ctrl.capture_queries():
        layers[2].self_attn(x_packed)

    ctrl.record_committed(10, count=2, row_idx=0)
    ctrl.record_committed(11, count=3, row_idx=1)
    # Queries for B>1 are deferred (no per-step .item() sync); resolve explicitly.
    q0 = _resolve_queries(ctrl._by_uid[10].recent_q)[0]
    q1 = _resolve_queries(ctrl._by_uid[11].recent_q)[0]
    mx.eval(q0, q1)
    assert q0.shape == (1, 4, 2, 32)
    assert q1.shape == (1, 4, 3, 32)
    assert mx.allclose(q1[:, :, :2, :], -q0, atol=1e-3, rtol=1e-3).item()

    # TreeLayout (has .parents) records only the root anchor query, never sibling branches.
    tree_layout = SimpleNamespace(requests=1, total=5, parents=[0, 0, 0, 1, 2])
    x_tree = mx.concatenate(
        [
            mx.ones((1, 1, 128), dtype=mx.bfloat16),
            mx.full((1, 4, 128), 9.0, dtype=mx.bfloat16),
        ],
        axis=1,
    )
    with packed_rows.window(tree_layout), ctrl.capture_queries():
        layers[2].self_attn(x_tree)
    ctrl._by_uid[10].recent_q.clear()
    ctrl.record_committed(10, count=3, row_idx=0)
    q_tree = _resolve_queries(ctrl._by_uid[10].recent_q)[0]
    mx.eval(q_tree)
    assert q_tree.shape == (1, 4, 1, 32)
    assert mx.allclose(q_tree, q0[:, :, :1, :], atol=1e-3, rtol=1e-3).item()


def test_chain_captures_the_verifying_request(monkeypatch):
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    class EndOfForwardError(Exception):
        pass

    class Target:
        def __call__(self, tokens, **kwargs):
            x = mx.ones((1, tokens.shape[1], 128), dtype=mx.bfloat16)
            self.model.layers[2].self_attn(x)
            return SimpleNamespace(logits=x, hidden_states=[x, x])

    target = Target()
    target.model = SimpleNamespace(
        layers=[SimpleNamespace(self_attn=_StubAttn(128, 4, 32)) for _ in range(4)]
    )
    ctrl = FreeLongController(target, layer_idx=2, heads=(0, 1, 2, 3), window=2048)
    target._omlx_drafter = SimpleNamespace(freelong=ctrl, target_layer_ids=[2], depth=1)
    for uid in (20, 21):
        ctrl.start_request(str(uid), 3072)
        ctrl.append_request(str(uid), mx.zeros((1, 3072, 128), dtype=mx.bfloat16), 0)
        ctrl.bind_uid(str(uid), uid)

    # Stop after the real forward, before the draft can consume the capture.
    forward = bg._call_backbone_captured

    def verify(*args, **kwargs):
        forward(*args, **kwargs)
        raise EndOfForwardError

    monkeypatch.setattr(bg, "_call_backbone_captured", verify)
    state = bg._MtpState(
        uid=21, chain=True, next_main=mx.array([8]), drafts=mx.array([9])
    )
    batch = SimpleNamespace(
        model=target,
        uids=[21],
        prompt_cache=[],
        samplers=[None],
        fallback_sampler=None,
        logits_processors=None,
    )
    try:
        with pytest.raises(EndOfForwardError):
            bg._run_verify_cycle_chain(batch, state)
        ctrl.record_committed(21, count=1)
        assert ctrl._by_uid[21].recent_q
        assert not ctrl._by_uid[20].recent_q
    finally:
        ctrl.detach()


def test_capture_covers_forward_dispatch(monkeypatch):
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    layers = [SimpleNamespace(self_attn=_StubAttn(128, 4, 32)) for _ in range(4)]
    target = SimpleNamespace(model=SimpleNamespace(layers=layers))
    ctrl = FreeLongController(target, layer_idx=2, heads=(0, 1, 2, 3), window=2048)
    target._omlx_drafter = SimpleNamespace(freelong=ctrl, target_layer_ids=[2])
    ctrl.start_request("test", 3072)
    ctrl.append_request("test", mx.zeros((1, 3072, 128), dtype=mx.bfloat16), 0)
    ctrl.bind_uid("test", 13)

    # A verifier can pad the rows and own its dispatch to the backbone.
    # It should not need to know how to route retrieval queries.
    def forward(*args, **kwargs):
        layers[2].self_attn(mx.ones((1, 8, 128), dtype=mx.bfloat16))
        return None, None, None, None

    monkeypatch.setattr(bg, "_call_backbone_impl", forward)
    try:
        bg._call_backbone_captured(
            target,
            mx.array([[5, 4]]),
            [],
            n_confirmed=1,
            capture_layer_ids=[2],
            uids=[13],
        )
        ctrl.record_committed(13, count=2)
        assert ctrl._by_uid[13].recent_q
        assert ctrl._by_uid[13].recent_q[-1].shape[2] == 2
    finally:
        ctrl.detach()


def test_path_layout_never_records_an_unverified_sibling():
    layers = [SimpleNamespace(self_attn=_StubAttn(128, 4, 32)) for _ in range(4)]
    target = SimpleNamespace(model=SimpleNamespace(layers=layers))
    ctrl = FreeLongController(target, layer_idx=2, heads=(0, 1, 2, 3), window=2048)
    ctrl.start_request("test", 3072)
    ctrl.append_request("test", mx.zeros((1, 3072, 128), dtype=mx.bfloat16), 0)
    ctrl.bind_uid("test", 13)
    try:
        q = mx.broadcast_to(mx.arange(8)[None, None, :, None], (1, 4, 8, 32))
        # A path matrix can describe a branch whose second committed token
        # is row 2. Without its chosen path, only the root is certain.
        for path, expected in ((None, [0, 1]), (mx.array([[0, 2]]), [0])):
            layout = SimpleNamespace(requests=1, total=8, path=path)
            ctrl._pending_q[13] = [(q, layout, 0)]
            ctrl.record_committed(13, count=2)
            assert ctrl._by_uid[13].recent_q[-1][0, 0, :, 0].tolist() == expected
    finally:
        ctrl.detach()


def test_uid_keyed_capture_isolates_boundary_emits_and_copy_all_batches():
    layers = [SimpleNamespace(self_attn=_StubAttn(128, 4, 32)) for _ in range(4)]
    target = SimpleNamespace(model=SimpleNamespace(layers=layers))
    ctrl = FreeLongController(target, layer_idx=2, heads=(0, 1, 2, 3), window=2048)

    for rid, uid in (("r0", 20), ("r1", 21)):
        ctrl.start_request(rid, 3072)
        for s in range(0, 3072, 1024):
            ctrl.append_request(rid, mx.zeros((1, 1024, 128), dtype=mx.bfloat16), s)
        ctrl.bind_uid(rid, uid)

    # Orphaned verify capture is cleanly replaced by the next verify capture (replace=True).
    with ctrl.capture_queries(uids=[20, 21], replace=True):
        layers[2].self_attn(mx.full((2, 3, 128), 9.0, dtype=mx.bfloat16))

    # Batched verify for [20, 21]: row 0 has x=+1, row 1 has x=-1.
    x_batch = mx.stack(
        [
            mx.ones((3, 128), dtype=mx.bfloat16),
            -mx.ones((3, 128), dtype=mx.bfloat16),
        ],
        axis=0,
    )
    with ctrl.capture_queries(uids=[20, 21], replace=True):
        layers[2].self_attn(x_batch)

    # Nested boundary 1-token forward for uid=20 (replace=False) settles BEFORE
    # _settle_drafts (LIFO) and must NOT overwrite uid=21's pending query.
    with ctrl.capture_queries(uids=[20], replace=False):
        layers[2].self_attn(mx.full((1, 1, 128), 3.0, dtype=mx.bfloat16))

    # Boundary draft settles first (LIFO pops +3.0), then _settle_drafts pops +1.0 / -1.0.
    ctrl.record_committed(20, count=1)  # boundary (+3.0)
    ctrl.record_committed(20, count=2)  # verify (+1.0)
    ctrl.record_committed(21, count=2)  # verify (-1.0)
    # Extra record_committed without a new capture must not re-record stale queries.
    ctrl.record_committed(20, count=1)

    q20 = _resolve_queries(ctrl._by_uid[20].recent_q)
    q21 = _resolve_queries(ctrl._by_uid[21].recent_q)
    assert len(q20) == 2
    assert q20[0].shape == (1, 4, 1, 32) and q20[1].shape == (1, 4, 2, 32)
    assert len(q21) == 1 and q21[0].shape == (1, 4, 2, 32)
    mx.eval(q20[0], q20[1], q21[0])
    # uid=20 boundary was +3.0, verify +1.0; uid=21 verify was -1.0.
    assert mx.allclose(q20[0], -3.0 * q21[0][:, :, :1, :], atol=1e-2, rtol=1e-2).item()
    assert mx.allclose(q20[1], -q21[0], atol=1e-2, rtol=1e-2).item()

    # _resolve_cache_row keeps _omlx_cache_row=1 on shared B=2 cache, maps extracted B=1 to 0.
    shared_kv = SimpleNamespace(keys=mx.zeros((2, 2, 64, 32), dtype=mx.bfloat16))
    single_kv = SimpleNamespace(keys=mx.zeros((1, 2, 64, 32), dtype=mx.bfloat16))
    row_proxy = SimpleNamespace(uids=[21], _omlx_cache_row=1)
    assert ctrl._resolve_cache_row(21, row_proxy, shared_kv) == 1
    assert ctrl._resolve_cache_row(21, row_proxy, single_kv) == 0


def test_seed_request_abort_inside_final_window_preserves_tail_seeds():
    class _TinyDraftModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                target_layer_ids=[0],
                sliding_window=2048,
                is_causal=False,
                mask_token_id=0,
            )
            self.layers = [
                SimpleNamespace(
                    self_attn=SimpleNamespace(causal=False, is_causal=False)
                )
            ]
            self.fc = nn.Linear(128, 128, bias=False)
            self.hidden_norm = nn.RMSNorm(128)

    layers = [SimpleNamespace(self_attn=_StubAttn(128, 4, 32)) for _ in range(4)]
    target = SimpleNamespace(model=SimpleNamespace(layers=layers))
    draft_model = _TinyDraftModel()
    drafter = DFlashDrafter(draft_model, block_size=4, source_path="stub")
    # Cap store bytes so chunks 0 and 1 fit (~164 KB), chunk 2 (last chunk) aborts.
    ctrl = FreeLongController(
        target, layer_idx=2, heads=(0, 1, 2, 3), window=2048, max_store_bytes=180_000
    )
    drafter.freelong = ctrl
    prompt_len = 3072
    ctrl.start_request("req_cap", prompt_len, start=0)

    c0 = mx.ones((1, 1024, 128), dtype=mx.bfloat16)
    c1 = mx.full((1, 1024, 128), 2.0, dtype=mx.bfloat16)
    c2 = mx.full((1, 1024, 128), 3.0, dtype=mx.bfloat16)
    drafter.seed_request("req_cap", [c0], position=0)
    drafter.seed_request("req_cap", [c1], position=1024)
    assert ctrl.is_capturing("req_cap")
    # Chunk 2 exceeds max_store_bytes on the final chunk: both c1 and c2 must stay.
    drafter.seed_request("req_cap", [c2], position=2048)
    assert not ctrl.is_capturing("req_cap")
    drafter.bind_uid("req_cap", uid=99)
    row = drafter._rows[99]
    assert row.pending_len == 2047
    assert row.end == 3072


@pytest.mark.parametrize("window", [1024, 2048])
@pytest.mark.parametrize("offset", [-1, 0])
def test_retrieve_same_peak_when_last_copy_leaves_ring(window, offset):
    prompt_len, peak = 4096, 900
    attn = _StubAttn()
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)])
    ctrl = FreeLongController(model, layer_idx=0, heads=(0, 1, 2, 3), window=window)
    try:
        ctrl.start_request("r", prompt_len)
        context = mx.zeros((1, prompt_len, 128), dtype=mx.bfloat16)
        context[:, peak] = 4
        ctrl.append_request("r", context, 0)
        ctrl.bind_uid("r", 3)
        x = mx.ones((1, 4, 128), dtype=mx.bfloat16)
        kv = _aligned_kv_cache(attn, x, ctrl, prompt_len, peak)
        batch = SimpleNamespace(uids=[3], prompt_cache=[kv])
        slots = window - 1
        ctrl.record_committed(3, 4)
        first = ctrl.maybe_rebuild(3, batch, [], slots, 4, history_end=prompt_len)
        assert first is not None
        rows = np.asarray(first[0, :, 0].astype(mx.float32))
        copies = np.flatnonzero(rows > 2)
        assert len(copies) >= (1 if window == 1024 else 2)
        trailing = len(rows) - 1 - int(copies[-1])
        advance = slots - trailing - 4 + offset
        for start in range(0, advance, 4):
            ctrl.record_committed(3, min(4, advance - start))
        assert ctrl.wants_score(3)
        history = [mx.zeros((1, advance, 128), dtype=mx.bfloat16)]
        refreshed = ctrl.maybe_rebuild(
            3, batch, history, slots, 4, history_end=prompt_len + advance
        )
        if offset < 0:
            assert refreshed is None
        else:
            assert refreshed is not None
            assert float(mx.max(refreshed).item()) > 2
    finally:
        ctrl.detach()


def test_secondary_span_and_scrolled_near_peak_eviction():
    prompt_len, window, slots = 4096, 2048, 2047
    attn = _StubAttn()
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)])
    ctrl = FreeLongController(model, layer_idx=0, heads=(0, 1, 2, 3), window=window)
    try:
        # Part 1: near peak in the initial ring is skipped until it scrolls out.
        near_peak = 2500
        ctrl.start_request("near", prompt_len)
        ctx_near = mx.zeros((1, prompt_len, 128), dtype=mx.bfloat16)
        ctx_near[:, near_peak] = 5.0
        ctrl.append_request("near", ctx_near, 0)
        ctrl.bind_uid("near", 1)
        x = mx.ones((1, 4, 128), dtype=mx.bfloat16)
        kv_near = _aligned_kv_cache(attn, x, ctrl, prompt_len, near_peak)
        batch_near = SimpleNamespace(uids=[1], prompt_cache=[kv_near])
        ctrl.record_committed(1, 4)
        # prompt_len - near_peak = 1596 <= slots - 4 = 2043 -> still in initial ring.
        assert (
            ctrl.maybe_rebuild(1, batch_near, [], slots, 4, history_end=prompt_len)
            is None
        )
        # Advance to generated = 452 (slots - 452 = 1595 < 1596) -> scrolled out.
        advance_near = slots - (prompt_len - near_peak) - 3
        for start in range(0, advance_near, 4):
            ctrl.record_committed(1, min(4, advance_near - start))
        hist_near = [mx.zeros((1, advance_near, 128), dtype=mx.bfloat16)]
        rebuilt_near = ctrl.maybe_rebuild(
            1, batch_near, hist_near, slots, 4, history_end=prompt_len + advance_near
        )
        assert rebuilt_near is not None
        assert float(mx.max(rebuilt_near).item()) > 3.5

        # Part 2: secondary span loaded on rebuild 1 suppresses rebuild until evicted.
        peak1, peak2 = 900, 1800
        ctrl.start_request("two", prompt_len)
        ctx_two = mx.zeros((1, prompt_len, 128), dtype=mx.bfloat16)
        ctx_two[:, peak1] = 4.0
        ctx_two[:, peak2] = 6.0
        ctrl.append_request("two", ctx_two, 0)
        ctrl.bind_uid("two", 2)
        kv_two = _aligned_kv_cache(attn, x, ctrl, prompt_len, peak1)
        # Plant a slightly weaker secondary peak at peak2 so both spans load together.
        kv_two.keys[:, :, peak2 : peak2 + 1, :] = (
            kv_two.keys[:, :, peak1 : peak1 + 1, :] * 0.85
        )
        batch_two = SimpleNamespace(uids=[2], prompt_cache=[kv_two])
        ctrl.record_committed(2, 4)
        first = ctrl.maybe_rebuild(2, batch_two, [], slots, 4, history_end=prompt_len)
        assert first is not None
        rows = np.asarray(first[0, :, 0].astype(mx.float32))
        sec_hits = np.flatnonzero(rows > 5.0)
        assert len(sec_hits) == 1
        trailing = len(rows) - 1 - int(sec_hits[-1])
        advance_evict = slots - trailing - 4

        # Query now peaks exclusively at peak2.
        kv_peak2 = _aligned_kv_cache(attn, x, ctrl, prompt_len, peak2)
        batch_peak2 = SimpleNamespace(uids=[2], prompt_cache=[kv_peak2])
        for start in range(0, advance_evict - 1, 4):
            ctrl.record_committed(2, min(4, advance_evict - 1 - start))
        hist_before = [mx.zeros((1, advance_evict - 1, 128), dtype=mx.bfloat16)]
        assert (
            ctrl.maybe_rebuild(
                2,
                batch_peak2,
                hist_before,
                slots,
                4,
                history_end=prompt_len + advance_evict - 1,
            )
            is None
        )
        # Advance past rolling cooldown so the next score sees peak2 evicted.
        extra = 64
        for start in range(0, extra, 4):
            ctrl.record_committed(2, min(4, extra - start))
        hist_after = [mx.zeros((1, advance_evict - 1 + extra, 128), dtype=mx.bfloat16)]
        rebuilt_sec = ctrl.maybe_rebuild(
            2,
            batch_peak2,
            hist_after,
            slots,
            4,
            history_end=prompt_len + advance_evict - 1 + extra,
        )
        assert rebuilt_sec is not None
        assert float(mx.max(rebuilt_sec).item()) > 4.5
    finally:
        ctrl.detach()


@pytest.mark.parametrize("mode", ["idle", "no_cache", "gated", "rebuild"])
def test_retrieval_does_not_time_verify_depth(monkeypatch, mode):
    from omlx.speculative.dflash import depth, freelong

    now = [0.0]
    scores = np.full(4096, 0.002, dtype=np.float32)
    if mode == "rebuild":
        scores[900] = 0.09
    calls = []

    def score(*args, **kwargs):
        calls.append(1)
        now[0] += 0.4
        return scores

    monkeypatch.setattr(depth, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(freelong, "score_cached_keys", score)
    sizer = depth.ConfidenceSizer(
        depth.SizerStats(), 15, 7, greedy=True, context=32684, reads=True
    )
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=_StubAttn())])
    ctrl = FreeLongController(model, layer_idx=0, heads=(0, 1, 2, 3), window=1024)
    try:
        ctrl.start_request("r", 4096)
        ctrl.append_request("r", mx.zeros((1, 4096, 128), dtype=mx.bfloat16), 0)
        ctrl.bind_uid("r", 3)
        state = SimpleNamespace(uid=3, depth_sizer=sizer, draft_untimed=False)
        row = SimpleNamespace(
            history=[], history_end=4096, pending=[mx.zeros((1, 1, 128))]
        )
        drafter = SimpleNamespace(
            _row=lambda uid: row,
            _take_pending=lambda r: r.pending,
            _detach_cohort=lambda: None,
            _head_rows_for=lambda pairs: None,
            _grows_tree=lambda jobs: False,
            _draft_batched=lambda *args, **kw: [],
            freelong=ctrl,
            ring_slots=1023,
        )
        cache = SimpleNamespace(keys=mx.zeros((1, 1, 1, 1)))
        batch = SimpleNamespace(prompt_cache=[] if mode == "no_cache" else [cache])
        monkeypatch.setattr(
            "omlx.speculative.dflash.drafter.bg._is_greedy", lambda _: True
        )
        for cycle in range(4):
            sizer.begin(None, 7)
            if cycle == 1 and mode != "idle":
                req = ctrl._by_uid[3]
                req.gen_count = 4
                req.recent_q = [mx.zeros((1, 4, 1, 32))]
            now[0] += 0.1
            DFlashDrafter.draft(drafter, [(batch, state, [], mx.array([1]), None)])
            sizer.note(2, 2)
        sizer.begin(None, 7)
        scored = mode in ("gated", "rebuild")
        assert len(calls) == int(scored)
        assert state.draft_untimed == (mode == "rebuild")
        # The first depth observation is a warmup. Keep both ordinary cycles
        # after a score, even when scoring did not lead to a rebuild.
        ms, count = sizer.stats.table(sizer.context)[0][2]
        assert ms == pytest.approx(100.0)
        assert count == 3 - int(scored)
    finally:
        ctrl.detach()
