# SPDX-License-Identifier: Apache-2.0
"""Tests for FreeLong-Q4 long-context retrieval in DFlash drafting."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.cache import KVCache, QuantizedKVCache

from omlx.affine4 import Affine8KVCache
from omlx.speculative.dflash.freelong import (
    FreeLongController,
    Q4ContextStore,
    retrieval_spec,
    score_cached_keys,
    select_working_set,
)


def test_q4_context_store_roundtrip_and_size():
    store = Q4ContextStore(bits=4, group_size=64)
    a = (mx.random.normal((1, 128, 256), key=mx.random.key(1)) * 0.2).astype(
        mx.bfloat16
    )
    b = (mx.random.normal((1, 128, 256), key=mx.random.key(2)) * 0.2).astype(
        mx.bfloat16
    )
    full = mx.concatenate([a, b], axis=1)
    store.append(a)
    store.append(b)
    assert store.total_len == 256
    assert store.nbytes() < full.nbytes // 2

    idx = [10, 11, 200, 201, 255]
    got = store.gather(idx)
    mx.eval(got, full)
    ref = full[:, mx.array(idx, dtype=mx.int32), :]
    assert got.shape == (1, len(idx), 256)
    assert got.dtype == mx.bfloat16
    rel = float(
        (
            mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max()
            / mx.abs(ref.astype(mx.float32)).max()
        ).item()
    )
    assert rel < 0.15


def test_select_working_set_excludes_sink_and_recent_echo():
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
    assert best >= 0.079
    assert len(idxs) <= budget
    assert 1200 in idxs
    assert idxs[-1] == prompt_len - 1

    # Peak inside [prompt_len - budget, prompt_len - 512) triggers the near-rule.
    near_scores = np.full((prompt_len,), 1e-4, dtype=np.float32)
    near_scores[prompt_len - 1000] = 0.09
    near_idxs, near_peak, _ = select_working_set(prompt_len, near_scores, budget=budget)
    assert near_idxs is None
    assert near_peak == prompt_len - 1000

    # Diffuse scores below SCORE_GATE return None (skip rebuild on local tasks).
    flat_scores = np.full((prompt_len,), 0.002, dtype=np.float32)
    flat_idxs, _, _ = select_working_set(prompt_len, flat_scores, budget=budget)
    assert flat_idxs is None


def test_score_cached_keys_finds_peak_across_kv_cache_types():
    prompt_len = 1024
    n_heads = 32
    n_kv = 2
    head_dim = 128
    needle_pos = 180

    k = (
        mx.random.normal((1, n_kv, prompt_len, head_dim), key=mx.random.key(7)) * 0.1
    ).astype(mx.bfloat16)
    v = mx.zeros_like(k)
    # Plant a strong direction at needle_pos on both KV heads and align queries.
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

    for cache in (plain, qkv, aff8):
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


class _StubAttn(nn.Module):
    def __init__(self, hidden: int = 128, n_heads: int = 4, head_dim: int = 32):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.qk_scale_factor = 1.0

    def __call__(self, x, mask=None, cache=None):
        return x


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


def test_controller_captures_queries_rebuilds_once_and_respects_cooldown():
    prompt_len = 4096
    window = 2048
    n_heads = 4
    n_kv = 2
    head_dim = 32
    needle_pos = 300

    layers = [
        SimpleNamespace(self_attn=_StubAttn(128, n_heads, head_dim)) for _ in range(4)
    ]
    target = SimpleNamespace(model=SimpleNamespace(layers=layers))
    ctrl = FreeLongController(target, layer_idx=2, heads=(0, 1, 2, 3), window=window)

    # Short prompt is ignored cleanly.
    ctrl.start_request("short", 1024)
    assert "short" not in ctrl._by_request

    # Long prompt where prefill leaves the last prompt token for BatchGenerator.insert.
    ctrl.start_request("long", prompt_len + 1)
    for start in range(0, prompt_len, 1024):
        chunk = (
            mx.random.normal((1, 1024, 128), key=mx.random.key(start)) * 0.1
        ).astype(mx.bfloat16)
        ctrl.append_request("long", chunk, start)
    ctrl.bind_uid("long", uid=7)
    assert ctrl.has_active_rows()
    assert ctrl._by_uid[7].prompt_len == prompt_len

    # Build a KVCache with a clear distant peak aligned to the stub q_proj outputs.
    x_step = mx.ones((1, 4, 128), dtype=mx.bfloat16)
    with ctrl.capture_queries():
        layers[2].self_attn(x_step)
    assert ctrl._last_verify_q is not None
    q_captured, _ = ctrl._last_verify_q
    # Align KV head 0 with mean of Q heads 0,1 and KV head 1 with mean of Q heads 2,3.
    q0 = q_captured[0, 0:2, 0, :].mean(axis=0)
    q1 = q_captured[0, 2:4, 0, :].mean(axis=0)
    k_peak = mx.stack(
        [
            (q0 / (mx.linalg.norm(q0.astype(mx.float32)) + 1e-6)) * 40.0,
            (q1 / (mx.linalg.norm(q1.astype(mx.float32)) + 1e-6)) * 40.0,
        ],
        axis=0,
    ).astype(mx.bfloat16)[None, :, None, :]
    k = mx.zeros((1, n_kv, prompt_len, head_dim), dtype=mx.bfloat16)
    k = mx.concatenate(
        [k[:, :, :needle_pos, :], k_peak, k[:, :, needle_pos + 1 :, :]],
        axis=2,
    )
    kv = KVCache()
    kv.update_and_fetch(k, mx.zeros_like(k))
    gen_batch = SimpleNamespace(uids=[7], prompt_cache=[None, None, kv, None])

    ctrl.record_committed(7, count=4, row_idx=0)
    assert ctrl.wants_score(7)
    rebuilt = ctrl.maybe_rebuild(
        7, gen_batch, history=[], ring_slots=2047, pending_len=4
    )
    assert rebuilt is not None
    assert rebuilt.shape[0] == 1 and rebuilt.shape[2] == 128
    assert ctrl._by_uid[7].rebuilds == 1

    # Immediate second check is suppressed by cooldown; after release state is gone.
    assert not ctrl.wants_score(7)
    ctrl.release([7])
    assert not ctrl.has_active_rows()


def test_batched_affine8_cache_with_left_padding_scores_each_row():
    from omlx.affine4 import BatchAffine8KVCache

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


def test_packed_layout_captures_distinct_queries_per_request():
    from omlx.patches.mlx_lm_mtp import packed_rows

    n_heads = 4
    head_dim = 32
    layers = [
        SimpleNamespace(self_attn=_StubAttn(128, n_heads, head_dim)) for _ in range(4)
    ]
    target = SimpleNamespace(model=SimpleNamespace(layers=layers))
    ctrl = FreeLongController(target, layer_idx=2, heads=(0, 1, 2, 3), window=2048)

    for rid, uid in (("r0", 10), ("r1", 11)):
        ctrl.start_request(rid, 3072)
        for s in range(0, 3072, 1024):
            ctrl.append_request(rid, mx.zeros((1, 1024, 128), dtype=mx.bfloat16), s)
        ctrl.bind_uid(rid, uid)

    # Packed verify: req 0 has 3 rows (x=+1), req 1 has 4 rows (x=-1), total=7.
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
    with packed_rows.window(layout):
        with ctrl.capture_queries():
            layers[2].self_attn(x_packed)

    ctrl.record_committed(10, count=2, row_idx=0)
    ctrl.record_committed(11, count=3, row_idx=1)
    q0 = ctrl._by_uid[10].recent_q[0]
    q1 = ctrl._by_uid[11].recent_q[0]
    mx.eval(q0, q1)
    assert q0.shape == (1, n_heads, 2, head_dim)
    assert q1.shape == (1, n_heads, 3, head_dim)
    # Row 1 input was -x0, so its captured queries must equal -q0.
    assert mx.allclose(q1[:, :, :2, :], -q0, atol=1e-3, rtol=1e-3).item()


def test_partial_prefix_hit_with_long_suffix_rebuilds_from_base_pos():
    base_pos = 256
    suffix_len = 4096
    prompt_len = base_pos + suffix_len
    n_heads = 4
    n_kv = 2
    head_dim = 32
    needle_pos = 900  # strictly inside [base_pos, prompt_len - 2048)

    layers = [
        SimpleNamespace(self_attn=_StubAttn(128, n_heads, head_dim)) for _ in range(4)
    ]
    target = SimpleNamespace(model=SimpleNamespace(layers=layers))
    ctrl = FreeLongController(target, layer_idx=2, heads=(0, 1, 2, 3), window=2048)

    ctrl.start_request("cached_bos", prompt_len + 1, start=base_pos)
    for offset in range(0, suffix_len, 1024):
        chunk = (
            mx.random.normal((1, 1024, 128), key=mx.random.key(offset + 1)) * 0.1
        ).astype(mx.bfloat16)
        ctrl.append_request("cached_bos", chunk, base_pos + offset)
    ctrl.bind_uid("cached_bos", uid=3)
    assert ctrl._by_uid[3].base_pos == base_pos
    assert ctrl._by_uid[3].prompt_len == prompt_len

    x_step = mx.ones((1, 4, 128), dtype=mx.bfloat16)
    with ctrl.capture_queries():
        layers[2].self_attn(x_step)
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
    k = mx.zeros((1, n_kv, prompt_len, head_dim), dtype=mx.bfloat16)
    k = mx.concatenate(
        [k[:, :, :needle_pos, :], k_peak, k[:, :, needle_pos + 1 :, :]],
        axis=2,
    )
    kv = KVCache()
    kv.update_and_fetch(k, mx.zeros_like(k))
    gen_batch = SimpleNamespace(uids=[3], prompt_cache=[None, None, kv, None])

    ctrl.record_committed(3, count=4, row_idx=0)
    rebuilt = ctrl.maybe_rebuild(
        3, gen_batch, history=[], ring_slots=2047, pending_len=4
    )
    assert rebuilt is not None
    assert ctrl._by_uid[3].active_peak == needle_pos
    assert ctrl._by_uid[3].rebuilds == 1
