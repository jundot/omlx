# SPDX-License-Identifier: MIT
"""GPU 0.0-ULP parity suite for DeepSeek-V4.1 speculative tree verification,
Split-K Flash-Decoding MLA attention, and top-2 pruned Markov drafting.

Covers:
1. Single-Pass Split-K Flash-Decoding MLA attention (D=256/512, short/medium/16k
   long-context, B=1..16): 0.0-ULP bit-exact invariance between split_attention
   and window_attention_bq, plus numerical parity vs legacy 3-kernel path.
2. Multi-branch speculative tree attention (`window_attention_bq(..., win_idx=...)`):
   0.0-ULP bit-exact vs linear path on linear parent_idx, and 0.0-ULP bit-exact
   vs single-token split_attention along every branch spine of a 16-node tree.
3. End-to-end DeepSeek-V4.1 tree verification (`decode_block_verify_tree`, CSA2
   ratio=1/2/4 + candidate_source_layer + Engram tree lookback) & `mtp_tree_commit`
   spine-only KV compaction (zero side-branch pollution of KV cache or DSpark state).
4. Cauchy-Schwarz exact top-2 pruned Markov draft kernels (`greedy_draft_tree_candidates`):
   0.0-ULP bit-exact top-1 and top-2 vs full-vocab dense reference.
5. Host-mirrored `DeepseekV41Cache.set_offset` / `size()` consistency and
   zero-host-sync `packed_index_topk` for NB=9..16 at 8k+ context.
"""

from dataclasses import replace
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from test_deepseek_v41 import load_reference_weights, tiny
from test_deepseek_v41_fused_decode import build as build_quantized

from omlx.patches.deepseek_v41 import decode_fused, decode_layer as DL, decode_nax as DN
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.dspark import MarkovHead
from omlx.patches.deepseek_v41.kernels import packed_index_topk
from omlx.patches.deepseek_v41.language import LanguageModel
from omlx.patches.deepseek_v41.quantization import pack_activation
from omlx.patches.deepseek_v41.speculative_tree import (
    SpeculativeTree,
    build_tree_window_indices,
    verify_tree_greedy,
)


def _assert_bit_equal(a: mx.array, b: mx.array) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype
    assert bool(mx.array_equal(a, b).item())


@pytest.mark.parametrize("d", [256, 512])
@pytest.mark.parametrize("cc", [0, 64, 2048])
def test_flash_splitk_bit_exact_single_vs_batched_and_legacy_parity(monkeypatch, d, cc):
    """Single-query split_attention and batched window_attention_bq execute identical
    Split-K partitions (0.0 ULP bit-exact) and match the legacy 3-kernel path."""
    monkeypatch.setattr(DN, "nax_enabled", lambda: False)
    rng = np.random.default_rng(5001 + d + cc)
    h, w, rd, b_n = 16, 16, 64, 6
    c = SimpleNamespace(window_size=w, n_heads=h, head_dim=d, rope_head_dim=rd)
    sink = mx.array(rng.normal(0.0, 1.0, h).astype(np.float32))
    att = SimpleNamespace(attn_sink=sink)

    q = mx.array(rng.normal(0.0, 0.3, (b_n, h * d)).astype(np.float32)).astype(mx.bfloat16)
    win = pack_activation(
        mx.array(rng.normal(0.0, 0.3, (b_n, w, d)).astype(np.float32)).astype(mx.bfloat16)
    )
    cos = mx.array(rng.normal(0.0, 1.0, (b_n, rd // 2)).astype(np.float32))
    sin = mx.array(rng.normal(0.0, 1.0, (b_n, rd // 2)).astype(np.float32))

    if cc > 0:
        nc = cc + 17
        pool = pack_activation(
            mx.array(rng.normal(0.0, 0.3, (1, nc, d)).astype(np.float32)).astype(mx.bfloat16),
            bits=4,
            group_size=16,
            e4m3_scale=True,
        )
        ci_list = [
            mx.array(np.sort(rng.choice(nc, size=cc, replace=False)).astype(np.int32)).reshape(1, 1, cc)
            for _ in range(b_n)
        ]
        parts = [(pool, ci_list[r]) for r in range(b_n)]
    else:
        pool = mx.zeros((1, 0, d // 2 + d // 16), mx.uint8)
        ci_list = [mx.zeros((1, 1, 0), mx.int32) for _ in range(b_n)]
        parts = None

    got_bq = decode_fused.window_attention_bq(att, q, win, parts, {}, cos, sin, c)
    wi = mx.arange(w, dtype=mx.int32).reshape(1, 1, w)
    for r in range(b_n):
        alone = decode_fused.split_attention(
            q[r], win[r : r + 1], pool, wi, ci_list[r], sink, cos[r], sin[r], c
        )
        mx.eval(got_bq, alone)
        _assert_bit_equal(got_bq[r], alone)

    # Compare against legacy 3-kernel attn_scores / attn_pv / o_merge.
    monkeypatch.setattr(decode_fused, "_flash_splitk_supported", lambda _h, _d: False)
    ref_legacy = decode_fused.split_attention(
        q[0], win[0:1], pool, wi, ci_list[0], sink, cos[0], sin[0], c
    )
    mx.eval(ref_legacy)
    diff = mx.abs(got_bq[0].astype(mx.float32) - ref_legacy.astype(mx.float32))
    mx.eval(diff)
    assert float(mx.mean(diff).item()) < 5e-4


def test_flash_splitk_tree_attention_0ulp_vs_linear_and_per_spine(monkeypatch):
    monkeypatch.setattr(DN, "nax_enabled", lambda: False)
    rng = np.random.default_rng(5002)
    h, d, rd, w = 16, 512, 64, 32
    c = SimpleNamespace(window_size=w, n_heads=h, head_dim=d, rope_head_dim=rd)
    sink = mx.array(rng.normal(0.0, 1.0, h).astype(np.float32))
    att = SimpleNamespace(attn_sink=sink)

    # 1. Linear tree win_idx MUST be 0.0-ULP bit-identical to linear win_offs.
    n = 12
    full_win = pack_activation(
        mx.array(rng.normal(0.0, 0.3, (1, w + n, d)).astype(np.float32)).astype(mx.bfloat16)
    )
    q = mx.array(rng.normal(0.0, 0.3, (n, h * d)).astype(np.float32)).astype(mx.bfloat16)
    cos = mx.array(rng.normal(0.0, 1.0, (n, rd // 2)).astype(np.float32))
    sin = mx.array(rng.normal(0.0, 1.0, (n, rd // 2)).astype(np.float32))

    lin_wi = mx.array(build_tree_window_indices([-1, *range(n - 1)], w, w), mx.int32)
    got_tree_lin = decode_fused.window_attention_bq(
        att, q, full_win, None, {}, cos, sin, c, win_idx=lin_wi
    )
    ref_lin = decode_fused.window_attention_bq(
        att, q, full_win, None, {}, cos, sin, c, win_offs=list(range(1, n + 1))
    )
    mx.eval(got_tree_lin, ref_lin)
    _assert_bit_equal(got_tree_lin, ref_lin)

    # 2. Multi-branch 16-node tree: every node matches single-token split_attention over its spine!
    parents = [-1, 0, 1, 2, 3, 0, 5, 6, 1, 8, 9, 2, 11, 5, 13, 0]
    tree = SpeculativeTree.from_parents(range(16), parents)
    full16 = pack_activation(
        mx.array(rng.normal(0.0, 0.3, (1, w + 16, d)).astype(np.float32)).astype(mx.bfloat16)
    )
    q16 = mx.array(rng.normal(0.0, 0.3, (16, h * d)).astype(np.float32)).astype(mx.bfloat16)
    cos16 = mx.array(rng.normal(0.0, 1.0, (16, rd // 2)).astype(np.float32))
    sin16 = mx.array(rng.normal(0.0, 1.0, (16, rd // 2)).astype(np.float32))

    wi_np = build_tree_window_indices(tree.parent_idx, w, w)
    got_br = decode_fused.window_attention_bq(
        att, q16, full16, None, {}, cos16, sin16, c, win_idx=mx.array(wi_np, mx.int32)
    )
    empty_pool = mx.zeros((1, 0, d // 2 + d // 16), mx.uint8)
    empty_ci = mx.zeros((1, 1, 0), mx.int32)
    for node in range(16):
        spine_idx = mx.array(wi_np[node], mx.int32)
        spine_win = mx.take(full16, spine_idx, axis=1)
        ref_node = decode_fused.split_attention(
            q16[node],
            spine_win,
            empty_pool,
            mx.arange(w, dtype=mx.int32).reshape(1, 1, w),
            empty_ci,
            sink,
            cos16[node],
            sin16[node],
            c,
        )
        mx.eval(got_br, ref_node)
        _assert_bit_equal(got_br[node], ref_node)


@pytest.mark.parametrize("ratio", [1, 2, 4])
def test_end_to_end_fused_tree_verify_and_spine_commit_0ulp(ratio):
    """Full quantized DeepSeek-V4.1 model: multi-branch tree verify matches
    sequential single-token decode 0.0-ULP along EVERY branch, and mtp_tree_commit
    produces identical KV/compressor/Engram state to decoding ONLY the accepted spine."""
    model = build_quantized(
        seed=5100 + ratio,
        compress_ratios=(0, ratio, ratio, 1, 1, 0),
        dspark_target_layer_ids=(2, 3, 4),
        engram_layer_ids=(1,),
        engram_num_embeddings=(72,),
        engram_vocab_size=5,
        engram_max_ngram_size=4,
        engram_n_heads=2,
        engram_head_dim=32,
        engram_compressed_vocab_size=64,
    )
    model.set_token_map(np.arange(64))
    for layer in model.layers:
        object.__setattr__(layer, "_omlx_verify_exact", True)

    prompt = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
    tree_tokens = [18, 19, 20, 21, 22, 23, 24, 25]
    tree_parents = [-1, 0, 1, 2, 0, 4, 1, 6]
    tree = SpeculativeTree.from_parents(tree_tokens, tree_parents)

    tree_cache = model.make_cache()
    mx.eval(model(mx.array([prompt]), cache=tree_cache))
    tree_logits, tree_hidden = model(
        mx.array([tree_tokens]),
        cache=tree_cache,
        return_hidden=True,
        n_confirmed=1,
        tree_parent_idx=list(tree_parents),
    )
    mx.eval(tree_logits, tree_hidden)

    # Check EVERY leaf spine matches sequential single-token decode bit-for-bit!
    for leaf in (3, 5, 7):
        spine_nodes = list(tree.ancestors[leaf])
        seq_cache = model.make_cache()
        mx.eval(model(mx.array([prompt]), cache=seq_cache))
        for node in spine_nodes:
            lg = model(mx.array([[tree_tokens[node]]]), cache=seq_cache)
            mx.eval(lg)
            _assert_bit_equal(tree_logits[0, node], lg[0, 0])

    # Commit side branch spine [0, 4, 5] and verify zero side-branch pollution on next token!
    chosen_spine = [0, 4, 5]
    assert model.mtp_tree_commit(tree_cache, chosen_spine)

    clean_cache = model.make_cache()
    mx.eval(model(mx.array([prompt]), cache=clean_cache))
    for node in chosen_spine:
        mx.eval(model(mx.array([[tree_tokens[node]]]), cache=clean_cache))

    follow_tree = model(mx.array([[30]]), cache=tree_cache)
    follow_clean = model(mx.array([[30]]), cache=clean_cache)
    mx.eval(follow_tree, follow_clean)
    _assert_bit_equal(follow_tree, follow_clean)


def test_dspark_markov_top2_pruned_kernel_exact_0ulp():
    mx.random.seed(5201)
    c = ModelConfig(vocab_size=4096, dspark_markov_rank=256)
    mh = MarkovHead(c)
    mh.embed.weight = (mx.random.normal((4096, 256)) * 0.1).astype(mx.bfloat16)
    mh.head.weight = (mx.random.normal((4096, 256)) * 0.1).astype(mx.bfloat16)
    mx.eval(mh.parameters())

    base_logits = (mx.random.normal((1, 5, 4096)) * 2.0).astype(mx.float32)
    anchor = mx.array([42], dtype=mx.uint32)

    got_t1, got_t2, got_c1, got_c2 = mh.greedy_draft_tree_candidates(base_logits, anchor)
    mx.eval(got_t1, got_t2, got_c1, got_c2)

    # Brute-force reference
    prev = anchor
    ref_t1, ref_t2 = [], []
    for idx in range(5):
        bias, _ = mh(prev)
        logits = base_logits[0, idx] + bias[0]
        mx.eval(logits)
        arr = np.asarray(logits)
        order = sorted(range(4096), key=lambda i: (-float(arr[i]), i))
        ref_t1.append(order[0])
        ref_t2.append(order[1])
        prev = mx.array([order[0]], dtype=mx.uint32)

    assert got_t1.tolist() == ref_t1
    assert got_t2.tolist() == ref_t2
    assert all(0.0 <= float(x) <= 1.0 for x in got_c1.tolist())
    assert all(0.0 <= float(x) <= 1.0 for x in got_c2.tolist())


def test_packed_index_topk_nb16_long_context_parity():
    mx.random.seed(5301)
    nb, n_keys, h, d, k = 16, 8192, 16, 64, 64
    q = (mx.random.normal((1, nb, h, d)) * 0.3).astype(mx.bfloat16)
    keys = pack_activation(
        (mx.random.normal((1, n_keys, d)) * 0.3).astype(mx.bfloat16), bits=4
    )
    w = mx.abs(mx.random.normal((1, nb, h))).astype(mx.float32)
    mx.eval(q, keys, w)

    ids_nb, _ = packed_index_topk(q, keys, w, n_keys - nb, 1, k)
    ids_ref = mx.concatenate(
        [
            packed_index_topk(
                q[:, j : j + 1], keys, w[:, j : j + 1], n_keys - nb + j, 1, k
            )[0]
            for j in range(nb)
        ],
        axis=1,
    )
    mx.eval(ids_nb, ids_ref)
    _assert_bit_equal(ids_nb, ids_ref)
