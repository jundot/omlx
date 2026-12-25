# SPDX-License-Identifier: MIT
"""Pure-CPU unit tests for DeepSeek-V4.1 multi-branch speculative trees,
SAM+DSpark tree merging, spine KV compaction, Split-K Flash-Decoding LSE math,
and Cauchy-Schwarz top-2 Markov pruning.

Deliberately avoids importing MLX so it runs cleanly on CPU-only hosts and
during GPU-restricted windows.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    path = _ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_st = _load_module("_speculative_tree_cpu", "omlx/patches/deepseek_v41/speculative_tree.py")
_cc = _load_module("_context_copy_cpu", "omlx/patches/mlx_lm_mtp/context_copy.py")

MAX_TREE_NODES = _st.MAX_TREE_NODES
SpeculativeTree = _st.SpeculativeTree
build_dspark_branching_tree = _st.build_dspark_branching_tree
build_spine_compaction_indices = _st.build_spine_compaction_indices
build_tree_attention_mask = _st.build_tree_attention_mask
build_tree_compressed_plan = _st.build_tree_compressed_plan
build_tree_engram_lookback = _st.build_tree_engram_lookback
build_tree_window_indices = _st.build_tree_window_indices
merge_candidate_branches_to_tree = _st.merge_candidate_branches_to_tree
remap_tree_logical_ids = _st.remap_tree_logical_ids
verify_tree_greedy = _st.verify_tree_greedy
ContextCopy = _cc.ContextCopy


def _random_tree(rng: np.random.Generator, n_nodes: int) -> SpeculativeTree:
    parents = [-1]
    for j in range(1, n_nodes):
        parents.append(int(rng.integers(0, j)))
    # Ensure distinct sibling tokens so greedy child lookup is unambiguous.
    tokens = [int(100 + j) for j in range(n_nodes)]
    return SpeculativeTree.from_parents(tokens, parents)


def test_tree_validation_and_linear_detection():
    lin = SpeculativeTree.linear([10, 20, 30, 40])
    assert lin.is_linear
    assert lin.parent_idx == (-1, 0, 1, 2)
    assert lin.pos_offsets == (0, 1, 2, 3)
    assert lin.max_depth == 3
    assert lin.ancestors[-1] == (0, 1, 2, 3)

    # Branching tree: 0 -> 1 -> 2, 0 -> 3 -> 4
    br = SpeculativeTree.from_parents([10, 20, 30, 40, 50], [-1, 0, 1, 0, 3])
    assert not br.is_linear
    assert br.pos_offsets == (0, 1, 2, 1, 2)
    assert br.children[0] == (1, 3)
    assert br.ancestors[4] == (0, 3, 4)

    with pytest.raises(ValueError):
        SpeculativeTree.from_parents([1] * (MAX_TREE_NODES + 1), [-1, *range(MAX_TREE_NODES)])
    with pytest.raises(ValueError):
        SpeculativeTree.from_parents([1, 2], [0, 0])  # root must be -1
    with pytest.raises(ValueError):
        SpeculativeTree.from_parents([1, 2, 3], [-1, 2, 0])  # non-topological


def test_tree_attention_mask_linear_and_branching():
    # Linear chain -> exact lower-triangular mask
    n = 8
    lin_mask = build_tree_attention_mask([-1, *range(n - 1)])
    np.testing.assert_array_equal(lin_mask, np.tril(np.ones((n, n), dtype=bool)))

    # Multi-branch tree: siblings MUST NOT attend to each other
    parents = [-1, 0, 1, 0, 3, 1]  # 0->1->2, 0->1->5, 0->3->4
    mask = build_tree_attention_mask(parents)
    assert mask.shape == (6, 6)
    assert mask[2, 0] and mask[2, 1] and mask[2, 2]
    assert not mask[2, 3] and not mask[2, 4] and not mask[2, 5]
    assert mask[4, 0] and mask[4, 3] and mask[4, 4]
    assert not mask[4, 1] and not mask[4, 2] and not mask[4, 5]
    assert mask[5, 0] and mask[5, 1] and mask[5, 5]
    assert not mask[5, 2] and not mask[5, 3] and not mask[5, 4]


@pytest.mark.parametrize("window_size,old_len", [(8, 8), (8, 3), (8, 0), (16, 16), (128, 128)])
def test_tree_window_indices_match_linear_and_sequential_spine_oracle(window_size, old_len):
    # Linear chain with full window MUST match arange(q + 1, q + 1 + W) bit-for-bit.
    n = min(16, window_size)
    lin_parents = [-1, *range(n - 1)]
    lin_idx = build_tree_window_indices(lin_parents, window_size, old_len)
    if old_len == window_size:
        for q in range(n):
            np.testing.assert_array_equal(
                lin_idx[q], np.arange(q + 1, q + 1 + window_size, dtype=np.int32)
            )

    # Random 16-node tree: verify every node q sees ONLY prefix + its own ancestors.
    rng = np.random.default_rng(100 + window_size * 7 + old_len)
    tree = _random_tree(rng, 16)
    win_idx = build_tree_window_indices(tree.parent_idx, window_size, old_len)
    for q in range(tree.size):
        # Simulate decoding only tree.ancestors[q] sequentially after old_len prefix rows.
        seq_rows = list(range(old_len)) + [old_len + a for a in tree.ancestors[q]]
        if len(seq_rows) >= window_size:
            expected = np.asarray(seq_rows[-window_size:], dtype=np.int32)
        else:
            expected = np.full(window_size, -1, dtype=np.int32)
            expected[window_size - len(seq_rows) :] = np.asarray(seq_rows, dtype=np.int32)
        np.testing.assert_array_equal(win_idx[q], expected)
        # No non-ancestor tree node may ever appear in win_idx[q].
        allowed = set(range(old_len)) | {old_len + a for a in tree.ancestors[q]} | {-1}
        assert set(win_idx[q].tolist()).issubset(allowed)


@pytest.mark.parametrize("ratio", [1, 2, 4, 8])
@pytest.mark.parametrize("start", [0, 1, 3, 4, 5, 7, 15, 32])
def test_tree_compressed_plan_and_spine_compaction_match_sequential_oracle(ratio, start):
    rng = np.random.default_rng(ratio * 1000 + start)
    tree = _random_tree(rng, 16)
    plan = build_tree_compressed_plan(tree.parent_idx, start, ratio)

    # Create synthetic unique token embeddings (prefix + tree) and verify every
    # node's completed compressed groups match sequential compression along its spine.
    prefix_toks = [-(i + 1) for i in range(start)]
    rem = start % ratio
    prefix_partial = prefix_toks[start - rem :] if rem else []
    full_proj_table = prefix_partial + list(tree.tokens)

    # Verify each completing group's gathered tokens.
    group_contents = []
    for g_idx, u in enumerate(plan.completing_nodes):
        gathered = [full_proj_table[int(ix)] for ix in plan.group_gather_indices[g_idx]]
        group_contents.append(tuple(gathered))
        spine_toks = prefix_toks + [tree.tokens[a] for a in tree.ancestors[u]]
        assert len(spine_toks) % ratio == 0
        assert gathered == spine_toks[-ratio:]
        assert plan.group_positions[g_idx] == len(spine_toks) - ratio

    # Verify every query node q sees the exact logical groups of its spine.
    for q in range(tree.size):
        spine_toks = prefix_toks + [tree.tokens[a] for a in tree.ancestors[q]]
        total_groups = len(spine_toks) // ratio
        assert plan.query_visible_groups[q] == total_groups
        new_groups = total_groups - (start // ratio)
        # Logical IDs -> physical row remap check
        logical = np.arange(total_groups, dtype=np.int32)
        if logical.size > 0:
            mat = np.full((tree.size, logical.size), -1, dtype=np.int32)
            mat[q] = logical
            phys = remap_tree_logical_ids(mat, plan)[q]
            for g in range(start // ratio):
                assert phys[g] == g
            for step in range(new_groups):
                loc = int(phys[start // ratio + step]) - (start // ratio)
                assert 0 <= loc < len(group_contents)
                want_slice = tuple(
                    spine_toks[(start // ratio + step) * ratio : (start // ratio + step + 1) * ratio]
                )
                assert group_contents[loc] == want_slice

    # Verify spine-only KV & compressor compaction for EVERY node as spine endpoint.
    window_size = 12
    old_len = min(start, window_size)
    full_window = list(range(start - old_len, start)) + list(tree.tokens)
    for end_node in range(tree.size):
        accept_path = list(tree.ancestors[end_node])
        comp = build_spine_compaction_indices(
            tree,
            accept_path,
            window_size=window_size,
            old_len=old_len,
            start=start,
            ratio=ratio,
        )
        spine_toks = prefix_toks + [tree.tokens[a] for a in accept_path]
        assert comp.end_offset == len(spine_toks)

        # Window compaction matches exact last min(len, W) tokens of prefix + spine.
        compacted_win = [full_window[int(ix)] for ix in comp.window_indices]
        expected_win = (list(range(start - old_len, start)) + [tree.tokens[a] for a in accept_path])[-window_size:]
        assert compacted_win == expected_win

        # Compressed group compaction matches exact newly completed groups of spine.
        accepted_groups = [group_contents[g] for g in comp.accepted_local_groups]
        expected_new = [
            tuple(spine_toks[g * ratio : (g + 1) * ratio])
            for g in range(start // ratio, len(spine_toks) // ratio)
        ]
        assert accepted_groups == expected_new

        # Partial compressor buffer matches exact trailing (len % ratio) tokens of spine.
        if ratio > 1:
            partial_toks = [full_proj_table[int(ix)] for ix in comp.partial_compressor_indices]
            tail_n = len(spine_toks) % ratio
            expected_partial = spine_toks[-tail_n:] if tail_n else []
            assert partial_toks == expected_partial


def test_tree_engram_lookback_matches_per_spine_linear_oracle():
    rng = np.random.default_rng(777)
    tree = _random_tree(rng, 16)
    depth = 3
    pad_id = 2
    history = np.array([[10, -1, 12]], dtype=np.int64)  # includes an image sentinel -1
    tokens = np.array([[50 + j if j != 4 else -1 for j in range(16)]], dtype=np.int64)

    got = build_tree_engram_lookback(tokens, tree.parent_idx, history, depth, pad_id)
    assert got.shape == (1, 16, depth + 1)

    for j in range(16):
        # Linear oracle over ONLY tree.ancestors[j]
        spine = np.array([[tokens[0, a] for a in tree.ancestors[j]]], dtype=np.int64)
        joined = np.concatenate([history, spine], axis=1)
        pos = depth + len(tree.ancestors[j]) - 1
        blocked = False
        expected = []
        for shift in range(depth + 1):
            val = int(joined[0, pos - shift])
            if val == -1:
                blocked = True
            expected.append(pad_id if blocked else val)
        np.testing.assert_array_equal(got[0, j], np.asarray(expected, dtype=np.int64))


def test_verify_tree_greedy_accepts_alternate_branch_and_bonus():
    # Tree:
    # 0(root=10) -> 1(20) -> 2(30) -> 3(40)
    #            -> 4(21) -> 5(31)
    #               1 -> 6(32)
    tree = merge_candidate_branches_to_tree(
        root_token=10,
        branches=[
            [20, 30, 40],
            [21, 31],
            [20, 32],
        ],
    )
    assert tree.size == 7
    assert not tree.is_linear

    # Case 1: Target rejects primary child 20 at root, but matches alternate branch [21, 31] + bonus 99!
    preds = [21, 0, 0, 0, 31, 99, 0]
    path, emit = verify_tree_greedy(tree, preds)
    assert [tree.tokens[u] for u in path] == [10, 21, 31]
    assert emit == 99

    # Case 2: Target accepts 20, rejects 30, rescued by sibling branch 32 + bonus 88!
    preds2 = [20, 32, 0, 0, 0, 0, 88]
    path2, emit2 = verify_tree_greedy(tree, preds2)
    assert [tree.tokens[u] for u in path2] == [10, 20, 32]
    assert emit2 == 88

    # Case 3: Target rejects all children at root -> emits correction directly.
    preds3 = [777, 0, 0, 0, 0, 0, 0]
    path3, emit3 = verify_tree_greedy(tree, preds3)
    assert path3 == [0]
    assert emit3 == 777


def test_dspark_branching_and_sam_hybrid_tree_builder():
    # High confidence everywhere + no SAM -> collapses cleanly to linear chain.
    lin = build_dspark_branching_tree(
        root_token=1,
        top1_tokens=[2, 3, 4, 5],
        top1_conf=[0.95, 0.92, 0.90, 0.88],
        top2_tokens=[20, 30, 40, 50],
        top2_conf=[0.02, 0.03, 0.04, 0.05],
    )
    assert lin.is_linear
    assert lin.tokens == (1, 2, 3, 4, 5)

    # Low confidence at positions 0 and 2 -> attaches ranked top-2 branches + optional 2-step tail.
    br = build_dspark_branching_tree(
        root_token=1,
        top1_tokens=[2, 3, 4, 5],
        top1_conf=[0.52, 0.91, 0.48, 0.90],
        top2_tokens=[20, 30, 40, 50],
        top2_conf=[0.38, 0.04, 0.35, 0.05],
        alt_continuations={0: [21]},
        max_nodes=16,
    )
    assert not br.is_linear
    assert br.size <= 16
    # Root has children 2 (primary) and 20 (alt); node for 20 has child 21.
    root_child_toks = [br.tokens[c] for c in br.children[0]]
    assert root_child_toks == [2, 20]
    alt0_node = br.children[0][1]
    assert [br.tokens[c] for c in br.children[alt0_node]] == [21]

    # Competing SAM branches + DSpark merge with prefix deduplication & 16-node cap.
    common = [901, 902, 903, 904, 905, 906, 907, 908]
    history = (
        common + [10, 11, 12, 13, 14, 15]
        + [700, 701]
        + common + [10, 11, 99, 98, 97, 96]
        + [800, 801]
        + common
    )
    copier = ContextCopy(wide_window=True, wide_after_one_window=True)
    copier.extend(history, [])
    branches = copier.propose_branches(limit=6, max_branches=3)
    assert len(branches) == 2
    conts = [b for _, b in branches]
    assert [10, 11, 99, 98, 97, 96] in conts
    assert [10, 11, 12, 13, 14, 15] in conts

    hybrid = build_dspark_branching_tree(
        root_token=908,
        top1_tokens=[10, 11, 55, 56],
        top1_conf=[0.95, 0.90, 0.50, 0.80],
        top2_tokens=[19, 29, 65, 66],
        top2_conf=[0.02, 0.03, 0.30, 0.10],
        sam_branches=conts,
        max_nodes=16,
    )
    assert not hybrid.is_linear
    assert hybrid.size <= 16
    # Shared prefix [10, 11] must be deduplicated into a single chain off root!
    assert len(hybrid.children[0]) == 1
    n10 = hybrid.children[0][0]
    assert hybrid.tokens[n10] == 10
    assert len(hybrid.children[n10]) == 1
    n11 = hybrid.children[n10][0]
    assert hybrid.tokens[n11] == 11
    # All three competing continuations (55, 99, 12, plus alt 65) branch cleanly from n11!
    branch_toks = {hybrid.tokens[c] for c in hybrid.children[n11]}
    assert {55, 99, 12, 65}.issubset(branch_toks)


def _cpu_flash_split_count(h: int, count: int) -> int:
    n_tiles = max(1, (int(count) + 7) // 8)
    if n_tiles <= 1:
        return 1
    hg = max(1, int(h) // 8)
    if n_tiles <= 32:
        target = (152 + hg - 1) // hg
    elif n_tiles <= 512:
        target = max(32, (228 + hg - 1) // hg)
    else:
        target = max(64, (456 + hg - 1) // hg)
    return min(n_tiles, min(target, 64))


@pytest.mark.parametrize("count", [4, 128, 2176, 16384])
def test_splitk_flash_decoding_online_lse_cpu_reference(count):
    """Verify exact deterministic Split-K online-LSE reduction vs full softmax
    (including padded invalid slots and large attention sinks)."""
    rng = np.random.default_rng(400 + count)
    h, d = 8, 16
    ns = _cpu_flash_split_count(h=64, count=count)
    # Simulate 64-head split count on smaller synthetic H,D to keep test instant.
    q = rng.normal(0.0, 0.5, size=(h, d)).astype(np.float32)
    kv = rng.normal(0.0, 0.5, size=(count, d)).astype(np.float32)
    valid = np.ones(count, dtype=bool)
    valid[: min(3, count // 2)] = False  # leading -1 padded slots
    sink = rng.normal(0.0, 2.0, size=(h,)).astype(np.float32)
    sink[0] = 25.0  # extreme sink > max(scores) tests overflow-safe sink merge
    scale = float(d**-0.5)

    # Full FP32 reference
    scores = (q @ kv.T) * scale
    scores[:, ~valid] = -np.inf
    m_ref = np.maximum(np.max(scores, axis=-1), sink)
    p_ref = np.where(valid[None, :], np.exp(scores - m_ref[:, None]), 0.0)
    den_ref = np.sum(p_ref, axis=-1) + np.exp(sink - m_ref)
    out_ref = (p_ref @ kv) / den_ref[:, None]

    # Split-K 8-key tile online softmax + deterministic ascending-split LSE merge
    n_tiles = (count + 7) // 8
    pv_part = np.zeros((h, ns, d), dtype=np.float32)
    m_part = np.full((h, ns), -np.inf, dtype=np.float32)
    d_part = np.zeros((h, ns), dtype=np.float32)
    for sp in range(ns):
        t_start = (n_tiles * sp) // ns
        t_end = (n_tiles * (sp + 1)) // ns
        m_run = np.full((h,), -np.inf, dtype=np.float32)
        den_run = np.zeros((h,), dtype=np.float32)
        acc = np.zeros((h, d), dtype=np.float32)
        for t in range(t_start, t_end):
            lo, hi = t * 8, min((t + 1) * 8, count)
            v_slice = valid[lo:hi]
            if not np.any(v_slice):
                continue
            s_t = (q @ kv[lo:hi].T) * scale
            s_t[:, ~v_slice] = -np.inf
            rmax = np.max(s_t, axis=-1)
            m_new = np.maximum(m_run, rmax)
            corr = np.where(np.isneginf(m_run), 0.0, np.exp(m_run - m_new))
            p_t = np.where(v_slice[None, :], np.exp(s_t - m_new[:, None]), 0.0)
            den_run = den_run * corr + np.sum(p_t, axis=-1)
            acc = acc * corr[:, None] + (p_t @ kv[lo:hi])
            m_run = m_new
        pv_part[:, sp, :] = acc
        m_part[:, sp] = m_run
        d_part[:, sp] = den_run

    # Deterministic ascending merge (exact mirror of _O_MERGE_FLASH_SPLITK_BODY)
    m = np.full((h,), -np.inf, dtype=np.float32)
    den = np.zeros((h,), dtype=np.float32)
    acc = np.zeros((h, d), dtype=np.float32)
    for sp in range(ns):
        ms = m_part[:, sp]
        ds = d_part[:, sp]
        active = ds > 0.0
        m_new = np.where(active, np.maximum(m, ms), m)
        c_old = np.where(active & (den > 0.0), np.exp(m - m_new), np.where(active, 0.0, 1.0))
        c_new = np.where(active, np.exp(ms - m_new), 0.0)
        den = den * c_old + ds * c_new
        acc = acc * c_old[:, None] + pv_part[:, sp, :] * c_new[:, None]
        m = m_new
    m_final = np.maximum(m, sink)
    c_acc = np.exp(m - m_final)
    out_got = (acc * c_acc[:, None]) / (den * c_acc + np.exp(sink - m_final))[:, None]

    np.testing.assert_allclose(out_got, out_ref, rtol=1e-5, atol=1e-5)


def test_cauchy_schwarz_top2_markov_pruning_exact_cpu_reference():
    """Verify Cauchy-Schwarz top-2 pruning matches brute-force top-2 bit-for-bit,
    including exact lowest-index tie-breaking."""
    rng = np.random.default_rng(202612)
    vocab, rank = 4096, 64
    base = rng.normal(0.0, 2.5, size=(vocab,)).astype(np.float32)
    base[123] = 14.0
    base[777] = 14.0  # intentional tie with 123
    base[3000] = 13.8
    emb = rng.normal(0.0, 0.2, size=(rank,)).astype(np.float32)
    head_w = rng.normal(0.0, 0.1, size=(vocab, rank)).astype(np.float32)
    head_w[123] = 0.0
    head_w[777] = 0.0  # preserve exact tie

    w_norm = np.sqrt(np.sum(head_w * head_w, axis=-1))
    e_norm_safe = float(np.sqrt(np.sum(emb * emb)) * 1.001)

    # Brute-force reference with lowest-index tie-breaking
    full = base + head_w @ emb
    order = sorted(range(vocab), key=lambda i: (-float(full[i]), i))
    ref_i1, ref_i2 = order[0], order[1]

    # Stage 0: top-2 seeds from base_logits -> global_lb = min(v0, v1)
    seeds = np.argpartition(-base, 1)[:2]
    v_s0 = float(base[seeds[0]] + np.dot(head_w[seeds[0]], emb))
    v_s1 = float(base[seeds[1]] + np.dot(head_w[seeds[1]], emb))
    global_lb = min(v_s0, v_s1)

    # Stage 1: prune rows with ub < global_lb
    margin = np.maximum(1e-4, np.abs(base) * 1e-5)
    ub = e_norm_safe * w_norm + base + margin
    surviving = np.flatnonzero(~(ub < global_lb))
    assert len(surviving) < vocab // 4  # confirms high pruning rate

    v1, i1, v2, i2 = -np.inf, 0xFFFFFFFF, -np.inf, 0xFFFFFFFF
    for r in surviving:
        ri = int(r)
        if ub[ri] < v2:
            continue
        val = float(base[ri] + np.dot(head_w[ri], emb))
        if val > v1 or (val == v1 and ri < i1):
            if ri != i1:
                v2, i2 = v1, i1
            v1, i1 = val, ri
        elif ri != i1 and (val > v2 or (val == v2 and ri < i2)):
            v2, i2 = val, ri

    assert (i1, i2) == (ref_i1, ref_i2)
    assert i1 == 123 and i2 == 777
