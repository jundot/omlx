# SPDX-License-Identifier: MIT
"""Pure-CPU multi-branch speculative tree topology, builders, and compaction indices.

Deliberately avoids importing MLX so all tree construction, mask generation,
causal window/compressed-KV index planning, greedy tree acceptance, and
spine-only KV cache compaction logic can be tested directly on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MAX_TREE_NODES = 16


@dataclass(frozen=True)
class SpeculativeTree:
    """Rooted speculative verification tree in topological order (node 0 = root).

    Invariants:
    - ``1 <= len(tokens) == len(parent_idx) <= MAX_TREE_NODES``
    - ``parent_idx[0] == -1``
    - ``0 <= parent_idx[j] < j`` for every ``1 <= j < len(tokens)``
    - ``pos_offsets[0] == 0`` and ``pos_offsets[j] == pos_offsets[parent_idx[j]] + 1``
    """

    tokens: Tuple[int, ...]
    parent_idx: Tuple[int, ...]
    pos_offsets: Tuple[int, ...]
    children: Tuple[Tuple[int, ...], ...]
    ancestors: Tuple[Tuple[int, ...], ...]
    is_linear: bool
    max_depth: int

    @property
    def size(self) -> int:
        return len(self.tokens)

    @classmethod
    def from_parents(
        cls, tokens: Sequence[int], parent_idx: Sequence[int]
    ) -> "SpeculativeTree":
        toks = tuple(int(t) for t in tokens)
        parents = tuple(int(p) for p in parent_idx)
        n = len(toks)
        if n < 1 or n > MAX_TREE_NODES:
            raise ValueError(
                f"Speculative tree node count {n} outside [1, {MAX_TREE_NODES}]"
            )
        if len(parents) != n:
            raise ValueError("tokens and parent_idx lengths must match")
        if parents[0] != -1:
            raise ValueError("Root node 0 must have parent_idx == -1")

        pos_offsets: List[int] = [0] * n
        child_lists: List[List[int]] = [[] for _ in range(n)]
        anc_lists: List[Tuple[int, ...]] = [(0,)]
        for j in range(1, n):
            p = parents[j]
            if not 0 <= p < j:
                raise ValueError(
                    f"Node {j} has invalid parent {p}; tree must be topologically ordered"
                )
            pos_offsets[j] = pos_offsets[p] + 1
            child_lists[p].append(j)
            anc_lists.append(anc_lists[p] + (j,))

        is_linear = all(parents[j] == j - 1 for j in range(1, n))
        return cls(
            tokens=toks,
            parent_idx=parents,
            pos_offsets=tuple(pos_offsets),
            children=tuple(tuple(c) for c in child_lists),
            ancestors=tuple(anc_lists),
            is_linear=is_linear,
            max_depth=max(pos_offsets),
        )

    @classmethod
    def linear(cls, tokens: Sequence[int]) -> "SpeculativeTree":
        n = len(tokens)
        return cls.from_parents(tokens, [-1, *range(n - 1)])


@dataclass(frozen=True)
class TreeCompressedPlan:
    """Causal group-completion and index-remapping plan for CSA2 compressed layers.

    For a tree verified starting at sequence offset ``start`` with compression
    ratio ``ratio >= 1``:
    - ``prefix_groups = start // ratio`` committed groups already exist before
      the verify forward, plus ``rem = start % ratio`` partial rows in
      ``cache[4]`` / ``cache[5]``.
    - A tree node ``u`` completes a new ``ratio``-token group iff
      ``(start + pos_offsets[u] + 1) % ratio == 0``. Because each node has a
      unique ancestor spine, each completing node defines one unique group.
    - ``group_gather_indices`` (shape ``[M, ratio]`` int32) indexes into
      ``concat(prefix_partial[0..rem-1], tree_proj[0..N-1])`` for each of the
      ``M`` newly completed groups in topological order.
    - ``query_local_groups`` (shape ``[N, max_new_groups]`` int32) lists the
      local group indices (``0..M-1``, padded with ``-1``) causally visible to
      each query node ``q`` at logical positions ``prefix_groups + 0 ..``.
    """

    ratio: int
    start: int
    prefix_groups: int
    rem: int
    completing_nodes: Tuple[int, ...]
    node_to_group: Dict[int, int]
    group_gather_indices: np.ndarray
    group_positions: Tuple[int, ...]
    query_local_groups: np.ndarray
    query_visible_groups: Tuple[int, ...]
    max_new_groups: int


@dataclass(frozen=True)
class SpineCompactionPlan:
    """Exact gather indices to compact KV and compressor caches onto ``accept_path``."""

    accept_path: Tuple[int, ...]
    end_offset: int
    window_indices: np.ndarray
    accepted_local_groups: Tuple[int, ...]
    partial_compressor_indices: np.ndarray


def _ancestors_from_parents(parent_idx: Sequence[int]) -> List[Tuple[int, ...]]:
    n = len(parent_idx)
    if n < 1 or n > MAX_TREE_NODES:
        raise ValueError(f"Tree node count {n} outside [1, {MAX_TREE_NODES}]")
    if int(parent_idx[0]) != -1:
        raise ValueError("Root node 0 must have parent_idx == -1")
    anc: List[Tuple[int, ...]] = [(0,)]
    for j in range(1, n):
        p = int(parent_idx[j])
        if not 0 <= p < j:
            raise ValueError(f"Invalid parent {p} for node {j}")
        anc.append(anc[p] + (j,))
    return anc


def build_tree_attention_mask(parent_idx: Sequence[int]) -> np.ndarray:
    """Build exact ``[N, N]`` boolean causal ancestor mask (``mask[q, k]``)."""
    anc = _ancestors_from_parents(parent_idx)
    n = len(anc)
    mask = np.zeros((n, n), dtype=bool)
    for q, path in enumerate(anc):
        for k in path:
            mask[q, k] = True
    return mask


def build_tree_window_indices(
    parent_idx: Sequence[int], window_size: int, old_len: int
) -> np.ndarray:
    """Build exact ``[N, window_size]`` int32 window row indices for tree attention.

    Indices address ``full = concat(old[:, :old_len], tree_packed[0..N-1])``.
    For a linear chain ``parent_idx = [-1, 0, 1, ..., N-2]`` with
    ``old_len == window_size``, row ``q`` is exactly ``arange(q + 1, q + 1 + W)``,
    guaranteeing 0.0-ULP bit-identity with the linear verify path.
    """
    anc = _ancestors_from_parents(parent_idx)
    n = len(anc)
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if old_len < 0 or old_len > window_size:
        raise ValueError(f"old_len {old_len} outside [0, {window_size}]")

    out = np.full((n, window_size), -1, dtype=np.int32)
    prefix = list(range(old_len))
    for q, path in enumerate(anc):
        timeline = prefix + [old_len + a for a in path]
        total = len(timeline)
        if total >= window_size:
            out[q] = np.asarray(timeline[-window_size:], dtype=np.int32)
        else:
            out[q, window_size - total :] = np.asarray(timeline, dtype=np.int32)
    return out


def build_tree_compressed_plan(
    parent_idx: Sequence[int], start: int, ratio: int
) -> TreeCompressedPlan:
    """Build the causal compressed-KV and indexer group plan for a verify tree."""
    if ratio <= 0:
        raise ValueError("ratio must be positive")
    if start < 0:
        raise ValueError("start must be non-negative")
    anc = _ancestors_from_parents(parent_idx)
    n = len(anc)
    prefix_groups = start // ratio
    rem = start % ratio

    completing_nodes: List[int] = []
    node_to_group: Dict[int, int] = {}
    gather_rows: List[List[int]] = []
    group_positions: List[int] = []

    prefix_partial = list(range(rem))
    for u, path in enumerate(anc):
        abs_pos = start + len(path) - 1
        if (abs_pos + 1) % ratio == 0:
            g_idx = len(completing_nodes)
            completing_nodes.append(u)
            node_to_group[u] = g_idx
            timeline = prefix_partial + [rem + a for a in path]
            gather_rows.append(timeline[-ratio:])
            group_positions.append(((abs_pos + 1) // ratio - 1) * ratio)

    query_lists: List[List[int]] = []
    query_visible: List[int] = []
    for path in anc:
        local = [node_to_group[a] for a in path if a in node_to_group]
        query_lists.append(local)
        query_visible.append(prefix_groups + len(local))

    max_new = max((len(x) for x in query_lists), default=0)
    query_local = np.full((n, max_new), -1, dtype=np.int32)
    for q, local in enumerate(query_lists):
        if local:
            query_local[q, : len(local)] = np.asarray(local, dtype=np.int32)

    gather_arr = (
        np.asarray(gather_rows, dtype=np.int32)
        if gather_rows
        else np.zeros((0, ratio), dtype=np.int32)
    )
    return TreeCompressedPlan(
        ratio=ratio,
        start=start,
        prefix_groups=prefix_groups,
        rem=rem,
        completing_nodes=tuple(completing_nodes),
        node_to_group=node_to_group,
        group_gather_indices=gather_arr,
        group_positions=tuple(group_positions),
        query_local_groups=query_local,
        query_visible_groups=tuple(query_visible),
        max_new_groups=max_new,
    )


def remap_tree_logical_ids(
    logical_ids: np.ndarray, plan: TreeCompressedPlan
) -> np.ndarray:
    """Remap logical compressed-KV indices ``[N, K]`` to physical rows in
    ``concat(prefix_kv[0..prefix_groups-1], tree_group_kv[0..M-1])``."""
    ids = np.asarray(logical_ids, dtype=np.int32)
    out = ids.copy()
    if plan.max_new_groups == 0:
        return out
    n, k = out.shape
    pg = plan.prefix_groups
    for q in range(n):
        for j in range(k):
            val = int(out[q, j])
            if val >= pg:
                step = val - pg
                if step < plan.max_new_groups:
                    loc = int(plan.query_local_groups[q, step])
                    out[q, j] = (pg + loc) if loc >= 0 else -1
                else:
                    out[q, j] = -1
    return out


def build_tree_engram_lookback(
    tokens: np.ndarray,
    parent_idx: Sequence[int],
    history: np.ndarray,
    depth: int,
    pad_id: int,
) -> np.ndarray:
    """Build exact ``[1, N, depth + 1]`` Engram n-gram lookback table along tree ancestors.

    Mirrors ``NgramHash.__call__`` shift-by-shift lookback semantics (including
    ``-1`` boundary/image blocking filled with ``pad_id``), walking ``parent_idx``
    instead of linear array indices.
    """
    tok = np.asarray(tokens, dtype=np.int64)
    hist = np.asarray(history, dtype=np.int64)
    if tok.ndim != 2 or tok.shape[0] != 1:
        raise ValueError("Tree Engram hashing requires batch size 1")
    n = int(tok.shape[1])
    if len(parent_idx) != n:
        raise ValueError("parent_idx length must match token count")
    if hist.shape != (1, depth):
        raise ValueError(f"Expected history shape (1, {depth}), got {hist.shape}")

    anc = _ancestors_from_parents(parent_idx)
    out = np.full((1, n, depth + 1), int(pad_id), dtype=np.int64)
    hist_row = hist[0]
    tok_row = tok[0]

    for j, path in enumerate(anc):
        # Chronological lookback ending at node j: hist[-depth..] + [tok[a] for a in path]
        path_len = len(path)
        blocked = False
        for shift in range(depth + 1):
            if shift < path_len:
                val = int(tok_row[path[path_len - 1 - shift]])
            else:
                h_idx = depth - 1 - (shift - path_len)
                val = int(hist_row[h_idx]) if h_idx >= 0 else -1
            if val == -1:
                blocked = True
            out[0, j, shift] = int(pad_id) if blocked else val
    return out


def verify_tree_greedy(
    tree: SpeculativeTree, target_preds: Sequence[int]
) -> Tuple[List[int], int]:
    """Walk ``tree`` greedily against target argmax predictions ``target_preds``.

    ``target_preds[u]`` is the target model's greedy next-token prediction after
    node ``u``. Starting at root ``0``, follows the matching direct child until
    no child matches. Returns ``(accept_path, emit_last_id)`` where:
    - ``accept_path`` is ``[0, c_1, ..., c_m]`` (length ``m + 1``),
    - accepted draft tokens are ``[tree.tokens[u] for u in accept_path[1:]]``,
    - ``emit_last_id == int(target_preds[accept_path[-1]])`` is the bonus or
      correction token.
    """
    if len(target_preds) != tree.size:
        raise ValueError(
            f"target_preds length {len(target_preds)} != tree size {tree.size}"
        )
    accept_path = [0]
    cur = 0
    while True:
        pred = int(target_preds[cur])
        matched = -1
        for child in tree.children[cur]:
            if tree.tokens[child] == pred:
                matched = child
                break
        if matched < 0:
            return accept_path, pred
        accept_path.append(matched)
        cur = matched


def build_spine_compaction_indices(
    tree: SpeculativeTree,
    accept_path: Sequence[int],
    *,
    window_size: int,
    old_len: int,
    start: int,
    ratio: int,
) -> SpineCompactionPlan:
    """Compute exact gather indices to compact KV & compressor caches onto ``accept_path``."""
    path = tuple(int(u) for u in accept_path)
    if not path or path[0] != 0:
        raise ValueError("accept_path must start at root node 0")
    for idx in range(1, len(path)):
        if tree.parent_idx[path[idx]] != path[idx - 1]:
            raise ValueError(
                f"accept_path {path} breaks parent link at position {idx}"
            )

    count = len(path)
    end_offset = start + count
    timeline = list(range(old_len)) + [old_len + u for u in path]
    win_indices = np.asarray(timeline[-window_size:], dtype=np.int32)

    if ratio <= 0:
        return SpineCompactionPlan(
            accept_path=path,
            end_offset=end_offset,
            window_indices=win_indices,
            accepted_local_groups=(),
            partial_compressor_indices=np.zeros((0,), dtype=np.int32),
        )

    plan = build_tree_compressed_plan(tree.parent_idx, start, ratio)
    accepted_groups = tuple(
        plan.node_to_group[u] for u in path if u in plan.node_to_group
    )
    if ratio == 1:
        partial_idx = np.zeros((0,), dtype=np.int32)
    else:
        rem = plan.rem
        full_proj = list(range(rem)) + [rem + u for u in path]
        projected_end = len(full_proj)
        cutoff = (projected_end // ratio) * ratio
        partial_idx = np.asarray(full_proj[cutoff:projected_end], dtype=np.int32)

    return SpineCompactionPlan(
        accept_path=path,
        end_offset=end_offset,
        window_indices=win_indices,
        accepted_local_groups=accepted_groups,
        partial_compressor_indices=partial_idx,
    )


def merge_candidate_branches_to_tree(
    root_token: int,
    branches: Sequence[Sequence[int]],
    *,
    max_nodes: int = MAX_TREE_NODES,
) -> SpeculativeTree:
    """Merge priority-ordered continuation branches into a prefix-deduplicated tree.

    Shared prefixes collapse to a single node so no verify slots are wasted on
    duplicate tokens. The resulting tree never exceeds ``max_nodes`` (at most 16).
    """
    cap = max(1, min(int(max_nodes), MAX_TREE_NODES))
    tokens: List[int] = [int(root_token)]
    parents: List[int] = [-1]
    child_lookup: List[Dict[int, int]] = [{}]

    for branch in branches:
        cur = 0
        for tok in branch:
            tok_i = int(tok)
            nxt = child_lookup[cur].get(tok_i)
            if nxt is not None:
                cur = nxt
                continue
            if len(tokens) >= cap:
                break
            node_id = len(tokens)
            tokens.append(tok_i)
            parents.append(cur)
            child_lookup.append({})
            child_lookup[cur][tok_i] = node_id
            cur = node_id
        if len(tokens) >= cap:
            break

    return SpeculativeTree.from_parents(tokens, parents)


def build_dspark_branching_tree(
    root_token: int,
    top1_tokens: Sequence[int],
    top1_conf: Sequence[float],
    top2_tokens: Sequence[int],
    top2_conf: Sequence[float],
    *,
    sam_branches: Sequence[Sequence[int]] = (),
    alt_continuations: Optional[Dict[int, Sequence[int]]] = None,
    max_nodes: int = MAX_TREE_NODES,
    branch_conf_threshold: float = 0.75,
    min_alt_conf: float = 0.08,
    min_primary_reach: float = 0.05,
) -> SpeculativeTree:
    """Build a ``<= max_nodes`` speculative verification tree from DSpark + SAM.

    Construction priority:
    1. Root token (node 0) + DSpark's primary top-1 chain (up to ``max_nodes - 1``).
    2. Competing SuffixAutomaton / ContextCopy branches (merged as prefix-shared
       trie paths; longest/highest-priority SAM branches first).
    3. DSpark top-2 alternate branches at low-confidence primary positions
       (``top1_conf[i] < branch_conf_threshold`` and ``top2_conf[i] >= min_alt_conf``),
       ranked by expected acceptance gain ``reach[i] * top2_conf[i]`` where
       ``reach[i] = prod_{j < i} top1_conf[j]``. Optional ``alt_continuations[i]``
       extend high-value alternate branches by 1+ tokens when budget remains.
    """
    cap = max(1, min(int(max_nodes), MAX_TREE_NODES))
    primary = [int(t) for t in top1_tokens]
    n_p = len(primary)

    # Start with primary DSpark chain as priority-0 spine.
    ordered_branches: List[List[int]] = []
    if primary:
        ordered_branches.append(primary[: cap - 1])

    # Rank DSpark low-confidence top-2 branch points by expected gain.
    scored_alts: List[Tuple[float, List[int]]] = []
    reach = 1.0
    for i in range(min(n_p, len(top1_conf), len(top2_tokens), len(top2_conf))):
        c1 = float(top1_conf[i])
        c2 = float(top2_conf[i])
        t2 = int(top2_tokens[i])
        if (
            reach >= min_primary_reach
            and c1 < branch_conf_threshold
            and c2 >= min_alt_conf
            and t2 != primary[i]
        ):
            tail = [t2]
            if alt_continuations and i in alt_continuations:
                tail.extend(int(x) for x in alt_continuations[i])
            scored_alts.append((reach * c2, primary[:i] + tail))
        reach *= max(0.0, min(1.0, c1))

    scored_alts.sort(key=lambda item: item[0], reverse=True)

    # Interleave SAM competing branches and top-ranked DSpark top-2 branches:
    # SAM branches (when non-empty) are high-signal verbatim matches so they
    # enter right after the primary spine, followed by top-2 DSpark branches.
    for branch in sam_branches:
        if branch:
            ordered_branches.append([int(t) for t in branch])
    for _, branch in scored_alts:
        ordered_branches.append(branch)

    return merge_candidate_branches_to_tree(
        root_token, ordered_branches, max_nodes=cap
    )
