# SPDX-License-Identifier: Apache-2.0
"""Best-first draft trees over a DFlash2 block's candidates.

A block keeps 16 candidates per position. The tree holds the nodes with the
highest path probability, so it is one long chain where the drafter is sure and
branches where it is not. Row 0 of a verify is the anchor and row ``r`` the
tree's ``r``-th node, best first: the first ``n`` nodes are themselves the best
tree of ``n`` nodes, and a parent always precedes its children.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import mlx.core as mx

from ...utils.sampling import top_k_indices

# Verify kernels take rows in tiles of 8, anchor included.
TREE_SIZES = (7, 15)

_GROW_SOURCE = """
    constexpr int C = 16;
    float reach[N + 1], best[N + 1];
    int cand_of[N + 1], next[N + 1];
    uint used[N + 1];
    int depth_of[N + 1];
    for (int i = 0; i < (N + 1) * (N + 1); ++i) {
        lineage[i] = -1;
        seen[i] = false;
    }
    for (int r = 0; r <= N; ++r) {
        int parent = 0;
        if (r == 0) {
            reach[0] = 0.0f;
            cand_of[0] = 0;
            depth_of[0] = 0;
        } else {
            for (int q = 1; q < r; ++q)
                if (best[q] > best[parent]) parent = q;
            const int c = next[parent];
            reach[r] = best[parent];
            cand_of[r] = c;
            depth_of[r] = depth_of[parent] + 1;
            tokens[r - 1] = cand[depth_of[parent] * C + c];
            used[parent] |= 1u << c;
            for (int t = 0; t < depth_of[r]; ++t) {
                const int a = lineage[parent * (N + 1) + t];
                lineage[r * (N + 1) + t] = a;
                seen[r * (N + 1) + a] = true;
            }
        }
        used[r] = 0;
        parents[r] = parent;
        depths[r] = depth_of[r];
        lineage[r * (N + 1) + depth_of[r]] = r;
        seen[r * (N + 1) + r] = true;
        for (int k = 0; k < 2; ++k) {
            const int q = k ? r : parent;
            best[q] = -INFINITY;
            next[q] = 0;
            if (depth_of[q] >= P) continue;
            for (int j = 0; j < C; ++j) {
                const float s = reach[q] + lp[(depth_of[q] * C + cand_of[q]) * C + j];
                if (!(used[q] >> j & 1u) && s > best[q]) {
                    best[q] = s;
                    next[q] = j;
                }
            }
        }
    }
"""

_WALK_SOURCE = """
    int at = 0, n = 0;
    path[0] = 0;
    for (int r = 1; r < R; ++r) {
        if (parents[r] == at && tokens[r - 1] == targets[at]) {
            at = r;
            path[++n] = r;
        }
    }
    for (int i = n + 1; i < R; ++i) path[i] = -1;
"""

_KERNELS: dict = {}


def _kernel(name: str, inputs: list, outputs: list, source: str):
    kernel = _KERNELS.get(name)
    if kernel is None:
        kernel = _KERNELS[name] = mx.fast.metal_kernel(
            name=name, input_names=inputs, output_names=outputs, source=source
        )
    return kernel


@dataclass
class DraftTree:
    """Draft nodes and their shape; ``rows`` counts the anchor.

    ``lineage[r, t]`` is the row at depth ``t`` on row ``r``'s path, -1 past its
    end, and ``seen[r, q]`` whether ``q`` is on that path. ``chain`` makes the
    block's plain proposal for a verify that cannot take a tree.
    """

    tokens: mx.array
    parents: mx.array
    depths: mx.array
    lineage: mx.array
    seen: mx.array
    chain: Callable[[], tuple]

    @property
    def rows(self) -> int:
        return int(self.parents.shape[0])

    def arrays(self) -> list:
        return [self.tokens, self.parents, self.depths, self.lineage, self.seen]

    def best(self, nodes: int) -> DraftTree:
        """The tree of the ``nodes`` likeliest nodes."""
        rows = nodes + 1
        if rows >= self.rows:
            return self
        return DraftTree(
            self.tokens[:nodes],
            self.parents[:rows],
            self.depths[:rows],
            self.lineage[:rows, :rows],
            self.seen[:rows, :rows],
            self.chain,
        )

    def walk(self, targets: mx.array) -> mx.array:
        """Rows the target's token of each row follows from the anchor, then -1."""
        (path,) = _kernel(
            "omlx_dflash2_tree_walk",
            ["targets", "tokens", "parents"],
            ["path"],
            _WALK_SOURCE,
        )(
            inputs=[targets.astype(mx.int32), self.tokens, self.parents],
            template=[("R", self.rows)],
            grid=(1, 1, 1),
            threadgroup=(1, 1, 1),
            output_shapes=[(self.rows,)],
            output_dtypes=[mx.int32],
        )
        return path

    def windows(self, history: mx.array, width: int) -> mx.array:
        """Last ``width`` tokens up to and including each row's, ``(rows, width)``.

        ``history`` ends with the anchor and holds at least ``width`` tokens.
        """
        tail = history[-width:].astype(mx.int32)
        tokens = mx.concatenate([tail, self.tokens])
        depth = self.depths[:, None] + mx.arange(1 - width, 1)[None]
        rows = mx.take_along_axis(self.lineage, mx.maximum(depth, 0), axis=1)
        return mx.take(tokens, width - 1 + mx.where(depth > 0, rows, depth))


def grow(selector, hidden, logits, anchor, chain, *, nodes: int = TREE_SIZES[-1]):
    """The ``nodes`` likeliest nodes of one block's candidate lattice."""
    candidates = top_k_indices(logits, selector.top_k)[0].astype(mx.int32)
    unary = mx.take_along_axis(logits[0], candidates, axis=-1).astype(mx.float32)
    positions, width = candidates.shape
    before = mx.concatenate(
        [mx.broadcast_to(anchor.reshape(1, 1), (1, width)), candidates[:-1]]
    )
    projected = selector.hidden_projection(hidden)[0].astype(mx.float32)
    edges = (
        selector.predecessor_codebook(before).astype(mx.float32) * projected[:, None]
    ) @ selector.successor_codebook(candidates).astype(mx.float32).swapaxes(1, 2)
    scores = edges + unary[:, None]
    scores = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
    rows = nodes + 1
    outputs = _kernel(
        "omlx_dflash2_tree_grow",
        ["lp", "cand"],
        ["tokens", "parents", "depths", "lineage", "seen"],
        _GROW_SOURCE,
    )(
        inputs=[scores, candidates],
        template=[("P", positions), ("N", nodes)],
        grid=(1, 1, 1),
        threadgroup=(1, 1, 1),
        output_shapes=[(nodes,), (rows,), (rows,), (rows, rows), (rows, rows)],
        output_dtypes=[mx.int32, mx.int32, mx.int32, mx.int32, mx.bool_],
    )
    return DraftTree(*outputs, chain)


class TreeSizer:
    """Chooses how many nodes one request's next draft and verify take.

    The smaller tree grows from a block of its own depth, which drafts in less
    time but guesses a little worse. A cycle of the larger tree tells what the
    smaller one would have accepted from the same block, since its nodes are the
    smaller tree's nodes and more. Cycle times are shared by the drafter's
    requests.
    """

    PROBE_EVERY = 12
    # Tokens per cycle of the smaller tree on its own block over the full one
    # (LFM3-1.7B, 15 prompts: 0.91 greedy, 0.95 sampled).
    SHORT_BLOCK = 0.93
    MEMORY = 0.9
    COST_RATE = 0.1
    FASTER_RATE = 0.5
    OUTLIER = 3.0
    # Leaving for plain decoding costs a long cooldown, so a short dip in
    # acceptance must not trigger it.
    EXIT_CYCLES = 32
    EXIT_MEMORY = 0.97

    def __init__(self, costs: dict[int, float]):
        self.costs = costs
        self.nodes = TREE_SIZES[-1]
        self._small = self._large = 0.0
        self._tokens = self._ms = 0.0
        self._cycles = 0
        self._started: tuple[int, float] | None = None
        self._timed: set[int] = set()

    def begin(self, nodes: int) -> None:
        """Start a cycle; the time since the last start is that cycle's cost."""
        now = time.perf_counter()
        last, self._started = self._started, (nodes, now)
        if last is None:
            return
        size, at = last
        if size not in self._timed:
            # The first verify of a size may compile kernels.
            self._timed.add(size)
            return
        ms, known = (now - at) * 1000, self.costs.get(size)
        if known is None or known > self.OUTLIER * ms:
            self.costs[size] = ms
        elif ms < self.OUTLIER * known:
            # Other work and kernel compiles only ever add time.
            rate = self.FASTER_RATE if ms < known else self.COST_RATE
            self.costs[size] = known + rate * (ms - known)

    def interrupt(self) -> None:
        self._started = None

    def note(self, nodes: int, accepted: int, within_small: int) -> None:
        """The cycle accepted ``accepted`` drafts, ``within_small`` of them
        nodes of the smaller tree."""
        small, large = TREE_SIZES
        self._cycles += 1
        if nodes == large:
            self._small = self._small * self.MEMORY + within_small + 1
            self._large = self._large * self.MEMORY + accepted + 1
        cost = [self.costs.get(size) for size in TREE_SIZES]
        if nodes in self.costs:
            self._tokens = self._tokens * self.EXIT_MEMORY + accepted + 1
            self._ms = self._ms * self.EXIT_MEMORY + self.costs[nodes]
        if None in cost:
            # Time both sizes before comparing them.
            self.nodes = small if nodes == large else large
        elif self._cycles % self.PROBE_EVERY == 0:
            self.nodes = small if self.nodes == large else large
        else:
            gain = self._large / self._small if self._small else 1.0
            gain /= self.SHORT_BLOCK
            self.nodes = large if gain * cost[0] >= cost[1] else small

    @property
    def settled(self) -> bool:
        return self._cycles >= self.EXIT_CYCLES

    def losing(self) -> bool:
        """Whether plain decoding (``costs[0]`` ms a token) would be faster, or
        has yet to be timed."""
        if not self.settled:
            return False
        plain = self.costs.get(0)
        return plain is None or self._tokens * plain < self._ms
