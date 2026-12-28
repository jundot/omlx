# SPDX-License-Identifier: Apache-2.0
"""Verify a tree of drafts in one forward and keep one path of it."""

from __future__ import annotations

import functools
import time

import mlx.core as mx

from . import batch_generator as bg
from .fused_batch import _settle_drafts as settle_drafts
from .packed_rows import KeptPath, RowLayout, window

_SETTLE_SOURCE = """
    constexpr int C = 16;
    const int row = int(thread_position_in_grid.x);
    float p[K], q[K], left[C];
    for (int c = 0; c < C; ++c) left[c] = laws[row * C + c];
    for (int i = 0; i < K; ++i) {
        p[i] = exp(logp[row * K + i]);
        q[i] = 0.0f;
        for (int c = 0; c < C; ++c)
            if (ids[row * C + c] == support[row * K + i]) q[i] = left[c];
    }
    int kept = -1;
    for (int o = 0; o < M; ++o) {
        const int kid = children[row * M + o];
        if (kid < 0) break;
        float at_p = 0.0f, at_q = 0.0f, mass = 0.0f, rest = 0.0f;
        for (int i = 0; i < K; ++i)
            if (int(support[row * K + i]) == kid) at_p = p[i];
        for (int c = 0; c < C; ++c)
            if (ids[row * C + c] == kid) at_q = left[c];
        for (int i = 0; i < K; ++i) mass += max(p[i] - q[i], 0.0f);
        if (uniforms[row * (M + 1) + o] * at_q < at_p || mass <= 0.0f) {
            kept = kid;
            break;
        }
        for (int c = 0; c < C; ++c) {
            if (ids[row * C + c] == kid) left[c] = 0.0f;
            rest += left[c];
        }
        const float scale = rest > 0.0f ? 1.0f / rest : 0.0f;
        for (int c = 0; c < C; ++c) left[c] *= scale;
        for (int i = 0; i < K; ++i) {
            p[i] = max(p[i] - q[i], 0.0f) / mass;
            q[i] = int(support[row * K + i]) == kid ? 0.0f : q[i] * scale;
        }
    }
    if (kept < 0) {
        float total = 0.0f, run = 0.0f;
        for (int i = 0; i < K; ++i) total += p[i];
        const float u = uniforms[row * (M + 1) + M] * total;
        for (int i = 0; i < K; ++i) {
            if (p[i] <= 0.0f) continue;
            kept = int(support[row * K + i]);
            run += p[i];
            if (run > u) break;
        }
    }
    out[row] = kept;
"""


@functools.cache
def _settle_kernel():
    return mx.fast.metal_kernel(
        name="omlx_dflash2_settle",
        input_names=["support", "logp", "children", "ids", "laws", "uniforms"],
        output_names=["out"],
        source=_SETTLE_SOURCE,
    )


def settle_rows(support, logp, children, ids, laws) -> mx.array:
    """The target's token of each row, one of the row's ``children`` where it can be.

    ``support`` and ``logp`` are the target's filtered law, ``(rows, K)``, ``ids`` and
    ``laws`` the draft law the children were drawn from without replacement.

    Recursive rejection keeps the target's law exact: child ``x`` is kept with
    probability ``min(1, p(x) / q(x))``, a rejected child leaves the residual
    ``max(p - q, 0)`` for the target and a law without ``x`` for the draft, and the last
    residual is drawn when no child is kept.
    """
    rows, width = support.shape
    kids = children.shape[1]
    return _settle_kernel()(
        inputs=[
            support.astype(mx.int32),
            logp.astype(mx.float32),
            children,
            ids,
            laws,
            mx.random.uniform(shape=(rows, kids + 1)),
        ],
        template=[("K", width), ("M", kids)],
        grid=(rows, 1, 1),
        threadgroup=(1, 1, 1),
        output_shapes=[(rows,)],
        output_dtypes=[mx.int32],
    )[0]


class TreeLayout(RowLayout):
    """The nodes of one request's draft tree as the rows of a step.

    The rows are stored side by side like a chain's, in node order. Each is rotated by
    its depth in the tree and reads only the rows on its own path.
    """

    def __init__(self, depths, paths):
        nodes = int(paths.shape[0])
        order = mx.arange(nodes, dtype=mx.int32)
        super().__init__(mx.zeros((nodes,), dtype=mx.int32), order, 1, nodes)
        self.depth = depths
        behind = order[:, None] - order
        self.on_path = ((paths[:, None] >> order) & 1) == 1
        hides = (behind > 0) & ~self.on_path
        bits = mx.left_shift(1, mx.maximum(behind, 0))
        self.hidden = mx.where(hides, bits, 0).sum(axis=1).astype(mx.int32)
        self.parents = mx.where(self.on_path & (behind > 0), order, -1).max(axis=1)


class DraftTree(bg.SparseDraftQ):
    """One request's draft tree, the anchor first.

    ``children`` holds the drafts each node drew from the law ``laws`` over
    ``candidates``, and ``paths`` one bit per node on a node's path. As a
    ``SparseDraftQ``, which is how a chain cycle reads it, the tree is the anchor's
    first draw alone.
    """

    def __init__(self, tokens, depths, paths, children, candidates, laws, vocab):
        super().__init__(candidates[:1], mx.log(laws[:1]), vocab)
        self.tokens, self.depths, self.paths = tokens, depths, paths
        self.children, self.candidates, self.laws = children, candidates, laws

    def arrays(self) -> list:
        return [
            self.tokens,
            self.depths,
            self.paths,
            self.children,
            self.candidates,
            self.laws,
        ]

    def verify_tree(self, gen_batch, state) -> None:
        """One verify cycle over the whole tree of the batch's only request."""
        drafter, cache = bg._drafter_for(gen_batch.model), gen_batch.prompt_cache
        started = time.perf_counter()
        greedy = bg._is_greedy(gen_batch)
        step = TreeStep(self)
        with window(step.layout):
            logits, hidden, _, captured = bg._call_backbone_captured(
                gen_batch.model,
                self.tokens[None].astype(mx.uint32),
                cache,
                n_confirmed=1,
                sampled=not greedy,
                capture_layer_ids=bg._drafter_capture_ids(gen_batch.model),
            )
        step.settle(logits, None if greedy else bg._resolve_sampler(gen_batch))
        mx.async_eval(step.packet)
        predrafted = drafter.predraft_batch(
            [(gen_batch, state, None, step.count, step.anchor)],
            packed=(mx.concatenate(captured, axis=-1), step),
        )
        slots, picks = step.kept_rows()
        verify_ms = (time.perf_counter() - started) * 1000
        rows, jobs = mx.array(slots), []
        # Invariant: the cycle sees the kept path as a chain whose last draft fails.
        state.drafts = mx.array(picks, dtype=mx.uint32)
        state.draft_untimed = True
        accepted, finish = bg._run_verify_cycle_chain(
            gen_batch,
            state,
            verify_result=(
                logits[:, rows],
                hidden[:, rows],
                None,
                [layer[:, rows] for layer in captured],
            ),
            commit_cache=lambda _: cache,
            verify_ms=verify_ms,
            defer_commit=True,
            draft_jobs=jobs,
            greedy_logprobs=step.logprobs[rows] if greedy else None,
            greedy_result=[len(slots) - 1, *picks, 0, *picks] if greedy else None,
            stochastic_result=None if greedy else [len(slots) - 1, *picks, *picks, 0],
        )
        path = KeptPath(slots[: accepted + 1])
        for layer in cache:
            layer.commit_rows([accepted + 1], path)
        finish()
        settle_drafts(drafter, jobs, [len(slots)], predrafted, logits.shape[-1])


class TreeStep:
    """The target's picks over the rows of a draft tree and the one path they keep.

    A row is kept when every row on its path holds the token its parent picked.
    """

    def __init__(self, tree: DraftTree):
        self.tree = tree
        self.layout = TreeLayout(tree.depths, tree.paths)
        self.cap = self.layout.cap

    def settle(self, logits: mx.array, sampler) -> None:
        tree, layout = self.tree, self.layout
        if sampler is None:
            self.logprobs = bg._logprobs(logits[0])
            picks = bg._greedy_targets(self.logprobs)
        else:
            support, logp = bg._sparse_support(
                logits, [bg._sparse_top_k(sampler)], [sampler], normalize=True
            )
            picks = settle_rows(
                support[0], logp[0], tree.children, tree.candidates, tree.laws
            )
        agrees = tree.tokens == picks[mx.maximum(layout.parents, 0)]
        agrees |= layout.parents < 0
        kept = mx.all(agrees | ~layout.on_path, axis=1)
        order = mx.arange(self.cap, dtype=mx.int32)
        rows = mx.sort(mx.where(kept, order, self.cap))
        self.count = kept.sum(keepdims=True).astype(mx.int32)
        self._path = rows[mx.minimum(order, self.count - 1)]
        self.anchor = picks[self._path[-1:]]
        self.packet = mx.stack([picks, kept.astype(mx.int32)])

    def spread(self, rows: mx.array) -> mx.array:
        """The kept rows in order, the last one repeated up to ``cap``."""
        return rows[self._path][None]

    def kept_rows(self) -> tuple[list[int], list[int]]:
        """The slots of the kept rows and the target's token of each."""
        picks, kept = self.packet.tolist()
        slots = [slot for slot, keeps in enumerate(kept) if keeps]
        return slots, [picks[slot] for slot in slots]
