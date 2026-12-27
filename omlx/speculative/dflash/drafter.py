# SPDX-License-Identifier: Apache-2.0
"""Row-wise DFlash drafting against per-request context rings."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ...cache.paged_cache import resolve_block_extra_keys
from ...custom_kernels.nax import is_nax_available
from ...patches.mlx_lm_mtp import batch_generator as bg
from ...patches.qwen35_verify_qmm import set_verify_qmm_armed
from ...utils.gpu_timing import faster_on_this_gpu
from . import kernels, selection, variants
from .depth import ConfidenceSizer, DepthStats, DraftDepthController, SizerStats
from .vocabulary import RECENT_TOKENS, DraftVocabulary

# Finished requests whose drafter context stays available for prefix hits.
_KEPT_REQUESTS = 32
_KEPT_QUANT_BITS = 4
_KEPT_QUANT_GROUP_SIZE = 64
# Released rows waiting for the scheduler to name their tokens.
_RELEASED_ROWS = 32
# metal: the matrix kernels compute rows in whole tiles of 8 or 16.
_SHARED_BLOCK_ROWS = 8
_SHARED_DRAFT_ROWS = 24


def _shared_block_rows(requests: int) -> int:
    if is_nax_available():
        return _SHARED_BLOCK_ROWS
    return min(_SHARED_BLOCK_ROWS, max(3, _SHARED_DRAFT_ROWS // requests))


@dataclass
class _RowContext:
    """Per-request drafter state: the context ring plus unfed hidden rows.

    ``keys``/``values`` hold one ``(n_kv, C, D)`` ring per draft layer with
    RoPE already applied, so slot order does not matter for the non-causal
    context attention. ``fed`` counts every token the ring has seen; the
    write slot is ``fed % C``. ``pos`` holds each slot's absolute position,
    and only the newest ``W - 1`` positions are attended.
    """

    pending: list[mx.array] = field(default_factory=list)
    pending_len: int = 0
    fed: int = 0
    keys: list[mx.array] | None = None
    values: list[mx.array] | None = None
    pos: mx.array | None = None
    # Absolute prompt position after the newest queued context row, or None
    # while the request's first position is unknown.
    end: int | None = None
    # Context restored for a prefix-cache hit, already projected by ``fc``
    # and ``hidden_norm``; it precedes ``pending``.
    restored: mx.array | None = None
    # The newest fed rows after projection, as chunks, oldest first, and the
    # absolute position after them. Rows still pending are not in history.
    history: list[mx.array] = field(default_factory=list)
    history_len: int = 0
    history_end: int | None = None
    rebuilt_prefix: int = 0


@dataclass
class _KeptContext:
    """Projected context of a finished request, for its prefix-cache hits."""

    tokens: list[int]
    context: mx.array | tuple[mx.array, mx.array, mx.array]
    end: int
    dtype: mx.Dtype
    cache_keys: tuple[Any, ...]


@dataclass
class _Cohort:
    """Stacked rings for the rows of one generation batch, in row order."""

    uids: tuple
    keys: list[mx.array]
    values: list[mx.array]
    pos: mx.array


@dataclass
class _Predraft:
    """A block drafted before the host read how many verify rows committed."""

    uids: tuple
    keys: list[mx.array]
    values: list[mx.array]
    pos: mx.array
    bases: list[int]
    unfed: list[int]
    proposals: list[tuple]
    contexts: list[mx.array] = field(default_factory=list)


def _pad_ring(array: mx.array, capacity: int, axis: int, fill: int = 0) -> mx.array:
    missing = capacity - array.shape[axis]
    if not missing:
        return array
    widths = [(0, 0)] * array.ndim
    widths[axis] = (0, missing)
    return mx.pad(array, widths, constant_values=fill)


def _concat_captured(captured: Sequence[mx.array]) -> mx.array:
    """Join per-layer captures ``[(1, n, H), ...]`` into ``(1, n, K*H)``."""
    if len(captured) == 1:
        return captured[0]
    return mx.concatenate(list(captured), axis=-1)


class DFlashDrafter:
    """Row-wise DFlash drafting against per-request context caches."""

    def __init__(
        self,
        model: nn.Module,
        *,
        block_size: int,
        sized_block: int | None = None,
        sizes_verify: bool = False,
        source_path: str,
        adaptive: bool = True,
        window_size: int | None = None,
        value_scale: float | None = None,
        mask_embedding: mx.array | None = None,
        post_softcap: float | None = None,
        valid_vocab_size: int | None = None,
        vocabulary: DraftVocabulary | None = None,
    ):
        self.model = model
        self.source_path = source_path
        self._window_size = window_size
        # MiMo scales attention values and embeds masked block positions with
        # a trained vector instead of the mask token's embedding.
        self.value_scale = value_scale
        self.mask_embedding = mask_embedding
        self.post_softcap = float(post_softcap) if post_softcap else None
        self.valid_vocab_size = int(valid_vocab_size) if valid_vocab_size else None
        self.vocabulary = vocabulary
        self.target_layer_ids: list[int] = [
            int(i) for i in model.config.target_layer_ids
        ]
        self.fixed_block = int(block_size)
        self.block_size = max(self.fixed_block, int(sized_block or 0))
        self.sizes_verify = bool(sizes_verify)
        # Adaptive: Lightning MTP's depth controllers choose how many drafts
        # of each block to verify. Otherwise the whole block is verified.
        self.adaptive = bool(adaptive)
        attn = model.layers[0].self_attn
        # Laguna drafts with causal block attention; DFlash v1/v2 blocks
        # attend both ways unless the checkpoint says otherwise.
        causal_dflash2 = self.kind == "dflash2" and getattr(
            model.config, "is_causal", False
        )
        self.causal = causal_dflash2 or bool(getattr(attn, "causal", getattr(attn, "is_causal", False)))
        self.reads_block = self.sizes_verify and not causal_dflash2
        self.depth = (self.fixed_block if self.reads_block else self.block_size) - 1
        self._rows: dict[Any, _RowContext] = {}
        self._cohort: _Cohort | None = None
        self._depth_stats: DepthStats | None = None
        self._sizer_stats: dict[bool, SizerStats] = {}
        # Prefill captures wait under the request id until the scheduler
        # learns the row uid at insert time.
        self._request_seeds: dict[str, list[mx.array]] = {}
        self._request_starts: dict[str, int] = {}
        self._request_restored: dict[str, tuple[mx.array, int]] = {}
        self._request_uids: dict[str, Any] = {}
        self._uid_requests: dict[Any, str] = {}
        # Contexts of rows the batch released, until the scheduler names
        # their tokens, and of finished requests kept for prefix hits.
        self._released: OrderedDict[Any, tuple[list[mx.array], int]] = OrderedDict()
        self._kept: OrderedDict[str, _KeptContext] = OrderedDict()
        # Row order of the generation batch whose ordinary decode step is
        # running, so a plain forward can be attributed to rows.
        self.scope_uids: tuple | None = None
        self._predraft: _Predraft | None = None
        # Sliding-window draft layers: block query j attends the context
        # window ending at its own position instead of the block's start.
        self.query_windows = causal_dflash2
        # A context copy that fills the block may replace the drafted block
        # (Lightning MTP's prompt lookup); the target still verifies it.
        self.context_copy = False
        self.freelong = None

    @property
    def window(self) -> int:
        """Context tokens the drafter attends to; older captures are dropped."""
        if self._window_size:
            return int(self._window_size)
        config = self.model.config
        explicit = getattr(config, "draft_window_size", None)
        if explicit:
            return int(explicit)
        return int(getattr(config, "sliding_window", None) or 2048)

    @property
    def kind(self) -> str:
        return "dflash2" if hasattr(self.model, "candidate_selector") else "dflash"

    def _proposal_count(self, state) -> int:
        """Drafts the row's depth controller asks to verify next."""
        count = min(self.depth, int(getattr(state, "depth", 0) or self.depth))
        controller = getattr(state, "controller", None)
        if controller is not None and not self._sizes_next(state):
            count = max(0, min(count, int(controller.cur)))
        return count

    @staticmethod
    def _sizes_next(state) -> bool:
        sizer = getattr(state, "depth_sizer", None)
        return sizer is not None and sizer.sizes_next

    def batch_depth_limit(self, states) -> int:
        if any(self._sizes_next(state) for state in states):
            return self.depth
        return self.fixed_block - 1

    def _next_block(self, states, tree: bool = False) -> int:
        block = self.block_size
        if tree:
            return block if states[0].depth_sizer.wide_tree else self.fixed_block
        shared = any(getattr(state, "shares_rows", False) for state in states)
        if self.reads_block:
            if shared:
                return min(self.fixed_block, _shared_block_rows(len(states)))
            lone = states[0] if len(states) == 1 else None
            if not getattr(getattr(lone, "depth_sizer", None), "wide_block", False):
                return self.fixed_block
            # Invariant: the depth controller times cycles that draft the fixed block.
            lone.draft_untimed = True
            return block
        if shared:
            return block
        if self.kind == "dflash2" and getattr(self.model.config, "is_causal", False):
            # Invariant: a causal block's leading proposals do not depend on its later rows.
            verify_next = max(self._proposal_count(state) for state in states)
            block = min(self.batch_depth_limit(states) + 1, max(1, verify_next) + 2)
        return block

    def _grows_tree(self, jobs) -> bool:
        gen_batch, state = jobs[0][:2]
        return (
            len(jobs) == 1
            and self.sizes_verify
            and gen_batch is not None
            and bg._grows_tree(gen_batch, state)
        )

    def depth_controller_factory(self, gen_batch):
        """Depth controller maker for greedy requests of a causal DFlash2 checkpoint."""
        causal = getattr(self.model.config, "is_causal", False)
        if not (self.kind == "dflash2" and causal and bg._is_greedy(gen_batch)):
            return None
        if self._depth_stats is None:
            self._depth_stats = DepthStats(self.fixed_block - 1)
        stats = self._depth_stats
        margin = bg._effective_loop_tax(gen_batch.model)
        offsets = bg._prompt_priming._row_offsets(gen_batch.prompt_cache, 1)
        context = int(offsets[0]) if offsets else 0
        return lambda depth: DraftDepthController(
            stats, depth, context=context, exit_margin=margin
        )

    def depth_sizer(self, gen_batch, depth: int):
        """What sizes this request's verifies from the block's confidences, or None.

        A causal drafter with a block wider than the one it verifies by default
        gets live windows. Any other drafter that reports confidences has the
        host read them and clip its block, the wide one where the sizer asks
        for it.
        """
        wide = self.block_size > self.fixed_block
        if not (wide or self.sizes_verify):
            return None
        greedy = bool(bg._is_greedy(gen_batch))
        stats = self._sizer_stats.setdefault(greedy, SizerStats())
        offsets = bg._prompt_priming._row_offsets(gen_batch.prompt_cache, 1)
        return ConfidenceSizer(
            stats,
            self.block_size - 1 if wide else depth,
            self.fixed_block - 1,
            greedy=greedy,
            context=int(offsets[0]) if offsets else 0,
            reads=self.reads_block or not wide,
            cheap_rows=self.fixed_block > _SHARED_BLOCK_ROWS,
        )

    def _block_attention(
        self, attn, queries, ring_keys, ring_values, block_keys, block_values, mask
    ):
        sinks = getattr(attn, "attention_sink_bias", None)

        def stock():
            return mx.fast.scaled_dot_product_attention(
                queries,
                mx.concatenate([ring_keys, block_keys], axis=2),
                mx.concatenate([ring_values, block_values], axis=2),
                scale=attn.scale,
                mask=mask,
                sinks=sinks,
            )

        block = int(queries.shape[2])
        if not (
            block > self.fixed_block
            and sinks is None
            and kernels.block_attention_eligible(queries, mask)
        ):
            return stock()

        def fused():
            return kernels.block_attention(
                queries,
                ring_keys,
                ring_values,
                block_keys,
                block_values,
                mask[0, 0],
                attn.scale,
            )

        key = ("block_attention", block, int(ring_keys.shape[2]) // 512, queries.dtype)
        return fused() if faster_on_this_gpu(key, fused, stock) else stock()

    def _commit_proposals(self, state, tokens, accept_lps) -> None:
        """Hand the row its drafts and their draft distributions."""
        if isinstance(tokens, list):
            # DSpark keeps one lazy token per position; only the prefix the
            # row's depth controller verifies next is evaluated.
            count = self._proposal_count(state)
            tokens = (
                mx.concatenate(tokens[:count])
                if count
                else mx.zeros((0,), dtype=mx.uint32)
            )
            accept_lps = accept_lps[:count]
        state.drafts = tokens.reshape(-1).astype(mx.uint32)
        state.draft_lps = []
        state.draft_accept_lps = accept_lps
        state.block_drafts = state.drafts

    def _row(self, uid: Any) -> _RowContext:
        row = self._rows.get(uid)
        if row is None:
            row = _RowContext()
            self._rows[uid] = row
        return row

    @property
    def ring_slots(self) -> int:
        # mlx-vlm keeps window - 1 context tokens in front of the block.
        return self.window - 1

    @property
    def capacity(self) -> int:
        # A block of spare slots lets a predraft write every verify row
        # without overwriting a position that is still attended.
        return self.ring_slots + self.block_size

    def seed(self, uid: Any, captured: Sequence[mx.array]) -> None:
        """Queue prefill captures ``[(1, n, H), ...]`` as context for ``uid``."""
        if captured:
            row = self._row(uid)
            self._queue(row, _concat_captured(captured))
            self._bound_pending(row)

    @staticmethod
    def _queue(row: _RowContext, context: mx.array) -> None:
        row.pending.append(context)
        row.pending_len += int(context.shape[1])
        if row.end is not None:
            row.end += int(context.shape[1])

    @staticmethod
    def _take_pending(row: _RowContext) -> list[mx.array]:
        pending, row.pending, row.pending_len = row.pending, [], 0
        return pending

    def _bound_pending(self, row: _RowContext) -> None:
        # Only the newest ring_slots rows are ever attended, so rows queued
        # while drafting is off are dropped here; fed still counts them.
        drop = row.pending_len - self.ring_slots
        if row.restored is not None:
            drop += int(row.restored.shape[1])
            older = min(drop, int(row.restored.shape[1]))
            if older > 0:
                row.fed += older
                drop -= older
                kept = row.restored[:, older:]
                row.restored = kept if int(kept.shape[1]) else None
        if drop <= 0:
            return
        row.fed += drop
        row.pending_len -= drop
        while drop > 0:
            head = row.pending[0]
            if int(head.shape[1]) <= drop:
                drop -= int(head.shape[1])
                row.pending.pop(0)
            else:
                row.pending[0] = head[:, drop:]
                drop = 0

    def observe(self, uids: Iterable[Any], captured: Sequence[mx.array] | None) -> None:
        """Queue one committed position per row from a batched ``(B, 1, H)`` capture."""
        if not captured:
            return
        for index, uid in enumerate(uids):
            self.seed(uid, [layer[index : index + 1] for layer in captured])

    def seed_request(
        self,
        request_id: str,
        captured: Sequence[mx.array],
        position: int | None = None,
    ) -> None:
        """Queue prefill captures for a request that has no row uid yet.

        ``position`` is the prompt position of the first captured row.
        """
        if not captured:
            return
        joined = _concat_captured(captured)
        if self.freelong is not None and self.freelong.is_capturing(request_id):
            projected = variants.project_context(self.model, joined)
            aborted = self.freelong.append_request(request_id, projected, position)
            if aborted is not None:
                aborted_len, is_gap = aborted
                tail_start = max(0, aborted_len - self.window)
                in_tail = (
                    position is not None
                    and int(position) + int(joined.shape[1]) > tail_start
                )
                if is_gap or not in_tail:
                    self._request_seeds.pop(request_id, None)
                    self._request_starts.pop(request_id, None)
                    if in_tail and position is not None:
                        keep = max(0, tail_start - int(position))
                        self._request_seeds[request_id] = [
                            mx.contiguous(joined[:, keep:])
                        ]
                        self._request_starts[request_id] = int(position) + keep
                    return
                # Contiguous cap abort inside the final window keeps earlier tail chunks.
            seeds = self._request_seeds.setdefault(request_id, [])
            seeds.append(joined)
            drop = sum(int(s.shape[1]) for s in seeds) - self.ring_slots
            if drop > 0:
                if request_id in self._request_starts or position is not None:
                    self._request_starts[request_id] = (
                        self._request_starts.get(request_id, int(position or 0)) + drop
                    )
                while drop > 0 and seeds:
                    head = seeds[0]
                    if int(head.shape[1]) <= drop:
                        drop -= int(head.shape[1])
                        seeds.pop(0)
                    else:
                        seeds[0] = mx.contiguous(head[:, drop:])
                        drop = 0
            elif position is not None:
                self._request_starts.setdefault(request_id, int(position))
            return
        self._request_seeds.setdefault(request_id, []).append(joined)
        if position is not None:
            self._request_starts.setdefault(request_id, int(position))

    def prepare_request(
        self,
        request_id: str,
        prompt_tokens: Sequence[int],
        cached: int,
        cache_keys: tuple[Any, ...] = (),
    ) -> int:
        """Restore the context of a prefix-cache hit from a finished request.

        Cached tokens skip prefill, so the drafter never sees their layer
        captures. A kept request whose tokens and media match the first
        ``cached`` prompt tokens supplies the rows just before ``cached``.
        ``cache_keys`` are the request's prefix-cache keys; each one covers
        all media before it, so the key at ``cached`` identifies them all.
        Returns the number of restored rows. Only the first call per request
        counts: a prefill resumed after a pause keeps what its first attempt
        captured.
        """
        cached = int(cached)
        if cached <= 0 or request_id in self._request_starts:
            return 0
        self._request_starts[request_id] = cached
        prefix = list(prompt_tokens[:cached])
        media = resolve_block_extra_keys(cached, *cache_keys)
        for key in reversed(self._kept):
            kept = self._kept[key]
            ctx_len = (
                int(kept.context[0].shape[1])
                if isinstance(kept.context, tuple)
                else int(kept.context.shape[1])
            )
            start = kept.end - ctx_len
            if not start < cached <= kept.end or kept.tokens[:cached] != prefix:
                continue
            if resolve_block_extra_keys(cached, *kept.cache_keys) != media:
                continue
            take = min(self.ring_slots, cached - start)
            offset = cached - start
            if isinstance(kept.context, tuple):
                w, s, b = kept.context
                sl = slice(offset - take, offset)
                restored_ctx = mx.dequantize(
                    w[:, sl],
                    s[:, sl],
                    b[:, sl],
                    group_size=_KEPT_QUANT_GROUP_SIZE,
                    bits=_KEPT_QUANT_BITS,
                    dtype=kept.dtype,
                )
            else:
                restored_ctx = kept.context[:, offset - take : offset]
            self._request_restored[request_id] = (
                restored_ctx,
                cached - take,
            )
            self._kept.move_to_end(key)
            return take
        return 0

    def bind_uid(self, request_id: str, uid: Any) -> None:
        self._request_uids[request_id] = uid
        self._uid_requests[uid] = request_id
        if self.freelong is not None:
            self.freelong.bind_uid(request_id, uid)
        restored = self._request_restored.pop(request_id, None)
        start = self._request_starts.pop(request_id, None)
        seeds = self._request_seeds.pop(request_id, None)
        if restored is None and not seeds and start is None:
            return
        row = self._row(uid)
        if restored is not None:
            row.restored, start = restored
            row.end = start + int(row.restored.shape[1])
        else:
            row.end = start
        for seed in seeds or ():
            self._queue(row, seed)
        self._bound_pending(row)

    def release_request(
        self,
        request_id: str,
        tokens: Sequence[int] | None = None,
        cache_keys: tuple[Any, ...] = (),
    ) -> None:
        """Forget a request; with its ``tokens``, keep its context for hits."""
        self._request_seeds.pop(request_id, None)
        self._request_starts.pop(request_id, None)
        self._request_restored.pop(request_id, None)
        uid = self._request_uids.pop(request_id, None)
        if self.freelong is not None:
            self.freelong.release_request(request_id, uid)
        if uid is None:
            return
        self._uid_requests.pop(uid, None)
        released = self._released.pop(uid, None)
        if tokens is None:
            return
        row = self._rows.get(uid)
        if row is not None:
            released = (row.history, row.history_end) if row.history else None
        if released is None:
            return
        history, end = released
        if end is None or end > len(tokens):
            return
        context = history[0] if len(history) == 1 else mx.concatenate(history, axis=1)
        if int(context.shape[1]) > self.ring_slots:
            context = mx.contiguous(context[:, -self.ring_slots :])
        ctx_dtype = context.dtype
        if int(context.shape[-1]) % _KEPT_QUANT_GROUP_SIZE == 0:
            stored: mx.array | tuple[mx.array, mx.array, mx.array] = tuple(
                mx.quantize(
                    context,
                    group_size=_KEPT_QUANT_GROUP_SIZE,
                    bits=_KEPT_QUANT_BITS,
                )
            )
            mx.async_eval(*stored)
        else:
            stored = context
            mx.async_eval(stored)
        self._kept[request_id] = _KeptContext(
            tokens=list(tokens[:end]),
            context=stored,
            end=end,
            dtype=ctx_dtype,
            cache_keys=cache_keys,
        )
        while len(self._kept) > _KEPT_REQUESTS:
            self._kept.popitem(last=False)

    @contextmanager
    def decode_scope(self, uids: Iterable[Any]):
        previous = self.scope_uids
        self.scope_uids = tuple(uids)
        try:
            yield
        finally:
            self.scope_uids = previous

    def release(self, uids: Iterable[Any]) -> None:
        self._predraft = None
        uids = list(uids)
        if self.freelong is not None:
            self.freelong.release(uids)
        forget = getattr(getattr(self.model, "markov_head", None), "forget", None)
        if forget is not None:
            # Recurrent Markov heads keep per-row state between blocks.
            forget(uids)
        for uid in uids:
            row = self._rows.pop(uid, None)
            if row is None:
                continue
            self._detach_cohort()
            # Keep the context only while its request can still claim it.
            if row.history and uid in self._uid_requests:
                self._released[uid] = (row.history, row.history_end)
                while len(self._released) > _RELEASED_ROWS:
                    self._released.popitem(last=False)

    def reset_rows(self) -> None:
        """Forget every row after the batch generator was replaced.

        A new generator numbers rows from 0 again. Requests that have not
        bound a row yet and finished requests' contexts stay.
        """
        self._predraft = None
        self._rows.clear()
        self._cohort = None
        self._request_uids.clear()
        self._uid_requests.clear()
        self._released.clear()
        if self.freelong is not None:
            self.freelong.reset_rows()

    def clear(self) -> None:
        self.reset_rows()
        self._request_seeds.clear()
        self._request_starts.clear()
        self._request_restored.clear()
        self._kept.clear()
        if self.freelong is not None:
            self.freelong.clear()

    def _remember(self, row: _RowContext, context: mx.array) -> None:
        """Keep the newest ring_slots projected rows of a fed context."""
        if row.end is None or not int(context.shape[1]):
            return
        # A slice of the batched projection would keep the whole buffer.
        row.history.append(mx.contiguous(context))
        row.history_end = row.end
        row.history_len += int(context.shape[1])
        while row.history_len - int(row.history[0].shape[1]) >= self.ring_slots:
            row.history_len -= int(row.history.pop(0).shape[1])

    def context_length(self, uid: Any) -> int:
        row = self._rows.get(uid)
        return 0 if row is None else row.fed

    def _head_rows_for(self, pairs: Sequence[tuple]):
        # Invariant: a predraft is built before the host reads its cycle's tokens.
        # - The rows come from the tokens of the cycles before it.
        # - The target verifies the whole head, so a late choice only costs acceptance.
        if self.vocabulary is None:
            return None
        histories = []
        for gen_batch, state in pairs:
            emitted = getattr(gen_batch, "tokens", None)
            if not emitted:
                return None
            queued = [int(entry[0]) for entry in getattr(state, "queue", ())]
            recent = [*emitted[0][-RECENT_TOKENS:], *queued][-RECENT_TOKENS:]
            if not recent:
                return None
            histories.append(recent)
        rows = self.vocabulary.select(histories)
        if rows is not None and rows.first_use:
            rows.first_use = False
            for _gen_batch, state in pairs:
                state.draft_untimed = True
        return rows

    def draft(self, jobs: Sequence[tuple]) -> None:
        """Draft the next block for every job after its cycle committed.

        Each job is ``(gen_batch, state, captured, committed, prev_buf)`` in the
        Lightning MTP draft-job layout: ``captured`` holds the per-layer hidden
        rows ``[(1, n, H), ...]`` of the positions just committed and
        ``committed[-1]`` is the newest committed token, which anchors the
        block. Writes ``state.drafts`` and clears the head-only logprob lists.
        """
        rows = []
        for job_idx, (gen_batch, state, captured, committed, _prev_buf) in enumerate(jobs):
            row = self._row(state.uid)
            n_new = 0
            if captured:
                joined = _concat_captured(captured)
                n_new = int(joined.shape[1])
                self._queue(row, joined)
            if not row.pending:
                raise RuntimeError(
                    f"DFlash drafter has no context for uid={state.uid!r}"
                )
            pending = self._take_pending(row)
            context = (
                pending[0] if len(pending) == 1 else mx.concatenate(pending, axis=1)
            )
            if self.freelong is not None:
                if n_new > 0:
                    self.freelong.record_committed(state.uid, n_new, row_idx=job_idx)
                rebuilt = self.freelong.maybe_rebuild(
                    state.uid,
                    gen_batch,
                    row.history,
                    self.ring_slots,
                    int(context.shape[1]),
                    history_end=row.history_end,
                    depth_sizer=getattr(state, "depth_sizer", None),
                )
                if rebuilt is not None:
                    self._detach_cohort()
                    row.keys = None
                    row.values = None
                    row.pos = None
                    row.fed = 0
                    row.restored = rebuilt
                    row.rebuilt_prefix = int(rebuilt.shape[1])
                    state.draft_untimed = True
            anchor = committed.reshape(-1)[-1:].astype(mx.int32)
            # Stochastic rows draw proposals from a per-row sampler; the
            # normalized draft distribution feeds Leviathan acceptance.
            sampler = None
            if gen_batch is not None and not bg._is_greedy(gen_batch):
                sampler = bg._resolve_draft_sampler(gen_batch, state)
            rows.append((state, row, context, anchor, sampler))
        # The drafter's projections see rows x block inputs like a verify
        # forward, so the same small-M kernels apply.
        started = time.perf_counter()
        head_rows = self._head_rows_for([(job[0], job[1]) for job in jobs])
        set_verify_qmm_armed(True)
        try:
            proposals = self._draft_batched(
                rows, head_rows=head_rows, tree=self._grows_tree(jobs)
            )
        finally:
            set_verify_qmm_armed(False)
        for (state, *_), (tokens, accept_lps) in zip(rows, proposals):
            self._commit_proposals(state, tokens, accept_lps)
            mx.async_eval(state.drafts)
        # Dispatch time shared across the rows; the GPU work overlaps the
        # next verify like the MTP head's async draft.
        share = (time.perf_counter() - started) * 1000 / max(1, len(rows))
        for state, *_ in rows:
            stats = getattr(state, "stats", None)
            if stats is not None:
                stats.mtp_head_ms += share

    def predraft(self, gen_batch, state, captured, count, anchor) -> bool:
        """Queue the next block before the host reads this cycle's acceptance.

        ``captured`` holds every verify row; ``count`` (a lazy ``(1,)`` array)
        of them commit and ``anchor`` is the lazy last emitted token. The GPU
        drafts while the host settles the cycle; ``adopt_predraft`` then keeps
        the block if the host commits the same count.
        """
        return self.predraft_batch([(gen_batch, state, captured, count, anchor)])

    def extend_context(self, state, captured) -> None:
        """Queue committed rows as context without drafting a block."""
        self.seed(state.uid, captured)
        if self.freelong is not None and captured:
            self.freelong.record_committed(state.uid, int(captured[0].shape[1]))

    def adopt_predraft(self, state, count: int) -> None:
        """Commit the queued block: ``count`` verify rows entered the context."""
        self.adopt_predraft_batch([state], [count])

    def predraft_batch(self, items: Sequence[tuple], packed=None) -> bool:
        """Queue the next block for a multi-row cohort before host sync.

        ``packed`` is ``(rows, layout)`` when one packed verify produced the
        context of every item: its captured rows and the layout that names them.
        """
        if not items:
            return False
        draft_rows = []
        counts = []
        unfed_list = []
        for gen_batch, state, captured, count, anchor in items:
            row = self._row(state.uid)
            if row.restored is not None or not (captured or packed):
                return False
            if self.freelong is not None and self.freelong.wants_score(state.uid):
                return False
            unfed = row.pending_len
            if packed:
                if unfed or packed[1].cap > self.ring_slots:
                    return False
                context = None
            else:
                context = mx.concatenate(
                    [*row.pending, _concat_captured(captured)], axis=1
                )
                if int(context.shape[1]) > self.ring_slots:
                    return False
            sampler = None
            if gen_batch is not None and not bg._is_greedy(gen_batch):
                sampler = bg._resolve_draft_sampler(gen_batch, state)
            draft_rows.append(
                (state, row, context, anchor.reshape(1).astype(mx.int32), sampler)
            )
            counts.append(count.reshape(1) + unfed)
            unfed_list.append(unfed)
        head_rows = self._head_rows_for([(item[0], item[1]) for item in items])
        set_verify_qmm_armed(True)
        try:
            proposals = self._draft_batched(
                draft_rows,
                counts=counts,
                commit=False,
                head_rows=head_rows,
                packed=packed,
                tree=self._grows_tree(items),
            )
        finally:
            set_verify_qmm_armed(False)
        self._predraft.unfed = unfed_list
        to_eval = []
        for (state, *_), (tokens, accept_lps) in zip(draft_rows, proposals):
            if isinstance(tokens, list):
                n = self._proposal_count(state)
                tokens, accept_lps = tokens[:n], accept_lps[:n]
            to_eval.append(tokens)
            to_eval.extend(selection.q_arrays(accept_lps))
        mx.async_eval(*to_eval)
        return True

    def adopt_predraft_batch(
        self, states: Sequence[Any], counts: Sequence[int]
    ) -> None:
        """Commit a queued multi-row predraft block."""
        pre = self._predraft
        self._predraft = None
        cohort = self._cohort
        if pre is None or cohort is None or cohort.uids != pre.uids:
            raise RuntimeError("DFlash predraft does not match the drafting cohort")
        if len(states) != len(pre.uids):
            raise RuntimeError("DFlash predraft batch size mismatch")
        cohort.keys, cohort.values, cohort.pos = pre.keys, pre.values, pre.pos
        for idx, (state, count) in enumerate(zip(states, counts)):
            row = self._row(state.uid)
            row.fed = pre.bases[idx] + pre.unfed[idx] + int(count)
            self._take_pending(row)
            if row.end is not None:
                row.end += int(count)
            self._remember(
                row, pre.contexts[idx][:, : pre.unfed[idx] + int(count)]
            )
            if self.freelong is not None:
                self.freelong.record_committed(state.uid, int(count), row_idx=idx)
            tokens, accept_lps = pre.proposals[idx]
            self._commit_proposals(state, tokens, accept_lps)

    def discard_predraft(self) -> None:
        self._predraft = None

    # --- batched forward -------------------------------------------------

    def _detach_cohort(self) -> None:
        cohort = self._cohort
        if cohort is None:
            return
        for index, uid in enumerate(cohort.uids):
            row = self._rows.get(uid)
            if row is not None:
                row.keys = [layer[index] for layer in cohort.keys]
                row.values = [layer[index] for layer in cohort.values]
                row.pos = cohort.pos[index]
        self._cohort = None

    def _assemble_cohort(self, uids: Sequence[Any], dtype, capacity: int) -> _Cohort:
        uids = tuple(uids)
        cohort = self._cohort
        if (
            cohort is not None
            and cohort.uids == uids
            and cohort.pos.shape[-1] >= capacity
        ):
            return cohort
        self._detach_cohort()
        rows = [self._rows[uid] for uid in uids]
        for row in rows:
            if row.pos is not None:
                capacity = max(capacity, row.pos.shape[-1])
        layers = self.model.layers
        attn = layers[0].self_attn
        shape = (attn.n_kv_heads, capacity, attn.head_dim)
        keys, values = [], []
        for layer_index in range(len(layers)):
            keys.append(
                mx.stack(
                    [
                        (
                            _pad_ring(row.keys[layer_index], capacity, -2)
                            if row.keys is not None
                            else mx.zeros(shape, dtype=dtype)
                        )
                        for row in rows
                    ]
                )
            )
            values.append(
                mx.stack(
                    [
                        (
                            _pad_ring(row.values[layer_index], capacity, -2)
                            if row.values is not None
                            else mx.zeros(shape, dtype=dtype)
                        )
                        for row in rows
                    ]
                )
            )
        empty = mx.full((capacity,), -1, dtype=mx.int32)
        pos = mx.stack(
            [
                _pad_ring(row.pos, capacity, -1, -1) if row.pos is not None else empty
                for row in rows
            ]
        )
        self._cohort = _Cohort(uids=uids, keys=keys, values=values, pos=pos)
        return self._cohort

    def _project_contexts(self, contexts, restored):
        # metal: a projection needs a nonempty shape, and a full window keeps no row.
        width = max(1, max(int(seg.shape[1]) for seg in contexts))
        padded = mx.concatenate(
            [
                (
                    seg
                    if seg.shape[1] == width
                    else mx.concatenate(
                        [
                            seg,
                            mx.zeros(
                                (1, width - seg.shape[1], seg.shape[2]), dtype=seg.dtype
                            ),
                        ],
                        axis=1,
                    )
                )
                for seg in contexts
            ],
            axis=0,
        )
        h_ctx = variants.project_context(self.model, padded)
        if all(prior is None for prior in restored):
            return h_ctx
        lengths = [
            int(seg.shape[1]) + (0 if prior is None else int(prior.shape[1]))
            for prior, seg in zip(restored, contexts)
        ]
        width = max(lengths)
        parts = []
        for index, (prior, seg) in enumerate(zip(restored, contexts)):
            part = h_ctx[index : index + 1, : int(seg.shape[1])]
            if prior is not None:
                part = mx.concatenate([prior.astype(part.dtype), part], axis=1)
            if int(part.shape[1]) < width:
                pad = mx.zeros(
                    (1, width - int(part.shape[1]), part.shape[2]), dtype=part.dtype
                )
                part = mx.concatenate([part, pad], axis=1)
            parts.append(part)
        return mx.concatenate(parts, axis=0)

    def _draft_batched(
        self,
        rows: Sequence[tuple],
        counts=None,
        commit=True,
        head_rows=None,
        packed=None,
        tree=False,
    ):
        """One draft forward for every row; mirrors DFlashAttention rowwise math.

        ``counts`` optionally gives each row's committed context rows as a lazy
        ``(1,)`` array; the rest of its context is written but never attended.
        Without ``commit`` the new rings wait in ``self._predraft``.
        """
        model = self.model
        uids = [state.uid for state, *_ in rows]
        slots = self.ring_slots
        capacity = self.capacity
        batch = len(rows)
        block = self._next_block([state for state, *_ in rows], tree)
        dtype = getattr(model, "context_dtype", None)
        if dtype is None:
            fc = model.encoder.fc if hasattr(model, "encoder") else model.fc
            dtype = fc.weight.dtype if hasattr(fc, "weight") else mx.bfloat16
            if hasattr(fc, "scales"):
                dtype = fc.scales.dtype

        # Context segments: keep at most ``slots`` newest tokens per row and
        # count the rest as skipped so absolute positions stay aligned. A
        # restored context precedes the captures and is already projected.
        segments, restored, lengths, bases = [], [], [], []
        for _state, row, context, _anchor, _sampler in rows:
            if packed:
                lengths.append(packed[1].cap)
                bases.append(row.fed)
                continue
            prior = row.restored if commit else None
            if commit:
                row.restored = None
            held = 0 if prior is None else int(prior.shape[1])
            skip = max(0, held + int(context.shape[1]) - slots)
            if skip >= held:
                prior = None
                context = context[:, skip - held :]
            elif skip:
                prior = prior[:, skip:]
            segments.append(context)
            restored.append(prior)
            lengths.append(
                int(context.shape[1]) + (0 if prior is None else int(prior.shape[1]))
            )
            bases.append(row.fed + skip)
        if packed:
            context_rows = variants.project_context(model, packed[0])
            h_ctx = packed[1].spread(context_rows[0])
        else:
            h_ctx = self._project_contexts(segments, restored)
        width = int(h_ctx.shape[1])

        anchors = mx.concatenate([anchor for _, _, _, anchor, _ in rows]).astype(
            mx.int32
        )
        # DSpark's anchor row proposes the first token, so its block holds the
        # anchor plus block - 2 masks and keeps every row.
        markov = getattr(model, "markov_head", None)
        anchor_slot = markov is not None and bool(
            getattr(model.config, "sample_from_anchor", False)
        )
        if anchor_slot:
            block -= 1
        masks = mx.full(
            (batch, block - 1), int(model.config.mask_token_id), dtype=mx.int32
        )
        inputs = mx.concatenate([anchors[:, None], masks], axis=1)
        h = model._embed_input_tokens(inputs)
        # An fp16 drafter keeps its residual stream and its output convolutions
        # in fp32: on the Qwen3.8 DFlash2 drafter the residual reaches 1.6e5 and
        # the last MLP convolution 1.5e5, past fp16's 65504, while the
        # normalized inputs of every projection stay small.
        wide = dtype == mx.float16
        if self.mask_embedding is not None:
            fill = self.mask_embedding.astype(h.dtype)
            h = mx.concatenate(
                [h[:, :1], mx.broadcast_to(fill, (batch, block - 1, h.shape[-1]))],
                axis=1,
            )

        if wide:
            h = h.astype(mx.float32)
        # Invariant: an unwrapped ring keeps each position in its own slot.
        end = max(1, *(base + length for base, length in zip(bases, lengths)))
        capacity = min(capacity, ((end + 127) // 128) * 128)
        cohort = self._assemble_cohort(uids, dtype, capacity)
        capacity = cohort.pos.shape[-1]
        base_arr = mx.array(bases, dtype=mx.int32)
        if counts is None:
            totals = mx.array([b + n for b, n in zip(bases, lengths)], dtype=mx.int32)
        else:
            totals = base_arr + mx.concatenate(counts).astype(mx.int32)
        query_offsets = totals
        write_slots = [
            mx.array([(b + j) % capacity for j in range(n)], dtype=mx.int32)
            for b, n in zip(bases, lengths)
        ]
        # Invariant: index assignment rebinds the array; a dropped predraft needs the old positions.
        pos = mx.stop_gradient(cohort.pos)
        for index, (b, n, slots_b) in enumerate(zip(bases, lengths, write_slots)):
            if not n:
                continue
            pos[index, slots_b] = mx.arange(b, b + n, dtype=mx.int32)
        # Attend the newest ``slots`` committed positions; block keys always.
        # Unwritten slots hold position -1 until the ring fills.
        ring_valid = (
            (pos >= 0) & (pos >= (totals - slots)[:, None]) & (pos < totals[:, None])
        )
        if self.causal or self.query_windows:
            history = mx.broadcast_to(ring_valid[:, None, :], (batch, block, capacity))
            positions = mx.arange(block)
            block_mask = mx.ones((block, block), dtype=mx.bool_)
            if self.query_windows:
                lower = totals[:, None] + positions - slots
                history = history & (pos[:, None, :] >= lower[:, :, None])
            if self.causal:
                block_mask = positions[None, :] <= positions[:, None]
                if self.query_windows:
                    block_mask = block_mask & (positions[None, :] >= positions[:, None] - slots)
            mask = mx.concatenate(
                [history, mx.broadcast_to(block_mask, (batch, block, block))], axis=2
            )[:, None]
        else:
            mask = mx.concatenate(
                [ring_valid, mx.ones((batch, block), dtype=mx.bool_)], axis=1
            )[:, None, None, :]

        if packed:
            # mlx: scatter casts every index unless all have one type.
            ring_row = mx.arange(batch, dtype=mx.uint32)[:, None, None]
            ring_slot = mx.stack(write_slots)[:, None].astype(mx.uint32)

        new_keys, new_values = [], []
        for layer_index, layer in enumerate(model.layers):
            attn = layer.self_attn
            # DFlash2 layers wrap attention and the MLP in dynamic convs;
            # DFlash v1 layers are plain pre-norm residual blocks.
            attention_conv = getattr(layer, "attention_conv", None)
            mlp_conv = getattr(layer, "mlp_conv", None)
            residual = h
            x = layer.input_layernorm(h)
            if wide:
                x = x.astype(dtype)
            if attention_conv is not None:
                x, kernel = kernels.conv_prepare(attention_conv, x)

            if packed:
                queries, ctx_keys, ctx_values, prop_keys, prop_values = (
                    variants.project_qkv(
                        attn, x.reshape(1, batch * block, -1), context_rows
                    )
                )
                ctx_keys = packed[1].spread(ctx_keys[0])
                ctx_values = packed[1].spread(ctx_values[0])
            else:
                queries, ctx_keys, ctx_values, prop_keys, prop_values = (
                    variants.project_qkv(attn, x, h_ctx)
                )
            # Inkling 2 normalizes context keys with their own weights.
            ctx_k_norm = getattr(attn, "k_norm_ctx", attn.k_norm)
            ctx_keys = ctx_k_norm(
                ctx_keys.reshape(batch, width, attn.n_kv_heads, attn.head_dim)
            ).transpose(0, 2, 1, 3)
            ctx_values = ctx_values.reshape(
                batch, width, attn.n_kv_heads, attn.head_dim
            ).transpose(0, 2, 1, 3)
            if self.value_scale is not None:
                ctx_values = ctx_values * self.value_scale
            ctx_keys = model.rope(ctx_keys, offset=base_arr)

            ring_keys = mx.stop_gradient(cohort.keys[layer_index])
            ring_values = mx.stop_gradient(cohort.values[layer_index])
            if packed:
                heads = mx.arange(attn.n_kv_heads, dtype=mx.uint32)[:, None]
                ring_keys[ring_row, heads, ring_slot] = ctx_keys
                ring_values[ring_row, heads, ring_slot] = ctx_values
            else:
                for index, (n, slots_b) in enumerate(zip(lengths, write_slots)):
                    if not n:
                        continue
                    # mlx: a scalar index beside an array index moves the array's axis first.
                    row = slice(index, index + 1)
                    ring_keys[row, :, slots_b, :] = ctx_keys[row, :, :n, :]
                    ring_values[row, :, slots_b, :] = ctx_values[row, :, :n, :]
            new_keys.append(ring_keys)
            new_values.append(ring_values)

            queries = attn.q_norm(
                queries.reshape(batch, block, attn.n_heads, -1)
            ).transpose(0, 2, 1, 3)
            prop_keys = attn.k_norm(
                prop_keys.reshape(batch, block, attn.n_kv_heads, -1)
            ).transpose(0, 2, 1, 3)
            prop_values = prop_values.reshape(
                batch, block, attn.n_kv_heads, -1
            ).transpose(0, 2, 1, 3)
            if self.value_scale is not None:
                prop_values = prop_values * self.value_scale
            queries = model.rope(queries, offset=query_offsets)
            prop_keys = model.rope(prop_keys, offset=query_offsets)
            attended = self._block_attention(
                attn, queries, ring_keys, ring_values, prop_keys, prop_values, mask
            )
            attended = attended.transpose(0, 2, 1, 3).reshape(batch, block, -1)
            attended = attn.o_proj(variants.gate_output(attn, x, attended))
            if attention_conv is not None:
                if wide:
                    attended = attended.astype(mx.float32)
                attended = kernels.conv_finish(attention_conv, attended, kernel)
            h = residual + attended

            residual = h
            x = layer.post_attention_layernorm(h)
            if wide:
                x = x.astype(dtype)
            if mlp_conv is not None:
                x, kernel = kernels.conv_prepare(mlp_conv, x)
            x = variants.gated_mlp(layer.mlp, x)
            if mlp_conv is not None:
                if wide:
                    x = x.astype(mx.float32)
                x = kernels.conv_finish(mlp_conv, x, kernel)
            h = residual + x

        if commit:
            cohort.keys = new_keys
            cohort.values = new_values
            cohort.pos = pos
            for index, ((_state, row, *_), b, n) in enumerate(
                zip(rows, bases, lengths)
            ):
                row.fed = b + n
                # Do not persist a non-contiguous FreeLong working set into row.history.
                skip_prefix = row.rebuilt_prefix
                row.rebuilt_prefix = 0
                if skip_prefix < n:
                    self._remember(row, h_ctx[index : index + 1, skip_prefix:n])
        elif width <= self.capacity - slots:
            # Invariant: these rows went to slots whose old positions are never attended.
            cohort.keys, cohort.values = new_keys, new_values

        draft_hidden = model.norm(h) if anchor_slot else model.norm(h[:, 1:])
        if wide:
            draft_hidden = draft_hidden.astype(dtype)
        selector = getattr(model, "candidate_selector", None)
        if head_rows is not None and not (
            selector is not None
            and getattr(model, "markov_head", None) is None
            and selection.fused_select_eligible(selector, draft_hidden)
        ):
            head_rows = None
        if head_rows is not None:
            logits = self.vocabulary.logits(
                draft_hidden,
                head_rows,
                float(getattr(model.config, "output_multiplier", 1.0)),
                softcap=(
                    None
                    if self.post_softcap
                    else getattr(model.config, "final_logit_softcapping", None)
                ),
            )
        elif self.post_softcap:
            logits = model.lm_head(draft_hidden) * float(
                getattr(model.config, "output_multiplier", 1.0)
            )
        else:
            logits = model._logits(draft_hidden)
        samplers = [sampler for *_, sampler in rows]
        if markov is not None:
            prepare = getattr(markov, "prepare_block", None)
            if prepare is not None:
                # Recurrent Markov heads start each block from the newest
                # committed context row. A predraft's context holds every
                # verify row, and only ``counts`` of them commit: the head
                # must not read the row of a draft the target rejected.
                newest, held = h_ctx, lengths
                if counts is not None:
                    last = mx.concatenate(counts).astype(mx.int32) - 1
                    newest = mx.take_along_axis(h_ctx, last[:, None, None], axis=1)
                    held = [1] * batch
                prepare(draft_hidden, newest, held, uids)
            proposals = selection.select_markov(markov, logits, anchors, samplers)
        elif selector is not None and selection.fused_select_eligible(
            selector, draft_hidden
        ):
            select = selection.grow_tree if tree else selection.select_fused
            proposals = select(
                selector,
                draft_hidden,
                logits,
                anchors,
                samplers,
                post_softcap=self.post_softcap,
                valid_vocab_size=self.valid_vocab_size,
                rows=head_rows,
            )
        elif all(sampler is None for sampler in samplers):
            if selector is not None:
                search_logits = (
                    logits[..., : self.valid_vocab_size]
                    if self.valid_vocab_size is not None
                    else logits
                )
                tokens = selector.select(
                    draft_hidden, search_logits, anchors, selection.greedy_proposals
                )
            else:
                tokens = selection.greedy_proposals(logits)
            proposals = [(tokens[i : i + 1], []) for i in range(batch)]
        elif selector is not None:
            proposals = selection.select_sampled(
                selector,
                draft_hidden,
                logits,
                anchors,
                samplers,
                post_softcap=self.post_softcap,
                valid_vocab_size=self.valid_vocab_size,
            )
        else:
            proposals = selection.sample_positions(logits, samplers)
        if not commit:
            self._predraft = _Predraft(
                uids=tuple(uids),
                keys=new_keys,
                values=new_values,
                pos=pos,
                bases=bases,
                unfed=[],
                proposals=proposals,
                contexts=[h_ctx[i : i + 1, :n] for i, n in enumerate(lengths)],
            )
        return proposals
