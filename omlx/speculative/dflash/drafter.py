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

from ...patches.mlx_lm_mtp import batch_generator as bg
from ...patches.qwen35_verify_qmm import set_verify_qmm_armed
from . import kernels, selection, variants
from .depth import (
    DepthStats,
    DraftDepthController,
    extract_draft_confidences,
    gpu_confidence_prefix_length,
    resolve_conf_batch_agg,
    resolve_conf_batch_ladder,
    resolve_conf_mode,
    resolve_conf_source,
    resolve_conf_sync_mode,
    resolve_min_conf,
    snap_conf_depth_to_ladder,
)

# Finished requests whose drafter context stays available for prefix hits.
_KEPT_REQUESTS = 32
_KEPT_QUANT_BITS = 4
_KEPT_QUANT_GROUP_SIZE = 64
# Released rows waiting for the scheduler to name their tokens.
_RELEASED_ROWS = 32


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


@dataclass
class _KeptContext:
    """Projected context of a finished request, for its prefix-cache hits."""

    tokens: list[int]
    context: mx.array | tuple[mx.array, mx.array, mx.array]
    end: int
    dtype: mx.Dtype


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
    confs: list[Any] = field(default_factory=list)
    keep_arr: mx.array | None = None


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
        source_path: str,
        adaptive: bool = True,
        window_size: int | None = None,
        value_scale: float | None = None,
        mask_embedding: mx.array | None = None,
        post_softcap: float | None = None,
        valid_vocab_size: int | None = None,
        min_conf: float | None = None,
        conf_mode: str | None = None,
        conf_source: str | None = None,
        conf_batch_agg: str | None = None,
        conf_sync_mode: str | None = None,
        conf_batch_ladder: str | tuple[int, ...] | list[int] | None = None,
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
        self.min_conf = resolve_min_conf(min_conf)
        self.conf_mode = resolve_conf_mode(conf_mode)
        self.conf_source = resolve_conf_source(conf_source)
        self.conf_batch_agg = resolve_conf_batch_agg(conf_batch_agg)
        self.conf_sync_mode = resolve_conf_sync_mode(conf_sync_mode)
        self.conf_batch_ladder = resolve_conf_batch_ladder(conf_batch_ladder)
        self._inflight_conf: dict[tuple, tuple[mx.array, int, int]] = {}
        self._conf_emas: dict[tuple, float] = {}
        self._conf_depth_hints: dict[tuple, int] = {}
        self.target_layer_ids: list[int] = [
            int(i) for i in model.config.target_layer_ids
        ]
        self.block_size = int(block_size)
        # Lightning MTP reads this as the maximum draft depth.
        self.depth = self.block_size - 1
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
        self._rows: dict[Any, _RowContext] = {}
        self._cohort: _Cohort | None = None
        self._depth_stats: DepthStats | None = None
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
        if controller is not None:
            count = max(0, min(count, int(controller.cur)))
        return count

    def depth_controller_factory(self, gen_batch):
        """Depth controller maker for greedy requests of a causal DFlash2 checkpoint."""
        causal = getattr(self.model.config, "is_causal", False)
        if not (self.kind == "dflash2" and causal and bg._is_greedy(gen_batch)):
            return None
        if self._depth_stats is None:
            self._depth_stats = DepthStats(self.depth)
        stats = self._depth_stats
        margin = bg._effective_loop_tax(gen_batch.model)
        offsets = bg._prompt_priming._row_offsets(gen_batch.prompt_cache, 1)
        context = int(offsets[0]) if offsets else 0
        return lambda depth: DraftDepthController(
            stats, depth, context=context, exit_margin=margin
        )

    def _commit_proposals(
        self, state, tokens, accept_lps, *, conf_keep_arr: mx.array | None = None
    ) -> None:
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
        state._conf_keep_arr = conf_keep_arr

    def _compute_conf_keep(
        self, confs: list[Any] | None, *, min_drafts: int
    ) -> mx.array | None:
        if self.min_conf <= 0.0 or not confs or any(c is None for c in confs):
            return None
        confs_2d = confs[0] if len(confs) == 1 else mx.concatenate(confs, axis=0)
        return gpu_confidence_prefix_length(
            confs_2d,
            min_conf=self.min_conf,
            mode=self.conf_mode,
            batch_agg=self.conf_batch_agg,
            min_drafts=min_drafts,
        )

    def resolve_verify_depth(
        self, states: Sequence[Any], *, min_drafts: int = 0
    ) -> int | None:
        """Return verify depth from the GPU-resident confidence length tensor."""
        if self.min_conf <= 0.0 or not states:
            return None
        if any(
            getattr(s, "copy_drafts", False) or getattr(s, "drafts", None) is None
            for s in states
        ):
            for s in states:
                s._conf_keep_arr = None
            return None
        keep_arr = None
        for s in states:
            arr = getattr(s, "_conf_keep_arr", None)
            if arr is not None:
                keep_arr = arr
                break
        for s in states:
            s._conf_keep_arr = None
        if keep_arr is None:
            return None
        max_avail = min(int(s.drafts.shape[0]) for s in states)
        floor = min(int(min_drafts), max_avail)
        if self.conf_sync_mode == "zero_sync":
            key = tuple(s.uid for s in states)
            self._inflight_conf[key] = (keep_arr, floor, max_avail)
            hint = self._conf_depth_hints.get(key, max_avail)
            result = max(floor, min(max_avail, hint))
        else:
            keep = int(keep_arr.item())
            result = max(floor, min(max_avail, keep))
        if len(states) > 1 and self.conf_batch_ladder:
            result = snap_conf_depth_to_ladder(
                result, self.conf_batch_ladder, floor=floor, cap=max_avail
            )
        return result

    def observe_completed_conf(self, states: Sequence[Any]) -> None:
        """Observe completed ``keep_arr`` after verify host sync without extra barrier."""
        if self.min_conf <= 0.0 or self.conf_sync_mode != "zero_sync" or not states:
            return
        key = tuple(s.uid for s in states)
        item = self._inflight_conf.pop(key, None)
        if item is None:
            return
        keep_arr, floor, max_avail = item
        observed = max(floor, min(max_avail, int(keep_arr.item())))
        prev = self._conf_emas.get(key)
        ema = float(observed) if prev is None else 0.5 * float(observed) + 0.5 * prev
        self._conf_emas[key] = ema
        hint = max(floor, min(self.depth, int(round(ema))))
        if len(states) > 1 and self.conf_batch_ladder:
            hint = snap_conf_depth_to_ladder(
                hint, self.conf_batch_ladder, floor=floor, cap=self.depth
            )
        self._conf_depth_hints[key] = hint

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
        if captured:
            self._request_seeds.setdefault(request_id, []).append(
                _concat_captured(captured)
            )
            if position is not None:
                self._request_starts.setdefault(request_id, int(position))

    def prepare_request(
        self, request_id: str, prompt_tokens: Sequence[int], cached: int
    ) -> int:
        """Restore the context of a prefix-cache hit from a finished request.

        Cached tokens skip prefill, so the drafter never sees their layer
        captures. A kept request whose tokens match the first ``cached``
        prompt tokens supplies the rows just before ``cached``. Returns the
        number of restored rows. Only the first call per request counts: a
        prefill resumed after a pause keeps what its first attempt captured.
        """
        cached = int(cached)
        if cached <= 0 or request_id in self._request_starts:
            return 0
        self._request_starts[request_id] = cached
        prefix = list(prompt_tokens[:cached])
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
        self, request_id: str, tokens: Sequence[int] | None = None
    ) -> None:
        """Forget a request; with its ``tokens``, keep its context for hits."""
        self._request_seeds.pop(request_id, None)
        self._request_starts.pop(request_id, None)
        self._request_restored.pop(request_id, None)
        uid = self._request_uids.pop(request_id, None)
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

    def clear(self) -> None:
        self.reset_rows()
        self._request_seeds.clear()
        self._request_starts.clear()
        self._request_restored.clear()
        self._kept.clear()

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

    def draft(self, jobs: Sequence[tuple]) -> None:
        """Draft the next block for every job after its cycle committed.

        Each job is ``(gen_batch, state, captured, committed, prev_buf)`` in the
        Lightning MTP draft-job layout: ``captured`` holds the per-layer hidden
        rows ``[(1, n, H), ...]`` of the positions just committed and
        ``committed[-1]`` is the newest committed token, which anchors the
        block. Writes ``state.drafts`` and clears the head-only logprob lists.
        """
        rows = []
        for gen_batch, state, captured, committed, _prev_buf in jobs:
            row = self._row(state.uid)
            if captured:
                self._queue(row, _concat_captured(captured))
            if not row.pending:
                raise RuntimeError(
                    f"DFlash drafter has no context for uid={state.uid!r}"
                )
            pending = self._take_pending(row)
            context = (
                pending[0] if len(pending) == 1 else mx.concatenate(pending, axis=1)
            )
            anchor = committed.reshape(-1)[-1:].astype(mx.int32)
            # Stochastic rows draw proposals from a per-row sampler; the
            # normalized draft distribution feeds Leviathan acceptance.
            sampler = None
            if gen_batch is not None and not bg._is_greedy(gen_batch):
                sampler = bg._resolve_draft_sampler(gen_batch, state)
            rows.append((state, row, context, anchor, sampler))
        # The drafter's projections see rows x block inputs like a verify
        # forward, so the same small-M kernels apply.
        confs: list[Any] | None = [] if self.min_conf > 0.0 else None
        started = time.perf_counter()
        set_verify_qmm_armed(True)
        try:
            proposals = self._draft_batched(rows, out_confs=confs)
        finally:
            set_verify_qmm_armed(False)
        keep_arr = self._compute_conf_keep(confs, min_drafts=1 if len(rows) > 1 else 0)
        to_eval = []
        for (state, *_), (tokens, accept_lps) in zip(rows, proposals):
            self._commit_proposals(state, tokens, accept_lps, conf_keep_arr=keep_arr)
            to_eval.append(state.drafts)
        if keep_arr is not None:
            to_eval.append(keep_arr)
        if to_eval:
            mx.async_eval(*to_eval)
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

    def adopt_predraft(self, state, count: int) -> None:
        """Commit the queued block: ``count`` verify rows entered the context."""
        self.adopt_predraft_batch([state], [count])

    def predraft_batch(
        self, items: Sequence[tuple]
    ) -> bool:
        """Queue the next block for a multi-row cohort before host sync."""
        if not items:
            return False
        draft_rows = []
        counts = []
        unfed_list = []
        for gen_batch, state, captured, count, anchor in items:
            if not captured:
                return False
            row = self._row(state.uid)
            if row.restored is not None:
                return False
            unfed = row.pending_len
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
        confs: list[Any] | None = [] if self.min_conf > 0.0 else None
        set_verify_qmm_armed(True)
        try:
            proposals = self._draft_batched(
                draft_rows, counts=counts, commit=False, out_confs=confs
            )
        finally:
            set_verify_qmm_armed(False)
        keep_arr = self._compute_conf_keep(
            confs, min_drafts=1 if len(draft_rows) > 1 else 0
        )
        self._predraft.unfed = unfed_list
        self._predraft.keep_arr = keep_arr
        if confs is not None:
            self._predraft.confs = confs
        to_eval = []
        for (state, *_), (tokens, accept_lps) in zip(draft_rows, proposals):
            if isinstance(tokens, list):
                n = self._proposal_count(state)
                tokens, accept_lps = tokens[:n], accept_lps[:n]
            to_eval.append(tokens)
            to_eval.extend(selection.q_arrays(accept_lps))
        if keep_arr is not None:
            to_eval.append(keep_arr)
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
            tokens, accept_lps = pre.proposals[idx]
            self._commit_proposals(
                state, tokens, accept_lps, conf_keep_arr=pre.keep_arr
            )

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

    def _draft_batched(
        self,
        rows: Sequence[tuple],
        counts=None,
        commit: bool = True,
        out_confs: list[Any] | None = None,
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
        block = self.block_size
        if self.kind == "dflash2" and getattr(model.config, "is_causal", False):
            # Invariant: a causal block's leading proposals do not depend on its later rows.
            verify_next = max(self._proposal_count(state) for state, *_ in rows)
            block = min(block, max(1, verify_next) + 2)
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
        # Metal projections need a nonempty shape even when the window keeps no context.
        width = max(1, max(int(seg.shape[1]) for seg in segments))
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
                for seg in segments
            ],
            axis=0,
        )
        h_ctx = variants.project_context(model, padded)
        if any(prior is not None for prior in restored):
            width = max(lengths)
            parts = []
            for index, (prior, seg) in enumerate(zip(restored, segments)):
                part = h_ctx[index : index + 1, : int(seg.shape[1])]
                if prior is not None:
                    part = mx.concatenate([prior.astype(part.dtype), part], axis=1)
                if int(part.shape[1]) < width:
                    pad = mx.zeros(
                        (1, width - int(part.shape[1]), part.shape[2]), dtype=part.dtype
                    )
                    part = mx.concatenate([part, pad], axis=1)
                parts.append(part)
            h_ctx = mx.concatenate(parts, axis=0)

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
        if (
            self.kind == "dflash2"
            and self.causal
            and self.query_windows
            and batch == 1
            and rows[0][-1] is None
        ):
            # Invariant: an unwrapped ring keeps each position in its own slot.
            end = max(1, bases[0] + lengths[0])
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
        # Fresh wrappers: an index assignment rebinds the wrapped array, and a
        # predraft must leave the cohort's rings untouched.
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
            for index, (n, slots_b) in enumerate(zip(lengths, write_slots)):
                if not n:
                    continue
                ring_keys[index, :, slots_b, :] = ctx_keys[index, :, :n, :]
                ring_values[index, :, slots_b, :] = ctx_values[index, :, :n, :]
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
            keys = mx.concatenate([ring_keys, prop_keys], axis=2)
            values = mx.concatenate([ring_values, prop_values], axis=2)
            attended = mx.fast.scaled_dot_product_attention(
                queries,
                keys,
                values,
                scale=attn.scale,
                mask=mask,
                sinks=getattr(attn, "attention_sink_bias", None),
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
                self._remember(row, h_ctx[index : index + 1, :n])

        draft_hidden = model.norm(h) if anchor_slot else model.norm(h)[:, 1:]
        if wide:
            draft_hidden = draft_hidden.astype(dtype)
        if self.post_softcap:
            logits = model.lm_head(draft_hidden) * float(
                getattr(model.config, "output_multiplier", 1.0)
            )
        else:
            logits = model._logits(draft_hidden)
        samplers = [sampler for *_, sampler in rows]
        selector = getattr(model, "candidate_selector", None)
        want_conf = out_confs is not None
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
            if want_conf:
                out_confs.extend([None] * batch)
        elif selector is not None and selection.fused_select_eligible(
            selector, draft_hidden
        ):
            if want_conf:
                fused = selection.select_fused_with_conf(
                    selector,
                    draft_hidden,
                    logits,
                    anchors,
                    samplers,
                    post_softcap=self.post_softcap,
                    valid_vocab_size=self.valid_vocab_size,
                    conf_source=self.conf_source,
                )
                proposals = [(t, lps) for t, lps, _ in fused]
                out_confs.extend(conf for _, _, conf in fused)
            else:
                proposals = selection.select_fused(
                    selector,
                    draft_hidden,
                    logits,
                    anchors,
                    samplers,
                    post_softcap=self.post_softcap,
                    valid_vocab_size=self.valid_vocab_size,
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
                if want_conf:
                    _, gconfs = selection.greedy_proposals_with_conf(
                        search_logits, conf_source=self.conf_source
                    )
                    out_confs.extend(gconfs[i : i + 1] for i in range(batch))
            else:
                if want_conf:
                    tokens, gconfs = selection.greedy_proposals_with_conf(
                        logits,
                        valid_vocab_size=self.valid_vocab_size,
                        conf_source=self.conf_source,
                    )
                    out_confs.extend(gconfs[i : i + 1] for i in range(batch))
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
            if want_conf:
                _, gconfs = selection.greedy_proposals_with_conf(
                    logits,
                    valid_vocab_size=self.valid_vocab_size,
                    conf_source=self.conf_source,
                )
                for idx, (toks, lps) in enumerate(proposals):
                    out_confs.append(
                        gconfs[idx : idx + 1]
                        if samplers[idx] is None
                        else extract_draft_confidences(toks, lps)
                    )
        else:
            proposals = selection.sample_positions(logits, samplers)
            if want_conf:
                _, gconfs = selection.greedy_proposals_with_conf(
                    logits,
                    valid_vocab_size=self.valid_vocab_size,
                    conf_source=self.conf_source,
                )
                for idx, (toks, lps) in enumerate(proposals):
                    out_confs.append(
                        gconfs[idx : idx + 1]
                        if samplers[idx] is None
                        else extract_draft_confidences(toks, lps)
                    )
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
