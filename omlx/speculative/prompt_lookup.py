# SPDX-License-Identifier: Apache-2.0
"""Standalone prompt-lookup drafter for models without an MTP or DFlash head."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any

import mlx.core as mx

from ..patches.mlx_lm_mtp import batch_generator as bg
from ..patches.mlx_lm_mtp import context_copy as _context_copy

DEFAULT_MAX_DRAFT = 7
DEFAULT_MIN_MATCH = 5


class PromptLookupDrafter:
    """Zero-weight speculative drafter backed by ``ContextCopy``.

    Proposes suffix matches from the prompt and generated history when a
    repeat appears, and emits an empty draft (a plain 1-token target step)
    otherwise.
    """

    kind = "prompt_lookup"
    target_layer_ids: tuple[int, ...] = ()
    adaptive = False
    context_copy = False

    def __init__(
        self,
        *,
        max_draft: int = DEFAULT_MAX_DRAFT,
        min_match: int = DEFAULT_MIN_MATCH,
    ) -> None:
        if max_draft < 2 or max_draft > _context_copy.MAX_COPY:
            raise ValueError(
                f"max_draft must be between 2 and {_context_copy.MAX_COPY}"
            )
        if min_match < 3:
            raise ValueError("min_match must be at least 3")
        self.depth = int(max_draft)
        self.block_size = self.depth + 1
        self.min_match = int(min_match)

    def decode_scope(self, uids: Sequence[Any]):
        return nullcontext()

    def observe(self, uids: Sequence[Any], captured: Sequence[mx.array]) -> None:
        return None

    def release(self, uids: Sequence[Any]) -> None:
        return None

    def extend_context(self, state: Any, rows_hidden: Sequence[mx.array]) -> None:
        return None

    def discard_predraft(self) -> None:
        return None

    def adopt_predraft(self, state: Any, count: int) -> None:
        return None

    def clear(self) -> None:
        return None

    def _copier_for(self, gen_batch: Any, state: Any) -> _context_copy.ContextCopy:
        if state.context_copy is None:
            cap = bg._max_verify_rows(gen_batch.model)
            wide = (
                cap > _context_copy.MAX_COPY
                if cap is not None
                else bg._row_exact_verify(gen_batch.model)
            )
            state.context_copy = _context_copy.ContextCopy(
                wide_window=wide,
                enter_match=self.min_match,
            )
        return state.context_copy

    def draft(self, jobs: Sequence[tuple]) -> None:
        for gen_batch, state, _rows_hidden, committed, _prev_buf in jobs:
            copier = self._copier_for(gen_batch, state)
            if state.queue:
                state._lookup_vocab_size = int(state.queue[-1][1].shape[-1])
            committed_ids = [int(t) for t in committed.tolist()]
            queued_ids = [int(item[0]) for item in state.queue]
            history = gen_batch.tokens[0]
            if not queued_ids and committed_ids and history[-len(committed_ids) :] == committed_ids:
                history = history[: -len(committed_ids)]
                pending_ids = committed_ids
                extra_pending = 0
            elif (
                queued_ids
                and committed_ids
                and queued_ids[-len(committed_ids) :] == committed_ids
            ):
                pending_ids = queued_ids
                extra_pending = len(pending_ids)
            else:
                pending_ids = queued_ids + committed_ids
                extra_pending = len(pending_ids)
            state.copy_untimed = copier.extend(history, pending_ids)
            room = (
                gen_batch.max_tokens[0]
                - gen_batch._num_tokens[0]
                - extra_pending
                - 1
            )
            if room < 2:
                copied: list[int] = []
            elif copier.wide_window:
                copied = copier.propose(min(room, self.depth), wide_limit=room)
            else:
                copied = copier.propose(min(room, self.depth))
            if copied:
                state.drafts = mx.array(copied, dtype=mx.uint32)
                state.draft_lps = []
                if bg._is_greedy(gen_batch):
                    state.draft_accept_lps = []
                else:
                    vocab = int(getattr(state, "_lookup_vocab_size", 0))
                    state.draft_accept_lps = bg._copy_draft_q(copied, vocab)
                state.copy_drafts = True
            else:
                state.drafts = mx.array([], dtype=mx.uint32)
                state.draft_lps = []
                state.draft_accept_lps = []
                state.copy_drafts = False


__all__ = [
    "DEFAULT_MAX_DRAFT",
    "DEFAULT_MIN_MATCH",
    "PromptLookupDrafter",
]
