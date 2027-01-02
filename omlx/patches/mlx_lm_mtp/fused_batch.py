# SPDX-License-Identifier: Apache-2.0
"""Shared verification with request-local Lightning MTP acceptance and history."""

from __future__ import annotations

import contextlib
import copy
import logging
import time
from collections import defaultdict

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, BatchKVCache, CacheList

# Text-only distributed ranks can run without mlx-vlm installed.
try:
    from mlx_vlm.models import cache as vlm_cache
    from mlx_vlm.speculative.cache_state import SpeculativeCacheTransaction
except ImportError:
    vlm_cache = None
    SpeculativeCacheTransaction = ()

from ..kv_roll import reserve_append_room
from . import batch_generator as bg
from . import batched_head, packed_rows

logger = logging.getLogger(__name__)


def _supports_batch_rollback(cache):
    if type(cache) is CacheList or (
        vlm_cache is not None and type(cache) is vlm_cache.CacheList
    ):
        return all(_supports_batch_rollback(part) for part in cache.caches)
    return (
        type(cache) in (ArraysCache, BatchKVCache)
        or (
            vlm_cache is not None
            and type(cache) in (vlm_cache.ArraysCache, vlm_cache.BatchKVCache)
        )
        or getattr(type(cache), "_omlx_mtp_batch_rollback_cache", False)
        # Quantized batch caches trim each row in place (_ragged_trim_rows).
        or getattr(type(cache), "_omlx_ragged_trim", False)
    )


def _cache_leaves(caches):
    """Leaf caches of a prompt cache list (CacheList parts flattened)."""
    leaves, stack = [], list(caches)
    while stack:
        entry = stack.pop()
        if entry is None:
            continue
        subs = getattr(entry, "caches", None)
        if subs is not None:
            stack.extend(subs)
        else:
            leaves.append(entry)
    return leaves


def _is_plain_batch_kv(leaf) -> bool:
    return type(leaf) is BatchKVCache or (
        vlm_cache is not None and type(leaf) is vlm_cache.BatchKVCache
    )


def _ragged_mixed_with_plain_kv(caches):
    """Whether ragged-trim caches sit next to a plain batch KV cache.

    The model builds one mask for all attention layers, so both kinds must end
    each row at the same column (``turboquant_skip_last`` makes every batch mixed).
    """
    leaves = _cache_leaves(caches)
    ragged = any(getattr(type(c), "_omlx_ragged_trim", False) for c in leaves)
    plain_kv = any(_is_plain_batch_kv(c) for c in leaves)
    return ragged and plain_kv


def _mixed_row_ends(leaf):
    """Each row's written end in one attention layer of a mixed batch, or None.

    A plain layer with a deferred tail ends row ``r`` at ``_idx - tail[r]``.
    """
    if getattr(type(leaf), "_omlx_ragged_trim", False):
        return tuple(leaf._ends())
    if _is_plain_batch_kv(leaf):
        end = int(leaf._idx)
        tail = getattr(leaf, "__dict__", {}).get("_omlx_tail")
        if tail and any(tail):
            return tuple(end - t for t in tail)
        rows = getattr(leaf, "offset", None)
        count = int(rows.shape[0]) if hasattr(rows, "shape") and rows.ndim else 1
        return tuple([end] * count)
    return None


def _mixed_rows_agree(caches) -> bool:
    """Whether every attention layer of a mixed batch ends each row at the
    same column, so the one mask the model builds fits all of them."""
    layouts = set()
    for leaf in _cache_leaves(caches):
        ends = _mixed_row_ends(leaf)
        if ends is not None:
            layouts.add(ends)
            if len(layouts) > 1:
                return False
    return True


def _align_mixed_rows_if_needed(caches) -> bool:
    """Realign a mixed batch only when its layers disagree on the row ends.

    They disagree after the plain layer realigns its deferred tail.
    """
    if _mixed_rows_agree(caches):
        _trim_common_tail(caches)
        return False
    _align_mixed_rows(caches)
    return True


def _trim_common_tail(caches) -> None:
    """Drop the deferred-tail columns every row shares.

    The plain bank then ends at the longest row, as wide as the quantized layers.
    """
    for leaf in _cache_leaves(caches):
        tail = getattr(leaf, "__dict__", {}).get("_omlx_tail")
        if not tail:
            continue
        common = min(tail)
        if common <= 0:
            continue
        leaf._idx = int(leaf._idx) - common
        rest = [t - common for t in tail]
        if any(rest):
            leaf.__dict__["_omlx_tail"] = rest
        else:
            leaf.__dict__.pop("_omlx_tail", None)


def _align_mixed_rows(caches):
    """End every row at the last column again, in every attention layer."""
    deferred = None
    for leaf in _cache_leaves(caches):
        if getattr(type(leaf), "_omlx_ragged_trim", False):
            align = getattr(leaf, "_align_row_ends", None)
            if callable(align):
                align()
        elif getattr(leaf, "__dict__", {}).get("_omlx_tail"):
            if deferred is None:
                from .. import qwen35_deferred_realign as deferred
            deferred.realign(leaf)


@contextlib.contextmanager
def _ragged_trim_rows(cache, accepted, depth):
    """Trim each row of the ragged-trim caches to ``accepted[b] + 1`` kept tokens.

    They read as speculating meanwhile, so the model's own rollback skips them.
    """
    all_leaves = _cache_leaves(cache)
    leaves = [
        entry
        for entry in all_leaves
        if getattr(type(entry), "_omlx_ragged_trim", False)
        and not getattr(entry, "is_speculating", False)
    ]
    plain = (
        [entry for entry in all_leaves if _is_plain_batch_kv(entry)] if leaves else []
    )
    drops = [max(0, int(depth) - int(a)) for a in accepted]
    for entry in leaves:
        entry.trim_rows(drops)
        entry.is_speculating = True
    for entry in plain:
        entry.__dict__["_omlx_unbounded_tail"] = True
    try:
        yield
    finally:
        for entry in leaves:
            entry.__dict__.pop("is_speculating", None)
        for entry in plain:
            entry.__dict__.pop("_omlx_unbounded_tail", None)


def _independent_verify(model):
    """These backbones keep a singleton-only context for the draft head."""
    for host in (
        model,
        getattr(model, "language_model", None),
        getattr(model, "_language_model", None),
    ):
        if host is None:
            continue
        if getattr(host, "_omlx_mtp_independent_verify", False):
            return True
    return False


def advance(batch, batch_state, total=None):
    """Advance empty row queues, sharing equal-depth target verification.

    With ``total`` the requests share that many rows by how sure their drafts are.

    Models with vector rollback keep the complete target cache in place.
    Other models use a private view per distinct accepted length and their
    existing scalar rollback contract, including QSA caches.
    Sampling, processors and head caches always belong to an individual UID.
    """
    if total is not None:
        _advance_packed(batch, batch_state, total)
        return
    states = [batch_state.states[uid] for uid in batch.uids]
    if (
        len(states) > 1
        and not _independent_verify(batch.model)
        and all(
            state.chain
            and not state.queue
            and state.next_main is not None
            and state.drafts is not None
            for state in states
        )
        and len({int(state.drafts.shape[0]) for state in states}) == 1
    ):
        # The complete batch already has the required row order and padding.
        # Keep it intact until acceptance determines each committed cache.
        rows = [
            (
                index,
                bg._make_row_batch(
                    batch, index, prompt_cache=batch.prompt_cache, state=state
                ),
                state,
            )
            for index, state in enumerate(states)
        ]
        replacements = {}
        retained = _advance_group(
            batch,
            int(states[0].drafts.shape[0]),
            rows,
            replacements,
            cache=batch.prompt_cache,
        )
        if not retained:
            bg._replace_cache_rows(batch, replacements)
        return

    batched_head.flush(batch_state)
    groups = defaultdict(list)
    replacements = {}
    host = _row_verify_host(batch.model)
    limit = bg._shared_verify_width(batch.model) if host is not None else 0
    together = set()
    if limit and len(states) > 1:
        # Each request verifies its own block. Blocks share a forward while their rows fit
        # it together: whatever their widths on a host that takes ragged blocks, else
        # blocks of one width.
        ragged = bg._ragged_verify(batch.model)
        chunks, used, open_chunk = [[]], 0, {}
        for index, state in enumerate(states):
            if (
                not state.queue
                and state.chain
                and state.next_main is not None
                and state.drafts is not None
            ):
                rows = int(state.drafts.shape[0]) + 1
                if not ragged:
                    chunk = open_chunk.get(rows)
                    if chunk is None or (len(chunk) + 1) * rows > limit:
                        chunk = open_chunk[rows] = []
                        chunks.append(chunk)
                    chunk.append(index)
                    continue
                chunks[-1].append(index)
                used += rows
        if ragged and used > limit:
            chunks = _fit_one_forward(states, chunks[-1], limit)
        for chunk in chunks:
            if len(chunk) > 1 and _verify_rows_together(batch, batch_state, host, chunk, replacements):
                together.update(chunk)
    for index, uid in enumerate(batch.uids):
        state = batch_state.states[uid]
        if state.queue or index in together:
            continue
        row = bg._make_row_batch(batch, index, state=state)
        if not state.chain or _independent_verify(batch.model):
            reserve_append_room(row.prompt_cache)
            bg._set_singleton_mrope_delta(row)
            bg._run_verify_cycle(row, state)
            replacements[index] = row.prompt_cache
            batch._token_context[index] = row._token_context[0]
            continue
        if state.next_main is None or state.drafts is None:
            raise bg._MtpStepFallback(f"missing draft state for uid={uid}")
        groups[int(state.drafts.shape[0])].append((index, row, state))

    for depth, rows in groups.items():
        _advance_group(batch, depth, rows, replacements)

    bg._replace_cache_rows(batch, replacements)


def _fit_one_forward(states, indices, limit):
    per_forward = len(indices) if len(indices) <= limit else max(1, limit // 2)
    chunks = [indices[at : at + per_forward] for at in range(0, len(indices), per_forward)]
    for chunk in chunks:
        widths = {index: int(states[index].drafts.shape[0]) for index in chunk}
        over = sum(widths.values()) + len(chunk) - limit
        while over > 0:
            widest = max(chunk, key=lambda index: (widths[index], index))
            widths[widest] -= 1
            over -= 1
        for index in chunk:
            bg._clip_block_drafts(states[index], widths[index])
    return chunks


def _row_verify_host(model):
    """The model object that verifies several requests' blocks in one forward while
    keeping each request's own cache and rollback (mtp_verify_rows), or None."""
    if not _independent_verify(model):
        return None
    for host in (
        model,
        getattr(model, "language_model", None),
        getattr(model, "_language_model", None),
    ):
        if host is not None and callable(getattr(host, "mtp_verify_rows", None)):
            return host
    return None


def _verify_rows_together(batch, batch_state, host, indices, replacements):
    rows = [
        (index, bg._make_row_batch(batch, index, state=batch_state.states[batch.uids[index]]))
        for index in indices
    ]
    states = [batch_state.states[batch.uids[index]] for index in indices]
    blocks = [mx.concatenate([state.next_main, state.drafts]) for state in states]
    caches = [row.prompt_cache for _, row in rows]
    widths = [int(block.shape[0]) for block in blocks]
    ragged = bg._ragged_verify(batch.model)
    if not host.mtp_verify_rows_ok(caches, widths if ragged else widths[0]):
        return False
    started = time.perf_counter()
    if ragged:
        logits, hidden, caches = host.mtp_verify_rows(blocks, caches)
    else:
        logits, hidden, caches = host.mtp_verify_rows(mx.stack(blocks), caches)
        logits = [logits[i : i + 1] for i in range(len(rows))]
        # A verify-only cluster rank gets no hidden: it never drafts.
        hidden = [None if hidden is None else hidden[i : i + 1] for i in range(len(rows))]
    greedy, stochastic = _resolve_together(batch, [row for _, row in rows], states, logits)
    verify_ms = (time.perf_counter() - started) * 1000 / len(rows)
    jobs = [] if bg._dspark_host(batch.model) is not None else None
    for i, ((index, row), state, cache) in enumerate(zip(rows, states, caches)):
        row.prompt_cache = cache
        bg._set_singleton_mrope_delta(row)
        bg._run_verify_cycle_chain(
            row,
            state,
            # A verify-only cluster rank gets no hidden: it never drafts.
            verify_result=(logits[i], hidden[i], None, None),
            verify_ms=verify_ms,
            draft_jobs=jobs,
            greedy_result=greedy[i],
            stochastic_result=stochastic[i],
        )
        replacements[index] = row.prompt_cache
        batch._token_context[index] = row._token_context[0]
    if jobs:
        # The requests of this forward get their share of the next one's draft rows.
        requests = len(batch.uids)
        room = bg._shared_verify_width(batch.model) - requests
        bg._dspark_draft_jobs(jobs, room=room * len(jobs) // requests)
    return True


def _resolve_together(batch, rows, states, logits):
    count = len(rows)
    greedy, stochastic = [None] * count, [None] * count
    if bg._cluster_mtp(batch.model) is not None or not bg._ragged_verify(batch.model):
        return greedy, stochastic
    packets, pending, drawn = [], [], set()
    for i, (row, state, logit) in enumerate(zip(rows, states, logits)):
        if bg._proc_list(row) is not None:
            continue
        k = int(state.drafts.shape[0])
        lp = bg._logprobs(logit[0])
        if bg._is_greedy(row):
            targets = bg._greedy_targets(lp)
            drafts = state.drafts.astype(mx.int32)
            accepted = (
                mx.cumprod((targets[:k] == drafts).astype(mx.int32)).sum().reshape(1)
                if k
                else mx.zeros((1,), mx.int32)
            )
            packet = mx.concatenate([accepted, targets, drafts])
        elif not k:
            packet = bg._resolve_sampler(row)(lp[:1]).reshape(1)
            drawn.add(i)
        else:
            sampler = bg._resolve_sampler(row)
            top_k = bg._sparse_top_k(sampler)
            if top_k:
                packet = mx.concatenate([
                    bg._stochastic_verify_tokens_sparse(
                        sampler, logit[0], state.drafts, state.draft_accept_lps, top_k, normalize=True
                    ),
                    mx.ones((1,), dtype=mx.int32),
                ])
            else:
                packet = bg._verify_stochastic(
                    sampler, lp, state.drafts, state.draft_accept_lps, rows=logit[0]
                )
            pending.append((i, sampler, lp))
        packets.append((i, packet.astype(mx.int32)))
    if not packets:
        return greedy, stochastic
    host = mx.concatenate([packet for _, packet in packets]).tolist()
    at, settled = 0, {i: (sampler, lp) for i, sampler, lp in pending}
    for i, packet in packets:
        values = host[at : at + int(packet.shape[0])]
        at += int(packet.shape[0])
        if i in drawn:
            stochastic[i] = values
        elif i in settled:
            sampler, lp = settled[i]
            stochastic[i] = bg._settled_verify(
                values, sampler, lp, states[i].drafts, states[i].draft_accept_lps
            )
        else:
            greedy[i] = values
    return greedy, stochastic


def _predraft_rows(drafter, rows, captured, host_arr, counts, anchors) -> bool:
    mx.async_eval(host_arr)
    items = [
        (row, state, bg._slice_captured(captured, index), counts[index], anchors[index])
        for index, (_, row, state) in enumerate(rows)
    ]
    return bool(drafter.predraft_batch(items))


def _copies_if_every_row_copies(drafter, jobs):
    copies = []
    for row, state, _, committed, _ in jobs:
        if (
            not getattr(drafter, "context_copy", False)
            or bg._wide_copy_rows(row.model) is None
        ):
            return []
        copied = bg._context_copy_drafts(
            row, state, committed.tolist(), block=drafter.depth
        )
        if not copied:
            return []
        copies.append(copied)
    return copies


def _settle_drafts(drafter, jobs, counts, predrafted, vocab):
    if not jobs:
        if predrafted:
            drafter.discard_predraft()
        return
    copies = _copies_if_every_row_copies(drafter, jobs)
    kept = [int(job[2][0].shape[1]) if job[2] else 0 for job in jobs]
    if predrafted and kept == counts and not copies:
        drafter.adopt_predraft_batch([job[1] for job in jobs], kept)
        return
    if predrafted:
        drafter.discard_predraft()
    if not copies:
        drafter.draft(jobs)
        return
    for (row, state, captured, _, _), copied in zip(jobs, copies):
        drafter.extend_context(state, captured)
        bg._draft_from_copy(row, state, copied, vocab)


def _write_unread_index_rows(caches) -> None:
    banks = [
        bank
        for layer in caches
        for bank in (
            getattr(layer, "_index_keys", None),
            getattr(layer, "_index_position_ids", None),
        )
        if bank is not None
    ]
    if banks:
        mx.async_eval(banks)


def _advance_packed(batch, batch_state, total) -> None:
    drafter = bg._drafter_for(batch.model)
    cache = batch.prompt_cache
    if _ragged_mixed_with_plain_kv(cache):
        _align_mixed_rows_if_needed(cache)
    states = [batch_state.states[uid] for uid in batch.uids]
    rows = [
        bg._make_row_batch(batch, index, prompt_cache=cache, state=state)
        for index, state in enumerate(states)
    ]
    bg._set_batched_mrope_deltas(batch, list(batch.uids))
    started = time.perf_counter()
    confidences = [state.draft_accept_lps.conf for state in states]
    most = total - 2 * (len(states) - 1) - 1
    for state in states:
        bg._clip_block_drafts(state, most)
    drafts = mx.stack([state.drafts for state in states])
    width = int(drafts.shape[1])
    layout = packed_rows.share_rows(
        mx.stack([confidence[:width] for confidence in confidences]), total
    )
    block = mx.concatenate([mx.stack([s.next_main for s in states]), drafts], axis=1)
    with packed_rows.window(layout):
        logits, hidden, gdn, captured = bg._call_backbone_captured(
            batch.model,
            block,
            cache,
            n_confirmed=1,
            capture_layer_ids=bg._drafter_capture_ids(batch.model),
        )
    greedy = bool(bg._is_greedy(rows[0]))
    packet, anchors = bg._packed_packet(
        None if greedy else [bg._resolve_sampler(row) for row in rows],
        logits,
        layout,
        drafts,
        [state.draft_accept_lps for state in states],
    )
    mx.async_eval(packet)
    predrafted = drafter.predraft_batch(
        [
            (row, state, None, packet[i, :1] + 1, anchors[i])
            for i, (row, state) in enumerate(zip(rows, states))
        ],
        packed=(mx.concatenate(captured, axis=-1), layout),
    )
    _write_unread_index_rows(cache)
    lines = packet.tolist()
    verify_ms = (time.perf_counter() - started) * 1000 / len(rows)
    batch_state.shared_rows = [
        (line[1] - 1, conf) for line, conf in zip(lines, confidences)
    ]
    jobs, finishes, kept, first = [], [], [], 0
    for index, (row, state, line) in enumerate(zip(rows, states, lines)):
        accepted, count = line[:2]
        ids, nexts = line[2 : 2 + width], line[2 + width :]
        drafted = count - 1
        bg._clip_block_drafts(state, drafted)
        own = slice(first, first + count)
        first += count
        settled = [accepted, *ids[:drafted], *nexts[:count]]
        if greedy:
            settled = [accepted, *nexts[:count], *ids[:drafted]]
        bg._set_singleton_mrope_delta(row)
        accepted, finish = bg._run_verify_cycle_chain(
            row,
            state,
            verify_result=(
                logits[:, own],
                hidden[:, own],
                None,
                [layer[:, own] for layer in captured],
            ),
            commit_cache=lambda _, i=index, s=state: (
                [layer.extract(i) for layer in cache]
                if s.boundary_emit_pending
                else cache
            ),
            verify_ms=verify_ms,
            defer_commit=True,
            draft_jobs=jobs,
            greedy_result=settled if greedy else None,
            stochastic_result=None if greedy else settled,
        )
        kept.append(accepted + 1)
        finishes.append(finish)
    started = time.perf_counter()
    if gdn:
        accepted = [count - 1 for count in kept]
        with _ragged_trim_rows(cache, accepted, width):
            batch.model.rollback_speculative_cache(cache, gdn, accepted, width + 1)
        if _ragged_mixed_with_plain_kv(cache):
            _align_mixed_rows_if_needed(cache)
    else:
        for layer in cache:
            layer.commit_rows(kept)
    commit_ms = (time.perf_counter() - started) * 1000 / len(rows)
    replacements = {}
    for index, (row, finish) in enumerate(zip(rows, finishes)):
        finish(commit_ms)
        if row.prompt_cache is not cache:
            replacements[index] = row.prompt_cache
            batch._token_context[index] = row._token_context[0]
    counts = [line[0] + 1 for line in lines]
    _settle_drafts(drafter, jobs, counts, predrafted, logits.shape[-1])
    bg._clear_rollback(cache)
    bg._replace_cache_rows(batch, replacements)


def _advance_group(batch, depth, rows, replacements, *, cache=None):
    batch_state = getattr(batch, "_omlx_mtp_batch_state", None)
    drafter = bg._drafter_for(batch.model)
    use_head_batch = (
        drafter is None
        and cache is not None
        and batched_head.eligible(batch, rows)
        and not all(bg._context_copy_drafts(row, state, []) for _, row, state in rows)
    )
    if not use_head_batch:
        batched_head.flush(batch_state)
    # A block drafter drafts every row after the shared commit, like the
    # batched head, so its jobs are collected the same way.
    draft_jobs = [] if use_head_batch or drafter is not None else None
    if len(rows) == 1:
        index, row, state = rows[0]
        bg._set_singleton_mrope_delta(row)
        bg._run_verify_cycle_chain(row, state)
        replacements[index] = row.prompt_cache
        batch._token_context[index] = row._token_context[0]
        return

    whole_batch = cache is not None
    if cache is None:
        cache = bg._merge_row_caches([row.prompt_cache for _, row, _ in rows])
    if whole_batch and _ragged_mixed_with_plain_kv(cache):
        # A filter, extend or outside read may have realigned the plain layer.
        _align_mixed_rows_if_needed(cache)
    uids = [state.uid for _, _, state in rows]
    bg._set_batched_mrope_deltas(batch, uids)
    inputs = mx.stack(
        [mx.concatenate([state.next_main, state.drafts]) for _, _, state in rows]
    )
    logger.debug("Lightning MTP shared verify: rows=%d depth=%d", len(rows), depth)
    started = time.perf_counter()
    logits, hidden, gdn, captured = bg._call_backbone_captured(
        batch.model,
        inputs,
        cache,
        n_confirmed=1,
        capture_layer_ids=bg._drafter_capture_ids(batch.model),
    )
    greedy_results = None
    stochastic_results = None
    batch_predrafted = False
    can_batch_predraft = (
        drafter is not None
        and captured is not None
        and callable(getattr(drafter, "predraft_batch", None))
        and (
            not getattr(drafter, "context_copy", False)
            or not any(
                state.copy_drafts or 0 < bg._tokens_to_commit_boundary(row) <= depth + 1
                for _, row, state in rows
            )
        )
    )
    raw_logits = depth > 0 and all(
        bg._live_processors(bg._proc_list(row), depth + 1) is None for _, row, _ in rows
    )
    if raw_logits and all(bg._is_greedy(row) for _, row, _ in rows):
        # Resolve all acceptance counts and token IDs in one host transfer.
        targets = bg._greedy_targets(bg._logprobs(logits))
        drafts = inputs[:, 1:].astype(mx.int32)
        matches = (targets[:, :-1] == drafts).astype(mx.int32)
        accepted = mx.cumprod(matches, axis=1).sum(axis=1, keepdims=True)
        host_arr = mx.concatenate([accepted, targets, drafts], axis=1)
        if can_batch_predraft:
            batch_predrafted = _predraft_rows(
                drafter,
                rows,
                captured,
                host_arr,
                accepted + 1,
                mx.take_along_axis(targets, accepted, axis=1),
            )
        greedy_results = host_arr.tolist()
    elif raw_logits and not any(bg._is_greedy(row) for _, row, _ in rows):
        samplers = [bg._resolve_sampler(row) for _, row, _ in rows]
        drafts = inputs[:, 1:]
        draft_qs = [state.draft_accept_lps for _, _, state in rows]
        host_arr, lp_all = bg._verify_stochastic_batch(
            samplers, logits, drafts, draft_qs
        )
        if can_batch_predraft:
            m_arr = host_arr[:, :1]
            anchors = mx.where(
                m_arr < depth,
                mx.take_along_axis(
                    host_arr[:, depth + 1 : 2 * depth + 1],
                    mx.minimum(m_arr, depth - 1),
                    axis=1,
                ),
                host_arr[:, 2 * depth + 1 : 2 * depth + 2],
            )
            batch_predrafted = _predraft_rows(
                drafter, rows, captured, host_arr, m_arr + 1, anchors
            )
        stochastic_results = host_arr.tolist()
        if batch_predrafted and not all(host[-1] for host in stochastic_results):
            drafter.discard_predraft()
            batch_predrafted = False
        stochastic_results = [
            host[:-1]
            if host[-1]
            else bg._settled_verify(
                host,
                samplers[index],
                bg._logprobs(logits[index]) if lp_all is None else lp_all[index],
                state.drafts,
                state.draft_accept_lps,
            )
            for index, (host, (_, _, state)) in enumerate(zip(stochastic_results, rows))
        ]
    else:
        mx.eval(logits, hidden)
    verify_ms = (time.perf_counter() - started) * 1000 / len(rows)
    vector_rollback = isinstance(gdn, SpeculativeCacheTransaction) or (
        whole_batch
        and gdn is not None
        and all(_supports_batch_rollback(layer) for layer in cache)
        and any(
            getattr(host, "_omlx_mtp_batch_rollback", False)
            for host in (batch.model, getattr(batch.model, "_language_model", None))
            if host is not None
        )
    )
    deferred = []
    committed = {depth: cache}

    def commit(accepted, row_index):
        if accepted not in committed:
            view = copy.deepcopy(cache)
            if not bg._chain_rollback(batch.model, view, accepted, depth, gdn):
                raise bg._MtpStepFallback("batched cache rejects scalar rollback")
            committed[accepted] = view
        result = [layer.extract(row_index) for layer in committed[accepted]]
        bg._clear_rollback(result)
        return result

    for row_index, (index, row, state) in enumerate(rows):
        # Cache capability clamps inspect the actual verify undo state.
        # commit() replaces this shared view before the request's head runs.
        row.prompt_cache = cache
        bg._set_singleton_mrope_delta(row)
        result = bg._run_verify_cycle_chain(
            row,
            state,
            verify_result=(
                logits[row_index : row_index + 1],
                hidden[row_index : row_index + 1],
                None,
                bg._slice_captured(captured, row_index),
            ),
            commit_cache=(
                (
                    lambda accepted, i=row_index, s=state: (
                        cache
                        if whole_batch and not s.boundary_emit_pending
                        else [c.extract(i) for c in cache]
                    )
                )
                if vector_rollback
                else (lambda accepted, i=row_index: commit(accepted, i))
            ),
            verify_ms=verify_ms,
            defer_commit=vector_rollback,
            draft_jobs=draft_jobs,
            greedy_result=None if greedy_results is None else greedy_results[row_index],
            stochastic_result=(
                None if stochastic_results is None else stochastic_results[row_index]
            ),
        )
        if vector_rollback:
            deferred.append(result)
            continue
        replacements[index] = row.prompt_cache
        batch._token_context[index] = row._token_context[0]
    if vector_rollback:
        # The model updates KV padding and selects each row's GDN state in
        # place. No extraction or merge is needed for the next target call.
        started = time.perf_counter()
        accepted_rows = [accepted for accepted, _ in deferred]
        with _ragged_trim_rows(cache, accepted_rows, depth):
            batch.model.rollback_speculative_cache(cache, gdn, accepted_rows, depth + 1)
        if _ragged_mixed_with_plain_kv(cache):
            _align_mixed_rows_if_needed(cache)
        commit_ms = (time.perf_counter() - started) * 1000 / len(rows)
        for (index, row, _), (_, finish) in zip(rows, deferred):
            bg._set_singleton_mrope_delta(row)
            finish(commit_ms)
            # Boundary forwards advance private row caches that must be merged back.
            if not whole_batch or row.prompt_cache is not cache:
                replacements[index] = row.prompt_cache
                batch._token_context[index] = row._token_context[0]
        if whole_batch:
            batch.prompt_cache = cache
    if draft_jobs and drafter is None:
        batched_head.draft(batch, draft_jobs)
    elif drafter is not None:
        results = greedy_results if greedy_results is not None else stochastic_results
        counts = None
        if batch_predrafted and len(draft_jobs) == len(uids):
            counts = [int(result[0]) + 1 for result in results]
        _settle_drafts(drafter, draft_jobs, counts, batch_predrafted, logits.shape[-1])
    bg._clear_rollback(cache)
    return vector_rollback and whole_batch and not replacements
