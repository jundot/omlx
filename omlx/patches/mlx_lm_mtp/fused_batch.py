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

from . import batch_generator as bg
from . import batched_head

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


def _ragged_mixed_with_plain_kv(caches):
    """Whether ragged-trim caches sit next to a plain batch KV cache.

    The model builds one mask for all attention layers, so both kinds must end
    each row at the same column (``turboquant_skip_last`` makes every batch mixed).
    """
    leaves = _cache_leaves(caches)
    ragged = any(getattr(type(c), "_omlx_ragged_trim", False) for c in leaves)
    plain_kv = any(
        type(c) is BatchKVCache
        or (vlm_cache is not None and type(c) is vlm_cache.BatchKVCache)
        for c in leaves
    )
    return ragged and plain_kv


def _mixed_row_ends(leaf):
    """Each row's written end in one attention layer of a mixed batch, or None.

    A plain layer with a deferred tail ends row ``r`` at ``_idx - tail[r]``.
    """
    if getattr(type(leaf), "_omlx_ragged_trim", False):
        return tuple(leaf._ends())
    if type(leaf) is BatchKVCache or (
        vlm_cache is not None and type(leaf) is vlm_cache.BatchKVCache
    ):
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
    leaves = [
        entry
        for entry in _cache_leaves(cache)
        if getattr(type(entry), "_omlx_ragged_trim", False)
        and not getattr(entry, "is_speculating", False)
    ]
    drops = [max(0, int(depth) - int(a)) for a in accepted]
    for entry in leaves:
        entry.trim_rows(drops)
        entry.is_speculating = True
    try:
        yield
    finally:
        for entry in leaves:
            entry.__dict__.pop("is_speculating", None)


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


def advance(batch, batch_state):
    """Advance empty row queues, sharing equal-depth target verification.

    Models with vector rollback keep the complete target cache in place.
    Other models use a private view per distinct accepted length and their
    existing scalar rollback contract, including QSA caches.
    Sampling, processors and head caches always belong to an individual UID.
    """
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
    """Chunks of requests whose blocks fit a shared verify forward of `limit` rows.

    Blocks that were not shared out together (a request that verified alone last cycle
    drafted without the others) can exceed the forward. The widest blocks then give up
    their last drafts until all fit: a block's prefix is a complete proposal, and a
    request left to verify alone would draft alone again and stay apart. More requests
    than rows split into forwards of `limit // 2` requests.
    """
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
    """One verify forward for the requests at `indices`, then each request's own
    acceptance, rollback and next draft. False leaves them to the per-request path.

    A host with ``mtp_verify_rows_ragged`` takes one block per request, of any width, and
    returns each request's logits and hidden; any other host takes blocks of one width
    stacked, as ``advance`` grouped them."""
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
    """Acceptance of requests verified in one forward, read back in one host transfer.

    Returns each request's ``greedy_result`` and ``stochastic_result`` for
    ``_run_verify_cycle_chain`` (None where the request resolves its own: stateful
    processors, a sampling request without drafts, cluster ranks). The blocks may
    differ in width, so the packets travel as one flat array.
    """
    count = len(rows)
    greedy, stochastic = [None] * count, [None] * count
    if bg._cluster_mtp(batch.model) is not None:
        return greedy, stochastic
    packets, pending = [], []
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
        elif k:
            sampler = bg._resolve_sampler(row)
            packet = bg._verify_stochastic(sampler, lp, state.drafts, state.draft_accept_lps)
            pending.append((i, sampler, lp))
        else:
            continue
        packets.append((i, packet.astype(mx.int32)))
    if not packets:
        return greedy, stochastic
    host = mx.concatenate([packet for _, packet in packets]).tolist()
    at, settled = 0, dict((i, (sampler, lp)) for i, sampler, lp in pending)
    for i, packet in packets:
        values = host[at : at + int(packet.shape[0])]
        at += int(packet.shape[0])
        if i in settled:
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


def _advance_group(batch, depth, rows, replacements, *, cache=None):
    batch_state = getattr(batch, "_omlx_mtp_batch_state", None)
    drafter = bg._drafter_for(batch.model)
    use_head_batch = (
        drafter is None and cache is not None and batched_head.eligible(batch, rows)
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
        and not getattr(drafter, "context_copy", False)
    )
    if depth > 0 and all(
        bg._is_greedy(row) and bg._proc_list(row) is None for _, row, _ in rows
    ):
        # Resolve all acceptance counts and token IDs in one host transfer.
        # Stateful processors and stochastic samplers retain their row path.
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
    elif depth > 0 and all(
        not bg._is_greedy(row) and bg._proc_list(row) is None for _, row, _ in rows
    ):
        samplers = [bg._resolve_sampler(row) for _, row, _ in rows]
        lps = [bg._logprobs(logits[index]) for index in range(len(rows))]
        host_arr = mx.stack(
            [
                bg._verify_stochastic(
                    samplers[index],
                    lps[index],
                    state.drafts,
                    state.draft_accept_lps,
                    allow_nucleus=not can_batch_predraft,
                )
                for index, (_, _, state) in enumerate(rows)
            ]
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
        stochastic_results = [
            bg._settled_verify(
                host, samplers[index], lps[index], state.drafts, state.draft_accept_lps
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
    if draft_jobs is not None:
        if drafter is not None:
            results = greedy_results if greedy_results is not None else stochastic_results
            counts = [int(job[2][0].shape[1]) if job[2] else 0 for job in draft_jobs]
            if (
                batch_predrafted
                and [job[1].uid for job in draft_jobs] == uids
                and counts == [int(result[0]) + 1 for result in results]
            ):
                drafter.adopt_predraft_batch([job[1] for job in draft_jobs], counts)
            else:
                if batch_predrafted:
                    drafter.discard_predraft()
                drafter.draft(draft_jobs)
        else:
            batched_head.draft(batch, draft_jobs)
    elif batch_predrafted and drafter is not None:
        drafter.discard_predraft()
    bg._clear_rollback(cache)
    return vector_rollback and whole_batch and not replacements
