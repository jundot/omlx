# SPDX-License-Identifier: MIT
"""DSpark integration with oMLX's shared speculative acceptance loop."""

from contextlib import nullcontext

import mlx.core as mx
import numpy as np
from mlx_lm.generate import wired_limit

from omlx.prefill.packed import packed_batch_of

from . import decode_fused, growth
from .a8 import a16_only
from .decode_nax import nax_enabled
from .draft_sampling import sample_block, settle_block
from .head import head_logits

# Logistic fits of P(accept | prior accepted) from draft log-prob (greedy / sampled).
_DRAFT_KEEP_FIT = (0.5819, 1.1944, -0.6339)
_DRAFT_KEEP_FIT_SAMPLED = (0.4166, 0.2465, -0.5113)
_DRAFT_KEEP_MIN = 0.45


class AcceptanceDepthController:
    """Choose verification shapes from token acceptance, never wall-clock time.

    V4.1's quantized backbone can round differently at different row counts.
    Timing-based scheduling would therefore let system load change greedy text.
    A rejection retains one lookahead beyond the accepted prefix; fully accepted
    blocks grow by one until the configured depth is reached.
    """

    def __init__(self, depth):
        self.max_depth = max(1, int(depth))
        self.cur = self.max_depth
        self._warmup = False
        self.exit_streak = 0
        self.t = {}

    def observe(self, used, accepted, cycle_ms, time_sample=True):
        accepted = max(0, min(int(accepted), int(used)))
        self.cur = min(self.max_depth, accepted + 1)

    def should_exit(self):
        # Timing-based handoff would also change the subsequent numeric path.
        return False


_DRAFT_CUT, _TENSOR_UNIT_DRAFT_CUT = 0.6, 0.3
_WIDE_COPY_ROWS = 512


class ConfidenceCut:
    """Clips a block where its drafts stop being likely to all be accepted.

    The host reads the block's confidences and keeps drafts while their
    running product stays at or above ``threshold``. The rule reads no clock,
    so the same confidences always give the same depth: a target whose rows
    can round differently at different row counts keeps its greedy text under
    any system load.
    """

    reads = True
    sizes_next = False

    def __init__(self, threshold: float, max_depth: int):
        self.threshold = float(threshold)
        self.max_depth = max(1, int(max_depth))

    def begin(self, earlier, drafts: int | None = None) -> None:
        """Start a cycle whose block ``choose`` clips."""

    def choose(self, conf) -> int:
        """Verify depth for the block whose confidences ``conf`` the host read."""
        reach, depth = 1.0, 0
        for share in conf[: self.max_depth]:
            reach *= float(share)
            if reach < self.threshold:
                break
            depth += 1
        return max(1, depth)

    def note(self, verified: int, accepted: int) -> None:
        """The cycle verified ``verified`` drafts and accepted ``accepted``."""

    def interrupt(self) -> None:
        """A cycle ran whose block was not clipped."""


class DSparkMixin:
    _omlx_mtp_multi_request = True
    _omlx_mtp_wide_after_one_window = True

    def _omlx_prefill(self, input_ids, cache=None, next_prefill_tokens=0, **kwargs):
        """Scheduler cache-only entry; normal forward retains full logits."""
        return self(
            input_ids,
            cache=cache,
            _ced_prefill=True,
            next_prefill_tokens=next_prefill_tokens,
            **kwargs,
        )

    @property
    def args(self):
        return self._config

    def configure_mtp(self, enabled, depth=5, *, verify_only=False):
        """Arm DSpark decoding.

        ``verify_only`` is a cluster rank without the draft head: it runs the
        verify forwards and rollbacks rank zero chose, but never captures
        target taps or drafts.
        """
        if enabled and not verify_only and not self._config.preserve_mtp:
            raise ValueError("DSpark decoding requires preserved MTP weights")
        self._omlx_mtp_verify_only = bool(enabled and verify_only)
        self._omlx_mtp_decode_enabled = bool(enabled)
        self._omlx_dspark_decode_enabled = bool(enabled)
        self._omlx_mtp_chain = True
        self._omlx_mtp_head_clone = False
        self._omlx_mtp_rowwise_unsupported = True
        self._omlx_mtp_independent_verify = True
        self._omlx_mtp_depth = max(1, min(depth, self._config.dspark_block_size))
        # One-token decode then runs the kernels of verify blocks (decode_fused), so a
        # verified draft gets the logits that decoding it alone gives.
        for layer in getattr(self, "layers", ()):
            # A pipeline stage holds None in place of other ranks' layers.
            if layer is not None:
                object.__setattr__(layer, "_omlx_verify_exact", bool(enabled))

    def make_mtp_depth_controller(self, depth):
        return AcceptanceDepthController(depth)

    def make_mtp_depth_sizer(self, gen_batch, depth):
        """Clip of a lone request's full draft block by the confidences of its drafts."""
        return ConfidenceCut(_TENSOR_UNIT_DRAFT_CUT if nax_enabled() else _DRAFT_CUT, depth)

    def make_mtp_cache(self):
        return self.make_dspark_cache()

    def dspark_append_context(self, main_hidden, cache, *, start_offset=None):
        first = self.mtp[0]
        projected = first.main_norm(first.main_proj(main_hidden))
        for stage, item in zip(self.mtp, cache):
            stage.attn.append_context(projected, item, start_offset=start_offset)

    def dspark_forward(self, main_hidden, anchor_ids, cache=None, *, draft_length=None):
        from .dspark import proposal_forward

        cache = self.make_mtp_cache() if cache is None else cache
        self.dspark_append_context(main_hidden, cache)
        logits, states = proposal_forward(self, anchor_ids, cache, draft_length)
        confidence = self.mtp[-1].confidence_head.split(states[0])
        object.__setattr__(self, "_dspark_confidence", confidence)
        return logits, states

    def dspark_prepare_block(self, cache, hidden, row, anchor, num_drafts, depth, draft_cache):
        if hidden is None or hidden.shape[:2] != (1, num_drafts + 1):
            return None

        def build():
            queued = self.mtp[0].queue_block(self, hidden, row, anchor, draft_cache, depth)
            if queued is None:
                return None
            logits, confidence, rows = queued
            object.__setattr__(self, "_dspark_context_rows", rows)
            object.__setattr__(self, "_dspark_confidence", confidence)
            return logits

        return build

    def dspark_commit_block(self, draft_cache, count):
        """Append the ``count`` committed rows of the block dspark_prepare_block built."""
        for item, rows in zip(draft_cache, self._dspark_context_rows, strict=True):
            item.append(rows[:, None, :count])

    def dspark_expect(self, cache, token, drafts):
        """Start what the next verify of ``token`` and a prefix of ``drafts`` needs whatever
        its length: the first layer over all of them, and the n-gram rows of ``token``."""
        self._start_first_layer(cache[0].extract(0), token, drafts)
        self._start_ngrams(cache, [[token]], tables=1)

    def _start_ngrams(self, cache, ids, tables=None):
        prefetch, stage = getattr(self, "_engram_prefetch", None), self._stage()
        if prefetch is None or self._next_engram(stage, -1) is None:
            return
        hashes, _ = self._hasher(ids, cache[0][6])
        self._start_engram(stage, hashes, tables=tables)

    def _start_first_layer(self, item, token, drafts):
        held = item[1]
        if (
            not nax_enabled()
            or held is None
            or drafts.size >= decode_fused.MAX_BATCH
            or self._config.compress_ratios[0]
            or not self._stages_decode_fused()
        ):
            return
        ids = mx.concatenate([mx.array([token], drafts.dtype), drafts])
        started = held, token, drafts, *self._first_layer_rows(ids, item, item.size())
        object.__setattr__(self, "_first_layer", started)

    def _first_layer_rows(self, ids, item, start):
        item._mtp_verify_state = state = {}
        streams = self._streams(ids[None])
        h, pre = self.layers[0](*streams, item, {"_verify_rows": True}, start, None)
        mx.async_eval(h, pre)
        return h, pre, state["window"]

    def _take_first_layer(self, ids, item):
        started = getattr(self, "_first_layer", None)
        object.__setattr__(self, "_first_layer", None)
        if started is None:
            return None
        held, token, drafts, h, pre, window = started
        rows, done = len(ids), h.shape[1]
        begun = [token, *drafts.tolist()][:rows]
        if held is not item[1] or ids[:done].tolist() != begun:
            return None
        state = item._mtp_verify_state
        if rows > done:
            item[1] = window[:, -self._config.window_size :]
            rest = mx.array(ids[done:], mx.int32)
            more = self._first_layer_rows(rest, item, item.size() + done)
            window = mx.concatenate([window, more[2][:, done - rows :]], axis=1)
            h, pre = (mx.concatenate(pair, axis=1) for pair in ((h, more[0]), (pre, more[1])))
        end = window.shape[1] - h.shape[1] + rows
        state["window"], item._mtp_verify_state = window[:, :end], state
        item[1] = window[:, max(0, end - self._config.window_size) : end]
        return h[:, :rows], pre[:, :rows]

    def dspark_hidden_rows(self, main_hiddens, anchor_ids, caches, *, draft_length=None):
        """The hidden dspark_forward returns, for several requests in one pass over the
        stages: [B, L, D]. Each request appends its own committed rows to its own context
        rings, which may differ in length."""
        from .dspark import proposal_hidden

        first = self.mtp[0]
        projected = first.main_norm(first.main_proj(mx.concatenate(main_hiddens, axis=1)))
        parts, at = [], 0
        for hidden in main_hiddens:
            parts.append(projected[:, at : at + hidden.shape[1]])
            at += hidden.shape[1]
        by_stage = [[cache[s] for cache in caches] for s in range(len(self.mtp))]
        for stage, items in zip(self.mtp, by_stage):
            stage.attn.append_context_rows(parts, items)
        return proposal_hidden(self, mx.concatenate(anchor_ids, axis=0), by_stage, draft_length)

    def dspark_draft_keep(self, logprobs, room, sampled=False):
        """Leading draft count per block worth a verify row, given draft log-probs and the ``room`` the blocks share."""
        lp = mx.minimum(logprobs, -1e-6)
        tail = mx.log1p(-mx.exp(lp))

        def accepted(fit):
            return mx.sigmoid(fit[0] + fit[1] * lp + fit[2] * tail)

        flag = mx.array(sampled)
        if flag.ndim:
            flag = flag[..., None]
        accept = mx.where(flag, accepted(_DRAFT_KEEP_FIT_SAMPLED), accepted(_DRAFT_KEEP_FIT))
        survive = mx.cumprod(accept, axis=-1)
        worth = survive >= _DRAFT_KEEP_MIN
        order = mx.argsort(-mx.where(worth, survive, 0.0).reshape(-1))
        rank = mx.zeros(order.shape, mx.int32)
        rank[order] = mx.arange(order.size, dtype=mx.int32)
        kept = worth & (rank.reshape(survive.shape) < int(room))
        # Invariant: cumprod enforces prefix-only keeps on equal survival ties.
        return mx.cumprod(kept.astype(mx.int32), axis=-1).sum(axis=-1)

    def dspark_logits(self, hidden):
        """The DSpark vocabulary head of dspark_hidden_rows outputs (any number of rows)."""
        return head_logits(self.head, self.mtp[-1].norm(hidden), draft=True)

    def dspark_markov(self, token_ids):
        return self.mtp[-1].markov_head(token_ids)

    def dspark_sample_block(self, logits, anchor, temperature, top_p, cut):
        """Drafts of the block dspark_prepare_block or dspark_forward last built (see
        sample_block), or None off the tensor units."""
        if not nax_enabled():
            return None
        markov = self.mtp[-1].markov_head
        return sample_block(
            markov, *self._dspark_confidence, logits[0], anchor, temperature, top_p, cut
        )

    def dspark_settle_block(self, logits, drafts, densities, temperature, top_p):
        """The packet of a sampled verify (see settle_block), or None off the tensor units."""
        if not nax_enabled():
            return None
        return settle_block(logits, drafts, densities, temperature, top_p)

    def mtp_forward(
        self, hidden, input_ids, cache=None, return_hidden=False, logits_keep=0
    ):
        logits, states = self.dspark_forward(hidden, input_ids, cache)
        if logits_keep:
            logits, states = logits[:, -logits_keep:], states[:, -logits_keep:]
        return (logits, states) if return_hidden else logits

    def mtp_take_primed(self, cache, main_token, cache_offset=None):
        from ..mlx_lm_mtp.deepseek_v4_dspark import take_primed

        return take_primed(self, cache, main_token, target_offset=cache_offset)

    def compile_step_kernels(self):
        """Run a decode or verify step and a draft of every row count once.

        Metal compiles a kernel when it is first launched, which would otherwise
        stop the first request that reaches it.
        """
        most = self.mtp_shared_verify_rows()
        if not most:
            return
        with wired_limit(self):
            self._run_every_step(most, self._omlx_dspark_decode_enabled)
        mx.clear_cache()

    def _run_every_step(self, most, drafts):
        c = self._config
        whole_index = c.index_topk * max(c.compress_ratios)
        for length in (1, 2, 3, 4, 7, 8, max(whole_index, c.window_size, most)):
            cache, ids = self.make_cache(), mx.zeros((1, length), mx.int32)
            for chunk in (ids, ids[:, :2]):
                self._omlx_prefill(chunk, cache=cache)
                mx.eval([item.state for item in cache])
            step = self(ids[:, :1], cache=cache, return_hidden=drafts)
            mx.eval(step)
            if drafts:
                rings, _ = self.mtp_take_primed(cache, None)
                for width in range(1, c.dspark_block_size + 1):
                    mx.eval(self.dspark_forward(step[1], ids[:, :1], rings, draft_length=width))
        for rows in range(1, most + 1):
            if not drafts:
                merged = [type(item).merge([item] * rows) for item in cache]
                mx.eval(self(ids[:, :rows].T, cache=merged))
                continue
            logits, hidden = self(ids[:, :rows], cache=cache, return_hidden=True, n_confirmed=1)
            block = self.dspark_hidden_rows([hidden[:, :1]] * rows, [ids[:, :1]] * rows, [rings] * rows, draft_length=1)
            mx.eval(logits, self.dspark_logits(block), self.dspark_markov(ids[0, :rows]))
            self.mtp_partial_rollback(cache, 0, rows - 1)
            if rows > 1 and not nax_enabled():
                mx.eval(self.mtp_verify_rows(ids[:, :rows].T, [cache] * rows)[0])
        if drafts:
            depth, token = self._omlx_mtp_depth, ids[0, :1]
            block = self.dspark_prepare_block(None, hidden, token, token, rows - 1, depth, rings)()
            if block is None:
                block, _ = self.dspark_forward(hidden[:, :1], ids[:, :1], rings, draft_length=depth)
            for top_p in (1.0, 0.95):
                mx.eval(
                    self.dspark_sample_block(block, token, 1.0, top_p, 0.0),
                    self.dspark_settle_block(logits[0, :2], token, [logits[0, 0]], 1.0, top_p),
                )
            mx.eval(block)
            wide = self._omlx_mtp_wide_copy_rows
            for rows in (most + 1, 4 * most, wide) if wide else ():
                mx.eval(self(mx.zeros((1, rows), mx.int32), cache=cache, return_hidden=True, n_confirmed=1))

    def mtp_batch_activation_ok(self, cache, rows):
        return self._batched_decode_ok((rows, 1), cache, cache[0].make_mask(1), None, True, {})

    mtp_verify_rows_ragged = True

    def mtp_shared_verify_rows(self):
        """Rows one mtp_verify_rows forward holds, or 0 when requests cannot verify together
        (layers off the fused kernels, tensor ranks). Pipeline ranks vote on the first call,
        which every rank's batch generator makes at the same step."""
        if self._stage()[0][1]._tensor_group is not None:
            return 0
        return decode_fused.MAX_BATCH if self._stages_decode_fused() else 0

    @property
    def _omlx_mtp_copies_follow_block(self):
        return nax_enabled()

    @property
    def _omlx_mtp_max_verify_rows(self):
        # Invariant: read between forwards, where pipeline ranks cannot vote on stages.
        if self.pipeline_size > 1:
            return None
        return decode_fused.MAX_BATCH if self._stages_decode_fused() else None

    @property
    def _omlx_mtp_wide_copy_rows(self):
        return _WIDE_COPY_ROWS if self._omlx_mtp_max_verify_rows else None

    def mtp_cluster_batch_ok(self):
        """Whether cluster ranks may run batched Lightning MTP: pipeline ranks verify the
        requests' blocks together (mtp_verify_rows); tensor ranks do not."""
        return self._stage()[0][1]._tensor_group is None

    def mtp_verify_rows_ok(self, row_caches, widths):
        """Whether mtp_verify_rows can verify these requests' blocks of widths[r] tokens."""
        if len(row_caches) < 2:
            return False
        merged = [type(row_caches[0][i]).merge([rc[i] for rc in row_caches]) for i in range(len(row_caches[0]))]
        widest = max(widths)
        ids = mx.zeros((len(row_caches), widest), mx.int32)
        return self._batched_verify_ok(
            ids, merged, merged[0].make_mask(widest), None, {"verify_counts": list(widths)}
        )

    def mtp_verify_rows(self, blocks, row_caches):
        """Verify B requests' MTP blocks in one forward.

        blocks[r] holds request r's tokens (its confirmed token, then its drafts); the
        blocks may differ in length. row_caches holds each request's cache. Returns, per
        request, logits [1, R_r, V], the DSpark target hidden [1, R_r, taps * dim] and the
        advanced cache: each request's cache and rollback record are those of its own
        verify forward, so mtp_partial_rollback then runs on each request alone.
        """
        counts = [int(block.shape[0]) for block in blocks]
        widest = max(counts)
        inputs = mx.stack([mx.pad(block, (0, widest - n)) for block, n in zip(blocks, counts)])
        merged = [type(row_caches[0][i]).merge([rc[i] for rc in row_caches]) for i in range(len(row_caches[0]))]
        logits, hidden = self(
            inputs, cache=merged, return_hidden=True, n_confirmed=1, verify_counts=counts
        )
        stashes = merged[0]._mtp_row_stashes
        merged[0]._mtp_row_stashes = None
        out = []
        for r, stash in enumerate(stashes):
            rc = [item.extract(r) for item in merged]
            rc[0]._mtp_draft_stash = stash
            out.append(rc)

        def per_request(rows):
            if rows is None:
                return [None] * len(counts)
            parts, at = [], 0
            for n in counts:
                parts.append(rows[at : at + n].swapaxes(0, 1))
                at += n
            return parts

        return per_request(logits), per_request(hidden), out

    def mtp_partial_rollback(self, cache, accepted, num_drafts):
        if not 0 <= accepted <= num_drafts:
            return False
        stash = getattr(cache[0], "_mtp_draft_stash", None)
        if stash is None:
            return accepted == num_drafts
        inputs, snapshots, before, verify_states = stash
        if inputs.shape[1] != num_drafts + 1:
            return False
        if any(item.size() != before + inputs.shape[1] for item in cache):
            return False
        cache[0]._mtp_draft_stash = None
        if accepted == num_drafts:
            return True
        # Commit the already-computed causal prefix, including projections that
        # became an incomplete compression group after rejecting later tokens.
        count = accepted + 1
        end = before + count
        history = None
        if self._hasher is not None:
            _, history = self._hasher(np.asarray(inputs)[:, :count], snapshots[0][0][6])
        for i, (item, snapshot, state) in enumerate(
            zip(cache, snapshots, verify_states)
        ):
            _, padding, lengths = snapshot
            window_end = min(before, self._config.window_size) + count
            item[1] = state["window"][
                :, max(0, window_end - self._config.window_size) : window_end
            ]
            ratio = item.compress_ratio
            if ratio:
                growth.truncate(item, 2, end // ratio)
                growth.truncate(item, 3, end // ratio)
                if ratio > 1:
                    kv, gate = state["compressor"]
                    projected_end = before % ratio + count
                    cutoff = projected_end // ratio * ratio
                    item[4] = kv[:, cutoff:projected_end]
                    item[5] = gate[:, cutoff:projected_end]
            item[0] = mx.array([end], mx.int32)
            if i == 0 and history is not None:
                item[6] = mx.array(history, mx.int64)
            item.left_padding, item.lengths = padding, lengths
            item.advance(count)
        mx.async_eval([item.state for item in cache])
        return True

    def __call__(
        self, input_ids, cache=None, inputs_embeds=None, token_types=None, **kwargs
    ):
        from ..mlx_lm_mtp import prompt_priming
        from ..mlx_lm_mtp.deepseek_v4_dspark import capture_prompt

        cache = self.make_cache() if cache is None else cache
        packed_batch = packed_batch_of(cache)
        return_hidden = bool(kwargs.pop("return_hidden", False))
        target_verify = kwargs.pop("target_verify", False)
        n_confirmed = kwargs.pop("n_confirmed", 0)
        verify = bool(target_verify or n_confirmed)
        verify_only = getattr(self, "_omlx_mtp_verify_only", False)
        active = getattr(self, "_omlx_dspark_decode_enabled", False) and not verify_only
        capture_dspark = kwargs.pop("return_dspark_hidden", False)
        # A verify-only rank may not hold the target layers the taps come from.
        capture = (return_hidden or bool(capture_dspark)) and not verify_only
        if kwargs.get("_ced_prefill", False) and self._config.ced_prefill:
            if input_ids.shape[0] != 1 and self._stage()[0][1]._tensor_group is None:
                raise ValueError("CED scheduler prefill requires one request row")
            if capture or verify:
                raise ValueError("CED prefill cannot supply full hidden/verify states")
        prime = active and not capture and not verify and input_ids.shape[0] == 1
        verify_states = None
        rows = input_ids.shape[0]
        if verify:
            if inputs_embeds is not None:
                raise ValueError("DSpark verification requires text decode rows")
            if rows == 1:
                self._start_ngrams(cache, np.asarray(input_ids))
                before = cache[0].size()
                snapshots = [(list(c.cache), c.left_padding, c.lengths) for c in cache]
                verify_states = [{} for _ in cache]
            else:
                # Several requests' blocks in one forward: each row keeps the rollback
                # record its own verify forward would leave (see mtp_verify_rows).
                row_caches = [[c.extract(r) for c in cache] for r in range(rows)]
                before = [rc[0].size() for rc in row_caches]
                snapshots = [
                    [(list(c.cache), c.left_padding, c.lengths) for c in rc]
                    for rc in row_caches
                ]
                verify_states = [[{} for _ in cache] for _ in range(rows)]
        with a16_only() if verify else nullcontext():
            result = self._forward(
                input_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                token_types=token_types,
                return_dspark_hidden=capture or prime,
                mtp_verify_states=verify_states,
                _dspark_prime=prime,
                **kwargs,
            )
        if verify and rows == 1:
            cache[0]._mtp_draft_stash = (input_ids, snapshots, before, verify_states)
        elif verify:
            counts = kwargs.get("verify_counts") or [input_ids.shape[1]] * rows
            cache[0]._mtp_row_stashes = [
                (input_ids[r : r + 1, : counts[r]], snapshots[r], before[r], verify_states[r])
                for r in range(rows)
            ]
        if prime:
            logits, hidden = result
            if packed_batch is not None:
                for row, row_hidden in zip(packed_batch.rows, hidden):
                    if row_hidden is not None:
                        prompt_priming.owned_capture_for_request(
                            self,
                            row.request_id,
                            lambda h=row_hidden, rc=row.cache: capture_prompt(
                                self, h[..., 0], h, rc
                            ),
                        )
                return logits
            # The draft ring retains one window; reset across omitted spans
            # using the existing absolute-position prompt-capture contract.
            # A chunk that skipped its decoder layers returns no hidden. The
            # rows may start before input_ids when a skipped window was replayed;
            # the capture only reads their count.
            if hidden is not None:
                capture_prompt(self, hidden[..., 0], hidden, cache)
            return logits
        if verify_only and return_hidden:
            return result, None
        return result
