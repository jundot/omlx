# SPDX-License-Identifier: MIT
"""DSpark integration with oMLX's shared speculative acceptance loop."""

import mlx.core as mx

from omlx.prefill.packed import packed_batch_of

from . import decode_fused, growth
from .head import project_logits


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


_DRAFT_CUT = 0.6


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
    _omlx_mtp_head_cache_only = True
    _omlx_mtp_tree_verify = True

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
        """Clip of a lone request's full draft block by the drafts' own probabilities."""
        return ConfidenceCut(_DRAFT_CUT, depth)

    def make_mtp_cache(self):
        return self.make_dspark_cache()

    def dspark_append_context(self, main_hidden, cache, *, start_offset=None):
        from .dspark import fused_append_context_stages

        first = self.mtp[0]
        projected = first.main_norm(first.main_proj(main_hidden))
        if fused_append_context_stages(
            self.mtp, projected, cache, self._config, start_offset=start_offset
        ):
            return
        for stage, item in zip(self.mtp, cache):
            stage.attn.append_context(projected, item, start_offset=start_offset)

    def dspark_greedy_draft(self, base_logits, anchor_u32):
        """Fused 0.0-ULP pruned Markov greedy draft loop returning (drafts, conf)."""
        drafts, _, conf = self.mtp[-1].markov_head.greedy_draft_loop(
            base_logits, anchor_u32, return_conf=True
        )
        return drafts, conf

    def dspark_greedy_draft_tree(self, base_logits, anchor_u32):
        """Fused 0.0-ULP exact top-2 pruned Markov draft loop for tree branching.

        Returns ``(top1_toks, top2_toks, top1_conf, top2_conf)`` each of shape ``(depth,)``.
        """
        return self.mtp[-1].markov_head.greedy_draft_tree_candidates(
            base_logits, anchor_u32
        )

    def dspark_forward(self, main_hidden, anchor_ids, cache=None, *, draft_length=None):
        from .dspark import proposal_forward

        cache = self.make_mtp_cache() if cache is None else cache
        self.dspark_append_context(main_hidden, cache)
        return proposal_forward(self, anchor_ids, cache, draft_length)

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

    def dspark_logits(self, hidden):
        """The DSpark vocabulary head of dspark_hidden_rows outputs (any number of rows)."""
        return project_logits(self.mtp[-1].norm(hidden), self.head.weight)

    def dspark_markov(self, token_ids):
        return self.mtp[-1].markov_head(token_ids)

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

    def mtp_batch_activation_ok(self, cache, rows):
        return self._batched_decode_ok((rows, 1), cache, cache[0].make_mask(1), None, True, {})

    def mtp_shared_verify_rows(self):
        """Rows one mtp_verify_rows forward holds, or 0 when requests cannot verify together
        (layers off the fused kernels, tensor ranks). Pipeline ranks vote on the first call,
        which every rank's batch generator makes at the same step."""
        if self._stage()[0][1]._tensor_group is not None:
            return 0
        return decode_fused.MAX_BATCH if self._stages_decode_fused() else 0

    @property
    def _omlx_mtp_max_verify_rows(self):
        # Invariant: read between forwards, where pipeline ranks cannot vote on stages.
        if self.pipeline_size > 1:
            return None
        return decode_fused.MAX_BATCH if self._stages_decode_fused() else None

    def mtp_cluster_batch_ok(self):
        """Whether cluster ranks may run batched Lightning MTP: pipeline ranks verify the
        requests' blocks together (mtp_verify_rows); tensor ranks do not."""
        return self._stage()[0][1]._tensor_group is None

    def mtp_verify_rows_ok(self, row_caches, width):
        """Whether mtp_verify_rows can verify these requests' blocks of `width` tokens."""
        if len(row_caches) < 2:
            return False
        merged = [type(row_caches[0][i]).merge([rc[i] for rc in row_caches]) for i in range(len(row_caches[0]))]
        ids = mx.zeros((len(row_caches), width), mx.int32)
        return self._batched_verify_ok(ids, merged, merged[0].make_mask(width), None, {})

    def mtp_verify_rows(self, inputs, row_caches):
        """Verify B requests' MTP blocks (inputs: [B, R]) in one forward.

        row_caches holds each request's cache. Returns (logits [B, R, V], DSpark target
        hidden [B, R, taps * dim], the requests' advanced caches): each request's cache
        and rollback record are those of its own verify forward, so mtp_partial_rollback
        then runs on each request alone.
        """
        merged = [type(row_caches[0][i]).merge([rc[i] for rc in row_caches]) for i in range(len(row_caches[0]))]
        logits, hidden = self(inputs, cache=merged, return_hidden=True, n_confirmed=1)
        stashes = merged[0]._mtp_row_stashes
        merged[0]._mtp_row_stashes = None
        out = []
        for r, stash in enumerate(stashes):
            rc = [item.extract(r) for item in merged]
            rc[0]._mtp_draft_stash = stash
            out.append(rc)
        return logits, hidden, out

    def mtp_partial_rollback(self, cache, accepted, num_drafts):
        if not 0 <= accepted <= num_drafts:
            return False
        stash = getattr(cache[0], "_mtp_draft_stash", None)
        if stash is None:
            return accepted == num_drafts
        if len(stash) == 5:
            return self.mtp_tree_commit(cache, list(range(accepted + 1)))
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
            _, history = self._hasher(inputs[:, :count], snapshots[0][0][6])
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
            item.set_offset(end)
            if i == 0 and history is not None:
                item[6] = mx.array(history, mx.int64)
            item.left_padding, item.lengths = padding, lengths
            item.advance(count)
        mx.async_eval([item.state for item in cache])
        return True

    def mtp_tree_commit(self, cache, accept_path):
        """Compact KV, compressed-KV, indexer, compressor, and Engram caches onto ``accept_path``.

        Ensures rejected side branches in a verified speculative tree never pollute
        any backbone cache slot. Runs asynchronously via ``mx.async_eval`` (zero
        host sync). Returns True on success.
        """
        from .speculative_tree import build_spine_compaction_indices

        stash = getattr(cache[0], "_mtp_draft_stash", None)
        if stash is None:
            return False
        if len(stash) == 5:
            inputs, snapshots, before, verify_states, tree = stash
        else:
            inputs, snapshots, before, verify_states = stash
            tree = None
        if tree is None:
            # Linear verify stash: delegate directly when accept_path is a linear prefix.
            path = [int(u) for u in accept_path]
            if path == list(range(len(path))):
                return self.mtp_partial_rollback(
                    cache, len(path) - 1, int(inputs.shape[1]) - 1
                )
            return False
        n_nodes = int(inputs.shape[1])
        if any(item.size() != before + n_nodes for item in cache):
            return False
        cache[0]._mtp_draft_stash = None

        path = [int(u) for u in accept_path]
        count = len(path)
        end = before + count
        path_idx = mx.array(path, mx.int32)
        spine_inputs = mx.take(inputs, path_idx, axis=1)
        history = None
        if self._hasher is not None:
            _, history = self._hasher(spine_inputs, snapshots[0][0][6])

        for i, (item, snapshot, state) in enumerate(
            zip(cache, snapshots, verify_states)
        ):
            _, padding, lengths = snapshot
            old_len = int(state.get("old_len", min(before, self._config.window_size)))
            ratio = item.compress_ratio
            plan = build_spine_compaction_indices(
                tree,
                path,
                window_size=self._config.window_size,
                old_len=old_len,
                start=before,
                ratio=ratio,
            )
            win_gather = mx.array(plan.window_indices, mx.int32)
            item[1] = mx.take(state["window"], win_gather, axis=1)
            if ratio:
                prefix_kv = state["tree_prefix_kv"]
                tree_group_kv = state["tree_group_kv"]
                prefix_idx_k = state["tree_prefix_idx_k"]
                tree_group_idx_k = state["tree_group_idx_k"]
                if plan.accepted_local_groups:
                    g_idx = mx.array(list(plan.accepted_local_groups), mx.int32)
                    acc_kv = mx.take(tree_group_kv, g_idx, axis=1)
                    acc_idx_k = mx.take(tree_group_idx_k, g_idx, axis=1)
                    item[2] = growth.append(
                        item, 2, prefix_kv, acc_kv, before // ratio
                    )
                    item[3] = growth.append(
                        item, 3, prefix_idx_k, acc_idx_k, before // ratio
                    )
                else:
                    growth.truncate(item, 2, before // ratio)
                    growth.truncate(item, 3, before // ratio)
                if ratio > 1:
                    kv, gate = state["compressor"]
                    if plan.partial_compressor_indices.size:
                        p_idx = mx.array(plan.partial_compressor_indices, mx.int32)
                        item[4] = mx.take(kv, p_idx, axis=1)
                        item[5] = mx.take(gate, p_idx, axis=1)
                    else:
                        item[4] = kv[:, :0]
                        item[5] = gate[:, :0]
            item.set_offset(end)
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
        tree_parent_idx = kwargs.pop("tree_parent_idx", None)
        verify = bool(target_verify or n_confirmed or tree_parent_idx is not None)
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
        verify_tree = None
        rows = input_ids.shape[0]
        if verify:
            if inputs_embeds is not None:
                raise ValueError("DSpark verification requires text decode rows")
            if tree_parent_idx is not None:
                from .speculative_tree import SpeculativeTree

                if rows != 1:
                    raise ValueError("Speculative tree verification requires batch size 1")
                n_nodes = int(input_ids.shape[1])
                if len(tree_parent_idx) != n_nodes:
                    raise ValueError("tree_parent_idx length must match input_ids width")
                # Token values are only used for topology/greedy walk; avoid forcing a GPU sync here.
                verify_tree = SpeculativeTree.from_parents(
                    range(n_nodes), tree_parent_idx
                )
            if rows == 1:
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
        result = self._forward(
            input_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            token_types=token_types,
            return_dspark_hidden=capture or prime,
            mtp_verify_states=verify_states,
            _verify_tree=verify_tree,
            _dspark_prime=prime,
            **kwargs,
        )
        if verify and rows == 1:
            if verify_tree is not None:
                cache[0]._mtp_draft_stash = (
                    input_ids,
                    snapshots,
                    before,
                    verify_states,
                    verify_tree,
                )
            else:
                cache[0]._mtp_draft_stash = (input_ids, snapshots, before, verify_states)
        elif verify:
            cache[0]._mtp_row_stashes = [
                (input_ids[r : r + 1], snapshots[r], before[r], verify_states[r])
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
