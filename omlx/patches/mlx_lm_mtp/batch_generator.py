# SPDX-License-Identifier: Apache-2.0
"""Lightning MTP dispatch for mlx-lm continuous batching.

Qwen and GLM adapters share compatible verification forwards; DeepSeek V4.1
verifies each request independently. Other adapters retain singleton MTP.
Draft history, acceptance, processors and termination belong to each UID.

Activation starts from the committed post-prefill cache. Batch reshaping
preserves owned histories or reconciles them before standard decoding resumes.
Auto depth and parking use the measured cost of the whole active batch.
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import logging
import math
import time
import weakref
from collections import deque
from dataclasses import dataclass, field
from functools import cache
from statistics import median
from types import SimpleNamespace
from typing import Any, Deque, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np

from omlx.exceptions import is_metal_out_of_memory
from omlx.prefill_progress import get_prefill_tracker
from omlx.utils.fatal import is_command_buffer_error
from omlx.utils.sampling import fused_topk_logprobs, top_k_indices, top_k_indices_wide

from .. import live_rows
from . import cache_rollback as _rollback_mod
from . import context_copy as _context_copy
from . import prompt_priming as _prompt_priming
from .batch_policy import BatchPolicy, ParkMemory, StepPolicy
from .draft_scan import DRAFT_SCAN_GROUP, draft_scan, draft_scan_rows
from .greedy_verify import greedy_verify

logger = logging.getLogger(__name__)


def _set_verify_qmm_armed(flag: bool, *, row_exact: bool = False) -> None:
    """Arm the verify-shape qmm routing for the duration of an MTP forward.

    ``row_exact`` arms the row-exact mode instead (see
    ``_row_exact_verify``). Import is deferred and failure-tolerant: the
    kernel module is optional and its absence must not affect the MTP path.
    """
    try:
        from ..qwen35_verify_qmm import set_verify_qmm_armed

        set_verify_qmm_armed(flag, row_exact=row_exact)
    except Exception:
        pass


def _row_exact_verify(model: Any, sampled_rows: int = 0, cache: Any = None) -> bool:
    """Whether the target's verify rows must reproduce its one-row decode.

    Models opt in with ``_omlx_mtp_row_exact_verify`` (Qwen4-Exp). Their
    armed verify forwards then run every multi-row quantized projection,
    DeltaNet prework and attention row with the arithmetic of a serial
    decode step, so greedy MTP output equals MTP-off output byte for byte.
    """
    for candidate in (
        model,
        getattr(model, "_language_model", None),
        getattr(model, "language_model", None),
    ):
        if getattr(candidate, "_omlx_mtp_row_exact_verify", False):
            multi_row = getattr(candidate, "_omlx_mtp_sampled_multi_row", None)
            return not (sampled_rows and multi_row and multi_row(sampled_rows, cache))
    return False


def _exact_verify_host(model: Any) -> Optional[Any]:
    """Return the model object whose verify forward must be decode-exact.

    Embedded DSpark hosts always qualify. A Lightning MTP head on a model
    whose module ships the DeepSeek exact-verify kernels (``set_dspark_verify_armed``,
    i.e. ``deepseek_v4``) qualifies too: its multi-row verify would otherwise
    run MLX's M>1 kernels, whose reduction order differs from one-row decode
    at rounding level and flips greedy argmax at exact ties.
    """
    host = _dspark_host(model)
    if host is not None:
        return host
    import sys

    candidates = [model]
    for attr in ("language_model", "_language_model"):
        inner = getattr(model, attr, None)
        if inner is not None and inner is not model:
            candidates.append(inner)
    for candidate in candidates:
        if not getattr(candidate, "_omlx_mtp_decode_enabled", False):
            continue
        module = sys.modules.get(type(candidate).__module__)
        if getattr(module, "set_dspark_verify_armed", None) is not None:
            return candidate
    return None


def _set_dspark_target_verify(model: Any, flag: bool) -> None:
    try:
        import sys

        host = _exact_verify_host(model)
        if host is None:
            return
        module = sys.modules.get(type(host).__module__)
        setter = getattr(module, "set_dspark_verify_armed", None)
        if setter is not None:
            setter(flag)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def apply() -> bool:
    """Wrap ``GenerationBatch`` and ``BatchGenerator`` MTP hooks.

    One-shot by design: the wraps capture ``original_*`` in closures so
    re-applying would chain wraps and double-init. ``GenerationBatch`` is
    not touched by dflash so the leftover-class-patch risk that motivates
    self-healing elsewhere doesn't apply here.
    """
    try:
        from mlx_lm.generate import BatchGenerator, GenerationBatch
    except ImportError:
        logger.debug("mlx_lm.generate GenerationBatch/BatchGenerator not importable")
        return False

    if not hasattr(GenerationBatch, "_omlx_mtp_patched"):
        original_init = GenerationBatch.__init__
        original_next = GenerationBatch.next
        original_filter = GenerationBatch.filter
        original_extend = GenerationBatch.extend

        def patched_init(self, model, uids, *args, **kwargs):
            with _prompt_priming.decode_scope(model, uids), _drafter_scope(model, uids):
                original_init(self, model, uids, *args, **kwargs)
            # Do not activate MTP here. Fresh singleton batches created by
            # PromptProcessingBatch.generate() may still be merged into a larger
            # continuous batch; mutating their cache in __init__ can corrupt the
            # later standard batched path. Activation is lazy in patched_next().
            uids = getattr(self, "uids", None)
            if uids:
                reason = _ineligibility_reason(self)
                if reason:
                    logger.debug("MTP path not active: %s", reason)

        def patched_next(self, *args, **kwargs):
            model = getattr(self, "model", None)
            if _is_mtp_batch_eligible(self):
                queued = _emit_queued_rows(self)
                if queued:
                    return queued
                policy = _batch_policy_for_next(self)
                _batch_park_memory(self.model).tick()
                standard = policy is not None and policy.needs_standard()
                sync = _cluster_mtp(model)
                if sync is not None and policy is not None:
                    # Rank zero decides from its timings; the other ranks follow.
                    standard, policy.cur = sync.share_batch_plan(standard, policy.cur)
                if standard:
                    if not _reconcile_mtp_batch_to_standard(self):
                        raise RuntimeError(
                            "Lightning MTP could not restore batch calibration state"
                        )
                    _drop_mtp_batch_state(
                        self, "batch-standard-calibration", log_stats=True
                    )
                    started = time.perf_counter()
                    result = original_next(self, *args, **kwargs)
                    if tuple(self.uids) == policy.uids:
                        elapsed = policy.cycle_time_ms(
                            "standard", started, time.perf_counter()
                        )
                        policy.observe_standard(elapsed)
                        if elapsed is not None:
                            logger.debug(
                                "Lightning MTP ordinary batch sample: rows=%d ms=%.3f",
                                len(self.uids),
                                elapsed,
                            )
                    return result
                try:
                    batch_state = _prepare_mtp_batch_state_for_next(self)
                    if batch_state is not None:
                        return _mtp_batch_next(self, batch_state)
                except _MtpStepFallback as exc:
                    logger.debug("MTP batch next() fallback to standard step: %s", exc)
                    if not _reconcile_mtp_batch_to_standard(self):
                        raise RuntimeError(
                            "Lightning MTP could not restore the committed batch cache"
                        ) from exc
                    _drop_mtp_batch_state(self, "batch-step-fallback")
            elif getattr(self, "_omlx_mtp_batch_state", None) is not None:
                if not _reconcile_mtp_batch_to_standard(self):
                    raise RuntimeError(
                        "Lightning MTP could not restore the committed batch cache"
                    )
                _drop_mtp_batch_state(self, "batch-ineligible")

            sent_uid = self.__dict__.pop("_omlx_first_token_sent", None)
            first_sent = tuple(self.uids) == (sent_uid,)
            if _is_mtp_eligible(self):
                handed_off = False
                if _singleton_mtp_handoff_ready(self):
                    # A prefill is waiting on this batch generator; hand the
                    # singleton back to the standard step at the drained-queue
                    # boundary so the late join merges this very call (#2515).
                    handed_off = _handoff_mtp_for_late_join(self, self._omlx_mtp_state)
                if not handed_off and not first_sent:
                    first = _emit_first_token(self)
                    if first is not None:
                        return first
                if not handed_off:
                    try:
                        state = _prepare_mtp_state_for_next(self)
                        if state is not None:
                            if first_sent:
                                state.queue.popleft()
                                _bump_emit_stat(state, "init")
                                first_sent = False
                            return _mtp_next(self, state)
                    except _MtpStepFallback as exc:
                        logger.debug("MTP next() fallback to standard step: %s", exc)
                        active = getattr(self, "_omlx_mtp_state", None)
                        if active is not None:
                            if not _reconcile_mtp_to_standard(self, active):
                                raise RuntimeError(
                                    "Lightning MTP could not restore the committed cache"
                                ) from exc
                            if active.reentry_probe:
                                try:
                                    delattr(self, "_omlx_mtp_park_state")
                                except AttributeError:
                                    pass
                        _drop_mtp_state(self, "step-fallback")
            else:
                _drop_mtp_state(self, "non-singleton-or-ineligible")
            if first_sent:
                # The standard step would emit the sent token again.
                emitted = len(self.tokens[0])
                self._step()
                del self.tokens[0][emitted:]
            _log_multirow_mtp_inactive_once(self)
            _mark_standard_multirow_decode(self)
            tax_probe = getattr(self, "_omlx_mtp_tax_probe", None)
            park_state = _mtp_park_state_for_batch(self)
            if tax_probe is not None or park_state is not None:
                step_t0 = time.perf_counter()
                result = original_next(self, *args, **kwargs)
                if tax_probe is not None:
                    _record_std_tax_sample(
                        self, (time.perf_counter() - step_t0) * 1000.0
                    )
                if park_state is not None:
                    _record_parked_standard_step(self)
                return result
            return original_next(self, *args, **kwargs)

        def patched_extend(self, batch, *args, **kwargs):
            kept = _states_kept_through_join(self, batch)
            if kept is not None:
                joining = len(self.uids)
                original_extend(self, batch, *args, **kwargs)
                _drop_mtp_state(batch, "donor-extended")
                _adopt_joined_rows(self, kept, joining)
                _prompt_priming.drop_ctx(self.model)
                return
            # Reconcile before adding rows without MTP state so the drained
            # batch can feed its last tokens without replaying its history.
            if not _reconcile_mtp_batch_to_standard(self):
                raise RuntimeError(
                    "Lightning MTP could not restore the committed batch cache"
                )
            _drop_mtp_batch_state(self, "extend-reconciled")
            _drop_mtp_batch_state(batch, "donor-extended")

            host_state = getattr(self, "_omlx_mtp_state", None)
            if host_state is not None and _mtp_state_valid_for_batch(self, host_state):
                # A shared batch that a finishing row just filtered to this
                # singleton sits at a drained frontier: hand it off with at
                # most a one-token forward instead of replaying its history.
                if not _handoff_mtp_for_late_join(self, host_state):
                    if host_state.reentry_probe:
                        park_state = _mtp_park_state_for_batch(self)
                        if park_state is not None:
                            park_state.defer_probe()
                    if not _reconcile_mtp_to_standard(self, host_state):
                        raise RuntimeError(
                            "Lightning MTP could not restore the committed cache"
                        )
                    _drop_mtp_state(self, "extend-reconciled")
            result = original_extend(self, batch, *args, **kwargs)
            _drop_mtp_state(batch, "donor-extended")
            _drop_invalid_mtp_state(self, "extend")
            _drop_invalid_mtp_batch_state(self, "extend")
            # Priming only serves a singleton timeline: once this batch
            # holds >1 rows, the context can never be consumed — release
            # its head cache now instead of riding the merged decode.
            uids = getattr(self, "uids", None)
            if not uids or len(uids) != 1:
                _prompt_priming.drop_ctx(getattr(self, "model", None))
            return result

        def patched_filter(self, keep, *args, **kwargs):
            old_uids = list(getattr(self, "uids", []) or [])
            result = original_filter(self, keep, *args, **kwargs)
            _prompt_priming.release_uids(self.model, set(old_uids) - set(self.uids))
            _release_drafter_uids(self.model, set(old_uids) - set(self.uids))
            _drop_invalid_mtp_state(self, "filter", log_empty=True)
            _drop_invalid_mtp_batch_state(
                self,
                "filter",
                old_uids=old_uids,
                log_empty=True,
            )
            _mtp_park_state_for_batch(self)
            return result

        def scoped_next(self, *args, **kwargs):
            # mlx-lm: _next decodes before it joins, and asks again without tokens.
            if self.__dict__.pop("_omlx_mtp_join_first", False):
                return []
            realign_rows = getattr(self, "_omlx_realign_rows", None)
            if callable(realign_rows):
                realign_rows()
            _maybe_clear_multirow_marker(self)
            model = getattr(self, "model", None)
            uids = getattr(self, "uids", ())
            with _prompt_priming.decode_scope(model, uids), _drafter_scope(model, uids):
                return patched_next(self, *args, **kwargs)

        GenerationBatch.__init__ = patched_init
        GenerationBatch.next = scoped_next
        GenerationBatch.filter = patched_filter
        GenerationBatch.extend = patched_extend
        GenerationBatch._omlx_mtp_patched = True

    if not hasattr(BatchGenerator, "_omlx_mtp_patched"):
        original_bg_next = BatchGenerator._next
        original_bg_remove = BatchGenerator.remove
        original_bg_close = BatchGenerator.close

        def patched_bg_remove(self, uids, *args, **kwargs):
            uids = tuple(uids)
            result = original_bg_remove(self, uids, *args, **kwargs)
            _prompt_priming.release_uids(self.model, uids)
            _release_drafter_uids(self.model, uids)
            return result

        def patched_bg_close(self):
            uids = []
            for name in ("_prompt_batch", "_generation_batch"):
                uids.extend(getattr(getattr(self, name, None), "uids", ()))
            uids.extend(seq[0] for seq in getattr(self, "_unprocessed_sequences", ()))
            try:
                return original_bg_close(self)
            finally:
                _prompt_priming.release_uids(getattr(self, "model", None), uids)
                _release_drafter_uids(getattr(self, "model", None), uids)

        def patched_bg_next(self, *args, **kwargs):
            gen_batch = getattr(self, "_generation_batch", None)
            if gen_batch is not None:
                # Reconcile runs on GenerationBatch, which upstream creates
                # without the owning generator's prefill configuration.
                gen_batch.prefill_step_size = getattr(self, "prefill_step_size", 512)
                gen_batch._omlx_mtp_activation_safe = (
                    _batch_generator_allows_mtp_activation(self)
                )
                waiting = _waiting_rows(self)
                gen_batch._omlx_mtp_join_keeps_drafts = bool(
                    waiting and _join_keeps_drafts(gen_batch, waiting)
                )
                gen_batch._omlx_mtp_join_first = (
                    gen_batch._omlx_mtp_join_keeps_drafts
                    and not self._currently_processing
                    and all(
                        sum(map(len, segments)) == 1
                        and not _first_token_ends_a_block(
                            self.model, [*tokens, *segments[-1]]
                        )
                        for _, segments, _, _, tokens, *_ in self._unprocessed_sequences
                    )
                    and len(gen_batch.uids) < self.completion_batch_size
                )
            if (
                _generation_batch_has_active_mtp(gen_batch)
                and not _singleton_mtp_handoff_ready(gen_batch)
                and getattr(gen_batch, "_omlx_mtp_batch_state", None) is None
                and not gen_batch._omlx_mtp_join_keeps_drafts
            ):
                old_completion_batch_size = getattr(
                    self,
                    "completion_batch_size",
                    None,
                )
                had_completion_batch_size = hasattr(self, "completion_batch_size")
                # Drain singleton speculation before admitting a late join.
                self.completion_batch_size = 0
                try:
                    return original_bg_next(self, *args, **kwargs)
                finally:
                    if had_completion_batch_size:
                        self.completion_batch_size = old_completion_batch_size
                    elif hasattr(self, "completion_batch_size"):
                        delattr(self, "completion_batch_size")
            result = original_bg_next(self, *args, **kwargs)
            if result[0]:
                interrupt_batch_timing(self)
            return result

        BatchGenerator._next = patched_bg_next
        BatchGenerator.remove = patched_bg_remove
        BatchGenerator.close = patched_bg_close
        BatchGenerator._omlx_mtp_patched = True
    return True


def interrupt_batch_timing(generator: Any) -> None:
    """Exclude a prefill-interrupted interval from decode cost learning."""
    batch = getattr(generator, "_generation_batch", None)
    policy = getattr(batch, "_omlx_mtp_batch_policy", None)
    if policy is not None:
        policy.interrupt_timing()
    state = getattr(batch, "_omlx_mtp_state", None)
    if state is not None and state.depth_sizer is not None:
        state.depth_sizer.interrupt()


def _model_has_mtp_module(model: Any) -> bool:
    """Check whether the model actually has an MTP head attached.

    The ``mtp_forward`` method is added to the class unconditionally by
    the patch, but the per-instance ``mtp`` module is only attached when
    ``mtp_enabled`` was True at load time (see qwen35_model._patch_model
    and deepseek_v4_model._patch_model). Without the inner module the
    ``mtp_forward`` call would AttributeError, so we gate eligibility on
    the actual module's presence.
    """
    inner = getattr(model, "language_model", model)
    if hasattr(inner, "mtp") and getattr(inner, "mtp", None) is not None:
        return True
    # A cluster rank without the head replays rank zero's drafts.
    sync = _cluster_mtp(model)
    return sync is not None and not sync.is_leader


def _cluster_mtp(model: Any) -> Optional[Any]:
    """The cluster rank's Lightning MTP decision channel, if it serves in one.

    Rank zero alone holds the head and samples; the other ranks replay its
    choices (omlx.cluster.mtp_sync). Clusters run singleton MTP only.
    """
    for host in (model, getattr(model, "language_model", None)):
        if host is None:
            continue
        sync = inspect.getattr_static(host, "_omlx_cluster_mtp", None)
        if sync is not None:
            return sync
    return None


def _cluster_shared_token(gen_batch: Any, tok: Any) -> Tuple[Any, Optional[int]]:
    """Rank zero's sampled ``tok`` on every cluster rank, plus the seed to apply.

    Outside a cluster ``tok`` is returned as is with no seed.
    """
    import mlx.core as mx

    sync = _cluster_mtp(gen_batch.model)
    if sync is None:
        return tok, None
    # A rank's forward must reach its peers before it waits on rank zero.
    mx.eval(tok)
    ids, seed = sync.share_tokens(tok.tolist() if sync.is_leader else None)
    return mx.array(ids, dtype=mx.uint32), seed


def _drafter_for(model: Any) -> Optional[Any]:
    """Return the external block drafter attached to the model, if any.

    A drafter replaces the embedded MTP head as the draft source. It is
    stamped on the language model as ``_omlx_drafter`` at attach time and
    exposes ``depth``, ``target_layer_ids``, ``draft``, ``observe``,
    ``release`` and ``decode_scope`` (see omlx.speculative.dflash).
    """
    candidates = [model]
    for attr in ("language_model", "_language_model"):
        inner = getattr(model, attr, None)
        if inner is not None and inner is not model:
            candidates.append(inner)
    for candidate in candidates:
        # Only an attribute attach_drafter actually set counts; a dynamic
        # __getattr__ (mocks, adapters) must not look like a drafter.
        drafter = inspect.getattr_static(candidate, "_omlx_drafter", None)
        if drafter is not None:
            return drafter
    return None


def _drafter_capture_ids(model: Any) -> Optional[List[int]]:
    drafter = _drafter_for(model)
    if drafter is None:
        return None
    return list(drafter.target_layer_ids)


def _release_drafter_uids(model: Any, uids) -> None:
    drafter = _drafter_for(model)
    if drafter is not None:
        drafter.release(uids)


@contextlib.contextmanager
def _drafter_scope(model: Any, uids):
    """Attribute ordinary decode forwards inside the scope to ``uids``.

    The model runtime captures the drafter's layers on every plain decode
    forward while a scope is open, so tokens processed by ordinary steps
    (batch init, calibration, late-join handoff) stay in the drafter context.
    """
    drafter = _drafter_for(model) if model is not None else None
    if drafter is None or uids is None:
        yield
        return
    with drafter.decode_scope(uids):
        yield


def _model_mtp_decode_enabled(model: Any) -> bool:
    """Return the MTP decode decision captured on the loaded model instance.

    ``mlx_lm_mtp._MTP_ACTIVE`` is a construction-time switch. It is reset
    before each model load so patched ``__init__`` methods know whether to
    attach MTP heads, but decode-time eligibility must not read that global:
    a later non-MTP load would otherwise disable already-loaded MTP models.
    """
    candidates = [model]
    for attr in ("language_model", "_language_model"):
        inner = getattr(model, attr, None)
        if inner is not None and inner is not model:
            candidates.append(inner)
    return any(
        bool(getattr(candidate, "_omlx_mtp_decode_enabled", False))
        for candidate in candidates
    )


def _batch_generator_allows_mtp_activation(batch_gen: Any) -> bool:
    """True when lazy MTP activation cannot race with a pending batch merge."""
    try:
        return (
            len(getattr(batch_gen, "_unprocessed_sequences", [])) == 0
            and len(getattr(batch_gen, "_prompt_batch", [])) == 0
            and len(getattr(batch_gen, "_currently_processing", [])) == 0
        )
    except Exception:
        return False


def _generation_batch_has_active_mtp(gen_batch: Any) -> bool:
    """True while a generation batch owns Lightning MTP cache state."""
    if gen_batch is None:
        return False
    try:
        if len(gen_batch) == 0:
            return False
    except Exception:
        pass
    return (
        getattr(gen_batch, "_omlx_mtp_state", None) is not None
        or getattr(gen_batch, "_omlx_mtp_batch_state", None) is not None
    )


def _singleton_mtp_handoff_ready(gen_batch: Any) -> bool:
    """Allow a singleton handoff once at most one committed token is unstreamed."""
    if gen_batch is None:
        return False
    if getattr(gen_batch, "_omlx_mtp_activation_safe", True):
        return False
    if getattr(gen_batch, "_omlx_mtp_batch_state", None) is not None:
        return False
    if getattr(gen_batch, "_omlx_mtp_join_keeps_drafts", False):
        return False
    state = getattr(gen_batch, "_omlx_mtp_state", None)
    if not _mtp_state_valid_for_batch(gen_batch, state):
        return False
    return len(state.queue) <= 1


def _live_drafted_states(gen_batch: Any) -> Dict[Any, Any]:
    batch_state = getattr(gen_batch, "_omlx_mtp_batch_state", None)
    states = {} if batch_state is None else batch_state.states
    if batch_state is None:
        lone = getattr(gen_batch, "_omlx_mtp_state", None)
        if _mtp_state_valid_for_batch(gen_batch, lone):
            states = {lone.uid: lone}
    uids = getattr(gen_batch, "uids", None) or ()
    if not uids or any(
        uid not in states
        or not states[uid].chain
        or states[uid].next_main is None
        or states[uid].drafts is None
        for uid in uids
    ):
        return {}
    return {uid: states[uid] for uid in uids}


def _waiting_rows(batch_gen: Any) -> Any:
    prompts = getattr(batch_gen, "_prompt_batch", None)
    waiting = getattr(batch_gen, "_unprocessed_sequences", ())
    if not waiting and not getattr(prompts, "uids", ()):
        return None
    return SimpleNamespace(
        uids=[*getattr(prompts, "uids", ()), *(row[0] for row in waiting)],
        samplers=[*getattr(prompts, "samplers", ()), *(row[5] for row in waiting)],
        logits_processors=[
            *getattr(prompts, "logits_processors", ()),
            *(row[6] for row in waiting),
        ],
    )


def _join_keeps_drafts(gen_batch: Any, joining: Any) -> bool:
    model = getattr(gen_batch, "model", None)
    if (
        _drafter_for(model) is None
        or _cluster_mtp(model) is not None
        or not _model_supports_batch_mtp(model)
        or not _live_drafted_states(gen_batch)
    ):
        return False
    max_batch = _model_mtp_max_batch(model)
    rows = len(gen_batch.uids) + len(joining.uids)
    return (
        (max_batch is None or rows <= max_batch)
        and not _has_grammar_processors(gen_batch)
        and not _has_xtc_sampler(joining)
        and not _has_grammar_processors(joining)
    )


def _first_token_ends_a_block(model: Any, tokens: List[int]) -> bool:
    align = int(getattr(model, "_omlx_mtp_commit_align", 0) or 0)
    return align > 0 and (len(tokens) + 1) % align == 0


def _states_kept_through_join(gen_batch: Any, joining: Any) -> Optional[Dict[Any, Any]]:
    if not joining.uids or not _join_keeps_drafts(gen_batch, joining):
        return None
    if any(_first_token_ends_a_block(gen_batch.model, row) for row in joining.tokens):
        return None
    return _live_drafted_states(gen_batch)


def _adopt_joined_rows(gen_batch: Any, states: Dict[Any, Any], first: int) -> None:
    drafter = _drafter_for(gen_batch.model)
    chain, depth, head_clone = _resolve_mtp_chain_depth(gen_batch.model)
    jobs = []
    for idx in range(first, len(gen_batch.uids)):
        row = _make_row_batch(gen_batch, idx, prompt_cache=gen_batch.prompt_cache)
        token = _ensure_uint32(row._next_tokens)
        state = _MtpState(
            uid=row.uids[0], chain=chain, depth=depth, head_clone=head_clone
        )
        state.mtp_cache = []
        state.next_main = token
        _attach_depth_control(row, state, drafter, depth)
        states[state.uid] = state
        state.queue.append((int(token.item()), row._next_logprobs[0], "init"))
        jobs.append((row, state, None, token, None))
    drafter.draft(jobs)
    for name in ("_omlx_mtp_state", "_omlx_mtp_park_state"):
        gen_batch.__dict__.pop(name, None)
    gen_batch._omlx_mtp_batch_state = _MtpBatchState(states=states)


def _mtp_common_eligible(gen_batch: Any) -> bool:
    park_state = _mtp_park_state_for_batch(gen_batch)
    if park_state is not None and len(getattr(gen_batch, "uids", ()) or ()) == 1:
        active = getattr(gen_batch, "_omlx_mtp_state", None)
        active_probe = bool(
            active is not None
            and getattr(active, "uid", None) == park_state.uid
            and getattr(active, "reentry_probe", False)
        )
        # Batch parking uses its own cost policy; this cooldown belongs to one UID.
        if not active_probe and not park_state.probe_ready():
            return False
    if not hasattr(gen_batch, "model"):
        return False
    drafter = _drafter_for(gen_batch.model)
    if drafter is None:
        if not hasattr(gen_batch.model, "mtp_forward"):
            return False
        if not _model_has_mtp_module(gen_batch.model):
            return False
    if not _model_mtp_decode_enabled(gen_batch.model):
        return False
    uids = getattr(gen_batch, "uids", None)
    if uids is None or len(uids) == 0:
        return False
    # XTC changes the target distribution but is absent from acceptance math.
    # Resolve each active row's sampler because the generator is reused.
    return not _has_xtc_sampler(gen_batch)


def _allows_new_mtp_activation(gen_batch: Any, state_attr: str) -> bool:
    if getattr(gen_batch, state_attr, None) is not None:
        return True
    # The multirow-decode marker guards the singleton-init invariant only
    # (see _mark_standard_multirow_decode). Row-wise batch activation seeds
    # every row from a freshly extracted per-row cache, so a prior standard
    # multi-row decode is exactly the state it expects — blocking it here
    # would permanently lock batches out of MTP, because a batch's first
    # decode step is always standard.
    if state_attr == "_omlx_mtp_state" and getattr(
        gen_batch, "_omlx_mtp_saw_standard_multirow_decode", False
    ):
        return False
    return bool(getattr(gen_batch, "_omlx_mtp_activation_safe", True))


def _mark_standard_multirow_decode(gen_batch: Any) -> None:
    """Remember that this batch has decoded with shared standard cache state.

    A row that survives a standard multi-row decode and later becomes singleton
    no longer satisfies the narrow invariant that singleton MTP initialization
    relies on. Existing row-wise MTP state may continue, but starting a fresh
    singleton MTP state after late-join/late-finish reshaping is unsafe.

    The marker is not permanent: once the batch shrinks back to one row with a
    verifiably compact cache, ``_maybe_clear_multirow_marker`` lifts it so the
    surviving request regains MTP for the rest of its generation.
    """
    try:
        if len(getattr(gen_batch, "uids", []) or []) > 1:
            gen_batch._omlx_mtp_saw_standard_multirow_decode = True
    except Exception:
        pass


def _log_multirow_mtp_inactive_once(gen_batch: Any) -> None:
    """Say once, at INFO, why an MTP-capable batch is decoding without MTP.

    #2150 showed the silent fallback is easy to misread: the benchmark's
    batched phases report plain continuous-batching numbers while every log
    line about MTP inactivity hides at DEBUG. One line per batch keeps the
    signal visible without per-step spam.
    """
    if getattr(gen_batch, "_omlx_mtp_inactive_logged", False):
        return
    uids = getattr(gen_batch, "uids", None)
    if uids is None or len(uids) <= 1:
        return
    if not _mtp_common_eligible(gen_batch):
        return
    gen_batch._omlx_mtp_inactive_logged = True
    logger.info(
        "MTP inactive for %d-row batch: %s",
        len(uids),
        _ineligibility_reason(gen_batch) or "activation deferred",
    )


def _maybe_clear_multirow_marker(gen_batch: Any) -> None:
    """Re-enable singleton MTP once a shrunken batch is verifiably safe again.

    The multirow marker exists because a row surviving batch reshaping may sit
    in a cache whose layout singleton MTP's raw backbone calls don't expect
    (left padding). ``BatchKVCache.filter()`` shifts out the minimum shared
    left padding, so a batch filtered down to one row is compact again in the
    common case — verify that per layer instead of assuming, and only then
    lift the marker. Without this, a request that ever shared a decode step
    with another request is locked out of MTP for the rest of its generation
    even once it is running alone (#2150).
    """
    if not getattr(gen_batch, "_omlx_mtp_saw_standard_multirow_decode", False):
        return
    uids = getattr(gen_batch, "uids", None)
    if uids is None or len(uids) != 1:
        return
    # CacheList layers (GLM 5.2 / DeepSeek v3.2 lineage) keep left padding on
    # their sub-caches, not on the container — recurse instead of skipping.
    pending = list(getattr(gen_batch, "prompt_cache", None) or [])
    while pending:
        cache = pending.pop()
        sub_caches = getattr(cache, "caches", None)
        if sub_caches is not None:
            pending.extend(sub_caches)
            continue
        left_padding = getattr(cache, "left_padding", None)
        if left_padding is None:
            continue
        try:
            # mlx-vlm: BatchPoolingCache keeps left_padding as a plain list.
            if not isinstance(left_padding, list):
                left_padding = left_padding.tolist()
            if max(int(v) for v in left_padding) > 0:
                return
        except Exception:
            return
    gen_batch._omlx_mtp_saw_standard_multirow_decode = False
    logger.info("MTP singleton recovery: multirow marker cleared (compact cache)")


def _is_mtp_eligible(gen_batch: Any) -> bool:
    """``__init__`` and ``next`` only engage MTP for single-sequence batches
    when the model exposes ``mtp_forward``, has an attached MTP head, and
    was loaded with MTP decode enabled.

    The MTP head may be attached unconditionally (e.g. by the mlx-vlm
    runtime patches, which need it for weight-load matching even when
    inference-time MTP is off) — so head presence alone is not enough
    to decide whether to run the draft/verify cycle. The per-instance
    ``_omlx_mtp_decode_enabled`` marker reflects the per-load
    ``model_settings.mtp_enabled`` choice without being affected by later
    model loads in the same process.
    """
    if not _mtp_common_eligible(gen_batch):
        return False
    uids = getattr(gen_batch, "uids", None)
    if uids is None or len(uids) != 1:
        return False
    if not _allows_new_mtp_activation(gen_batch, "_omlx_mtp_state"):
        return False
    return True


def _model_supports_batch_mtp(model: Any) -> bool:
    """Only validated model adapters opt into multi-request Lightning MTP."""
    if _cluster_mtp(model) is not None:
        hosts = (model, getattr(model, "_language_model", None), getattr(model, "language_model", None))
        if not any(callable(getattr(h, "mtp_cluster_batch_ok", None)) and h.mtp_cluster_batch_ok() for h in hosts):
            return False
    return any(
        getattr(host, "_omlx_mtp_multi_request", False) is True
        for host in (
            model,
            getattr(model, "_language_model", None),
            getattr(model, "language_model", None),
        )
    )


def _model_mtp_max_batch(model: Any) -> int | None:
    for host in (
        model,
        getattr(model, "_language_model", None),
        getattr(model, "language_model", None),
    ):
        val = getattr(host, "_omlx_mtp_max_batch", None)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return None


def _is_mtp_batch_eligible(gen_batch: Any) -> bool:
    if not _mtp_common_eligible(gen_batch):
        return False
    model = getattr(gen_batch, "model", None)
    if not _model_supports_batch_mtp(model):
        return False
    uids = getattr(gen_batch, "uids", None)
    if uids is None or len(uids) <= 1:
        return False
    max_batch = _model_mtp_max_batch(model)
    if max_batch is not None and len(uids) > max_batch:
        return False
    if _has_grammar_processors(gen_batch):
        return False
    if not _allows_new_mtp_activation(gen_batch, "_omlx_mtp_batch_state"):
        return False
    return True


def _ineligibility_reason(gen_batch: Any) -> str:
    """Return a short human-readable reason for why the MTP path isn't active.

    Only used for debug logging — the patched_init / patched_next paths
    don't act on this string.
    """
    if not hasattr(gen_batch, "model"):
        return "GenerationBatch has no .model attribute"
    drafter = _drafter_for(gen_batch.model)
    if drafter is None and not hasattr(gen_batch.model, "mtp_forward"):
        return (
            f"model {type(gen_batch.model).__module__}.{type(gen_batch.model).__name__} "
            "has no mtp_forward (qwen35 patch may not have applied to this class)"
        )
    if drafter is None and not _model_has_mtp_module(gen_batch.model):
        return "model has no attached mtp head"
    if not _model_mtp_decode_enabled(gen_batch.model):
        return (
            "model instance MTP decode flag is off "
            "(model_settings.mtp_enabled was False when this model was loaded)"
        )
    uids = getattr(gen_batch, "uids", None)
    if uids is None:
        return "GenerationBatch has no uids"
    if _has_xtc_sampler(gen_batch):
        return "XTC sampling is not supported by Lightning MTP acceptance math"
    if len(uids) != 1:
        if not _model_supports_batch_mtp(gen_batch.model):
            return "this model supports single-request Lightning MTP only"
        max_batch = _model_mtp_max_batch(gen_batch.model)
        if max_batch is not None and len(uids) > max_batch:
            return (
                f"batch size {len(uids)} exceeds model _omlx_mtp_max_batch={max_batch}"
            )
        if _has_grammar_processors(gen_batch):
            return "grammar-constrained decoding is single-request only"
        if not _allows_new_mtp_activation(gen_batch, "_omlx_mtp_batch_state"):
            return "pending prompt work may still merge into this batch"
        return ""
    if not _allows_new_mtp_activation(gen_batch, "_omlx_mtp_state"):
        return "pending prompt work may still merge into this singleton batch"
    return ""


class _MtpStepFallback(RuntimeError):
    """Raised inside the MTP path to signal a clean fallback to the standard step."""


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


@dataclass
class _MtpStats:
    """Acceptance / throughput counters for one MTP-active sequence.

    Logged at INFO when the sequence finishes (length / stop / filter)
    so the operator can see whether the draft+verify cycle is actually
    productive on this model + sampler combo.
    """

    cycles: int = 0  # number of verify cycles run
    accepts: int = 0  # accepted draft tokens (depth-k: sum over positions)
    rejects: int = 0  # cycles that ended in a rejection
    init_emits: int = 0  # tokens emitted from the post-init queue (always 2)
    draft_emits: int = 0  # tokens emitted as accepted drafts
    bonus_emits: int = 0  # tokens emitted as bonus (accepted + emit_bonus)
    verify_emits: int = 0  # tokens emitted as verify-position correction (reject path)
    # Per-depth accept telemetry for chained drafting: drafted[j] counts
    # cycles where a draft existed at depth j; accepted[j] counts how many
    # of those were verified. Depth-1 legacy path fills index 0 only.
    depth_drafted: List[int] = field(default_factory=list)
    depth_accepted: List[int] = field(default_factory=list)
    # Cycles the depth controller parked at 0 (plain steps, no speculation).
    zero_cycles: int = 0
    # Cycles whose drafts were copied from the context instead of the head,
    # and their drafted / accepted token counts (kept out of depth[...]).
    copy_cycles: int = 0
    copy_drafted: int = 0
    copy_accepted: int = 0
    skipped_drafts: int = 0
    unused_drafts: int = 0
    # Component-level timings. Help diagnose where MTP overhead comes from
    # when accept rate is healthy but wall-clock throughput isn't.
    backbone_ms: float = 0.0  # cumulative time inside the 2-token verify forward
    mtp_head_ms: float = 0.0  # cumulative time inside MTP-head forwards
    sample_ms: float = 0.0  # cumulative time in sampling + acceptance check
    cache_ops_ms: float = 0.0  # cumulative time in trim / rollback restore


@dataclass
class _MtpState:
    """Per-batch MTP state stashed on the GenerationBatch instance."""

    # MTP state is valid only for this exact singleton uid. It must be dropped
    # across any standard batched step or batch reshape that breaks ownership.
    uid: Any = None

    # Pending tokens to emit in upcoming next() calls. Each entry is
    # (token_id_int, logprobs_1d, source_label). source_label is one of
    # "init", "draft", "bonus", "verify" — used to bucket stats correctly
    # when the queue is drained.
    queue: Deque[Tuple[int, Any, str]] = field(default_factory=deque)

    # Cache for the MTP head (separate from gen_batch.prompt_cache).
    mtp_cache: Optional[List[Any]] = None

    # First input token of the next verify forward. Tracked as a 1-element
    # mx.array (uint32) so it can be concatenated with `draft_tok` cheaply.
    next_main: Optional[Any] = None

    # Draft logprobs (vocab,) needed by stochastic acceptance / residual sampling.
    draft_tok: Optional[Any] = None  # (1,) uint32
    draft_lp: Optional[Any] = None  # (vocab,) float
    # Filtered (sampler-applied) draft logprobs reused by the next cycle's
    # acceptance ratio + residual sampling. Mirrors PR 990's accept_lp,
    # adapted to oMLX's callable-sampler contract via metadata-introspection.
    # None when the sampler exposes no metadata (raw-lp fallback path).
    draft_accept_lp: Optional[Any] = None  # (vocab,) float
    # Host-side int copy of draft_tok. Cached at draft creation time so the
    # verify cycle can compare draft vs verify ids without a separate
    # GPU→CPU sync (`int(draft_tok.tolist()[0])` would force a stall).
    draft_id: int = -1

    # --- depth-k chained drafting (Qwen3.5/3.6 only) ---
    # chain=True routes decode through _run_verify_cycle_chain; False keeps
    # the PR-990 depth-1 legacy cycle.
    chain: bool = False
    depth: int = 1
    # head_clone=True runs speculative head steps on a per-cycle cache clone
    # (models whose head cache can't be exactly trimmed once rotated).
    head_clone: bool = False
    # Pending draft tokens for the next verify forward: (depth,) uint32 array.
    # Host-side ids are read in the verify cycle's single sync, not here.
    drafts: Optional[Any] = None
    # Per-draft raw logprob rows (vocab,) — emitted as the accepted drafts'
    # logprobs (PR 990 contract) — and sampler-filtered rows for stochastic
    # acceptance. Lazy arrays; only evaluated if a consumer touches them.
    draft_lps: List[Any] = field(default_factory=list)
    draft_accept_lps: List[Any] = field(default_factory=list)
    block_ids: List[int] = field(default_factory=list)
    block_drafts: Optional[Any] = None
    # MTP-head cache offset at cycle start. Chain entries beyond this offset
    # are speculative and trimmed at commit; committed history is re-appended
    # from verify-forward hidden rows so the head sees a dense, committed-only
    # timeline.
    hist_offset: int = 0
    # A consumed priming context proves this request's hidden capture works.
    head_history_primed: bool = False
    history_target: Optional[_prompt_priming._PrimePlan] = None
    # Cluster: this cycle's verify tokens already came from rank zero (batched cycle).
    cluster_inputs_shared: bool = False
    # Sampler for draft tokens (lazily resolved). For stochastic target
    # samplers this is a *sharper* distribution than the target (temp 0.6 /
    # top_p 0.95 / top_k 20) — the Leviathan/Chen acceptance ratio uses the
    # true draft distribution q, so any q keeps the output distribution
    # exact, and truncating the 1-layer head's noisy tail is what keeps
    # acceptance usable on high-entropy content (creative prose collapses to
    # ~10-20% with matched-temp drafts).
    draft_sampler: Optional[Any] = None
    # Adaptive depth controller (None = fixed depth). Chooses how many
    # drafts the next chain builds from rolling accept/latency estimates.
    controller: Optional[Any] = None

    # True while this state is a bounded re-entry probe after a performance
    # handoff. Correctness fallbacks and late-join handoffs do not set it.
    reentry_probe: bool = False

    # Boundary tokens need a one-row forward on a private cache.
    boundary_emit_pending: bool = False

    verify_front: Any | None = None
    draft_confidence: tuple | None = None

    # Context-copy proposer (greedy chain cycles), whether the pending drafts
    # came from it rather than the MTP head, and whether this cycle rebuilt
    # its index (a one-off host cost the depth controller must not time as
    # the window's).
    context_copy: Optional[Any] = None
    copy_drafts: bool = False
    copied_tail: int = 0
    depth_sizer: Any = None
    live_depth: Any = None
    verifies_alone: bool = True
    batch_rows: int = 1
    earlier_conf: Any = None
    copy_untimed: bool = False
    draft_untimed: bool = False
    shares_rows: bool = False

    # Accept-rate / throughput counters. Surfaced via logger.info on finish.
    stats: _MtpStats = field(default_factory=_MtpStats)


@dataclass
class _MtpBatchState:
    """Request-local Lightning MTP state for a continuous generation batch."""

    states: Dict[Any, _MtpState] = field(default_factory=dict)
    head: Optional[Any] = None
    shared_rows: list = field(default_factory=list)


# The existing depth controller decides whether a re-entry probe wins. This
# policy state only schedules retries; it deliberately does not duplicate the
# controller's acceptance and cycle-cost model.
_MTP_REENTRY_INITIAL_COOLDOWN_TOKENS = 128
_MTP_REENTRY_MAX_COOLDOWN_TOKENS = 4096


@dataclass
class _MtpParkState:
    """Per-sequence policy state for reversible performance parking.

    The MTP state is dropped so the standard decoder regains its pipelined
    fast path; prompt priming keeps the committed head history and records the
    parked tokens for the probe. This host-side record survives the handoff
    and admits a later MTP probe. It is keyed by uid because GenerationBatch
    objects are reused across requests.
    """

    uid: Any
    cooldown_tokens: int = _MTP_REENTRY_INITIAL_COOLDOWN_TOKENS
    tokens_remaining: int = _MTP_REENTRY_INITIAL_COOLDOWN_TOKENS

    def observe_standard(self) -> None:
        self.tokens_remaining = max(0, self.tokens_remaining - 1)

    def probe_ready(self) -> bool:
        return self.tokens_remaining <= 0 and not _prefill_activity_recent()

    def restart_after_failed_probe(self) -> None:
        self.cooldown_tokens = min(
            _MTP_REENTRY_MAX_COOLDOWN_TOKENS,
            self.cooldown_tokens * 2,
        )
        self.tokens_remaining = self.cooldown_tokens

    def defer_probe(self) -> None:
        """Yield a probe for a batch-shape handoff without penalizing it."""
        self.tokens_remaining = 0


def _mtp_park_state_for_batch(gen_batch: Any) -> Optional[_MtpParkState]:
    state = getattr(gen_batch, "_omlx_mtp_park_state", None)
    if state is None:
        return None
    uids = getattr(gen_batch, "uids", None) or ()
    if state.uid in uids:
        return state
    try:
        delattr(gen_batch, "_omlx_mtp_park_state")
    except AttributeError:
        pass
    return None


def _record_parked_standard_step(gen_batch: Any) -> None:
    state = _mtp_park_state_for_batch(gen_batch)
    if state is not None:
        state.observe_standard()


def _maybe_finish_mtp_reentry_probe(
    gen_batch: Any,
    state: _MtpState,
    *,
    was_warmup: bool,
) -> bool:
    """Clear the cooldown once the existing controller measures a win."""
    controller = state.controller
    if (
        not state.reentry_probe
        or controller is None
        or was_warmup
        or controller._warmup
        or controller.exit_streak != 0
    ):
        return False
    try:
        delattr(gen_batch, "_omlx_mtp_park_state")
    except AttributeError:
        pass
    state.reentry_probe = False
    logger.info("MTP[%s] re-entry probe succeeded", state.uid)
    return True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _has_xtc_sampler(gen_batch: Any) -> bool:
    samplers = getattr(gen_batch, "samplers", None)
    fallback = getattr(gen_batch, "fallback_sampler", None)
    for idx in range(len(gen_batch.uids)):
        sampler = _row_value(samplers, idx)
        if sampler is None:
            sampler = fallback
        if (
            getattr(sampler, "temp", 0.0) != 0.0
            and getattr(sampler, "xtc_probability", 0.0) > 0.0
        ):
            return True
    return False


def _resolve_sampler(gen_batch: Any):
    """Match ``GenerationBatch._step``'s per-sequence sampler resolution (batch=1)."""
    if gen_batch.samplers and gen_batch.samplers[0] is not None:
        return gen_batch.samplers[0]
    return gen_batch.fallback_sampler


def _is_greedy(gen_batch):
    sampler = _resolve_sampler(gen_batch)
    if sampler is not None:
        return getattr(sampler, "temp", 0.0) == 0.0
    return True


def _temperature_and_top_p(gen_batch) -> tuple[float, float] | None:
    if _is_greedy(gen_batch):
        return 0.0, 1.0
    sampler = _resolve_sampler(gen_batch)
    if getattr(sampler, "_mtp_sampling_logits", None) is None or sampler.min_p or sampler.top_k:
        return None
    return float(sampler.temp), sampler.top_p if 0 < sampler.top_p < 1 else 1.0


def _proc_list(gen_batch: Any) -> Optional[List[Any]]:
    if gen_batch.logits_processors and gen_batch.logits_processors[0]:
        return gen_batch.logits_processors[0]
    return None


def _has_grammar_processors(gen_batch: Any) -> bool:
    processors_by_seq = getattr(gen_batch, "logits_processors", None)
    if not processors_by_seq:
        return False
    try:
        from omlx.api.grammar import GrammarConstraintProcessor
    except Exception:
        return False
    return any(
        isinstance(proc, GrammarConstraintProcessor)
        for processors in processors_by_seq
        for proc in (processors or [])
    )


def _mtp_state_valid_for_batch(gen_batch: Any, state: Optional[_MtpState]) -> bool:
    """MTP state may only represent one uid in one current singleton slot."""
    if state is None:
        return False
    uids = getattr(gen_batch, "uids", None)
    return bool(uids is not None and len(uids) == 1 and uids[0] == state.uid)


def _drop_mtp_state(
    gen_batch: Any,
    reason: str,
    *,
    log_stats: bool = False,
) -> Optional[_MtpState]:
    """Delete attached MTP state, optionally surfacing stats for external finish.

    Deliberately does NOT drop the prompt-priming context: mlx-lm's insert
    flow routes every fresh singleton through ``extend()`` (donor merge),
    which drops MTP state defensively — but the priming context must survive
    that hop or activation always sees an unprimed cache. The context is
    released at activation (``take_primed``), on real multi-row merges
    (``patched_extend``), or with the cache itself at request end.
    """
    state = getattr(gen_batch, "_omlx_mtp_state", None)
    if state is None:
        return None
    if log_stats:
        try:
            _log_mtp_stats(
                getattr(state, "uid", "?"),
                state.stats,
                getattr(state, "_finish_reason", reason),
            )
        except Exception:
            pass
    try:
        delattr(gen_batch, "_omlx_mtp_state")
    except AttributeError:
        pass
    logger.debug("MTP state dropped: %s", reason)
    return state


def _drop_invalid_mtp_state(
    gen_batch: Any,
    reason: str,
    *,
    log_empty: bool = False,
) -> Optional[_MtpState]:
    """Drop state after a batch reshape unless ownership still matches."""
    state = getattr(gen_batch, "_omlx_mtp_state", None)
    if state is None:
        return None
    if _mtp_state_valid_for_batch(gen_batch, state):
        return state
    uids = getattr(gen_batch, "uids", None)
    return _drop_mtp_state(
        gen_batch,
        reason,
        log_stats=bool(log_empty and not uids),
    )


def _mtp_batch_state_valid_for_batch(
    gen_batch: Any, batch_state: Optional[_MtpBatchState]
) -> bool:
    if batch_state is None:
        return False
    uids = getattr(gen_batch, "uids", None)
    if not uids:
        return False
    return all(uid in batch_state.states for uid in uids)


def _drop_mtp_batch_state(
    gen_batch: Any,
    reason: str,
    *,
    log_stats: bool = False,
) -> Optional[_MtpBatchState]:
    batch_state = getattr(gen_batch, "_omlx_mtp_batch_state", None)
    if batch_state is None:
        return None
    from . import batched_head

    batched_head.flush(batch_state)
    if log_stats:
        for state in list(batch_state.states.values()):
            try:
                _log_mtp_stats(
                    getattr(state, "uid", "?"),
                    state.stats,
                    getattr(state, "_finish_reason", reason),
                )
            except Exception:
                pass
    try:
        delattr(gen_batch, "_omlx_mtp_batch_state")
    except AttributeError:
        pass
    logger.debug("MTP batch state dropped: %s", reason)
    return batch_state


def _drop_invalid_mtp_batch_state(
    gen_batch: Any,
    reason: str,
    *,
    old_uids: Optional[List[Any]] = None,
    log_empty: bool = False,
) -> Optional[_MtpBatchState]:
    batch_state = getattr(gen_batch, "_omlx_mtp_batch_state", None)
    if batch_state is None:
        return None
    from . import batched_head

    batched_head.flush(batch_state)
    uids = list(getattr(gen_batch, "uids", []) or [])
    if not uids:
        return _drop_mtp_batch_state(
            gen_batch,
            reason,
            log_stats=bool(log_empty),
        )

    keep = set(uids)
    removed = set(old_uids or []) - keep
    for uid in removed:
        state = batch_state.states.pop(uid, None)
        if state is not None and log_empty:
            try:
                _log_mtp_stats(uid, state.stats, reason)
            except Exception:
                pass
    batch_state.states = {
        uid: state for uid, state in batch_state.states.items() if uid in keep
    }
    if _mtp_batch_state_valid_for_batch(gen_batch, batch_state):
        if len(uids) == 1:
            state = gen_batch._omlx_mtp_state = batch_state.states[uids[0]]
            state.shares_rows = False
            _drop_mtp_batch_state(gen_batch, "filter-to-singleton")
            return None
        return batch_state
    return _drop_mtp_batch_state(gen_batch, reason)


def _row_value(values: Optional[List[Any]], idx: int, default: Any = None) -> Any:
    if values is None:
        return default
    try:
        if len(values) == 0:
            return default
        return values[idx]
    except Exception:
        return default


def _make_row_batch(
    gen_batch: Any,
    idx: int,
    *,
    prompt_cache: Optional[List[Any]] = None,
    state: Optional[_MtpState] = None,
) -> Any:
    if prompt_cache is None:
        prompt_cache = gen_batch.extract_cache(idx)

    next_tokens = getattr(gen_batch, "_next_tokens", None)
    next_logprobs = getattr(gen_batch, "_next_logprobs", None)
    row = SimpleNamespace(
        model=gen_batch.model,
        prefill_step_size=getattr(gen_batch, "prefill_step_size", 512),
        uids=[gen_batch.uids[idx]],
        group_size=len(gen_batch.uids),
        prompt_cache=prompt_cache,
        tokens=[gen_batch.tokens[idx]],
        samplers=[_row_value(getattr(gen_batch, "samplers", None), idx)],
        fallback_sampler=gen_batch.fallback_sampler,
        logits_processors=[
            _row_value(getattr(gen_batch, "logits_processors", None), idx, [])
        ],
        stop_sequences=[_row_value(getattr(gen_batch, "stop_sequences", None), idx)],
        max_tokens=[_row_value(getattr(gen_batch, "max_tokens", None), idx)],
        _next_tokens=next_tokens[idx : idx + 1] if next_tokens is not None else None,
        _next_logprobs=(
            [next_logprobs[idx]]
            if next_logprobs is not None and len(next_logprobs) > idx
            else []
        ),
        _token_context=[gen_batch._token_context[idx]],
        _num_tokens=[gen_batch._num_tokens[idx]],
        _matchers=[gen_batch._matchers[idx]],
    )
    if state is not None:
        row._omlx_mtp_state = state
    return row


def _live_cache_arrays(cache):
    live_arrays = getattr(cache, "live_arrays", None)
    return live_arrays() if live_arrays else getattr(cache, "state", None)


def _merge_row_caches(row_caches: List[List[Any]]) -> List[Any]:
    if not row_caches:
        return []
    merged = []
    for layer_idx in range(len(row_caches[0])):
        per_row = [cache[layer_idx] for cache in row_caches]
        merge = getattr(per_row[0], "merge", None)
        if not callable(merge):
            raise _MtpStepFallback(
                f"cache {type(per_row[0]).__name__} cannot merge row caches"
            )
        merged.append(merge(per_row))
    return merged


def _replace_cache_rows(
    gen_batch: Any,
    replacements: Dict[int, List[Any]],
) -> None:
    if not replacements:
        return
    row_caches = [
        list(replacements.get(idx) or gen_batch.extract_cache(idx))
        for idx in range(len(gen_batch.uids))
    ]
    keeps_old_rows = len(replacements) < len(row_caches)
    for layer_idx in range(len(row_caches[0])):
        (merged,) = _merge_row_caches([[row[layer_idx]] for row in row_caches])
        if keeps_old_rows:
            mx.eval(_live_cache_arrays(merged))
        gen_batch.prompt_cache[layer_idx] = merged
        for row in row_caches:
            row[layer_idx] = None


def _initial_batch_forward(gen_batch):
    from .fused_batch import _supports_batch_rollback

    host = getattr(gen_batch.model, "_language_model", None)
    activation_ok = getattr(
        _dspark_host(gen_batch.model), "mtp_batch_activation_ok", None
    )
    chain, _, head_clone = _resolve_mtp_chain_depth(gen_batch.model)
    if not (
        len(gen_batch.uids) > 1
        and chain
        and not head_clone
        and gen_batch._next_tokens is not None
        and not any(
            _row_value(gen_batch.logits_processors, i)
            for i in range(len(gen_batch.uids))
        )
        and (
            (
                getattr(host, "_omlx_mtp_batch_rollback", False)
                and all(_supports_batch_rollback(c) for c in gen_batch.prompt_cache)
            )
            or (
                callable(activation_ok)
                and activation_ok(gen_batch.prompt_cache, len(gen_batch.uids))
            )
        )
    ):
        return None
    # Validate the offset layout before advancing the shared target cache.
    offsets = _prompt_priming._row_offsets(gen_batch.prompt_cache, len(gen_batch.uids))
    if offsets is None:
        return None
    _set_batched_mrope_deltas(gen_batch, list(gen_batch.uids))
    logits, hidden, _, captured = _call_backbone_captured(
        gen_batch.model,
        gen_batch._next_tokens[:, None],
        gen_batch.prompt_cache,
        capture_layer_ids=_drafter_capture_ids(gen_batch.model),
    )
    _clear_rollback(gen_batch.prompt_cache)
    return logits, hidden, [offset + 1 for offset in offsets], captured


def _slice_captured(captured: Optional[List[Any]], idx: int) -> Optional[List[Any]]:
    if captured is None:
        return None
    return [layer[idx : idx + 1] for layer in captured]


def _prepare_mtp_batch_state_for_next(gen_batch: Any) -> Optional[_MtpBatchState]:
    """Return a valid row-wise MTP state, lazily initializing every row."""
    batch_state = getattr(gen_batch, "_omlx_mtp_batch_state", None)
    if _mtp_batch_state_valid_for_batch(gen_batch, batch_state):
        return batch_state

    replacements: Dict[int, List[Any]] = {}
    token_context_updates: Dict[int, Any] = {}
    states = dict(batch_state.states) if batch_state is not None else {}

    shared = _initial_batch_forward(gen_batch) if not states else None
    primed = []
    for idx, uid in enumerate(gen_batch.uids):
        if uid in states:
            continue
        row = _make_row_batch(
            gen_batch,
            idx,
            prompt_cache=gen_batch.prompt_cache if shared is not None else None,
        )
        _set_singleton_mrope_delta(row)
        if shared is None:
            _post_init_mtp(row)
        else:
            logits, hidden, offsets, captured = shared
            _post_init_mtp(
                row,
                verify_result=(
                    logits[idx : idx + 1],
                    hidden[idx : idx + 1],
                    None,
                    _slice_captured(captured, idx),
                ),
                priming_offset=offsets[idx],
            )
        state = getattr(row, "_omlx_mtp_state", None)
        if not _mtp_state_valid_for_batch(row, state):
            _drop_mtp_batch_state(gen_batch, "batch-post-init-invalid")
            return None
        states[uid] = state
        primed.append(f"uid={uid} primed={max(0, int(state.hist_offset) - 1)}")
        if shared is None:
            replacements[idx] = row.prompt_cache
        token_context_updates[idx] = row._token_context[0]

    _replace_cache_rows(gen_batch, replacements)
    for idx, token_context in token_context_updates.items():
        gen_batch._token_context[idx] = token_context

    batch_state = _MtpBatchState(states=states)
    gen_batch._omlx_mtp_batch_state = batch_state
    if hasattr(gen_batch, "_omlx_mtp_park_state"):
        # A singleton timing decision does not describe shared verification.
        del gen_batch._omlx_mtp_park_state
    logger.info(
        "Lightning MTP batch activated for %d sequences (%s)",
        len(gen_batch.uids),
        ", ".join(primed),
    )
    return batch_state


# One ParkMemory per live model object (keyed by id: models are dict-like
# modules; the weak reference keeps a reused id from inheriting verdicts).
_BATCH_PARK_MEMORY: Dict[int, Tuple[Any, Any]] = {}


def _batch_park_memory(model: Any):
    entry = _BATCH_PARK_MEMORY.get(id(model))
    if entry is None or entry[0]() is not model:
        entry = _BATCH_PARK_MEMORY[id(model)] = (weakref.ref(model), ParkMemory())
    return entry[1]


def _shared_verify_width(model: Any) -> int:
    """Rows one shared verify forward of an independent-verify host holds (0: none)."""
    for host in (model, getattr(model, "language_model", None), getattr(model, "_language_model", None)):
        rows = getattr(host, "mtp_shared_verify_rows", None) if host is not None else None
        if callable(rows):
            return int(rows())
    return 0


def _batch_policy_for_next(gen_batch: Any):
    policy = getattr(gen_batch, "_omlx_mtp_batch_policy", None)
    if policy is None or policy.uids != tuple(gen_batch.uids):
        memory = _batch_park_memory(gen_batch.model)
        if policy is not None:
            memory.retired(policy)
        chain, depth, _ = _resolve_mtp_chain_depth(gen_batch.model)
        width = _shared_verify_width(gen_batch.model)
        if chain and width:
            # Deeper blocks than one shared verify forward holds verify row by row.
            depth = max(1, min(depth, width // len(gen_batch.uids) - 1))
        depth = depth if chain else 1
        fixed = _mtp_depth_fixed(gen_batch.model)
        if _packs_rows(gen_batch):
            policy = StepPolicy(
                gen_batch.uids,
                depth,
                memory.costs,
                fixed=fixed,
            )
        else:
            policy = BatchPolicy(gen_batch.uids, depth, fixed=fixed)
        memory.seed(policy)
        gen_batch._omlx_mtp_batch_policy = policy
    return policy


def _reconcile_mtp_batch_to_standard(gen_batch: Any) -> bool:
    batch_state = getattr(gen_batch, "_omlx_mtp_batch_state", None)
    if batch_state is None:
        return True
    from . import batched_head

    batched_head.flush(batch_state)
    if not getattr(gen_batch, "uids", None):
        return True

    import mlx.core as mx

    row_caches: Dict[int, List[Any]] = {}
    next_tokens = []
    next_logprobs = []
    token_context_updates: Dict[int, Any] = {}

    try:
        if _feed_batch_mains_to_standard(gen_batch, batch_state):
            return True
        for idx, uid in enumerate(gen_batch.uids):
            state = batch_state.states.get(uid)
            if state is None:
                row_caches[idx] = gen_batch.extract_cache(idx)
                if getattr(gen_batch, "_next_tokens", None) is not None:
                    next_tokens.append(gen_batch._next_tokens[idx : idx + 1])
                if len(getattr(gen_batch, "_next_logprobs", [])) > idx:
                    next_logprobs.append(gen_batch._next_logprobs[idx])
                continue

            row = _make_row_batch(gen_batch, idx, state=state)
            if not _reconcile_mtp_to_standard(row, state):
                return False
            row_caches[idx] = [cache.extract(0) for cache in row.prompt_cache]
            next_tokens.append(row._next_tokens)
            next_logprobs.extend(row._next_logprobs)
            token_context_updates[idx] = row._token_context[0]

        if row_caches:
            _replace_cache_rows(gen_batch, row_caches)
        if next_tokens:
            gen_batch._next_tokens = mx.concatenate(next_tokens)
            gen_batch._next_logprobs = next_logprobs
        for idx, token_context in token_context_updates.items():
            gen_batch._token_context[idx] = token_context
        return True
    except Exception as exc:
        logger.warning("MTP batch reconcile failed: %s", exc)
        return False


def _emit_first_token(gen_batch: Any) -> Optional[List[Any]]:
    """Stream the token sampled from the prompt; the next call starts drafting."""
    if (
        getattr(gen_batch, "_omlx_mtp_state", None) is not None
        or gen_batch._num_tokens[0] != 0
        # Only MTP init publishes the prefix snapshot.
        or gen_batch.max_tokens[0] <= 1
        or _cluster_mtp(gen_batch.model) is not None
    ):
        return None
    # A boundary snapshot needs this token in the cache.
    if _first_token_ends_a_block(gen_batch.model, gen_batch.tokens[0]):
        return None
    result = _emit_response(
        gen_batch, int(gen_batch._next_tokens.item()), gen_batch._next_logprobs[0]
    )
    if result[0].finish_reason is None:
        gen_batch._omlx_first_token_sent = gen_batch.uids[0]
    return result


def _prepare_mtp_state_for_next(gen_batch: Any) -> Optional[_MtpState]:
    """Return a valid singleton MTP state, lazily initializing if needed."""
    state = getattr(gen_batch, "_omlx_mtp_state", None)
    if _mtp_state_valid_for_batch(gen_batch, state):
        return state
    if state is not None:
        _drop_mtp_state(gen_batch, "stale-owner")

    park_state = _mtp_park_state_for_batch(gen_batch)
    _set_singleton_mrope_delta(gen_batch)
    _post_init_mtp(gen_batch)
    state = getattr(gen_batch, "_omlx_mtp_state", None)
    if not _mtp_state_valid_for_batch(gen_batch, state):
        _drop_mtp_state(gen_batch, "post-init-invalid")
        return None

    # Eligibility already admitted this parked singleton. Mark the fresh
    # state unconditionally so a prefill arriving between the two checks
    # cannot strand the cooldown marker beside a normal MTP state.
    if park_state is not None:
        state.reentry_probe = True
        logger.info(
            "MTP[%s] re-entry probe started after %d standard tokens",
            state.uid,
            park_state.cooldown_tokens,
        )

    logger.info(
        "MTP path activated for uid=%s (model has mtp_forward, batch=1, primed=%d)",
        state.uid,
        max(0, int(getattr(state, "hist_offset", 0)) - 1),
    )
    return state


def _set_singleton_mrope_delta(gen_batch: Any) -> None:
    """Mirror scheduler._step's per-uid mRoPE setup for direct MTP forwards."""
    model = getattr(gen_batch, "model", None)
    uids = getattr(gen_batch, "uids", None)
    if (
        model is not None
        and getattr(model, "_uses_mrope", False)
        and getattr(model, "_uid_rope_deltas", None)
        and uids
        and len(uids) == 1
        and hasattr(model, "set_batch_rope_deltas")
    ):
        import mlx.core as mx

        delta = model._uid_rope_deltas.get(uids[0], 0.0)
        # uid-aware seam keeps a text-proven request on Qwen4's rank-two
        # positions for the verify window (gathered-QSA eligibility).
        step_setter = getattr(type(model), "set_step_rope_deltas", None)
        if callable(step_setter):
            step_setter(model, mx.array([delta]), list(uids))
        else:
            model.set_batch_rope_deltas(mx.array([delta]))


def _rebuild_singleton_cache(model: Any) -> Optional[List[Any]]:
    """Build a fresh cache through the same merge path as prompt processing."""
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.scheduler import _patched_merge_caches

    try:
        return _patched_merge_caches([make_prompt_cache(model)])
    except Exception as exc:
        logger.warning("MTP reconcile: cache rebuild unavailable: %s", exc)
        return None


def _reconcile_mtp_to_standard(gen_batch: Any, state: _MtpState) -> bool:
    """Rewind a to-be-dropped MTP singleton into a standard-resumable state.

    The MTP path never maintains mlx-lm's ``_next_tokens`` — it streams tokens
    from ``state.queue`` and advances the shared cache speculatively, and the
    GatedDeltaNet rollback snapshot is cleared on accept, so a partial rollback
    at an arbitrary drop point is not reliable. Instead, rebuild the cache by
    re-prefilling exactly the already-streamed tokens (``gen_batch.tokens[0]``)
    into a fresh cache (which deterministically reconstructs every layer state,
    KV and SSM), then set ``_next_tokens`` to the correct next-to-emit token:

    - if ``state.queue`` is non-empty, ``queue[0]`` is the correct, not-yet-
      streamed next token — reuse it (and its logprobs). The rest of the queue
      is discarded; standard decode re-derives those positions.
    - otherwise (cycle boundary) sample from the re-prefill's last-position
      logits, exactly as a standard ``_step`` would after feeding ``tokens[-1]``.

    Leaves ``tokens[0]`` / ``_num_tokens[0]`` untouched (they already reflect
    streamed tokens), so there is no duplicated or skipped token. Returns False
    when reconcile cannot be done safely; callers must stop decoding.
    """
    import mlx.core as mx

    tokens = gen_batch.tokens[0] if getattr(gen_batch, "tokens", None) else None
    if not tokens:
        return False
    started = time.perf_counter()
    try:
        new_cache = _rebuild_singleton_cache(gen_batch.model)
        if new_cache is None:
            return False
        procs = _proc_list(gen_batch)
        _set_singleton_mrope_delta(gen_batch)
        tok_arr = _ensure_uint32(mx.array(list(tokens)))
        # Bound each rebuild forward by the owning generator's prefill size.
        step = int(getattr(gen_batch, "prefill_step_size", 0) or 0) or 512
        total = int(tok_arr.shape[0])
        logits = None
        # Inherits the per-engine stream from the enclosing BatchGenerator context.
        for start in range(0, total, step):
            # Committed history needs no per-token speculative rollback states.
            logits = gen_batch.model(
                tok_arr[None, start : start + step], cache=new_cache
            )
            if start + step < total:
                mx.eval(logits)
        last_logits = logits[:, -1, :]  # (1, vocab) — dist after tokens[-1]

        if state.queue:
            next_id, next_lp_1d, _src = state.queue[0]
            next_tok = mx.array([int(next_id)], dtype=mx.uint32)
            next_lp = next_lp_1d
        else:
            prev_buf = (
                mx.array(list(tokens), dtype=mx.int32) if procs is not None else None
            )
            ll = _apply_processors(procs, prev_buf, last_logits)
            next_lp_2d = _logprobs(ll)
            next_tok = _ensure_uint32(_resolve_sampler(gen_batch)(next_lp_2d))
            next_tok, seed = _cluster_shared_token(gen_batch, next_tok)
            if seed is not None:
                mx.random.seed(seed)
            next_lp = next_lp_2d.squeeze(0)

        mx.eval(next_tok)
        _clear_rollback(new_cache)
        gen_batch.prompt_cache = new_cache
        gen_batch._next_tokens = next_tok
        gen_batch._next_logprobs = [next_lp]
        if procs is not None:
            from mlx_lm.models.cache import TokenBuffer

            gen_batch._token_context[0] = TokenBuffer(list(tokens))
        logger.info(
            "MTP reconciled to standard on reshape (uid=%s tokens=%d chunks=%d "
            "queue=%d, %.2fs)",
            getattr(state, "uid", "?"),
            len(tokens),
            -(-total // step),
            len(state.queue),
            time.perf_counter() - started,
        )
        return True
    except Exception as exc:
        logger.warning("MTP reconcile failed: %s", exc)
        return False


def _apply_processors(processors, prev_tokens, logits_2d):
    if not processors:
        return logits_2d
    for proc in processors:
        logits_2d = proc(prev_tokens, logits_2d)
    return logits_2d


def _live_processors(procs, positions: int):
    """Processors that can change logits within the next ``positions`` calls."""
    if not procs:
        return procs
    live = [
        p for p in procs if not (hasattr(p, "inert_for") and p.inert_for(positions))
    ]
    return live or None


class _HostTokens:
    """Token history with host ints past ``base``, where processors read new tokens."""

    def __init__(self, base: int, tail: List[int]):
        self._base = base
        self._tail = tail

    def __len__(self) -> int:
        return self._base + len(self._tail)

    def __getitem__(self, i: int) -> int:
        if i < self._base:
            raise IndexError(f"position {i} precedes the host tail at {self._base}")
        return self._tail[i - self._base]


def _advance_processors(procs, base: int, emitted: List[int]) -> None:
    """Advance inert processors one call per emitted token, as the verify rows would."""
    for j in range(len(emitted)):
        history = _HostTokens(base, emitted[: j + 1])
        for proc in procs:
            proc(history, None)


def _snap_snapshotable(procs):
    """Checkpoint state of processors exposing ``snapshot_state`` (budget).

    Returns ``None`` when no processor supports position-keyed rewind, so
    callers can skip the restore unconditionally (the DSpark path applies
    processors to speculative draft positions; only the budget processor
    tracks position-sensitive mutable state today).
    """
    if not procs:
        return None
    snaps = [p.snapshot_state() for p in procs if hasattr(p, "snapshot_state")]
    return snaps or None


def _restore_snapshotable(procs, snaps) -> None:
    """Rewind processors previously checkpointed by :func:`_snap_snapshotable`."""
    if not procs or not snaps:
        return
    it = iter(snaps)
    for p in procs:
        if hasattr(p, "restore_state"):
            try:
                p.restore_state(next(it))
            except StopIteration:
                return


def _logprobs(logits_2d):
    import mlx.core as mx

    return logits_2d - mx.logsumexp(logits_2d, axis=-1, keepdims=True)


# Serial greedy decoding (mlx-lm ``GenerationBatch._step``) samples
# ``logits - logsumexp(logits)`` in the logits dtype, so its argmax runs over
# rounded log-probabilities: once a logit is below half the logsumexp the
# bf16 subtraction is inexact, two adjacent logits can land on one
# log-probability, and the tie goes to the lower token id. Verify rows take
# the same argmax so greedy MTP output equals MTP-off output.
def _greedy_targets(logprobs):
    """Greedy tokens of verify rows, as the serial greedy sampler picks them."""
    import mlx.core as mx

    return mx.argmax(logprobs, axis=-1).astype(mx.int32)


def _accept_lp_for(sampler, lp):
    """Reproduce the sampler's filter+temperature pipeline on `lp` so the
    acceptance ratio (and residual distribution) match the distribution the
    sampler actually drew from.

    Reads sampling params off the callable as function attributes (set by
    ``omlx.utils.sampling.make_sampler``). For samplers without metadata —
    e.g. mlx-lm stock callables, fallback samplers — returns `lp` unchanged
    so behavior matches the pre-PR-990 raw-lp acceptance.
    """
    import mlx.core as mx

    from omlx.utils.sampling import (
        apply_min_p,
        apply_top_k,
        apply_top_p,
        apply_top_p_top_k,
    )

    fused_density = getattr(sampler, "_mtp_sampling_density", None)
    if callable(fused_density):
        top_k = int(getattr(sampler, "top_k", 0) or 0)
        if 0 < top_k < lp.shape[-1]:
            return fused_density(lp)

    temp = float(getattr(sampler, "temp", 0.0) or 0.0)
    if temp == 0.0:
        # Greedy / unknown sampler — raw lp is the acceptance distribution.
        return lp

    out = lp
    top_p = float(getattr(sampler, "top_p", 0.0) or 0.0)
    min_p = float(getattr(sampler, "min_p", 0.0) or 0.0)
    top_k = int(getattr(sampler, "top_k", 0) or 0)
    if 0.0 < top_p < 1.0 and top_k > 0 and min_p == 0.0:
        out = apply_top_p_top_k(out, top_p, top_k)
    else:
        if 0.0 < top_p < 1.0:
            out = apply_top_p(out, top_p)
        if min_p != 0.0:
            min_keep = int(getattr(sampler, "min_tokens_to_keep", 1) or 1)
            out = apply_min_p(out, min_p, min_keep)
        if top_k > 0:
            out = apply_top_k(out, top_k)

    # Temperature scale + renormalize so the output is a proper logprob
    # distribution that can be indexed by token id for the acceptance check.
    scaled = (out * (1.0 / temp)).astype(mx.float32)
    return scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)


def _sample_draft_with_logprobs(sampler, lp):
    shared = getattr(sampler, "sample_with_logprobs", None)
    if shared is not None:
        return shared(lp)
    return sampler(lp), _accept_lp_for(sampler, lp)


def _sample_draft_sparse(sampler, logits, top_k: int):
    """``sample_with_logprobs`` on the ``top_k`` support only.

    Returns the token, the candidate ids and their draft log-densities. The
    filters match ``apply_top_p_top_k`` on full-vocab log-probabilities, so
    the distribution equals the dense one restricted to its support.
    """
    import mlx.core as mx

    top_p = float(getattr(sampler, "top_p", 0.0) or 0.0)
    temp = float(sampler.temp)
    ids, vals = fused_topk_logprobs(logits, top_k)
    if 0.0 < top_p < 1.0:
        probs = mx.exp(vals)
        vals = mx.where(mx.cumsum(probs, axis=-1) - probs < top_p, vals, -float("inf"))
    if sampler.min_p > 0.0:
        vals = mx.where(vals < vals[:, :1] + math.log(sampler.min_p), -mx.inf, vals)
    scaled = vals * (1.0 / temp)
    pick = mx.random.categorical(scaled)
    token = mx.take_along_axis(ids, pick[:, None], axis=-1).reshape(-1)
    logq = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
    return token, ids.reshape(-1).astype(mx.int32), logq


_COARSE_GREEDY_CANDIDATES = 128
_COARSE_SAMPLED_CANDIDATES = 256
_COARSE_SAMPLE_WIDTH = 64
_COARSE_MAX_BATCH = 4
_COARSE_MIN_VOCAB = 65536
_COARSE_HEADS: Dict[int, Any] = {}
_DENSE_RESCORE_KERNEL: Any = None


def _leading_row_view(weight: Any) -> Any:
    """Return ``weight[:1]`` if it aliases ``weight`` at offset 0, else None."""
    import mlx.core as mx

    view = weight[:1]
    mx.eval(view)
    whole_u16 = weight.view(mx.uint16)
    first_u16 = view.view(mx.uint16)
    whole_mv, first_mv = memoryview(whole_u16), memoryview(first_u16)
    if (
        whole_mv.c_contiguous
        and first_mv.c_contiguous
        and np.frombuffer(first_mv, dtype=np.uint8).ctypes.data
        == np.frombuffer(whole_mv, dtype=np.uint8).ctypes.data
    ):
        return view
    return None


def _dense_rescore(h_row: Any, head: Any, ids: Any, w_view: Any) -> Any:
    """Exact dot products for selected dense lm_head rows without binding the full matrix."""
    import mlx.core as mx

    global _DENSE_RESCORE_KERNEL
    flat_ids = ids.reshape(-1)
    if (
        w_view is None
        or head.weight.shape[1] % 128 != 0
        or h_row.shape[0] != 1
        or mx.default_device() != mx.gpu
    ):
        return (h_row @ head.weight[flat_ids].T).astype(mx.float32)
    if _DENSE_RESCORE_KERNEL is None:
        _DENSE_RESCORE_KERNEL = mx.fast.metal_kernel(
            name="omlx_mtp_dense_lm_head_rescore",
            input_names=["h", "w", "ids"],
            output_names=["out"],
            source="""
                const uint row = threadgroup_position_in_grid.y;
                const uint lane = thread_index_in_simdgroup;
                const size_t vocab_row = size_t(ids[row]);
                const device T* wr = w + vocab_row * size_t(K);
                float acc = 0.0f;
                for (int j = int(lane) * 4; j < K; j += 128) {
                  acc += float(h[j]) * float(wr[j]);
                  acc += float(h[j + 1]) * float(wr[j + 1]);
                  acc += float(h[j + 2]) * float(wr[j + 2]);
                  acc += float(h[j + 3]) * float(wr[j + 3]);
                }
                acc = simd_sum(acc);
                if (lane == 0) {
                  out[row] = float(static_cast<T>(acc));
                }
            """,
        )
    k = int(head.weight.shape[1])
    m = int(flat_ids.shape[0])
    dtype = head.weight.dtype
    h_in = h_row if h_row.dtype == dtype else h_row.astype(dtype)
    return _DENSE_RESCORE_KERNEL(
        inputs=[h_in, w_view, flat_ids],
        template=[("T", dtype), ("K", k)],
        grid=(32, m, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, m)],
        output_dtypes=[mx.float32],
    )[0]


@cache
def _draft_winner():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_draft_winner",
        input_names=["ids", "logits"],
        output_names=["token", "confidence"],
        source="""
            const uint lane = thread_index_in_simdgroup;
            float peak = -INFINITY;
            uint first_nan = N;
            for (uint j = lane; j < N; j += 32) {
                const float value = logits[j];
                if (isnan(value)) first_nan = min(first_nan, j);
                peak = max(peak, value);
            }
            peak = simd_max(peak);
            first_nan = simd_min(first_nan);
            uint best = N;
            float sum = 0;
            for (uint j = lane; j < N; j += 32) {
                const float value = logits[j];
                if (value == peak) best = min(best, j);
                sum += metal::fast::exp(value - peak);
            }
            // MLX argmax returns the first NaN or the first tied maximum.
            const bool nan = first_nan < N;
            const uint winner = nan ? first_nan : simd_min(best);
            sum = simd_sum(sum);
            if (lane == 0) {
                token[0] = ids[winner];
                confidence[0] = !nan && isfinite(sum) ? 1.0f / sum : 0.0f;
            }
        """,
    )


def _can_predict_prefix(batch, state, allow_sampling=False):
    ctrl = state.controller
    if (
        type(ctrl) is not _DepthController
        or ctrl.cur not in (1, 2, 3)
        or ctrl._warmup
        or ctrl.probe_left
        or state.reentry_probe
        or state.copy_drafts
        or state.head_clone
        or state.depth_sizer is not None
        or state.shares_rows
        or not state.verifies_alone
        or state.batch_rows != 1
        or len(batch.uids) != 1
        or batch.uids[0] != state.uid
        or (not allow_sampling and not _is_greedy(batch))
        or _proc_list(batch)
        or _cluster_mtp(batch.model) is not None
        or not state.mtp_cache
        or len(state.mtp_cache) != 1
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
    ):
        return False
    lang = _mtp_language_model(batch.model)
    return (
        type(lang).__module__ == "mlx_vlm.models.qwen4_exp.language"
        and type(state.mtp_cache[0]).__name__ == "QSAKVCache"
        and _head_vocab(lang.lm_head) >= _COARSE_GREEDY_CANDIDATES
        and lang.ple_gathers_ahead()
    )


def _likely_prefix(confidence):
    # A length j below the full depth needs j matches and a miss at j+1.
    surviving, best, predicted = 1.0, 0.0, 0
    values = confidence.tolist()
    for j, prob in enumerate(values):
        mass = surviving * (1.0 - prob)
        if mass > best:
            predicted, best = j, mass
        surviving *= prob
    return len(values) if surviving >= best else predicted


class _CoarseDraftHead:
    """MTP chain head that rescores a few coarse candidates per step."""

    def __init__(self, lang, mtp, coarse, w_view=None):
        self.lang = lang
        self.mtp = mtp
        self.coarse = coarse
        self._w_view = w_view

    def hidden(self, hidden_states, tokens, cache):
        """The head's ``(logits source, chain hidden)``.

        Qwen4 heads return both; its mixer folds the hyper streams for the logits.
        """
        out = self.mtp(hidden_states, tokens, self.lang.model.embed_tokens, cache)
        return out if isinstance(out, tuple) else (out, out)

    def _candidate_logits(self, h, k: int):
        import mlx.nn as nn

        head = self.lang.lm_head
        h_row = h[:, -1, :]
        rows = int(h_row.shape[0])
        bits, meta = self.coarse
        approx = draft_scan(h_row.astype(mx.float32)[None, :, :], bits, meta)
        ids = top_k_indices_wide(approx, k)
        if type(head) is nn.Linear:
            if rows == 1:
                exact = _dense_rescore(h_row, head, ids, self._w_view)
            else:
                gathered = head.weight[ids.reshape(-1)].reshape(rows, k, -1)
                exact = (
                    (h_row[:, None, :] @ mx.swapaxes(gathered, -1, -2))
                    .reshape(rows, k)
                    .astype(mx.float32)
                )
        else:
            parts = _head_rows(head, ids.reshape(-1))
            if rows > 1:
                parts = [part.reshape(rows, k, -1) for part in parts]
                x_in = h_row[:, None, :]
            else:
                x_in = h_row
            exact = (
                mx.quantized_matmul(
                    x_in,
                    *parts,
                    transpose=True,
                    group_size=head.group_size,
                    bits=head.bits,
                )
                .reshape(rows, k)
                .astype(mx.float32)
            )
        return ids, exact

    def candidates(self, h):
        """Vocab ids ``(B, 64)`` and their log-probabilities for hidden ``h``.

        The candidates normalize among themselves: the coarse logits are too
        narrow to estimate the vocabulary's normalizer.
        """
        ids, exact = self._candidate_logits(h, _COARSE_SAMPLED_CANDIDATES)
        keep = top_k_indices(exact, _COARSE_SAMPLE_WIDTH)
        ids = mx.take_along_axis(ids, keep, axis=-1)
        exact = mx.take_along_axis(exact, keep, axis=-1)
        return ids, exact - mx.logsumexp(exact, axis=-1, keepdims=True)

    def greedy_token(self, h, confidence=None):
        """Exact argmax token among the coarse candidates for hidden ``h``."""
        ids, exact = self._candidate_logits(h, _COARSE_GREEDY_CANDIDATES)
        if (
            confidence is not None
            and ids.size == exact.size == _COARSE_GREEDY_CANDIDATES
        ):
            token, score = _draft_winner()(
                inputs=[ids, exact],
                template=[("N", _COARSE_GREEDY_CANDIDATES)],
                grid=(32, 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(1,), (1,)],
                output_dtypes=[mx.uint32, mx.float32],
            )
            confidence.append(score)
            return token
        best = mx.argmax(exact, axis=-1, keepdims=True)
        return mx.take_along_axis(ids, best, axis=-1).reshape(-1)


def _head_rows(head, rows):
    """Weight, scales and biases of lm_head rows, also from M5's packed layout."""
    gather = getattr(head, "quantized_rows", None)
    if gather is not None:
        return gather(rows)
    return head.weight[rows], head.scales[rows], head.biases[rows]


def _head_vocab(head) -> int:
    return int(getattr(head, "output_dims", 0) or head.weight.shape[0])


def _mtp_language_model(model):
    for name in ("_language_model", "language_model"):
        inner = getattr(model, name, None)
        if inner is not None:
            return inner
    return model


def _mtp_module(lang):
    get = getattr(lang, "get_mtp_module", None)
    return get() if callable(get) else getattr(lang, "mtp", None)


def _drafts_before_commit(model) -> bool:
    lang = _mtp_language_model(model)
    forward = getattr(type(lang), "mtp_forward", None)
    return bool(
        getattr(forward, "_omlx_head_cache_only", False)
        or getattr(lang, "_omlx_mtp_head_cache_only", False)
    )


def _chain_tail_caches(model, mtp_cache):
    """Tail views of the head's KV caches, or None when the head cannot use them."""
    from mlx_lm.models.cache import KVCache

    from ..qwen35_verify_sdpa_split import ChainKVCache, install_chain_attention

    own = getattr(_mtp_language_model(model), "mtp_chain_caches", None)
    if callable(own):
        return own(mtp_cache)
    if not _drafts_before_commit(model) or not mtp_cache:
        return None
    layers = getattr(getattr(_mtp_language_model(model), "mtp", None), "layers", [])
    if len(layers) != len(mtp_cache) or not all(
        type(c) is KVCache and c.keys is not None for c in mtp_cache
    ):
        return None
    if not all(install_chain_attention(type(layer.self_attn)) for layer in layers):
        return None
    return [ChainKVCache(c) for c in mtp_cache]


# ``_sample_draft_sparse`` over at most 64 candidate log-probabilities in one
# simdgroup: rank by (value desc, index asc), keep top_k, cut at top_p on the
# given probabilities, then scale by 1/temp and draw by inverse CDF.
_CANDIDATE_SAMPLE_SOURCE = """
    uint lane = thread_index_in_simdgroup;
    threadgroup float sv[64];
    threadgroup int si[64];
    float v[2];
    for (int h = 0; h < 2; ++h) {
        int idx = int(lane) + h * 32;
        v[h] = idx < M ? lp[idx] : -INFINITY;
    }
    for (int h = 0; h < 2; ++h) {
        int idx = int(lane) + h * 32;
        int rank = 0;
        for (int j = 0; j < 64; ++j) {
            float o = simd_shuffle(v[j / 32], ushort(j % 32));
            rank += (j < M && (o > v[h] || (o == v[h] && j < idx))) ? 1 : 0;
        }
        if (idx < M && rank < TOPK) {
            sv[rank] = v[h];
            si[rank] = idx;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    bool live = int(lane) < min(TOPK, M);
    float x = live ? sv[lane] : -INFINITY;
    int id = live ? si[lane] : 0;
    if (TOP_P_ON) {
        float p = live ? exp(x) : 0.0f;
        if (!(simd_prefix_exclusive_sum(p) < params[0]))
            x = -INFINITY;
    }
    float scaled = x * params[1];
    float m = simd_max(scaled);
    float e = scaled == -INFINITY ? 0.0f : exp(scaled - m);
    float total = simd_sum(e);
    float q = scaled == -INFINITY ? -INFINITY : scaled - m - log(total);
    float cdf = simd_prefix_inclusive_sum(e) / total;
    int first = simd_min((e > 0.0f && cdf > params[2]) ? int(lane) : 32);
    int last = simd_max(e > 0.0f ? int(lane) : -1);
    int pick = first < 32 ? first : last;
    if (int(lane) < TOPK) {
        ids[lane] = id;
        logq[lane] = q;
    }
    int chosen = simd_shuffle(id, ushort(pick));
    if (lane == 0)
        token[0] = chosen;
"""
_CANDIDATE_SAMPLE_KERNEL = None


def _sample_candidates_fused(sampler, lp, top_k: int):
    """``_sample_draft_sparse`` for ``(1, M)`` log-probs, M <= 64, top_k <= 32."""
    import mlx.core as mx

    global _CANDIDATE_SAMPLE_KERNEL
    if _CANDIDATE_SAMPLE_KERNEL is None:
        _CANDIDATE_SAMPLE_KERNEL = mx.fast.metal_kernel(
            name="omlx_mtp_candidate_sample",
            input_names=["lp", "params"],
            output_names=["token", "ids", "logq"],
            source=_CANDIDATE_SAMPLE_SOURCE,
        )
    top_p = float(getattr(sampler, "top_p", 0.0) or 0.0)
    params = mx.concatenate(
        [
            mx.array([top_p, 1.0 / float(sampler.temp)], dtype=mx.float32),
            mx.random.uniform(shape=(1,)),
        ]
    )
    token, ids, logq = _CANDIDATE_SAMPLE_KERNEL(
        inputs=[lp.reshape(-1).astype(mx.float32), params],
        template=[
            ("M", int(lp.shape[-1])),
            ("TOPK", int(top_k)),
            ("TOP_P_ON", int(0.0 < top_p < 1.0)),
        ],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1,), (top_k,), (top_k,)],
        output_dtypes=[mx.int32, mx.int32, mx.float32],
    )
    return token, ids, logq[None]


def _quantize_mtp_fc(mtp) -> None:
    """Store a dense MTP input projection at 4 bits.

    Checkpoints keep it in bf16; at 4 bits the head's first-step acceptance
    is unchanged on code and Korean text and each draft step reads 76 MB less.
    """
    import mlx.core as mx
    import mlx.nn as nn

    fc = getattr(mtp, "fc", None)
    if (
        type(fc) is not nn.Linear
        or "bias" in fc
        or fc.weight.dtype not in (mx.bfloat16, mx.float16)
        or fc.weight.shape[1] % 64
    ):
        return
    mtp.fc = nn.QuantizedLinear.from_linear(fc, group_size=64, bits=4)
    mx.eval(mtp.fc.parameters())


def _coarse_draft_head(model, *, greedy=False) -> _CoarseDraftHead | None:
    import mlx.core as mx
    import mlx.nn as nn

    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None

    lang = _mtp_language_model(model)
    head = getattr(lang, "lm_head", None)
    mtp = _mtp_module(lang)
    forward = getattr(type(lang), "mtp_forward", None)
    is_quantized = (
        isinstance(head, nn.QuantizedLinear) or hasattr(head, "quantized_rows")
    ) and getattr(head, "mode", "affine") == "affine"
    is_dense = type(head) is nn.Linear and head.weight.dtype in (
        mx.bfloat16,
        mx.float16,
    )
    if (
        not (
            getattr(forward, "_omlx_lm_head_logits", False)
            or (greedy and getattr(lang, "_omlx_mtp_greedy_coarse", False))
        )
        or mtp is None
        or getattr(getattr(lang, "args", None), "tie_word_embeddings", True)
        or not (is_quantized or is_dense)
        or "bias" in head
        or _head_vocab(head) < _COARSE_MIN_VOCAB
    ):
        return None
    cached = _COARSE_HEADS.get(id(head))
    if cached is None:
        if is_dense:
            width = head.weight.shape[1]
        elif isinstance(head, nn.QuantizedLinear):
            width = head.scales.shape[1] * head.group_size
        else:
            width = head.input_dims
        rows = _head_vocab(head)
        if width % DRAFT_SCAN_GROUP or width // 32 > 1024 or rows % 4:
            return None
        _quantize_mtp_fc(mtp)
        chunks = []
        for start in range(0, rows, 4096):
            end = min(rows, start + 4096)
            if is_dense:
                weight = head.weight[start:end]
            else:
                weight = mx.dequantize(
                    *_head_rows(head, mx.arange(start, end)),
                    group_size=head.group_size,
                    bits=head.bits,
                )
            chunk = draft_scan_rows(weight)
            mx.eval(chunk)
            chunks.append(chunk)
        coarse = tuple(
            mx.concatenate([chunk[i] for chunk in chunks], axis=0) for i in range(2)
        )
        mx.eval(coarse)
        w_view = _leading_row_view(head.weight) if is_dense else None
        cached = (coarse, w_view)
        _COARSE_HEADS[id(head)] = cached
        # The copy lives as long as its model.
        weakref.finalize(head, _COARSE_HEADS.pop, id(head), None)
    coarse, w_view = cached
    return _CoarseDraftHead(lang, mtp, coarse, w_view=w_view)


def _trim_token_buffer(gen_batch: Any, n: int) -> None:
    """Shrink ``_token_context[0]`` by ``n`` (mirrors PR 990 ``prev[:-n]``)."""
    if n <= 0:
        return
    procs = _proc_list(gen_batch)
    if procs is None:
        return
    buf = gen_batch._token_context[0]
    buf._size = max(0, buf._size - n)


def _restore_or_trim_caches(prompt_cache: List[Any]) -> bool:
    """Roll back one token from each layer cache after a draft rejection.

    SSM / linear-attention layers expose ``rollback_state`` populated by the
    patched ``GatedDeltaNet.__call__``; we restore that snapshot. Standard
    KV cache layers (full-attention) expose ``trim`` and ``is_trimmable``;
    we trim by 1. Layers that support neither cause the entire MTP step to
    fall back to the standard path.

    All layers are checked before anything is mutated: a partial rollback
    (early layers trimmed, a later layer refusing) leaves per-layer KV
    lengths desynchronised by one position and corrupts every subsequent
    forward (the shared attention mask is built from the first layer's
    cache, so the mismatch surfaces as a broadcast error on DeepSeek-V4
    compressed-attention layers).
    """
    for c in prompt_cache:
        if getattr(c, "rollback_state", None) is not None:
            # A draft stash marks the chain-path *pre-forward* snapshot
            # semantics (qwen35_model unsplit verify); restoring it here
            # would drop the confirmed token too. Only mtp_partial_rollback
            # knows how to replay it — refuse so the caller falls back.
            if getattr(c, "_mtp_draft_stash", None) is not None:
                return False
            continue
        if hasattr(c, "is_trimmable") and c.is_trimmable():
            continue
        return False
    for c in prompt_cache:
        rollback = getattr(c, "rollback_state", None)
        if rollback is not None:
            conv_snap, ssm_snap = rollback
            c[0] = conv_snap
            c[1] = ssm_snap
            c.rollback_state = None
            continue
        c.trim(1)
    return True


def _rollback_after_reject(
    model: Any,
    prompt_cache: List[Any],
    gdn_states: Optional[list],
    accepted: int = 0,
    block_size: int = 2,
) -> bool:
    """Roll back per-layer cache state after a rejected MTP draft token.

    Two mechanisms are supported, dispatched on the model's capability:

    1. **mlx-vlm path** — when the model exposes ``rollback_speculative_cache``
       (Qwen3.5 LanguageModel ships with it upstream) AND ``gdn_states`` is
       populated, we delegate to that method. It batches the per-layer SSM
       replay into a single ``gated_delta_update`` call and trims KV
       caches by ``block_size - (accepted + 1)``. The backbone forward was
       run with both confirmed and draft tokens; the rollback replays only
       the accepted prefix through the original pre-update state.

    2. **mlx-lm path** (PR 990) — per-layer ``cache.rollback_state`` snapshot
       written by the patched ``GatedDeltaNet.__call__`` during the
       confirmed/draft split. We restore the snapshot for SSM layers and
       trim KV layers by 1. ``gdn_states`` is None in this path.

    Returns True on success. False means a cache layer in the list supports
    neither mechanism, in which case the caller falls back to the standard
    non-MTP step.
    """
    if gdn_states is not None and hasattr(model, "rollback_speculative_cache"):
        model.rollback_speculative_cache(prompt_cache, gdn_states, accepted, block_size)
        return True
    return _restore_or_trim_caches(prompt_cache)


def _call_backbone(
    model: Any,
    inputs: Any,
    cache: List[Any],
    n_confirmed: int = 0,
) -> Tuple[Any, Any, Optional[list]]:
    """Backbone forward without layer captures; see ``_call_backbone_impl``."""
    return _call_backbone_impl(model, inputs, cache, n_confirmed, None)[:3]


def _call_backbone_captured(
    model: Any,
    inputs: Any,
    cache: List[Any],
    n_confirmed: int = 0,
    capture_layer_ids: Optional[List[int]] = None,
    sampled: bool = False,
) -> Tuple[Any, Any, Optional[list], Optional[List[Any]]]:
    """``_call_backbone`` plus the drafter's layer captures as a 4th entry.

    Without a capture request this defers to ``_call_backbone`` so the
    plain forward keeps one entry point.
    """
    if not capture_layer_ids:
        if n_confirmed:
            plain = _call_backbone(model, inputs, cache, n_confirmed=n_confirmed)
        else:
            plain = _call_backbone(model, inputs, cache)
        return (*plain, None)
    return _call_backbone_impl(
        model, inputs, cache, n_confirmed, capture_layer_ids, sampled
    )


def _call_backbone_impl(
    model: Any,
    inputs: Any,
    cache: List[Any],
    n_confirmed: int,
    capture_layer_ids: Optional[List[int]],
    sampled: bool = False,
) -> Tuple[Any, Any, Optional[list], Optional[List[Any]]]:
    """Run the backbone with ``return_hidden=True`` and normalise the result.

    Returns ``(logits, hidden_pre_norm, gdn_states_or_None, captured)``.
    ``captured`` is the list of per-layer hidden states requested through
    ``capture_layer_ids`` (block drafters consume them), or ``None``. The
    MTP head's ``hidden_pre_norm`` is the same array with or without a
    capture request.

    The first three entries:

    - mlx-lm path returns the 2-tuple ``(logits, hidden)``; ``gdn_states``
      is ``None`` and rollback uses ``cache.rollback_state``.
    - mlx-vlm path returns a ``LanguageModelOutput`` or 3-tuple
      ``(logits, hidden, gdn_states)`` so a rejected draft can be rolled
      back via ``rollback_speculative_cache``.

    ``n_confirmed`` is forwarded so the mlx-lm path can split its
    GatedDeltaNet forward into confirmed and draft chunks. mlx-vlm
    discards it (irrelevant — rollback is post-hoc, not splitwise).

    The rotating-cache undo stash (cache_rollback) is armed for the
    duration of the forward so a rejected draft can be rolled back even on
    a rotated RotatingKVCache; non-MTP forwards keep stock trim semantics.
    """
    kwargs = {"cache": cache, "return_hidden": True}
    if n_confirmed:
        kwargs["n_confirmed"] = n_confirmed
    if capture_layer_ids:
        kwargs["capture_layer_ids"] = list(capture_layer_ids)
    # Decode-exact verify: embedded DSpark hosts and Lightning heads on
    # deepseek_v4 (see _exact_verify_host) run every projection and attention
    # row with one-row decode arithmetic, so greedy MTP output equals MTP-off.
    exact_verify = bool(n_confirmed and _exact_verify_host(model) is not None)
    _rollback_mod.set_undo_armed(True)
    # The affine verify qmm kernel is a Qwen-specific optimization. Keep the
    # DeepSeek target on its architecture-native quantized linear path.
    row_exact = (
        inputs.shape[0] == 1
        and inputs.shape[1] <= _context_copy.MAX_COPY + 1
        and _row_exact_verify(model, inputs.shape[1] if sampled else 0, cache)
    )
    _set_verify_qmm_armed(row_exact or not exact_verify, row_exact=row_exact)
    _set_dspark_target_verify(model, exact_verify)
    try:
        result = model(inputs, **kwargs)
    finally:
        if exact_verify:
            _set_dspark_target_verify(model, False)
        _set_verify_qmm_armed(False)
        _rollback_mod.set_undo_armed(False)

    # LanguageModelOutput (mlx-vlm dataclass)
    if hasattr(result, "logits") and hasattr(result, "hidden_states"):
        hidden = result.hidden_states
        captured = None
        if isinstance(hidden, list):
            if capture_layer_ids:
                # The runtime wrapper orders the list as the requested
                # captures followed by the head's last-layer hidden.
                captured = list(hidden[:-1])
                if len(captured) != len(capture_layer_ids):
                    raise TypeError(
                        "backbone returned %d captures for %d requested layers"
                        % (len(captured), len(capture_layer_ids))
                    )
            hidden = hidden[-1] if hidden else None
        rollback_state = getattr(result, "gdn_states", None)
        try:
            from mlx_vlm.speculative.cache_state import SpeculativeCacheTransaction
        except ImportError:
            SpeculativeCacheTransaction = ()

        if not n_confirmed and isinstance(rollback_state, SpeculativeCacheTransaction):
            model.rollback_speculative_cache(
                cache,
                rollback_state,
                [inputs.shape[1] - 1] * inputs.shape[0],
                inputs.shape[1],
            )
            rollback_state = None
        return result.logits, hidden, rollback_state, captured
    if isinstance(result, tuple):
        if capture_layer_ids:
            raise TypeError("backbone tuple output cannot carry layer captures")
        if len(result) == 3:
            return (*result, None)
        if len(result) == 2:
            return result[0], result[1], None, None
    raise TypeError(f"backbone returned unexpected shape: {type(result).__name__}")


def _clear_rollback(prompt_cache: List[Any]) -> None:
    """Drop rollback snapshots after a draft is accepted."""
    pending = list(prompt_cache)
    while pending:
        c = pending.pop()
        pending.extend(getattr(c, "caches", ()))
        if hasattr(c, "rollback_state") and c.rollback_state is not None:
            c.rollback_state = None
        if getattr(c, "_mtp_draft_stash", None) is not None:
            c._mtp_draft_stash = None
        if getattr(c, "_mtp_undo", None) is not None:
            c._mtp_undo = None
        if getattr(c, "_undo", None) is not None:
            c._undo = None
            c._undo_chain = False
        if getattr(c, "_ernie_verify_undo", None) is not None:
            c._ernie_verify_undo = None


def _ensure_uint32(arr):
    """Ensure a 1-element mx.array is uint32 (cache update_and_fetch expects it)."""
    import mlx.core as mx

    if arr.dtype == mx.uint32:
        return arr
    return arr.astype(mx.uint32)


# ---------------------------------------------------------------------------
# Depth-k chained drafting helpers (Qwen3.5/3.6): a linear draft chain through
# the MTP head, one batched verify forward covering all drafts plus a free
# bonus row, offset-trim KV rollback with GDN prefix replay, and a
# committed-only MTP-head history rebuilt from verify hidden rows each cycle.
# ---------------------------------------------------------------------------


def _resolve_mtp_chain_depth(model: Any) -> Tuple[bool, int, bool]:
    """Read the chain capability markers stamped on the model at load.

    Returns ``(chain, depth, head_clone)``. ``head_clone`` marks models
    whose MTP-head cache cannot be exactly trimmed (e.g. DeepSeek-V4's
    RotatingKVCache head once rotated): the chain then runs its speculative
    draft steps on a per-cycle clone and keeps the persistent head cache
    committed-only, instead of trimming speculative entries afterwards.
    """
    candidates = [model]
    for attr in ("language_model", "_language_model"):
        inner = getattr(model, attr, None)
        if inner is not None and inner is not model:
            candidates.append(inner)
    for candidate in candidates:
        if getattr(candidate, "_omlx_mtp_chain", False):
            depth = int(getattr(candidate, "_omlx_mtp_depth", 1) or 1)
            head_clone = bool(getattr(candidate, "_omlx_mtp_head_clone", False))
            return True, max(1, min(8, depth)), head_clone
    return False, 1, False


def _mtp_depth_fixed(model: Any) -> bool:
    """True when the draft depth has no controller.

    That is a model loaded with a fixed MTP depth, or a block drafter whose
    verify mode keeps the whole block.
    """
    drafter = _drafter_for(model)
    if drafter is not None:
        return not getattr(drafter, "adaptive", False)
    candidates = [model]
    for attr in ("language_model", "_language_model"):
        inner = getattr(model, attr, None)
        if inner is not None and inner is not model:
            candidates.append(inner)
    return any(
        getattr(candidate, "_omlx_mtp_chain", False)
        and bool(getattr(candidate, "_omlx_mtp_depth_fixed", False))
        for candidate in candidates
    )


def _clone_mtp_head_cache(mtp_cache: List[Any]) -> List[Any]:
    """Detached per-cycle copy of the MTP-head cache for speculative steps.

    ``copy.copy`` keeps scalars; mx.array attributes are detached with
    ``v + 0`` so the clone's in-place ring writes never mutate arrays the
    persistent cache still references; list attributes are shallow-copied.
    Container caches (``CacheList``-style, exposing ``.caches``) recurse.
    """
    import copy

    import mlx.core as mx

    def clone_one(c):
        if c is None:
            return None
        subs = getattr(c, "caches", None)
        if subs is not None:
            return type(c)(*[clone_one(sub) for sub in subs])
        new = copy.copy(c)
        for attr, val in vars(c).items():
            if isinstance(val, mx.array):
                setattr(new, attr, val + 0)
            elif isinstance(val, list):
                setattr(new, attr, list(val))
        return new

    cloned = copy.copy(mtp_cache)
    cloned[:] = [clone_one(c) for c in mtp_cache]
    return cloned


def _trunk_norm_module(model: Any):
    """Final RMSNorm of the backbone (for post_norm head inputs).

    Walks both wrapper conventions: mlx-lm's outer ``Model.language_model``
    and oMLX's ``VLMModelAdapter._language_model`` (mlx-vlm path).

    Models whose ``return_hidden`` output is already post-norm mark
    ``_omlx_mtp_head_hidden_normed`` (instance or inner language model) and
    get an identity here — applying the trunk norm again would double-norm
    the head inputs, and the ``inner.model.norm`` walk does not fit every
    backbone layout (e.g. ``backbone.norm_f``).
    """
    inner = model
    for attr in ("language_model", "_language_model"):
        candidate = getattr(model, attr, None)
        if candidate is not None:
            inner = candidate
            break
    if getattr(model, "_omlx_mtp_head_hidden_normed", False) or getattr(
        inner, "_omlx_mtp_head_hidden_normed", False
    ):
        return lambda x: x
    return inner.model.norm


# Single source of truth lives in prompt_priming: the prefill-time priming
# folds and the decode-time history folds here must use the same hidden
# variant or the primed history would be inconsistent with the chained one.
_HEAD_HIDDEN_POST_NORM = _prompt_priming.HEAD_HIDDEN_POST_NORM


def _head_input(model: Any, hidden: Any) -> Any:
    """Trunk hidden as the MTP head consumes it.

    Models whose head normalizes its input internally (inkling's per-block
    hidden_norm, Qwen4's raw hyper streams) mark themselves and receive the
    raw pre-norm trunk hidden.
    """
    head_prenorm = getattr(model, "_omlx_mtp_head_prenorm", False) or getattr(
        getattr(model, "_language_model", None), "_omlx_mtp_head_prenorm", False
    )
    if _HEAD_HIDDEN_POST_NORM and not head_prenorm and hidden.ndim == 3:
        return _trunk_norm_module(model)(hidden)
    return hidden


def _mtp_head_trim_to(mtp_cache: List[Any], offset: int) -> None:
    """Trim speculative chain entries so the head cache ends at ``offset``."""
    for c in mtp_cache:
        current = int(getattr(c, "offset", 0))
        extra = current - offset
        if extra > 0:
            c.trim(extra)


# Loop-tax measurement (feeds _DepthController.EXIT_MARGIN): right after a
# hand-off the standard decoder runs on the same model, machine, and
# context, so the ratio of the exit-time t[0] to the measured standard-step
# time IS the MTP loop's synchronous-cycle tax. Stored on the model
# instance so later sequences exit against a measured margin instead of
# the fallback prior.
_STD_TAX_SKIP = 2  # first post-hand-off steps still carry transition costs
_STD_TAX_SAMPLES = 8
_STD_TAX_EMA = 0.5
_STD_TAX_MAX = 1.5
# Cycle timings sampled while another request is prefilling (any engine on
# the shared GPU) are contention-shaped, not loop-shaped. A park probe armed
# or finalized in that window latches a poisoned t0/t_std ratio on the model
# and depresses MTP for every later sequence (#2622).
_STD_TAX_CONTENTION_WINDOW_S = 3.0
_STD_TAX_WARN = 1.3  # a stored tax at/above this is worth an INFO line
_STD_TAX_DECAY_S = 600.0  # stale latch decays toward the default margin


def _prefill_activity_recent() -> bool:
    try:
        return get_prefill_tracker().recently_active(_STD_TAX_CONTENTION_WINDOW_S)
    except Exception:
        return False


def _prefill_activity_since(since_ts: float) -> bool:
    try:
        return get_prefill_tracker().active_since(since_ts)
    except Exception:
        return False


def _arm_std_tax_probe(
    gen_batch: Any,
    t0_ms: Optional[float],
    uid: Any = None,
    since_ts: Optional[float] = None,
) -> None:
    """Arm the post-park standard-step probe.

    ``since_ts`` is the monotonic start of the MTP run that produced
    ``t0_ms``. When given, only prefill activity after it counts as
    contention: the sequence's own prefill ended before its run began and
    cannot have shaped t0. Without it, any prefill in the last
    ``_STD_TAX_CONTENTION_WINDOW_S`` blocks the probe, which in practice
    skips every probe of an interactive request (it parks about a second
    after its own prefill) and leaves the exit margin at its prior.
    """
    if not (t0_ms and t0_ms > 0.0):
        return
    if since_ts is not None:
        if _prefill_activity_since(since_ts):
            logger.debug(
                "MTP loop-tax probe skipped: prefill activity during the run, "
                "t0=%.1fms is contention-contaminated",
                t0_ms,
            )
            return
    elif _prefill_activity_recent():
        logger.debug(
            "MTP loop-tax probe skipped: prefill activity within %.1fs, "
            "t0=%.1fms is contention-contaminated",
            _STD_TAX_CONTENTION_WINDOW_S,
            t0_ms,
        )
        return
    gen_batch._omlx_mtp_tax_probe = {
        "t0": float(t0_ms),
        "skip": _STD_TAX_SKIP,
        "samples": [],
        "uid": uid,
        # Run-scoped probes finalize against activity after arming only.
        "armed_ts": time.monotonic() if since_ts is not None else None,
    }


def _record_std_tax_sample(gen_batch: Any, duration_ms: float) -> None:
    probe = getattr(gen_batch, "_omlx_mtp_tax_probe", None)
    if probe is None:
        return
    uids = getattr(gen_batch, "uids", None)
    if probe.get("uid") is not None and list(uids or ()) != [probe["uid"]]:
        # The batch gained or swapped rows since the hand-off; multi-row
        # step timings would contaminate the singleton loop-tax ratio.
        try:
            delattr(gen_batch, "_omlx_mtp_tax_probe")
        except AttributeError:
            pass
        return
    if probe["skip"] > 0:
        probe["skip"] -= 1
        return
    probe["samples"].append(float(duration_ms))
    if len(probe["samples"]) < _STD_TAX_SAMPLES:
        return
    try:
        delattr(gen_batch, "_omlx_mtp_tax_probe")
    except AttributeError:
        pass
    samples = sorted(probe["samples"])
    t_std = samples[len(samples) // 2]
    if t_std <= 0.0:
        return
    armed_ts = probe.get("armed_ts")
    contended = (
        _prefill_activity_since(armed_ts)
        if armed_ts is not None
        else _prefill_activity_recent()
    )
    if contended:
        logger.debug(
            "MTP loop-tax probe discarded: prefill activity during the "
            "std sampling window"
        )
        return
    tax = min(_STD_TAX_MAX, max(1.0, probe["t0"] / t_std))
    model = getattr(gen_batch, "model", None)
    if model is None:
        return
    prev = getattr(model, "_omlx_mtp_loop_tax", None)
    if prev:
        tax = (1.0 - _STD_TAX_EMA) * float(prev) + _STD_TAX_EMA * tax
    try:
        model._omlx_mtp_loop_tax = tax
        model._omlx_mtp_loop_tax_ts = time.monotonic()
    except Exception:
        return
    log = logger.info if tax >= _STD_TAX_WARN else logger.debug
    log(
        "MTP loop tax measured: %.3f (parked t0=%.1fms, std step=%.1fms)",
        tax,
        probe["t0"],
        t_std,
    )


def _effective_loop_tax(model: Any) -> Optional[float]:
    """Measured loop tax, decayed toward the default exit margin with age.

    A genuine loop tax is stable and re-latches through fresh park probes,
    so decay costs nothing in the steady state. A high value that stopped
    being reproduced — the signature of a probe that sampled around a
    contention episode despite the arm/finalize guards — must not depress
    MTP until the next restart (#2622).
    """
    tax = getattr(model, "_omlx_mtp_loop_tax", None)
    if tax is None:
        return None
    ts = getattr(model, "_omlx_mtp_loop_tax_ts", None)
    if ts is None:
        return float(tax)
    age = max(0.0, time.monotonic() - float(ts))
    prior = float(_DepthController.EXIT_MARGIN)
    return prior + (float(tax) - prior) * math.exp(-age / _STD_TAX_DECAY_S)


class _DepthController:
    """Adaptive draft-depth selection.

    Pure host-side bookkeeping — no extra GPU syncs. Tracks an EMA of
    conditional acceptance per depth position and a wall-time EMA of cycle
    cost per depth used, then picks the depth with the best expected tokens
    per unit time:

        score(d) = (1 + p1 + p1*p2 + ... ) / t_est(d)

    Everything the decision uses is measured on this machine, on this model,
    under the current load — no hand-tuned per-chip or per-model value:

    - Cost: a warmup sweep runs each depth once so every ``t[d]`` starts from
      a real cycle; the marginal cost of an extra verify row is the measured
      slope between depths (``_marginal_est``), so a fine-grained MoE on a
      bandwidth-limited chip learns its true (large) marginal within the first
      few cycles. ``MARGINAL_MS`` is only the pre-measurement fallback.
    - Drift: the cost EMA horizon is wall-clock (``TAU_MS``), not a cycle
      count, so context growth, thermal throttling and external GPU contention
      are tracked at constant real-time responsiveness however long a cycle
      is; a one-off slow cycle is damped (``SPIKE_RATIO``).
    - Staleness: only the depth currently run gets fresh measurements, and a
      fresh-vs-stale cost comparison is systematically biased — e.g. a depth
      whose t was measured during the slow post-prefill cycles looks expensive
      forever, so the controller locks into its rival (measured as a depth-2
      lock costing prose ~2-4%). Probes are therefore BIDIRECTIONAL and
      staleness-directed: on a wall-clock cadence, re-run the best rival depth
      (shallower or deeper) when its score is within ``PROBE_MARGIN`` of the
      current choice, and periodically the most-stale depth, so every t[d] has
      bounded age. On heavy models a fixed wall-clock cadence would spend a
      large share of cycles probing, so probing is duty-bounded to
      ~``PROBE_DUTY`` of cycles — a scale-free ratio, not a per-model tuning.

    Depth 0 — the escape hatch: speculation is only profitable while the
    multi-token verify forward is cheap relative to a plain decode step.
    On models with a large L=1 -> L=2 forward-cost jump (gemma4 head_dim
    256/512 leaves the single-token attention kernel; MoE expert loads
    scale with verify tokens) the whole depth menu can be worse than
    standard decoding — measured 0.67x on gemma4 26B story/16k with the
    best depth choice. Depth 0 runs the cycle as a plain 1-token step
    ([next_main] only, no drafts, no rollback) whose cost is tracked as
    ``t[0]`` through the same EMA/probe machinery, so the controller
    parks at 0 when every speculative depth loses and re-enters through
    the existing bidirectional probes. ``t[0]`` gets its first real
    measurement from the warmup sweep (which ends with one depth-0
    cycle) and stays fresh via parked cycles and the staleness explorer.
    Parking alone is not enough on fast backbones — a parked cycle still
    pays the MTP loop's synchronous host round-trip that the standard
    decoder pipelines away — so a sustained park hands the sequence back
    to the standard step entirely (``_park_mtp_to_standard``).

    Content-adaptive by construction: prose/chat settles at depth 1,
    code/predictable text climbs. Rejected alternatives (interleaved
    in-process A/B, rotated order, paired per rep, on Qwen3.6-35B-A3B +
    GLM-5.2, M3 Ultra): a fixed shallow-bias constant (won earlier separate-
    process comparisons only by masking the staleness lock; this design beats
    it on 3 of 4 model x content cells and ties the 4th), a pure realized
    tok/s bandit (exploration tax), a live per-cycle learned correction
    (decision churn), a frozen cross-generation correction (content
    oscillation), and a base x shape cost decomposition (unidentifiable while
    one depth runs for long stretches).
    """

    ALPHA = 0.08  # acceptance EMA weight (token domain, content-driven)
    TAU_MS = 400.0  # cost EMA horizon in wall-clock ms (load/thermal/context)
    PROBE_PERIOD_MS = 1000.0  # min wall-time between probes (light models)
    PROBE_PERIOD_MAX_MS = 5000.0  # staleness-exploration cadence floor
    PROBE_LEN = 4
    PROBE_DUTY = 0.15  # probes never consume more than ~this share of cycles
    PROBE_MARGIN = 1.15  # a rival within this score ratio is worth re-measuring
    SPIKE_RATIO = 2.0  # a cycle above this * the EMA is treated as an outlier
    SPIKE_DAMP = 0.25  # ...and folded in at this fraction of the normal weight
    # Fallback prior for one extra verify token's cost, used only until two
    # depths have actually been measured; after that the marginal is the
    # measured slope between depths. 7 ms matches dense backbones (6-10 ms).
    MARGINAL_MS = 7.0
    HYSTERESIS = 1.03  # switch depth only for a >3% score gain
    # Hand-off gate: ``t[0]`` is measured INSIDE the MTP loop, so it carries
    # the loop's synchronous host round-trip that the standard decoder
    # pipelines away. Speculation that cannot beat this taxed baseline by
    # EXIT_MARGIN is losing to the real standard step; after EXIT_STREAK
    # consecutive losing decisions the sequence leaves the MTP path
    # entirely (_park_mtp_to_standard). EXIT_MARGIN is only the
    # pre-measurement fallback (like MARGINAL_MS): each hand-off measures
    # the actual standard-step rate right after it and stores the real
    # loop tax on the model instance, which seeds later controllers via
    # the ``exit_margin`` constructor arg — machine/model-measured, not
    # a hardcoded ratio.
    EXIT_MARGIN = 1.15
    EXIT_STREAK = 16
    # Depth 0 drafts nothing, so acceptance does not update while the
    # controller sits there: a losing verdict built at depth 0 rests on the
    # estimate that sent it there. A hand-off therefore needs this many
    # speculative cycles inside the losing streak; when they are missing,
    # the best speculative depth is re-measured first (the depth-0 trap:
    # one dip in a story's acceptance otherwise parks MTP for content where
    # depth 1 beats the plain step). 16 cycles let the acceptance EMA
    # (ALPHA 0.08) climb back from a dip; in simulation 8 cycles still
    # parked ~40% of stale dips, 16 parks ~6%, and truly losing content
    # exits by cycle ~37 (24 before this gate).
    EXIT_CONFIRM = 16
    EXIT_BASELINE = 6

    def __init__(
        self,
        max_depth: int,
        marginal_ms: Optional[float] = None,
        exit_margin: Optional[float] = None,
        seed: Optional["_DepthController"] = None,
    ):
        if marginal_ms:
            self.MARGINAL_MS = float(marginal_ms)
        if exit_margin:
            self.EXIT_MARGIN = min(_STD_TAX_MAX, max(1.0, float(exit_margin)))
        self.max_depth = max(1, int(max_depth))
        # Start of this MTP run: a park scopes its loop-tax contention check
        # to prefill activity after it (see _arm_std_tax_probe).
        self.started_ts = time.monotonic()
        self.previous_complete = False
        self.cur = self.max_depth  # first cycle drafts deep; warmup sweeps down
        # A position never reached yet (None) borrows the estimate of the
        # position before it; a flat 0.6 prior kept deep drafts unexplored.
        self.p: List[Optional[float]] = [0.6] + [None] * (self.max_depth - 1)
        self.t: Dict[int, float] = {}
        self.t_age: Dict[int, float] = {}  # ms since each depth was measured
        self.cycles = 0
        self.probe_left = 0
        self.exit_streak = 0
        self._streak_spec = 0  # speculative cycles in the current losing streak
        self._baseline: deque[float] = deque(maxlen=self.EXIT_BASELINE)
        self._ms_probe = 0.0  # wall-time since any probe burst
        self._ms_explore = 0.0  # wall-time since a staleness-exploration burst
        # Measure each depth once (max..1), then the depth-0 plain step
        # three times, before the score gate takes over — t[], including
        # the baseline the exit decision compares against, is data-driven
        # within max_depth + 3 cycles. The baseline gets extra samples
        # because it may never be selected again (no refresh path), and
        # a performance handoff must not hang on a single first-run sample;
        # plain-step warmup cycles cost almost nothing.
        self._warmup: List[int] = list(range(self.max_depth, 0, -1))
        if self.max_depth > 1:
            self._warmup.extend([0, 0, 0])
        if seed is not None and seed.t:
            self._adopt(seed)

    def _adopt(self, seed: "_DepthController") -> None:
        """Reuse estimates, then remeasure costs in the new request's warmup."""
        for j in range(min(self.max_depth, len(seed.p))):
            self.p[j] = seed.p[j]
        self.t = {d: v for d, v in seed.t.items() if d <= self.max_depth}
        self.t_age = {d: math.inf for d in self.t}

    def observe(
        self,
        used: int,
        accepted: int,
        cycle_ms: float,
        time_sample: bool = True,
    ) -> None:
        self.cycles += 1
        used = max(0, min(int(used), self.max_depth))
        accepted = max(0, min(int(accepted), used))
        # Acceptance: token-domain EMA (a property of model/content, not load).
        a = self.ALPHA
        for j in range(used):
            if self.p[j] is None:
                self.p[j] = self._p_eff(j)
            hit = 1.0 if j < accepted else 0.0
            self.p[j] = (1.0 - a) * self.p[j] + a * hit
            if j >= accepted:
                break
        # Cost: wall-time-domain EMA with a one-off-spike guard, plus per-depth
        # ages so probes can target the estimate that is most stale.
        # ``time_sample=False`` marks cycles carrying a one-off maintenance
        # cost (a multi-block head keepalive refold) whose spike would bias
        # this depth's estimate; the acceptance update above still applies.
        cycle_ms = max(0.0, float(cycle_ms))
        if time_sample:
            self._update_time(used, cycle_ms)
            if used == 0 and self._confirmed_spec():
                self._baseline.append(cycle_ms)
                self.t[0] = median(self._baseline)
        for d in list(self.t_age):
            self.t_age[d] += cycle_ms
        if time_sample:
            self.t_age[used] = 0.0
        self._ms_probe += cycle_ms
        self._ms_explore += cycle_ms

        if self._speculation_losing():
            self.exit_streak += 1
            if used > 0 and time_sample:
                self._streak_spec += 1
        elif not self._baseline or len(self._baseline) >= self.EXIT_BASELINE:
            self.exit_streak = 0
            self._streak_spec = 0
            self._baseline.clear()

        # Warmup sweep: keep walking max..1 until every depth is measured once.
        if self._warmup:
            if not time_sample:
                return
            self._warmup.pop(0)
            if self._warmup:
                self.cur = self._warmup[0]
                return
            self.cur = self._best()
            self._ms_probe = 0.0
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("MTP controller warmup done: %s", self.describe())
            return

        # Confirm a losing verdict before it can hand off (EXIT_CONFIRM).
        if (
            self.probe_left == 0
            and self.exit_streak >= self.EXIT_STREAK
            and self._streak_spec < self.EXIT_CONFIRM
        ):
            self.cur = max(range(1, self.max_depth + 1), key=self._score)
            self.probe_left = self.EXIT_CONFIRM - self._streak_spec
            self._ms_probe = 0.0
            return
        if self._confirmed_spec() and len(self._baseline) < self.EXIT_BASELINE:
            self.cur = 0
            return

        # Finishing a probe burst.
        if self.probe_left > 0:
            self.probe_left -= 1
            if self.probe_left == 0:
                self.cur = self._best()
                self._ms_probe = 0.0
            return

        # Re-decide every cycle (cheap); HYSTERESIS in _best prevents thrash.
        self.cur = self._best()

        # Probe scheduling: bounded-staleness re-measurement in either
        # direction, at a duty-bounded wall-clock cadence.
        if self.max_depth > 1:
            period = max(
                self.PROBE_PERIOD_MS,
                self.PROBE_LEN * cycle_ms / self.PROBE_DUTY,
            )
            if self._ms_probe >= period:
                explore_due = self._ms_explore >= max(
                    self.PROBE_PERIOD_MAX_MS, 2.0 * period
                )
                target = self._most_stale() if explore_due else self._best_rival()
                if target is not None:
                    self.cur = target
                    self.probe_left = self.PROBE_LEN
                    self._ms_probe = 0.0
                    if explore_due:
                        self._ms_explore = 0.0

    def _time_alpha(self, cycle_ms: float) -> float:
        # EMA weight for a cycle of this wall-time: the memory horizon is
        # ~TAU_MS regardless of cycle duration, so responsiveness is constant
        # in real time whether a cycle is 8 ms (short) or 80 ms (128k context).
        return 1.0 - math.exp(-max(0.0, float(cycle_ms)) / self.TAU_MS)

    def _update_time(self, used: int, cycle_ms: float) -> None:
        cycle_ms = max(0.0, float(cycle_ms))
        prev = self.t.get(used)
        # Inherited costs must not cap the new request's first measurement.
        if prev is None or self.t_age.get(used) == math.inf:
            self.t[used] = cycle_ms
            return
        if self._warmup:
            # Repeated warmup samples (the depth-0 tail): keep the fastest.
            # First-run shape/branch warmup inflates early samples, and the
            # slow EMA below would freeze that bias into the exit decision.
            self.t[used] = min(prev, cycle_ms)
            return
        # Deliberately a per-cycle EMA, NOT an irregular-sampling EMA weighted
        # by staleness age. Age-weighting (nearly replacing a stale estimate at
        # the first probe cycle) is the textbook form, but it was measured
        # WORSE here: single-cycle noise is ~±10%, so replacing an estimate
        # from a 4-cycle probe burst injects that noise straight into the depth
        # decision every probe (~1s), and prose re-over-drafted (-1.6%). The
        # slow EMA is a variance shield; stale errors are corrected by probe
        # REPETITION instead (each ~1s rival probe moves the estimate ~10% of
        # the gap, converging within a few seconds).
        a = self._time_alpha(cycle_ms)
        if cycle_ms > self.SPIKE_RATIO * prev:
            a *= self.SPIKE_DAMP  # a one-off spike moves the estimate slowly
        self.t[used] = (1.0 - a) * prev + a * cycle_ms

    def _marginal_est(self) -> float:
        # Measured cost of one extra verify row: the slope between the cheapest
        # and priciest measured depths. Falls back to the prior until two
        # depths exist. This is what self-calibrates the controller to the real
        # (model x chip x context) marginal instead of a hardcoded value.
        if len(self.t) >= 2:
            depths = sorted(self.t)
            lo, hi = depths[0], depths[-1]
            if hi > lo:
                slope = (self.t[hi] - self.t[lo]) / (hi - lo)
                if slope > 0.0:
                    return slope
        return self.MARGINAL_MS

    def _t_est(self, d: int) -> float:
        if d in self.t:
            return self.t[d]
        if not self.t:
            return 30.0 + self.MARGINAL_MS * d
        if d == 0:
            # The plain step sits below the L=1 -> L=2 verify jump, so the
            # per-row marginal says nothing about it. Estimate it at the
            # cheapest measured cycle: conservative (true t[0] is lower),
            # which keeps an unmeasured baseline from hijacking probes —
            # yet still within PROBE_MARGIN exactly when acceptance is so
            # poor that the baseline is a genuine rival.
            return min(self.t.values())
        ref = min(self.t, key=lambda x: abs(x - d))
        return max(1e-3, self.t[ref] + self._marginal_est() * (d - ref))

    def _p_eff(self, j: int) -> float:
        while self.p[j] is None:
            j -= 1
        return self.p[j]

    def _score(self, d: int) -> float:
        expected = 1.0
        run = 1.0
        for j in range(d):
            run *= self._p_eff(j)
            expected += run
        return expected / max(1e-6, self._t_est(d))

    def _speculation_losing(self) -> bool:
        # True when the best speculative depth cannot beat the (taxed)
        # in-loop baseline by EXIT_MARGIN. Only meaningful once the warmup
        # sweep has measured t[0].
        if self._warmup or 0 not in self.t:
            return False
        base = self._score(0)
        if base <= 0.0:
            return False
        best = max(self._score(d) for d in range(1, self.max_depth + 1))
        return best < base * self.EXIT_MARGIN

    def _confirmed_spec(self) -> bool:
        return (
            self.exit_streak >= self.EXIT_STREAK
            and self._streak_spec >= self.EXIT_CONFIRM
        )

    def should_exit(self) -> bool:
        """Sustained losing speculation: hand the sequence back to the
        standard decoder. The streak must include EXIT_CONFIRM speculative
        cycles, so the verdict is not just the estimate that led to depth 0."""
        return self._confirmed_spec() and len(self._baseline) >= self.EXIT_BASELINE

    def describe(self) -> str:
        """Compact state for debug logs: costs, acceptance and scores."""
        t = ", ".join(f"{d}:{v:.1f}" for d, v in sorted(self.t.items()))
        p = ", ".join("-" if v is None else f"{v:.2f}" for v in self.p)
        scores = ", ".join(
            f"{d}:{self._score(d) * 1000.0:.1f}"
            for d in range(0, self.max_depth + 1)
            if d > 0 or 0 in self.t
        )
        return (
            f"cur={self.cur} cycles={self.cycles} t_ms={{{t}}} p=[{p}] "
            f"tok_per_s={{{scores}}} exit_margin={self.EXIT_MARGIN:.3f} "
            f"exit_streak={self.exit_streak}"
        )

    def _select_candidates(self) -> List[int]:
        # Depth 0 is only selectable once its cost has actually been
        # measured (or seeded) — an extrapolated baseline must never PARK
        # the sequence, only motivate a probe.
        ds = list(range(1, self.max_depth + 1))
        if 0 in self.t:
            ds.insert(0, 0)
        return ds

    def _probe_candidates(self) -> List[int]:
        # Probing depth 0 is always safe (it IS a plain decode step), so
        # the baseline is discoverable before any measurement exists.
        # Speculative depths come first: on an unmeasured-vs-unmeasured
        # staleness tie they keep priority (warmup semantics), while a
        # never-measured baseline still outranks any finite age.
        return list(range(1, self.max_depth + 1)) + [0]

    def _best_rival(self) -> Optional[int]:
        # The highest-scoring depth other than cur, if within PROBE_MARGIN —
        # i.e. a depth whose (possibly stale) estimate could flip the choice.
        # Bidirectional on purpose: re-measuring a SHALLOWER rival is what
        # breaks the depth-2 lock (a stale-high t[1] hides depth 1's true
        # advantage and nothing else would ever refresh it).
        best = self._score(self.cur)
        if best <= 0.0:
            return self._most_stale()
        rival = None
        rival_score = 0.0
        for d in self._probe_candidates():
            if d == self.cur:
                continue
            s = self._score(d)
            if s > rival_score:
                rival, rival_score = d, s
        if rival is not None and rival_score >= best / self.PROBE_MARGIN:
            return rival
        return None

    def _most_stale(self) -> Optional[int]:
        # The depth whose cost estimate has gone longest unmeasured (never
        # measured counts as infinitely stale). Keeps every t[d] fresh enough
        # that fresh-vs-stale comparison bias stays bounded.
        cand = None
        worst = -1.0
        for d in self._probe_candidates():
            if d == self.cur:
                continue
            age = self.t_age.get(d)
            age = float("inf") if age is None else age
            if age > worst:
                cand, worst = d, age
        return cand

    def _best(self) -> int:
        # argmax of measured score with switch hysteresis; ascending scan
        # with strict '>' keeps the shallower choice on an exact tie.
        best_d = self.cur
        best_score = -1.0
        for d in self._select_candidates():
            s = self._score(d)
            if s > best_score:
                best_d, best_score = d, s
        if best_d != self.cur and best_score < self._score(self.cur) * self.HYSTERESIS:
            return self.cur
        return best_d


# Legacy defaults for custom samplers without request sampling metadata.
_DRAFT_SAMPLER_TEMP = 0.6
_DRAFT_SAMPLER_TOP_P = 0.95
_DRAFT_SAMPLER_TOP_K = 20


def _resolve_draft_sampler(gen_batch: Any, state: _MtpState):
    """Sampler used to draw MTP draft tokens.

    Greedy target → greedy drafts (preserves the greedy-identity contract).
    Match a stochastic target's temperature and deterministic filters rather
    than sharpening a high-entropy request's draft distribution. Acceptance
    and residual sampling use the resulting normalized distribution as q.
    Callables without sampling metadata retain the original draft defaults.
    """
    if state.draft_sampler is not None:
        return state.draft_sampler
    if _is_greedy(gen_batch):
        state.draft_sampler = _resolve_sampler(gen_batch)
        return state.draft_sampler

    from omlx.utils.sampling import make_sampler

    target = _resolve_sampler(gen_batch)
    state.draft_sampler = make_sampler(
        temp=getattr(target, "temp", _DRAFT_SAMPLER_TEMP),
        top_p=getattr(target, "top_p", _DRAFT_SAMPLER_TOP_P),
        top_k=getattr(target, "top_k", _DRAFT_SAMPLER_TOP_K),
        min_p=getattr(target, "min_p", 0.0),
        min_tokens_to_keep=getattr(target, "min_tokens_to_keep", 1),
    )
    return state.draft_sampler


def _dspark_host(model: Any) -> Optional[Any]:
    """Return the model object that owns an active embedded DSpark head."""
    candidates = [model]
    for attr in ("language_model", "_language_model"):
        inner = getattr(model, attr, None)
        if inner is not None and inner is not model:
            candidates.append(inner)
    for candidate in candidates:
        if getattr(candidate, "_omlx_dspark_decode_enabled", False):
            return candidate
    return None


def _make_depth_sizer(gen_batch, drafter, depth: int):
    maker = getattr(drafter, "depth_sizer", None) or getattr(
        _dspark_host(gen_batch.model), "make_mtp_depth_sizer", None
    )
    sizer = maker(gen_batch, depth) if maker is not None else None
    if sizer is None:
        return None
    if sizer.reads:
        # Invariant: cluster ranks share one depth plan, so no rank clips alone.
        return None if _cluster_mtp(gen_batch.model) is not None else sizer
    return sizer if _live_window_ready(gen_batch) else None


def _plain_step_is_due(state) -> bool:
    controller = state.controller
    return (
        controller is not None
        and controller.cur == 0
        and controller.exit_streak >= controller.EXIT_STREAK
    )


def _clips_next_block(state) -> bool:
    sizer = state.depth_sizer
    return (
        sizer is not None
        and sizer.reads
        and state.verifies_alone
        and not _plain_step_is_due(state)
    )


def _next_draft_depth(state) -> int:
    if _clips_next_block(state):
        return state.depth
    return state.controller.cur if state.controller is not None else state.depth


def _dspark_draft_depth(host, state, depth=None):
    if depth is None:
        depth = _next_draft_depth(state)
    return min(int(depth), int(getattr(host.args, "dspark_block_size", depth)))


def _queue_dspark_block(host, prepare, gen_batch, state, hidden, packet, k, *, greedy):
    """Queue only the deterministic block. Sampling follows the actual commit."""
    import mlx.core as mx

    depth = _dspark_draft_depth(host, state)
    if depth <= 0:
        return None
    m = packet[:1]
    if greedy:
        anchor = mx.take(packet[1 : k + 2], m)
    else:
        residual = packet[k + 1 : 2 * k + 1]
        anchor = mx.where(
            m < k,
            mx.take(residual, mx.minimum(m, k - 1)),
            packet[2 * k + 1 : 2 * k + 2],
        )
    build = prepare(
        gen_batch.prompt_cache, hidden, m, anchor, k, depth, draft_cache=state.mtp_cache
    )
    if build is None:
        return None
    # The host reads the acceptance packet without waiting for the new block.
    mx.async_eval(packet)
    block = build()
    if block is None:
        return None
    mx.async_eval(block)
    return depth, block


def _dspark_next_drafts(
    gen_batch: Any,
    state: _MtpState,
    hidden_rows: Any,
    committed: Any,
    prev_buf: Optional[Any],
    depth: Optional[int] = None,
    logits: Optional[Any] = None,
    *,
    prepared_block=None,
) -> None:
    """Append committed target taps and sample one DSpark block.

    The expensive three-stage decoder runs once over anchor+noise positions.
    A rank-R Markov head then samples left-to-right, preserving DSpark's
    intra-block dependency without another decoder pass.
    """
    import mlx.core as mx

    host = _dspark_host(gen_batch.model)
    if host is None:
        raise _MtpStepFallback("embedded DSpark host is unavailable")

    depth = _dspark_draft_depth(host, state, depth)
    n = int(committed.shape[0])
    if depth <= 0:
        host.dspark_append_context(hidden_rows, state.mtp_cache)
        state.hist_offset += n
        state.drafts = mx.zeros((0,), dtype=mx.uint32)
        state.draft_lps = []
        state.draft_accept_lps = []
        return

    anchor = committed[-1:].reshape(1, 1)
    if logits is None:
        if prepared_block is not None and prepared_block[0] == depth:
            logits = prepared_block[1]
            host.dspark_commit_block(state.mtp_cache, n)
        else:
            logits, _ = host.dspark_forward(
                hidden_rows,
                anchor,
                state.mtp_cache or gen_batch.prompt_cache,
                draft_length=depth,
            )
        state.hist_offset += n

    sampler = _resolve_sampler(gen_batch)
    procs = _proc_list(gen_batch)
    draft_toks: List[Any] = []
    draft_lps: List[Any] = []
    draft_accept_lps: List[Any] = []
    previous = anchor.reshape(1)

    # Drafts are speculative — processor calls shape the draft
    # distribution but must not advance the thinking budget (they would
    # count tokens that are only emitted if verified later). Checkpoint
    # before the loop and rewind after.
    draft_procs = _live_processors(procs, depth)
    sample_block = getattr(host, "dspark_sample_block", None)
    sampling = _temperature_and_top_p(gen_batch)
    if sample_block is not None and draft_procs is None and sampling is not None:
        cut = state.depth_sizer.threshold if _clips_next_block(state) else 0.0
        block = sample_block(logits, previous, *sampling, cut)
        if block is not None:
            state.drafts, draft_accept_lps, tops = block
            state.draft_lps = _BlockRows(draft_accept_lps, tops)
            state.draft_accept_lps = draft_accept_lps
            mx.async_eval(state.drafts, tops)
            return
    snap = _snap_snapshotable(draft_procs)
    confidence = getattr(host, "dspark_confidence", None)
    sparse_k = _sparse_top_k(sampler) if confidence and draft_procs is None else 0
    sparse_ids: List[Any] = []
    before = [previous]

    # Hosts whose next slot depends on the previous draft beyond an additive
    # bias (DFly2 re-projects a corrected hidden) supply dspark_step_logits;
    # dspark_forward's first result is then their opaque block state.
    step_logits = getattr(host, "dspark_step_logits", None)
    for idx in range(depth):
        if step_logits is not None:
            logits_2d = step_logits(logits, idx, previous)
        else:
            bias, _ = host.dspark_markov(previous)
            logits_2d = logits[:, idx, :] + bias
        if draft_procs is not None and prev_buf is not None:
            prefix = mx.concatenate(
                [prev_buf.astype(mx.int32), anchor.reshape(1).astype(mx.int32)]
                + [token.reshape(1).astype(mx.int32) for token in draft_toks]
            )
            logits_2d = _apply_processors(draft_procs, prefix, logits_2d)
        if sparse_k:
            token, ids, accept_lp = _sample_draft_sparse(sampler, logits_2d, sparse_k)
            token = _ensure_uint32(token)
            sparse_ids.append(ids)
            draft_accept_lps.append(accept_lp.squeeze(0))
        else:
            lp_2d = _logprobs(logits_2d)
            token = _ensure_uint32(sampler(lp_2d))
            draft_lps.append(lp_2d.squeeze(0))
            draft_accept_lps.append(_accept_lp_for(sampler, lp_2d).squeeze(0))
        draft_toks.append(token)
        previous = token.reshape(1)
        before.append(previous)

    _restore_snapshotable(draft_procs, snap)

    state.drafts = mx.concatenate(draft_toks)
    if confidence:
        tops = confidence(mx.concatenate(before[:-1]))
    else:
        tops = mx.exp(mx.stack([row.max() for row in draft_lps]))
    if sparse_k:
        draft_accept_lps = SparseDraftQ(
            mx.stack(sparse_ids), mx.stack(draft_accept_lps), logits_2d.shape[-1]
        )
        draft_accept_lps.conf = tops
    state.draft_lps = _BlockRows(draft_lps, tops)
    state.draft_accept_lps = draft_accept_lps
    mx.async_eval(state.drafts, tops)


def _dspark_draft_jobs(jobs: List[tuple]) -> None:
    """``draft_next`` for several requests' chain jobs (``_run_verify_cycle_chain`` with
    ``draft_jobs``) on an embedded DSpark host.
    """
    import mlx.core as mx

    host = _dspark_host(jobs[0][0].model)
    shared: List[tuple] = []
    for gen_batch, state, hidden_rows, committed, prev_buf in jobs:
        if not state.head_clone:
            _mtp_head_trim_to(state.mtp_cache, state.hist_offset)
        committed_ids = [int(t) for t in committed.tolist()]
        copied = _context_copy_drafts(gen_batch, state, committed_ids)
        depth = _next_draft_depth(state)
        if copied or depth <= 0:
            _chain_next_drafts(gen_batch, state, hidden_rows, committed, prev_buf, depth=0 if copied else None)
            if copied:
                state.drafts = mx.array(copied, dtype=mx.uint32)
                state.draft_lps = []
                state.draft_accept_lps = (
                    [] if _is_greedy(gen_batch) else _copy_draft_q(copied, int(host.args.vocab_size))
                )
                state.copy_drafts = True
            continue
        shared.append((gen_batch, state, hidden_rows, committed, prev_buf))
    if not shared:
        return
    depths = {}
    for job in shared:
        state = job[1]
        depth = _next_draft_depth(state)
        depth = min(int(depth), int(getattr(host.args, "dspark_block_size", depth)))
        depths.setdefault(depth, []).append(job)
    for depth, group in depths.items():
        anchors = [committed[-1:].reshape(1, 1) for _, _, _, committed, _ in group]
        hidden = host.dspark_hidden_rows(
            [hidden_rows for _, _, hidden_rows, _, _ in group],
            anchors,
            [state.mtp_cache for _, state, _, _, _ in group],
            draft_length=depth,
        )
        for _, state, _, committed, _ in group:
            state.hist_offset += int(committed.shape[0])
        logits = host.dspark_logits(hidden)
        step_logits = getattr(host, "dspark_step_logits", None)
        previous = mx.concatenate([anchor.reshape(1) for anchor in anchors])
        greedy = all(_is_greedy(job[0]) and _proc_list(job[0]) is None for job in group)
        samplers = [_resolve_sampler(job[0]) for job in group]
        procs = [_live_processors(_proc_list(job[0]), depth) for job in group]
        snaps = [_snap_snapshotable(p) for p in procs]
        tokens, lps = [], []
        for idx in range(depth):
            if step_logits is not None:
                block = step_logits(logits, idx, previous)
            else:
                bias, _ = host.dspark_markov(previous)
                block = logits[:, idx, :] + bias
            if greedy:
                lp = _logprobs(block)
                token = _ensure_uint32(mx.argmax(lp, axis=-1))
            else:
                prefixes = [
                    (
                        None
                        if procs[r] is None or job[4] is None
                        else mx.concatenate(
                            [job[4], anchors[r].reshape(1)]
                            + [t[r : r + 1] for t in tokens]
                        ).astype(mx.int32)
                    )
                    for r, job in enumerate(group)
                ]
                rows = [
                    (
                        block[r : r + 1]
                        if prefix is None
                        else _apply_processors(procs[r], prefix, block[r : r + 1])
                    )
                    for r, prefix in enumerate(prefixes)
                ]
                lp = _logprobs(mx.concatenate(rows))
                token = mx.concatenate(
                    [
                        _ensure_uint32(sampler(lp[r : r + 1])).reshape(1)
                        for r, sampler in enumerate(samplers)
                    ]
                )
            tokens.append(token)
            lps.append(lp)
            previous = token
        drafts = mx.stack(tokens, axis=1)
        for r, (gen_batch, state, _, _, _) in enumerate(group):
            _restore_snapshotable(procs[r], snaps[r])
            state.drafts = drafts[r]
            state.draft_lps = [lp[r] for lp in lps]
            state.draft_accept_lps = [
                _accept_lp_for(samplers[r], lp[r : r + 1]).squeeze(0) for lp in lps
            ]
            mx.async_eval(state.drafts)


def _chain_next_drafts(
    gen_batch: Any,
    state: _MtpState,
    hidden_rows: Any,
    committed: Any,
    prev_buf: Optional[Any],
    depth: Optional[int] = None,
    *,
    prepared_block=None,
    row=None,
    forecast=False,
    prepared_head=None,
) -> tuple | None:
    """Rebuild committed MTP-head history and draft the next chain.

    ``hidden_rows`` is the trunk hidden at the positions of the n tokens
    *preceding* each committed token — (1, n, H) pre-norm for Qwen (the
    final trunk norm is applied here), or the model's native 4D raw hidden
    for DeepSeek-V4 (passed through untouched); ``committed`` is the (n,)
    uint32 committed tokens. One batched head forward appends n committed
    history entries and yields the next cycle's first draft logits for free
    (its last entry pairs the newest committed token with the hidden of its
    predecessor — exactly the fused state that predicts the next-next token).
    The remaining drafts chain on the head's own output hidden; with
    ``state.head_clone`` those speculative steps run on a per-cycle clone so
    the persistent head cache stays committed-only.

    Populates ``state.drafts`` / ``draft_lps`` / ``draft_accept_lps`` and
    advances ``state.hist_offset`` by n. All arrays are dispatched with
    ``mx.async_eval`` and stay lazy on the host; the next verify cycle's
    single sync resolves them.
    """
    import mlx.core as mx

    model = gen_batch.model
    if _dspark_host(model) is not None:
        return _dspark_next_drafts(
            gen_batch,
            state,
            hidden_rows,
            committed,
            prev_buf,
            depth,
            prepared_block=prepared_block,
        )
    sampler = _resolve_draft_sampler(gen_batch, state)
    procs = _proc_list(gen_batch)

    if depth is None:
        depth = _next_draft_depth(state)
    if depth == 0 and not state.mtp_cache:
        # Depth-0 with a stateless head (no cache to keep warm, e.g. the
        # gemma4 assistant): skip the fold entirely — on fast backbones its
        # head forward + trunk norm is a measurable per-step tax (~15% of a
        # plain step on gemma4 26B) that would keep the parked throughput
        # below baseline. Head-history models keep folding below so their
        # cache stays consistent for re-entry.
        state.drafts = mx.zeros((0,), dtype=mx.uint32)
        state.draft_lps = []
        state.draft_accept_lps = []
        return

    if prepared_head is None:
        hidden_rows = _head_input(model, hidden_rows)

    # Multi-block heads (inkling) route fold/chain by a per-cycle pass
    # counter on the cache list; reset it before the fold. Single-block
    # heads have no hook and are unaffected.
    begin = getattr(model, "mtp_begin_cycle", None) or getattr(
        getattr(model, "_language_model", None), "mtp_begin_cycle", None
    )
    if begin is not None:
        begin(state.mtp_cache, depth)

    draft_procs = _live_processors(procs, depth)
    is_greedy_draft = _is_greedy(gen_batch) and draft_procs is None
    sparse_k = _sparse_top_k(sampler) if draft_procs is None else 0
    coarse = (
        _coarse_draft_head(model, greedy=is_greedy_draft)
        if (is_greedy_draft or 0 < sparse_k <= 32)
        else None
    )
    n = committed.shape[0]
    narrow = _draft_candidates_kwargs(model) if draft_procs is None else {}
    if prepared_head is not None:
        source, head_hidden, candidates = prepared_head
    elif coarse is None:
        logits, head_hidden = model.mtp_forward(
            hidden_rows,
            committed.reshape(1, n),
            state.mtp_cache,
            return_hidden=True,
            logits_keep=1,
            **narrow,
        )
    else:
        logits = None
        source, head_hidden = coarse.hidden(
            hidden_rows, committed.reshape(1, n), state.mtp_cache
        )
        if row is not None:
            source = mx.take(source, row, axis=1)
    state.hist_offset += int(n)
    if forecast:
        # A discarded prediction must not consume a random draw.
        candidates = coarse.candidates(source)
        mx.async_eval(*candidates, head_hidden)
        return source, head_hidden, candidates

    draft_toks: List[Any] = []
    draft_lps: List[Any] = []
    draft_accept_lps: List[Any] = []

    chain_prefix = committed[-1:]
    h = head_hidden[:, -1:]
    chain_cache = state.mtp_cache
    if state.head_clone and depth > 1:
        chain_cache = _clone_mtp_head_cache(state.mtp_cache)
    elif depth > 1:
        chain_cache = _chain_tail_caches(model, state.mtp_cache) or chain_cache

    # Speculative draft shaping — see _dspark_next_drafts.
    snap = _snap_snapshotable(draft_procs)

    sparse_ids: List[Any] = []
    confidence = (
        []
        if coarse is not None
        and is_greedy_draft
        and depth
        and _can_predict_prefix(gen_batch, state)
        else None
    )
    state.draft_confidence = None
    for j in range(depth):
        if coarse is not None:
            if is_greedy_draft:
                if confidence is None:
                    tok = coarse.greedy_token(source)
                else:
                    tok = coarse.greedy_token(source, confidence)
            else:
                # Emitted drafts then report the target's own log-probabilities.
                cand_ids, cand_lp = (
                    candidates
                    if j == 0 and prepared_head is not None
                    else coarse.candidates(source)
                )
                tok, ids, accept_lp = _sample_candidates_fused(
                    sampler, cand_lp, sparse_k
                )
                tok = mx.take(cand_ids.reshape(-1), tok)
                sparse_ids.append(mx.take(cand_ids.reshape(-1), ids))
        else:
            logits_2d = logits[:, -1, :]
            if draft_procs is not None and prev_buf is not None:
                prev = mx.concatenate(
                    [prev_buf.astype(mx.int32), chain_prefix.astype(mx.int32)]
                    + [t.reshape(1).astype(mx.int32) for t in draft_toks]
                )
                logits_2d = _apply_processors(draft_procs, prev, logits_2d)
            lp_2d = _logprobs(logits_2d)
            if draft_procs is None and _min_p_eligible(sampler, lp_2d.shape[-1]):
                sparse_k = _MIN_P_DRAFT_CANDIDATES
            if sparse_k:
                tok, ids, accept_lp = _sample_draft_sparse(sampler, logits_2d, sparse_k)
                sparse_ids.append(ids)
            else:
                tok, accept_lp = _sample_draft_with_logprobs(sampler, lp_2d)
            draft_lps.append(lp_2d.squeeze(0))
        tok = _ensure_uint32(tok)
        draft_toks.append(tok)
        if not (coarse is not None and is_greedy_draft):
            draft_accept_lps.append(accept_lp.squeeze(0))
        if j + 1 == depth:
            break
        # Start this step on the GPU while the host encodes the next one.
        mx.async_eval(tok, h)
        if coarse is None:
            logits, head_hidden = model.mtp_forward(
                h,
                tok.reshape(1, 1),
                chain_cache,
                return_hidden=True,
                **narrow,
            )
        else:
            source, head_hidden = coarse.hidden(h, tok.reshape(1, 1), chain_cache)
        h = head_hidden[:, -1:]

    _restore_snapshotable(draft_procs, snap)

    if draft_toks:
        state.drafts = mx.concatenate(draft_toks)
        # Fire-and-forget dispatch: the GPU evaluates the chain while the
        # host finishes emit bookkeeping; the next cycle's sync finds it
        # materialized.
        if confidence and len(confidence) == depth:
            scores = mx.concatenate(confidence)
            state.draft_confidence = (state.drafts, scores)
            mx.async_eval(state.drafts, scores)
            if depth == 1:
                state.draft_lps = []
                state.draft_accept_lps = []
                return coarse, h, state.controller.cur
        else:
            mx.async_eval(state.drafts)
    else:
        # Depth 0 (controller escape hatch): no drafts — the next cycle
        # verifies [next_main] alone, i.e. a plain decode step. The fold
        # above still ran so head-history models stay warm for re-entry.
        state.drafts = mx.zeros((0,), dtype=mx.uint32)
        # Keep the head-cache fold from piling up lazily across draftless
        # cycles; its logits are never read, so they are never computed.
        mx.async_eval(head_hidden)
    state.draft_lps = draft_lps
    if sparse_ids:
        vocab = (
            _head_vocab(coarse.lang.lm_head) if coarse is not None else lp_2d.shape[-1]
        )
        draft_accept_lps = SparseDraftQ(
            mx.stack(sparse_ids), mx.stack(draft_accept_lps), vocab
        )
        if (
            coarse is not None
            and not is_greedy_draft
            and 0 < sparse_k <= 32
            and _can_predict_prefix(gen_batch, state, True)
        ):
            q = draft_accept_lps
            hit = q.ids == state.drafts[:, None]
            confidence = mx.exp(mx.where(hit, q.logq, 0.0).sum(axis=-1))
            mx.async_eval(confidence)
            state.draft_confidence = (state.drafts, confidence)
    state.draft_accept_lps = draft_accept_lps


# ---------------------------------------------------------------------------
# Post-init: run one extra backbone forward + MTP forward; queue the two
# emitted tokens; stash a draft for the first verify cycle.
# ---------------------------------------------------------------------------


def _attach_depth_control(gen_batch: Any, state: _MtpState, drafter, depth: int):
    if depth <= 1 or _mtp_depth_fixed(gen_batch.model):
        return
    factory = getattr(_dspark_host(gen_batch.model), "make_mtp_depth_controller", None)
    if factory is None and hasattr(drafter, "depth_controller_factory"):
        factory = drafter.depth_controller_factory(gen_batch)
    state.depth_sizer = _make_depth_sizer(gen_batch, drafter, depth)
    if state.depth_sizer is not None and not state.depth_sizer.reads:
        depth = state.depth_sizer.base_depth
    if factory is not None:
        state.controller = factory(depth)
        return
    # A training-width block has a different cost curve from sampled drafts.
    seed_name = (
        "_omlx_trained_block_depth_seed"
        if getattr(state.depth_sizer, "trained_block", False)
        else "_omlx_mtp_depth_seed"
    )
    state.controller = _DepthController(
        depth,
        marginal_ms=getattr(gen_batch.model, "_omlx_mtp_marginal_ms", None),
        exit_margin=_effective_loop_tax(gen_batch.model),
        seed=getattr(gen_batch.model, seed_name, None),
    )
    with contextlib.suppress(Exception):
        setattr(gen_batch.model, seed_name, state.controller)


def _post_init_mtp(gen_batch: Any, *, verify_result=None, priming_offset=None) -> None:
    """Bridge from standard ``__init__``'s ``_step()`` into PR 990's cycle 1.

    State on entry (after standard ``__init__``):
      - cache contains the prompt up to ``prompt[-1]`` inclusive
      - ``_next_tokens`` = ``main_tok`` (token sampled from ``prompt[-1]``'s logits)
      - ``_next_logprobs[0]`` = main_tok's distribution
      - ``tokens[0]`` = original prompt list

    We perform one more 1-token backbone forward (so the cache also includes
    ``main_tok`` and we obtain the hidden state at that position), run the
    MTP head to produce a draft for the next verify cycle, and seed
    ``state.queue`` with two confirmed tokens — ``main_tok`` and the
    standard-sample at the next position. After this, the queue handles
    the first two emit calls and the third call enters the verify cycle.

    If the batch was empty when ``__init__`` ran, ``_next_tokens`` is
    ``None`` — we leave MTP inactive and the standard path runs unchanged.
    """
    import mlx.core as mx

    if gen_batch._next_tokens is None or not gen_batch.uids:
        # Nothing was sampled in the standard _step (empty batch). The
        # next() call will be a no-op anyway; leave the patch inert.
        return
    sync = _cluster_mtp(gen_batch.model)
    if sync is not None and not _resolve_mtp_chain_depth(gen_batch.model)[0]:
        # Cluster ranks replay the chain cycle only.
        return

    sampler = _resolve_sampler(gen_batch)
    procs = _proc_list(gen_batch)

    main_tok = _ensure_uint32(gen_batch._next_tokens)  # (1,)
    main_lp = gen_batch._next_logprobs[0]  # (vocab,)

    if procs is not None:
        prev_buf = gen_batch._token_context[0].update_and_fetch(main_tok)
    else:
        prev_buf = None

    # 1-token backbone forward at main_tok with hidden state. No draft yet,
    # so no rollback is possible — discard gdn_states.
    # Inherits the per-engine stream from the enclosing BatchGenerator context.
    drafter = _drafter_for(gen_batch.model)
    if verify_result is None:
        verify_result = _call_backbone_captured(
            gen_batch.model,
            main_tok[:, None],
            gen_batch.prompt_cache,
            capture_layer_ids=_drafter_capture_ids(gen_batch.model),
        )
    logits, hidden, rollback_state = verify_result[:3]
    captured = verify_result[3] if len(verify_result) > 3 else None
    if rollback_state is not None:
        gen_batch.model.rollback_speculative_cache(
            gen_batch.prompt_cache, rollback_state, 0, 1
        )
    _clear_rollback(gen_batch.prompt_cache)

    next_main_logits = logits[:, -1, :]  # (1, vocab) — distribution after main_tok
    next_main_logits = _apply_processors(procs, prev_buf, next_main_logits)
    next_main_lp = _logprobs(next_main_logits)
    next_main_tok = sampler(next_main_lp)  # (1,)
    next_main_tok, seed = _cluster_shared_token(gen_batch, next_main_tok)

    chain, depth, head_clone = _resolve_mtp_chain_depth(gen_batch.model)

    if chain:
        # Depth-k seed: the history fold pairs hidden(main_tok) with
        # next_main_tok — the first committed history entry — and its logits
        # are the first draft's distribution; the rest of the chain follows.
        mx.eval(main_tok, next_main_tok)
        state = _MtpState(uid=gen_batch.uids[0])
        state.chain = True
        state.depth = depth
        state.head_clone = head_clone
        if sync is not None and not sync.is_leader:
            # Rank zero sends the drafts at each cycle.
            state.next_main = _ensure_uint32(next_main_tok)
            state.queue.append((int(main_tok.tolist()[0]), main_lp, "init"))
            state.queue.append(
                (int(next_main_tok.tolist()[0]), next_main_lp.squeeze(0), "init")
            )
            gen_batch._omlx_mtp_state = state
            mx.random.seed(seed)
            return
        _attach_depth_control(gen_batch, state, drafter, depth)
        if drafter is not None:
            # Block drafters keep their own per-request context and draft
            # the whole block; the depth controller only narrows the
            # verified part. The captured hidden of main_tok is the newest
            # context entry; next_main is the anchor.
            state.mtp_cache = []
            state.next_main = _ensure_uint32(next_main_tok)
            state.queue.append((int(main_tok.tolist()[0]), main_lp, "init"))
            state.queue.append(
                (int(next_main_tok.tolist()[0]), next_main_lp.squeeze(0), "init")
            )
            drafter.draft([(gen_batch, state, captured, state.next_main, prev_buf)])
            gen_batch._omlx_mtp_state = state
            return
        primed = _prompt_priming.take_primed(
            gen_batch.model,
            gen_batch.prompt_cache,
            main_tok,
            uid=gen_batch.uids[0],
            cache_offset=priming_offset,
        )
        if primed is not None:
            state.mtp_cache, state.hist_offset = primed
            state.head_history_primed = True
            state.history_target = _prompt_priming.pop_history_target()
        else:
            state.mtp_cache = gen_batch.model.make_mtp_cache()
        state.next_main = _ensure_uint32(next_main_tok)
        state.queue.append((int(main_tok.tolist()[0]), main_lp, "init"))
        state.queue.append(
            (int(next_main_tok.tolist()[0]), next_main_lp.squeeze(0), "init")
        )
        _chain_next_drafts(
            gen_batch,
            state,
            hidden[:, -1:],
            state.next_main,
            prev_buf,
        )
        gen_batch._omlx_mtp_state = state
        if seed is not None:
            mx.random.seed(seed)
        return

    # MTP head sees (hidden_at_main, next_main_tok) and proposes the draft
    # that the *next* verify cycle will check against forward([next_main, draft]).
    # The legacy depth-1 cycle rebuilds head history per cycle and never
    # consumes a primed cache; release any capture leftovers.
    _prompt_priming.drop_ctx(gen_batch.model)
    mtp_cache = gen_batch.model.make_mtp_cache()
    hidden_at_main = hidden[:, -1:, :]  # (1, 1, H)
    next_ids = next_main_tok.reshape(1, 1)
    mtp_logits = gen_batch.model.mtp_forward(hidden_at_main, next_ids, mtp_cache)
    mtp_logits_2d = mtp_logits[:, -1, :]
    # The seed draft is speculative — shape but do not count.
    draft_procs = _live_processors(procs, 1)
    snap = _snap_snapshotable(draft_procs)
    if draft_procs is not None:
        prev_with_main_and_next = mx.concatenate(
            [prev_buf, _ensure_uint32(next_main_tok)]
        )
        mtp_logits_2d = _apply_processors(
            draft_procs, prev_with_main_and_next, mtp_logits_2d
        )
    _restore_snapshotable(draft_procs, snap)
    draft_lp_2d = _logprobs(mtp_logits_2d)
    draft_tok = sampler(draft_lp_2d)
    # Filtered draft lp — what the sampler actually drew from. The next
    # cycle's acceptance ratio uses this so the math matches the
    # sampling distribution rather than the raw softmax.
    draft_accept_lp_2d = _accept_lp_for(sampler, draft_lp_2d)

    mx.eval(main_tok, next_main_tok, draft_tok)

    # Queue the two confirmed tokens (main_tok + next_main_tok); their
    # logprobs come from the standard / patched samplers. Cache draft_id
    # while the array is already evaluated to avoid re-syncing in cycle 1.
    state = _MtpState(uid=gen_batch.uids[0])
    state.mtp_cache = mtp_cache
    state.next_main = _ensure_uint32(next_main_tok)
    state.draft_tok = _ensure_uint32(draft_tok)
    state.draft_lp = draft_lp_2d.squeeze(0)
    state.draft_accept_lp = draft_accept_lp_2d.squeeze(0)
    state.draft_id = int(draft_tok.tolist()[0])
    state.queue.append((int(main_tok.tolist()[0]), main_lp, "init"))
    state.queue.append(
        (int(next_main_tok.tolist()[0]), next_main_lp.squeeze(0), "init")
    )

    gen_batch._omlx_mtp_state = state


# ---------------------------------------------------------------------------
# Shared target verification and request-local emission.
# ---------------------------------------------------------------------------


def _set_batched_mrope_deltas(gen_batch: Any, uids: list[Any]) -> None:
    """Per-row mRoPE deltas for the batched verify (batched _set_singleton_mrope_delta)."""
    model = getattr(gen_batch, "model", None)
    if (
        model is not None
        and getattr(model, "_uses_mrope", False)
        and getattr(model, "_uid_rope_deltas", None)
        and hasattr(model, "set_batch_rope_deltas")
    ):
        import mlx.core as mx

        deltas = [float(model._uid_rope_deltas.get(u, 0.0)) for u in uids]
        step_setter = getattr(type(model), "set_step_rope_deltas", None)
        if callable(step_setter):
            step_setter(model, mx.array(deltas), list(uids))
        else:
            model.set_batch_rope_deltas(mx.array(deltas))


def _packs_rows(gen_batch) -> bool:
    host = getattr(gen_batch.model, "_language_model", gen_batch.model)
    packs = getattr(host, "packs_rows", None)
    return (
        packs is not None
        and _drafter_for(gen_batch.model) is not None
        and packs(gen_batch.prompt_cache)
    )


def _grows_tree(gen_batch, state: _MtpState) -> bool:
    host = getattr(gen_batch.model, "_language_model", gen_batch.model)
    takes_trees = getattr(host, "takes_trees", None)
    return (
        takes_trees is not None
        and getattr(gen_batch, "group_size", len(gen_batch.uids)) == 1
        and state.depth_sizer is not None
        and state.depth_sizer.trusts_drafts
        and bool(_sparse_top_k(_resolve_sampler(gen_batch)))
        and _proc_list(gen_batch) is None
        and _cluster_mtp(gen_batch.model) is None
        and takes_trees(gen_batch.prompt_cache)
    )


def _shares_rows(gen_batch, states) -> bool:
    if len(states) < 2 or not _packs_rows(gen_batch):
        return False
    if any(
        not state.chain
        or state.queue
        or state.copy_drafts
        or state.drafts is None
        or getattr(state.draft_accept_lps, "conf", None) is None
        for state in states
    ):
        return False
    rows = [
        _make_row_batch(gen_batch, index, prompt_cache=[])
        for index in range(len(states))
    ]
    if any(
        _live_processors(_proc_list(row), int(state.drafts.shape[0]) + 1) is not None
        for row, state in zip(rows, states)
    ):
        return False
    greedy = [bool(_is_greedy(row)) for row in rows]
    return all(greedy) or (
        not any(greedy) and all(_sparse_top_k(_resolve_sampler(row)) for row in rows)
    )


def _run_verify_cycle_batched(gen_batch: Any, batch_state: _MtpBatchState) -> Any:
    from .fused_batch import advance

    states = [batch_state.states[uid] for uid in gen_batch.uids]
    policy = getattr(gen_batch, "_omlx_mtp_batch_policy", None)
    if policy is not None and policy.uids != tuple(gen_batch.uids):
        policy = None
    saved = [(state.controller, state.depth) for state in states]
    # Copied windows are not draft-depth decisions; the singleton depth
    # controller skips them too.
    copied = any(state.copy_drafts for state in states)
    previous = [(state.stats.cycles, state.stats.accepts) for state in states]
    requested = policy.cur if policy is not None else None
    if policy is not None:
        for state in states:
            state.controller = None
            state.depth = requested
    for state in states:
        state.verifies_alone = len(states) == 1
        state.batch_rows = len(states)
    drafter = _drafter_for(gen_batch.model)
    total = None
    sharing = (
        isinstance(policy, StepPolicy)
        and not policy.fixed
        and _shares_rows(gen_batch, states)
    )
    for state in states:
        state.shares_rows = sharing
    if sharing:
        _clip_to_shared_window(states)
        width = int(states[0].drafts.shape[0])
        total = policy.plan_rows(width) if width > 1 else None
    if total is None and (
        drafter is not None or _shared_verify_width(gen_batch.model)
    ):
        # Clip before grouping so rows that share a window verify together. A shared
        # verify host also drops drafts made deeper than the policy's (capped) depth.
        wide_copies = _wide_copy_rows(gen_batch.model) is not None
        for state in states:
            if state.verifies_alone and state.depth_sizer is not None:
                continue
            if state.chain and not (wide_copies and state.copy_drafts):
                _clip_block_drafts(
                    state,
                    (
                        state.controller.cur
                        if state.controller is not None
                        else state.depth
                    ),
                )
    _clip_to_shared_window(states)
    sync = _cluster_mtp(gen_batch.model)
    started = time.perf_counter()
    try:
        if sync is not None:
            # Rank zero's clipped verify tokens reach every rank before rows group by width.
            for state in states:
                _share_cycle_inputs(sync, state)
                state.cluster_inputs_shared = True
        depths = [int(state.drafts.shape[0]) if state.chain else 1 for state in states]
        advance(gen_batch, batch_state, total)
        per_row = {}
        for uid in gen_batch.uids:
            state = batch_state.states[uid]
            per_row[uid] = list(state.queue)
            state.queue.clear()
        result = _emit_ragged_responses(gen_batch, batch_state, per_row)
    finally:
        for state, (controller, depth) in zip(states, saved):
            state.controller, state.depth = controller, depth
            state.cluster_inputs_shared = False
    elapsed = (
        policy.cycle_time_ms("mtp", started, time.perf_counter())
        if policy is not None
        else 0.0
    )
    park = False
    if total is not None and tuple(gen_batch.uids) == policy.uids:
        accepted = [
            state.stats.accepts - count for state, (_, count) in zip(states, previous)
        ]
        depths = [drafted for drafted, _ in batch_state.shared_rows]
        confidences = [conf.tolist() for _, conf in batch_state.shared_rows]
        policy.observe_rows(total, confidences, elapsed)
        if elapsed is not None:
            logger.debug(
                "Lightning MTP batch cost: rows=%d total=%d depths=%s accepts=%s "
                "ms=%.3f",
                len(states),
                total,
                depths,
                accepted,
                elapsed,
            )
        park = policy.should_park()
    elif (
        policy is not None
        and not copied
        and tuple(gen_batch.uids) == policy.uids
        and len(set(depths)) == 1
        and depths[0] > 0
        and all(
            state.stats.cycles == cycles + 1
            for state, (cycles, _) in zip(states, previous)
        )
    ):
        accepted = [
            state.stats.accepts - count for state, (_, count) in zip(states, previous)
        ]
        limit = getattr(drafter, "batch_depth_limit", None)
        if limit is not None and not policy.fixed:
            policy.limit_depth(limit(states))
        policy.observe_mtp(depths[0], accepted, elapsed, stable=depths[0] == requested)
        if elapsed is not None:
            logger.debug(
                "Lightning MTP batch cost: rows=%d depth=%d accepts=%s ms=%.3f next_depth=%d",
                len(states),
                depths[0],
                accepted,
                elapsed,
                policy.cur,
            )
        park = policy.should_park()
    if sync is not None and policy is not None:
        # Every rank asks once per cycle: rank zero alone may have measured it.
        park = sync.share_batch_park(park)
    if park:
        if not _reconcile_mtp_batch_to_standard(gen_batch):
            raise RuntimeError("Lightning MTP could not restore batch parking state")
        policy.park()
        _batch_park_memory(gen_batch.model).parked(policy)
        logger.info(
            "Lightning MTP batch parked: rows=%d standard_ms=%.3f cooldown=%d",
            len(states),
            median(policy.standard) if policy.standard else 0.0,
            policy.remaining,
        )
        _drop_mtp_batch_state(gen_batch, "batch-parked", log_stats=True)
    return result


# ---------------------------------------------------------------------------
# next() dispatch
# ---------------------------------------------------------------------------


def _mtp_batch_next(gen_batch: Any, batch_state: _MtpBatchState) -> Any:
    """Verify compatible rows together and emit each request's accepted run."""
    if not getattr(gen_batch, "uids", None):
        return []
    return _run_verify_cycle_batched(gen_batch, batch_state)


def _emit_queued_rows(gen_batch: Any) -> list[Any]:
    batch_state = getattr(gen_batch, "_omlx_mtp_batch_state", None)
    if batch_state is None:
        return []
    per_row = {}
    for uid in gen_batch.uids:
        state = batch_state.states.get(uid)
        if state is not None and state.queue:
            per_row[uid] = list(state.queue)
            state.queue.clear()
    return _emit_ragged_responses(gen_batch, batch_state, per_row) if per_row else []


def _emit_ragged_responses(
    gen_batch: Any, batch_state: _MtpBatchState, per_row: dict[Any, list]
) -> list[Any]:
    """Emit ordered runs, stopping each UID at its first terminal token."""
    Response = type(gen_batch).Response
    keep: list[int] = []
    responses: list[Any] = []
    finished_uids: list[Any] = []

    for idx, uid in enumerate(list(gen_batch.uids)):
        if uid not in per_row:
            keep.append(idx)
            continue
        toks = per_row[uid]
        if not toks:
            raise _MtpStepFallback(f"ragged emit: row uid={uid} produced no tokens")
        state = batch_state.states.get(uid)
        row_finished = False
        for token_id, logprobs_1d, source in toks:
            if state is not None:
                _bump_emit_stat(state, source)
            finish_reason: Optional[str] = None
            gen_batch.tokens[idx].append(token_id)
            gen_batch._num_tokens[idx] += 1
            if gen_batch._num_tokens[idx] >= gen_batch.max_tokens[idx]:
                finish_reason = "length"
            if gen_batch._matchers[idx].advance(token_id):
                finish_reason = "stop"
            if finish_reason is not None:
                responses.append(
                    Response(
                        uid=uid,
                        token=token_id,
                        logprobs=logprobs_1d,
                        finish_reason=finish_reason,
                        prompt_cache=gen_batch.extract_cache(idx),
                        all_tokens=gen_batch.tokens[idx],
                    )
                )
                if state is not None:
                    _log_mtp_stats(uid, state.stats, finish_reason)
                finished_uids.append(uid)
                row_finished = True
                break
            responses.append(
                Response(
                    uid=uid,
                    token=token_id,
                    logprobs=logprobs_1d,
                    finish_reason=None,
                    prompt_cache=None,
                    all_tokens=None,
                )
            )
        if not row_finished:
            keep.append(idx)

    for uid in finished_uids:
        batch_state.states.pop(uid, None)
    if len(keep) < len(gen_batch.uids):
        gen_batch.filter(keep)
    return responses


def _feed_batch_mains_to_standard(gen_batch: Any, batch_state: _MtpBatchState) -> bool:
    """Restore the ordinary batched step at drained chain frontiers.

    Every row's last emitted token is still outside its target cache, even
    when acceptance has left rows at different offsets. Feed those tokens
    together and retain the resulting successors for GenerationBatch._step.
    No emitted token is replayed into the stream and no prompt is re-prefilled.
    """
    import mlx.core as mx

    states = [batch_state.states.get(uid) for uid in gen_batch.uids]
    if not states or any(
        state is None or not state.chain or state.queue or state.next_main is None
        for state in states
    ):
        return False
    _prompt_priming.retain_batch_head_history(gen_batch, batch_state)
    rows = [
        _make_row_batch(gen_batch, i, prompt_cache=gen_batch.prompt_cache, state=state)
        for i, state in enumerate(states)
    ]
    contexts = []
    for row, state in zip(rows, states):
        procs = _proc_list(row)
        previous = (
            row._token_context[0].update_and_fetch(state.next_main)
            if procs is not None
            else None
        )
        contexts.append((procs, previous))
    _set_batched_mrope_deltas(gen_batch, gen_batch.uids)
    inputs = mx.stack([state.next_main for state in states])
    # Match GenerationBatch._step, including models whose hidden capture is
    # singleton-only even though their ordinary forward accepts a batch.
    drafter = _drafter_for(gen_batch.model)
    with _prompt_priming.decode_scope(gen_batch.model, gen_batch.uids):
        if drafter is not None:
            # Keep every committed token in the drafter context, even the
            # ones processed by an ordinary step.
            logits, _, _, captured = _call_backbone_captured(
                gen_batch.model,
                inputs,
                gen_batch.prompt_cache,
                capture_layer_ids=list(drafter.target_layer_ids),
            )
            drafter.observe(gen_batch.uids, captured)
        else:
            logits = gen_batch.model(inputs, cache=gen_batch.prompt_cache)
    tokens, logprobs = [], []
    for i, (row, (procs, previous)) in enumerate(zip(rows, contexts)):
        last = _apply_processors(procs, previous, logits[i : i + 1, -1, :])
        lp = _logprobs(last)
        tokens.append(_ensure_uint32(_resolve_sampler(row)(lp)))
        logprobs.append(lp.squeeze(0))
    next_tokens = mx.concatenate(tokens)
    mx.eval(next_tokens)
    gen_batch._next_tokens = next_tokens
    gen_batch._next_logprobs = logprobs
    _clear_rollback(gen_batch.prompt_cache)
    return True


def _retain_head_for_handoff(
    gen_batch: Any,
    state: _MtpState,
    fed_hidden: Any = None,
    fail_closed: bool = False,
) -> None:
    if not (
        state.chain
        and state.head_history_primed
        and _dspark_host(gen_batch.model) is None
    ):
        return
    if not state.head_clone:
        _mtp_head_trim_to(state.mtp_cache, state.hist_offset)
    pending = None
    if fed_hidden is not None:
        pending = _head_input(gen_batch.model, fed_hidden[:, -1:])
    _prompt_priming.retain_parked_head_history(
        gen_batch.model,
        state.uid,
        state.mtp_cache,
        state.hist_offset,
        pending,
        gen_batch.prompt_cache,
        state.history_target,
        fail_closed=fail_closed,
    )


def _feed_next_main_to_standard(
    gen_batch: Any, state: _MtpState, fail_closed: bool = False
) -> bool:
    """Materialize the committed main token and sample its successor.

    A failed one-token handoff retries once by rebuilding committed history.
    Only an absent main token returns False; failed recovery stops decoding.
    """
    import mlx.core as mx

    if state.next_main is None:
        return False
    procs = _proc_list(gen_batch)
    snapshot = _snap_snapshotable(procs)
    try:
        _set_singleton_mrope_delta(gen_batch)
        prev_buf = None
        if procs is not None:
            prev_buf = gen_batch._token_context[0].update_and_fetch(state.next_main)
        drafter = _drafter_for(gen_batch.model)
        logits, hidden, _, captured = _call_backbone_captured(
            gen_batch.model,
            state.next_main[:, None],
            gen_batch.prompt_cache,
            capture_layer_ids=_drafter_capture_ids(gen_batch.model),
        )
        if drafter is not None:
            drafter.observe(gen_batch.uids, captured)
        _retain_head_for_handoff(gen_batch, state, hidden, fail_closed)
        last = _apply_processors(procs, prev_buf, logits[:, -1, :])
        lp_2d = _logprobs(last)
        next_tok = _ensure_uint32(_resolve_sampler(gen_batch)(lp_2d))
        next_tok, seed = _cluster_shared_token(gen_batch, next_tok)
        if seed is not None:
            mx.random.seed(seed)
        mx.eval(next_tok)
        gen_batch._next_tokens = next_tok
        gen_batch._next_logprobs = [lp_2d.squeeze(0)]
        _clear_rollback(gen_batch.prompt_cache)
    except Exception as exc:
        logger.warning("MTP handoff failed; rebuilding committed cache: %s", exc)
        _restore_snapshotable(procs, snapshot)
        if not _reconcile_mtp_to_standard(gen_batch, state):
            raise RuntimeError(
                "Lightning MTP could not restore the committed cache"
            ) from exc
    return True


def _park_mtp_to_standard(gen_batch: Any, state: _MtpState) -> bool:
    """Hand a parked sequence back to the standard pipelined decoder.

    At a depth-0 cycle boundary the cache is committed-only and compact, so
    unlike ``_reconcile_mtp_to_standard`` no re-prefill is needed: feed
    ``state.next_main`` (already streamed, not yet in the cache), sample its
    successor as ``_next_tokens``, and drop the MTP state. The batch is
    marked for a cooldown so the standard step's async pipelining can run
    without the MTP loop tax. A later singleton probe creates a fresh depth
    controller; repeated failed probes exponentially extend the cooldown.
    """
    if not _feed_next_main_to_standard(gen_batch, state):
        return False
    park_state = _mtp_park_state_for_batch(gen_batch)
    if state.reentry_probe and park_state is not None:
        park_state.restart_after_failed_probe()
    else:
        park_state = _MtpParkState(uid=state.uid)
        gen_batch._omlx_mtp_park_state = park_state
    if state.controller is not None:
        describe = getattr(state.controller, "describe", None)
        if describe is not None and logger.isEnabledFor(logging.DEBUG):
            logger.debug("MTP[%s] park decision: %s", state.uid, describe())
        _arm_std_tax_probe(
            gen_batch,
            state.controller.t.get(0),
            state.uid,
            since_ts=getattr(state.controller, "started_ts", None),
        )
    logger.info(
        "MTP[%s] parked for %d standard tokens before re-entry probe",
        state.uid,
        park_state.cooldown_tokens,
    )
    state._finish_reason = "parked"
    _drop_mtp_state(gen_batch, "parked-at-depth-0", log_stats=True)
    return True


def _handoff_mtp_for_late_join(gen_batch: Any, state: _MtpState) -> bool:
    """Hand a singleton MTP decode to the standard step for a late join.

    A pending prefill can only merge into this batch through mlx-lm's
    promotion path, which the active-MTP completion pin blocks (#2515). At
    the drained-queue boundary the handoff is exact and cheap: with one
    queued token left it is the only committed token whose KV is absent
    from the cache, so it becomes ``_next_tokens`` verbatim and its stored
    logprobs keep the standard step's emission byte-identical; with an
    empty queue the park-style 1-token forward re-derives the same state.
    Unlike ``_park_mtp_to_standard`` this starts no performance cooldown and
    arms no std-tax probe: the sequence is yielding to a batch merge, not
    losing to standard decode, and must regain MTP once it is a compact
    singleton again.
    """
    import mlx.core as mx

    if len(state.queue) > 1:
        return False
    if len(state.queue) == 1:
        token_id, logprobs_1d, _src = state.queue[0]
        gen_batch._next_tokens = mx.array([int(token_id)], dtype=mx.uint32)
        gen_batch._next_logprobs = [logprobs_1d]
        _clear_rollback(gen_batch.prompt_cache)
        _retain_head_for_handoff(gen_batch, state, fail_closed=True)
    elif not _feed_next_main_to_standard(gen_batch, state, fail_closed=True):
        return False
    if state.reentry_probe:
        park_state = _mtp_park_state_for_batch(gen_batch)
        if park_state is not None:
            park_state.defer_probe()
    state._finish_reason = "late-join-handoff"
    _drop_mtp_state(gen_batch, "late-join-handoff", log_stats=True)
    return True


def _mtp_next(gen_batch: Any, state: _MtpState) -> Any:
    """Emit one token; run a verify cycle if the queue is empty."""
    if state.queue:
        token_id, logprobs_1d, source = state.queue.popleft()
        _bump_emit_stat(state, source)
        return _emit_response(gen_batch, token_id, logprobs_1d, state.stats)

    # Another request's prefill may have cleared the shared adapter state.
    _set_singleton_mrope_delta(gen_batch)
    _run_verify_cycle(gen_batch, state)
    if not state.queue:
        # Verify cycle should always populate the queue with at least the
        # rejected-verify token; if it didn't, fall back to the standard
        # step rather than yield an undefined response.
        raise _MtpStepFallback("verify cycle produced no emit tokens")

    token_id, logprobs_1d, source = state.queue.popleft()
    _bump_emit_stat(state, source)
    result = _emit_response(gen_batch, token_id, logprobs_1d, state.stats)
    if (
        state.chain
        and state.controller is not None
        and _cluster_mtp(gen_batch.model) is None
        and state.controller.should_exit()
        and not state.queue
        and result[0].finish_reason is None
    ):
        # Record the emitted token before a handoff can rebuild its history.
        _park_mtp_to_standard(gen_batch, state)
    return result


def _log_mtp_stats(uid: Any, stats: "_MtpStats", finish_reason: str) -> None:
    """Emit a one-line summary of MTP draft/verify activity for a finished sequence.

    Format chosen to match PR 990's headline metrics, plus component timings
    that make wall-clock vs. accept-rate gaps debuggable:
      MTP[<uid>] finish=<reason> tokens=<N> cycles=<C> accept=<A>/<C> (<rate>%)
        emits[init=<i>,draft=<d>,bonus=<b>,verify=<v>]
        timing[backbone=<X>ms mtp=<Y>ms sample=<S>ms cache=<C>ms]
    """
    total_emits = (
        stats.init_emits + stats.draft_emits + stats.bonus_emits + stats.verify_emits
    )
    total_drafted = sum(stats.depth_drafted) or stats.cycles
    if total_drafted > 0:
        rate_str = f"{stats.accepts / total_drafted * 100:.1f}%"
    else:
        rate_str = "n/a"
    if stats.depth_drafted:
        depth_str = (
            " depth["
            + ",".join(
                f"d{i + 1}={a}/{d}"
                for i, (a, d) in enumerate(
                    zip(stats.depth_accepted, stats.depth_drafted)
                )
            )
            + "]"
        )
    else:
        depth_str = ""
    if stats.zero_cycles:
        depth_str += f" d0={stats.zero_cycles}"
    if stats.copy_cycles:
        depth_str += (
            f" copy={stats.copy_accepted}/{stats.copy_drafted}"
            f" in {stats.copy_cycles}"
        )
    if stats.skipped_drafts:
        depth_str += f" skipped={stats.skipped_drafts} unused={stats.unused_drafts}"
    tpc = total_emits / stats.cycles if stats.cycles else 0.0
    logger.info(
        "MTP[%s] finish=%s tokens=%d cycles=%d tok/cycle=%.2f accept=%d/%d (%s)%s "
        "emits[init=%d,draft=%d,bonus=%d,verify=%d] "
        "timing[backbone=%.1fms mtp=%.1fms sample=%.1fms cache=%.1fms]",
        uid,
        finish_reason,
        total_emits,
        stats.cycles,
        tpc,
        stats.accepts,
        total_drafted,
        rate_str,
        depth_str,
        stats.init_emits,
        stats.draft_emits,
        stats.bonus_emits,
        stats.verify_emits,
        stats.backbone_ms,
        stats.mtp_head_ms,
        stats.sample_ms,
        stats.cache_ops_ms,
    )


def _bump_emit_stat(state: _MtpState, source: str) -> None:
    if source == "init":
        state.stats.init_emits += 1
    elif source == "draft":
        state.stats.draft_emits += 1
    elif source == "bonus":
        state.stats.bonus_emits += 1
    elif source == "verify":
        state.stats.verify_emits += 1


# ---------------------------------------------------------------------------
# Verify cycle: 2-token forward + accept/reject + MTP forward for next draft.
# ---------------------------------------------------------------------------


def _run_verify_cycle(gen_batch: Any, state: _MtpState) -> None:
    """Dispatch to the depth-k chain cycle or the PR-990 depth-1 legacy cycle."""
    if hasattr(state.draft_accept_lps, "verify_tree"):
        return state.draft_accept_lps.verify_tree(gen_batch, state)
    if state.chain:
        return _run_verify_cycle_chain(gen_batch, state)
    return _run_verify_cycle_legacy(gen_batch, state)


class SparseDraftQ:
    """Draft log-densities over per-position candidate ids, zero elsewhere.

    ``ids`` and ``logq`` are ``(k, C)``. Indexing yields the dense
    ``(vocab,)`` log row for consumers that need the full distribution.
    """

    def __init__(self, ids, logq, vocab: int):
        self.ids = ids
        self.logq = logq
        self.vocab = int(vocab)

    def __len__(self) -> int:
        return int(self.ids.shape[0])

    def __getitem__(self, index):
        import mlx.core as mx

        row = mx.full((self.vocab,), -float("inf"), dtype=mx.float32)
        return mx.put_along_axis(row, self.ids[index], self.logq[index], axis=-1)

    def arrays(self) -> list:
        return [self.ids, self.logq]


def _dense_q_rows(draft_accept_lps) -> list:
    if isinstance(draft_accept_lps, SparseDraftQ):
        return [draft_accept_lps[i] for i in range(len(draft_accept_lps))]
    return list(draft_accept_lps)


class _BlockRows(list):
    def __init__(self, rows, tops):
        super().__init__(rows)
        self.tops = tops


def _block_confidence(state: _MtpState) -> list | None:
    conf = getattr(state.draft_accept_lps, "conf", None)
    if conf is not None:
        return conf.tolist()
    width = int(state.drafts.shape[0])
    if not state.draft_lps or len(state.draft_lps) < width:
        return None
    if isinstance(state.draft_lps, _BlockRows):
        return state.draft_lps.tops.tolist()[:width]
    tops = [lp.max() for lp in state.draft_lps[:width]]
    return [math.exp(float(top)) for top in tops]


def _read_block_depth(state: _MtpState, sizer, sync) -> bool:
    width = int(state.drafts.shape[0])
    conf = None
    reading = getattr(sizer, "reading", None)
    if (
        not (state.copy_drafts or sync is not None or width < 2)
        and state.verifies_alone
        and not _plain_step_is_due(state)
    ):
        if reading is not None and not reading(width):
            if not sizer.whole_block():
                state.earlier_conf = None
                return False
            sizer.interrupt()
            state.earlier_conf = None
            return True
        conf = _block_confidence(state)
    if conf is None:
        state.earlier_conf = None
        return False
    state.block_ids = state.drafts.tolist()
    confirm = getattr(sizer, "confirm_copy", None)
    if confirm is not None and confirm(state.drafts, state.block_ids):
        # A full agreement remains eligible to extend a verbatim run.
        state.copy_drafts = True
        state.draft_lps = []
        state.draft_accept_lps = []
        sizer.interrupt()
        state.earlier_conf = None
        return True
    earlier, state.earlier_conf = state.earlier_conf, conf
    sizer.begin(earlier, width)
    _clip_block_drafts(state, sizer.choose(conf))
    return True


def _live_window_ready(gen_batch) -> bool:
    return _live_processors(_proc_list(gen_batch), 1) is None and bool(
        _is_greedy(gen_batch) or _sparse_top_k(_resolve_sampler(gen_batch))
    )


def _block_and_copy_rows(gen_batch, state: _MtpState) -> Optional[int]:
    model = gen_batch.model
    follows = _max_verify_rows(model, "_omlx_mtp_copies_follow_block")
    return _max_verify_rows(model) if follows and _clips_next_block(state) else None


def _follow_block_with_copy(gen_batch, state: _MtpState) -> None:
    rows = _block_and_copy_rows(gen_batch, state)
    if rows is None or state.context_copy is None:
        return
    kept = state.block_ids[: int(state.drafts.shape[0])]
    copied = state.context_copy.follow(kept, rows - 1 - len(kept))
    if not copied:
        return
    densities = _dense_q_rows(state.draft_accept_lps)
    copied_q = _copy_draft_q(copied, densities[0].shape[-1])
    state.block_ids = kept + copied
    state.drafts = mx.array(state.block_ids, dtype=mx.uint32)
    state.draft_accept_lps = densities + _dense_q_rows(copied_q)
    state.copied_tail = len(copied)


@contextlib.contextmanager
def _verify_window(depth, rows: int):
    if depth is None:
        yield
        return
    live_rows.settle(None)
    with live_rows.window(depth + 1, rows):
        yield


def _clip_block_drafts(state: _MtpState, limit: int) -> None:
    """Keep the first ``limit`` drafts of a block for this verify.

    Block drafters pick positions left to right, so a prefix of the block
    with its draft distributions is a complete proposal.
    """
    drafts = state.drafts
    if drafts is None or limit >= int(drafts.shape[0]):
        return
    state.drafts = drafts[:limit]
    if state.draft_lps:
        state.draft_lps = state.draft_lps[:limit]
    q = state.draft_accept_lps
    if isinstance(q, SparseDraftQ):
        clipped = SparseDraftQ(q.ids[:limit], q.logq[:limit], q.vocab)
        if getattr(q, "conf", None) is not None:
            clipped.conf = q.conf[:limit]
        state.draft_accept_lps = clipped
    elif q:
        state.draft_accept_lps = list(q)[:limit]


def _clip_to_shared_window(states: List[_MtpState]) -> None:
    """Clip the rows verifying this cycle to their shortest proposal.

    A copied window can be longer than the head's drafts. Rows of different
    lengths verify per row from extracted caches, and merging those back copies
    the whole batch KV. A chain or copy prefix is still a complete proposal.
    """
    lengths = [
        int(state.drafts.shape[0])
        for state in states
        if state.chain and not state.queue and state.drafts is not None
    ]
    if len(set(lengths)) < 2 or min(lengths) < 1:
        return
    limit = min(lengths)
    for state in states:
        if state.chain and not state.queue and state.drafts is not None:
            _clip_block_drafts(state, limit)


def _sparse_top_k(sampler) -> int:
    """Top-k of a sampler whose target filter is exactly top-p + top-k, else 0."""
    top_k = int(getattr(sampler, "top_k", 0) or 0)
    if (
        float(getattr(sampler, "temp", 0.0) or 0.0) <= 0.0
        or not 0 < top_k <= 64
        or float(getattr(sampler, "min_p", 0.0) or 0.0) != 0.0
        or float(getattr(sampler, "xtc_probability", 0.0) or 0.0) > 0.0
    ):
        return 0
    return top_k


def _sparse_support(values, ks, samplers, *, normalize: bool):
    ids, vals = fused_topk_logprobs(values, max(ks), normalize=normalize)
    return _filter_support(ids, vals, ks, samplers)


def _filter_support(ids, vals, ks, samplers):
    max_k = max(ks)
    if min(ks) < max_k:
        col = mx.arange(max_k, dtype=mx.int32)[None, None, :]
        k_lim = mx.array(ks, dtype=mx.int32)[:, None, None]
        vals = mx.where(col < k_lim, vals, -float("inf"))
    top_ps = [float(getattr(s, "top_p", 0.0) or 0.0) for s in samplers]
    if any(0.0 < p < 1.0 for p in top_ps):
        probs = mx.exp(vals)
        tp = (
            top_ps[0]
            if len(set(top_ps)) == 1
            else mx.array(
                [p if 0.0 < p < 1.0 else float("inf") for p in top_ps],
                dtype=mx.float32,
            )[:, None, None]
        )
        vals = mx.where(mx.cumsum(probs, axis=-1) - probs < tp, vals, -float("inf"))
    temps = [float(s.temp) for s in samplers]
    inv_temp = (
        1.0 / temps[0]
        if len(set(temps)) == 1
        else mx.array([1.0 / t for t in temps], dtype=mx.float32)[:, None, None]
    )
    scaled = vals * inv_temp
    logp = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
    return ids, logp


def _stochastic_verify_tokens_sparse(
    sampler,
    combined_lp,
    drafts,
    draft_accept_lps,
    top_k,
    *,
    normalize: bool = False,
    limit=None,
    defer_bonus: bool = False,
):
    """``_stochastic_verify_tokens`` on the target's top-k support only.

    With a top-k filter the target density p is zero outside its top-k
    tokens, and so are the residual max(p - q, 0) and the bonus draw. Only the
    draft densities q are read at the needed ids, so no vocab-wide op runs
    after the top-k selection. The sampled distributions are unchanged.
    """
    ids, logp = _sparse_support(combined_lp, [top_k], [sampler], normalize=normalize)
    return _verify_on_support_batch(
        ids[None],
        logp[None],
        drafts[None],
        [draft_accept_lps],
        limit,
        defer_bonus=defer_bonus,
    )[0]


def _q_at_and_sup(ids_k, d, draft_accept_lps_list):
    k = int(d.shape[1])
    if all(isinstance(q, SparseDraftQ) for q in draft_accept_lps_list):
        widths = [int(q.ids.shape[-1]) for q in draft_accept_lps_list]
        max_c = max(widths)
        if min(widths) == max_c:
            q_ids = mx.stack(
                [q.ids[:k].astype(mx.int32) for q in draft_accept_lps_list]
            )
            q_lp = mx.stack(
                [q.logq[:k].astype(mx.float32) for q in draft_accept_lps_list]
            )
        else:
            q_ids = mx.stack(
                [
                    mx.pad(
                        q.ids[:k].astype(mx.int32),
                        [(0, 0), (0, max_c - w)],
                        constant_values=-1,
                    )
                    for q, w in zip(draft_accept_lps_list, widths)
                ]
            )
            q_lp = mx.stack(
                [
                    mx.pad(
                        q.logq[:k].astype(mx.float32),
                        [(0, 0), (0, max_c - w)],
                        constant_values=-float("inf"),
                    )
                    for q, w in zip(draft_accept_lps_list, widths)
                ]
            )
        q_hit = q_ids == d[:, :, None]
        q_at = mx.where(
            mx.any(q_hit, axis=-1),
            mx.sum(mx.where(q_hit, q_lp, 0.0), axis=-1),
            -float("inf"),
        )
        match = ids_k[:, :, :, None] == q_ids[:, :, None, :]
        q_sup = mx.sum(mx.where(match, mx.exp(q_lp)[:, :, None, :], 0.0), axis=-1)
        return q_at, q_sup
    if not any(isinstance(q, SparseDraftQ) for q in draft_accept_lps_list):
        q_rows = mx.stack([mx.stack(q[:k]) for q in draft_accept_lps_list])
        q_at = mx.take_along_axis(q_rows, d[:, :, None], axis=-1).squeeze(-1)
        q_sup = mx.exp(mx.take_along_axis(q_rows, ids_k, axis=-1).astype(mx.float32))
        return q_at, q_sup
    pairs = [
        _q_at_and_sup(ids_k[i : i + 1], d[i : i + 1], [q])
        for i, q in enumerate(draft_accept_lps_list)
    ]
    return (
        mx.concatenate([pair[0] for pair in pairs], axis=0),
        mx.concatenate([pair[1] for pair in pairs], axis=0),
    )


def _accept_block(ratio, p, q, limit=None):
    # https://arxiv.org/abs/2403.10444
    k = ratio.shape[-1]
    walk = mx.cumsum(ratio, axis=-1)
    reach = mx.exp(walk - mx.maximum(mx.cummax(walk, axis=-1), 0.0))
    before = mx.concatenate([mx.ones_like(reach[..., :1]), reach[..., :-1]], axis=-1)
    residual = mx.maximum(before[..., None] * p - q, 0.0)
    mass = residual.sum(axis=-1)
    ends = mx.concatenate([mass[..., 1:], reach[..., -1:]], axis=-1)
    total = mx.concatenate(
        [mass[..., 1:] + 1.0 - reach[..., :-1], mx.ones_like(reach[..., :1])], axis=-1
    )
    count = mx.arange(1, k + 1)
    if limit is not None:
        ends = mx.where(count == limit, reach, mx.where(count < limit, ends, 0.0))
        total = mx.where(count == limit, 1.0, total)
        residual = mx.where((count - 1 == limit)[..., None], p, residual)
    stops = mx.random.uniform(shape=ratio.shape) * total < ends
    kept = (stops * count).max(axis=-1, keepdims=True)
    return kept, mx.where(residual.sum(axis=-1, keepdims=True) > 0, residual, p)


def _verify_on_support_batch(
    ids, logp, drafts, draft_accept_lps_list, limit=None, *, defer_bonus=False
):
    batch, k = int(drafts.shape[0]), int(drafts.shape[1])
    ids = ids.astype(mx.int32)
    d = drafts.astype(mx.int32)
    hit = ids[:, :k] == d[:, :, None]
    p_at = mx.where(
        mx.any(hit, axis=-1),
        mx.sum(mx.where(hit, logp[:, :k], 0.0), axis=-1),
        -float("inf"),
    )
    q_at, q_sup = _q_at_and_sup(ids[:, :k], d, draft_accept_lps_list)
    m_arr, res_dist = _accept_block(p_at - q_at, mx.exp(logp[:, :k]), q_sup, limit)
    res_pos = mx.random.categorical(mx.log(res_dist))
    res_samples = mx.take_along_axis(
        ids[:, :k], res_pos[:, :, None], axis=-1
    ).squeeze(-1)
    if defer_bonus:
        # A rejected proposal uses a residual, never the bonus slot.
        bonus_tok = res_samples[:, -1:]
    else:
        bonus_pos = mx.random.categorical(logp[:, k])
        bonus_tok = mx.take_along_axis(ids[:, k], bonus_pos[:, None], axis=-1)
    return mx.concatenate(
        [
            m_arr.astype(mx.int32),
            d,
            res_samples,
            bonus_tok,
        ],
        axis=1,
    )


def _verify_on_support(ids, logp, drafts, draft_accept_lps, limit=None):
    return _verify_on_support_batch(
        ids[None], logp[None], drafts[None], [draft_accept_lps], limit
    )[0]


_NUCLEUS_CANDIDATES = 512
_MIN_P_CANDIDATES = 256
_MIN_P_DRAFT_CANDIDATES = 64


def _min_p_eligible(sampler, vocab: int) -> bool:
    return (
        vocab > 2 * _MIN_P_CANDIDATES
        and float(getattr(sampler, "temp", 0.0) or 0.0) > 0.0
        and 0.0 < float(getattr(sampler, "min_p", 0.0) or 0.0) < 1.0
        and not 0.0 < float(getattr(sampler, "top_p", 0.0) or 0.0) < 1.0
        and int(getattr(sampler, "top_k", 0) or 0) == 0
        and int(getattr(sampler, "min_tokens_to_keep", 1) or 1) == 1
        and float(getattr(sampler, "xtc_probability", 0.0) or 0.0) <= 0.0
        and getattr(sampler, "_mtp_sampling_logits", None) is not None
    )


def _draft_candidates_kwargs(model) -> dict:
    forward = getattr(type(_mtp_language_model(model)), "mtp_forward", None)
    narrows = getattr(forward, "_omlx_draft_candidates", False)
    return {"candidates": True} if narrows else {}


def _min_p_support(samplers, logits):
    log_min_p, inv_temp = (
        mx.array(row, dtype=mx.float32)[:, None, None]
        for row in (
            [math.log(s.min_p) for s in samplers],
            [1.0 / s.temp for s in samplers],
        )
    )
    ids = top_k_indices_wide(logits, _MIN_P_CANDIDATES)
    vals = mx.take_along_axis(logits, ids, axis=-1).astype(mx.float32)
    cutoff = vals.max(axis=-1, keepdims=True) + log_min_p
    exact = mx.all(vals.min(axis=-1, keepdims=True) < cutoff, axis=(-2, -1))
    scaled = mx.where(vals < cutoff, -float("inf"), vals) * inv_temp
    logp = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
    return ids, logp, exact


def _nucleus_verify_eligible(sampler, vocab: int) -> bool:
    top_p = float(getattr(sampler, "top_p", 0.0) or 0.0)
    return (
        vocab > 2 * _NUCLEUS_CANDIDATES
        and float(getattr(sampler, "temp", 0.0) or 0.0) > 0.0
        and 0.0 < top_p < 1.0
        and int(getattr(sampler, "top_k", 0) or 0) == 0
        and float(getattr(sampler, "min_p", 0.0) or 0.0) == 0.0
        and float(getattr(sampler, "xtc_probability", 0.0) or 0.0) <= 0.0
        and getattr(sampler, "_mtp_sampling_logits", None) is not None
    )


def _nucleus_support_core(combined_lp, top_p, inv_temp):
    ids = top_k_indices_wide(combined_lp, _NUCLEUS_CANDIDATES)
    vals = mx.take_along_axis(combined_lp, ids, axis=-1)
    order = mx.argsort(-vals.astype(mx.float32), axis=-1)
    vals = mx.take_along_axis(vals, order, axis=-1)
    ids = mx.take_along_axis(ids, order, axis=-1)
    # Same rule as apply_top_p: drop a token once the mass above it reaches top_p.
    probs = mx.exp(vals.astype(mx.float32))
    total = mx.exp(combined_lp.astype(mx.float32)).sum(axis=-1, keepdims=True)
    mass_above = mx.cumsum(probs, axis=-1, inclusive=False)
    num_kept = (mass_above < top_p * total).sum(axis=-1, keepdims=True).astype(
        mx.int32
    )
    cutoff = mx.take_along_axis(vals, num_kept - 1, axis=-1)
    exact = mx.all(vals[..., -1:] < cutoff, axis=(-2, -1))
    scaled = (mx.where(vals < cutoff, -float("inf"), vals) * inv_temp).astype(
        mx.float32
    )
    logp = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
    return ids, logp, exact


def _nucleus_support(sampler, combined_lp):
    return _nucleus_support_core(
        combined_lp, float(sampler.top_p), 1.0 / float(sampler.temp)
    )


def _packed_packet(samplers, logits, layout, drafts, draft_accept_lps_list):
    k = int(drafts.shape[1])
    limit = layout.counts[:, None] - 1
    d = drafts.astype(mx.int32)
    if samplers is None:
        nexts = layout.spread(mx.argmax(logits[0], axis=-1).astype(mx.int32))
        hits = mx.logical_and(nexts[:, :k] == d, mx.arange(k) < limit)
        kept = mx.cumprod(hits.astype(mx.int32), axis=1).sum(axis=1, keepdims=True)
    else:
        ks = [_sparse_top_k(s) for s in samplers]
        ids, vals = fused_topk_logprobs(logits, max(ks), normalize=True)
        ids, logp = _filter_support(
            layout.spread(ids[0]), layout.spread(vals[0]), ks, samplers
        )
        settled = _verify_on_support_batch(ids, logp, d, draft_accept_lps_list, limit)
        kept, nexts = settled[:, :1], settled[:, k + 1 :]
    anchors = mx.take_along_axis(nexts, kept, axis=1)
    return mx.concatenate([kept, layout.counts[:, None], d, nexts], axis=1), anchors


def _verify_stochastic_batch(samplers, logits, drafts, draft_accept_lps_list):
    ks = [_sparse_top_k(s) for s in samplers]
    if all(ks):
        ids, logp = _sparse_support(logits, ks, samplers, normalize=True)
        packet = _verify_on_support_batch(ids, logp, drafts, draft_accept_lps_list)
        return (
            mx.concatenate(
                [packet, mx.ones((len(samplers), 1), dtype=mx.int32)], axis=1
            ),
            None,
        )
    vocab = int(logits.shape[-1])
    if all(_nucleus_verify_eligible(s, vocab) for s in samplers):
        lp = _logprobs(logits)
        top_ps = [float(s.top_p) for s in samplers]
        temps = [float(s.temp) for s in samplers]
        top_p = (
            top_ps[0]
            if len(set(top_ps)) == 1
            else mx.array(top_ps, dtype=mx.float32)[:, None, None]
        )
        inv_temp = (
            1.0 / temps[0]
            if len(set(temps)) == 1
            else mx.array([1.0 / t for t in temps], dtype=lp.dtype)[:, None, None]
        )
        ids, logp, exact = _nucleus_support_core(lp, top_p, inv_temp)
        packet = _verify_on_support_batch(ids, logp, drafts, draft_accept_lps_list)
        return mx.concatenate([packet, exact.astype(mx.int32)[:, None]], axis=1), lp
    if all(_min_p_eligible(s, vocab) for s in samplers):
        ids, logp, exact = _min_p_support(samplers, logits)
        packet = _verify_on_support_batch(ids, logp, drafts, draft_accept_lps_list)
        return mx.concatenate([packet, exact.astype(mx.int32)[:, None]], axis=1), None
    if not any(ks):
        lp = _logprobs(logits)
        host_arr = mx.stack(
            [
                _verify_stochastic(
                    samplers[i], lp[i], drafts[i], draft_accept_lps_list[i]
                )
                for i in range(len(samplers))
            ]
        )
        return host_arr, lp
    packets = []
    for i, sampler in enumerate(samplers):
        if ks[i]:
            pkt = _stochastic_verify_tokens_sparse(
                sampler,
                logits[i],
                drafts[i],
                draft_accept_lps_list[i],
                ks[i],
                normalize=True,
            )
            packets.append(mx.concatenate([pkt, mx.ones((1,), dtype=mx.int32)]))
        else:
            packets.append(
                _verify_stochastic(
                    sampler,
                    _logprobs(logits[i]),
                    drafts[i],
                    draft_accept_lps_list[i],
                )
            )
    return mx.stack(packets), None


def _verify_stochastic(sampler, combined_lp, drafts, draft_accept_lps, *, rows=None):
    """``_stochastic_verify_tokens`` packet plus a trailing 1 when it is valid."""
    import mlx.core as mx

    if int(drafts.shape[0]) > 0 and _nucleus_verify_eligible(
        sampler, combined_lp.shape[-1]
    ):
        ids, logp, exact = _nucleus_support(sampler, combined_lp)
        packet = _verify_on_support(ids, logp, drafts, draft_accept_lps)
        return mx.concatenate([packet, exact.astype(mx.int32).reshape(1)])
    if int(drafts.shape[0]) > 0 and _min_p_eligible(sampler, combined_lp.shape[-1]):
        logits = combined_lp if rows is None else rows
        return _verify_stochastic_batch(
            [sampler], logits[None], drafts[None], [draft_accept_lps]
        )[0][0]
    packet = _stochastic_verify_tokens(sampler, combined_lp, drafts, draft_accept_lps)
    return mx.concatenate([packet, mx.ones((1,), dtype=mx.int32)])


def _settled_verify(host, sampler, combined_lp, drafts, draft_accept_lps):
    """Host packet of ``_verify_stochastic``, redrawn densely when not valid.

    Validity depends only on the logits, so the redraw keeps the distribution.
    """
    *packet, exact = host
    if exact:
        return packet
    return _stochastic_verify_tokens(
        sampler, combined_lp, drafts, draft_accept_lps
    ).tolist()


def _stochastic_verify_tokens(sampler, combined_lp, drafts, draft_accept_lps):
    """Build acceptance and correction tokens without a host synchronization."""
    import mlx.core as mx

    k = int(drafts.shape[0])
    top_k = _sparse_top_k(sampler)
    if top_k and k > 0:
        return _stochastic_verify_tokens_sparse(
            sampler, combined_lp, drafts, draft_accept_lps, top_k
        )
    sampling_logits = getattr(sampler, "_mtp_sampling_logits", None)
    filtered = None
    if sampling_logits is None:
        accept_rows = _accept_lp_for(sampler, combined_lp)
    else:
        filtered = sampling_logits(combined_lp)
        density = filtered.astype(mx.float32)
        accept_rows = density - mx.logsumexp(density, axis=-1, keepdims=True)
    q_rows = mx.stack(_dense_q_rows(draft_accept_lps))  # (k, V)
    idx = drafts.astype(mx.int32)[:, None]
    p_at = mx.take_along_axis(accept_rows[:k], idx, axis=-1).squeeze(-1)
    q_at = mx.take_along_axis(q_rows, idx, axis=-1).squeeze(-1)
    m_arr, res_dist = _accept_block(
        p_at - q_at, mx.exp(accept_rows[:k]), mx.exp(q_rows)
    )
    res_samples = mx.random.categorical(mx.log(res_dist))  # (k,)
    bonus_tok = (
        sampler(combined_lp[k : k + 1])
        if filtered is None
        else mx.random.categorical(filtered[k : k + 1])
    ).reshape(1)
    return mx.concatenate(
        [
            m_arr.astype(mx.int32),
            drafts.astype(mx.int32),
            res_samples.astype(mx.int32),
            bonus_tok.astype(mx.int32),
        ]
    )


def _predraft(gen_batch, state, drafter, captured, host_arr, m_arr, anchor) -> bool:
    """Queue the next block draft behind this cycle's acceptance, pre-sync."""
    import mlx.core as mx

    predraft = getattr(drafter, "predraft", None)
    if predraft is None or captured is None:
        return False
    # Scheduled alone, the host read gets its own completion event; read as
    # an input of the draft it would wait for the whole draft.
    mx.async_eval(host_arr)
    return bool(predraft(gen_batch, state, captured, m_arr + 1, anchor))


_SHARED_COPY_ROWS = 32


def _max_verify_rows(
    model: Any, attribute: str = "_omlx_mtp_max_verify_rows"
) -> Optional[int]:
    """The target's ``_omlx_mtp_max_verify_rows`` cap, or None without one."""
    for candidate in (
        model,
        getattr(model, "_language_model", None),
        getattr(model, "language_model", None),
    ):
        rows = getattr(candidate, attribute, None)
        if rows is not None:
            return int(rows)
    return None


def _tokens_to_commit_boundary(gen_batch):
    align = int(getattr(gen_batch.model, "_omlx_mtp_commit_align", 0) or 0)
    return align - len(gen_batch.tokens[0]) % align if align > 0 else 0


def _wide_copy_rows(model):
    return _max_verify_rows(model, "_omlx_mtp_wide_copy_rows")


def _widest_copy(gen_batch, state, committed_ids):
    rows = _wide_copy_rows(gen_batch.model)
    alone = state.batch_rows == 1 or _shared_verify_width(gen_batch.model) > 0
    if rows is None or (alone and _is_greedy(gen_batch)):
        return _context_copy.MAX_COPY
    if state.batch_rows > 1:
        rows = min(_SHARED_COPY_ROWS, rows // state.batch_rows)
    align = int(getattr(gen_batch.model, "_omlx_mtp_commit_align", 0) or 0)
    if align > 0:
        committed = len(gen_batch.tokens[0]) + len(committed_ids)
        rows = min(rows, align - committed % align)
    return max(_context_copy.MAX_COPY, rows - 1)


def _context_copy_drafts(
    gen_batch: Any,
    state: _MtpState,
    committed_ids: List[int],
    block: Optional[int] = None,
) -> List[int]:
    """Draft the next window by copying from the context, if it repeats.

    Singleton chain cycles. Greedy acceptance is exact token equality against
    the target's own argmax; sampled acceptance treats the copy as a draft
    distribution with all its mass on the copied token (``_copy_draft_q``),
    so the Leviathan/Chen rule keeps the sampled distribution exact. Either
    way any draft source leaves the output distribution unchanged. Returns
    ``[]`` when the MTP head should draft instead. With ``block``, only a copy
    of exactly that many tokens replaces the drafter's block, except a
    verbatim copy on a target with 16-row windows, which may run past it.
    """
    if state.context_copy is None:
        # A wide copy verifies MAX_COPY + 1 rows. A declared verify cap decides
        # (GLM-5.3's indexer pool rolls back at most 8 rows, Inkling 2 verifies
        # 16); without one only row-exact targets cover 16-row windows.
        cap = _max_verify_rows(gen_batch.model)
        state.context_copy = _context_copy.ContextCopy(
            wide_window=(
                cap > _context_copy.MAX_COPY
                if cap is not None
                else _row_exact_verify(gen_batch.model)
            ),
            wide_after_one_window=bool(
                getattr(_drafter_for(gen_batch.model), "wide_after_one_window", False)
                or _max_verify_rows(gen_batch.model, "_omlx_mtp_wide_after_one_window")
            ),
            block=block,
            tokenizer=getattr(gen_batch.model, "_omlx_copy_tokenizer", None),
        )
    copier = state.context_copy
    state.copy_untimed = copier.extend(gen_batch.tokens[0], committed_ids)
    # The next cycle emits up to len(drafts) + 1 tokens after the queued ones.
    room = (
        gen_batch.max_tokens[0] - gen_batch._num_tokens[0] - len(committed_ids) - 1
    )
    wide_room = min(room, _widest_copy(gen_batch, state, committed_ids))
    if block is None and _dspark_host(gen_batch.model) is not None:
        # Copies verify in DSpark's window sizes, and only a copy that fills
        # the block replaces it: DSpark already drafts repeated text accurately.
        block = state.depth
    if block is None:
        return copier.propose(wide_room)
    if copier.wide_window:
        copied = copier.propose(min(room, block), wide_limit=wide_room)
        if len(copied) > block:
            return copied
    else:
        copied = copier.propose(min(room, block))
    if _block_and_copy_rows(gen_batch, state) is not None:
        return []
    return copied if len(copied) == block else []


def _draft_from_copy(gen_batch, state, copied, vocab):
    state.drafts = mx.array(copied, dtype=mx.uint32)
    state.draft_lps = []
    # Invariant: q puts all its mass on the copied token.
    state.draft_accept_lps = (
        [] if _is_greedy(gen_batch) else _copy_draft_q(copied, vocab)
    )
    state.copy_drafts = True


def _copy_draft_q(copied: List[int], vocab: int) -> SparseDraftQ:
    """One-hot draft distributions for a copied window."""
    import mlx.core as mx

    ids = mx.array(copied, dtype=mx.int32)[:, None]
    return SparseDraftQ(ids, mx.zeros(ids.shape, dtype=mx.float32), vocab)


_MISSING_CYCLE_INPUTS = "chain cycle entered without next_main / drafts"


def _share_cycle_inputs(sync: Any, state: _MtpState) -> None:
    """Every cluster rank verifies rank zero's tokens, or leaves MTP with it."""
    import mlx.core as mx

    follower = not sync.is_leader
    ready = state.next_main is not None and state.drafts is not None
    lead = ready and not follower
    main_ids, shared_drafts, reason = sync.share_cycle_inputs(
        state.next_main.tolist() if lead else None,
        state.drafts.tolist() if lead else None,
        fallback=None if ready or follower else _MISSING_CYCLE_INPUTS,
    )
    if reason:
        raise _MtpStepFallback(reason)
    if follower:
        state.next_main = mx.array(main_ids, dtype=mx.uint32)
        state.drafts = mx.array(shared_drafts, dtype=mx.uint32)


@dataclass(slots=True)
class _LazyCycle:
    drafted: _MtpState
    anchor: Any
    front: Any
    base: int
    predicted: int | None = None
    tail: tuple | None = None
    prepared_head: tuple | None = None


@dataclass(slots=True)
class _SampleTail:
    controller: _DepthController
    scores: mx.array
    drafts: mx.array
    matcher: object

    def choose(self) -> int:
        n = self.drafts.size
        probs = self.scores.tolist()
        if not all(0.0 < p <= 1.0 for p in probs):
            return n
        # A draft can pass at low q. This estimate only prices the cost of
        # a second forward. The acceptance test still uses the original p/q.
        cost = self.controller._t_est(0) * math.sqrt(math.prod(probs))
        if cost >= self.controller._marginal_est():
            return n
        return n - 1

    def guarded(self) -> int:
        keep = self.choose()
        if keep < self.drafts.size:
            # An EOS or stop string can clamp a full accept inside the
            # committed prefix. Such windows need the original transaction.
            probe = copy.copy(self.matcher)
            if any(probe.advance(t) for t in self.drafts.tolist()):
                return self.drafts.size
        return keep


def _replay_verified(batch, transaction, accepted, error):
    # Do not retry a failed GPU stream. A recoverable host error can occur
    # between segment commits. Replaying just the confirmed window keeps the
    # original visual/KV prefix, accepted draws and sampler position intact.
    rewind = getattr(transaction, "rewind_window", None)
    if (
        is_command_buffer_error(error)
        or is_metal_out_of_memory(error)
        or rewind is None
    ):
        raise error
    if isinstance(accepted, mx.array):
        accepted = accepted.tolist()
    ids = mx.array([[batch.tokens[0][-1], *accepted]], dtype=mx.uint32)
    width = ids.shape[1]
    rewind()
    logits, hidden, end = _call_backbone(
        batch.model, ids, batch.prompt_cache, n_confirmed=width
    )
    if end is not None:
        batch.model.rollback_speculative_cache(
            batch.prompt_cache, end, width - 1, width
        )
    logger.warning("MTP replayed %d confirmed rows after a commit failure", width)
    return logits[:, -1:], hidden[:, -1:]


def _sample_last_row(batch, state, transaction, width, sampler, top_k):
    commit = batch.model.rollback_speculative_cache
    try:
        commit(batch.prompt_cache, transaction, width - 1, width)
        tail = state.drafts[-1:].reshape(1, 1)
        logits, hidden, end = _call_backbone(
            batch.model, tail, batch.prompt_cache, n_confirmed=1
        )
        if end is not None:
            commit(batch.prompt_cache, end, 0, 1)
    except (RuntimeError, ValueError) as exc:
        logits, hidden = _replay_verified(batch, transaction, state.drafts, exc)

    # No bonus draw until the entire accepted window is committed.
    ids, lp = _sparse_support(logits[0], [top_k], [sampler], normalize=True)
    pos = mx.random.categorical(lp)
    token = mx.take_along_axis(ids, pos[:, None], axis=-1)
    return int(token.item()), _logprobs(logits[0]), hidden


@dataclass(slots=True)
class _VerifyPrefix:
    controller: _DepthController
    scores: mx.array
    probs: list[float] | None = None

    def choose(self) -> int:
        self.probs = self.scores.tolist()
        ctrl = self.controller
        proposed = len(self.probs)
        if not all(0.0 < p <= 1.0 for p in self.probs):
            return proposed
        keep = 1
        # A row must earn the same expected tokens per millisecond as
        # the current chain. Only a matching prefix earns another token.
        price = ctrl._score(proposed) * ctrl._marginal_est()
        if not 0.0 < price < 1.0:
            return proposed
        mass = 1.0
        for d, p in enumerate(self.probs, 1):
            mass *= p
            if mass < price:
                break
            keep = d
        return keep

    def shorten(self, state: _MtpState, keep: int) -> int:
        ids = state.drafts.tolist()
        state.drafts = mx.array(ids[:keep], dtype=mx.uint32)
        state.draft_confidence = (
            state.drafts,
            mx.array(self.probs[:keep], dtype=mx.float32),
        )
        return ids[keep]


def _adaptive_prefix_ready(gen_batch, state, k, allow_sampling=False) -> bool:
    return (
        1 <= k <= 3
        and getattr(state, "draft_confidence", None) is not None
        and state.draft_confidence[0] is state.drafts
        and state.draft_confidence[1].size == k
        and (
            _is_greedy(gen_batch)
            or (
                allow_sampling
                and isinstance(state.draft_accept_lps, SparseDraftQ)
                and 0 < _sparse_top_k(_resolve_sampler(gen_batch)) <= 32
            )
        )
        and _can_predict_prefix(gen_batch, state, True)
        and callable(getattr(gen_batch.model, "rollback_speculative_cache", None))
        and _drafts_before_commit(gen_batch.model)
        and gen_batch.max_tokens[0] - gen_batch._num_tokens[0] > k + 1
        and not 0 < _tokens_to_commit_boundary(gen_batch) <= k + 2
    )


def _lazy_cycle_ready(gen_batch, state, gdn_states, k) -> bool:
    model = gen_batch.model
    if state.controller is not None:
        return gdn_states is not None and _adaptive_prefix_ready(
            gen_batch, state, k, allow_sampling=True
        )
    return (
        1 <= k <= _context_copy.MAX_COPY
        and gdn_states is not None
        and state.depth == 1
        and callable(getattr(_mtp_language_model(model), "mtp_verify_front", None))
        and _drafts_before_commit(model)
        and _coarse_draft_head(model) is not None
        and not _live_processors(_proc_list(gen_batch), k + 2)
        and (_is_greedy(gen_batch) or 0 < _sparse_top_k(_resolve_sampler(gen_batch)) <= 32)
    )


def _abort_prefix_prediction(state, base):
    # QSA can advance its index before appending K/V. Even trim(0) rolls
    # that index and its pooled blocks back to the committed K/V offset.
    head = state.mtp_cache[0]
    head.trim(max(0, head.offset - base))
    state.hist_offset = base


def _queue_lazy_cycle(
    gen_batch, state, hidden, host_arr, m_arr, anchor, k, *, sampled=False
):
    # mlx: evaluated alone, the packet gets its own completion event.
    mx.async_eval(host_arr)
    base = state.hist_offset
    if not state.head_clone:
        _mtp_head_trim_to(state.mtp_cache, base)
    m_arr = m_arr.astype(mx.int32)
    anchor = _ensure_uint32(anchor).reshape(1)
    drafted = copy.copy(state)
    if state.controller is not None:
        predicted = min(_likely_prefix(state.draft_confidence[1]), hidden.shape[1] - 1)
        ids = (
            mx.concatenate([state.drafts[:predicted], anchor]) if predicted else anchor
        )
        try:
            tail = _chain_next_drafts(
                gen_batch,
                drafted,
                hidden[:, : predicted + 1],
                ids,
                None,
                depth=1,
                forecast=sampled,
            )
        except BaseException:
            _abort_prefix_prediction(state, base)
            raise
        if state.controller.cur > 1 and tail is None:
            # The head declined confidence capture, so rebuild at the real depth.
            _mtp_head_trim_to(state.mtp_cache, base)
            return None
        if sampled:
            return _LazyCycle(
                drafted, anchor, None, base, predicted, prepared_head=tail
            )
        return _LazyCycle(drafted, anchor, None, base, predicted, tail)
    rows = mx.concatenate([_ensure_uint32(state.drafts), anchor])
    committed = mx.where(mx.arange(k + 1) < m_arr, rows, anchor)
    _chain_next_drafts(
        gen_batch, drafted, hidden[:, : k + 1], committed, None, depth=1, row=m_arr
    )
    inputs = mx.concatenate([anchor, drafted.drafts])[None]
    front = _call_verify_front(
        gen_batch.model,
        inputs,
        gen_batch.prompt_cache,
        m_arr,
        sampled=not _is_greedy(gen_batch),
    )
    return _LazyCycle(drafted, anchor, front, base)


def _continue_prediction(model, state, head, hidden, depth):
    cache = _chain_tail_caches(model, state.mtp_cache) or state.mtp_cache
    tokens = [state.drafts]
    confidence = [state.draft_confidence[1]]
    for j in range(1, depth):
        source, hidden = head.hidden(hidden, tokens[-1].reshape(1, 1), cache)
        tokens.append(head.greedy_token(source, confidence))
        if j + 1 < depth:
            mx.async_eval(tokens[-1], hidden)
    state.drafts = mx.concatenate(tokens)
    scores = mx.concatenate(confidence)
    state.draft_confidence = (state.drafts, scores)
    mx.async_eval(state.drafts, scores)


def _call_verify_front(model, inputs, cache, accepted, sampled):
    _rollback_mod.set_undo_armed(True)
    _set_verify_qmm_armed(
        True,
        row_exact=_row_exact_verify(model, inputs.shape[1] if sampled else 0, cache),
    )
    try:
        return _mtp_language_model(model).mtp_verify_front(inputs, cache, accepted)
    finally:
        _set_verify_qmm_armed(False)
        _rollback_mod.set_undo_armed(False)


def _discard_lazy_cycle(state, lazy) -> None:
    _mtp_head_trim_to(state.mtp_cache, lazy.base)


def _run_verify_cycle_chain(
    gen_batch: Any,
    state: _MtpState,
    *,
    verify_result=None,
    commit_cache=None,
    verify_ms=0.0,
    defer_commit=False,
    greedy_result=None,
    stochastic_result=None,
    draft_jobs=None,
) -> None:
    """One depth-k verify cycle.

    Verify ``[next_main, d1..dk]`` in a single backbone forward with
    ``n_confirmed=1``. Greedy acceptance is computed in-graph, so the whole
    cycle costs exactly ONE host sync (a ~2k-int ``tolist``); the next draft
    chain is dispatched with ``mx.async_eval`` and resolves inside the next
    cycle's sync. Emits ``m + 1`` tokens per cycle (m = accepted drafts, plus
    bonus on full accept or the verify-position correction on reject).
    """
    import time

    import mlx.core as mx

    sync = _cluster_mtp(gen_batch.model)
    follower = sync is not None and not sync.is_leader
    seed = None
    if sync is not None and not state.cluster_inputs_shared:
        _share_cycle_inputs(sync, state)
    state.cluster_inputs_shared = False
    if state.next_main is None or state.drafts is None:
        raise _MtpStepFallback(_MISSING_CYCLE_INPUTS)

    sampler = _resolve_sampler(gen_batch)
    procs = _proc_list(gen_batch)
    is_greedy = _is_greedy(gen_batch)
    drafter = _drafter_for(gen_batch.model)
    state.live_depth = None
    sizer = state.depth_sizer
    reads = sizer is not None and sizer.reads
    clipped = (
        reads and verify_result is None and _read_block_depth(state, sizer, sync)
    )
    if clipped:
        _follow_block_with_copy(gen_batch, state)
    if (
        not clipped
        and drafter is not None
        and verify_result is None
        and not (state.copy_drafts and int(state.drafts.shape[0]) > drafter.depth)
    ):
        # A shared verify was already built from the drafts it was given. A
        # copy longer than the block is not the drafter's block to clip.
        limit = state.controller.cur if state.controller is not None else state.depth
        if reads:
            sizer.interrupt()
        elif sizer is not None:
            conf = getattr(state.draft_accept_lps, "conf", None)
            if (
                conf is None
                or state.copy_drafts
                or sync is not None
                or limit < 1
                or not state.verifies_alone
                or _live_processors(procs, int(state.drafts.shape[0]) + 1) is not None
            ):
                sizer.interrupt()
                state.earlier_conf = None
            elif int(state.drafts.shape[0]) != sizer.max_depth:
                sizer.begin_fixed()
                state.earlier_conf = None
            else:
                earlier, state.earlier_conf = state.earlier_conf, conf
                sizer.begin(None if earlier is None else earlier.tolist())
                state.live_depth = sizer.depth(conf)
                limit = sizer.max_depth
        _clip_block_drafts(state, limit)
    elif not clipped and sizer is not None:
        sizer.interrupt()
        state.earlier_conf = None
    queued, state.verify_front = state.verify_front, None
    # Adaptive depth: the chain may have drafted fewer than state.depth
    # tokens this cycle — the verify window follows the actual drafts.
    k = int(state.drafts.shape[0])
    copy_cycle = state.copy_drafts
    cycle_t0 = time.perf_counter()
    prefix = None
    delayed = False
    omitted = None
    proposed = k
    if (
        k > 1
        and state.controller is not None
        and drafter is None
        and verify_result is None
        and greedy_result is None
        and stochastic_result is None
        and commit_cache is None
        and draft_jobs is None
        and not defer_commit
        and queued is None
        and _adaptive_prefix_ready(gen_batch, state, k, allow_sampling=True)
        and 0 in state.controller.t
    ):
        scores = state.draft_confidence[1]
        if is_greedy:
            prefix = _VerifyPrefix(state.controller, scores)
        else:
            prefix = _SampleTail(
                state.controller, scores, state.drafts, gen_batch._matchers[0]
            )

    if clipped and state.block_ids:
        window = mx.array([state.next_main.tolist() + state.block_ids[:k]], dtype=mx.uint32)
    else:
        window = mx.concatenate([state.next_main, state.drafts])[None, :]
    state.block_ids = []

    # Token buffer per input position (mirrors PR 990 _step_backbone). Row j's
    # processor prefix is everything before that input position.
    prev_rows: List[Optional[Any]] = [None] * (k + 1)
    rows_from = 0
    if procs is not None:
        buf = gen_batch._token_context[0]
        rows_from = buf._size
        prev_rows[0] = buf.update_and_fetch(state.next_main)
        for j in range(k):
            prev_rows[j + 1] = buf.update_and_fetch(state.drafts[j : j + 1])
    # Inert processors skip the rows and advance over the emitted tokens below.
    verify_procs = _live_processors(procs, k + 1)
    deferred_procs = [p for p in procs or [] if p not in (verify_procs or [])]

    # --- backbone verify forward + single host sync ---
    t0 = time.perf_counter()
    if verify_result is None:
        resume = None
        if (
            queued is not None
            and queued[1] is state.next_main
            and queued[2] is state.drafts
        ):
            lang = _mtp_language_model(gen_batch.model)
            resume = lang.mtp_resume_front(queued[0])
        if prefix is None:
            scope = _verify_window(state.live_depth, k + 1)
        else:
            lang = _mtp_language_model(gen_batch.model)
            scope = lang.mtp_verify_segments(
                prefix.choose if is_greedy else prefix.guarded
            )
        try:
            with scope:
                verify_result = _call_backbone_captured(
                    gen_batch.model,
                    window,
                    gen_batch.prompt_cache,
                    n_confirmed=1,
                    capture_layer_ids=_drafter_capture_ids(gen_batch.model),
                    sampled=not is_greedy,
                )
        finally:
            if resume is not None:
                lang.mtp_clear_front(resume)
        if isinstance(prefix, _SampleTail):
            delayed = verify_result[0].shape[1] == k
        elif prefix is not None and prefix.probs is not None:
            k = verify_result[0].shape[1] - 1
            if k < proposed:
                omitted = prefix.shorten(state, k)
    verified = k
    cache_depth = k
    logits, hidden, gdn_states = verify_result[:3]
    captured = verify_result[3] if len(verify_result) > 3 else None
    if state.live_depth is not None and captured:
        # Invariant: rows past the live depth are unwritten; the drafter reads zeros.
        live = (mx.arange(k + 1) <= state.live_depth)[None, :, None]
        captured = [mx.where(live, c, mx.zeros((), dtype=c.dtype)) for c in captured]
    if drafter is not None and captured is None:
        raise _MtpStepFallback("block drafter verify returned no layer captures")
    state.stats.backbone_ms += verify_ms
    rows = logits[:1].squeeze(0)  # (k+1, vocab)
    row_snaps: List[Optional[Any]] = [None] * (k + 1)
    if verify_procs is not None:
        applied = []
        for j in range(k + 1):
            applied.append(
                _apply_processors(verify_procs, prev_rows[j], rows[j : j + 1]).squeeze(
                    0
                )
            )
            # Checkpoint after each row: rows 0..m correspond to the m+1
            # tokens actually emitted this cycle (m accepted drafts + the
            # bonus/verify correction). Rows m+1..k are speculative — they
            # predict rejected drafts and are re-verified next cycle.
            row_snaps[j] = _snap_snapshotable(verify_procs)
        rows = mx.stack(applied)
    scored = None
    if (
        is_greedy
        and greedy_result is None
        and verify_procs is None
        and sync is None
        and (
            drafter is None
            or (
                state.verifies_alone
                and not state.shares_rows
                and not defer_commit
                and draft_jobs is None
                and commit_cache is None
                and getattr(sizer, "trained_block", False)
            )
        )
        and state.live_depth is None
    ):
        scored = greedy_verify(rows, state.drafts)
    if scored is None:
        combined_lp = _logprobs(rows)
        greedy_packet = None
    else:
        combined_lp, greedy_packet = scored
    # A block drafter can start the next block on the GPU while the host
    # settles this cycle; plain single-row cycles only.
    can_predraft = (
        drafter is not None
        and not copy_cycle
        and verify_procs is None
        and draft_jobs is None
        and commit_cache is None
        and not defer_commit
    )
    predrafted = False
    can_queue = (
        drafter is None
        and sync is None
        and not defer_commit
        and draft_jobs is None
        and commit_cache is None
        and not verify_procs
        and state.live_depth is None
        and greedy_result is None
        and stochastic_result is None
        and _lazy_cycle_ready(gen_batch, state, gdn_states, k)
    )
    lazy = None
    prepared_block = None
    dspark = None
    prepare_block = None
    if (
        k > 0
        and drafter is None
        and not copy_cycle
        and sync is None
        and not defer_commit
        and draft_jobs is None
        and commit_cache is None
        and gdn_states is None
    ):
        dspark = _dspark_host(gen_batch.model)
        prepare_block = getattr(dspark, "dspark_prepare_block", None)

    if k == 0:
        # Depth-0 cycle (controller escape hatch): the forward above was a
        # plain 1-token step at [next_main]; sample its next token and emit
        # it as the bonus. No drafts to accept, nothing to roll back —
        # per-cycle cost is the baseline step the controller tracks as t[0].
        step_tok = _ensure_uint32(sampler(combined_lp[:1]).reshape(1))
        m = 0
        draft_ids: List[int] = []
        emit_last_id = int(step_tok.tolist()[0])
        emit_last_lp = combined_lp[0]
        state.stats.backbone_ms += (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        state.stats.zero_cycles += 1
    elif is_greedy or follower:
        # A follower has no draft distribution; this sync only completes its
        # forward before rank zero's result replaces the outcome.
        if greedy_result is None:
            if greedy_packet is not None:
                host_arr = greedy_packet
                m_arr = host_arr[:1]
                targets = host_arr[1 : k + 2]
            else:
                targets = _greedy_targets(combined_lp)  # (k+1,)
                matches = (targets[:k] == state.drafts.astype(mx.int32)).astype(
                    mx.int32
                )
                tail = []
                if state.live_depth is not None:
                    matches = matches * (mx.arange(k) < state.live_depth).astype(
                        mx.int32
                    )
                    tail = [state.live_depth]
                m_arr = mx.cumprod(matches).sum().reshape(1)
                host_arr = mx.concatenate(
                    [m_arr, targets, state.drafts.astype(mx.int32), *tail]
                )
            if can_predraft:
                predrafted = _predraft(
                    gen_batch,
                    state,
                    drafter,
                    captured,
                    host_arr,
                    m_arr,
                    mx.take(targets, m_arr),
                )
            elif prepare_block is not None:
                prepared_block = _queue_dspark_block(
                    dspark,
                    prepare_block,
                    gen_batch,
                    state,
                    hidden,
                    host_arr,
                    k,
                    greedy=True,
                )
            elif can_queue:
                lazy = _queue_lazy_cycle(
                    gen_batch, state, hidden, host_arr, m_arr, mx.take(targets, m_arr), k
                )
            host = host_arr.tolist()
            if state.live_depth is not None:
                verified = int(host.pop())
        else:
            host = greedy_result
        m = int(host[0])
        target_ids = host[1 : k + 2]
        draft_ids = host[k + 2 :]
        state.stats.backbone_ms += (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        emit_last_id = target_ids[m] if m < k else target_ids[k]
        emit_last_lp = combined_lp[m if m < k else k]
    else:
        # Stochastic: batched Leviathan/Chen acceptance computed in-graph —
        # per-position ratios of the filtered target rows (p) against the
        # draft sampler's filtered rows (q), cumulative accept, residual
        # samples for every position, and the bonus draw, all resolved in
        # ONE host sync (mirrors the greedy path's sync structure).
        host = stochastic_result
        if host is None:
            sparse_k = _sparse_top_k(sampler)
            if sparse_k and k > 0:
                packet = _stochastic_verify_tokens_sparse(
                    sampler,
                    rows,
                    state.drafts,
                    state.draft_accept_lps,
                    sparse_k,
                    normalize=True,
                    limit=state.live_depth,
                    defer_bonus=delayed,
                )
                result = mx.concatenate([packet, mx.ones((1,), dtype=mx.int32)])
                if state.live_depth is not None:
                    result = mx.concatenate([result, state.live_depth])
            else:
                settle = getattr(dspark, "dspark_settle_block", None)
                sampling = _temperature_and_top_p(gen_batch)
                result = None
                if settle is not None and sampling is not None:
                    result = settle(rows, state.drafts, state.draft_accept_lps, *sampling)
                if result is None:
                    result = _verify_stochastic(
                        sampler,
                        combined_lp,
                        state.drafts,
                        state.draft_accept_lps,
                        rows=rows,
                    )
            if can_predraft:
                m_arr = result[:1]
                anchor = mx.where(
                    m_arr < k,
                    mx.take(result[k + 1 : 2 * k + 1], mx.minimum(m_arr, k - 1)),
                    result[2 * k + 1 : 2 * k + 2],
                )
                predrafted = _predraft(
                    gen_batch, state, drafter, captured, result, m_arr, anchor
                )
            elif prepare_block is not None:
                prepared_block = _queue_dspark_block(
                    dspark,
                    prepare_block,
                    gen_batch,
                    state,
                    hidden,
                    result,
                    k,
                    greedy=False,
                )
            elif can_queue:
                m_arr = result[:1]
                anchor = mx.where(
                    m_arr < k,
                    mx.take(result[k + 1 : 2 * k + 1], mx.minimum(m_arr, k - 1)),
                    result[2 * k + 1 : 2 * k + 2],
                )
                lazy = _queue_lazy_cycle(
                    gen_batch, state, hidden, result, m_arr, anchor, k, sampled=True
                )
            verify_packet = result.tolist()
            if state.live_depth is not None:
                verified = int(verify_packet.pop())
            if not verify_packet[-1]:
                # The dense redraw can choose a different row or correction.
                prepared_block = None
                if lazy is not None:
                    _discard_lazy_cycle(state, lazy)
                    lazy = None
                if predrafted:
                    drafter.discard_predraft()
                    predrafted = False
            host = _settled_verify(
                verify_packet,
                sampler,
                combined_lp,
                state.drafts,
                state.draft_accept_lps,
            )
        m = int(host[0])
        draft_ids = host[1 : k + 1]
        res_ids = host[k + 1 : 2 * k + 1]
        bonus_id = host[2 * k + 1]
        if delayed:
            if m < k:
                # Consume the key the unused bonus would have taken.
                mx.random.categorical(mx.zeros((1, sparse_k)))
                cache_depth -= 1
            else:
                if lazy is not None:
                    _discard_lazy_cycle(state, lazy)
                    lazy = None
                bonus_id, last_lp, last_hidden = _sample_last_row(
                    gen_batch, state, gdn_states, k, sampler, sparse_k
                )
                gdn_states = None
                combined_lp = mx.concatenate([combined_lp, last_lp])
                hidden = mx.concatenate([hidden, last_hidden], axis=1)
        state.stats.backbone_ms += (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        if m < k:
            emit_last_id = res_ids[m]
            emit_last_lp = combined_lp[m]
        else:
            emit_last_id = bonus_id
            emit_last_lp = combined_lp[k]

    # Clamp the accepted count to what every cache layer can roll back
    # (optional model hook — DeepSeek-V4 PoolingCache replay windows are
    # bounded). Emitting fewer verified drafts is always correct; position
    # ``m`` was itself accepted when the clamp lowers it, so its draft
    # token is a fair emit for the correction slot.
    m_gpu = m
    clamp = getattr(gen_batch.model, "mtp_clamp_accept", None)
    if m < k:
        if callable(clamp):
            clamped = int(clamp(gen_batch.prompt_cache, m, k))
            if clamped < m:
                m = clamped
                emit_last_id = draft_ids[m]
                emit_last_lp = combined_lp[m]

    # Apply boundary alignment after the rollback clamp so its final accepted
    # count remains authoritative. If alignment itself requires more rollback,
    # re-run the model clamp against the shorter accepted prefix.
    to_boundary = _tokens_to_commit_boundary(gen_batch)
    if 0 < to_boundary < m:
        m = to_boundary
        if callable(clamp):
            clamped = int(clamp(gen_batch.prompt_cache, m, k))
            if clamped < m:
                m = clamped
        emit_last_id = draft_ids[m]
        emit_last_lp = combined_lp[m]

    remaining = gen_batch.max_tokens[0] - gen_batch._num_tokens[0]
    limit = max(0, remaining - 1)
    from copy import copy

    matcher = copy(gen_batch._matchers[0])
    for j, token in enumerate(draft_ids[:m] + [emit_last_id]):
        if matcher.advance(token):
            limit = min(limit, j)
            break
    if limit < m:
        m = limit
        emit_last_id = draft_ids[m]
        emit_last_lp = combined_lp[m]

    if sync is not None:
        m, emit_last_id, seed = sync.share_cycle_result(m, emit_last_id)
        # Every branch above emits from row m.
        emit_last_lp = combined_lp[m]

    # Rewind budget-capable processors to the last emitted position.
    # Rows 0..m produced the m+1 emitted tokens (m accepted drafts + the
    # bonus/verify correction); rows m+1..k predicted rejected drafts that
    # are re-verified next cycle, so their processor calls must be undone
    # (they would over-count the thinking budget / corrupt state). Mirrors
    # MTPProcessingSampler's position-keyed snapshot/restore on vlm_mtp.
    # Uses the FINAL m (after the model clamp and boundary alignment above).
    if m < k and row_snaps[m] is not None:
        _restore_snapshotable(verify_procs, row_snaps[m])
    if deferred_procs:
        # Rows 0..m consumed next_main and the m accepted drafts.
        emitted_ids = state.next_main.tolist() + draft_ids[:m]
        _advance_processors(deferred_procs, rows_from, emitted_ids)

    # A clamp can put the final verify token on the boundary, while a full
    # accept can put its bonus token there. Neither token is present in the
    # backbone cache yet, so materialize it before the queue reaches it.
    materialize_boundary_emit = to_boundary == m + 1
    state.boundary_emit_pending = materialize_boundary_emit
    if materialize_boundary_emit:
        draft_jobs = None

    # --- stats ---
    state.stats.cycles += 1
    state.stats.skipped_drafts += proposed - cache_depth
    state.stats.unused_drafts += min(verified, cache_depth) - m
    tail, state.copied_tail = k if copy_cycle else state.copied_tail, 0
    block = k - tail
    if tail and m >= block:
        state.stats.copy_cycles += 1
        state.stats.copy_drafted += tail
        state.stats.copy_accepted += m - block
        state.context_copy.observe(m_gpu - block, tail)
    if not copy_cycle:
        # A batch policy can lower state.depth below the drafts a row holds.
        depth = max(state.depth, block)
        if len(state.stats.depth_drafted) < depth:
            pad = depth - len(state.stats.depth_drafted)
            state.stats.depth_drafted.extend([0] * pad)
            state.stats.depth_accepted.extend([0] * pad)
        for j in range(block):
            state.stats.depth_drafted[j] += 1
            if j < m:
                state.stats.depth_accepted[j] += 1
            else:
                break
        state.stats.accepts += min(m, block)
    if m < k:
        state.stats.rejects += 1
    state.stats.sample_ms += (time.perf_counter() - t0) * 1000

    promote = False
    if type(state.controller) is _DepthController:
        ctrl = state.controller
        complete = omitted is None and 0 < m == k and m_gpu == m and not copy_cycle
        promote = (
            complete
            and ctrl.previous_complete
            and ctrl.cur == 1
            and ctrl.max_depth >= 2
            and not defer_commit
            and commit_cache is None
            and drafter is None
            and draft_jobs is None
            and _adaptive_prefix_ready(gen_batch, state, k)
        )
        ctrl.previous_complete = complete
    accept_ms = (time.perf_counter() - cycle_t0) * 1000

    def draft_next():
        if follower:
            state.next_main = mx.array([int(emit_last_id)], dtype=mx.uint32)
            state.drafts = None
            return
        # --- MTP-head history + next draft chain (async-dispatched) ---
        t0 = time.perf_counter()
        if draft_jobs is None and lazy is None and not state.head_clone:
            _mtp_head_trim_to(state.mtp_cache, state.hist_offset)
        committed_ids = [int(d) for d in draft_ids[:m]] + [int(emit_last_id)]
        committed = mx.array(committed_ids, dtype=mx.uint32)
        next_main = mx.array(committed_ids[-1:], dtype=mx.uint32)
        hidden_rows = hidden[:, : m + 1]
        prev_buf = None
        if procs is not None:
            prev_buf = gen_batch._token_context[0].tokens
        state.copy_drafts = False
        # A block drafter's row may verify a copy of a repeated stretch of the
        # context instead of its block; only a copy that fills the block does.
        copied = []
        if (
            drafter is not None
            and draft_jobs is None
            and getattr(drafter, "context_copy", False)
        ):
            copied = _context_copy_drafts(
                gen_batch, state, committed_ids, block=drafter.depth
            )
        if drafter is not None and predrafted and m == m_gpu:
            drafter.adopt_predraft(state, m + 1)
            # Preserve a ready block when a narrow copy would overwrite it.
            # Compare them on the next cycle's existing confidence read.
            if copied and state.verifies_alone and is_greedy and sync is None:
                offer = getattr(state.depth_sizer, "offer_copy", None)
                if offer is not None and offer(state.drafts, copied):
                    copied = []
        elif drafter is not None:
            if predrafted:
                drafter.discard_predraft()
            rows_hidden = [c[:, : m + 1] for c in captured]
            job = (gen_batch, state, rows_hidden, committed, prev_buf)
            if copied:
                drafter.extend_context(state, rows_hidden)
            elif draft_jobs is None:
                drafter.draft([job])
            else:
                draft_jobs.append(job)
        elif lazy is not None and m == m_gpu and lazy.predicted in (None, m):
            copied = _context_copy_drafts(gen_batch, state, committed_ids)
            state.hist_offset = lazy.base + m + 1
            _mtp_head_trim_to(state.mtp_cache, state.hist_offset)
            if not copied and lazy.prepared_head is not None:
                state.hist_offset = lazy.base
                try:
                    _chain_next_drafts(
                        gen_batch,
                        state,
                        hidden_rows,
                        committed,
                        prev_buf,
                        prepared_head=lazy.prepared_head,
                    )
                except BaseException:
                    _abort_prefix_prediction(state, lazy.base)
                    raise
                next_main = lazy.anchor
            elif not copied:
                state.drafts = lazy.drafted.drafts
                if lazy.predicted is not None:
                    state.draft_confidence = lazy.drafted.draft_confidence
                if lazy.tail is not None and (promote or lazy.tail[2] > 1):
                    head, tail_hidden, depth = lazy.tail
                    try:
                        _continue_prediction(
                            gen_batch.model,
                            state,
                            head,
                            tail_hidden,
                            depth + int(promote),
                        )
                    except BaseException:
                        _abort_prefix_prediction(state, state.hist_offset)
                        raise
                state.draft_lps = lazy.drafted.draft_lps
                state.draft_accept_lps = lazy.drafted.draft_accept_lps
                next_main = lazy.anchor
                if lazy.front is not None and not materialize_boundary_emit:
                    state.verify_front = (lazy.front, next_main, state.drafts)
        elif draft_jobs is None:
            if lazy is not None:
                _discard_lazy_cycle(state, lazy)
            copied = _context_copy_drafts(gen_batch, state, committed_ids)
            base = state.hist_offset
            try:
                _chain_next_drafts(
                    gen_batch,
                    state,
                    hidden_rows,
                    committed,
                    prev_buf,
                    depth=0 if copied else 2 if promote else None,
                    prepared_block=prepared_block if m == m_gpu and not copied else None,
                )
            except BaseException:
                if promote and not copied:
                    _abort_prefix_prediction(state, base)
                raise
        else:
            draft_jobs.append((gen_batch, state, hidden_rows, committed, prev_buf))
        if draft_jobs is None and 0 < to_boundary == m:
            _publish_boundary_history(
                gen_batch,
                state,
                hidden_rows[:, m:],
                len(gen_batch.tokens[0]) + m,
                state.hist_offset - 1,
            )
        if copied:
            _draft_from_copy(gen_batch, state, copied, combined_lp.shape[-1])
        state.next_main = next_main
        state.stats.mtp_head_ms += (time.perf_counter() - t0) * 1000

    def finish(shared_commit_ms=0.0):
        finish_t0 = time.perf_counter()
        sized = state.live_depth is not None
        live_rows.settle(verified + 1 if sized else None)
        if state.depth_sizer is not None:
            if copy_cycle:
                state.depth_sizer.interrupt()
                note_copy = getattr(state.depth_sizer, "note_copy", None)
                if note_copy is not None:
                    note_copy(m)
            else:
                state.depth_sizer.note(verified, m)
        note_block = getattr(state.controller, "note_block", None)
        if note_block is not None and not copy_cycle:
            note_block(state, verified, m_gpu if m == m_gpu else None, emit_last_id)
        # --- commit: queue emits + cache rollback ---
        for j in range(m):
            # Report the target row each accepted draft was verified against.
            state.queue.append((int(draft_ids[j]), combined_lp[j], "draft"))
        state.queue.append(
            (int(emit_last_id), emit_last_lp, "bonus" if m == k else "verify")
        )
        if m < k and procs is not None:
            _trim_token_buffer(gen_batch, k - m)
        # The GPU runs a chain that never reads the backbone cache while the
        # host rolls that cache back.
        draft_first = (
            drafter is None
            and draft_jobs is None
            and commit_cache is None
            and _drafts_before_commit(gen_batch.model)
        )
        observed = sized or (
            state.controller is not None
            and not copy_cycle
            and getattr(state.controller, "observe_before_draft", False)
        )
        if observed and not sized:
            state.controller.observe(k, m, 0.0, time_sample=False)
        if draft_first:
            draft_next()
        t0 = time.perf_counter()
        if commit_cache is not None:
            gen_batch.prompt_cache = commit_cache(m)
        elif m == k and gdn_states is None:
            _clear_rollback(gen_batch.prompt_cache)
        elif prefix is not None and gdn_states is not None:
            # The general rollback API converts all failures to False.
            # Here the accepted queue, including a residual draw, is final.
            try:
                gen_batch.model.rollback_speculative_cache(
                    gen_batch.prompt_cache, gdn_states, m, cache_depth + 1
                )
            except (RuntimeError, ValueError) as exc:
                _replay_verified(gen_batch, gdn_states, draft_ids[:m], exc)
        elif not _chain_rollback(
            gen_batch.model, gen_batch.prompt_cache, m, cache_depth, gdn_states
        ):
            if sync is not None:
                # Falling back on this rank alone would desync the cluster.
                raise RuntimeError("cluster rank could not roll back its MTP cache")
            raise _MtpStepFallback("cache layer rejects chain rollback")
        state.stats.cache_ops_ms += (time.perf_counter() - t0) * 1000 + shared_commit_ms
        if not draft_first:
            draft_next()
        expect = getattr(dspark, "dspark_expect", None)
        if expect is not None:
            expect(gen_batch.prompt_cache, int(emit_last_id), state.drafts)
        if state.verify_front is not None:
            _mtp_language_model(gen_batch.model).mtp_adopt_front(
                state.verify_front[0], gen_batch.prompt_cache
            )
        if materialize_boundary_emit:
            _materialize_mtp_boundary_emit(gen_batch, state)
            state.boundary_emit_pending = False
        untimed = state.copy_untimed or state.draft_untimed
        state.copy_untimed = state.draft_untimed = False
        if state.controller is not None and not copy_cycle:
            was_warmup = bool(state.controller._warmup)
            keepalive = bool(getattr(state.mtp_cache, "fold_keepalive", False))
            if keepalive:
                state.mtp_cache.fold_keepalive = False
            if not observed:
                seen, hits = k, m
                if omitted is not None:
                    # The bonus tests the first skipped token for free. Later
                    # tokens in that suffix have no observed target row.
                    if m == m_gpu == k and limit > k:
                        seen += 1
                        hits += int(emit_last_id == omitted)
                    untimed = True
                state.controller.observe(
                    seen,
                    hits,
                    accept_ms
                    + (time.perf_counter() - finish_t0) * 1000
                    + verify_ms
                    + shared_commit_ms,
                    time_sample=not keepalive and not untimed,
                )
            _maybe_finish_mtp_reentry_probe(
                gen_batch,
                state,
                was_warmup=was_warmup,
            )
        if seed is not None:
            mx.random.seed(seed)

    if defer_commit:
        return m, finish
    finish()


def _materialize_mtp_boundary_emit(gen_batch: Any, state: _MtpState) -> None:
    """Commit a queued verify/bonus boundary token before it is emitted.

    MTP normally leaves the final token of a cycle one position ahead of the
    backbone cache. If that token is the next block boundary, process it with a
    confirmed one-token forward and seed the following target token. The queue
    then reaches the boundary with an exactly aligned cache snapshot and keeps
    the usual one-token pipeline skew after the following token is emitted.
    """
    import time

    import mlx.core as mx

    if not state.queue:
        raise _MtpStepFallback("boundary materialization has no queued token")

    boundary_id = int(state.queue[-1][0])
    boundary_tok = mx.array([boundary_id], dtype=mx.uint32)
    procs = _proc_list(gen_batch)
    prev_buf = None
    if procs is not None:
        prev_buf = gen_batch._token_context[0].update_and_fetch(boundary_tok)

    t0 = time.perf_counter()
    drafter = _drafter_for(gen_batch.model)
    logits, hidden, _, captured = _call_backbone_captured(
        gen_batch.model,
        boundary_tok[:, None],
        gen_batch.prompt_cache,
        capture_layer_ids=_drafter_capture_ids(gen_batch.model),
    )
    _clear_rollback(gen_batch.prompt_cache)
    next_logits = _apply_processors(procs, prev_buf, logits[:, -1, :])
    next_lp_2d = _logprobs(next_logits)
    next_tok = _ensure_uint32(_resolve_sampler(gen_batch)(next_lp_2d))
    # The cycle's own seed is applied after this, once the drafts are built.
    next_tok, _ = _cluster_shared_token(gen_batch, next_tok)
    mx.eval(next_tok)
    state.stats.backbone_ms += (time.perf_counter() - t0) * 1000

    # The drafts below replace any copied window.
    state.copy_drafts = False
    t0 = time.perf_counter()
    sync = _cluster_mtp(gen_batch.model)
    if drafter is not None:
        drafter.draft([(gen_batch, state, captured, next_tok, prev_buf)])
    elif sync is None or sync.is_leader:
        if not state.head_clone:
            _mtp_head_trim_to(state.mtp_cache, state.hist_offset)
        boundary = len(gen_batch.tokens[0]) + len(state.queue)
        _publish_boundary_history(
            gen_batch, state, hidden[:, -1:], boundary, state.hist_offset
        )
        # Other cluster ranks receive rank zero's drafts at the next cycle.
        _chain_next_drafts(
            gen_batch,
            state,
            hidden[:, -1:],
            next_tok,
            prev_buf,
        )
    state.stats.mtp_head_ms += (time.perf_counter() - t0) * 1000
    next_id = int(next_tok.tolist()[0])
    state.next_main = next_tok
    state.queue.append((next_id, next_lp_2d.squeeze(0), "bonus"))


def _publish_boundary_history(
    gen_batch: Any, state: _MtpState, hidden: Any, boundary: int, head_len: int
) -> None:
    if state.history_target is None or state.head_clone:
        return
    tokens = gen_batch.tokens[0] + [entry[0] for entry in state.queue]
    _prompt_priming.publish_decode_boundary(
        state.history_target,
        tokens[:boundary],
        state.mtp_cache,
        _head_input(gen_batch.model, hidden),
        head_len,
    )


def _chain_rollback(
    model: Any,
    prompt_cache: List[Any],
    accepted: int,
    num_drafts: int,
    gdn_states: Optional[list] = None,
) -> bool:
    """Roll the backbone cache back to ``accepted`` drafts after a chain verify.

    mlx-vlm path (``gdn_states`` populated): delegate to the stock
    ``rollback_speculative_cache``, which natively supports partial accepts —
    it keeps ``accepted + 1`` positions of the ``num_drafts + 1``-token
    verify window and replays the accepted prefix through the captured GDN
    states. mlx-lm path: ``mtp_partial_rollback`` (qwen35_model patch).
    """
    if gdn_states is not None and hasattr(model, "rollback_speculative_cache"):
        try:
            model.rollback_speculative_cache(
                prompt_cache, gdn_states, accepted, num_drafts + 1
            )
            return True
        except Exception as exc:
            logger.debug("rollback_speculative_cache failed: %s", exc, exc_info=True)
            return False
    # VLM adapters keep the rollback hook on the inner language model.
    rollback = None
    for candidate in (
        model,
        getattr(model, "language_model", None),
        getattr(model, "_language_model", None),
    ):
        rollback = getattr(candidate, "mtp_partial_rollback", None)
        if callable(rollback):
            break
    if callable(rollback):
        try:
            return bool(rollback(prompt_cache, accepted, num_drafts))
        except Exception as exc:
            logger.debug("mtp_partial_rollback failed: %s", exc)
            return False
    if accepted == 0 and num_drafts == 1:
        return _restore_or_trim_caches(prompt_cache)
    return False


def _run_verify_cycle_legacy(gen_batch: Any, state: _MtpState) -> None:
    """Run one verify cycle. Populates ``state.queue`` with 1 (reject) or 2
    (accept) tokens for upcoming emit calls. Updates ``state.next_main`` and
    ``state.draft_tok`` / ``state.draft_lp`` for the cycle after that.
    """
    import time

    import mlx.core as mx

    if state.next_main is None or state.draft_tok is None:
        raise _MtpStepFallback("verify cycle entered without next_main / draft")

    sampler = _resolve_sampler(gen_batch)
    procs = _proc_list(gen_batch)
    is_greedy = _is_greedy(gen_batch)

    inputs = mx.concatenate([state.next_main, state.draft_tok])  # (2,)

    # Update the token buffer per-position (mirrors PR 990 _step_backbone).
    prev_main = None
    prev_draft = None
    if procs is not None:
        prev_main = gen_batch._token_context[0].update_and_fetch(state.next_main)
        prev_draft = gen_batch._token_context[0].update_and_fetch(state.draft_tok)

    # --- backbone forward (materialized before sampling) ---
    # Dispatch the backbone on the generation stream, then force ``mx.eval``
    # on the logits before the sampler runs. MLX is lazy, so without this the
    # later ``mx.eval(verify_tok, bonus_tok)`` barrier would resolve the whole
    # graph in one stall and the heavy verify forward would leak into
    # sample_ms (this is what made the sampler look like the bottleneck in
    # #1097 / #1311 / #1330). The extra eval costs one CPU<->GPU round-trip
    # per cycle (negligible vs the forward compute) and keeps the
    # backbone_ms / sample_ms split accurate.
    t0 = time.perf_counter()
    logits, hidden, gdn_states = _call_backbone(
        gen_batch.model,
        inputs[None, :],
        gen_batch.prompt_cache,
        n_confirmed=1,
    )
    verify_logits = logits[:, 0, :]
    bonus_logits = logits[:, 1, :]
    mx.eval(logits)
    state.stats.backbone_ms += (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    verify_snap = None
    if procs is not None:
        verify_logits = _apply_processors(procs, prev_main, verify_logits)
        # Checkpoint after the verify row: it produced the one token that is
        # ALWAYS emitted (draft on accept, verify correction on reject).
        verify_snap = _snap_snapshotable(procs)
        bonus_logits = _apply_processors(procs, prev_draft, bonus_logits)
    # Batched logprobs: one logsumexp over (2, vocab) instead of two over
    # (1, vocab). Shaves one reduction per cycle on the vocab dimension.
    combined_logits = mx.concatenate(
        [verify_logits, bonus_logits], axis=0
    )  # (2, vocab)
    combined_lp = combined_logits - mx.logsumexp(
        combined_logits, axis=-1, keepdims=True
    )
    verify_lp_2d = combined_lp[0:1]
    bonus_lp_2d = combined_lp[1:2]
    verify_tok = sampler(verify_lp_2d)
    bonus_tok = sampler(bonus_lp_2d)
    mx.eval(verify_tok, bonus_tok)

    # ``draft_id`` was cached when the draft was sampled (post_init or the
    # prior _step_mtp); skip the GPU→CPU sync that ``state.draft_tok.tolist()``
    # would impose on every cycle.
    draft_id = state.draft_id
    verify_id = int(verify_tok.tolist()[0])
    bonus_id = int(bonus_tok.tolist()[0])

    # Filtered logprobs — distribution the sampler actually drew from.
    # Used for acceptance ratio + residual sampling so they match the
    # sampling distribution rather than raw softmax (PR 990 alignment).
    verify_accept_lp = _accept_lp_for(sampler, verify_lp_2d)
    draft_accept_lp = (
        state.draft_accept_lp
        if state.draft_accept_lp is not None
        else _accept_lp_for(sampler, state.draft_lp)
    )

    if is_greedy:
        accept = verify_id == draft_id
    else:
        log_accept = (
            verify_accept_lp[0, draft_id].item() - draft_accept_lp[draft_id].item()
        )
        # Draw the acceptance roll from mx.random so it follows the same
        # mx.random.seed the rest of the sampler uses (line ~962 residual
        # sampling). stdlib ``random`` was never seeded by oMLX, which made
        # stochastic acceptance irreproducible even with a fixed seed (#1330).
        accept = log_accept >= 0 or float(
            mx.random.uniform(shape=()).item()
        ) < math.exp(log_accept)
    state.stats.sample_ms += (time.perf_counter() - t0) * 1000

    hidden_at_confirmed = hidden[:, 0:1, :]
    hidden_at_draft = hidden[:, 1:2, :]

    state.stats.cycles += 1
    if accept:
        state.stats.accepts += 1
        # --- cache cleanup (timed) ---
        t0 = time.perf_counter()
        if gdn_states is not None:
            gen_batch.model.rollback_speculative_cache(
                gen_batch.prompt_cache, gdn_states, 1, 2
            )
        _clear_rollback(gen_batch.prompt_cache)
        state.stats.cache_ops_ms += (time.perf_counter() - t0) * 1000

        # --- MTP head forward for next draft (timed inside _step_mtp) ---
        new_draft, new_draft_lp = _step_mtp(
            gen_batch,
            hidden_at_draft,
            _ensure_uint32(bonus_tok),
            prev_buf=prev_draft if procs is not None else None,
            stats=state.stats,
        )
        # Queue both tokens with the target rows they were verified against,
        # the same row the reject path reports.
        state.queue.append((draft_id, verify_lp_2d.squeeze(0), "draft"))
        state.queue.append((bonus_id, bonus_lp_2d.squeeze(0), "bonus"))
        state.next_main = _ensure_uint32(bonus_tok)
        state.draft_tok = new_draft
        state.draft_lp = new_draft_lp
        return

    # Reject path.
    state.stats.rejects += 1
    t0 = time.perf_counter()
    # The bonus row's processor call was speculative (its token is not
    # emitted on reject) — rewind to the verify-row checkpoint. Mirrors the
    # chain cycle's restore-on-partial-accept.
    if procs is not None and verify_snap is not None:
        _restore_snapshotable(procs, verify_snap)
    # accepted=0 means only the confirmed token (verify position) is kept;
    # block_size=2 covers both the confirmed and the rejected draft.
    if not _rollback_after_reject(
        gen_batch.model,
        gen_batch.prompt_cache,
        gdn_states,
        accepted=0,
        block_size=2,
    ):
        if procs is not None:
            _trim_token_buffer(gen_batch, 1)
        raise _MtpStepFallback("cache layer rejects rollback")
    if procs is not None:
        _trim_token_buffer(gen_batch, 1)
    state.stats.cache_ops_ms += (time.perf_counter() - t0) * 1000

    # Pick the verify-position emit token: residual sample for stochastic.
    # Residual is computed on the *filtered* distributions so the sample
    # comes from `max(p_target_filt - p_draft_filt, 0)` — matching what the
    # sampler would have produced if it had drawn directly from the verify
    # position. emit_lp returned to the caller stays as the raw verify lp
    # so downstream logprobs reporting is consistent with non-MTP paths.
    if is_greedy:
        emit_id = verify_id
        emit_lp = verify_lp_2d.squeeze(0)
    else:
        emit_id, _ = _residual_sample(verify_accept_lp, draft_accept_lp)
        emit_lp = verify_lp_2d.squeeze(0)

    emit_tok = mx.array([emit_id], dtype=mx.uint32)
    new_draft, new_draft_lp = _step_mtp(
        gen_batch,
        hidden_at_confirmed,
        emit_tok,
        prev_buf=prev_main if procs is not None else None,
        stats=state.stats,
    )

    state.queue.append((emit_id, emit_lp, "verify"))
    state.next_main = emit_tok
    state.draft_tok = new_draft
    state.draft_lp = new_draft_lp


# ---------------------------------------------------------------------------
# Helpers used by the verify cycle.
# ---------------------------------------------------------------------------


def _step_mtp(
    gen_batch: Any,
    hidden_at_position: Any,
    next_main_tok: Any,
    prev_buf: Optional[Any],
    stats: Optional["_MtpStats"] = None,
) -> Tuple[Any, Any]:
    """Run one MTP-head forward + sample. Returns ``(draft_tok, draft_lp)``.

    Side effect: caches the host-side int copy of the new draft on
    ``gen_batch._omlx_mtp_state.draft_id`` so the next verify cycle's
    accept check is sync-free.
    """
    import time

    import mlx.core as mx

    state = gen_batch._omlx_mtp_state
    sampler = _resolve_sampler(gen_batch)
    procs = _proc_list(gen_batch)

    t0 = time.perf_counter()
    next_ids = next_main_tok.reshape(1, 1)
    mtp_logits = gen_batch.model.mtp_forward(
        hidden_at_position, next_ids, state.mtp_cache
    )
    mtp_logits_2d = mtp_logits[:, -1, :]
    # The draft is speculative — shape it but do not advance the budget.
    draft_procs = _live_processors(procs, 1)
    snap = _snap_snapshotable(draft_procs)
    if draft_procs is not None and prev_buf is not None:
        prev_with_next = mx.concatenate([prev_buf, _ensure_uint32(next_main_tok)])
        mtp_logits_2d = _apply_processors(draft_procs, prev_with_next, mtp_logits_2d)
    _restore_snapshotable(draft_procs, snap)
    new_lp = _logprobs(mtp_logits_2d)
    new_tok = sampler(new_lp)
    # Filtered draft lp — what the sampler actually drew from. The next
    # verify cycle's acceptance ratio uses this so the math matches the
    # sampling distribution rather than raw softmax (PR 990 alignment).
    new_accept_lp = _accept_lp_for(sampler, new_lp)
    # ``.tolist()`` forces evaluation; replaces the explicit ``mx.eval`` and
    # piggybacks the host-side int caching on the same sync.
    draft_id_int = int(new_tok.tolist()[0])
    state.draft_id = draft_id_int
    state.draft_accept_lp = new_accept_lp.squeeze(0)
    if stats is not None:
        stats.mtp_head_ms += (time.perf_counter() - t0) * 1000
    return _ensure_uint32(new_tok), new_lp.squeeze(0)


def _residual_sample(verify_lp_2d: Any, draft_lp_1d: Any) -> Tuple[int, Any]:
    """Sample from ``max(p_target - p_draft, 0)`` (Leviathan et al. 2022).

    On degenerate input (residual all zero) falls back to the target
    distribution rather than the verify-position argmax — keeps the sample
    drawn from a proper distribution and stays in-graph (no host sync).
    Mirrors mlx-lm PR 990 commit 6594348.

    Returns ``(token_id_int, verify_lp_1d)``.
    """
    import mlx.core as mx

    p_target = mx.exp(verify_lp_2d.squeeze(0))
    p_draft = mx.exp(draft_lp_1d)
    residual = mx.maximum(p_target - p_draft, 0.0)
    # Keep z in graph; mx.where switches to the target distribution when
    # the residual mass is zero. ``categorical`` treats log(0) = -inf as
    # p=0 so no safety epsilon is needed.
    z = residual.sum(keepdims=True)
    dist = mx.where(z > 0, residual, p_target)
    sample = mx.random.categorical(mx.log(dist).reshape(1, -1))
    return int(sample.item()), verify_lp_2d.squeeze(0)


# ---------------------------------------------------------------------------
# Response builder — mirrors GenerationBatch.next()'s per-sequence epilogue.
# ---------------------------------------------------------------------------


def _emit_response(
    gen_batch: Any,
    token_id: int,
    logprobs_1d: Any,
    stats: Optional["_MtpStats"] = None,
) -> List[Any]:
    """Produce a single-element response list, applying the standard
    epilogue (token append + max_tokens / matcher checks) so external
    callers (BatchGenerator, scheduler, response stream) see the same
    contract as the unmodified next().
    """
    Response = type(gen_batch).Response

    finish_reason: Optional[str] = None

    gen_batch.tokens[0].append(token_id)
    gen_batch._num_tokens[0] += 1
    if gen_batch._num_tokens[0] >= gen_batch.max_tokens[0]:
        finish_reason = "length"

    if gen_batch._matchers[0].advance(token_id):
        finish_reason = "stop"

    if finish_reason is not None:
        prompt_cache = gen_batch.extract_cache(0)
        all_tokens = gen_batch.tokens[0]
        response = Response(
            uid=gen_batch.uids[0],
            token=token_id,
            logprobs=logprobs_1d,
            finish_reason=finish_reason,
            prompt_cache=prompt_cache,
            all_tokens=all_tokens,
        )
        if stats is not None:
            _log_mtp_stats(gen_batch.uids[0], stats, finish_reason)
        # Drop state *before* filter([]) so the patched_filter epilogue
        # doesn't double-log when the standard finish path already logged.
        if hasattr(gen_batch, "_omlx_mtp_state"):
            try:
                delattr(gen_batch, "_omlx_mtp_state")
            except AttributeError:
                pass
        gen_batch.filter([])
        return [response]

    return [
        Response(
            uid=gen_batch.uids[0],
            token=token_id,
            logprobs=logprobs_1d,
            finish_reason=None,
            prompt_cache=None,
            all_tokens=None,
        )
    ]
