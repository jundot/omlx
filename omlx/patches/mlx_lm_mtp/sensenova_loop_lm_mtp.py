# SPDX-License-Identifier: Apache-2.0
"""SenseNova-Loop-9B LM MTP head runtime patch.

Attaches the loop9b built-in ``MTPModule`` to ``language_model.mtp`` and adds
``mtp_forward`` / ``make_mtp_cache`` so the LM MTP batch generator
(``mlx_lm_mtp.batch_generator``) can run the loop9b MTP head.

The VLM MTP drafter interface (``LoopMTPDrafter``) lives in the separate
module ``mlx_vlm_mtp.sensenova_loop_vlm_mtp``; this file contains **only** the
LM MTP path. LM and VLM MTP patches are stored as distinct files so the LM
batch generator does not depend on any VLM drafter code.

Background:
- loop9b MTP weights are oQ4e quantized (``model-mtp.safetensors``: U32
  packed + BF16 scales/biases). The stock ``Qwen3_5MTPDraftModel`` uses
  non-quantized ``nn.Linear`` and cannot load quantized weights.
- loop9b ``MTPModule`` (registered by qwen35_vlm_runtime, quantization-aware,
  loaded via ``_remap_root_mtp_weights`` + ``quant_predicate``) hangs on
  ``language_model.mtp``; it is the **only** module that correctly holds the
  quantized MTP weights.
- ``qwen35_vlm_runtime``'s ``type(self) is not cls`` guard skips loop9b
  subclasses, so this module attaches the MTP head here instead.

All changes are monkey-patches; the upstream MLX internals are untouched.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import KVCache

logger = logging.getLogger(__name__)

_APPLIED = False


def _patch_loop_mtp_attach() -> None:
    """Attach MTPModule to loop9b __init__ (qwen35_vlm_runtime's
    type(self) is not cls guard skips loop9b subclasses)."""
    try:
        from mlx_vlm.models.sensenova_loop import language as sl_lang
        from mlx_vlm.models.qwen3_5 import language as q35_lang
    except Exception as e:  # pragma: no cover
        logger.debug("loop MTP attach patch skipped: %s", e)
        return

    cls = sl_lang.LanguageModel
    if getattr(cls, "_sl_mtp_attached", False):
        return

    # qwen35_vlm_runtime registered MTPDecoderLayer/MTPModule on q35_lang.
    if not hasattr(q35_lang, "MTPModule"):
        logger.debug("MTPModule not registered (qwen35_vlm_runtime not applied)")
        return

    original_init = cls.__init__

    def _init(self, args, config=None):
        from ..mlx_vlm_mtp import is_mtp_attach_enabled
        from . import is_mtp_active

        original_init(self, args, config)
        n_mtp = int(getattr(args, "mtp_num_hidden_layers", 0) or 0)
        # Gate so checkpoints without mtp.* weights don't fail strict load (#1426).
        attach_enabled = bool(is_mtp_attach_enabled())
        self._omlx_mtp_decode_enabled = bool(
            n_mtp > 0 and attach_enabled and is_mtp_active()
        )
        if n_mtp > 0 and attach_enabled:
            # Use q35 MTPModule; attach even when decode is off so self.mtp exists for other callers.
            self.mtp = q35_lang.MTPModule(args)
        if self._omlx_mtp_decode_enabled:
            # Propagate the WEB-set draft depth verbatim: set_mtp_depth already
            # clamps to [1, MAX_LIGHTNING_MTP_DRAFT_TOKENS=8]; no second clamp.
            from . import get_mtp_depth, is_mtp_depth_fixed
            self._omlx_mtp_depth = get_mtp_depth()
            self._omlx_mtp_depth_fixed = is_mtp_depth_fixed()
            # _omlx_mtp_batch_rollback not set: consumer needs uids > 1; LM MTP is single-uid.
            self._omlx_mtp_chain = True

    cls.__init__ = _init
    setattr(cls, "_sl_mtp_attached", True)
    logger.debug("loop9b LanguageModel MTPModule attached")


# ---------------------------------------------------------------------------
# Loop LanguageModel: mtp_forward / make_mtp_cache.
# ---------------------------------------------------------------------------
def _patch_loop_mtp_forward() -> None:
    """Add mtp_forward / make_mtp_cache to loop9b LanguageModel."""
    try:
        from mlx_vlm.models.sensenova_loop import language as sl_lang
    except Exception as e:  # pragma: no cover
        logger.debug("loop mtp_forward patch skipped: %s", e)
        return

    cls = sl_lang.LanguageModel
    if getattr(cls, "_sl_mtp_forward_patched", False):
        return

    def mtp_forward(
        self,
        hidden_states,
        next_token_ids,
        mtp_cache,
        return_hidden: bool = False,
        logits_keep: int = 0,
    ):
        """MTP-head forward (depth-k chain contract)."""
        embed = self.model.embed_tokens
        mtp_out = self.mtp(hidden_states, next_token_ids, embed, mtp_cache)
        logits_source = mtp_out
        if logits_keep and logits_source.shape[1] > logits_keep:
            logits_source = logits_source[:, -logits_keep:, :]
        if self.args.tie_word_embeddings:
            logits = embed.as_linear(logits_source)
        else:
            logits = self.lm_head(logits_source)
        if return_hidden:
            return logits, mtp_out
        return logits

    def make_mtp_cache(self):
        if hasattr(self, "mtp"):
            return [KVCache() for _ in self.mtp.layers]
        return []

    mtp_forward._omlx_lm_head_logits = True
    mtp_forward._omlx_head_cache_only = True
    cls.mtp_forward = mtp_forward
    cls.make_mtp_cache = make_mtp_cache
    setattr(cls, "_sl_mtp_forward_patched", True)
    logger.debug("loop9b LanguageModel mtp_forward/make_mtp_cache added")


# ---------------------------------------------------------------------------
def apply() -> bool:
    """Idempotent loop9b LM MTP patch: bypass spec_verify, attach MTPModule,
    add mtp_forward / make_mtp_cache. (Sole SenseNova-Loop adaptation now.)"""
    global _APPLIED
    if _APPLIED:
        return True
    # Inlined from qwen35_vlm_runtime (ported 2026-12-02): these two are the
    # only q35 sub-patches the LM MTP path needs; both are idempotent and
    # coordinate with the official apply() chain other models still use.
    try:
        from mlx_vlm.models.qwen3_5 import config as q35_config
        from mlx_vlm.models.qwen3_5 import language as q35_lang

        _patch_q35_text_config(q35_config)
        _register_q35_mtp_classes(q35_lang)
    except Exception as e:  # pragma: no cover
        logger.warning(
            "q35 MTP class registration failed; MTP head will NOT attach: %s", e
        )
    # The 56-slot plan multi-visits SSM slots; the inlined patches adapt it.
    try:
        _patch_loop_verify_capacity()
        _patch_loop_validate_speculation()
    except Exception as e:  # pragma: no cover
        logger.debug("loop multi-visit spec patches (MTP) failed: %s", e)
    _patch_loop_language_model_call("_sl_spec_verify_bypassed")
    _patch_loop_mtp_attach()
    _patch_loop_mtp_forward()
    _APPLIED = True
    logger.info("sensenova_loop_lm_mtp.apply() applied")
    return True


# Slot->visit map keyed by hash(plan): the plan tuple's hash is content-based, so
# same-model reloads reuse the entry, other models never collide, and the plan
# stays GC-able after unload.
_SL_MV_CACHE: dict = {}

def _patch_loop_verify_capacity() -> None:
    """Scale the verifier's speculation window by the loop eval_count."""
    try:
        from mlx_vlm.models.qwen3_5.speculative_verifier import (
            Qwen3_5BatchInvariantForward,
        )
        from mlx_vlm.speculative.cache_state import start_speculative_cache
    except Exception as e:  # pragma: no cover
        logger.debug("verifier verify capacity patch skipped: %s", e)
        return

    if getattr(Qwen3_5BatchInvariantForward, "_sl_verify_capacity_patched", False):
        return

    def _loop_eval_count(language_model) -> int:
        config = getattr(language_model, "config", None)
        loop = getattr(config, "loop_settings", None)
        if isinstance(loop, dict):
            count = loop.get("eval_count")
            if isinstance(count, int) and count >= 1:
                return count
        return 1

    def _set_multi_visit(language_model, cache, count):
        """Annotate ArraysCache slots with per-slot visit multiplicity for commit."""
        if count <= 1 or cache is None:
            return
        plan = getattr(getattr(language_model, "model", None),
                       "_execution_plan", None)
        if plan is None:
            plan = getattr(language_model, "_execution_plan", None)
        if plan is None:
            return
        from mlx_vlm.models.cache import ArraysCache
        # Cache the slot->visit map per plan instead of rebuilding it per verify call.
        key = hash(plan)
        mv = _SL_MV_CACHE.get(key)
        if mv is None:
            visits = Counter(plan)
            mv = {si: visits[pi] for si, pi in enumerate(plan) if visits[pi] > 1}
            _SL_MV_CACHE[key] = mv
        for c in cache:
            if isinstance(c, ArraysCache):
                c._sl_multi_visit = mv

    def _patched_verify(self, language_model, inputs, *, cache=None, **kwargs):
        count = _loop_eval_count(language_model)
        length = inputs.shape[1] * count if count > 1 else inputs.shape[1]
        if count > 1:
            logger.debug(
            "SL-VERIFY-CAP: loop count=%d length=%d (orig=%d)",
                count, length, inputs.shape[1],
            )
            _set_multi_visit(language_model, cache if cache is not None else [], count)
        transaction = start_speculative_cache(
            cache if cache is not None else [], length
        )
        try:
            output = self(language_model, inputs, cache=cache, **kwargs)
            output.gdn_states = transaction
            return output
        except BaseException:
            transaction.abort()
            raise

    Qwen3_5BatchInvariantForward.verify = _patched_verify
    setattr(Qwen3_5BatchInvariantForward, "_sl_verify_capacity_patched", True)
    logger.debug("Qwen3.5 verifier verify capacity patch installed")

def _patch_loop_validate_speculation() -> None:
    """Relax commit validation for multi-visit loop slots to a lower bound."""
    try:
        from mlx_vlm.models.cache import ArraysCache
    except Exception as e:  # pragma: no cover
        logger.debug("validate_speculation patch skipped: %s", e)
        return

    if getattr(ArraysCache, "_sl_validate_patched", False):
        return

    def _patched_validate(self, lengths, generation=None):
        transaction = self._speculation
        if transaction is None:
            raise RuntimeError("No speculative cache transaction is active.")
        if generation is not None and generation != transaction["generation"]:
            raise RuntimeError("Attempted to commit a stale cache transaction.")
        from mlx_vlm.models.cache import _speculative_lengths

        total = transaction["length"]
        norm = _speculative_lengths(lengths, self.batch_size, total)
        records = transaction["records"]
        initial_state = transaction["initial_state"]
        missing = [
            index
            for index, (initial, current) in enumerate(
                zip(initial_state, self.cache)
            )
            if initial is not current and index not in records
        ]
        if missing:
            raise RuntimeError(
                "Speculative cache state changed without temporal records for "
                f"slots {missing}."
            )
        # Multi-visit loop slots may record longer than `total`; accept any
        # slot whose recorded length covers the committed prefix.
        need = max(norm) if norm else 0
        for index in records:
            rec = self._recorded_length(index)
            if rec < need:
                raise RuntimeError(
                    "Temporal cache history does not cover the full window."
                )
        return transaction, norm

    ArraysCache.validate_speculation = _patched_validate
    setattr(ArraysCache, "_sl_validate_patched", True)
    logger.debug("ArraysCache.validate_speculation relaxed for loop slots")

    # Also patch commit_speculation: multi-visit slots hold count concatenated segments.
    orig_commit = ArraysCache.commit_speculation

    def _patched_commit(self, lengths, generation=None):
        transaction = self._speculation
        if transaction is None:
            return orig_commit(self, lengths, generation)
        mv = getattr(self, "_sl_multi_visit", None)
        if not mv:
            return orig_commit(self, lengths, generation)
        transaction, norm = self.validate_speculation(lengths, generation)
        total = transaction["length"]
        # Single-visit slots recorded only block_len steps, so use the un-scaled total.
        base_total = total // max(set(mv.values()))
        initial_state = transaction["initial_state"]
        raw = norm
        for index, record in transaction["records"].items():
            count = mv.get(index)
            if count and count > 1:
                # Multi-visit SSM slot: partial accept indexes intermediate[:, raw-1];
                # a full accept (raw == block_len) returns final (keep == slot_total).
                block_len = total // count
                sel = [total if k >= block_len else k for k in raw]
                slot_total = total
            else:
                sel = raw
                slot_total = base_total
            if record[0] == "states":
                self.cache[index] = self._select_speculative_states(
                    record, initial_state[index], sel, slot_total,
                )
            else:
                self.cache[index] = self._select_speculative_window(record, sel)
        self._restore_speculative_metadata(raw, transaction["initial_metadata"])
        self._speculation = None

    ArraysCache.commit_speculation = _patched_commit
    setattr(ArraysCache, "_sl_commit_patched", True)
    logger.debug("ArraysCache.commit_speculation handles multi-visit slots")

def _patch_loop_language_model_call(guard_flag: str) -> None:
    """Bypass the native speculative_verify ValueError via the qwen3_5 base."""
    try:
        from mlx_vlm.models.sensenova_loop import language as sl_lang
        from mlx_vlm.models.qwen3_5 import language as q35_lang
    except Exception as e:  # pragma: no cover
        logger.debug("loop LanguageModel call patch skipped: %s", e)
        return

    cls = sl_lang.LanguageModel
    if getattr(cls, guard_flag, False):
        return

    orig_call = cls.__call__

    def _patched_call(self, *args, **kwargs):
        # capture requests need the post-norm hidden as the 5th feature (force return_hidden).
        needs_capture = kwargs.get("speculative_verify", False) or bool(
            kwargs.get("capture_layer_ids")
        )
        # Native MTP-verify keys must route through the exact verifier: the native
        # return_hidden path mis-indexes SSM state when eval_count > 1.
        if not needs_capture and kwargs.get("return_hidden") and kwargs.get(
            "n_confirmed"
        ) is not None:
            needs_capture = True
        if needs_capture:
            # Delegate to the qwen3_5 base; the verifier derives n_confirmed/position_ids.
            base = q35_lang.LanguageModel.__call__
            kwargs.setdefault("return_hidden", True)
            kwargs.pop("n_confirmed", None)
            kwargs.pop("position_ids", None)
            # speculative_verify makes verify() return a SpeculativeCacheTransaction
            # sized by _patch_loop_verify_capacity, enabling the native rollback path.
            kwargs["speculative_verify"] = True
            return base(self, *args, **kwargs)
        return orig_call(self, *args, **kwargs)

    cls.__call__ = _patched_call
    setattr(cls, guard_flag, True)
    logger.debug("loop9b LanguageModel.__call__ speculative_verify bypassed (%s)", guard_flag)


# --------------------------------------------------------------------------- #
# Ported from omlx/patches/mlx_vlm_mtp/qwen35_vlm_runtime.py (2026-12-02):
# the two sub-patches the LM MTP path needs. Idempotent; they coordinate with
# the official apply() chain (same guards: hasattr MTPModule / _omlx_mtp_from_dict_patched).
# --------------------------------------------------------------------------- #

def _patch_q35_text_config(q35_config: Any) -> None:
    """Keep ``mtp_num_hidden_layers`` through ``TextConfig.from_dict``.

    The dataclass ``from_dict`` filter drops undeclared fields; without this
    ``LanguageModel.__init__`` never sees the MTP depth.
    """
    cls = q35_config.TextConfig
    if getattr(cls, "_omlx_mtp_from_dict_patched", False):
        return
    original_from_dict = cls.from_dict.__func__

    def patched_from_dict(cls_inner, params):
        instance = original_from_dict(cls_inner, params)
        instance.mtp_num_hidden_layers = int(
            (params or {}).get("mtp_num_hidden_layers", 0) or 0
        )
        return instance

    cls.from_dict = classmethod(patched_from_dict)
    cls._omlx_mtp_from_dict_patched = True


def _register_q35_mtp_classes(q35_lang: Any) -> None:
    """Attach MTPDecoderLayer / MTPModule to the qwen3_5 language module."""
    if hasattr(q35_lang, "MTPModule"):
        return

    Attention = q35_lang.Qwen3_5Attention
    MLP = q35_lang.Qwen3_5MLP
    from mlx_vlm.models.qwen3_5.language import create_attention_mask

    class MTPDecoderLayer(nn.Module):
        """Full-attention transformer layer used inside the dense MTP head."""

        def __init__(self, args):
            super().__init__()
            self.self_attn = Attention(args)
            self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
            self.post_attention_layernorm = nn.RMSNorm(
                args.hidden_size, eps=args.rms_norm_eps
            )
            self.mlp = MLP(args.hidden_size, args.intermediate_size)

        def __call__(self, x, mask=None, cache=None, position_ids=None):
            r = self.self_attn(self.input_layernorm(x), mask, cache, position_ids)
            h = x + r
            return h + self.mlp(self.post_attention_layernorm(h))

    class MTPModule(nn.Module):
        """MTP head (mlx-lm PR 990): predicts t+2 by fusing the pre-norm
        hidden state at t with the embedding of sampled token t+1."""

        def __init__(self, args):
            super().__init__()
            self.pre_fc_norm_hidden = nn.RMSNorm(
                args.hidden_size, eps=args.rms_norm_eps
            )
            self.pre_fc_norm_embedding = nn.RMSNorm(
                args.hidden_size, eps=args.rms_norm_eps
            )
            self.fc = nn.Linear(args.hidden_size * 2, args.hidden_size, bias=False)
            self.layers = [
                MTPDecoderLayer(args) for _ in range(args.mtp_num_hidden_layers)
            ]
            self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

        def __call__(self, hidden_states, next_token_ids, embed_tokens, cache=None):
            embeds = embed_tokens(next_token_ids)
            e = self.pre_fc_norm_embedding(embeds)
            h = self.pre_fc_norm_hidden(hidden_states)
            fused = self.fc(mx.concatenate([e, h], axis=-1))

            if cache is None:
                cache = [None] * len(self.layers)

            mask = create_attention_mask(fused, cache[0] if cache else None)
            # The fused MRoPE kernel reads one row per batch row.
            offset = getattr(cache[0], "offset", 0) if cache else 0
            position_ids = None
            if isinstance(offset, int):
                batch, length = fused.shape[:2]
                positions = mx.arange(offset, offset + length)
                position_ids = mx.broadcast_to(positions, (3, batch, length))
            for layer, c in zip(self.layers, cache):
                fused = layer(fused, mask, c, position_ids)

            return self.norm(fused)

    q35_lang.MTPDecoderLayer = MTPDecoderLayer
    q35_lang.MTPModule = MTPModule
