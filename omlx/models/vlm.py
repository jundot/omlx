# SPDX-License-Identifier: Apache-2.0
"""
VLM (Vision-Language Model) adapter for BatchGenerator integration.

This module provides VLMModelAdapter, a wrapper around mlx-vlm's model
that presents a standard model interface compatible with mlx-lm's
BatchGenerator. The adapter handles vision embedding injection during
prefill while allowing standard token-ID-based decode.

Architecture:
    VLMModelAdapter wraps the VLM's language_model, intercepting calls
    during prefill to substitute token IDs with pre-computed vision+text
    embeddings. After prefill, the adapter becomes transparent, passing
    token IDs directly to language_model for autoregressive decode.

    The vision encoder runs ONCE before BatchGenerator.insert(), and the
    resulting embeddings are registered via set_pending_embeddings().
    During chunked prefill, the adapter slices embeddings to match the
    chunk size requested by BatchGenerator.
"""

import logging
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_vlm.models.cache import RotatingKVCache

logger = logging.getLogger(__name__)


# Cached tokens below which decode/verify rows keep rank-three positions (the
# masked QSA path): _GATHERED_STEP_MIN_CONTEXT, the M5 Max crossover for the
# gathered arms (~12k serial, higher for MTP) -- unless Qwen4's fused attention
# rows run on this GPU: the masked path is then faster at every context (M5
# Ultra, 16K-128K) and bit-identical to the unfused MLX ops, so steps never
# switch.
_GATHERED_STEP_MIN_CONTEXT = 32768


def _step_text_positions_min_context() -> float:
    """Cached tokens from which a text-proven Qwen4 step takes rank-two
    positions (the gathered QSA arms); infinite while fused attention rows run."""
    try:
        from mlx_vlm.models.qwen4_exp import attn_fused
    except ImportError:
        return _GATHERED_STEP_MIN_CONTEXT
    return float("inf") if attn_fused.rows_available() else _GATHERED_STEP_MIN_CONTEXT


class PrefillReadyRotatingKVCache(RotatingKVCache):
    """Preserve short restored buffers while using the VLM cache API."""

    def size(self):
        if self.keys is None:
            return 0
        return min(super().size(), self.keys.shape[2])


def restore_bonsai_quantized_modules(model: nn.Module) -> int:
    """Rebind mlx-vlm 1-bit modules to the stock MLX quantized modules."""
    from mlx_vlm.quantization.one_bit import OneBitEmbedding, OneBitLinear

    restored = 0
    replacements = {
        OneBitLinear: nn.QuantizedLinear,
        OneBitEmbedding: nn.QuantizedEmbedding,
    }
    for _, module in model.named_modules():
        replacement = replacements.get(type(module))
        if replacement is not None:
            # Both classes store the same packed tensors and quantization fields.
            # Rebinding preserves loaded weights, frozen parameters, and aliases.
            module.__class__ = replacement
            restored += 1
    return restored


# Language models whose forward accepts ``skip_logits`` for cache-only prefill.
_SKIP_LOGITS_MODEL_TYPES = frozenset(
    {"qwen4_exp", "hy_v4_vl", "hy_v4_flash", "ernie5_5_moe"}
)

# M-RoPE language models whose layer caches are CacheLists (the position offset
# lives on the first child) and whose rope parameters nest per attention kind.
_HY_V4_MODEL_TYPES = frozenset({"hy_v4_vl", "hy_v4_flash"})


def rope_delta_to_float(value: Any) -> float:
    """Normalize optional scalar or batched RoPE state for one request.

    Empty arrays represent no position adjustment and therefore map to zero.
    """
    if hasattr(value, "reshape") and hasattr(value, "size"):
        if value.size == 0:
            return 0.0
        value = value.reshape(-1)[0]
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


class VLMModelAdapter(nn.Module):
    """
    Adapter wrapping a VLM's language_model for BatchGenerator compatibility.

    The BatchGenerator calls self.model(input_ids, cache=...) during prefill
    and decode. For VLM requests with images, this adapter substitutes
    pre-computed input_embeds during prefill. After prefill completes,
    decode uses standard token IDs (vision context is in KV cache).

    Thread safety:
        The pending embeddings are set by Scheduler._schedule_waiting()
        and consumed by BatchGenerator._process_prompts(), both running
        in the same thread (single ThreadPoolExecutor worker).

    Attributes:
        _vlm_model: The full VLM model (vision_tower + language_model + projector)
        _pending_embeds: Pre-computed embeddings for the next prefill
        _pending_kwargs: Extra model-specific kwargs (e.g., position_ids)
        _embed_offset: Current chunk offset during chunked prefill
    """

    def __init__(self, vlm_model: nn.Module):
        super().__init__()
        self._vlm_model = vlm_model
        self._language_model = vlm_model.language_model
        self._uses_minimax_m3_positions = self._detect_minimax_m3(vlm_model)
        self._uses_mrope = self._detect_mrope(vlm_model)
        self._offsets_in_cache_lists = self.model_type in _HY_V4_MODEL_TYPES

        # Pending vision embeddings state (set before prefill, cleared after)
        self._pending_embeds: mx.array | None = None
        self._pending_kwargs: dict[str, Any] = {}
        self._embed_offset: int = 0

        # Per-request mRoPE state: UID → rope_delta mapping.
        # Populated by scheduler after VLM prefill, consumed during decode.
        # The _patched_generation_batch_step builds _batch_rope_deltas
        # from this dict + current batch UIDs before each step.
        self._uid_rope_deltas: dict[int, float] = {}
        self._batch_rope_deltas: mx.array | None = None
        # External/chunked text prefill owns a stronger position-shape proof
        # than the generic decode binder: the scheduler has already excluded
        # media embeddings and is advancing one request's scalar cache. Qwen4
        # uses that proof to keep its position ids rank two, which is exactly
        # equivalent to three broadcast-identical mRoPE planes and preserves
        # the qualified gathered-QSA path. Generic/media/batched binds reset
        # the proof and retain the ordinary rank-three fail-closed path.
        self._qwen4_text_prefill_positions = False
        # UIDs whose prefill the scheduler proved text-only; their batch-one
        # decode/verify steps may reuse the rank-two position proof.
        self._uid_text_positions: set = set()
        # Step-scoped proof (see set_step_rope_deltas): covers every adapter
        # call of the bound step and is cleared by the next bind.
        self._qwen4_step_text_positions = False
        # Full prompt ids for the next prefill call (see bind_prefill_prompt_ids).
        self._prefill_prompt_ids: list[int] | None = None
        # Native-head MTP reuses mlx-lm's GenerationBatch. Embeddings-prefilled
        # rows stay on standard decode because prompt-history priming skips
        # inputs_embeds forwards.
        self._native_mtp_disabled_uids: set[int] = set()
        self._minicpm_speculative_transactions: list[Any] = []
        self._nemotron_mtp_head = None

    def enable_nemotron_mtp(self, head, *, depth: int) -> None:
        """Bind official head weights; request state owns every mutable cache."""
        head.bind(self._vlm_model)
        self._nemotron_mtp_head = head
        self._omlx_mtp_decode_enabled = True
        self._omlx_mtp_chain = True
        self._omlx_mtp_multi_request = True
        self._omlx_mtp_depth = depth
        self._omlx_mtp_depth_fixed = True
        self._omlx_mtp_head_hidden_normed = True
        self._omlx_native_mtp_full_prompt = True

    def prime_native_mtp(self, tokens, hidden, bonus):
        import copy

        head = copy.copy(self._nemotron_mtp_head)
        head.reset(self._vlm_model)
        head.prefill_from_target_hidden(
            tokens,
            hidden,
            bonus,
            lambda logits: mx.argmax(logits, axis=-1),
            greedy=True,
        )
        mx.eval([entry.state for entry in head._cache])
        return head._cache, tokens.shape[1]

    def abort_speculative_forward(self) -> None:
        """Restore any uncommitted native verify after a failed decode step."""
        transactions = self._minicpm_speculative_transactions
        self._minicpm_speculative_transactions = []
        if transactions:
            from mlx_vlm.speculative.cache_state import abort_speculative_round

            for transaction in transactions:
                abort_speculative_round(transaction)

    def release_resources(self) -> None:
        """Drop references to VLM-owned MLX arrays before engine teardown reclaim."""
        self.abort_speculative_forward()
        if self._vlm_model is not None:
            try:
                from ..patches.qwen35_ane_prefill import release_qwen35_ane_prefill

                # EngineCore calls this hook after draining its worker.
                released, programs = release_qwen35_ane_prefill(self._vlm_model)
                if released:
                    logger.info(
                        "Released %d ANE prefill module state(s) (%d program(s)) "
                        "on VLM engine close",
                        released,
                        programs,
                    )
            except Exception:
                logger.warning("ANE prefill state release failed", exc_info=True)
        close = getattr(self._vlm_model, "close", None)
        if callable(close):
            close()
        self._pending_embeds = None
        self._pending_kwargs = {}
        self._uid_rope_deltas.clear()
        self._uid_text_positions.clear()
        self._batch_rope_deltas = None
        self._qwen4_text_prefill_positions = False
        self._qwen4_step_text_positions = False
        self._native_mtp_disabled_uids.clear()
        self._nemotron_mtp_head = None
        self._language_model = None
        self._vlm_model = None

    @property
    def mtp(self):
        """Expose an attached Lightning MTP head, when the model provides one."""
        if self._nemotron_mtp_head is not None:
            return self._nemotron_mtp_head
        language_model = self._language_model
        getter = getattr(language_model, "get_mtp_module", None)
        if callable(getter):
            return getter()
        return getattr(language_model, "mtp", None)

    def mtp_forward(
        self,
        hidden_states,
        next_token_ids,
        mtp_cache,
        return_hidden: bool = False,
        logits_keep: int = 0,
    ):
        if self._nemotron_mtp_head is not None:
            head = self._nemotron_mtp_head
            hidden, next_hidden = head._forward_hidden(
                head._input_embed(next_token_ids),
                hidden_states,
                next_token_ids,
                mtp_cache,
            )
            logits = head._lm_head_fn(
                hidden[:, -logits_keep:] if logits_keep else hidden
            )
            return (logits, next_hidden) if return_hidden else logits
        return self._language_model.mtp_forward(
            hidden_states,
            next_token_ids,
            mtp_cache,
            return_hidden=return_hidden,
            logits_keep=logits_keep,
        )

    def make_mtp_cache(self):
        if self._nemotron_mtp_head is not None:
            return self._nemotron_mtp_head.make_cache()
        make_cache = getattr(self._language_model, "make_mtp_cache", None)
        return make_cache() if callable(make_cache) else []

    def rollback_speculative_cache(self, caches, gdn_states, accepted, block_size):
        return self._language_model.rollback_speculative_cache(
            caches,
            gdn_states,
            accepted,
            block_size,
        )

    def speculative_verify_logits(self, inputs, cache, sampler):
        return self._language_model.speculative_verify_logits(
            inputs,
            cache,
            sampler,
        )

    # Runtime family patches use this marker to avoid installing an older,
    # model-specific copy of the same adapter plumbing.
    _omlx_mtp_adapter_patched = True

    @property
    def layers(self):
        """Expose language model layers for cache creation.

        Tries, in order: nested ``model.layers`` (Qwen2VL etc.), nested
        ``model.blocks`` (Molmo / Molmo2 / molmo_point / Moondream3), flat
        ``layers``, flat ``blocks``. Covers all four mlx-vlm conventions.
        """
        lm = self._language_model
        for parent in (getattr(lm, "model", None), getattr(lm, "backbone", None), lm):
            if parent is None:
                continue
            for attr in ("layers", "blocks"):
                v = getattr(parent, attr, None)
                if v is not None:
                    return v
        raise AttributeError(
            f"{type(lm).__name__} has no .layers/.blocks (flat or nested)"
        )

    @property
    def model_type(self) -> str:
        """Expose model_type for config access."""
        if hasattr(self._vlm_model, "config") and hasattr(
            self._vlm_model.config, "model_type"
        ):
            return self._vlm_model.config.model_type
        return "vlm"

    @property
    def dense_kv_attention(self) -> bool:
        """Whether the language model's attention reads dense keys and values."""
        return getattr(self._language_model, "dense_kv_attention", False) is True

    @property
    def supports_skip_lm_head(self) -> bool:
        """Whether the wrapped official language model has a cache-only pass."""
        return self.model_type in _SKIP_LOGITS_MODEL_TYPES

    @property
    def config(self):
        """Expose model config."""
        return self._vlm_model.config

    @property
    def args(self):
        """Expose model args (alias for config, used by some mlx-lm code)."""
        if hasattr(self._language_model, "args"):
            return self._language_model.args
        return self.config

    def make_cache(self) -> list[Any]:
        """
        Create KV cache using the language model's make_cache().

        Returns the same cache types (KVCache, RotatingKVCache, ArraysCache, etc.)
        as if the language model were used directly. Falls back to default KVCache
        per layer if the language model doesn't define make_cache().
        """
        if hasattr(self._language_model, "make_cache"):
            return self._language_model.make_cache()
        from mlx_lm.models.cache import KVCache

        return [KVCache() for _ in range(len(self.layers))]

    def restore_cache(self, caches):
        """Bind the stable SSD tensor format to the active model's cache classes."""
        from mlx_lm.models import cache as lm_cache
        from mlx_vlm.models.cache import PoolingCache

        from ..cache._rotating_subclass import (
            PrefillReadyRotatingKVCache as LMRestoredRotatingKVCache,
        )

        def restore(source, target):
            if hasattr(source, "_inner"):
                source = source._inner
            children = getattr(target, "caches", None)
            if children is not None:
                return type(target)(
                    *(
                        restore(old, new)
                        for old, new in zip(source.caches, children, strict=True)
                    )
                )
            restored_rotating = (
                type(source) is LMRestoredRotatingKVCache
                and type(target) is RotatingKVCache
            )
            if restored_rotating:
                target = PrefillReadyRotatingKVCache(source.max_size, source.keep)
            if not restored_rotating and (
                type(source) is type(target)
                or type(source).__name__ != type(target).__name__
            ):
                return source
            if type(source) is lm_cache.ArraysCache:
                target.cache = list(source.cache)
                target.left_padding = source.left_padding
                target.lengths = source.lengths
            elif type(source) in (
                lm_cache.KVCache,
                lm_cache.RotatingKVCache,
                lm_cache.ChunkedKVCache,
                LMRestoredRotatingKVCache,
            ):
                target.keys, target.values = source.keys, source.values
                target.offset = source.offset
                if isinstance(source, lm_cache.RotatingKVCache):
                    target.keep, target.max_size = source.keep, source.max_size
                    target._idx = source._idx
                elif type(source) is lm_cache.ChunkedKVCache:
                    target.chunk_size = source.chunk_size
                    target.start_position = source.start_position
            elif type(target) is PoolingCache:
                state = source.state
                if len(state) == 5:
                    # SSD reconstruction uses the oMLX text cache layout.
                    if any(value is not None for value in state[3:]):
                        raise ValueError(
                            "Cannot restore text pooling overlap into VLM cache"
                        )
                    state = state[:3]
                target.meta_state = source.meta_state
                target.state = state
            else:
                target.meta_state = source.meta_state
                target.state = source.state
            return target

        return [
            restore(old, new)
            for old, new in zip(caches, self.make_cache(), strict=True)
        ]

    def set_pending_embeddings(
        self,
        inputs_embeds: mx.array,
        extra_kwargs: dict[str, Any] | None = None,
        start_offset: int = 0,
    ) -> None:
        """
        Register pre-computed vision+text embeddings for the next prefill.

        Must be called before BatchGenerator.insert() for VLM requests.
        The embeddings will be consumed during the subsequent prefill
        and automatically cleared when prefill completes.

        Args:
            inputs_embeds: Merged vision+text embeddings, shape (1, seq_len, hidden_dim)
            extra_kwargs: Model-specific kwargs (e.g., for Gemma3: attention_mask_4d)
            start_offset: Initial offset into embeddings (for cache-hit requests
                          where the first ``start_offset`` tokens are already cached)
        """
        self._pending_embeds = inputs_embeds
        self._pending_kwargs = extra_kwargs or {}
        self._embed_offset = start_offset

    def clear_pending_embeddings(self) -> None:
        """Explicitly clear pending embeddings (called after prefill or on abort)."""
        self._pending_embeds = None
        self._pending_kwargs = {}
        self._embed_offset = 0

    @staticmethod
    def _detect_minimax_m3(vlm_model) -> bool:
        """Check if VLM model uses MiniMax M3 position-id semantics."""
        config = getattr(vlm_model, "config", None)
        if config is None:
            return False
        minimax_types = {"minimax_m3", "minimax_m3_vl"}
        if getattr(config, "model_type", None) in minimax_types:
            return True
        text_config = getattr(config, "text_config", None)
        return getattr(text_config, "model_type", None) in minimax_types

    @staticmethod
    def _detect_mrope(vlm_model) -> bool:
        """Check if VLM model uses multi-dimensional RoPE (mRoPE)."""
        if VLMModelAdapter._detect_minimax_m3(vlm_model):
            return True
        config = getattr(vlm_model, "config", None)
        if config is None:
            return False
        if getattr(config, "model_type", None) in _HY_V4_MODEL_TYPES:
            return True
        text_config = getattr(config, "text_config", None)
        if text_config is None:
            return False
        rope_cfg = getattr(text_config, "rope_scaling", None) or getattr(
            text_config, "rope_parameters", None
        )
        if isinstance(rope_cfg, dict):
            return "mrope_section" in rope_cfg
        return False

    def _offset_owner(self, cache: Any) -> Any:
        """The cache object whose ``offset`` gives the row positions."""
        children = getattr(cache, "caches", None)
        return children[0] if self._offsets_in_cache_lists and children else cache

    def clear_vlm_position_state(self) -> None:
        """Clear stale mRoPE position state from previous VLM requests.

        Must be called before text-only request prefill to prevent
        position contamination from prior VLM requests. The language model
        stores ``_position_ids`` and ``_rope_deltas`` as instance variables
        during ``get_input_embeddings()``; these persist across requests
        and cause wrong position computation for text-only prompts.

        Always sets both attributes unconditionally because they may not
        exist yet (only created on first ``get_input_embeddings()`` call),
        but the LanguageModel.__call__() accesses them without hasattr.
        """
        self._language_model._position_ids = None
        self._language_model._rope_deltas = None
        self._batch_rope_deltas = None
        self._qwen4_text_prefill_positions = False
        self._qwen4_step_text_positions = False

    def register_rope_delta(self, uid: int, delta: float) -> None:
        """Register rope_delta for a UID after VLM prefill."""
        self._uid_rope_deltas[uid] = delta

    def unregister_rope_delta(self, uid: int) -> None:
        """Remove rope_delta for a finished/aborted UID."""
        self._uid_rope_deltas.pop(uid, None)
        self._uid_text_positions.discard(uid)
        self._native_mtp_disabled_uids.discard(uid)

    def mark_text_positions(self, uid: int) -> None:
        """Record the scheduler's text-only proof for ``uid`` (see set_step_rope_deltas)."""
        self._uid_text_positions.add(uid)

    def set_step_rope_deltas(self, deltas: mx.array, uids) -> None:
        """Bind rope deltas for one decode/verify step; a text-proven batch-one
        request keeps Qwen4's rank-two positions, others stay rank-three."""
        self._batch_rope_deltas = deltas
        uids = list(uids) if uids is not None else []
        self._qwen4_text_prefill_positions = False
        self._qwen4_step_text_positions = bool(
            len(uids) == 1 and uids[0] in self._uid_text_positions
        )

    def set_native_mtp_request_eligible(self, uid: int, eligible: bool) -> None:
        """Record whether a BatchGenerator row may use native-head MTP.

        The scheduler calls this after ``insert()`` and before the first
        decode step. Text-only rows are eligible; embeddings-prefilled rows
        retain the same VLM cache but stay on standard autoregressive decode.
        """
        if eligible:
            self._native_mtp_disabled_uids.discard(uid)
        else:
            self._native_mtp_disabled_uids.add(uid)

    def native_mtp_allowed_for_uids(self, uids: list[int]) -> bool:
        """Return False when any current row was prefixed with embeddings."""
        if self._nemotron_mtp_head is not None:
            return True
        return all(uid not in self._native_mtp_disabled_uids for uid in uids)

    def set_batch_rope_deltas(self, deltas: mx.array) -> None:
        """Set per-request rope_deltas for the current decode batch.

        Called by _patched_generation_batch_step before each step with
        an array of rope_deltas aligned to the batch slot order.
        """
        self._batch_rope_deltas = deltas
        self._qwen4_text_prefill_positions = False
        self._qwen4_step_text_positions = False

    def set_text_prefill_rope_delta(self, delta: float) -> None:
        """Bind one scheduler-proven text row for an imminent prefill call.

        This seam is intentionally separate from ``set_batch_rope_deltas``.
        Only the scheduler's external/chunked non-media prefill paths may call
        it. A later generic decode, media, or batched bind clears the proof.
        """

        self._batch_rope_deltas = mx.array([delta])
        self._qwen4_text_prefill_positions = True
        self._qwen4_step_text_positions = False

    def _batch_rope_deltas_for_size(self, batch_size: int) -> mx.array | None:
        """Return rope deltas aligned to the current model input batch size."""
        if self._batch_rope_deltas is None:
            return None
        deltas = self._batch_rope_deltas.reshape(-1)
        if deltas.size == batch_size:
            return deltas
        if not self._uses_minimax_m3_positions:
            logger.debug(
                "Skipping mRoPE batch deltas with %d rows for %d-row input",
                deltas.size,
                batch_size,
            )
            return None
        if deltas.size > batch_size:
            logger.debug(
                "Truncating mRoPE batch deltas from %d to %d rows",
                deltas.size,
                batch_size,
            )
            return deltas[:batch_size]
        logger.debug(
            "Padding mRoPE batch deltas from %d to %d rows",
            deltas.size,
            batch_size,
        )
        pad = mx.zeros((batch_size - deltas.size,), dtype=deltas.dtype)
        return mx.concatenate([deltas, pad], axis=0)

    def _position_ids_from_starts(
        self,
        starts: mx.array,
        batch_size: int,
        seq_len: int,
        *,
        qwen4_text_prefill_positions: bool = False,
    ) -> mx.array:
        """Build model-specific decode position_ids from per-row start offsets.

        Positions are sequential from each row's start: row r covers
        ``starts[r] .. starts[r] + seq_len - 1``. At single-token decode
        (seq_len == 1) this reduces to the start offset itself; for
        multi-token windows (the MTP verify rows) each position must
        advance, or every draft row gets rope-rotated at the *first* row's
        position — measured on Qwen3.6-35B-A3B as verify keys diverging
        O(1) from an AR-built cache while values matched, breaking
        verify/decode parity (and silently mis-rotating the KV the verify
        writes for accepted rows).
        """
        starts = starts.reshape(-1)[:batch_size]
        steps = mx.arange(seq_len, dtype=starts.dtype)
        seq_positions = starts[:, None] + steps[None, :]
        if self._uses_minimax_m3_positions:
            return seq_positions
        if (
            self.model_type == "qwen4_exp"
            and qwen4_text_prefill_positions
            and batch_size == 1
        ):
            # Qwen4's gathered-QSA qualification accepts canonical B1 text
            # positions as (1, T), never general multimodal (3, B, T) mRoPE.
            # The generic form constructed below is a broadcast of this exact
            # row across all three planes, so avoiding that broadcast changes
            # neither rotary values nor logits; it only preserves the proven
            # text-only fast-path contract.
            return seq_positions
        return mx.broadcast_to(seq_positions[None, :, :], (3, batch_size, seq_len))

    def get_last_rope_deltas(self) -> float:
        """Extract rope_deltas from language model after VLM prefill.

        Should be called after get_input_embeddings() which sets
        ``_rope_deltas`` on the language model.
        """
        rd = getattr(self._language_model, "_rope_deltas", None)
        if rd is None:
            return 0.0
        return rope_delta_to_float(rd)

    @property
    def has_pending_embeddings(self) -> bool:
        """Check if there are pending embeddings for prefill."""
        return self._pending_embeds is not None

    def minimum_prefill_prefix(self, tokens: list[int]) -> int:
        """Return the prefix that must run together before reusable boundaries."""
        if self.model_type != "deepseek_v4":
            return 0
        config = self._language_model.config
        if not config.vision_n_layers:
            return 0
        return next(
            (
                i + 1
                for i in range(len(tokens) - 1, -1, -1)
                if tokens[i] >= config.vocab_size
            ),
            0,
        )

    def prefetch_ple(self, next_ids: mx.array, current_ids: mx.array) -> None:
        """Forward the prompt loop's next-chunk notice to a language model that gathers ahead."""
        hook = getattr(self._language_model, "prefetch_ple", None)
        if hook is not None:
            hook(next_ids, current_ids)

    def prefetch_engram(
        self, next_ids: mx.array, current_ids: mx.array, cache=None
    ) -> None:
        """Forward the next-chunk Engram notice to DeepSeek V4.1."""
        hook = getattr(self._language_model, "prefetch_engram", None)
        if hook is not None:
            hook(next_ids, current_ids, cache=cache)

    def ple_gathers_ahead(self) -> bool:
        """Whether the language model gathers PLE rows one prefill chunk ahead."""
        probe = getattr(self._language_model, "ple_gathers_ahead", None)
        return bool(probe()) if probe is not None else False

    def bind_prefill_prompt_ids(self, prompt_ids: list[int] | None) -> None:
        """Bind the full prompt ids of the request whose prefill call runs next.

        Unlimited-OCR fixes its R-SWA or DASH prompt boundary from
        ``language_model._prompt_ids`` at cache offset 0. Its
        ``get_input_embeddings`` stores them on the shared language model, so a
        request encoded later can replace them before this request's first chunk.
        """
        self._prefill_prompt_ids = prompt_ids

    def _set_language_prompt_ids(self, cache: list[Any] | None) -> None:
        prompt_ids = self._prefill_prompt_ids
        self._prefill_prompt_ids = None
        if not hasattr(self._language_model, "_prompt_ids"):
            return
        # Only the first prefill chunk sets the boundary. Every other call
        # clears ids stored by another request's get_input_embeddings.
        offset = getattr(cache[0], "offset", None) if cache else None
        first_chunk = isinstance(offset, int) and offset == 0
        # A numpy array, like upstream: nn.Module keeps lists as child items.
        self._language_model._prompt_ids = (
            np.asarray(prompt_ids) if first_chunk and prompt_ids is not None else None
        )

    def _omlx_prefill(self, input_ids, cache=None, next_prefill_tokens=0, **kwargs):
        """Forward the scheduler's cache-only contract to DeepSeek V4.1.

        ``next_prefill_tokens`` is the size of the request's next prefill chunk
        (0 when none follows).
        """
        if self.model_type == "deepseek_v41":
            kwargs["_ced_prefill"] = True
            kwargs["next_prefill_tokens"] = next_prefill_tokens
        return self(input_ids, cache=cache, **kwargs)

    def __call__(
        self,
        input_ids: mx.array,
        cache: list[Any] | None = None,
        skip_lm_head: bool = False,
        **kwargs,
    ) -> Any:
        """
        Forward pass, dispatching between VLM prefill and standard decode.

        Supports three paths:
        1. Batched VLM: ``inputs_embeds`` kwarg from _process_prompts()
        2. Legacy single VLM: ``_pending_embeds`` set via set_pending_embeddings()
        3. Standard decode: token IDs only

        Args:
            input_ids: Token IDs, shape (batch, seq_len)
            cache: KV cache list
            **kwargs: Additional kwargs from BatchGenerator.
                inputs_embeds: Pre-computed embeddings for batched VLM prefill
                vlm_extra_kwargs: Model-specific kwargs (e.g., position_ids)

        Returns:
            Model output (logits as mx.array)
        """
        # Consume the scheduler proof before doing any work. A failed/cancelled
        # call therefore cannot leave a text-only capability armed for a later
        # media or generic request. Each external prefill chunk explicitly
        # re-arms it at its own model-call boundary.
        prefill_text_positions = self._qwen4_text_prefill_positions
        step_text_positions = self._qwen4_step_text_positions
        self._qwen4_text_prefill_positions = False
        self._set_language_prompt_ids(cache)
        # Layer captures (block drafter prefill seeds) also need the full
        # output object rather than bare logits.
        return_hidden = bool(kwargs.get("return_hidden", False)) or bool(
            kwargs.get("capture_layer_ids")
        )
        native_prompt_capture = (
            getattr(self, "_omlx_native_mtp_full_prompt", False) and not return_hidden
        )
        if native_prompt_capture:
            kwargs["return_hidden"] = True
        minicpm_captures = None
        minicpm_final_hidden = bool(kwargs.get("return_hidden", False))
        if self.model_type == "minicpmv4_7" and return_hidden:
            minicpm_captures = list(kwargs.get("capture_layer_ids") or [])
            native_captures = set(minicpm_captures)
            if minicpm_final_hidden:
                native_captures.add(len(self.layers) - 1)
            kwargs["capture_layer_ids"] = sorted(native_captures)
            # Native return_hidden appends normalized hidden; oMLX's MTP head
            # consumes the final layer's pre-norm capture instead.
            kwargs["return_hidden"] = False
        if skip_lm_head and self.model_type in _SKIP_LOGITS_MODEL_TYPES:
            kwargs["skip_logits"] = True
        inputs_embeds = kwargs.pop("inputs_embeds", None)
        vlm_extra = kwargs.pop("vlm_extra_kwargs", None) or {}
        vlm_extra.pop("_captured_rope_deltas", None)
        vlm_extra.pop("_omlx_pruned_video", None)
        if (
            self.model_type == "minicpmv4_7"
            and inputs_embeds is None
            and self._pending_embeds is None
            and cache is not None
            and "rope_deltas" not in kwargs
        ):
            deltas = self._batch_rope_deltas_for_size(input_ids.shape[0])
            if deltas is not None:
                kwargs["rope_deltas"] = deltas.reshape(-1, 1)

        if inputs_embeds is not None:
            result = self._language_model(
                input_ids,
                inputs_embeds=inputs_embeds,
                cache=cache,
                **vlm_extra,
                **kwargs,
            )
        elif self._pending_embeds is not None:
            result = self._forward_with_embeddings(input_ids, cache, **kwargs)
        else:
            if (
                self._uses_mrope
                and self._batch_rope_deltas is not None
                and cache is not None
            ):
                offsets = None
                for c in cache:
                    c = self._offset_owner(c)
                    if hasattr(c, "offset"):
                        offsets = c.offset
                        break
                batch_size, seq_len = input_ids.shape
                deltas = self._batch_rope_deltas_for_size(batch_size)
                # The step proof engages only above the context threshold; a
                # scalar offset is the batch-one case the proof is bound to.
                qwen4_text_prefill_positions = prefill_text_positions or (
                    step_text_positions
                    and self.model_type == "qwen4_exp"
                    and isinstance(offsets, (int, float))
                    and offsets >= _step_text_positions_min_context()
                )
                base_offsets = None
                if isinstance(offsets, mx.array):
                    if offsets.ndim == 0:
                        base_offsets = mx.broadcast_to(offsets, (batch_size,))
                    elif offsets.size >= batch_size:
                        base_offsets = offsets[:batch_size]
                elif isinstance(offsets, (int, float)):
                    base_offsets = mx.broadcast_to(mx.array(offsets), (batch_size,))

                if base_offsets is not None and deltas is not None:
                    positions = base_offsets + deltas.astype(base_offsets.dtype)
                    position_ids = self._position_ids_from_starts(
                        positions,
                        batch_size,
                        seq_len,
                        qwen4_text_prefill_positions=(qwen4_text_prefill_positions),
                    )
                    result = self._language_model(
                        input_ids, cache=cache, position_ids=position_ids, **kwargs
                    )
                else:
                    if hasattr(self._vlm_model, "_set_position_state"):
                        self._vlm_model._set_position_state(input_ids)
                    result = self._language_model(input_ids, cache=cache, **kwargs)
            elif self._uses_mrope and cache is not None:
                offsets = None
                for c in cache:
                    c = self._offset_owner(c)
                    if (
                        hasattr(c, "offset")
                        and isinstance(c.offset, mx.array)
                        and c.offset.ndim > 0
                    ):
                        offsets = c.offset
                        break
                if offsets is not None:
                    batch_size, seq_len = input_ids.shape
                    position_ids = self._position_ids_from_starts(
                        offsets,
                        batch_size,
                        seq_len,
                        qwen4_text_prefill_positions=prefill_text_positions,
                    )
                    result = self._language_model(
                        input_ids, cache=cache, position_ids=position_ids, **kwargs
                    )
                else:
                    # Models that reuse another architecture's LanguageModel
                    # (MiniCPM-o/V on qwen3_vl) cannot run get_rope_index()
                    # against their own VisionConfig; without position state
                    # a text-only prefill with scalar cache offsets crashes
                    # on spatial_merge_size (#241, #2387).
                    if hasattr(self._vlm_model, "_set_position_state"):
                        self._vlm_model._set_position_state(input_ids)
                    result = self._language_model(input_ids, cache=cache, **kwargs)
            else:
                if hasattr(self._vlm_model, "_set_position_state"):
                    self._vlm_model._set_position_state(input_ids)
                result = self._language_model(input_ids, cache=cache, **kwargs)

        if (
            self.model_type == "minicpmv4_7"
            and getattr(result, "gdn_states", None) is not None
        ):
            self._minicpm_speculative_transactions.append(result.gdn_states)
        if minicpm_captures is not None:
            try:
                by_layer = dict(
                    zip(kwargs["capture_layer_ids"], result.hidden_states, strict=True)
                )
                result.hidden_states = [by_layer[layer] for layer in minicpm_captures]
                if minicpm_final_hidden:
                    result.hidden_states.append(by_layer[len(self.layers) - 1])
            except BaseException:
                from mlx_vlm.speculative.cache_state import abort_speculative_round

                abort_speculative_round(result.gdn_states)
                raise
        if native_prompt_capture:
            from ..patches.mlx_lm_mtp import prompt_priming

            prompt_priming.maybe_capture(
                self, input_ids, result.hidden_states[-1], cache
            )
        if return_hidden and hasattr(result, "logits"):
            return result
        if hasattr(result, "logits"):
            return result.logits
        return result

    def _forward_with_embeddings(
        self,
        input_ids: mx.array,
        cache: list[Any] | None = None,
        **kwargs,
    ) -> Any:
        """Forward pass with pre-computed vision embeddings (prefill phase)."""
        chunk_len = input_ids.shape[1]
        total_len = self._pending_embeds.shape[1]

        end_offset = min(self._embed_offset + chunk_len, total_len)
        chunk_embeds = self._pending_embeds[:, self._embed_offset : end_offset, :]

        result = self._language_model(
            input_ids,
            inputs_embeds=chunk_embeds,
            cache=cache,
            **self._pending_kwargs,
            **kwargs,
        )

        self._embed_offset = end_offset

        if self._embed_offset >= total_len - 1:
            self.clear_pending_embeddings()

        return result

    def get_input_embeddings(
        self, input_ids: mx.array, pixel_values: mx.array | None = None, **kwargs
    ) -> Any:
        """
        Compute vision+text merged embeddings.

        Delegates to the VLM model's get_input_embeddings(), which runs
        the vision encoder and merges image features with text embeddings.

        Args:
            input_ids: Token IDs with image placeholders
            pixel_values: Preprocessed image tensors
            **kwargs: Model-specific kwargs (e.g., image_grid_thw)

        Returns:
            InputEmbeddingsFeatures with inputs_embeds and optional extra data
        """
        return self._vlm_model.get_input_embeddings(input_ids, pixel_values, **kwargs)
