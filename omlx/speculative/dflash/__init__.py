# SPDX-License-Identifier: Apache-2.0
"""DFlash block drafter for the batched Lightning MTP verify path.

The drafter replaces the embedded MTP head as the draft source inside
``omlx.patches.mlx_lm_mtp``: the shared verify forward, acceptance, cache
rollback and emission stay the same, and this module only turns captured
target hidden states into the next draft block for every row.

The draft model is loaded by mlx-vlm: DFlash2, DFlash v1, Laguna or the Muse
Glimmer assistant. Its ``draft_block`` takes the target hidden states of the
tokens committed since the previous call and appends them to a per-row
sliding-window context cache, so each row keeps its own cache here and the
verify path feeds it the accepted positions after every cycle. The forward
here mirrors those classes, including their projection, gating and mask
differences.
"""

from __future__ import annotations

import gc
import inspect
import json
import logging
from collections.abc import Iterable, Iterator
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map
from mlx_vlm.speculative.drafters import load_drafter
from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel
from mlx_vlm.utils import get_model_path

from ...custom_kernels.nax import is_nax_available
from ...model_settings import MAX_LIGHTNING_MTP_DRAFT_TOKENS
from ...patches import qwen35_packed_linear, qwen35_verify_qmm
from ...patches.mlx_lm_mtp.drafter_target import decoder_passes
from .drafter import DFlashDrafter
from .variants import apply_partial_rope, load_mask_embedding
from .vocabulary import DraftVocabulary

logger = logging.getLogger(__name__)

_FP16_MAX = 65504.0
_CAUSAL_DFLASH2_BLOCK = 4
_READ_WIDE_BLOCK = 16
_MATRIX_TILE_ROWS = 8


_qwen4_target_depth = ContextVar("qwen4_dflash2_target_depth", default=None)
_QWEN4_TEXT_MODEL_TYPES = frozenset({"qwen4_moe_text", "qwen4_exp_text"})
_CONTEXT_COPY_MODEL_TYPES = _QWEN4_TEXT_MODEL_TYPES | {"muse_glimmer_text"}
_upstream_dflash2_from_dict = DFlash2Config.from_dict.__func__


def _dflash2_from_dict(cls, params: dict) -> DFlash2Config:
    dflash = params.get("dflash_config") or {}
    ids = dflash.get("target_layer_ids") or params.get("target_layer_ids")
    depth = _qwen4_target_depth.get()
    if depth is not None and params.get("num_target_layers") is None:
        params = {**params, "num_target_layers": depth}
    if "num_target_layers" not in params and ids:
        params = {**params, "num_target_layers": max(ids) + 1}
    if params.get("is_causal"):
        # mlx-vlm: DFlash2Config.from_dict rejects causal blocks.
        if set(params.get("layer_types") or ()) != {"sliding_attention"}:
            raise ValueError("Causal DFlash2 requires sliding attention in every layer")
        config = _upstream_dflash2_from_dict(cls, {**params, "is_causal": False})
        config.is_causal = True
        return config
    return _upstream_dflash2_from_dict(cls, params)


# mlx-vlm: DFlash2Config.from_dict lacks DFlashConfig's num_target_layers fallback.
DFlash2Config.from_dict = classmethod(_dflash2_from_dict)

_upstream_validate_target = DFlash2DraftModel.validate_target_compatibility


def _validate_dflash2_target(self, target_model: Any) -> None:
    language_model = getattr(target_model, "language_model", target_model)
    passes = decoder_passes(language_model)
    if passes > 1:
        target_model = SimpleNamespace(
            args=language_model.args,
            model=SimpleNamespace(layers=list(language_model.model.layers) * passes),
            rollback_speculative_cache=language_model.rollback_speculative_cache,
        )
    _upstream_validate_target(self, target_model)


# mlx-vlm: validate_dflash_target counts stored layers, not looped passes over them.
DFlash2DraftModel.validate_target_compatibility = _validate_dflash2_target


def resolve_block_size(
    model: nn.Module, requested: int | None, max_rows: int | None = None
) -> int:
    """Clamp the block (anchor + proposals) to what Lightning MTP verifies.

    ``max_rows`` is the target's own verify limit, when it has one. A causal
    DFlash2 checkpoint defaults to a 4-token block, since its verifies past
    three drafts do not pay back their cost.
    """
    trained = int(getattr(model.config, "block_size", 0) or 0)
    default = trained
    if trained and getattr(model.config, "is_causal", False) and hasattr(
        model, "candidate_selector"
    ):
        default = min(trained, _CAUSAL_DFLASH2_BLOCK)
    elif not is_nax_available():
        default = min(trained, _MATRIX_TILE_ROWS)
    block = int(requested or default or 0)
    if block <= 1:
        raise ValueError("DFlash block size must cover the anchor and one proposal")
    limit = MAX_LIGHTNING_MTP_DRAFT_TOKENS + 1
    if max_rows:
        limit = min(limit, int(max_rows))
    if trained and block > trained:
        block = trained
    return min(block, limit)


def reports_confidence(model: nn.Module) -> bool:
    """Whether the drafter's selection reports how sure it is of each position.

    That is the fused candidate selection of a DFlash2 checkpoint.
    """
    selector = getattr(model, "candidate_selector", None)
    return (
        getattr(model, "markov_head", None) is None
        and getattr(selector, "top_k", None) == 16
    )


def resolve_verify_mode(mode: str | None) -> bool:
    """Whether ``dflash_verify_mode`` lets the verified part of a block adapt."""
    if mode in (None, "adaptive"):
        return True
    if mode in ("dflash", "off"):
        return False
    raise ValueError(f"unknown dflash_verify_mode {mode!r}")


def context_bytes_per_row(config: dict, window: int | None = None) -> int:
    """Bytes one request's drafter context can hold, from the draft config.

    A row keeps its K/V ring and the projected history for the window, and
    while it decodes without drafting it queues up to a window of raw layer
    captures. bf16 throughout.
    """
    # A draft bundled with a VLM checkpoint (MiniMax DSpark) nests its config.
    config = config.get("text_config") or config
    hidden = int(config["hidden_size"])
    heads = int(config.get("num_attention_heads") or 1)
    head_dim = int(config.get("head_dim") or hidden // heads)
    kv_heads = int(config.get("num_key_value_heads") or heads)
    dflash_config = config.get("dflash_config") or {}
    captures = len(
        dflash_config.get("target_layer_ids") or config.get("target_layer_ids") or ()
    )
    window = int(
        window
        or dflash_config.get("draft_window_size")
        or config.get("draft_window_size")
        or config.get("sliding_window")
        or 2048
    )
    layers = int(config["num_hidden_layers"])
    per_token = 2 * (layers * 2 * kv_heads * head_dim + hidden + captures * hidden)
    return window * per_token


def quantize_drafter(model: nn.Module, *, bits: int, group_size: int) -> int:
    """Affine-quantize the drafter's linear layers; returns the layer count.

    Weights that are still lazy are read and quantized one module at a time,
    so the unquantized drafter is never resident as a whole.
    """
    quantized = 0

    def predicate(path: str, module: nn.Module) -> bool:
        nonlocal quantized
        if not isinstance(module, nn.Linear):
            return False
        if module.weight.shape[-1] % group_size:
            return False
        quantized += 1
        return True

    nn.quantize(model, group_size=group_size, bits=bits, class_predicate=predicate)
    for _, module in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module):
        mx.eval(module.parameters())
    return quantized


def _target_float_dtype(target_model: Any):
    """Float dtype of the target's token embedding (its scales when quantized)."""
    language_model = getattr(target_model, "language_model", target_model)
    inner = getattr(language_model, "model", language_model)
    embed = getattr(inner, "embed_tokens", None) or getattr(inner, "embed", None)
    for name in ("scales", "weight"):
        value = getattr(embed, name, None)
        if isinstance(value, mx.array) and mx.issubdtype(value.dtype, mx.floating):
            return value.dtype
    return None


def _fits_fp16(arrays: Iterable[mx.array]) -> bool:
    return all(
        bool(mx.abs(p).max().astype(mx.float32) <= _FP16_MAX)
        for p in arrays
        if p.dtype == mx.bfloat16
    )


def _stream_checkpoint(path: Path) -> Iterator[mx.array]:
    for file in sorted(path.glob("*.safetensors")):
        weights = mx.load(str(file))
        while weights:
            yield weights.popitem()[1]


def match_target_dtype(
    model: nn.Module, target_model: Any, *, checkpoint: Path | None = None
) -> int:
    """Cast a bf16 drafter's floating parameters to an fp16 target's dtype.

    The drafter's activations follow its own parameters (quantization scales
    included), so a bf16 checkpoint next to an fp16 target computes in bf16.
    An M1 GPU (applegpu_g13) has no bf16 ALUs and runs that at about half the
    fp16 rate, and the drafter then reads the target's fp16 hidden states in a
    narrower mantissa than the target produced them. Parameters that do not
    fit fp16 leave the drafter unchanged. Returns the number of cast arrays.

    Checking the range reads every parameter. With ``checkpoint`` the values are
    streamed from its files instead, so a lazily loaded ``model`` stays lazy.
    """
    target_dtype = _target_float_dtype(target_model)
    if target_dtype is None or target_dtype != mx.float16:
        return 0
    params = [
        p for _, p in tree_flatten(model.parameters()) if p.dtype == mx.bfloat16
    ]
    if not params:
        return 0
    if not _fits_fp16(_stream_checkpoint(checkpoint) if checkpoint else params):
        logger.warning(
            "DFlash drafter kept in bf16: a parameter exceeds the fp16 range"
        )
        return 0
    model.update(
        tree_map(
            lambda p: p.astype(mx.float16)
            if isinstance(p, mx.array) and p.dtype == mx.bfloat16
            else p,
            model.parameters(),
        )
    )
    return len(params)


def _is_inkling2_target(target_model: Any) -> bool:
    language_model = getattr(target_model, "language_model", target_model)
    inner = getattr(language_model, "model", language_model)
    return hasattr(inner, "num_visits") and hasattr(inner, "embed_norm")


def _load_inkling2_dflash2(
    local: Path, config: dict, target_model: Any
) -> tuple[nn.Module, int | None]:
    language_model = getattr(target_model, "language_model", target_model)
    text = language_model.model
    text_cfg = text.args
    num_visits = int(text.num_visits)
    dflash_cfg = config.get("dflash_config") or {}
    target_layer_ids = [int(i) for i in (dflash_cfg.get("target_layer_ids") or ())]
    if not target_layer_ids or any(i < 0 or i > num_visits for i in target_layer_ids):
        raise ValueError(
            f"Inkling 2 DFlash2 target_layer_ids {target_layer_ids} exceed "
            f"num_visits={num_visits}"
        )
    # mlx-vlm: DFlash2Config rejects target_layer_ids >= num_target_layers.
    max_id = max(target_layer_ids)
    norm_cfg = dict(config)
    if int(norm_cfg.get("num_target_layers") or 0) <= max_id:
        norm_cfg["num_target_layers"] = max_id + 1
    draft_cfg = DFlash2Config.from_dict(norm_cfg)
    if draft_cfg.hidden_size != int(text_cfg.hidden_size):
        raise ValueError(
            f"DFlash2 target hidden-size mismatch: "
            f"draft={draft_cfg.hidden_size}, target={text_cfg.hidden_size}."
        )
    if draft_cfg.vocab_size != int(text_cfg.vocab_size):
        raise ValueError(
            f"DFlash2 target vocabulary mismatch: "
            f"draft={draft_cfg.vocab_size}, target={text_cfg.vocab_size}."
        )
    model = DFlash2DraftModel(draft_cfg)
    shards = sorted(local.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files in {local}")
    raw: dict[str, mx.array] = {}
    for shard in shards:
        raw.update(mx.load(str(shard)))
    model.load_weights(list(model.sanitize(raw).items()), strict=True)
    model.embed_tokens = lambda tokens: text.embed_norm(text.embed(tokens))
    unpadded = text_cfg.unpadded_vocab_size
    valid_vocab = (
        int(unpadded)
        if unpadded is not None and 0 < int(unpadded) < draft_cfg.vocab_size
        else None
    )
    return model, valid_vocab


def load_dflash_drafter(
    path: str,
    target_model: Any,
    *,
    tokenizer: Any = None,
    block_size: int | None = None,
    quant_enabled: bool = False,
    quant_bits: int = 4,
    quant_group_size: int = 64,
    verify_mode: str | None = None,
    draft_vocab_limit: int | None = None,
    window_size: int | None = None,
) -> DFlashDrafter:
    """Load a DFlash checkpoint through mlx-vlm and bind it to ``target_model``.

    ``target_model`` is the mlx-vlm model whose ``language_model`` owns the
    embeddings and lm_head the drafter borrows. ``window_size`` overrides the
    checkpoint's context window.
    """
    adaptive = resolve_verify_mode(verify_mode)
    inkling2_target = False
    local = None
    config: dict[str, Any] | None = None
    if _is_inkling2_target(target_model):
        local = get_model_path(path)
        config = json.loads((local / "config.json").read_text())
        if "DFlash2DraftModel" in (config.get("architectures") or []):
            inkling2_target = True
    valid_vocab_size = None
    if inkling2_target:
        assert local is not None and config is not None
        model, valid_vocab_size = _load_inkling2_dflash2(local, config, target_model)
    else:
        language_model = getattr(target_model, "language_model", target_model)
        depth = (
            len(language_model.model.layers)
            if getattr(language_model, "model_type", None) in _QWEN4_TEXT_MODEL_TYPES
            else None
        )
        token = _qwen4_target_depth.set(depth)
        try:
            model, kind = load_drafter(path, kind="dflash", lazy=True)
        finally:
            _qwen4_target_depth.reset(token)
        # mlx-vlm: a caught ImportError keeps the loaded weights in a reference cycle
        gc.collect()
        if kind != "dflash":
            raise ValueError(
                f"{path} resolved to drafter kind {kind!r}, expected 'dflash'"
            )
    if getattr(model, "d2t", None) is not None:
        raise ValueError(f"{path} drafts in a reduced vocabulary, which is not supported")
    if local is None:
        local = get_model_path(path)
    if config is None:
        config = json.loads((local / "config.json").read_text())
    dflash_cfg = config.get("dflash_config") or {}
    is_prequantized = bool(
        getattr(model.config, "quantization", None) or config.get("quantization")
    )
    quantize = quant_enabled and not is_prequantized
    cast = match_target_dtype(
        model, target_model, checkpoint=local if quantize else None
    )
    if cast:
        logger.info("DFlash drafter cast to fp16 to match the target: %d arrays", cast)
    if quantize:
        count = quantize_drafter(model, bits=quant_bits, group_size=quant_group_size)
        logger.info(
            "DFlash drafter quantized: %d linear layers at %d bits (group %d)",
            count,
            quant_bits,
            quant_group_size,
        )
    apply_partial_rope(model, config)
    mask_path = local / "mask_embedding.safetensors"
    if not mask_path.is_file():
        mask_path = local / "mask_embedding.pt"
    mask_embedding = (
        load_mask_embedding(mask_path, int(config["hidden_size"]))
        if mask_path.is_file()
        else None
    )
    if not inkling2_target:
        if (
            tokenizer is not None
            and "tokenizer" in inspect.signature(model.bind).parameters
        ):
            model.bind(target_model, tokenizer=tokenizer)
        else:
            model.bind(target_model)
    language_model = getattr(target_model, "language_model", target_model)
    if inkling2_target:
        model.lm_head = language_model.lm_head
    max_rows = getattr(language_model, "_omlx_mtp_max_verify_rows", None)
    block = resolve_block_size(model, block_size, max_rows)
    sizes_verify = adaptive and block_size is None and reports_confidence(model)
    sized_block = None
    if sizes_verify and getattr(model.config, "is_causal", False):
        sized_block = resolve_block_size(model, model.config.block_size, max_rows)
    elif sizes_verify:
        sized_block = min(_READ_WIDE_BLOCK, int(max_rows or _READ_WIDE_BLOCK))
    mx.eval(model.parameters())
    if qwen35_packed_linear.enabled(target_model):
        packed = qwen35_packed_linear.pack_drafter(model)
        logger.info("DFlash drafter packed 4-bit projections: %d layers", packed)
    qwen35_verify_qmm.choose_routes(target_model, model)
    softcap_mode = dflash_cfg.get("selector_softcap_mode", "before_correction")
    if softcap_mode not in ("before_correction", "after_correction"):
        raise ValueError(f"Unknown selector_softcap_mode {softcap_mode!r}")
    post_softcap = (
        getattr(model.config, "final_logit_softcapping", None)
        if softcap_mode == "after_correction"
        else None
    )
    vocabulary = None
    if tokenizer is not None and hasattr(model, "candidate_selector"):
        vocabulary = DraftVocabulary.build(
            getattr(model, "lm_head", None), tokenizer, valid_vocab_size
        )
    drafter = DFlashDrafter(
        model,
        block_size=block,
        sized_block=sized_block,
        sizes_verify=sizes_verify,
        source_path=path,
        adaptive=adaptive,
        window_size=window_size,
        value_scale=dflash_cfg.get("attention_value_scale"),
        mask_embedding=mask_embedding,
        post_softcap=post_softcap,
        valid_vocab_size=valid_vocab_size,
        vocabulary=vocabulary,
    )
    if getattr(language_model, "model_type", None) in _CONTEXT_COPY_MODEL_TYPES:
        drafter.context_copy = True
        drafter.wide_after_one_window = True
    logger.info(
        "DFlash drafter loaded: path=%s kind=%s block=%d adaptive=%s target_layers=%s",
        path,
        drafter.kind,
        block,
        drafter.adaptive,
        drafter.target_layer_ids,
    )
    head = getattr(model, "lm_head", None)
    if (
        draft_vocab_limit is not None
        and type(model) is DFlash2DraftModel
        and isinstance(head, nn.QuantizedLinear)
        and head.mode == "affine"
        and "bias" not in head
        and model.candidate_selector.top_k <= draft_vocab_limit < head.weight.shape[0]
        and valid_vocab_size is None
        and tokenizer is not None
    ):
        drafter.draft_vocab_limit = draft_vocab_limit
        tok = getattr(tokenizer, "tokenizer", tokenizer)
        special = set(getattr(tok, "all_special_ids", None) or ())
        # Some Qwen tokenizers omit chat delimiters from all_special_ids and
        # register the two reasoning tags as ordinary added tokens.
        for token_id, token in (getattr(tok, "added_tokens_decoder", None) or {}).items():
            if getattr(token, "special", False) or str(token) in ("<think>", "</think>"):
                special.add(token_id)
        drafter.draft_special_ids = frozenset(special)
        logger.info("DFlash2 greedy draft vocabulary limit: %d", draft_vocab_limit)
    return drafter


def attach_drafter(language_model: Any, drafter: DFlashDrafter) -> None:
    """Expose the drafter to Lightning MTP through the language model markers."""
    language_model._omlx_drafter = drafter
    language_model._omlx_mtp_decode_enabled = True
    language_model._omlx_mtp_multi_request = not getattr(
        language_model, "_omlx_drafter_single_row", False
    )
    language_model._omlx_mtp_batch_rollback = True
    language_model._omlx_mtp_chain = True
    language_model._omlx_mtp_depth = drafter.depth
    language_model._omlx_mtp_head_clone = False


def detach_drafter(language_model: Any) -> DFlashDrafter | None:
    drafter = getattr(language_model, "_omlx_drafter", None)
    if drafter is None:
        return None
    drafter.clear()
    language_model._omlx_drafter = None
    language_model._omlx_mtp_decode_enabled = False
    drafter.model.embed_tokens = drafter.model.lm_head = None
    drafter.model.argmax_from_hidden = None
    drafter.vocabulary = None
    return drafter


__all__ = [
    "DFlashDrafter",
    "attach_drafter",
    "context_bytes_per_row",
    "detach_drafter",
    "load_dflash_drafter",
    "quantize_drafter",
    "resolve_block_size",
    "resolve_verify_mode",
]
