# SPDX-License-Identifier: Apache-2.0
"""Tree-structured speculative verification context, masks, and KV compaction."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import logging
import threading
from typing import Any

import mlx.core as mx

try:
    from mlx_vlm.models.qwen3_5 import language as _q35_lang
    from mlx_vlm.models.qwen3_5.speculative_verifier import (
        Qwen3_5BatchInvariantForward as _Q35Verifier,
    )
    from mlx_vlm.speculative.cache_state import iter_leaf_caches as _iter_leaf_caches
except ImportError:
    _q35_lang = None
    _Q35Verifier = None
    _iter_leaf_caches = None

from ..utils.hardware import get_apple_gpu_generation
from . import qwen35_gdn_verify_fused as _gdn_verify_fused
from .module_cache import cached_per_module

logger = logging.getLogger(__name__)

_LOCAL = threading.local()
_PATCHED = False
TREE_VERIFY_SIZE: int | None = None


_TREE_VERIFY_MODEL_TYPES = frozenset({"qwen3_5", "qwen3_5_text"})


def _read_model_type(cfg) -> str | None:
    if cfg is None:
        return None
    if isinstance(cfg, dict):
        mt = cfg.get("model_type")
        if mt:
            return str(mt)
        tc = cfg.get("text_config")
        return _read_model_type(tc) if tc is not None else None
    mt = getattr(cfg, "model_type", None)
    if mt:
        return str(mt)
    tc = getattr(cfg, "text_config", None)
    return _read_model_type(tc) if tc is not None else None


def model_supports_tree_verify(model) -> bool:
    if not hasattr(model, "rollback_speculative_cache"):
        return False
    for host in (
        model,
        getattr(model, "language_model", None),
        getattr(model, "_language_model", None),
    ):
        if host is None:
            continue
        for attr in ("args", "config"):
            mt = _read_model_type(getattr(host, attr, None))
            if mt is not None:
                return mt in _TREE_VERIFY_MODEL_TYPES and cached_per_module(
                    model, "_omlx_tree_verify_gdn", _gdn_layers_support_tree
                )
    return False


def _gdn_layers_support_tree(model) -> bool:
    lm = (
        getattr(model, "language_model", None)
        or getattr(model, "_language_model", None)
        or model
    )
    inner = getattr(lm, "model", lm)
    return all(
        _gdn_supports_tree(layer.linear_attn)
        for layer in inner.layers
        if layer.is_linear
    )


def _gdn_supports_tree(gdn) -> bool:
    return (
        isinstance(gdn, _q35_lang.Qwen3_5GatedDeltaNet)
        and gdn.conv_kernel_size == 4
        and _gdn_verify_fused.fused_layer_eligible(gdn, gdn.conv1d.weight.dtype)
    )


def kv_caches_support_tree_verify(caches: list[Any]) -> bool:
    return all(
        isinstance(_kv_storage(cache)[0], mx.array)
        for cache in _iter_leaf_caches(caches)
        if hasattr(cache, "keys")
    )


def select_tree_size(batch_size: int) -> int:
    if TREE_VERIFY_SIZE is not None:
        return int(TREE_VERIFY_SIZE)
    if get_apple_gpu_generation() < 17:
        return 0
    if batch_size == 1:
        return 16
    if batch_size == 2:
        return 8
    return 0


@dataclass
class TreeVerifyContext:
    parents: mx.array
    depths: mx.array
    ancestors: mx.array
    tree_size: int


def get_active_tree() -> TreeVerifyContext | None:
    return getattr(_LOCAL, "tree", None)


@contextmanager
def tree_verify_context(parents: mx.array, depths: mx.array, ancestors: mx.array):
    prev = getattr(_LOCAL, "tree", None)
    _LOCAL.tree = TreeVerifyContext(
        parents=parents,
        depths=depths,
        ancestors=ancestors,
        tree_size=int(parents.shape[-1]),
    )
    try:
        yield _LOCAL.tree
    finally:
        _LOCAL.tree = prev


def build_tree_attention_mask(cache: object, tree: TreeVerifyContext) -> mx.array:
    batch, tree_size = tree.ancestors.shape
    if cache is None:
        prefix_len = 0
        left_pad = None
    elif hasattr(cache, "_idx"):
        prefix_len = int(cache._idx)
        left_pad = getattr(cache, "left_padding", None)
    else:
        offset = getattr(cache, "offset", 0)
        prefix_len = (
            int(offset.max().item()) if isinstance(offset, mx.array) else int(offset)
        )
        left_pad = getattr(cache, "left_padding", None)

    bits = (mx.array(1, dtype=mx.uint32) << mx.arange(tree_size, dtype=mx.uint32))[
        None, None, :
    ]
    tree_mask = ((tree.ancestors[:, :, None] & bits) != 0)[:, None, :, :]

    if prefix_len == 0:
        return tree_mask

    if isinstance(left_pad, mx.array) and left_pad.ndim > 0 and left_pad.size >= batch:
        prefix_valid = mx.arange(prefix_len, dtype=mx.int32)[None, :] >= left_pad[
            :batch, None
        ].astype(mx.int32)
        prefix_mask = mx.broadcast_to(
            prefix_valid[:, None, None, :], (batch, 1, tree_size, prefix_len)
        )
    else:
        prefix_mask = mx.ones((batch, 1, tree_size, prefix_len), dtype=mx.bool_)

    return mx.concatenate([prefix_mask, tree_mask], axis=-1)


def tree_position_ids(model: object, cache: list[object], depths: mx.array) -> mx.array:
    lm = (
        getattr(model, "language_model", None)
        or getattr(model, "_language_model", None)
        or model
    )
    batch, tree_size = depths.shape
    inner = getattr(lm, "model", lm)
    fa_idx = getattr(inner, "fa_idx", 0)
    fa_cache = cache[fa_idx] if cache and fa_idx < len(cache) else None

    if fa_cache is None:
        delta = mx.zeros((batch, 1), dtype=mx.int32)
    else:
        offset = getattr(fa_cache, "offset", 0)
        if isinstance(offset, mx.array) and offset.ndim > 0 and offset.size >= batch:
            offsets = mx.maximum(offset[:batch], 0).astype(mx.int32)
        elif isinstance(offset, mx.array):
            offsets = mx.full((batch,), max(0, int(offset.item())), dtype=mx.int32)
        else:
            offsets = mx.full((batch,), max(0, int(offset)), dtype=mx.int32)
        rope_deltas = getattr(lm, "_rope_deltas", None)
        if isinstance(rope_deltas, mx.array):
            if rope_deltas.shape[0] >= batch:
                rd = rope_deltas[:batch].reshape(batch).astype(mx.int32)
            else:
                rd = mx.broadcast_to(rope_deltas.reshape(-1)[:1], (batch,)).astype(
                    mx.int32
                )
            delta = (offsets + rd)[:, None]
        else:
            delta = offsets[:, None]

    pos = depths.astype(mx.int32) + delta
    stored_pos = getattr(lm, "_position_ids", None)
    if isinstance(stored_pos, mx.array) and stored_pos.ndim == 3:
        pos = mx.broadcast_to(pos[None, :, :], (3, batch, tree_size))
    return pos


def compact_tree_kv_caches(
    caches: list[Any], paths: list[list[int]], tree_size: int
) -> None:
    if not paths or _iter_leaf_caches is None:
        return
    if all(path == list(range(len(path))) for path in paths):
        return

    staged: list[tuple[mx.array, mx.array, slice, int, int, mx.array, mx.array]] = []
    for cache in _iter_leaf_caches(caches):
        if getattr(cache, "is_speculating", False):
            continue
        keys, values = _kv_storage(cache)
        if not isinstance(keys, mx.array) or not isinstance(values, mx.array):
            continue
        if hasattr(cache, "_idx"):
            base = int(cache._idx) - tree_size
            if base < 0:
                continue
            for b, path in enumerate(paths):
                keep = len(path)
                first_diff = next((i for i, p in enumerate(path) if p != i), keep)
                if first_diff >= keep:
                    continue
                gather = mx.array(
                    [base + p for p in path[first_diff:]], dtype=mx.int32
                )
                staged.append(
                    (
                        keys,
                        values,
                        slice(b, b + 1),
                        base + first_diff,
                        base + keep,
                        keys[b : b + 1, :, gather, :],
                        values[b : b + 1, :, gather, :],
                    )
                )
        else:
            offset = getattr(cache, "offset", None)
            if not isinstance(offset, int):
                continue
            base = offset - tree_size
            if base < 0:
                continue
            path = paths[0]
            keep = len(path)
            first_diff = next((i for i, p in enumerate(path) if p != i), keep)
            if first_diff >= keep:
                continue
            gather = mx.array([base + p for p in path[first_diff:]], dtype=mx.int32)
            staged.append(
                (
                    keys,
                    values,
                    slice(None),
                    base + first_diff,
                    base + keep,
                    keys[:, :, gather, :],
                    values[:, :, gather, :],
                )
            )

    if not staged:
        return
    mx.eval(*[item[5] for item in staged], *[item[6] for item in staged])
    for keys, values, rows, start, end, gk, gv in staged:
        keys[rows, :, start:end, :] = gk
        values[rows, :, start:end, :] = gv


def _kv_storage(cache) -> tuple[Any, Any]:
    if getattr(type(cache), "_omlx_capacity_managed", False):
        return cache._keys, cache._values
    return getattr(cache, "keys", None), getattr(cache, "values", None)


def apply_qwen35_tree_verify_patch() -> bool:
    global _PATCHED
    if _PATCHED or _q35_lang is None or _Q35Verifier is None:
        return _PATCHED

    orig_mask = getattr(_q35_lang, "_create_qwen3_5_attention_mask", None)
    if orig_mask is None:
        return False

    def patched_attention_mask(h, cache=None):
        tree = get_active_tree()
        if tree is not None and h.shape[1] == tree.tree_size:
            return build_tree_attention_mask(cache, tree)
        return orig_mask(h, cache)

    orig_model = _Q35Verifier._model

    def patched_model(
        self,
        model,
        inputs,
        cache,
        inputs_embeds,
        position_ids,
        capture_layer_ids,
        hidden_sink,
    ):
        tree = get_active_tree()
        if tree is not None and inputs.shape[1] == tree.tree_size:
            if position_ids is not None:
                base = position_ids[..., :1]
                depths = tree.depths.astype(position_ids.dtype)
                if position_ids.ndim == 3:
                    depths = depths[None, :, :]
                position_ids = base + depths
            else:
                position_ids = tree_position_ids(model, cache, tree.depths)
        return orig_model(
            self,
            model,
            inputs,
            cache,
            inputs_embeds,
            position_ids,
            capture_layer_ids,
            hidden_sink,
        )

    _q35_lang._create_qwen3_5_attention_mask = patched_attention_mask
    _Q35Verifier._model = patched_model
    _PATCHED = True
    logger.info("Qwen3.5/3.6 tree verify attention mask and RoPE patch applied")
    return True
