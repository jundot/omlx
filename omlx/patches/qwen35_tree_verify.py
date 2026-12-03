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

try:
    from mlx_lm.models import qwen3_5 as _lm_q35
    from mlx_lm.models.base import (
        scaled_dot_product_attention as _lm_sdpa,
    )
except ImportError:
    _lm_q35 = None
    _lm_sdpa = None

from ..utils.hardware import get_apple_gpu_generation
from . import qwen35_gdn_verify_fused as _gdn_verify_fused
from . import qwen35_verify_sdpa_split as _sdpa_split

logger = logging.getLogger(__name__)

_LOCAL = threading.local()
_PATCHED = False
_LM_PATCHED = False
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
    if model is None:
        return False
    if not (
        hasattr(model, "rollback_speculative_cache")
        or hasattr(model, "mtp_partial_rollback")
    ):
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
                return mt in _TREE_VERIFY_MODEL_TYPES
    return False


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

    staged: list[tuple[object, int | None, int, int, mx.array, mx.array]] = []
    for cache in _iter_leaf_caches(caches):
        if getattr(cache, "is_speculating", False):
            continue
        keys = getattr(cache, "keys", None)
        values = getattr(cache, "values", None)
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
                        cache,
                        b,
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
                    cache,
                    None,
                    base + first_diff,
                    base + keep,
                    keys[:, :, gather, :],
                    values[:, :, gather, :],
                )
            )

    if not staged:
        return
    keys = values = None
    mx.eval(*[item[4] for item in staged], *[item[5] for item in staged])
    for cache, b, start, end, gk, gv in staged:
        if b is None:
            cache.keys[:, :, start:end, :] = gk
            cache.values[:, :, start:end, :] = gv
        else:
            cache.keys[b : b + 1, :, start:end, :] = gk
            cache.values[b : b + 1, :, start:end, :] = gv


def remap_tree_mlx_lm_stash(caches: list[Any], path: list[int]) -> None:
    if not path or path == list(range(len(path))):
        return
    idx = mx.array(path, dtype=mx.int32)
    for c in caches:
        stash = getattr(c, "_mtp_draft_stash", None)
        if stash is not None:
            qkv_s, a_s, b_s = stash
            c._mtp_draft_stash = (qkv_s[:, idx], a_s[:, idx], b_s[:, idx])
        kvab = getattr(c, "_mtp_tree_kvab", None)
        if kvab is not None:
            c._mtp_tree_kvab = tuple(t[:, idx] for t in kvab)


def commit_mlx_lm_batch_tree(
    model: object,
    caches: list[object],
    paths: list[list[int]],
    tree_size: int,
) -> bool:
    lm = (
        getattr(model, "language_model", None)
        or getattr(model, "_language_model", None)
        or model
    )
    inner = getattr(lm, "model", lm)
    layers = getattr(inner, "layers", None)
    if layers is None or len(caches) != len(layers):
        return False
    batch = len(paths)
    keep_list = [len(p) for p in paths]
    max_keep = max(keep_list)
    padded = [p + [p[-1]] * (max_keep - len(p)) for p in paths]
    idx_2d = mx.array(padded, dtype=mx.int32)
    keep_arr = mx.array(keep_list, dtype=mx.int32)
    trim_n = tree_size - max_keep

    for layer, c in zip(layers, caches):
        if getattr(layer, "is_linear", False):
            if (
                getattr(c, "rollback_state", None) is None
                or getattr(c, "_mtp_draft_stash", None) is None
                or getattr(c, "_mtp_tree_kvab", None) is None
            ):
                return False
        else:
            if not (hasattr(c, "is_trimmable") and c.is_trimmable()):
                return False

    compact_tree_kv_caches(caches, paths, tree_size)
    for layer, c in zip(layers, caches):
        if getattr(layer, "is_linear", False):
            conv_0, ssm_0 = c.rollback_state
            qkv_s, _, _ = c._mtp_draft_stash
            tree_kvab = c._mtp_tree_kvab
            qkv_p = mx.take_along_axis(qkv_s, idx_2d[:, :, None], axis=1)
            width = layer.linear_attn.conv_kernel_size - 1
            conv_src = mx.concatenate([conv_0, qkv_p], axis=1)
            positions = keep_arr[:, None] + mx.arange(width, dtype=mx.int32)[None, :]
            conv_m = mx.take_along_axis(conv_src, positions[:, :, None], axis=1)
            rows_p = tuple(
                mx.take_along_axis(
                    t,
                    idx_2d.reshape(batch, max_keep, *([1] * (t.ndim - 2))),
                    axis=1,
                )
                for t in tree_kvab
            )
            ssm_m = _gdn_verify_fused.replay_state(
                layer.linear_attn, ssm_0, rows_p, keep_arr
            )
            c[0] = conv_m
            c[1] = ssm_m
            c._omlx_gdn_pending = (ssm_m, ssm_0, rows_p, keep_arr)
            c.rollback_state = None
            c._mtp_draft_stash = None
            c._mtp_tree_kvab = None
        else:
            if trim_n > 0:
                c.trim(trim_n)
    return True


def apply_mlx_lm_qwen35_tree_verify_patch() -> bool:
    global _LM_PATCHED
    if _LM_PATCHED or _lm_q35 is None or _lm_sdpa is None:
        return _LM_PATCHED

    attn_cls = _lm_q35.Attention
    orig_attn_call = attn_cls.__call__

    def patched_attn_call(self, x, mask=None, cache=None):
        tree = get_active_tree()
        if tree is None or x.shape[1] != tree.tree_size:
            return orig_attn_call(self, x, mask=mask, cache=cache)
        batch, length, _ = x.shape
        q_proj_output = self.q_proj(x)
        queries, gate = mx.split(
            q_proj_output.reshape(batch, length, self.num_attention_heads, -1),
            2,
            axis=-1,
        )
        gate = gate.reshape(batch, length, -1)
        keys, values = self.k_proj(x), self.v_proj(x)
        queries = self.q_norm(queries)
        keys = self.k_norm(keys.reshape(batch, length, self.num_key_value_heads, -1))
        values = values.reshape(batch, length, self.num_key_value_heads, -1).transpose(
            0, 2, 1, 3
        )
        if cache is not None:
            offset = cache.offset
            if isinstance(offset, mx.array) and offset.ndim > 0:
                base = mx.maximum(offset[:batch], 0).astype(mx.int32)[:, None]
            elif isinstance(offset, mx.array):
                base = mx.full((batch, 1), max(0, int(offset.item())), dtype=mx.int32)
            else:
                base = mx.full((batch, 1), max(0, int(offset)), dtype=mx.int32)
        else:
            base = mx.zeros((batch, 1), dtype=mx.int32)
        node_pos = (base + tree.depths.astype(mx.int32)).reshape(batch * length)
        q_flat = queries.reshape(batch * length, 1, self.num_attention_heads, -1).transpose(
            0, 2, 1, 3
        )
        k_flat = keys.reshape(batch * length, 1, self.num_key_value_heads, -1).transpose(
            0, 2, 1, 3
        )
        queries = (
            self.rope(q_flat, offset=node_pos)
            .reshape(batch, length, self.num_attention_heads, -1)
            .transpose(0, 2, 1, 3)
        )
        keys = (
            self.rope(k_flat, offset=node_pos)
            .reshape(batch, length, self.num_key_value_heads, -1)
            .transpose(0, 2, 1, 3)
        )
        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)
        output = None
        if (
            batch == 1
            and not isinstance(keys, tuple)
            and self.num_attention_heads % self.num_key_value_heads == 0
        ):
            output = _sdpa_split.gqa_tree_sdpa(
                queries, keys, values, self.scale, tree.ancestors[0]
            )
        if output is not None:
            pass
        elif (
            isinstance(mask, mx.array)
            and mask.dtype == mx.bool_
            and mask.ndim == 4
            and not isinstance(keys, tuple)
            and self.num_attention_heads % self.num_key_value_heads == 0
        ):
            gqa = self.num_attention_heads // self.num_key_value_heads
            limit = 32 // gqa
            if 0 < limit < length:
                kv_len = keys.shape[-2]
                outs = []
                c0 = 0
                while c0 < length:
                    c1 = min(c0 + limit, length)
                    kv_end = kv_len - (length - c1)
                    outs.append(
                        mx.fast.scaled_dot_product_attention(
                            queries[..., c0:c1, :],
                            keys[..., :kv_end, :],
                            values[..., :kv_end, :],
                            scale=self.scale,
                            mask=mask[..., c0:c1, :kv_end],
                        )
                    )
                    c0 = c1
                output = mx.concatenate(outs, axis=-2)
            else:
                output = _lm_sdpa(
                    queries, keys, values, cache=cache, scale=self.scale, mask=mask
                )
        else:
            output = _lm_sdpa(
                queries, keys, values, cache=cache, scale=self.scale, mask=mask
            )
        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(output * mx.sigmoid(gate))

    attn_cls.__call__ = patched_attn_call
    _LM_PATCHED = True
    logger.info("mlx-lm Qwen3.5/3.6 tree verify attention RoPE patch applied")
    return True


def ensure_tree_verify_patches() -> bool:
    vlm_ok = apply_qwen35_tree_verify_patch()
    lm_ok = apply_mlx_lm_qwen35_tree_verify_patch()
    return vlm_ok or lm_ok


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
