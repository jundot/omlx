# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8 Flash-Next (qwen4_exp): split at any layer.

The residual streams cross the cut with the last layer's pending write applied
([B, L, hc_count * hidden]). A linear layer sends its conv and recurrent state
(and the PLE layer its conv window and token history) whole each chunk; a QSA
layer sends the K/V, indexer keys and positions the chunk appended. The PLE
table stays here: this Mac reads each chunk's rows and sends them, so the
helper holds no table. Masks and positions come from each side's own layers,
since the model-level forward indexes caches by absolute layer.
"""

from __future__ import annotations

import importlib
import sys
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx_vlm.utils as vlm_utils
import numpy as np

from ...patches.mlx_lm_mtp import prompt_priming
from ...patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime
from ...patches.moe_gate_up_fusion import apply_moe_gate_up_fusion
from ...patches.qwen35_fa256_attention import apply_qwen35_fa256_attention_patch
from ...patches.qwen35_gdn_chunked import apply_qwen35_gdn_prefill_patch
from ...patches.qwen35_gdn_prework import apply_qwen35_gdn_prework_patch
from ...patches.qwen35_oq_a8 import apply_qwen35_oq_a8_patch
from ...patches.qwen35_q4_mlp import (
    apply_qwen35_q4_mlp_patch,
    apply_qwen35_q4_prefill_linear_patch,
)
from ...patches.sdpa256_attention import apply_sdpa256_attention_patch
from ...utils.model_loading import (
    expand_per_layer_quant_keys,
    maybe_apply_pre_load_patches,
)
from .. import wire
from ..adapter import Arrays, Capture, HostArrays, StageAdapter, language_tensor

_WARM = object()


def _language(lm: Any) -> Any:
    """The vendored language module (loaded only after the compat patch)."""
    return sys.modules[type(lm.model).__module__]


def _layers(lm: Any) -> list:
    return lm.model.layers


def _is_qsa(item: Any) -> bool:
    return hasattr(item, "update_indexer")


def _positions(item: Any, length: int) -> mx.array:
    # Text-only prefill: positions continue from the cache offset.
    return mx.arange(item.offset, item.offset + length, dtype=mx.int32)[None]


def _run_layers(
    lm: Any, h: mx.array, tokens: mx.array, layers: list, cache: list
) -> Iterator[mx.array]:
    language = _language(lm)
    masks: dict[bool, Any] = {}
    positions = write = None
    defer = language.hc_fused.write_enabled()
    for layer, c in zip(layers, cache):
        if layer.is_linear and True not in masks:
            masks[True] = language.q35_language._create_qwen3_5_ssm_mask(h, c)
        elif not layer.is_linear and False not in masks:
            masks[False] = language._create_qwen3_5_attention_mask(h, c)
            positions = _positions(c, h.shape[1])
        h = layer(
            h,
            tokens,
            mask=masks[layer.is_linear],
            cache=c,
            position_ids=positions,
            write=write,
            defer_write=defer,
        )
        if defer:
            h, write = h[0], h[1:]
            if layer is layers[-1]:
                h = language._hc_write(h, *write)
        yield h


def _host_view(array: mx.array) -> tuple[np.ndarray, str]:
    """A zero-copy numpy view of an evaluated array and its wire dtype."""
    name = str(array.dtype).rsplit(".", 1)[-1]
    if array.dtype == mx.bfloat16:
        array = array.view(mx.uint16)
    mx.eval(array)
    return np.asarray(array), name


_SAFETENSORS_DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}


def _ple_reader(table: Any, language: Any) -> Callable[[np.ndarray], tuple]:
    """Packed rows of this Mac's PLE table by global row, without the GPU.

    Returns ``read(rows) -> (arrays, settings)``; ``settings`` is
    [bits, group_size, cast_to_scale_dtype, fp8], as the helper decodes them.
    """
    if isinstance(table, language.DiskBackedShardedEmbedding):

        def read_disk(rows: np.ndarray) -> tuple:
            plan = table._plan(rows)
            if plan is None:
                raise RuntimeError("PLE shards with mixed formats are not supported")
            _, _, _, _, families, dtypes, bits, group_size, mode = plan
            if mode == "nvfp4":
                raise RuntimeError(
                    "The prefill helper does not support nvfp4 PLE tables"
                )
            buffers = table._assemble(rows, plan)
            arrays = [
                (buffers[f], _SAFETENSORS_DTYPES.get(dtypes[f], dtypes[f].lower()))
                for f in families
            ]
            fp8 = int(str(dtypes[0]).upper().startswith("F8"))
            return arrays, [bits or 0, group_size or 0, 1, fp8]

        return read_disk
    fused = getattr(table, "fused", None)
    shards = [fused] if fused is not None else list(table.shards)
    offsets = np.asarray(
        [0, table.shard_offsets[-1]] if fused is not None else table.shard_offsets,
        dtype=np.int64,
    )
    quantized = isinstance(shards[0], nn.QuantizedEmbedding)
    families = ("weight", "scales", "biases") if quantized else ("weight",)
    views = [[_host_view(getattr(s, f)) for f in families] for s in shards]
    fp8 = int(views[0][0][1] == "uint8")
    settings = [
        shards[0].bits if quantized else 0,
        shards[0].group_size if quantized else 0,
        0,
        fp8,
    ]

    def read_resident(rows: np.ndarray) -> tuple:
        shard = np.searchsorted(offsets, rows, side="right") - 1
        local = rows - offsets[shard]
        out = [np.empty((rows.size, view.shape[1]), view.dtype) for view, _ in views[0]]
        for index in np.unique(shard):
            positions = np.flatnonzero(shard == index)
            for family, (view, _) in enumerate(views[index]):
                out[family][positions] = view[local[positions]]
        return [(o, name) for o, (_, name) in zip(out, views[0])], settings

    return read_resident


class _HostPLERows:
    """A helper's PLE table: this Mac reads each chunk's rows and sends them."""

    def __init__(self, dims: int, dtype: mx.Dtype):
        self.dims, self.dtype = dims, dtype
        self.rows: Any = None

    def put(self, inputs: HostArrays | None, layer: int) -> None:
        if inputs is None:
            self.rows = _WARM
            return
        name = f"p{layer}."
        if name + "ids" not in inputs:
            raise RuntimeError(f"No PLE rows for layer {layer}")
        data = [
            wire.from_host(*inputs[f"{name}{n}"])
            for n in range(3)
            if f"{name}{n}" in inputs
        ]
        self.rows = (
            inputs[name + "ids"][0],
            data,
            wire.from_host(*inputs[name + "ws"]),
            inputs[name + "q"][0].tolist(),
        )

    def __call__(self, indices: mx.array) -> mx.array:
        host = np.asarray(indices).astype(np.int64)
        rows, self.rows = self.rows, None
        if rows is _WARM:
            return mx.zeros((*host.shape, self.dims), self.dtype)
        if rows is None or not np.array_equal(rows[0], host):
            raise RuntimeError("PLE rows were sent for other ids")
        _, data, scale, (bits, group_size, cast, fp8) = rows
        values = data[0]
        if fp8:
            values = mx.from_fp8(values, dtype=mx.bfloat16)
        if bits:
            values = mx.dequantize(
                values,
                data[1],
                data[2],
                group_size=group_size,
                bits=bits,
                mode="affine",
            )
        if cast:
            values = values.astype(scale.dtype)
        return (values * scale).reshape(*host.shape, self.dims)


@contextmanager
def _no_ple_fuse(module: Any):
    """Keep ``Model.load_weights`` from joining PLE shards the helper lacks."""
    fuse = module.fuse_resident_ple_embeddings
    module.fuse_resident_ple_embeddings = lambda model, **kwargs: 0
    try:
        yield
    finally:
        module.fuse_resident_ple_embeddings = fuse


def _pack_raw_tail(
    out: Arrays, i: int, item: Any, rel_start: int, rel_end: int
) -> None:
    positions = item.index_position_ids[..., rel_start:rel_end]
    out[f"{i}.ik"] = mx.contiguous(item.index_keys[:, rel_start:rel_end])
    # Decoding promotes the ids to MRoPE [3, 1, n]; text planes are equal.
    out[f"{i}.ip"] = mx.contiguous(
        positions[0] if positions.ndim == 3 else positions
    )


def _cache_state(
    i: int,
    item: Any,
    since: int | None,
    *,
    ratio: int | None = None,
    contract: int = 2,
) -> Arrays:
    if not _is_qsa(item):
        return {f"{i}.{s}": v for s, v in enumerate(item.cache) if v is not None}
    start = since or 0
    keys, values = (
        (
            mx.dequantize(
                *(p[..., start : item.offset, :] for p in kv),
                group_size=item.group_size,
                bits=item.bits,
            )
            if isinstance(kv, tuple)
            else kv[..., start : item.offset, :]
        )
        for kv in (item.keys, item.values)
    )
    out: Arrays = {
        f"{i}.k": keys,
        f"{i}.v": values,
    }
    if contract == 1:
        rel_start = start - item._raw_tail_start
        rel_end = item.offset - item._raw_tail_start
        if rel_end > rel_start:
            if (
                rel_start < 0
                or item.index_keys is None
                or item.index_position_ids is None
                or rel_end > int(item.index_keys.shape[1])
            ):
                raise ValueError(
                    f"QSA layer {i} lacks raw indexer keys from {start} for contract 1"
                )
            _pack_raw_tail(out, i, item, rel_start, rel_end)
        return out
    item.materialize_pooled_indexer()
    pooled = item.pooled_index_keys
    eff_ratio = ratio or item._pooled_index_ratio or 4
    out[f"{i}.r"] = mx.array([eff_ratio], dtype=mx.int32)
    pooled_blocks = 0 if pooled is None else int(pooled.shape[1])
    if pooled is not None and pooled_blocks > 0:
        start_block = start // eff_ratio
        if start_block < pooled_blocks:
            out[f"{i}.pk"] = mx.contiguous(pooled[:, start_block:pooled_blocks])
        tail_start = pooled_blocks * eff_ratio
    else:
        tail_start = item._raw_tail_start
    rem = item.offset - tail_start
    if rem > 0 and item.index_keys is not None and item.index_position_ids is not None:
        rel_start = tail_start - item._raw_tail_start
        rel_end = item.offset - item._raw_tail_start
        if rel_start >= 0 and rel_end > rel_start:
            _pack_raw_tail(out, i, item, rel_start, rel_end)
    return out


class Qwen4ExpAdapter(StageAdapter):
    model_types = ("qwen4_exp", "qwen4_moe")
    contract = 2
    compat_contracts = (1,)
    streams_layers = True

    def layer_count(self, lm: Any) -> int:
        return len(_layers(lm))

    def resident(self, tensor: str) -> bool:
        # The PLE table stays on this Mac; vision and MTP never load.
        return (
            language_tensor(tensor)
            and ".mtp." not in tensor
            and ".ngram_embedding.shard" not in tensor
        )

    def keep_first(self, lm: Any, k: int) -> None:
        lm.model.layers = _layers(lm)[:k]
        for layer in lm.model.layers:
            if "ple" in layer:
                embedding = layer.ple.ple_embedding
                table = embedding.ngram_embedding
                embedding.ngram_embedding = _HostPLERows(
                    table.dims, table.weight_scale.dtype
                )

    @contextmanager
    def use_first(self, lm: Any, k: int):
        layers = _layers(lm)
        lm.model.layers = layers[:k]
        try:
            yield
        finally:
            lm.model.layers = layers

    def load_first(
        self, path: str, k: int, a8_min_tokens: int | None = None, stream: Any = None
    ) -> Any:
        maybe_apply_pre_load_patches(path, None, for_vlm=True)
        # Resident tables open no PLE files; keep_first drops the table.
        configure_qwen4_exp_runtime(path, "resident")
        model_module = importlib.import_module("mlx_vlm.models.qwen4_exp.qwen4_exp")
        load_config = vlm_utils.load_config

        def expanded(model_path: Any, **kwargs: Any) -> dict:
            return expand_per_layer_quant_keys(load_config(model_path, **kwargs))

        vlm_utils.load_config = expanded
        try:
            with _no_ple_fuse(model_module):
                model = vlm_utils.load_model(Path(path), lazy=True, strict=False)
        finally:
            vlm_utils.load_config = load_config
        lm = model.language_model
        self.keep_first(lm, k)
        for part in stream.attach(lm.model.layers) if stream else [lm]:
            apply_moe_gate_up_fusion(part)
        # The server's engine start installs these prefill kernels.
        apply_sdpa256_attention_patch()
        apply_qwen35_fa256_attention_patch()
        apply_qwen35_gdn_prework_patch()
        apply_qwen35_gdn_prefill_patch()
        apply_qwen35_q4_mlp_patch()
        apply_qwen35_q4_prefill_linear_patch(model)
        if a8_min_tokens is not None:
            apply_qwen35_oq_a8_patch(model, min_tokens=a8_min_tokens)
        mx.eval(lm.parameters())
        return lm

    def prefetch(
        self, lm: Any, cache: list, current: Any, following: Any, start: int = 0
    ) -> None:
        # Only an SSD-backed PLE table on this Mac reads ahead.
        if any("ple" in layer for layer in _layers(lm)[start:]):
            lm.prefetch_ple(following, current)

    def job_feed(
        self, lm: Any, cache: list | None, tokens: np.ndarray, grid: list[int], k: int
    ) -> Callable[[int], HostArrays] | None:
        layers = _layers(lm)[:k]
        index = next((i for i, layer in enumerate(layers) if "ple" in layer), None)
        if index is None:
            return None
        embedding = layers[index].ple.ple_embedding
        table = embedding.ngram_embedding
        ids = mx.array(np.asarray(tokens, dtype=np.int64).reshape(1, -1))
        history = mx.concatenate(
            [embedding._previous_context(ids, cache[index] if cache else None), ids],
            axis=-1,
        )
        # Every chunk's rows at once, on this thread; reads run on the feeder.
        rows = np.asarray(embedding._ngram_indices(history, ids.shape[1]))
        read = _ple_reader(table, _language(lm))
        scale = wire.to_host(table.weight_scale)
        starts = np.cumsum([0, *grid]).tolist()
        name = f"p{index}."

        def feed(chunk: int) -> HostArrays:
            ids_chunk = rows[:, starts[chunk] : starts[chunk + 1]]
            arrays, settings = read(ids_chunk.reshape(-1))
            out: HostArrays = {
                name + "ids": (ids_chunk, "int64"),
                name + "q": (np.array(settings, dtype=np.int64), "int64"),
                name + "ws": scale,
            }
            for n, value in enumerate(arrays):
                out[f"{name}{n}"] = value
            return out

        return feed

    def first_layers(
        self,
        lm: Any,
        cache: list,
        tokens: mx.array,
        next_tokens: int,
        inputs: HostArrays | None = None,
        capture: Capture | None = None,
    ) -> Iterator[tuple[Arrays, Arrays]]:
        h = lm.model.embed_tokens(tokens)
        h = mx.tile(h, (1, 1, lm.model.args.hc_count))
        layers = _layers(lm)
        run = _run_layers(lm, h, tokens, layers, cache)
        for i, (layer, c) in enumerate(zip(layers, cache)):
            if "ple" in layer:
                layer.ple.ple_embedding.ngram_embedding.put(inputs, i)
            before = c.offset if _is_qsa(c) else None
            ratio = None
            h = next(run)
            if _is_qsa(c) and self.contract == 2:
                indexer = layer.self_attn.indexer
                ratio = indexer.compress_ratio
                if (c.offset // ratio) > c._pooled_index_offset:
                    c.pooled_indexer_keys(
                        ratio,
                        indexer.k_layernorm,
                        indexer._apply_rope,
                        cache_tag=indexer,
                    )
            yield {"h": h}, _cache_state(
                i, c, before, ratio=ratio, contract=self.contract
            )

    def run_rest(
        self,
        prefill: Callable[..., Any],
        lm: Any,
        cache: list,
        tokens: mx.array,
        k: int,
        boundary: Arrays,
        state: Arrays,
        capture: Capture | None = None,
        **kwargs: Any,
    ) -> Any:
        run = _run_layers(lm, boundary["h"], tokens, _layers(lm)[k:], cache[k:])
        (h,) = deque(run, maxlen=1)
        host_ref = getattr(lm.model, "_omlx_mtp_prime_host", None)
        host = host_ref() if host_ref is not None else None
        if host is None or not prompt_priming.capture_eligible(host, cache):
            return None
        # Lightning MTP primes from the written residual of every chunk.
        return host, h

    def apply_state(self, cache: list, k: int, state: Arrays) -> None:
        for i in range(k):
            item = cache[i]
            if _is_qsa(item):
                keys = state[f"{i}.k"]
                if keys.shape[2]:
                    item.update_and_fetch(keys, state[f"{i}.v"])
                    tail_keys = state.get(f"{i}.ik")
                    tail_pos = state.get(f"{i}.ip")
                    if self.contract == 1 or (
                        f"{i}.r" not in state and f"{i}.pk" not in state
                    ):
                        if tail_keys is not None and tail_pos is not None:
                            item.update_indexer(tail_keys, tail_pos)
                        continue
                    ratio = (
                        int(state[f"{i}.r"].item())
                        if f"{i}.r" in state
                        else (item._pooled_index_ratio or 4)
                    )
                    new_pooled = state.get(f"{i}.pk")
                    if new_pooled is not None and new_pooled.shape[1] > 0:
                        item.materialize_pooled_indexer()
                        existing = item.pooled_index_keys
                        pooled = (
                            mx.contiguous(new_pooled)
                            if existing is None
                            else mx.contiguous(
                                mx.concatenate([existing, new_pooled], axis=1)
                            )
                        )
                        if tail_keys is not None and tail_keys.shape[1] == 0:
                            tail_keys = None
                            tail_pos = None
                        item._restore_pooled_indexer_state(
                            pooled,
                            None if tail_keys is None else mx.contiguous(tail_keys),
                            None if tail_pos is None else mx.contiguous(tail_pos),
                            compress_ratio=ratio,
                            total_tokens=item.offset,
                        )
                    elif tail_keys is not None and tail_keys.shape[1] > 0:
                        if item._pooled_index_offset == 0 and item._index_keys is None:
                            item.update_indexer(tail_keys, tail_pos)
                        else:
                            item._restore_pooled_indexer_state(
                                item.pooled_index_keys,
                                mx.contiguous(tail_keys),
                                mx.contiguous(tail_pos),
                                compress_ratio=ratio,
                                total_tokens=item.offset,
                            )
            else:
                for slot in range(len(item.cache)):
                    value = state.get(f"{i}.{slot}")
                    if value is not None:
                        item[slot] = value

    def can_send_prefix(self, cache: list, k: int) -> bool:
        if self.contract != 1:
            return True
        for i in range(min(k, len(cache))):
            item = cache[i]
            if not _is_qsa(item) or item.offset <= 0:
                continue
            if (
                item._raw_tail_start > 0
                or item.index_keys is None
                or item.index_position_ids is None
                or int(item.index_keys.shape[1]) < item.offset
            ):
                return False
        return True

    def finish_chunk(self, lm: Any, tokens: mx.array, output: Any, cache: list) -> None:
        for layer, item in zip(_layers(lm), cache):
            if not _is_qsa(item):
                continue
            indexer = getattr(getattr(layer, "self_attn", None), "indexer", None)
            if indexer is None:
                continue
            item._bind_indexer(indexer)
            ratio = indexer.compress_ratio
            if (
                item.offset // ratio > indexer.block_topk
                and (item.offset // ratio) > item._pooled_index_offset
            ):
                item.pooled_indexer_keys(
                    ratio,
                    indexer.k_layernorm,
                    indexer._apply_rope,
                    cache_tag=indexer,
                )
        if output is not None:
            host, h = output
            prompt_priming.maybe_capture(host, tokens, h, cache)

    def prefix_state(self, cache: list, k: int) -> Arrays:
        state: Arrays = {}
        for i in range(k):
            state.update(_cache_state(i, cache[i], 0, contract=self.contract))
        mx.eval(list(state.values()))
        return state

    def load_prefix(self, cache: list, state: Arrays) -> None:
        self.apply_state(cache, len(cache), state)
