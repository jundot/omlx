# SPDX-License-Identifier: Apache-2.0
"""Content-addressed NoPE KV segment cache and stitching for Inkling 2 models."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..api.decisions import (
    ANSWER_PREFIX,
    build_answer,
    letter_token_ids,
    option_groups,
    question_options,
    render_question,
)
from ..lora_adapters import (
    ResidentInklingAdapter,
    fingerprint as adapter_fingerprint,
    load_inkling_resident_adapter,
)
from ..models.openjev import compose_groups
from ..patches.inkling2 import cache as inkling_cache

DEFAULT_SEGMENT_FRAME = "inkling-file-v1"
CODEC_AFFINE4_G64 = "affine4_g64"
DEFAULT_SEGMENT_CODEC = CODEC_AFFINE4_G64
_SEGMENT_ID_RE = re.compile(r"^[0-9a-f]{64}$")
_PREFILL_STEP = 2048
_QUANT_BITS = 4
_QUANT_GROUP_SIZE = 64
_MAX_TAIL_BATCH = 8
_TAIL_BATCH_MEMORY_LIMIT = 2 * 1024**3
_MIN_STORE_BYTES = 1024**3
_MAX_AUTO_STORE_BYTES = 16 * 1024**3
_DEFAULT_MAX_DISK_BYTES = 16 * 1024**3
_DEFAULT_ADAPTER_BYTES = 2 * 1024**3
_SENTINEL = "<<OMLX_SEGMENT_BODY>>"


class SegmentMissingError(KeyError):
    """One or more requested segment IDs are not present in the store."""

    def __init__(self, missing: list[str]):
        self.missing = list(missing)
        super().__init__(f"missing segments: {', '.join(self.missing)}")


def _unwrap_inkling(model: Any) -> Any:
    if hasattr(model, "restore_cache") and hasattr(
        getattr(model, "model", None), "cache_layout"
    ):
        return model
    if hasattr(model, "language_model") and hasattr(
        model.language_model, "restore_cache"
    ):
        return model.language_model
    return model


def is_inkling_model(model: Any) -> bool:
    """Return True when ``model`` exposes Inkling 2's NoPE cache layout."""
    inner = _unwrap_inkling(model)
    body = getattr(inner, "model", None)
    return (
        body is not None
        and hasattr(body, "cache_layout")
        and hasattr(inner, "restore_cache")
        and hasattr(inner, "make_cache")
    )


def _default_store_bytes() -> int:
    try:
        total_ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return _MIN_STORE_BYTES
    return max(_MIN_STORE_BYTES, min(_MAX_AUTO_STORE_BYTES, total_ram // 16))


def _sliding_window_size(inner: Any) -> int:
    args = getattr(inner, "args", None)
    text_args = getattr(args, "text", args)
    return int(getattr(text_args, "sliding_window_size", 1024))


def _global_kv_indices(inner: Any) -> list[int]:
    return [kv_idx for kv_idx, _ in inner.model.cache_layout() if kv_idx is not None]


def _stitch_separator_ids(tokenizer: Any, index: int, seg: InklingSegment) -> list[int]:
    label = seg.path or seg.segment_id[:12]
    return list(
        tokenizer.encode(
            f"\n// [END FILE {index + 1}: {label}]\n", add_special_tokens=False
        )
    )


def _reset_conv_states(cache: list, global_set: set[int]) -> None:
    # Invariant: reset width-4 conv states across discontiguous cartridge jumps
    # while preserving sliding-window KEYS/VALUES/PADDING so link headers stay visible.
    for idx, entry in enumerate(cache):
        if idx in global_set or not hasattr(entry, "cache"):
            continue
        base = inkling_cache.CONV if isinstance(entry, inkling_cache.ArraysCache) else 0
        end = min(len(entry.cache), base + 4)
        entry.cache[base:end] = [None] * (end - base)


def _pack_kv(
    k: mx.array, v: mx.array
) -> tuple[tuple[mx.array, ...], tuple[mx.array, ...]]:
    return (
        mx.quantize(k, group_size=_QUANT_GROUP_SIZE, bits=_QUANT_BITS),
        mx.quantize(v, group_size=_QUANT_GROUP_SIZE, bits=_QUANT_BITS),
    )


def _unpack_kv(
    qk: tuple[mx.array, ...], qv: tuple[mx.array, ...]
) -> tuple[mx.array, mx.array]:
    return (
        mx.dequantize(*qk, group_size=_QUANT_GROUP_SIZE, bits=_QUANT_BITS),
        mx.dequantize(*qv, group_size=_QUANT_GROUP_SIZE, bits=_QUANT_BITS),
    )


def _append_global_kv(
    inner: Any,
    cache: list,
    global_indices: list[int],
    seg: InklingSegment,
    trim: int,
) -> int:
    mount_len = seg.tokens - trim
    if mount_len <= 0:
        return 0
    to_eval: list[mx.array] = []
    for kv_idx in global_indices:
        qk, qv = seg.global_kv[kv_idx]
        k_part, v_part = _unpack_kv(qk, qv)
        if trim > 0:
            k_part = k_part[..., :-trim, :]
            v_part = v_part[..., :-trim, :]
        c = cache[kv_idx]
        if c.keys is None or c.offset == 0:
            k, v = k_part, v_part
        else:
            k = mx.concatenate([c.keys[..., : c.offset, :], k_part], axis=-2)
            v = mx.concatenate([c.values[..., : c.offset, :], v_part], axis=-2)
        c.keys, c.values, c.offset = k, v, c.offset + mount_len
        to_eval.extend((k, v))
    mx.eval(to_eval)
    inner.restore_cache(cache)
    return mount_len


def _frame_text(path: str, content: str) -> str:
    return f"\n// === FILE: {path} ===\n{content}\n" if path else f"\n{content}\n"


def _has_chat_template(tokenizer: Any) -> bool:
    if not callable(getattr(tokenizer, "apply_chat_template", None)):
        return False
    if hasattr(tokenizer, "chat_template"):
        return bool(tokenizer.chat_template)
    return True


def _sink_prefix_ids(tokenizer: Any) -> list[int]:
    if not _has_chat_template(tokenizer):
        return list(tokenizer.encode("Reference files:\n", add_special_tokens=False))
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Reference files:\n{_SENTINEL}"}],
        tokenize=False,
        add_generation_prompt=False,
        reasoning_effort="none",
    )
    return list(
        tokenizer.encode(rendered.split(_SENTINEL, 1)[0], add_special_tokens=False)
    )


def _question_tail_ids(tokenizer: Any, question_text: str) -> list[int]:
    if not _has_chat_template(tokenizer):
        # Invariant: end right at ANSWER_PREFIX ("Answer:") with no trailing space
        # so base-model BPE leading-space option tokens (" A", " B") align naturally.
        return list(
            tokenizer.encode(
                f"\n\n{question_text}\n{ANSWER_PREFIX}", add_special_tokens=False
            )
        )
    rendered = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": f"Reference files:\n{_SENTINEL}\n\n{question_text}",
            },
            {"role": "assistant", "content": ANSWER_PREFIX},
        ],
        tokenize=False,
        add_generation_prompt=False,
        continue_final_message=True,
        reasoning_effort="none",
    )
    return list(
        tokenizer.encode(rendered.split(_SENTINEL, 1)[1], add_special_tokens=False)
    )


def _segment_digest(
    model_key: str,
    frame: str,
    path: str,
    content: str,
) -> str:
    digest = hashlib.sha256()
    for part in (model_key, frame, DEFAULT_SEGMENT_CODEC, path, content):
        encoded = part.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def _repeat_or_keep(arr: mx.array | None, batch_size: int) -> mx.array | None:
    if arr is None or batch_size == 1:
        return arr
    return mx.repeat(arr, batch_size, axis=0)


def clone_inkling_cache(cache: list, batch_size: int = 1) -> list:
    """Return a mutable shallow copy of an Inkling 2 cache, optionally batched."""
    cloned = []
    for entry in cache:
        if hasattr(entry, "keys") and hasattr(entry, "offset"):
            c = type(entry)()
            c.keys = _repeat_or_keep(entry.keys[..., : entry.offset, :], batch_size)
            c.values = _repeat_or_keep(entry.values[..., : entry.offset, :], batch_size)
            c.offset = entry.offset
            cloned.append(c)
        else:
            c = (
                inkling_cache.ArraysCache(len(entry.cache), window=entry.window)
                if isinstance(entry, inkling_cache.ArraysCache)
                else type(entry)(len(entry.cache))
            )
            c.cache = [_repeat_or_keep(arr, batch_size) for arr in entry.cache]
            cloned.append(c)
    return cloned


def _cache_nbytes(cache: list) -> int:
    total = 0
    for entry in cache:
        if hasattr(entry, "keys") and hasattr(entry, "offset"):
            if entry.keys is not None:
                total += entry.keys[..., : entry.offset, :].nbytes
                total += entry.values[..., : entry.offset, :].nbytes
        else:
            total += sum(arr.nbytes for arr in entry.cache if arr is not None)
    return total


def _prefill_tokens(inner: Any, token_ids: list[int], cache: list) -> mx.array:
    arr = mx.array(token_ids, dtype=mx.int32)[None]
    pos = 0
    logits = None
    while pos < len(token_ids):
        end = min(len(token_ids), pos + _PREFILL_STEP)
        logits = inner(arr[:, pos:end], cache=cache)
        mx.eval(logits[:, -1:], [c.state for c in cache])
        pos = end
    return logits[:, -1, :]


def _gather_inkling_cache(cache: list, row_indices: list[int]) -> list:
    idx_arr = mx.array(row_indices, dtype=mx.int32)
    gathered = []
    for entry in cache:
        if hasattr(entry, "keys") and hasattr(entry, "offset"):
            c = type(entry)()
            c.keys = (
                None
                if entry.keys is None
                else entry.keys[..., : entry.offset, :][idx_arr]
            )
            c.values = (
                None
                if entry.values is None
                else entry.values[..., : entry.offset, :][idx_arr]
            )
            c.offset = entry.offset
            gathered.append(c)
        else:
            c = (
                inkling_cache.ArraysCache(len(entry.cache), window=entry.window)
                if isinstance(entry, inkling_cache.ArraysCache)
                else type(entry)(len(entry.cache))
            )
            c.cache = [
                None if arr is None else arr[idx_arr] for arr in entry.cache
            ]
            gathered.append(c)
    return gathered


def _stack_adapters_for_slots(
    slot_adapters: list[ResidentInklingAdapter | None],
) -> dict[int, dict[str, tuple[mx.array, mx.array]]] | None:
    if not slot_adapters or all(a is None for a in slot_adapters):
        return None
    first = slot_adapters[0]
    if all(a is first for a in slot_adapters):
        return first.layers
    targets: dict[tuple[int, str], tuple[int, int, int, mx.Dtype]] = {}
    for adapter in slot_adapters:
        if adapter is None:
            continue
        for layer_idx, deltas in adapter.layers.items():
            for name, (a, b) in deltas.items():
                key = (layer_idx, name)
                rank, in_d = int(a.shape[0]), int(a.shape[1])
                out_d = int(b.shape[1])
                prev = targets.get(key)
                if prev is None or rank > prev[0]:
                    targets[key] = (rank, in_d, out_d, a.dtype)
    stacked: dict[int, dict[str, tuple[mx.array, mx.array]]] = {}
    for (layer_idx, name), (r_max, in_d, out_d, dtype) in targets.items():
        a_slots: list[mx.array] = []
        b_slots: list[mx.array] = []
        for adapter in slot_adapters:
            pair = (
                None
                if adapter is None
                else adapter.layers.get(layer_idx, {}).get(name)
            )
            if pair is None:
                a_slots.append(mx.zeros((r_max, in_d), dtype=dtype))
                b_slots.append(mx.zeros((r_max, out_d), dtype=dtype))
            else:
                a, b = pair
                pad = r_max - int(a.shape[0])
                if pad > 0:
                    a = mx.pad(a, [(0, pad), (0, 0)])
                    b = mx.pad(b, [(0, pad), (0, 0)])
                a_slots.append(a)
                b_slots.append(b)
        stacked.setdefault(layer_idx, {})[name] = (
            mx.stack(a_slots, axis=0),
            mx.stack(b_slots, axis=0),
        )
    return stacked


def _prefill_tokens_batched(inner: Any, token_ids: list[int], cache: list, batch_size: int) -> None:
    arr = mx.broadcast_to(mx.array(token_ids, dtype=mx.int32)[None], (batch_size, len(token_ids)))
    pos = 0
    while pos < len(token_ids):
        end = min(len(token_ids), pos + _PREFILL_STEP)
        inner(arr[:, pos:end], cache=cache)
        mx.eval([c.state for c in cache])
        pos = end


@contextmanager
def active_inkling_adapter(
    inner: Any,
    adapter: ResidentInklingAdapter | dict[int, dict[str, tuple[mx.array, mx.array]]] | None,
):
    """Temporarily activate an unmerged resident or stacked 3D aLoRA on Inkling 2 attention layers."""
    if adapter is None:
        yield
        return
    layer_map = adapter.layers if hasattr(adapter, "layers") else adapter
    if not layer_map:
        yield
        return
    layers = inner.model.layers
    touched = []
    try:
        for idx, deltas in layer_map.items():
            attn = layers[idx].attn
            object.__setattr__(attn, "_omlx_alora", deltas)
            touched.append(attn)
        yield
    finally:
        for attn in touched:
            object.__setattr__(attn, "_omlx_alora", None)


class InklingAdapterRegistry:
    """Thread-safe LRU cache of resident unmerged Inkling 2 aLoRA adapters."""

    def __init__(self, max_bytes: int = _DEFAULT_ADAPTER_BYTES):
        self.max_bytes = max(0, int(max_bytes))
        self.nbytes = 0
        self._entries: OrderedDict[tuple[str, str], ResidentInklingAdapter] = OrderedDict()
        self._lock = threading.Lock()

    def get(
        self, model: Any, model_key: str, adapter_name: str, path: str | Path
    ) -> ResidentInklingAdapter:
        """Return a resident adapter, hot-reloading from disk whenever its fingerprint changes."""
        fp = adapter_fingerprint(path, allow_alora=True)
        key = (model_key, adapter_name)
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None and cached.fingerprint == fp:
                self._entries.move_to_end(key)
                return cached
        inner = _unwrap_inkling(model)
        loaded = load_inkling_resident_adapter(inner, path)
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self.nbytes -= old.nbytes
            if loaded.nbytes <= self.max_bytes:
                while self._entries and self.nbytes + loaded.nbytes > self.max_bytes:
                    _, evicted = self._entries.popitem(last=False)
                    self.nbytes -= evicted.nbytes
                self._entries[key] = loaded
                self.nbytes += loaded.nbytes
        return loaded

    def invalidate(self, adapter_name: str | None = None) -> int:
        """Evict one named adapter or all resident adapters from unified RAM."""
        with self._lock:
            keys = [
                k for k in self._entries if adapter_name is None or k[1] == adapter_name
            ]
            for key in keys:
                evicted = self._entries.pop(key)
                self.nbytes -= evicted.nbytes
            return len(keys)

    def list_entries(self) -> list[dict[str, Any]]:
        """Describe resident adapters currently loaded in unified RAM."""
        with self._lock:
            return [
                {
                    "model": model_key,
                    "name": name,
                    "path": adapter.path,
                    "fingerprint": adapter.fingerprint,
                    "ranks": list(adapter.ranks),
                    "layers": sorted(adapter.layers),
                    "nbytes": adapter.nbytes,
                }
                for (model_key, name), adapter in self._entries.items()
            ]


def _lm_head_rows(head: Any, ids: mx.array) -> mx.array:
    if isinstance(head, nn.QuantizedLinear | nn.QuantizedEmbedding):
        biases = head.get("biases")
        return mx.dequantize(
            head.weight[ids],
            head.scales[ids],
            None if biases is None else biases[ids],
            group_size=head.group_size,
            bits=head.bits,
            mode=getattr(head, "mode", "affine"),
        )
    return head.weight[ids]


def _prefill_batched_option_logits(
    inner: Any, tails: list[list[int]], cache: list, option_ids: mx.array
) -> mx.array:
    batch_size = len(tails)
    lengths = [len(t) for t in tails]
    total = max(lengths)
    padded = np.zeros((batch_size, total), dtype=np.int32)
    for row, tail in enumerate(tails):
        padded[row, : len(tail)] = tail
    tokens = mx.array(padded)
    use_hidden = (
        hasattr(inner, "lm_head")
        and callable(getattr(inner, "model", None))
        and not getattr(inner.model, "_reference_visits", None)
    )
    final_rows: list[mx.array | None] = [None] * batch_size
    start = 0
    while start < total:
        end = min(total, start + _PREFILL_STEP)
        chunk = tokens[:, start:end]
        out = (
            inner.model(chunk, cache, None, capture={})
            if use_hidden
            else inner(chunk, cache=cache)
        )
        to_eval: list[Any] = [[c.state for c in cache]]
        for row, length in enumerate(lengths):
            target = length - 1
            if start <= target < end:
                final_rows[row] = out[row, target - start]
                to_eval.append(final_rows[row])
        mx.eval(*to_eval)
        start = end
    stacked = mx.stack(final_rows, axis=0)
    if not use_hidden:
        return stacked[:, option_ids].astype(mx.float32)
    # Invariant: accumulate option logits and softcap in fp32 so bf16 ULP steps
    # (0.125 in [16, 32)) do not quantize decision probabilities into ties.
    rows = _lm_head_rows(inner.lm_head, option_ids).astype(mx.float32)
    logits = stacked.astype(mx.float32) @ rows.T
    bias = getattr(inner.lm_head, "bias", None)
    if bias is not None:
        logits = logits + bias[option_ids].astype(mx.float32)
    softcap = float(getattr(inner, "_softcap", 0.0) or 0.0)
    if softcap > 0.0:
        logits = softcap * mx.tanh(logits / softcap)
    return logits


def _snapshot_tail(cache: list, global_indices: set[int]) -> tuple[dict, int]:
    tail: dict[int, tuple[str, int, tuple]] = {}
    nbytes = 0
    to_eval: list[mx.array] = []
    for idx, entry in enumerate(cache):
        if idx in global_indices:
            continue
        if isinstance(entry, inkling_cache.ArraysCache):
            snap = entry.snapshot_state()
            tail[idx] = ("sliding", entry.window, snap)
        else:
            snap = tuple(
                None if arr is None else mx.contiguous(arr) for arr in entry.cache
            )
            tail[idx] = ("arrays", len(entry.cache), snap)
        for arr in snap:
            if arr is not None:
                to_eval.append(arr)
                nbytes += arr.nbytes
    if to_eval:
        mx.eval(to_eval)
    return tail, nbytes


@dataclass
class InklingSegment:
    """Compact quantized global NoPE KV slice for one framed document."""

    segment_id: str
    model_key: str
    frame: str
    path: str
    tokens: int
    global_kv: dict[int, tuple[tuple[mx.array, ...], tuple[mx.array, ...]]]
    tail_ids: np.ndarray
    kv_bytes: int
    codec: str = DEFAULT_SEGMENT_CODEC
    tail: dict[int, tuple[str, int, tuple]] | None = None
    tail_bytes: int = 0

    @property
    def nbytes(self) -> int:
        return self.kv_bytes + self.tail_bytes + self.tail_ids.nbytes


class InklingSegmentStore:
    """Thread-safe LRU store of Inkling 2 NoPE KV segments with optional SSD backing."""

    def __init__(
        self,
        max_bytes: int | None = None,
        disk_dir: str | Path | None = None,
        max_disk_bytes: int | None = None,
    ):
        self.max_bytes = (
            _default_store_bytes() if max_bytes is None else max(0, int(max_bytes))
        )
        self.disk_dir = Path(disk_dir) if disk_dir else None
        self.max_disk_bytes = (
            _DEFAULT_MAX_DISK_BYTES
            if max_disk_bytes is None
            else max(0, int(max_disk_bytes))
        )
        if self.disk_dir is not None:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
        self.nbytes = 0
        self.hits = 0
        self.misses = 0
        self._segments: OrderedDict[str, InklingSegment] = OrderedDict()
        self._sinks: dict[tuple[str, str], tuple[int, list]] = {}
        self._lock = threading.Lock()
        self._disk_lock = threading.Lock()
        if self.disk_dir is not None:
            with self._disk_lock:
                self._sweep_tmp_files()

    def __len__(self) -> int:
        with self._lock:
            return len(self._segments)

    def _get_or_build_sink(
        self, inner: Any, tokenizer: Any, model_key: str, frame: str
    ) -> tuple[int, list]:
        sink_key = (model_key, frame)
        with self._lock:
            cached = self._sinks.get(sink_key)
        if cached is not None:
            return cached
        sink_ids = _sink_prefix_ids(tokenizer)
        sink_cache = inner.make_cache()
        _prefill_tokens(inner, sink_ids, sink_cache)
        result = (len(sink_ids), sink_cache)
        with self._lock:
            self._sinks[sink_key] = result
        return result

    def _disk_paths(
        self, disk_dir: Path, segment_id: str
    ) -> tuple[Path, Path] | None:
        # Invariant: segment IDs are 64-char hex SHA-256 digests so client input
        # can never traverse outside disk_dir.
        if not _SEGMENT_ID_RE.fullmatch(segment_id):
            return None
        return (
            disk_dir / f"{segment_id}.safetensors",
            disk_dir / f"{segment_id}.json",
        )

    def _sweep_tmp_files(self) -> None:
        if self.disk_dir is None:
            return
        for pattern in (".*.tmp.safetensors", "*.json.tmp"):
            for tmp_path in self.disk_dir.glob(pattern):
                tmp_path.unlink(missing_ok=True)

    def _evict_disk(self, keep: str | None = None) -> None:
        if self.disk_dir is None:
            return
        self._sweep_tmp_files()
        entries: list[tuple[float, str, int, Path, Path]] = []
        total = 0
        for meta_path in self.disk_dir.glob("*.json"):
            sid = meta_path.stem
            if not _SEGMENT_ID_RE.fullmatch(sid):
                continue
            weights_path = self.disk_dir / f"{sid}.safetensors"
            try:
                meta_stat = meta_path.stat()
                w_size = weights_path.stat().st_size if weights_path.is_file() else 0
            except OSError:
                continue
            size = meta_stat.st_size + w_size
            total += size
            entries.append((meta_stat.st_mtime, sid, size, weights_path, meta_path))
        if total <= self.max_disk_bytes:
            return
        entries.sort(key=lambda item: item[0])
        for _, sid, size, weights_path, meta_path in entries:
            if total <= self.max_disk_bytes:
                break
            if sid == keep:
                continue
            # Invariant: unlink metadata before weights so a half-deleted pair
            # reads as missing to has_segment().
            meta_path.unlink(missing_ok=True)
            weights_path.unlink(missing_ok=True)
            total -= size
        if total > self.max_disk_bytes and keep is not None:
            paths = self._disk_paths(self.disk_dir, keep)
            if paths is not None:
                paths[1].unlink(missing_ok=True)
                paths[0].unlink(missing_ok=True)

    def _save_to_disk(self, seg: InklingSegment) -> None:
        if self.disk_dir is None or self.max_disk_bytes <= 0:
            return
        paths = self._disk_paths(self.disk_dir, seg.segment_id)
        if paths is None:
            return
        weights_path, meta_path = paths
        with self._disk_lock:
            if weights_path.is_file() and meta_path.is_file():
                os.utime(meta_path, None)
                return
            arrays: dict[str, mx.array] = {
                "tail_ids": mx.array(seg.tail_ids, dtype=mx.int32)
            }
            for kv_idx, (qk, qv) in seg.global_kv.items():
                for part_idx, arr in enumerate(qk):
                    arrays[f"k.{kv_idx}.{part_idx}"] = arr
                for part_idx, arr in enumerate(qv):
                    arrays[f"v.{kv_idx}.{part_idx}"] = arr
            tmp_weights = weights_path.with_name(f".{seg.segment_id}.tmp.safetensors")
            mx.save_safetensors(str(tmp_weights), arrays)
            os.replace(tmp_weights, weights_path)
            meta = {
                "segment_id": seg.segment_id,
                "model_key": seg.model_key,
                "frame": seg.frame,
                "path": seg.path,
                "tokens": seg.tokens,
                "codec": seg.codec,
                "kv_indices": sorted(seg.global_kv),
                "quant_parts": len(next(iter(seg.global_kv.values()))[0]),
            }
            tmp_meta = meta_path.with_suffix(".json.tmp")
            tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
            os.replace(tmp_meta, meta_path)
            self._evict_disk(keep=seg.segment_id)

    def _load_from_disk(self, segment_id: str) -> InklingSegment | None:
        if self.disk_dir is None:
            return None
        paths = self._disk_paths(self.disk_dir, segment_id)
        if paths is None:
            return None
        weights_path, meta_path = paths
        with self._disk_lock:
            if not (weights_path.is_file() and meta_path.is_file()):
                return None
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("codec") != DEFAULT_SEGMENT_CODEC:
                return None
            parts = int(meta["quant_parts"])
            if parts != 3:
                return None
            arrays = mx.load(str(weights_path))
            # Invariant: materialize on the loading thread so lazy graphs never
            # capture a CPU stream belonging to another thread.
            mx.eval(list(arrays.values()))
            os.utime(meta_path, None)
        global_kv: dict[int, tuple[tuple[mx.array, ...], tuple[mx.array, ...]]] = {}
        kv_bytes = 0
        for kv_idx in meta["kv_indices"]:
            qk = tuple(arrays[f"k.{kv_idx}.{p}"] for p in range(parts))
            qv = tuple(arrays[f"v.{kv_idx}.{p}"] for p in range(parts))
            global_kv[int(kv_idx)] = (qk, qv)
            kv_bytes += sum(a.nbytes for a in qk) + sum(a.nbytes for a in qv)
        tail_ids = np.asarray(arrays["tail_ids"].tolist(), dtype=np.int32)
        return InklingSegment(
            segment_id=meta["segment_id"],
            model_key=meta["model_key"],
            frame=meta["frame"],
            path=meta["path"],
            tokens=int(meta["tokens"]),
            global_kv=global_kv,
            tail_ids=tail_ids,
            kv_bytes=kv_bytes,
            codec=DEFAULT_SEGMENT_CODEC,
        )

    def _insert(self, seg: InklingSegment) -> None:
        with self._lock:
            existing = self._segments.pop(seg.segment_id, None)
            if existing is not None:
                self.nbytes -= existing.nbytes
            base_bytes = seg.kv_bytes + seg.tail_ids.nbytes
            if base_bytes > self.max_bytes:
                return
            if self.nbytes + seg.nbytes > self.max_bytes:
                for candidate in self._segments.values():
                    if candidate.tail is not None:
                        self.nbytes -= candidate.tail_bytes
                        candidate.tail = None
                        candidate.tail_bytes = 0
                        if self.nbytes + seg.nbytes <= self.max_bytes:
                            break
            if (
                seg.tail is not None
                and self.nbytes + seg.nbytes > self.max_bytes
                and self.nbytes + base_bytes <= self.max_bytes
            ):
                seg.tail = None
                seg.tail_bytes = 0
            while self._segments and self.nbytes + seg.nbytes > self.max_bytes:
                _, evicted = self._segments.popitem(last=False)
                self.nbytes -= evicted.nbytes
            if self.nbytes + seg.nbytes <= self.max_bytes:
                self._segments[seg.segment_id] = seg
                self.nbytes += seg.nbytes

    def has_segment(
        self, segment_id: str, model_key: str, frame: str = DEFAULT_SEGMENT_FRAME
    ) -> bool:
        """Check whether ``segment_id`` exists in RAM or on disk without loading tensors."""
        with self._lock:
            seg = self._segments.get(segment_id)
            if seg is not None:
                return seg.model_key == model_key and seg.frame == frame
        if self.disk_dir is None:
            return False
        paths = self._disk_paths(self.disk_dir, segment_id)
        if paths is None:
            return False
        weights_path, meta_path = paths
        if not (weights_path.is_file() and meta_path.is_file()):
            return False
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return (
            meta.get("codec") == DEFAULT_SEGMENT_CODEC
            and meta.get("model_key") == model_key
            and meta.get("frame") == frame
        )

    def missing_segments(
        self,
        model_key: str,
        segment_ids: list[str],
        frame: str = DEFAULT_SEGMENT_FRAME,
    ) -> list[str]:
        """Return IDs from ``segment_ids`` not present for ``model_key`` and ``frame``."""
        return [
            sid for sid in segment_ids if not self.has_segment(sid, model_key, frame)
        ]

    def get(self, segment_id: str) -> InklingSegment | None:
        """Fetch a segment by ID from RAM or SSD backing."""
        with self._lock:
            seg = self._segments.get(segment_id)
            if seg is not None:
                self._segments.move_to_end(segment_id)
                self.hits += 1
                return seg
        loaded = self._load_from_disk(segment_id)
        if loaded is not None:
            self._insert(loaded)
            with self._lock:
                self.hits += 1
            return loaded
        with self._lock:
            self.misses += 1
        return None

    def build_segment(
        self,
        model: Any,
        tokenizer: Any,
        model_key: str,
        path: str,
        content: str,
        *,
        frame: str = DEFAULT_SEGMENT_FRAME,
        keep_tail: bool = False,
    ) -> tuple[InklingSegment, bool]:
        """Build or reuse a content-addressed global NoPE KV segment."""
        inner = _unwrap_inkling(model)
        seg_id = _segment_digest(model_key, frame, path, content)
        existing = self.get(seg_id)
        if existing is not None and (not keep_tail or existing.tail is not None):
            return existing, False

        sink_len, sink_cache = self._get_or_build_sink(inner, tokenizer, model_key, frame)
        file_ids = list(
            tokenizer.encode(_frame_text(path, content), add_special_tokens=False)
        )
        if not file_ids:
            raise ValueError("segment content produced zero tokens")

        work_cache = clone_inkling_cache(sink_cache)
        _prefill_tokens(inner, file_ids, work_cache)

        global_indices = _global_kv_indices(inner)
        global_kv: dict[int, tuple[tuple[mx.array, ...], tuple[mx.array, ...]]] = {}
        to_eval: list[Any] = []
        for kv_idx in global_indices:
            c = work_cache[kv_idx]
            # Invariant: mx.contiguous detaches the post-sink slice before
            # quantization so the prefill buffer can be released.
            k = mx.contiguous(c.keys[..., sink_len : c.offset, :])
            v = mx.contiguous(c.values[..., sink_len : c.offset, :])
            qk, qv = _pack_kv(k, v)
            global_kv[kv_idx] = (qk, qv)
            to_eval.extend(qk)
            to_eval.extend(qv)
        mx.eval(to_eval)
        kv_bytes = sum(
            sum(a.nbytes for a in qk) + sum(a.nbytes for a in qv)
            for qk, qv in global_kv.values()
        )

        tail, tail_bytes = (
            _snapshot_tail(work_cache, set(global_indices))
            if keep_tail
            else (None, 0)
        )
        window = _sliding_window_size(inner)
        seg = InklingSegment(
            segment_id=seg_id,
            model_key=model_key,
            frame=frame,
            path=path,
            tokens=len(file_ids),
            global_kv=global_kv,
            tail_ids=np.asarray(file_ids[-window:], dtype=np.int32),
            kv_bytes=kv_bytes,
            codec=DEFAULT_SEGMENT_CODEC,
            tail=tail,
            tail_bytes=tail_bytes,
        )
        self._save_to_disk(seg)
        self._insert(seg)
        return seg, True

    def assemble_cache(
        self,
        model: Any,
        tokenizer: Any,
        model_key: str,
        segment_ids: list[str],
        *,
        frame: str = DEFAULT_SEGMENT_FRAME,
        trailing_tokens: int = 0,
    ) -> tuple[list, list[int], int, int]:
        """Stitch segments into an Inkling 2 cache; returns ``(cache, reprefill_ids, total_tokens, reused_tokens)``."""
        if not segment_ids:
            raise ValueError("segments must be a non-empty list")
        segments: list[InklingSegment] = []
        missing: list[str] = []
        for seg_id in segment_ids:
            seg = self.get(seg_id)
            if seg is None or seg.model_key != model_key or seg.frame != frame:
                missing.append(seg_id)
            else:
                segments.append(seg)
        if missing:
            raise SegmentMissingError(missing)

        inner = _unwrap_inkling(model)
        sink_len, sink_cache = self._get_or_build_sink(inner, tokenizer, model_key, frame)
        global_indices = _global_kv_indices(inner)
        global_set = set(global_indices)
        window = _sliding_window_size(inner)
        last_seg = segments[-1]
        multi = len(segments) > 1

        if not multi:
            use_tail = last_seg.tail is not None
            needed = max(
                0,
                min(window, last_seg.tokens, len(last_seg.tail_ids))
                - max(0, trailing_tokens),
            )
            trim = 0 if use_tail else needed
            reprefill_ids = [] if trim == 0 else last_seg.tail_ids[-trim:].tolist()
            cache = inner.make_cache()
            for kv_idx in global_indices:
                cache[kv_idx].keys = sink_cache[kv_idx].keys[..., :sink_len, :]
                cache[kv_idx].values = sink_cache[kv_idx].values[..., :sink_len, :]
                cache[kv_idx].offset = sink_len
            mounted = sink_len + _append_global_kv(
                inner, cache, global_indices, last_seg, trim
            )
            if use_tail and last_seg.tail is not None:
                for idx, entry in enumerate(cache):
                    if idx in global_set:
                        continue
                    kind, meta, snap = last_seg.tail[idx]
                    if kind == "sliding":
                        c = inkling_cache.ArraysCache(len(snap), window=meta)
                        c.cache = list(snap)
                        cache[idx] = c
                    else:
                        entry.cache = list(snap)
                inner.restore_cache(cache)
            elif mounted == sink_len:
                sink_cloned = clone_inkling_cache(sink_cache)
                for idx in range(len(cache)):
                    if idx not in global_set:
                        cache[idx] = sink_cloned[idx]
                inner.restore_cache(cache)
            total_tokens = sink_len + last_seg.tokens
            return cache, reprefill_ids, total_tokens, mounted

        # Invariant: multi-file mounts prefill short BF16 KVLink separators
        # between frozen quantized segments so boundary tokens attend causally
        # across preceding files and preserve file attribution.
        cache = clone_inkling_cache(sink_cache)
        reused_tokens = sink_len
        total_tokens = sink_len
        for idx, seg in enumerate(segments):
            is_last = idx == len(segments) - 1
            sep_ids = _stitch_separator_ids(tokenizer, idx, seg)
            if is_last:
                needed = max(
                    0,
                    min(window, seg.tokens, len(seg.tail_ids))
                    - max(0, trailing_tokens + len(sep_ids)),
                )
                mounted_seg = _append_global_kv(
                    inner, cache, global_indices, seg, needed
                )
                reused_tokens += mounted_seg
                _reset_conv_states(cache, global_set)
                reprefill_ids = (
                    [] if needed == 0 else seg.tail_ids[-needed:].tolist()
                ) + sep_ids
                total_tokens += mounted_seg + len(reprefill_ids)
                return cache, reprefill_ids, total_tokens, reused_tokens
            mounted_seg = _append_global_kv(inner, cache, global_indices, seg, 0)
            reused_tokens += mounted_seg
            _reset_conv_states(cache, global_set)
            _prefill_tokens(inner, sep_ids, cache)
            total_tokens += mounted_seg + len(sep_ids)
        raise RuntimeError("unreachable")

    def decide_segments(
        self,
        model: Any,
        tokenizer: Any,
        model_key: str,
        segment_ids: list[str],
        questions: list[Any],
        *,
        trailing_text: str = "",
        adapters: dict[str | None, ResidentInklingAdapter | None] | None = None,
        question_adapters: list[str | None] | None = None,
        frame: str = DEFAULT_SEGMENT_FRAME,
    ) -> dict[str, Any]:
        """Score typed decision questions over stitched segments with optional suffix aLoRA."""
        inner = _unwrap_inkling(model)
        tail_ids = (
            list(tokenizer.encode(f"\n{trailing_text}\n", add_special_tokens=False))
            if trailing_text
            else []
        )
        # Invariant: mounted segments, KVLink separators, and sliding-window
        # reprefill always run under unadapted base weights W_0 (delta_W = 0).
        if segment_ids:
            mounted_cache, reprefill_ids, prefix_tokens, reused_prefix = (
                self.assemble_cache(
                    inner,
                    tokenizer,
                    model_key,
                    segment_ids,
                    frame=frame,
                    trailing_tokens=len(tail_ids),
                )
            )
            if reprefill_ids:
                _prefill_tokens(inner, reprefill_ids, mounted_cache)
        else:
            sink_len, sink_cache = self._get_or_build_sink(
                inner, tokenizer, model_key, frame
            )
            mounted_cache = clone_inkling_cache(sink_cache)
            prefix_tokens = sink_len
            reused_prefix = sink_len

        letter_ids = letter_token_ids(tokenizer)
        full_prefix = prefix_tokens + len(tail_ids)
        q_adapters = (
            list(question_adapters)
            if question_adapters is not None
            else [None] * len(questions)
        )
        grouped: OrderedDict[str | None, list[int]] = OrderedDict()
        for q_idx, adapter_key in enumerate(q_adapters):
            grouped.setdefault(adapter_key, []).append(q_idx)

        max_batch = min(
            _MAX_TAIL_BATCH,
            max(1, _TAIL_BATCH_MEMORY_LIMIT // max(1, _cache_nbytes(mounted_cache))),
        )
        group_keys = list(grouped)
        group_of_key = {key: i for i, key in enumerate(group_keys)}
        group_adapter_objs = [
            None if adapters is None else adapters.get(key) for key in group_keys
        ]
        # Invariant: when distinct adapters fit in one memory-bounded batch,
        # stack their LoRA weights as 3D [B, r_max, dim] so all adapters + base
        # slots run in a single dense batched forward pass over shared cartridges.
        use_stacked = (
            len(group_keys) > 1
            and len(group_keys) <= max_batch
            and all(
                a is None or isinstance(a, ResidentInklingAdapter)
                for a in group_adapter_objs
            )
        )

        if use_stacked:
            if tail_ids:
                stem_cache = clone_inkling_cache(mounted_cache, batch_size=len(group_keys))
                stacked_stem = _stack_adapters_for_slots(group_adapter_objs)
                with active_inkling_adapter(inner, stacked_stem):
                    _prefill_tokens_batched(inner, tail_ids, stem_cache, len(group_keys))
            else:
                stem_cache = mounted_cache

            plan_items = []
            first_tails: list[list[int]] = []
            first_counts: list[int] = []
            first_slot_groups: list[int] = []
            first_slot_adapters: list[ResidentInklingAdapter | None] = []
            for q_idx, question in enumerate(questions):
                instructions, options = question_options(question)
                groups = option_groups(len(options))
                g_idx = group_of_key[q_adapters[q_idx]]
                a_obj = group_adapter_objs[g_idx]
                for group in groups:
                    subset = [options[i] for i in group]
                    first_tails.append(
                        _question_tail_ids(
                            tokenizer, render_question(instructions, subset)
                        )
                    )
                    first_counts.append(len(subset))
                    first_slot_groups.append(g_idx if tail_ids else 0)
                    first_slot_adapters.append(a_obj)
                plan_items.append((q_idx, question, instructions, options, groups, g_idx, a_obj))

            first_probs = self._score_tails(
                inner,
                stem_cache,
                first_tails,
                first_counts,
                letter_ids,
                slot_cache_rows=first_slot_groups,
                slot_adapters=first_slot_adapters,
            )
            answers: list[dict[str, Any] | None] = [None] * len(questions)
            total_input_tokens = sum(full_prefix + len(t) for t in first_tails)
            group_readouts = [0] * len(group_keys)
            for g_idx in first_slot_groups:
                group_readouts[g_idx if tail_ids else 0] += 1

            offset = 0
            for q_idx, question, instructions, options, groups, g_idx, a_obj in plan_items:
                num_groups = len(groups)
                parts = first_probs[offset : offset + num_groups]
                offset += num_groups
                if any(p is None for p in parts):
                    probs = None
                elif num_groups == 1:
                    probs = parts[0]
                else:
                    winners = [
                        options[group[int(np.argmax(p))]]
                        for group, p in zip(groups, parts, strict=True)
                    ]
                    final_tail = _question_tail_ids(
                        tokenizer, render_question(instructions, winners)
                    )
                    (final_probs,) = self._score_tails(
                        inner,
                        stem_cache,
                        [final_tail],
                        [len(winners)],
                        letter_ids,
                        slot_cache_rows=[g_idx if tail_ids else 0],
                        slot_adapters=[a_obj],
                    )
                    total_input_tokens += full_prefix + len(final_tail)
                    group_readouts[g_idx] += 1
                    probs = (
                        None
                        if final_probs is None
                        else compose_groups(parts, final_probs)
                    )
                answers[q_idx] = (
                    {"type": "refusal", "name": question.name}
                    if probs is None
                    else build_answer(question, probs)
                )

            total_cached_tokens = reused_prefix + (len(group_keys) - 1) * prefix_tokens
            total_cached_tokens += sum(max(0, r - 1) for r in group_readouts) * full_prefix
            return {
                "answers": answers,
                "input_tokens": total_input_tokens,
                "cached_tokens": total_cached_tokens,
            }

        answers = [None] * len(questions)
        total_input_tokens = 0
        total_cached_tokens = reused_prefix
        multi_group = len(grouped) > 1

        for group_idx, (adapter_key, q_indices) in enumerate(grouped.items()):
            group_cache = (
                clone_inkling_cache(mounted_cache) if multi_group else mounted_cache
            )
            adapter_obj = None if adapters is None else adapters.get(adapter_key)
            with active_inkling_adapter(inner, adapter_obj):
                if tail_ids:
                    _prefill_tokens(inner, tail_ids, group_cache)

                plan_items = []
                first_tails = []
                first_counts = []
                for q_idx in q_indices:
                    question = questions[q_idx]
                    instructions, options = question_options(question)
                    groups = option_groups(len(options))
                    for group in groups:
                        subset = [options[i] for i in group]
                        first_tails.append(
                            _question_tail_ids(
                                tokenizer, render_question(instructions, subset)
                            )
                        )
                        first_counts.append(len(subset))
                    plan_items.append((q_idx, question, instructions, options, groups))

                first_probs = self._score_tails(
                    inner, group_cache, first_tails, first_counts, letter_ids
                )
                group_readouts = len(first_tails)
                total_input_tokens += sum(full_prefix + len(t) for t in first_tails)

                offset = 0
                for q_idx, question, instructions, options, groups in plan_items:
                    num_groups = len(groups)
                    parts = first_probs[offset : offset + num_groups]
                    offset += num_groups
                    if any(p is None for p in parts):
                        probs = None
                    elif num_groups == 1:
                        probs = parts[0]
                    else:
                        winners = [
                            options[group[int(np.argmax(p))]]
                            for group, p in zip(groups, parts, strict=True)
                        ]
                        final_tail = _question_tail_ids(
                            tokenizer, render_question(instructions, winners)
                        )
                        (final_probs,) = self._score_tails(
                            inner, group_cache, [final_tail], [len(winners)], letter_ids
                        )
                        total_input_tokens += full_prefix + len(final_tail)
                        group_readouts += 1
                        probs = (
                            None
                            if final_probs is None
                            else compose_groups(parts, final_probs)
                        )
                    answers[q_idx] = (
                        {"type": "refusal", "name": question.name}
                        if probs is None
                        else build_answer(question, probs)
                    )
            if group_idx > 0:
                total_cached_tokens += prefix_tokens
            total_cached_tokens += max(0, group_readouts - 1) * full_prefix

        return {
            "answers": answers,
            "input_tokens": total_input_tokens,
            "cached_tokens": total_cached_tokens,
        }

    def _score_tails(
        self,
        inner: Any,
        base_cache: list,
        tails: list[list[int]],
        counts: list[int],
        letter_ids: list[list[int]],
        *,
        slot_cache_rows: list[int] | None = None,
        slot_adapters: list[ResidentInklingAdapter | None] | None = None,
    ) -> list[list[float] | None]:
        order = sorted(range(len(tails)), key=lambda i: len(tails[i]))
        row_bytes = max(1, _cache_nbytes(base_cache))
        if slot_cache_rows is not None:
            n_rows = max(1, len(set(slot_cache_rows)))
            row_bytes = max(1, row_bytes // n_rows)
        max_batch = min(
            _MAX_TAIL_BATCH,
            max(1, _TAIL_BATCH_MEMORY_LIMIT // row_bytes),
        )
        max_count = max(counts)
        flat_list = [t for ids in letter_ids[:max_count] for t in ids]
        option_ids = mx.array(flat_list)
        col_slices: list[tuple[list[int], int]] = []
        pos = 0
        for ids in letter_ids[:max_count]:
            col_slices.append((list(range(pos, pos + len(ids))), len(ids)))
            pos += len(ids)
        results: list[list[float] | None] = [None] * len(tails)
        for start in range(0, len(order), max_batch):
            indices = order[start : start + max_batch]
            batch_tails = [tails[i] for i in indices]
            if slot_cache_rows is not None:
                work_cache = _gather_inkling_cache(
                    base_cache, [slot_cache_rows[i] for i in indices]
                )
            else:
                work_cache = clone_inkling_cache(base_cache, batch_size=len(batch_tails))
            if slot_adapters is not None:
                stacked = _stack_adapters_for_slots([slot_adapters[i] for i in indices])
                with active_inkling_adapter(inner, stacked):
                    option_logits = _prefill_batched_option_logits(
                        inner, batch_tails, work_cache, option_ids
                    )
            else:
                option_logits = _prefill_batched_option_logits(
                    inner, batch_tails, work_cache, option_ids
                )
            table = np.asarray(option_logits.tolist(), dtype=np.float64)
            for row, idx in enumerate(indices):
                count = counts[idx]
                merged = np.full(count, -np.inf, dtype=np.float64)
                for owner in range(count):
                    for col in col_slices[owner][0]:
                        merged[owner] = np.logaddexp(merged[owner], table[row, col])
                if not np.isfinite(merged).any():
                    results[idx] = None
                    continue
                weights = np.exp(merged - merged[np.isfinite(merged)].max())
                results[idx] = (weights / weights.sum()).tolist()
        return results

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "segments": len(self._segments),
                "bytes": self.nbytes,
                "max_bytes": self.max_bytes,
                "max_disk_bytes": self.max_disk_bytes,
                "hits": self.hits,
                "misses": self.misses,
            }
