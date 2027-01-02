# SPDX-License-Identifier: Apache-2.0
"""Training-free long-context retrieval for DFlash drafters (FreeLong-Q4).

When a prompt exceeds a DFlash drafter's sliding window, distant tokens are
dropped from the drafter ring and speculative acceptance falls whenever the
target references them. This module keeps a 4-bit quantized copy of the
drafter's post-projection context (``~3.66 KB/token`` at ``H=6656``) during
prefill, scores the target's cached keys on four calibrated retrieval heads
of one global-attention layer, and rebuilds the drafter ring with the
highest-scoring distant spans placed right before the recent suffix.
"""

from __future__ import annotations

import bisect
import logging
import threading
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from ...patches.mlx_lm_mtp import packed_rows

logger = logging.getLogger(__name__)

# Calibrated retrieval heads per (language model_type, layer count):
# (global_layer_idx, (q_head_0, ...)).
RETRIEVAL_HEADS: dict[tuple[str, int], tuple[int, tuple[int, ...]]] = {
    ("muse_glimmer_text", 52): (27, (8, 11, 28, 2)),
}

STORE_BITS = 4
STORE_GROUP_SIZE = 64
MAX_STORE_BYTES = 1 << 30
SCORE_CHUNK = 16384

SINK_SKIP = 16
RECENT_TOKENS = 256
SPAN_WIDTH = 384
SPAN_MARGIN = 64
HOT_REPEATS = 1
HOT_TOP_K = 1
SCORE_GATE = 0.015
INITIAL_SCORE_TOKENS = 4
ROLLING_INTERVAL = 32
GATED_INTERVAL = 16
MAX_GATED_INTERVAL = 384
LOW_ACC_COOLDOWN = 16
MAX_QUERY_TOKENS = 8
MAX_GEN_HISTORY = 256

_CAPTURE_LOCAL = threading.local()

_CapturedVerify = tuple[mx.array, packed_rows.RowLayout | None]
_DeferredQuery = tuple[mx.array, packed_rows.RowLayout, int, int]


def retrieval_spec(target_model) -> tuple[int, tuple[int, ...]] | None:
    """Return ``(layer_idx, heads)`` for a calibrated target model, or None."""
    lm = getattr(target_model, "language_model", target_model)
    model_type = getattr(lm, "model_type", None)
    inner = getattr(lm, "model", lm)
    layers = getattr(inner, "layers", None)
    if not model_type or not layers:
        return None
    spec = RETRIEVAL_HEADS.get((str(model_type), len(layers)))
    if spec is None or spec[0] >= len(layers):
        return None
    return spec


class Q4ContextStore:
    """Chunked 4-bit quantized store of post-``fc`` DFlash context rows."""

    def __init__(
        self,
        *,
        bits: int = STORE_BITS,
        group_size: int = STORE_GROUP_SIZE,
    ):
        self.bits = int(bits)
        self.group_size = int(group_size)
        self._chunks: list[tuple[mx.array, mx.array, mx.array]] = []
        self._offsets: list[int] = []
        self.dtype = mx.bfloat16
        self.total_len = 0
        self.bytes_used = 0

    def append(self, projected: mx.array) -> bool:
        """Quantize and append a ``(1, L, H)`` projected context chunk."""
        length = int(projected.shape[1])
        if length == 0 or int(projected.shape[-1]) % self.group_size != 0:
            return False
        self.dtype = projected.dtype
        wq, sc, bi = mx.quantize(
            projected[0], group_size=self.group_size, bits=self.bits
        )
        mx.eval(wq, sc, bi)
        self._offsets.append(self.total_len)
        self._chunks.append((wq, sc, bi))
        self.total_len += length
        self.bytes_used += int(wq.nbytes + sc.nbytes + bi.nbytes)
        return True

    def gather(self, indices: Sequence[int]) -> mx.array:
        """Gather and dequantize ``indices`` into a ``(1, len(indices), H)`` tensor."""
        if not indices or self.total_len == 0:
            return mx.zeros((1, 0, 0), dtype=self.dtype)
        by_chunk: dict[int, list[tuple[int, int]]] = {}
        for out_pos, tok_idx in enumerate(indices):
            ci = bisect.bisect_right(self._offsets, tok_idx) - 1
            by_chunk.setdefault(ci, []).append((out_pos, tok_idx - self._offsets[ci]))
        if len(by_chunk) == 1:
            ci, pairs = next(iter(by_chunk.items()))
            wq, sc, bi = self._chunks[ci]
            local = mx.array([p[1] for p in pairs], dtype=mx.int32)
            rows = mx.dequantize(
                wq[local],
                sc[local],
                bi[local],
                group_size=self.group_size,
                bits=self.bits,
                dtype=self.dtype,
            )
            return rows[None, :, :]
        parts: list[mx.array] = []
        order: list[int] = []
        for ci, pairs in by_chunk.items():
            wq, sc, bi = self._chunks[ci]
            local = mx.array([p[1] for p in pairs], dtype=mx.int32)
            parts.append(
                mx.dequantize(
                    wq[local],
                    sc[local],
                    bi[local],
                    group_size=self.group_size,
                    bits=self.bits,
                    dtype=self.dtype,
                )
            )
            order.extend(p[0] for p in pairs)
        joined = mx.concatenate(parts, axis=0)
        inv = [0] * len(order)
        for src, dst in enumerate(order):
            inv[dst] = src
        return joined[mx.array(inv, dtype=mx.int32)][None, :, :]


def _row_slice_bounds(
    layer_cache, row_idx: int, prompt_len: int
) -> tuple[int, int] | None:
    if row_idx < 0:
        return None
    left_pad = getattr(layer_cache, "left_padding", None)
    pad = 0
    if left_pad is not None:
        if row_idx >= len(left_pad):
            return None
        pad = int(left_pad[row_idx])
    return pad, pad + prompt_len


def _raw_keys(layer_cache):
    """Read cached keys without triggering deferred BatchKVCache realignment."""
    cache_dict = getattr(layer_cache, "__dict__", ())
    if "_keys" in cache_dict:
        raw = layer_cache._keys
        rows = getattr(layer_cache, "_rows", None)
        return raw[:rows] if (raw is not None and rows is not None) else raw
    return getattr(layer_cache, "keys", None)


def _group_heads(heads: Sequence[int], n_heads: int, n_kv: int) -> dict[int, list[int]]:
    group = n_heads // n_kv
    by_kv: dict[int, list[int]] = {}
    for pos, h in enumerate(heads):
        by_kv.setdefault(int(h) // group, []).append(pos)
    return by_kv


def _score_dense_chunks(
    q_sel: mx.array,
    by_kv: dict[int, list[int]],
    chunk_fn,
    start: int,
    end: int,
    scale: float,
) -> np.ndarray:
    nh, nq, head_dim = (int(x) for x in q_sel.shape)
    prompt_len = end - start
    # Stream K in SCORE_CHUNK slices so transient dequantized K stays small.
    by_kv_chunks: dict[int, list[mx.array]] = {kv_h: [] for kv_h in by_kv}
    for c_start in range(start, end, SCORE_CHUNK):
        c_end = min(end, c_start + SCORE_CHUNK)
        k_chunk = chunk_fn(c_start, c_end)
        for kv_h, pos_list in by_kv.items():
            q_g = q_sel[mx.array(pos_list, dtype=mx.int32)]
            q_2d = q_g.reshape(len(pos_list) * nq, head_dim).astype(k_chunk.dtype)
            lg = (mx.matmul(q_2d, k_chunk[kv_h].T) * scale).astype(mx.float32)
            by_kv_chunks[kv_h].append(lg)
        del k_chunk
    head_probs = []
    for kv_h, pos_list in by_kv.items():
        chunks = by_kv_chunks[kv_h]
        full_lg = chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=-1)
        probs = mx.softmax(full_lg, axis=-1)
        head_probs.append(probs.reshape(len(pos_list), nq, prompt_len).mean(axis=1))
    all_probs = mx.concatenate(head_probs, axis=0).mean(axis=0)
    mx.eval(all_probs)
    return np.array(all_probs)


def score_cached_keys(
    queries: Sequence[mx.array],
    layer_cache,
    *,
    row_idx: int,
    prompt_len: int,
    heads: Sequence[int],
    n_heads: int,
) -> np.ndarray | None:
    """Score prompt positions ``[0, prompt_len)`` from cached keys and recent queries.

    ``queries`` holds ``(1, nh, nq, head_dim)`` tensors where ``nh`` is either
    ``len(heads)`` (pre-sliced retrieval heads) or ``n_heads``.
    Supports oMLX ``Affine8KVCache`` / ``Affine4KVCache`` / ``TurboQuantKVCache``,
    MLX ``QuantizedKVCache`` (fused ``quantized_matmul``), and plain ``KVCache`` /
    ``BatchKVCache`` without mutating deferred-realignment state.
    """
    if not queries or prompt_len <= 0 or layer_cache is None:
        return None
    bounds = _row_slice_bounds(layer_cache, row_idx, prompt_len)
    if bounds is None:
        return None
    start, end = bounds

    q_stack = mx.concatenate(list(queries), axis=2)[0]
    nq = int(q_stack.shape[1])
    if nq > MAX_QUERY_TOKENS:
        q_stack = q_stack[:, -MAX_QUERY_TOKENS:, :]
        nq = MAX_QUERY_TOKENS
    if int(q_stack.shape[0]) == len(heads):
        q_sel = q_stack
    else:
        q_sel = q_stack[mx.array(list(heads), dtype=mx.int32)]
    head_dim = int(q_sel.shape[-1])
    scale = head_dim**-0.5

    keys_state = _raw_keys(layer_cache)
    if keys_state is None:
        return None

    key_codec = getattr(layer_cache, "key_codec", None)
    norms = getattr(keys_state, "norms", None)
    indices_arr = getattr(keys_state, "indices", None)
    if key_codec is not None and norms is not None and indices_arr is not None:
        if row_idx >= int(norms.shape[0]) or int(norms.shape[2]) < end:
            return None
        n_kv = int(norms.shape[1])
        by_kv = _group_heads(heads, n_heads, n_kv)
        state_cls = type(keys_state)
        dequant_rot = getattr(key_codec, "dequantize_rotated", None)
        if callable(dequant_rot):
            q_rot = key_codec.prepare_queries(q_sel[None])[0]
            return _score_dense_chunks(
                q_rot,
                by_kv,
                lambda a, b: dequant_rot(
                    state_cls(
                        norms[row_idx : row_idx + 1, :, a:b],
                        indices_arr[row_idx : row_idx + 1, :, a:b, :],
                    ),
                    dtype=q_sel.dtype,
                )[0],
                start,
                end,
                scale,
            )
        dequant_plain = getattr(key_codec, "dequantize", None)
        if callable(dequant_plain):
            return _score_dense_chunks(
                q_sel,
                by_kv,
                lambda a, b: dequant_plain(
                    state_cls(
                        norms[row_idx : row_idx + 1, :, a:b],
                        indices_arr[row_idx : row_idx + 1, :, a:b, :],
                    )
                ).astype(q_sel.dtype)[0],
                start,
                end,
                scale,
            )
        return None

    if isinstance(keys_state, tuple) and len(keys_state) == 3:
        kq, sc, bi = keys_state
        if row_idx >= int(kq.shape[0]) or int(kq.shape[2]) < end:
            return None
        n_kv = int(kq.shape[1])
        by_kv = _group_heads(heads, n_heads, n_kv)
        bits = int(layer_cache.bits)
        gs = int(layer_cache.group_size)
        head_probs = []
        for kv_h, pos_list in by_kv.items():
            q_g = q_sel[mx.array(pos_list, dtype=mx.int32)]
            q_2d = q_g.reshape(len(pos_list) * nq, head_dim).astype(sc.dtype)
            logits = (
                mx.quantized_matmul(
                    q_2d,
                    kq[row_idx, kv_h, start:end, :],
                    sc[row_idx, kv_h, start:end, :],
                    bi[row_idx, kv_h, start:end, :],
                    transpose=True,
                    group_size=gs,
                    bits=bits,
                )
                * scale
            )
            probs = mx.softmax(logits.astype(mx.float32), axis=-1)
            head_probs.append(probs.reshape(len(pos_list), nq, prompt_len).mean(axis=1))
        all_probs = mx.concatenate(head_probs, axis=0).mean(axis=0)
        mx.eval(all_probs)
        return np.array(all_probs)

    if isinstance(keys_state, mx.array):
        if row_idx >= int(keys_state.shape[0]) or int(keys_state.shape[2]) < end:
            return None
        n_kv = int(keys_state.shape[1])
        by_kv = _group_heads(heads, n_heads, n_kv)
        return _score_dense_chunks(
            q_sel,
            by_kv,
            lambda a, b: keys_state[row_idx, :, a:b, :],
            start,
            end,
            scale,
        )

    return None


def select_working_set(
    prompt_len: int,
    token_scores: np.ndarray,
    *,
    budget: int,
    recent: int = RECENT_TOKENS,
    span_width: int = SPAN_WIDTH,
    hot_repeats: int = HOT_REPEATS,
    hot_top_k: int = HOT_TOP_K,
    score_gate: float = SCORE_GATE,
    sink_skip: int = SINK_SKIP,
    check_near: bool = True,
) -> tuple[list[int] | None, int | None, float]:
    """Select distant spans + hot block + recent suffix via tokenizer-free NMS.

    Excludes the BOS sink prefix ``[:sink_skip]`` and the always-kept recent
    suffix ``[prompt_len - recent:]`` from both the near-rule check and peak
    ranking so echoed question tokens cannot suppress distant retrieval. Each
    span aligns to the highest score-mass window covering its peak so both
    causal end-of-block peaks and start-of-block peaks keep the full block.
    Returns ``(indices_or_None, primary_peak_pos, max_body_score)``.
    """
    if prompt_len <= budget:
        return None, None, 0.0
    recent_start = max(sink_skip, prompt_len - recent)
    body = token_scores[sink_skip:recent_start]
    if body.size == 0:
        return None, None, 0.0

    best_rel = int(np.argmax(body))
    best_pos = sink_skip + best_rel
    best_score = float(body[best_rel])

    if best_score < score_gate:
        return None, best_pos, best_score
    if check_near and best_pos >= prompt_len - budget:
        return None, best_pos, best_score

    work = token_scores.copy()
    work[:sink_skip] = -1.0
    work[recent_start:] = -1.0

    eff_w = min(span_width, recent_start - sink_skip)
    max_spans = max(1, (budget - recent - hot_repeats * hot_top_k * eff_w) // eff_w)
    spans: list[tuple[float, int, int, int]] = []
    for _ in range(max_spans):
        pk = int(np.argmax(work))
        val = float(work[pk])
        if val <= 0.0:
            break
        cs = np.concatenate(([0.0], np.cumsum(np.maximum(work, 0.0))))
        margin = min(SPAN_MARGIN, eff_w // 4)
        lo_a = max(sink_skip, pk - eff_w + 1 + margin)
        hi_a = min(pk - margin, recent_start - eff_w)
        if lo_a > hi_a:
            lo_a = max(sink_skip, pk - eff_w + 1)
            hi_a = min(pk, recent_start - eff_w)
        win_sums = cs[lo_a + eff_w : hi_a + eff_w + 1] - cs[lo_a : hi_a + 1]
        center = max(lo_a, min(hi_a, pk - eff_w // 2))
        tied = np.flatnonzero(win_sums >= float(win_sums.max()) - 1e-7)
        a = lo_a + int(tied[int(np.argmin(np.abs((lo_a + tied) - center)))])
        b = a + eff_w
        spans.append((val, pk, a, b))
        work[a:b] = -1.0

    if not spans:
        return None, best_pos, best_score

    top_hot = spans[:hot_top_k] if hot_repeats > 0 else []
    chosen = sorted((a, b) for _, _, a, b in spans)
    merged: list[tuple[int, int]] = []
    for a, b in chosen:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))

    indices: list[int] = []
    for a, b in merged:
        indices.extend(range(a, b))
    if top_hot:
        hot_ordered = sorted((a, b) for _, _, a, b in top_hot)
        for _ in range(hot_repeats):
            for a, b in hot_ordered:
                indices.extend(range(a, b))
    indices.extend(range(recent_start, prompt_len))
    return indices[-budget:], best_pos, best_score


@dataclass
class _RequestState:
    store: Q4ContextStore
    base_pos: int = 0
    prompt_len: int = 0
    recent_q: list[mx.array | _DeferredQuery] = field(default_factory=list)
    spans_until: list[tuple[int, int, int]] = field(default_factory=list)
    last_score_at: int = 0
    gated_interval: int = 0
    consecutive_low_acc: int = 0
    gen_count: int = 0
    rebuilds: int = 0


def _covered_spans(
    indices: Sequence[int], limit: int, end: int
) -> list[tuple[int, int, int]]:
    runs: list[tuple[int, int, int]] = []
    i = 0
    while i < len(indices) and indices[i] < limit:
        j = i + 1
        while j < len(indices) and indices[j] == indices[j - 1] + 1:
            j += 1
        runs.append(
            (indices[i], min(indices[j - 1] + 1, limit), end - len(indices) + i + 1)
        )
        i = j
    return runs


def _install_query_hook(attn_cls: type) -> None:
    if getattr(attn_cls, "_omlx_freelong_hooked", False):
        return
    orig_call = attn_cls.__call__

    def hooked(self, x, mask=None, cache=None):
        box = getattr(_CAPTURE_LOCAL, "box", None)
        head_idx = getattr(self, "_omlx_freelong_heads", None)
        if (
            box is not None
            and head_idx is not None
            and x.ndim == 3
            and int(x.shape[1]) <= 128
        ):
            batch, length, _ = x.shape
            q = self.q_proj(x).reshape(batch, length, self.n_heads, self.head_dim)
            qk_norm = getattr(self, "qk_norm", None)
            if qk_norm is not None:
                q = qk_norm(q)
            scale_factor = getattr(self, "qk_scale_factor", None)
            if scale_factor is not None:
                q = (q.astype(mx.float32) * scale_factor).astype(q.dtype)
            q_sel = q.transpose(0, 2, 1, 3)[:, head_idx, :, :]
            box.append((mx.contiguous(q_sel), packed_rows.current()))
        return orig_call(self, x, mask=mask, cache=cache)

    attn_cls.__call__ = hooked
    attn_cls._omlx_freelong_hooked = True


def _cache_batch_size(layer_cache) -> int | None:
    keys_state = _raw_keys(layer_cache)
    if keys_state is None:
        return None
    norms = getattr(keys_state, "norms", None)
    if norms is not None:
        return int(norms.shape[0])
    if isinstance(keys_state, tuple) and len(keys_state) == 3:
        return int(keys_state[0].shape[0])
    if isinstance(keys_state, mx.array):
        return int(keys_state.shape[0])
    return None


def _resolve_queries(entries: Sequence[mx.array | _DeferredQuery]) -> list[mx.array]:
    resolved: list[mx.array] = []
    for item in entries:
        if isinstance(item, mx.array):
            resolved.append(item)
            continue
        q_batch, layout, row_idx, count = item
        if row_idx >= int(layout.requests):
            continue
        start = int(layout.first[row_idx])
        avail = int(layout.counts[row_idx])
        take = min(count, avail)
        if take > 0:
            resolved.append(mx.contiguous(q_batch[0:1, :, start : start + take, :]))
    return resolved


class FreeLongController:
    """Manages per-request Q4 context stores and retrieval-driven ring rebuilds."""

    def __init__(
        self,
        target_model,
        layer_idx: int,
        heads: tuple[int, ...],
        *,
        window: int,
        max_store_bytes: int = MAX_STORE_BYTES,
    ):
        lm = getattr(target_model, "language_model", target_model)
        inner = getattr(lm, "model", lm)
        attn = inner.layers[layer_idx].self_attn
        _install_query_hook(type(attn))
        self._attn = attn
        self.layer_idx = int(layer_idx)
        self.heads = tuple(int(h) for h in heads)
        self._attn._omlx_freelong_heads = mx.array(list(self.heads), dtype=mx.int32)
        self.n_heads = int(attn.n_heads)
        self.window = int(window)
        self.max_store_bytes = int(max_store_bytes)
        self._by_request: dict[str, _RequestState] = {}
        self._by_uid: dict[object, _RequestState] = {}
        self._pending_q: dict[
            object, list[tuple[mx.array, packed_rows.RowLayout | None, int]]
        ] = {}
        self._last_verify_q: _CapturedVerify | None = None

    def detach(self) -> None:
        """Clear retrieval hook marker and release all stored contexts."""
        self._attn._omlx_freelong_heads = None
        self.clear()

    def has_active_rows(self) -> bool:
        return bool(self._by_uid)

    def is_capturing(self, request_id: str) -> bool:
        """Whether ``request_id`` is streaming prefill chunks into FreeLong."""
        return request_id in self._by_request

    def _total_store_bytes(self) -> int:
        return sum(r.store.bytes_used for r in self._by_request.values()) + sum(
            r.store.bytes_used for r in self._by_uid.values()
        )

    @contextmanager
    def capture_queries(
        self, uids: Sequence[object] | None = None, *, replace: bool = True
    ):
        """Capture post-norm queries on the retrieval layer during a verify call."""
        if not self._by_uid:
            yield
            return
        if uids is not None and not any(uid in self._by_uid for uid in uids):
            yield
            return
        box: list[_CapturedVerify] = []
        prev = getattr(_CAPTURE_LOCAL, "box", None)
        _CAPTURE_LOCAL.box = box
        try:
            yield
        finally:
            _CAPTURE_LOCAL.box = prev
            if box:
                q_sel, layout = box[-1]
                if uids is not None:
                    for pos, uid in enumerate(uids):
                        if uid not in self._by_uid:
                            continue
                        if replace:
                            self._pending_q[uid] = [(q_sel, layout, pos)]
                        else:
                            q_list = self._pending_q.setdefault(uid, [])
                            q_list.append((q_sel, layout, pos))
                            if len(q_list) > MAX_QUERY_TOKENS:
                                q_list.pop(0)
                else:
                    self._last_verify_q = (q_sel, layout)

    def start_request(
        self, request_id: str, prompt_len: int, *, start: int = 0
    ) -> None:
        """Begin capturing prefill chunks for a request exceeding ``window``."""
        if request_id in self._by_request or prompt_len - start <= self.window:
            return
        if self._total_store_bytes() >= self.max_store_bytes:
            return
        self._by_request[request_id] = _RequestState(
            store=Q4ContextStore(),
            base_pos=int(start),
            prompt_len=int(prompt_len),
        )

    def append_request(
        self, request_id: str, projected: mx.array, position: int | None
    ) -> tuple[int, bool] | None:
        """Append a prefill chunk; return ``(prompt_len, is_gap)`` on abort."""
        req = self._by_request.get(request_id)
        if req is None:
            return None
        expected = req.base_pos + req.store.total_len
        if position is not None and int(position) != expected:
            self._by_request.pop(request_id, None)
            return req.prompt_len, True
        if not req.store.append(projected):
            self._by_request.pop(request_id, None)
            return req.prompt_len, False
        if self._total_store_bytes() > self.max_store_bytes:
            self._by_request.pop(request_id, None)
            return req.prompt_len, False
        return None

    def bind_uid(self, request_id: str, uid) -> None:
        req = self._by_request.pop(request_id, None)
        if req is None or req.store.total_len <= self.window:
            return
        # Prefill may leave the last prompt token for BatchGenerator.insert.
        req.prompt_len = req.base_pos + req.store.total_len
        self._by_uid[uid] = req

    def release_request(self, request_id: str, uid=None) -> None:
        self._by_request.pop(request_id, None)
        if uid is not None:
            self._by_uid.pop(uid, None)
            self._pending_q.pop(uid, None)

    def release(self, uids: Sequence[object]) -> None:
        for uid in uids:
            self._by_uid.pop(uid, None)
            self._pending_q.pop(uid, None)

    def reset_rows(self) -> None:
        self._by_uid.clear()
        self._pending_q.clear()
        self._last_verify_q = None

    def clear(self) -> None:
        self._by_request.clear()
        self._by_uid.clear()
        self._pending_q.clear()
        self._last_verify_q = None

    def record_committed(self, uid, count: int, row_idx: int = 0) -> None:
        """Record committed tokens and their captured queries for ``uid``."""
        req = self._by_uid.get(uid)
        if req is None or count <= 0:
            return
        req.gen_count += int(count)
        req.consecutive_low_acc = (req.consecutive_low_acc + 1) if count <= 2 else 0
        queue = self._pending_q.get(uid)
        if queue:
            q_batch, layout, pos = queue.pop()
            if not queue:
                self._pending_q.pop(uid, None)
        elif self._last_verify_q is not None:
            q_batch, layout = self._last_verify_q
            pos = int(row_idx)
        else:
            return
        entry: mx.array | _DeferredQuery | None = None
        if layout is not None:
            if hasattr(layout, "parents") or getattr(layout, "path", None) is not None:
                # Tree verify layout: keep only the root anchor (always accepted).
                entry = mx.contiguous(q_batch[0:1, :, :1, :])
            elif int(layout.requests) == 1:
                take = min(int(count), int(layout.total))
                if take > 0:
                    entry = mx.contiguous(q_batch[0:1, :, :take, :])
            elif pos < int(layout.requests):
                # Defer reading lazy layout.first/counts until scoring runs.
                entry = (q_batch, layout, pos, int(count))
        elif pos < int(q_batch.shape[0]):
            take = min(int(count), int(q_batch.shape[2]))
            if take > 0:
                entry = mx.contiguous(q_batch[pos : pos + 1, :, :take, :])
        if entry is None:
            return
        req.recent_q.append(entry)
        while len(req.recent_q) > MAX_QUERY_TOKENS:
            req.recent_q.pop(0)

    def _should_score(self, req: _RequestState) -> bool:
        if not req.recent_q:
            return False
        if req.last_score_at == 0:
            return req.gen_count >= INITIAL_SCORE_TOKENS
        since = req.gen_count - req.last_score_at
        if req.gated_interval > 0:
            return since >= req.gated_interval
        return since >= ROLLING_INTERVAL or (
            req.consecutive_low_acc >= 2 and since >= LOW_ACC_COOLDOWN
        )

    def wants_score(self, uid) -> bool:
        """Whether ``uid`` is due for retrieval scoring on the next draft call."""
        req = self._by_uid.get(uid)
        return req is not None and self._should_score(req)

    def _resolve_cache_row(self, uid, gen_batch, layer_cache) -> int | None:
        batch_size = _cache_batch_size(layer_cache)
        if batch_size is None:
            return None
        if batch_size == 1:
            return 0
        cache_row = getattr(gen_batch, "_omlx_cache_row", None)
        if cache_row is not None:
            return int(cache_row) if 0 <= int(cache_row) < batch_size else None
        uids = getattr(gen_batch, "uids", None)
        if uids is None:
            return 0
        try:
            idx = list(uids).index(uid)
        except ValueError:
            return None
        return idx if idx < batch_size else None

    def maybe_rebuild(
        self,
        uid,
        gen_batch,
        history: Sequence[mx.array],
        ring_slots: int,
        pending_len: int,
        history_end: int | None = None,
        depth_sizer=None,
    ) -> mx.array | None:
        """Score cached keys if due and return a rebuilt context prefix, or None."""
        req = self._by_uid.get(uid)
        if req is None or not self._should_score(req):
            return None
        caches = getattr(gen_batch, "prompt_cache", None)
        if not caches or self.layer_idx >= len(caches):
            return None
        layer_cache = caches[self.layer_idx]
        row_idx = self._resolve_cache_row(uid, gen_batch, layer_cache)
        if row_idx is None:
            return None

        resolved_q = _resolve_queries(req.recent_q)
        if not resolved_q:
            return None
        req.recent_q = list(resolved_q[-MAX_QUERY_TOKENS:])
        req.last_score_at = req.gen_count
        # The live timer spans two draft reads. Keep the retrieval scan and
        # any rebuild out of the previous verify depth's cost sample.
        if depth_sizer is not None:
            depth_sizer.interrupt()

        scores = score_cached_keys(
            resolved_q,
            layer_cache,
            row_idx=row_idx,
            prompt_len=req.prompt_len,
            heads=self.heads,
            n_heads=self.n_heads,
        )
        if scores is None:
            return None

        keep_gen = None
        gen_len = 0
        # Only append post-prompt generated tokens from history (never duplicate prompt suffix).
        post_prompt = (
            max(0, int(history_end) - req.prompt_len)
            if history_end is not None
            else max(0, req.gen_count - pending_len)
        )
        if history and post_prompt > 0:
            all_hist = (
                history[0]
                if len(history) == 1
                else mx.concatenate(list(history), axis=1)
            )
            take_gen = min(MAX_GEN_HISTORY, post_prompt, int(all_hist.shape[1]))
            if take_gen > 0:
                keep_gen = all_hist[:, -take_gen:, :]
                gen_len = take_gen

        budget = ring_slots - pending_len - gen_len
        # Fit narrow windows (e.g. W=1024) even once MAX_GEN_HISTORY is full.
        span_w = SPAN_WIDTH if budget >= RECENT_TOKENS + SPAN_WIDTH else 256
        if budget < RECENT_TOKENS + span_w:
            return None

        generated = post_prompt + pending_len
        indices, peak_pos, _ = select_working_set(
            req.prompt_len,
            scores,
            budget=budget,
            span_width=span_w,
            sink_skip=max(SINK_SKIP, req.base_pos),
            check_near=False,
        )
        if indices is None:
            req.gated_interval = (
                GATED_INTERVAL
                if req.gated_interval == 0
                else min(MAX_GATED_INTERVAL, req.gated_interval * 2)
            )
            req.consecutive_low_acc = 0
            return None
        req.gated_interval = 0
        if peak_pos is not None and (
            (not req.rebuilds and req.prompt_len - peak_pos <= ring_slots - generated)
            or any(
                a <= peak_pos < b and generated < until + peak_pos - a
                for a, b, until in req.spans_until
            )
        ):
            req.consecutive_low_acc = 0
            return None

        store_indices = [i - req.base_pos for i in indices] if req.base_pos else indices
        ws_prompt = req.store.gather(store_indices)
        rebuilt = (
            mx.concatenate([ws_prompt, keep_gen.astype(ws_prompt.dtype)], axis=1)
            if keep_gen is not None
            else ws_prompt
        )
        req.spans_until = _covered_spans(
            indices, max(SINK_SKIP, req.prompt_len - RECENT_TOKENS), generated + budget
        )
        req.rebuilds += 1
        req.consecutive_low_acc = 0
        logger.info(
            "FreeLong rebuilt drafter ring: uid=%s prompt=%d peak=%d rebuilds=%d",
            uid,
            req.prompt_len,
            peak_pos,
            req.rebuilds,
        )
        return mx.contiguous(rebuilt)
