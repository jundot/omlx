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

SINK_SKIP = 16
RECENT_TOKENS = 512
SPAN_PRE = 32
SPAN_POST = 160
HOT_REPEATS = 2
HOT_TOP_K = 2
SCORE_GATE = 0.015
INITIAL_SCORE_TOKENS = 4
ROLLING_INTERVAL = 32
GATED_INTERVAL = 48
LOW_ACC_COOLDOWN = 16
PEAK_MOVE_THRESHOLD = 128
MAX_QUERY_TOKENS = 8
MAX_GEN_HISTORY = 256

_CAPTURE_LOCAL = threading.local()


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
        self._wq_chunks: list[mx.array] = []
        self._sc_chunks: list[mx.array] = []
        self._bi_chunks: list[mx.array] = []
        self._merged: tuple[mx.array, mx.array, mx.array] | None = None
        self.dtype = mx.bfloat16
        self.total_len = 0

    def append(self, projected: mx.array) -> None:
        """Quantize and append a ``(1, L, H)`` projected context chunk."""
        if int(projected.shape[1]) == 0:
            return
        self.dtype = projected.dtype
        wq, sc, bi = mx.quantize(
            projected[0], group_size=self.group_size, bits=self.bits
        )
        mx.eval(wq, sc, bi)
        self._wq_chunks.append(wq)
        self._sc_chunks.append(sc)
        self._bi_chunks.append(bi)
        self.total_len += int(projected.shape[1])
        self._merged = None

    def _merge(self) -> tuple[mx.array, mx.array, mx.array]:
        if self._merged is None:
            if len(self._wq_chunks) == 1:
                wq, sc, bi = self._wq_chunks[0], self._sc_chunks[0], self._bi_chunks[0]
            else:
                wq = mx.concatenate(self._wq_chunks, axis=0)
                sc = mx.concatenate(self._sc_chunks, axis=0)
                bi = mx.concatenate(self._bi_chunks, axis=0)
                mx.eval(wq, sc, bi)
            self._merged = (wq, sc, bi)
            self._wq_chunks.clear()
            self._sc_chunks.clear()
            self._bi_chunks.clear()
        return self._merged

    def gather(self, indices: Sequence[int]) -> mx.array:
        """Gather and dequantize ``indices`` into a ``(1, len(indices), H)`` tensor."""
        wq, sc, bi = self._merge()
        idx = mx.array(indices, dtype=mx.int32)
        rows = mx.dequantize(
            wq[idx],
            sc[idx],
            bi[idx],
            group_size=self.group_size,
            bits=self.bits,
            dtype=self.dtype,
        )
        return rows[None, :, :]

    def nbytes(self) -> int:
        if self.total_len == 0:
            return 0
        wq, sc, bi = self._merge()
        return int(wq.nbytes + sc.nbytes + bi.nbytes)


def _row_slice_bounds(layer_cache, row_idx: int, prompt_len: int) -> tuple[int, int]:
    left_pad = getattr(layer_cache, "left_padding", None)
    pad = 0
    if left_pad is not None:
        val = left_pad[row_idx]
        pad = int(val.item()) if hasattr(val, "item") else int(val)
    return pad, pad + prompt_len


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

    ``queries`` holds ``(1, n_heads, nq, head_dim)`` tensors (already post-norm).
    Supports MLX ``QuantizedKVCache`` (fused ``quantized_matmul``), oMLX
    ``Affine8KVCache`` / ``Affine4KVCache`` / ``TurboQuantKVCache`` (rotated
    keys via ``key_codec``), and plain ``KVCache`` / ``BatchKVCache``.
    """
    if not queries or prompt_len <= 0 or layer_cache is None:
        return None
    q_stack = mx.concatenate(list(queries), axis=2)[0]  # (n_heads, nq, D)
    nq = int(q_stack.shape[1])
    if nq > MAX_QUERY_TOKENS:
        q_stack = q_stack[:, -MAX_QUERY_TOKENS:, :]
        nq = MAX_QUERY_TOKENS
    head_dim = int(q_stack.shape[-1])
    scale = head_dim**-0.5
    start, end = _row_slice_bounds(layer_cache, row_idx, prompt_len)

    # Path 1: oMLX rotated caches (Affine8KVCache, Affine4KVCache, TurboQuantKVCache)
    key_codec = getattr(layer_cache, "key_codec", None)
    keys_state = getattr(layer_cache, "keys", None)
    if (
        key_codec is not None
        and hasattr(keys_state, "norms")
        and hasattr(keys_state, "indices")
    ):
        if (
            row_idx >= int(keys_state.norms.shape[0])
            or int(keys_state.norms.shape[2]) < end
        ):
            return None
        n_kv = int(keys_state.norms.shape[1])
        group = n_heads // n_kv
        state_cls = type(keys_state)
        sliced = state_cls(
            keys_state.norms[row_idx : row_idx + 1, :, start:end],
            keys_state.indices[row_idx : row_idx + 1, :, start:end, :],
        )
        k_rot = key_codec.dequantize_rotated(sliced, dtype=q_stack.dtype)[
            0
        ]  # (n_kv, prompt_len, D)
        q_sel = q_stack[mx.array(list(heads), dtype=mx.int32)][None]  # (1, nh, nq, D)
        q_rot = key_codec.prepare_queries(q_sel)[0]  # (nh, nq, D)
        head_probs = []
        for hi, h in enumerate(heads):
            kv_h = int(h) // group
            logits = (
                mx.matmul(
                    q_rot[hi].astype(mx.float32),
                    k_rot[kv_h].T.astype(mx.float32),
                )
                * scale
            )
            head_probs.append(mx.softmax(logits, axis=-1).mean(axis=0))
        all_probs = mx.stack(head_probs, axis=0).mean(axis=0)
        mx.eval(all_probs)
        return np.array(all_probs)

    # Path 2: MLX QuantizedKVCache (keys is a 3-tuple of (wq, scales, biases))
    if isinstance(keys_state, tuple) and len(keys_state) == 3:
        kq, sc, bi = keys_state
        if int(kq.shape[2]) < end:
            return None
        n_kv = int(kq.shape[1])
        group = n_heads // n_kv
        bits = int(getattr(layer_cache, "bits", 8))
        gs = int(getattr(layer_cache, "group_size", 64))
        by_kv: dict[int, list[int]] = {}
        for h in heads:
            by_kv.setdefault(int(h) // group, []).append(int(h))
        head_probs = []
        for kv_h, h_list in by_kv.items():
            q_sel = q_stack[mx.array(h_list, dtype=mx.int32)]  # (nh, nq, D)
            nh = len(h_list)
            q_2d = q_sel.reshape(nh * nq, head_dim)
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
            head_probs.append(probs.reshape(nh, nq, prompt_len).mean(axis=1))
        all_probs = mx.concatenate(head_probs, axis=0).mean(axis=0)
        mx.eval(all_probs)
        return np.array(all_probs)

    # Path 3: Plain KVCache / BatchKVCache (keys is an mx.array (B, n_kv, T, D))
    if isinstance(keys_state, mx.array):
        if int(keys_state.shape[2]) < end:
            return None
        n_kv = int(keys_state.shape[1])
        group = n_heads // n_kv
        k_row = keys_state[row_idx, :, start:end, :]  # (n_kv, prompt_len, D)
        head_probs = []
        for h in heads:
            kv_h = int(h) // group
            logits = (
                mx.matmul(
                    q_stack[int(h)].astype(mx.float32),
                    k_row[kv_h].T.astype(mx.float32),
                )
                * scale
            )
            head_probs.append(mx.softmax(logits, axis=-1).mean(axis=0))
        all_probs = mx.stack(head_probs, axis=0).mean(axis=0)
        mx.eval(all_probs)
        return np.array(all_probs)

    return None


def select_working_set(
    prompt_len: int,
    token_scores: np.ndarray,
    *,
    budget: int,
    recent: int = RECENT_TOKENS,
    pre: int = SPAN_PRE,
    post: int = SPAN_POST,
    hot_repeats: int = HOT_REPEATS,
    hot_top_k: int = HOT_TOP_K,
    score_gate: float = SCORE_GATE,
    sink_skip: int = SINK_SKIP,
) -> tuple[list[int] | None, int | None, float]:
    """Select distant spans + hot block + recent suffix via tokenizer-free NMS.

    Excludes the BOS sink prefix ``[:sink_skip]`` and the always-kept recent
    suffix ``[prompt_len - recent:]`` from both the near-rule check and peak
    ranking so echoed question tokens cannot suppress distant retrieval.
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
    if best_pos >= prompt_len - budget:
        return None, best_pos, best_score

    work = token_scores.copy()
    work[:sink_skip] = -1.0
    work[recent_start:] = -1.0

    span_w = pre + post
    max_spans = max(1, (budget - recent - hot_repeats * hot_top_k * span_w) // span_w)
    spans: list[tuple[float, int, int, int]] = []
    for _ in range(max_spans):
        pk = int(np.argmax(work))
        val = float(work[pk])
        if val <= 0.0:
            break
        a = max(sink_skip, pk - pre)
        b = min(recent_start, pk + post)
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
    if top_hot and hot_repeats > 0:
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
    contiguous: bool = True
    recent_q: list[mx.array] = field(default_factory=list)
    active_peak: int | None = None
    last_score_at: int = 0
    last_was_gated: bool = False
    consecutive_low_acc: int = 0
    gen_count: int = 0
    rebuilds: int = 0


def _install_query_hook(attn_cls: type) -> None:
    if getattr(attn_cls, "_omlx_freelong_hooked", False):
        return
    orig_call = attn_cls.__call__

    def hooked(self, x, mask=None, cache=None):
        box = getattr(_CAPTURE_LOCAL, "box", None)
        if (
            box is not None
            and getattr(self, "_omlx_freelong_layer", False)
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
            box.append((q.transpose(0, 2, 1, 3), packed_rows.current()))
        return orig_call(self, x, mask=mask, cache=cache)

    attn_cls.__call__ = hooked
    attn_cls._omlx_freelong_hooked = True


class FreeLongController:
    """Manages per-request Q4 context stores and retrieval-driven ring rebuilds."""

    def __init__(
        self,
        target_model,
        layer_idx: int,
        heads: tuple[int, ...],
        *,
        window: int,
    ):
        lm = getattr(target_model, "language_model", target_model)
        inner = getattr(lm, "model", lm)
        attn = inner.layers[layer_idx].self_attn
        _install_query_hook(type(attn))
        attn._omlx_freelong_layer = True

        self.layer_idx = int(layer_idx)
        self.heads = tuple(int(h) for h in heads)
        self.n_heads = int(attn.n_heads)
        self.window = int(window)
        self._by_request: dict[str, _RequestState] = {}
        self._by_uid: dict[object, _RequestState] = {}
        self._last_verify_q: tuple[mx.array, object] | None = None

    def has_active_rows(self) -> bool:
        return bool(self._by_uid)

    @contextmanager
    def capture_queries(self):
        """Capture post-norm queries on the retrieval layer during a verify call."""
        if not self._by_uid:
            yield
            return
        box: list[tuple[mx.array, object]] = []
        prev = getattr(_CAPTURE_LOCAL, "box", None)
        _CAPTURE_LOCAL.box = box
        try:
            yield
        finally:
            _CAPTURE_LOCAL.box = prev
            self._last_verify_q = box[-1] if box else None

    def start_request(
        self, request_id: str, prompt_len: int, *, start: int = 0
    ) -> None:
        if prompt_len - start <= self.window:
            return
        self._by_request[request_id] = _RequestState(
            store=Q4ContextStore(),
            base_pos=int(start),
            prompt_len=int(prompt_len),
        )

    def append_request(
        self, request_id: str, projected: mx.array, position: int | None
    ) -> None:
        req = self._by_request.get(request_id)
        if req is None or not req.contiguous:
            return
        expected = req.base_pos + req.store.total_len
        if position is not None and int(position) != expected:
            req.contiguous = False
            self._by_request.pop(request_id, None)
            return
        req.store.append(projected)

    def bind_uid(self, request_id: str, uid) -> None:
        req = self._by_request.pop(request_id, None)
        if req is None:
            return
        # Prefill may leave the last prompt token for BatchGenerator.insert.
        if not req.contiguous or req.store.total_len <= self.window:
            return
        req.prompt_len = req.base_pos + req.store.total_len
        self._by_uid[uid] = req

    def release_request(self, request_id: str) -> None:
        self._by_request.pop(request_id, None)

    def release(self, uids: Sequence[object]) -> None:
        for uid in uids:
            self._by_uid.pop(uid, None)

    def reset_rows(self) -> None:
        self._by_uid.clear()
        self._last_verify_q = None

    def clear(self) -> None:
        self._by_request.clear()
        self._by_uid.clear()
        self._last_verify_q = None

    def record_committed(self, uid, count: int, row_idx: int = 0) -> None:
        """Record committed tokens and their captured queries for ``uid``."""
        req = self._by_uid.get(uid)
        if req is None or count <= 0:
            return
        req.gen_count += int(count)
        req.consecutive_low_acc = (req.consecutive_low_acc + 1) if count <= 2 else 0
        captured = self._last_verify_q
        if captured is None:
            return
        q_batch, layout = captured
        q_row = None
        if layout is not None and row_idx < int(layout.requests):
            start = int(layout.first[row_idx].item())
            avail = int(layout.counts[row_idx].item())
            take = min(int(count), avail)
            if take > 0:
                q_row = q_batch[0:1, :, start : start + take, :]
        elif row_idx < int(q_batch.shape[0]):
            take = min(int(count), int(q_batch.shape[2]))
            if take > 0:
                q_row = q_batch[row_idx : row_idx + 1, :, :take, :]
        if q_row is not None:
            req.recent_q.append(q_row)
            total = sum(int(q.shape[2]) for q in req.recent_q)
            while (
                len(req.recent_q) > 1
                and total - int(req.recent_q[0].shape[2]) >= MAX_QUERY_TOKENS
            ):
                total -= int(req.recent_q.pop(0).shape[2])

    def _should_score(self, req: _RequestState) -> bool:
        if not req.recent_q:
            return False
        if req.last_score_at == 0:
            return req.gen_count >= INITIAL_SCORE_TOKENS
        since = req.gen_count - req.last_score_at
        if req.last_was_gated:
            return since >= GATED_INTERVAL
        return since >= ROLLING_INTERVAL or (
            req.consecutive_low_acc >= 2 and since >= LOW_ACC_COOLDOWN
        )

    def wants_score(self, uid) -> bool:
        """Whether ``uid`` is due for retrieval scoring on the next draft call."""
        req = self._by_uid.get(uid)
        return req is not None and self._should_score(req)

    def maybe_rebuild(
        self,
        uid,
        gen_batch,
        history: Sequence[mx.array],
        ring_slots: int,
        pending_len: int,
    ) -> mx.array | None:
        """Score cached keys if due and return a rebuilt context prefix, or None."""
        req = self._by_uid.get(uid)
        if req is None or not self._should_score(req):
            return None
        caches = getattr(gen_batch, "prompt_cache", None)
        if not caches or self.layer_idx >= len(caches):
            return None
        cache_row = getattr(gen_batch, "_omlx_cache_row", None)
        if cache_row is not None:
            row_idx = int(cache_row)
        else:
            uids = getattr(gen_batch, "uids", None)
            if uids is None:
                row_idx = 0
            else:
                try:
                    row_idx = list(uids).index(uid)
                except ValueError:
                    return None

        req.last_score_at = req.gen_count
        scores = score_cached_keys(
            req.recent_q,
            caches[self.layer_idx],
            row_idx=row_idx,
            prompt_len=req.prompt_len,
            heads=self.heads,
            n_heads=self.n_heads,
        )
        if scores is None:
            return None

        keep_gen = None
        gen_len = 0
        if history:
            all_gen = (
                history[0]
                if len(history) == 1
                else mx.concatenate(list(history), axis=1)
            )
            take_gen = min(MAX_GEN_HISTORY, int(all_gen.shape[1]))
            if take_gen > 0:
                keep_gen = all_gen[:, -take_gen:, :]
                gen_len = take_gen

        budget = max(
            RECENT_TOKENS + SPAN_PRE + SPAN_POST, ring_slots - pending_len - gen_len
        )
        indices, peak_pos, _ = select_working_set(
            req.prompt_len,
            scores,
            budget=budget,
            sink_skip=max(SINK_SKIP, req.base_pos),
        )
        req.last_was_gated = indices is None
        if indices is None or peak_pos is None:
            return None
        if (
            req.active_peak is not None
            and abs(peak_pos - req.active_peak) <= PEAK_MOVE_THRESHOLD
        ):
            return None

        store_indices = [i - req.base_pos for i in indices] if req.base_pos else indices
        ws_prompt = req.store.gather(store_indices)
        rebuilt = (
            mx.concatenate([ws_prompt, keep_gen.astype(ws_prompt.dtype)], axis=1)
            if keep_gen is not None
            else ws_prompt
        )
        req.active_peak = peak_pos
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
