# SPDX-License-Identifier: Apache-2.0
"""Batched QSA decode and verification for left-padded sequences.

A batched decode step (or verify window) holds B left-padded sequences of L
query rows. Row ``(b, l)`` sees ``key_len`` tokens of its own sequence,
scores their ``key_len // ratio`` completed pooled blocks, keeps the top
``block_topk`` blocks plus the incomplete tail and attends those tokens:

* block scores: one simdgroup per pooled block reads each sequence's bf16
  block once and scores it for that sequence's rows and indexer heads in FP32
  (each lane sums its D/32 elements in order, then a fixed shuffle tree; heads
  reduce as the decode selection does: ReLU that keeps NaN, then a sum in head
  order, divided by sqrt(D)).
* selection: ``qsa_fast``'s radix selection (same tie order) writes each row's
  selected tokens in increasing order, then its tail tokens.
* attention: a threadgroup per (KV head, row, part) stages tiles of the
  selected K/V rows in threadgroup memory once for its grouped query heads and
  runs an online softmax over its part of the list; a second launch combines
  the parts in order.

Beyond the selector capacity, supported NAX devices use packed scoring
for multi-token windows and gather the selected K/V for masked SDPA.
"""

from __future__ import annotations

import math

import mlx.core as mx

from . import qsa_fast, qsa_verify

_KERNELS: dict[str, object] = {}
_SELECT_VALIDATED: set[tuple[int, int, int]] = set()
_SELECT_FAILED: set[tuple[int, int, int]] = set()
_SCORE_SIMDS = 8  # pooled blocks (simdgroups) per threadgroup
_SELECT_THREADS = qsa_fast._DECODE_SELECT_THREADS
_PARTS = 16  # parts of each row's token list, combined in order
_TILE = 8  # tokens per staged K/V tile

_SCORE_SOURCE = r"""
    // q: [B, H, L, D] strided, bank: [B, >= NMAX, D] strided, meta: [NMAX, blocks of each row].
    const uint lane = thread_index_in_simdgroup;
    const uint NMAX = uint(meta[0]);
    const uint j = threadgroup_position_in_grid.x * SIMDS + simdgroup_index_in_threadgroup;
    if (j >= NMAX) return;
    constexpr int PER = D / 32;
    const float div = divisor[0];
    for (int b = 0; b < B; ++b) {
        float k[PER];
        const device T* kp = bank + size_t(b) * bank_strides[0] + size_t(j) * bank_strides[1]
            + lane * PER * bank_strides[2];
        for (int t = 0; t < PER; ++t) k[t] = float(kp[t * bank_strides[2]]);
        for (int l = 0; l < L; ++l) {
            const int r = b * L + l;
            if (j >= uint(meta[1 + r])) {
                if (lane == 0) out[r * NMAX + j] = 0.0f;
                continue;
            }
            float total = 0.0f;
            for (int h = 0; h < H; ++h) {
                const device Q* qp = q + size_t(b) * q_strides[0] + h * q_strides[1]
                    + size_t(l) * q_strides[2] + lane * PER * q_strides[3];
                float acc = 0.0f;
                for (int t = 0; t < PER; ++t) acc = fma(float(qp[t * q_strides[3]]), k[t], acc);
                for (ushort sn = 16; sn >= 1; sn >>= 1) acc += simd_shuffle_down(acc, sn);
                total = (metal::isnan(acc) ? acc : (acc > 0.0f ? acc : 0.0f)) + total;
            }
            if (lane == 0) out[r * NMAX + j] = metal::precise::divide(total, div);
        }
    }
"""

_SELECT_PROLOGUE = r"""
    // block_scores: [rows, NMAX] FP32; meta: [W, (blocks, key_len) of each row].
    constexpr uint TG = 1024;
    const uint row = threadgroup_position_in_grid.y;
    const uint NMAX = uint(block_scores_shape[1]);
    const uint n = uint(meta[1 + row * 2]);
    const uint tail = uint(meta[2 + row * 2]) - n * uint(R);
    const device float* scores = block_scores + row * NMAX;
    device int* toks = tokens + row * uint(meta[0]);
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup atomic_uint hist[256];
    threadgroup uint decided[2];
    threadgroup uint sg_counts[PER][TG / 32];

    uint keys[PER];
    for (uint j = 0; j < PER; ++j) {
        const uint e = j * TG + tid;
        keys[j] = e < n ? qsa_order_key(scores[e]) : 0u;
    }
"""


def _select_source() -> str:
    epilogue = qsa_fast._DECODE_SELECT_TOKENS_EPILOGUE
    for old, new in (("tokens[", "toks["), ("uint(tail_in[0])", "tail")):
        assert old in epilogue
        epilogue = epilogue.replace(old, new)
    return _SELECT_PROLOGUE + qsa_fast._DECODE_SELECT_RADIX_CORE + epilogue


_ATTEND_SOURCE = r"""
    // TG (kv head, row, part), 32 x GQA threads: simdgroup g is query head
    // kvh * GQA + g, lane owns D/32 dims. Row (b, l) reads its sequence's K/V
    // from the left padding pads[b] on.
    constexpr int PD = D / 32;
    threadgroup T ks[TT * D];
    threadgroup T vs[TT * D];
    const int kvh = threadgroup_position_in_grid.x;
    const int row = threadgroup_position_in_grid.y;
    const int part = threadgroup_position_in_grid.z;
    const int b = row / L, l = row - b * L;
    const int g = simdgroup_index_in_threadgroup;
    const int lane = thread_index_in_simdgroup;
    const int tid = g * 32 + lane;
    const int nthreads = 32 * GQA;
    const int head = kvh * GQA + g;
    const int count = counts[row];
    const int per_part = (count + PARTS - 1) / PARTS;
    const int t0 = part * per_part;
    const int t1 = min(count, t0 + per_part);
    const float sc = scale[0];
    float q[PD];
    for (int i = 0; i < PD; ++i) {
        q[i] = sc * float(queries[b * queries_strides[0] + l * queries_strides[2]
            + head * queries_strides[1] + (lane * PD + i) * queries_strides[3]]);
    }
    float m = -INFINITY, s = 0.0f, o[PD];
    for (int i = 0; i < PD; ++i) o[i] = 0.0f;
    const device int* tl = tokens + row * tokens_shape[1];
    const device T* kbase = keys + b * keys_strides[0] + kvh * keys_strides[1]
        + long(pads[b]) * keys_strides[2];
    const device T* vbase = values + b * values_strides[0] + kvh * values_strides[1]
        + long(pads[b]) * values_strides[2];
    for (int base = t0; base < t1; base += TT) {
        const int nt = min(TT, t1 - base);
        for (int e = tid; e < nt * D; e += nthreads) {
            const int j = e / D, d = e - j * D;
            const long tok = tl[base + j];
            ks[e] = kbase[tok * keys_strides[2] + d * keys_strides[3]];
            vs[e] = vbase[tok * values_strides[2] + d * values_strides[3]];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scs[TT];
        float cm = m;
        for (int j = 0; j < nt; ++j) {
            float dot = 0.0f;
            for (int i = 0; i < PD; ++i) dot = fma(q[i], float(ks[j * D + lane * PD + i]), dot);
            scs[j] = simd_sum(dot);
            cm = max(cm, scs[j]);
        }
        const float f = fast::exp(m - cm);
        s *= f;
        for (int i = 0; i < PD; ++i) o[i] *= f;
        for (int j = 0; j < nt; ++j) {
            const float e = fast::exp(scs[j] - cm);
            s += e;
            for (int i = 0; i < PD; ++i) o[i] = fma(e, float(vs[j * D + lane * PD + i]), o[i]);
        }
        m = cm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int slot = (row * HEADS + head) * PARTS + part;
    if (lane == 0) {
        pm[slot] = m;
        ps[slot] = s;
    }
    for (int i = 0; i < PD; ++i) po[slot * D + lane * PD + i] = o[i];
"""

_COMBINE_SOURCE = r"""
    // TG (row * HEADS + head): 32 lanes, lane owns D/32 dims; parts combined in order.
    constexpr int PD = D / 32;
    const int rh = threadgroup_position_in_grid.x;
    const int lane = thread_index_in_simdgroup;
    float m = -INFINITY;
    for (int p = 0; p < PARTS; ++p) m = max(m, pm[rh * PARTS + p]);
    float s = 0.0f, o[PD];
    for (int i = 0; i < PD; ++i) o[i] = 0.0f;
    for (int p = 0; p < PARTS; ++p) {
        const float mp = pm[rh * PARTS + p];
        const float f = mp == -INFINITY ? 0.0f : fast::exp(mp - m);
        s += f * ps[rh * PARTS + p];
        for (int i = 0; i < PD; ++i) o[i] += f * po[(rh * PARTS + p) * D + lane * PD + i];
    }
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
    for (int i = 0; i < PD; ++i) out[rh * D + lane * PD + i] = static_cast<T>(o[i] * inv);
"""


def _kernel(name, inputs, outputs, source, header="", contiguous=True):
    kernel = _KERNELS.get(name)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=name,
            input_names=inputs,
            output_names=outputs,
            header=header,
            source=source,
            ensure_row_contiguous=contiguous,
        )
        _KERNELS[name] = kernel
    return kernel


def batched_rows_attention(
    index_queries: mx.array,
    pooled: mx.array,
    queries: mx.array,
    keys: mx.array | tuple[mx.array, ...],
    values: mx.array | tuple[mx.array, ...],
    paddings: list[int],
    width: int,
    *,
    compress_ratio: int,
    block_topk: int,
    scale: float,
    tails: list[int] | None = None,
) -> mx.array | None:
    """QSA attention ``[B, L, H, D]`` of a left-padded batch, or None.

    ``index_queries`` ``[B, IH, L, ID]``, ``pooled`` ``[B, >= blocks, ID]``,
    ``queries`` ``[B, H, L, D]``. K/V are either unpadded per-request
    tensors or a shared ``[B, KVH, width, D]`` bank. In the shared layout
    sequence ``b`` starts at column ``paddings[b]`` and ends
    ``tails[b]`` columns before ``width`` (0 when omitted). None when a row
    is within budget on the standard path or the shape is unsupported.
    Above the Metal selector limit, packed verification also handles rows
    that attend every visible token.
    """
    batch, heads, length, dim = queries.shape
    kv_heads = (keys[0] if isinstance(keys, tuple) else keys).shape[1]
    gqa = heads // kv_heads
    if dim % 32 or gqa * 32 > 1024 or index_queries.shape[-1] % 32:
        return None
    tails = tails or [0] * len(paddings)
    key_lens = [
        width - pad - tail - length + 1 + r
        for pad, tail in zip(paddings, tails)
        for r in range(length)
    ]
    blocks = [k // compress_ratio for k in key_lens]
    nmax = max(blocks)
    per = qsa_fast._select_per_thread(nmax)
    if per is None:
        return qsa_verify.long_batch_attention(
            index_queries,
            pooled,
            queries,
            keys,
            values,
            paddings,
            key_lens,
            compress_ratio,
            block_topk,
            scale,
        )
    signature = (block_topk, compress_ratio, per)
    if min(blocks) <= block_topk or signature in _SELECT_FAILED:
        return None
    # The tiled attention kernel addresses one padded bank per K/V tensor.
    if isinstance(keys, tuple):
        return None
    rows = batch * length
    index_heads, index_dim = index_queries.shape[1], index_queries.shape[-1]

    scores = _kernel(
        "omlx_qwen4_qsa_batch_rows_scores",
        ["q", "bank", "meta", "divisor"],
        ["out"],
        _SCORE_SOURCE,
        contiguous=False,
    )(
        inputs=[
            index_queries,
            pooled,
            mx.array([nmax, *blocks], dtype=mx.int32),
            mx.array([math.sqrt(index_dim)], dtype=mx.float32),
        ],
        template=[
            ("T", pooled.dtype),
            ("Q", index_queries.dtype),
            ("B", batch),
            ("L", length),
            ("H", index_heads),
            ("D", index_dim),
            ("SIMDS", _SCORE_SIMDS),
        ],
        grid=(32 * _SCORE_SIMDS * (-(-nmax // _SCORE_SIMDS)), 1, 1),
        threadgroup=(32 * _SCORE_SIMDS, 1, 1),
        output_shapes=[(rows, nmax)],
        output_dtypes=[mx.float32],
    )[0]

    selected = block_topk * compress_ratio + compress_ratio - 1
    meta = [selected]
    for b, k in zip(blocks, key_lens):
        meta += [b, k]
    tokens = _kernel(
        "omlx_qwen4_qsa_batch_rows_select",
        ["block_scores", "meta"],
        ["tokens"],
        _select_source(),
        header=qsa_fast._DECODE_SELECT_HEADER,
    )(
        inputs=[scores, mx.array(meta, dtype=mx.int32)],
        template=[("K", block_topk), ("R", compress_ratio), ("PER", per)],
        grid=(_SELECT_THREADS, rows, 1),
        threadgroup=(_SELECT_THREADS, 1, 1),
        output_shapes=[(rows, selected)],
        output_dtypes=[mx.int32],
        init_value=0,
    )[0]
    if signature not in _SELECT_VALIDATED:
        # Metal: register use of larger PER caps some GPUs below 1024 threads.
        try:
            mx.eval(tokens)
        except ValueError:
            _SELECT_FAILED.add(signature)
            return None
        _SELECT_VALIDATED.add(signature)
    counts = [
        block_topk * compress_ratio + k - b * compress_ratio
        for b, k in zip(blocks, key_lens)
    ]

    slots = rows * heads * _PARTS
    po, pm, ps = _kernel(
        "omlx_qwen4_qsa_batch_rows_attend",
        ["queries", "keys", "values", "tokens", "counts", "scale", "pads"],
        ["po", "pm", "ps"],
        _ATTEND_SOURCE,
        contiguous=False,
    )(
        inputs=[
            queries,
            keys,
            values,
            tokens,
            mx.array(counts, dtype=mx.int32),
            mx.array([scale], dtype=mx.float32),
            mx.array(paddings, dtype=mx.int32),
        ],
        template=[
            ("T", queries.dtype),
            ("D", dim),
            ("GQA", gqa),
            ("HEADS", heads),
            ("PARTS", _PARTS),
            ("TT", _TILE),
            ("L", length),
        ],
        grid=(kv_heads * 32, rows * gqa, _PARTS),
        threadgroup=(32, gqa, 1),
        output_shapes=[(slots, dim), (slots,), (slots,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    out = _kernel(
        "omlx_qwen4_qsa_batch_rows_combine",
        ["po", "pm", "ps"],
        ["out"],
        _COMBINE_SOURCE,
    )(
        inputs=[po, pm, ps],
        template=[("T", queries.dtype), ("D", dim), ("PARTS", _PARTS)],
        grid=(rows * heads * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows * heads, dim)],
        output_dtypes=[queries.dtype],
    )[0]
    return out.reshape(batch, length, heads, dim)
