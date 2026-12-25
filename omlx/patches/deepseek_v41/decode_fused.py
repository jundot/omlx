# SPDX-License-Identifier: MIT
"""Decode paths for DeepSeek V4.1 built from the fused kernels.

Mirror language.Block.__call__ / Attention.__call__ for one decoded token (decode_block),
for one token of each of B requests (decode_block_nb) and for an MTP verify block of R
consecutive tokens of one request (decode_block_verify); never for CED or image spans.
Compressor, indexer and cache bookkeeping are the existing implementations; the
hyper-connection, projection, norm, RoPE, quantization, attention and MoE stages run as
fused kernels (decode_layer.py, decode_moe.py), each of which documents its rounding points
against the DeepSeek-V4.1-Flash-1017 reference.
"""

import contextlib
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import decode_layer as DL
from . import decode_moe as DM
from . import decode_nax as DN
from . import growth
from .kernels import (
    index_select,
    index_select_rows,
    packed_index_scores,
    packed_index_scores_rows,
    packed_index_topk,
)
from ...oqh.modules import exact_rows
from ...oqh.trellis import TrellisExperts, TrellisLinear
from .activation import rope_activation
from .gemv import mxfp8_gemv_each
from .quantization import QuantizedProjection, pack_activation, quantize_activation


def _cos_sin(c, compressed, start):
    from .language import _rope_table

    params = (
        c.rope_head_dim,
        c.compress_rope_theta if compressed else c.rope_theta,
        c.original_seq_len if compressed else 0,
        c.rope_factor,
        c.beta_fast,
        c.beta_slow,
    )
    cos, sin = _rope_table(params, (start, start + 1, 1))
    return cos.reshape(-1), sin.reshape(-1)


@lru_cache(maxsize=None)
def _window_idx(window, old_len):
    """Attention.__call__ window indices for one query after old_len window rows (host-side,
    cached). They do not depend on the position, so the cache holds at most window + 1 arrays."""
    idx = old_len - window + 1 + np.arange(window)
    return mx.array(np.where(idx >= 0, idx, -1).astype(np.int32)[None, None])


@lru_cache(maxsize=None)
def _const(values, dtype=mx.float32):
    """Small materialized constant (cached): a lazy mx.zeros / mx.full would cost a fill
    dispatch on every decode step."""
    a = mx.array(list(values), dtype)
    mx.eval(a)
    return a


@lru_cache(maxsize=None)
def _empty(shape, dtype):
    a = mx.zeros(shape, dtype)
    mx.eval(a)
    return a


def _dummy(dtype):
    # 8 elements: smaller inputs are passed in constant address space.
    return _const((0,) * 8, dtype)


def _scalars(c):
    return _const((c.norm_eps,)), _const((c.hc_eps,))


def _woa_mxfp8(att):
    """wo_a as MXFP8, or None. The checkpoint stores wo_a as FP8 with power-of-two block scales
    and the reference's convert.py dequantizes it to bf16, so every bf16 value is FP8 * 2^k per
    32-group: quantizing back is lossless (verified bitwise on all 40 layers of
    DeepSeek-V4.1-Flash and -1017), and the einsum's products are unchanged. Checked once per
    layer; a wo_a that does not round-trip exactly keeps the unfused path."""
    if isinstance(att.wo_a, nn.QuantizedLinear):
        return att.wo_a.weight, att.wo_a.scales
    w = att.wo_a.weight
    if not isinstance(att.wo_a, QuantizedProjection) and w.dtype == mx.bfloat16 and w.shape[-1] % 32 == 0:
        q, s = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")[:2]
        back = mx.dequantize(q, s, None, group_size=32, bits=8, mode="mxfp8", dtype=w.dtype)
        if bool(mx.array_equal(back, w).item()):
            mxfp8 = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
            nn.Module.__init__(mxfp8)
            mxfp8.weight, mxfp8.scales = q, s
            mxfp8.group_size, mxfp8.bits, mxfp8.mode = 32, 8, "mxfp8"
            att._woa_saved_bytes = w.nbytes - q.nbytes - s.nbytes
            att.wo_a = mxfp8
            return q, s
    return None


def _fused_projection(p):
    """A projection the fused GEMVs can read: MXFP8 or affine, FP8-quantized input."""
    return (
        isinstance(p, QuantizedProjection)
        and getattr(p, "quantize_input", False)
        and DM.weight_format(p) not in (None, DM.MXFP4)
    )


def _wb(p):
    """(weight, scales, biases) kernel inputs of a projection; MXFP passes a dummy bias."""
    return p.weight, p.scales, DM._biases(p)


def mix(blk, kind, c, res, pre_in, sub=None, post=None, comb=None):
    """(optional hc_post of the previous sublayer) + hc_mixes + hc_pre + RMSNorm + act_quant.
    Returns (coefficients[24] = pre, post, comb), normed input bf16, its act_quant, h."""
    coef, xn, xq, h = mix_nb(blk, kind, c, res.reshape(1, -1), pre_in.reshape(1, -1),
                             *(x.reshape(1, -1) if x is not None else None for x in (sub, post, comb)))
    return coef.reshape(-1), xn.reshape(-1), xq.reshape(-1), h.reshape(-1)


def _pair_formats(a, b):
    fa = DM.weight_format(a)
    return (fa, fa if b is None else DM.weight_format(b))


def _pair_inputs(x, a, b):
    dummy = (_dummy(mx.uint32), _dummy(mx.uint8), _dummy(mx.float32))
    return [x, *_wb(a), *(_wb(b) if b is not None else dummy)]


def _affine(formats):
    return any(f[0] == "affine" for f in formats)


def gemv_fp8(x, a, b=None, tiles=False):
    """MXFP8 / affine GEMV of one vector. tiles: affine projections take the matrix-tile
    kernel of gemv_fp8_nb (as verify blocks do) instead of the faster rows kernel."""
    if tiles and _affine(_pair_formats(a, b)):
        ya, yb = gemv_fp8_nb(x.reshape(1, -1), a, b)
        return ya.reshape(-1), (yb.reshape(-1) if b is not None else None)
    na, k = a.weight.shape[0], a.input_dims
    nb = 0 if b is None else b.weight.shape[0]
    assert na % 4 == 0 and nb % 4 == 0, "4-row simdgroups must not straddle the two matrices"
    ya, yb = DL.kernel("gemv_fp8", _pair_formats(a, b))(
        inputs=_pair_inputs(x, a, b),
        template=[("NA", na), ("NB", nb), ("K", k)],
        grid=((na + nb + 7) // 8 * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(na,), (max(nb, 1),)], output_dtypes=[mx.bfloat16, mx.bfloat16])
    return ya, (yb if b is not None else None)


def _aq_dtype():
    return mx.bfloat16 if DN.nax_enabled() else mx.float32


def attn_mid(att, qa, kv_in, cos, sin, c):
    eps, _ = _scalars(c)
    return DL.kernel("attn_mid")(
        inputs=[qa, kv_in, att.q_norm.weight, att.kv_norm.weight, cos, sin, eps],
        template=[("QR", c.q_lora_rank), ("HD", c.head_dim), ("RD", c.rope_head_dim)],
        grid=(1024, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(c.q_lora_rank,), (c.q_lora_rank,), (c.head_dim + c.head_dim // 32,)],
        output_dtypes=[mx.bfloat16, _aq_dtype(), mx.uint8])


def wqb_rope(att, qrq, cos, sin, c, tiles=False):
    if tiles and _affine((DM.weight_format(att.wq_b),)):
        return wqb_rope_nb(att, qrq.reshape(1, -1), cos.reshape(1, -1), sin.reshape(1, -1), c, True).reshape(-1)
    nq = c.n_heads * c.head_dim
    return DL.kernel("wqb_rope", (DM.weight_format(att.wq_b),))(
        inputs=[qrq, *_wb(att.wq_b), cos, sin],
        template=[("N", nq), ("K", c.q_lora_rank), ("HD", c.head_dim), ("RD", c.rope_head_dim)],
        grid=(nq // 8 * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(nq,)], output_dtypes=[mx.bfloat16])[0]


def woa(att, oq, c, tiles=False):
    if tiles:
        return woa_nb(att, oq.reshape(1, -1), c, True).reshape(-1)
    wq, ws = _woa_mxfp8(att)
    rows = c.o_groups * c.o_lora_rank
    return DL.kernel("woa")(
        inputs=[oq, wq, ws],
        template=[("R", c.o_lora_rank), ("K", c.n_heads * c.head_dim // c.o_groups)],
        grid=(rows // 32 * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows,)], output_dtypes=[mx.float32])[0]


def _trellis_ok(blk, c):
    return (
        all(isinstance(getattr(blk.attn, n), TrellisLinear) for n in ("wq_a", "wkv", "wq_b", "wo_b"))
        and c.score_func == "sqrtsoftplus"
        and blk.ffn.trellis_block() is not None
    )


def _trellis_proj(proj, x, exact):
    if exact and DN.nax_enabled():
        return proj.nax_rows(x)
    with _rows_exact(exact):
        return proj(x)


def _trellis_q(att, qr, cos, sin, c, exact=False):
    r_n = qr.shape[0]
    q = _trellis_proj(att.wq_b, qr, exact).reshape(1, r_n, c.n_heads, c.head_dim)
    return rope_activation(q, cos.reshape(r_n, -1), sin.reshape(r_n, -1)).reshape(r_n, -1)


def _trellis_out(att, oq, c, tiles=False, exact=False):
    wq, ws = _woa_mxfp8(att)
    if tiles and DN.nax_enabled():
        ys = [DN.woa_nax(oq, wq, ws, c, quantize=False)]
    else:
        rows = c.o_groups * c.o_lora_rank
        k = c.n_heads * c.head_dim // c.o_groups
        step = DM.MMA_MIN_BATCH - 1
        ys = []
        for part in (oq[i : i + step] for i in range(0, oq.shape[0], step)):
            pb = int(part.shape[0])
            if (
                2 <= pb <= MAX_BATCH
                and part.dtype in (mx.bfloat16, mx.float32)
                and k % 256 == 0
                and c.o_lora_rank % 32 == 0
            ):
                is_bf16 = part.dtype == mx.bfloat16
                kt = 512 if (is_bf16 and k % 512 == 0 and pb * 512 * 2 <= 16384) else 256
                kname = "woa_bf16_nb_tgx_pair_bf16" if is_bf16 else "woa_bf16_nb_tgx_pair_fp32"
                ys.append(
                    DL.kernel(kname)(
                        inputs=[part, wq, ws],
                        template=[("R", c.o_lora_rank), ("K", k), ("G", c.o_groups), ("NB", pb), ("KT", kt)],
                        grid=(rows // 32 * 256, 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[(pb, rows)], output_dtypes=[mx.bfloat16])[0]
                )
            else:
                ys.append(
                    DL.kernel("woa_bf16_nb")(
                        inputs=[part, wq, ws],
                        template=[("R", c.o_lora_rank), ("K", k), ("G", c.o_groups), ("NB", pb)],
                        grid=(rows // 32 * 256, 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[(pb, rows)], output_dtypes=[mx.bfloat16])[0]
                )
    y = ys[0] if len(ys) == 1 else mx.concatenate(ys)
    return _trellis_proj(att.wo_b, y, exact)


def _rows_exact(exact):
    return exact_rows() if exact else contextlib.nullcontext()


def _qa_kv_nb(att, x, xq, mma, exact):
    if not isinstance(att.wq_a, TrellisLinear):
        return gemv_fp8_nb(xq, att.wq_a, att.wkv, mma=mma)
    with _rows_exact(exact):
        return att.wq_a(x), att.wkv(x)


def _q_nb(att, qr, qrq, cos, sin, c, mma, exact):
    if not isinstance(att.wq_b, TrellisLinear):
        return wqb_rope_nb(att, qrq, cos, sin, c, mma)
    return _trellis_q(att, qr, cos, sin, c, exact)


def _out_nb(att, oq, c, tiles, mma, exact):
    if not isinstance(att.wo_b, TrellisLinear):
        return gemv_fp8_nb(woa_nb(att, oq, c, tiles), att.wo_b, mma=mma)[0]
    return _trellis_out(att, oq, c, tiles, exact)


def _ffn_nb(blk, x, c, tiles):
    if isinstance(blk.ffn.experts, TrellisExperts):
        idx, w = DM.route(blk.ffn, x, c)
        return blk.ffn.trellis_block()(x, idx, w)
    return DM.fused_decode_moe_nb(blk.ffn, x, c, mma=tiles)[0]


def hc_post(f, h, post, comb, c):
    hc, dim = c.hc_mult, c.dim
    return DL.kernel("hc_post")(
        inputs=[f, h, post, comb], template=[("HC", hc), ("DIM", dim)],
        grid=(hc * dim, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(hc * dim,)], output_dtypes=[mx.bfloat16])[0]


def _flash_split_count(h: int, count: int) -> int:
    """Deterministic Split-K partition count for Flash-Decoding MLA attention.

    Depends ONLY on ``(h, count)`` — never on batch/tree width ``B`` — so
    single-token decode and ``B=2..16`` linear/tree verification execute
    identical splits and deterministic ascending-split LSE merges (0.0 ULP).
    Tuned to saturate 76-core Gen-14 (M2 Ultra) across both short SWA windows
    and 16k-96k long-context spans while bounding scratch to <= 64 splits.
    """
    n_tiles = max(1, (int(count) + 7) // 8)
    if n_tiles <= 1:
        return 1
    hg = max(1, int(h) // 8)
    if n_tiles <= 32:
        target = (152 + hg - 1) // hg
    elif n_tiles <= 512:
        target = max(32, (228 + hg - 1) // hg)
    else:
        target = max(64, (456 + hg - 1) // hg)
    return min(n_tiles, min(target, 64))


def _flash_splitk_supported(h: int, d: int) -> bool:
    return d in (256, 512) and h >= 8 and h % 8 == 0


def split_attention(q, window, pooled, wi, ci, sink, cos, sin, c):
    """Single-query sparse attention + o epilogue.

    Uses Single-Pass Split-K Flash-Decoding MLA (attn_flash_splitk +
    o_merge_flash_splitk) for D in (256, 512) on non-NAX GPUs (1x KV read,
    zero S DRAM buffer, bounded Split-K scratch, 76-core occupancy).
    q: [H*D] bf16; window / pooled: packed rows; wi / ci: [1, 1, W] / [1, 1, C].
    """
    h, d = c.n_heads, c.head_dim
    nw, nc, w, cc = window.shape[1], pooled.shape[1], wi.shape[-1], ci.shape[-1]
    wi = wi.reshape(-1).astype(mx.int32) if wi.size else _dummy(mx.int32)
    ci = ci.reshape(-1).astype(mx.int32) if ci.size else _dummy(mx.int32)
    window = window.reshape(-1) if window.size else _dummy(mx.uint8)
    pooled = pooled.reshape(-1) if pooled.size else _dummy(mx.uint8)
    if DN.sparse_attention_supported(h, d):
        bk = DN.ATTN_BLOCK_KEYS
        nb = max(1, (w + cc + bk - 1) // bk)
        cmax = max(cc, 1)
        meta = mx.array([[w, cc, nw, nc, nb, 0, cmax, nb, 0]], mx.int32)
        return DN.sparse_attention_nax(
            q, window, pooled, wi, ci, sink, cos, sin, meta, d, h, c.rope_head_dim,
            nb, _const((d**-0.5,)),
        ).reshape(h * d)
    if _flash_splitk_supported(h, d):
        ns = _flash_split_count(h, w + cc)
        meta = mx.array([w, cc, nw, nc, ns], mx.int32)
        pv_part, m_part, d_part = DL.kernel("attn_flash_splitk")(
            inputs=[q, window, pooled, wi, ci, meta, _const((d**-0.5,))],
            template=[("D", d)],
            grid=(h // 8 * 512, ns, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(h * ns * d,), (h * ns,), (h * ns,)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        return DL.kernel("o_merge_flash_splitk")(
            inputs=[pv_part, m_part, d_part, sink, meta, cos, sin],
            template=[("NH", h), ("HD", d), ("RD", c.rope_head_dim), ("TPG", 256)],
            grid=((h * d // 32 + 7) // 8 * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(h * d,)],
            output_dtypes=[_aq_dtype()],
        )[0]
    nb = max(1, (w + cc + 63) // 64)
    meta = mx.array([w, cc, nw, nc, nb], mx.int32)
    grid = (h // 8 * 1024, nb, 1)
    s, bmax = DL.kernel("attn_scores")(
        inputs=[q, window, pooled, wi, ci, meta, _const((d**-0.5,))],
        template=[("D", d)], grid=grid, threadgroup=(1024, 1, 1),
        output_shapes=[(h * nb * 64,), (h * nb,)], output_dtypes=[mx.float32, mx.float32])
    pv, den = DL.kernel("attn_pv")(
        inputs=[window, pooled, wi, ci, meta, s, bmax],
        template=[("D", d)], grid=grid, threadgroup=(1024, 1, 1),
        output_shapes=[(h * nb * d,), (h * nb,)], output_dtypes=[mx.float32, mx.float32])
    return DL.kernel("o_merge")(
        inputs=[pv, den, bmax, sink, meta, cos, sin],
        template=[("NH", h), ("HD", d), ("RD", c.rope_head_dim), ("TPG", 1024)],
        grid=((h * d // 32 + 31) // 32 * 1024, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(h * d,)], output_dtypes=[_aq_dtype()])[0]


def compress_index(att, x, qr, cache, shared, start, c):
    """Compressor and indexer bookkeeping of one request at `start` (the compressed part of
    Attention.__call__). Returns its compressed rows and selected compressed indices."""
    layer = att._layer
    ratio = c.compress_ratios[layer]
    if not ratio:
        return _empty((1, 0, c.head_dim // 2 + c.head_dim // 16), mx.uint8), _empty((1, 1, 0), mx.int32)
    x3 = x.reshape(1, 1, -1)
    latent = None
    if layer in c.kv_source_layers:
        latent = _compress_block(att.compressor, x3, cache, start)
        if cache[2] is None:
            cache[2] = pack_activation(mx.zeros((1, 0, c.head_dim), x.dtype), bits=4, group_size=16, e4m3_scale=True)
        shared["kv"] = cache[2][:, : start // ratio]
    if layer in c.index_source_layers:
        idx = att.indexer
        _update_index_keys(idx, latent, cache, shared, start, start + 1, ratio, x.dtype)
        q, weights = _index_queries(idx, x3, qr.reshape(1, 1, -1), [start])
        shared["idx"] = idx.select(q, weights, shared, start, ratio)
    if latent is not None:
        from .language import rope

        compressed = rope(latent, range(start // ratio * ratio, (start + 1) // ratio * ratio, ratio), c, True)
        compressed = pack_activation(compressed, bits=4, group_size=16, e4m3_scale=True)
        shared["kv"] = cache[2] = growth.append(cache, 2, shared["kv"], compressed, start // ratio)
    return shared["kv"], shared["idx"]


def compress_index_nb(att, x, qr, caches, shareds, starts, c):
    """compress_index for B decode requests (x [B, dim], qr [B, q_lora]; row r at starts[r]):
    each request's compressor, key bookkeeping and query projections, then one scoring and
    one selection kernel for the batch. Returns per request (its compressed rows, its
    selected indices), compress_index's for that request."""
    from .language import rope

    layer = att._layer
    ratio = c.compress_ratios[layer]
    b_n = len(starts)
    kv_source, index_source = layer in c.kv_source_layers, layer in c.index_source_layers
    if not (kv_source or index_source):
        return [(s["kv"], s["idx"]) for s in shareds]
    latents = [None] * b_n
    if kv_source:
        proj_all = _compress_proj_nax(att.compressor, x[None])
        for r in range(b_n):
            cache = caches[r]
            proj_r = None if proj_all is None else (proj_all[0][:, r : r + 1], None if proj_all[1] is None else proj_all[1][:, r : r + 1])
            latents[r] = _compress_block(att.compressor, x[r : r + 1][None], cache, starts[r], proj=proj_r)
            if cache[2] is None:
                cache[2] = pack_activation(mx.zeros((1, 0, c.head_dim), x.dtype), bits=4, group_size=16, e4m3_scale=True)
            shareds[r]["kv"] = cache[2][:, : starts[r] // ratio]
    if index_source:
        idx = att.indexer
        for r in range(b_n):
            _update_index_keys(idx, latents[r], caches[r], shareds[r], starts[r], starts[r] + 1, ratio, x.dtype)
        q, w = _index_queries(idx, x[None], qr[None], list(starts))
        for r, ids in enumerate(_index_select_nb(idx, q, w, shareds, starts, ratio, c)):
            shareds[r]["idx"] = ids
    for r in range(b_n):
        if latents[r] is not None:
            first = starts[r] // ratio
            compressed = rope(latents[r], range(first * ratio, (starts[r] + 1) // ratio * ratio, ratio), c, True)
            compressed = pack_activation(compressed, bits=4, group_size=16, e4m3_scale=True)
            shareds[r]["kv"] = caches[r][2] = growth.append(caches[r], 2, shareds[r]["kv"], compressed, first)
    return [(s["kv"], s["idx"]) for s in shareds]


# A request's single query scans its visible keys in one tile up to this many (packed_index_topk).
_INDEX_TILE_KEYS = 524288


def _index_select_nb(idx, q, w, shareds, starts, ratio, c):
    """Indexer.select for B decode requests (q [1, B, H, D], w [1, B, H]): one row-batched
    scoring and selection kernel, each row over its own request's keys or candidates, or
    per request where those kernels do not apply (the candidate-source layer, which also
    picks candidate blocks; a geometry without the MMA scorer; an empty or multi-tile scan)."""
    layer, b_n = idx._layer, len(starts)
    keys = [s["index_k"] for s in shareds]
    candidates = None
    if layer == c.candidate_source_layer or not (q.shape[-1] <= 128 and q.shape[2] >= 8):
        widths = None
    elif 0 <= c.candidate_source_layer < layer:
        blocks = [s["candidates"] for s in shareds]
        widths = [b.shape[-1] * c.candidate_block_size for b in blocks]
        counts = [min(c.index_topk, n) for n in widths]
        most = max(b.shape[-1] for b in blocks)
        blocks = mx.concatenate([b if b.shape[-1] == most else mx.pad(b, [(0, 0), (0, 0), (0, most - b.shape[-1])], constant_values=-1)
                                 for b in blocks], 1)
        candidates = idx.candidate_rows(blocks)
    else:
        widths = [min(k.shape[1], (s + 1) // ratio) for k, s in zip(keys, starts)]
        counts = [min(c.index_topk, k.shape[1]) for k in keys]
        if max(widths) > _INDEX_TILE_KEYS:
            widths = None
    if widths is None or not min(widths) or not min(counts):
        return [idx.select(q[:, r : r + 1], w[:, r : r + 1], shareds[r], starts[r], ratio) for r in range(b_n)]
    scores = packed_index_scores_rows(q, keys, w, starts, ratio, widths, candidates)
    return index_select_rows(scores, widths, counts, candidates)


def _rows(p, v):
    """p applied to each row of v ([1, R, K]) on its own, as when each token decodes alone
    (a multi-row MLX GEMV rounds its fp32 sums differently, and from 12 rows a wide quantized
    projection runs as qmm, which rounds the dequantized weights to the activation dtype)."""
    if v.shape[1] == 1:
        return p(v)
    if isinstance(p, TrellisLinear):
        with exact_rows():
            return p(v)
    r_n = int(v.shape[1])
    if (
        isinstance(p, QuantizedProjection)
        and p.mode == "mxfp8"
        and p.group_size == 32
        and r_n <= MAX_BATCH
        and v.dtype in (mx.bfloat16, mx.float16)
    ):
        flat = v.reshape(r_n, -1)
        x = quantize_activation(flat) if p.quantize_input else flat
        y = mxfp8_gemv_each(x, p.weight, p.scales)
        if y is not None:
            return y.reshape(1, r_n, -1)
    return mx.concatenate([p(v[:, j : j + 1]) for j in range(r_n)], 1)


def _index_queries(idx, x, qr, positions):
    """The indexer's query and head weights of the rows x [1, R, dim], qr [1, R, q_lora] at
    positions, each row as when it decodes alone."""
    from .language import rope

    c = idx._config
    r_n = x.shape[1]
    if DN.nax_enabled():
        fq = DN.raw_weight_format(idx.wq_b)
        if DN.format_supported(fq, c.index_n_heads * c.index_head_dim, c.q_lora_rank):
            qr_in = quantize_activation(qr) if getattr(idx.wq_b, "quantize_input", False) else qr
            q_proj = DN.gemv_pair_nax(qr_in.reshape(r_n, -1), idx.wq_b)[0]
        else:
            q_proj = _rows(idx.wq_b, qr)
        fw = DN.raw_weight_format(idx.weights_proj)
        if DN.format_supported(fw, c.index_n_heads, c.dim):
            x_in = quantize_activation(x) if getattr(idx.weights_proj, "quantize_input", False) else x
            w_proj = DN.gemv_pair_nax(x_in.reshape(r_n, -1), idx.weights_proj)[0].reshape(1, r_n, -1)
        else:
            w_proj = _rows(idx.weights_proj, x)
    else:
        q_proj = _rows(idx.wq_b, qr)
        w_proj = _rows(idx.weights_proj, x)
    q = q_proj.reshape(1, r_n, c.index_n_heads, c.index_head_dim)
    q = quantize_activation(rope(q, positions, c, True), bits=4)
    weights = (
        w_proj
        * mx.array(c.index_head_dim**-0.5 * c.index_n_heads**-0.5, mx.float32)
    ).astype(x.dtype).astype(mx.float32)
    return q, weights


def block_index_ok(c, start):
    """Whether compress_index_block applies to a verify block from `start`: every token
    then selects index_topk keys in every compressed layer, so the per-token selections
    have the same width (the -1 padding of a narrower one would move its keys)."""
    for r in {r for r in c.compress_ratios[: c.n_layers] if r}:
        if (start + 1) // r < c.index_topk:
            return False
    src = c.candidate_source_layer
    if src >= 0:
        visible = (start + 1) // c.compress_ratios[src]
        blocks = min(c.candidate_topk_blocks, -(-visible // c.candidate_block_size))
        if blocks * c.candidate_block_size < c.index_topk:
            return False
    return True


def _compress_proj_nax(comp, x):
    fw = DN.raw_weight_format(comp.wkv) if DN.nax_enabled() else None
    if fw is None:
        return None
    r = comp.ratio
    n_kv, k = int(comp.wkv.weight.shape[0]), int(comp.wkv.input_dims)
    if not DN.format_supported(fw, n_kv, k):
        return None
    q_kv = getattr(comp.wkv, "quantize_input", False)
    if r == 1:
        x_kv = quantize_activation(x) if q_kv else x
        return (DN.gemv_pair_nax(x_kv.reshape(-1, k), comp.wkv, out_dtype=x.dtype)[0].reshape(1, -1, n_kv), None)
    fg = DN.raw_weight_format(comp.wgate)
    n_g = int(comp.wgate.weight.shape[0])
    if not DN.format_supported(fg, n_g, k):
        return None
    q_gate = getattr(comp.wgate, "quantize_input", False)
    if q_kv == q_gate:
        x_in = quantize_activation(x) if q_kv else x
        kv, gate = DN.gemv_pair_nax(x_in.reshape(-1, k), comp.wkv, comp.wgate, out_dtype=mx.float32)
    else:
        x_kv = quantize_activation(x) if q_kv else x
        x_g = quantize_activation(x) if q_gate else x
        kv = DN.gemv_pair_nax(x_kv.reshape(-1, k), comp.wkv, out_dtype=mx.float32)[0]
        gate = DN.gemv_pair_nax(x_g.reshape(-1, k), comp.wgate, out_dtype=mx.float32)[0]
    return kv.reshape(1, -1, n_kv), gate.reshape(1, -1, n_g)


def _compress_block(comp, x, cache, start, proj=None):
    """Compressor.__call__ for the R tokens x [1, R, dim] at once."""
    r = comp.ratio
    if proj is None:
        proj = _compress_proj_nax(comp, x)
    if r == 1:
        kv = proj[0] if proj is not None else _rows(comp.wkv, x)
        return comp.norm(kv)
    if proj is not None:
        kv, gate = proj
    else:
        x32 = x.astype(mx.float32)
        kv, gate = _rows(comp.wkv, x32), _rows(comp.wgate, x32)
    rem = start % r
    if rem:
        kv = mx.concatenate([cache[4][:, :rem], kv], 1)
        gate = mx.concatenate([cache[5][:, :rem], gate], 1)
    verify_state = getattr(cache, "_mtp_verify_state", None)
    if verify_state is not None:
        verify_state["compressor"] = (kv, gate)
    cutoff = kv.shape[1] // r * r
    cache[4], cache[5] = kv[:, cutoff:], gate[:, cutoff:]
    if not cutoff:
        return None
    pooled = mx.sum(
        kv[:, :cutoff].reshape(1, -1, r, kv.shape[-1])
        * mx.softmax(gate[:, :cutoff].reshape(1, -1, r, gate.shape[-1]), axis=2),
        axis=2,
    )
    return comp.norm(pooled.astype(x.dtype))


def _index_wk(idx, latent):
    fk = DN.raw_weight_format(idx.wk) if DN.nax_enabled() else None
    if fk is not None:
        n_k, k_in = int(idx.wk.weight.shape[0]), int(idx.wk.input_dims)
        if DN.format_supported(fk, n_k, k_in):
            x_in = quantize_activation(latent) if getattr(idx.wk, "quantize_input", False) else latent
            return DN.gemv_pair_nax(x_in.reshape(-1, k_in), idx.wk, out_dtype=latent.dtype)[0].reshape(1, -1, n_k)
    return _rows(idx.wk, latent)


def _update_index_keys(idx, latent, cache, shared, start, end, ratio, dtype, key_name="index_k"):
    from .language import rope

    c = idx._config
    if idx._layer not in c.kv_source_layers:
        return
    previous = cache[3]
    previous = (
        previous[:, : start // ratio]
        if previous is not None
        else pack_activation(mx.zeros((1, 0, c.index_head_dim), dtype), bits=4)
    )
    if latent is not None:
        pos = range(start // ratio * ratio, end // ratio * ratio, ratio)
        key = pack_activation(rope(idx.k_norm(_index_wk(idx, latent)), pos, c, True), bits=4)
        previous = growth.append(cache, 3, previous, key, start // ratio)
    shared[key_name] = cache[3] = previous


def _index_block(idx, x, qr, latent, cache, shared, start, ratio):
    c, layer = idx._config, idx._layer
    r_n = x.shape[1]
    end = start + r_n
    _update_index_keys(idx, latent, cache, shared, start, end, ratio, x.dtype, key_name="block_index_k")
    key = shared["block_index_k"]
    q, weights = _index_queries(idx, x, qr, range(start, end))
    if not 0 <= c.candidate_source_layer < layer:
        ids, blocks = packed_index_topk(
            q, key, weights, start, ratio, c.index_topk,
            block_count=c.candidate_topk_blocks if layer == c.candidate_source_layer else 0,
            block_size=c.candidate_block_size,
        )
        if layer == c.candidate_source_layer:
            # A token that sees fewer blocks than the block gets leading -1 slots; they
            # only add -inf candidates and keep the order of the others.
            shared["block_candidates"] = blocks
        return ids
    candidates = idx.candidate_rows(shared["block_candidates"])
    scores = packed_index_scores(q, key, weights, start, ratio, candidates)
    return index_select(scores, c.index_topk, candidates)


def compress_index_block_nb(att, x, qr, caches, tokens_list, starts, r_n, c):
    """compress_index_block for B requests of R tokens each (x: [B*R, dim], qr: [B*R, q_lora];
    every request satisfies block_index_ok). Batches compressor projections, indexer query
    projections, and non-candidate-source row scoring/selection across all B*R queries."""
    from .language import rope

    layer = att._layer
    ratio = c.compress_ratios[layer]
    b_n = len(starts)
    kv_source, index_source = layer in c.kv_source_layers, layer in c.index_source_layers
    if not (kv_source or index_source):
        return [part for tok in tokens_list for part in tok["block_parts"]]
    latents = [None] * b_n
    if kv_source:
        proj_all = _compress_proj_nax(att.compressor, x[None])
        for r in range(b_n):
            sl = slice(r * r_n, (r + 1) * r_n)
            proj_r = (
                None if proj_all is None
                else (proj_all[0][:, sl], None if proj_all[1] is None else proj_all[1][:, sl])
            )
            latents[r] = _compress_block(att.compressor, x[sl].reshape(1, r_n, -1), caches[r], starts[r], proj=proj_r)
            if caches[r][2] is None:
                caches[r][2] = pack_activation(mx.zeros((1, 0, c.head_dim), x.dtype), bits=4, group_size=16, e4m3_scale=True)
            tokens_list[r]["block_kv"] = caches[r][2][:, : starts[r] // ratio]
    if index_source:
        idx = att.indexer
        for r in range(b_n):
            _update_index_keys(
                idx, latents[r], caches[r], tokens_list[r], starts[r], starts[r] + r_n, ratio, x.dtype,
                key_name="block_index_k",
            )
        all_pos = [s + j for s in starts for j in range(r_n)]
        q, weights = _index_queries(idx, x[None], qr[None], all_pos)
        if layer == c.candidate_source_layer:
            for r in range(b_n):
                sl = slice(r * r_n, (r + 1) * r_n)
                ids, blocks = packed_index_topk(
                    q[:, sl], tokens_list[r]["block_index_k"], weights[:, sl], starts[r], ratio, c.index_topk,
                    block_count=c.candidate_topk_blocks, block_size=c.candidate_block_size,
                )
                tokens_list[r]["block_candidates"] = blocks
                tokens_list[r]["block_idx"] = ids
        else:
            row_shareds = [
                {
                    "index_k": tokens_list[r]["block_index_k"],
                    **(
                        {"candidates": tokens_list[r]["block_candidates"][:, j : j + 1]}
                        if 0 <= c.candidate_source_layer < layer
                        else {}
                    ),
                }
                for r in range(b_n)
                for j in range(r_n)
            ]
            selected = _index_select_nb(idx, q, weights, row_shareds, all_pos, ratio, c)
            for r in range(b_n):
                tokens_list[r]["block_idx"] = mx.concatenate(selected[r * r_n : (r + 1) * r_n], 1)
    if kv_source:
        for r in range(b_n):
            if latents[r] is not None:
                first = starts[r] // ratio
                compressed = rope(latents[r], range(first * ratio, (starts[r] + r_n) // ratio * ratio, ratio), c, True)
                compressed = pack_activation(compressed, bits=4, group_size=16, e4m3_scale=True)
                tokens_list[r]["block_kv"] = caches[r][2] = growth.append(caches[r], 2, tokens_list[r]["block_kv"], compressed, first)
    out = []
    for r in range(b_n):
        kv, ids = tokens_list[r]["block_kv"], tokens_list[r]["block_idx"]
        parts_r = [(kv, ids[:, j : j + 1]) for j in range(r_n)]
        tokens_list[r]["block_parts"] = parts_r
        out.extend(parts_r)
    return out


def compress_index_block(att, x, qr, cache, shared, start, c):
    """compress_index for the R tokens of a verify block at once (x: [R, dim], qr:
    [R, q_lora]; requires block_index_ok), with the cache updates and per-token indices of R
    compress_index calls. Returns per token (the block's compressed rows, its indices)."""
    from .language import rope

    layer = att._layer
    ratio = c.compress_ratios[layer]
    kv_source, index_source = layer in c.kv_source_layers, layer in c.index_source_layers
    if not (kv_source or index_source):
        return shared["block_parts"]
    r_n = x.shape[0]
    x3 = x.reshape(1, r_n, -1)
    latent = None
    if kv_source:
        latent = _compress_block(att.compressor, x3, cache, start)
        if cache[2] is None:
            cache[2] = pack_activation(mx.zeros((1, 0, c.head_dim), x.dtype), bits=4, group_size=16, e4m3_scale=True)
        shared["block_kv"] = cache[2][:, : start // ratio]
    if index_source:
        shared["block_idx"] = _index_block(att.indexer, x3, qr.reshape(1, r_n, -1), latent, cache, shared, start, ratio)
    if latent is not None:
        first = start // ratio
        compressed = rope(latent, range(first * ratio, (start + r_n) // ratio * ratio, ratio), c, True)
        compressed = pack_activation(compressed, bits=4, group_size=16, e4m3_scale=True)
        shared["block_kv"] = cache[2] = growth.append(cache, 2, shared["block_kv"], compressed, first)
    kv, idx = shared["block_kv"], shared["block_idx"]
    shared["block_parts"] = [(kv, idx[:, j : j + 1]) for j in range(r_n)]
    return shared["block_parts"]


def attention_core(att, x, qr, q, packed, cache, shared, start, cos, sin, c):
    """One request's attention after its projections: window KV update, compressor, indexer,
    sparse attention and o epilogue. x: [dim] bf16, qr: [q_lora] bf16, q: [H*D] bf16 (RoPE'd),
    packed: the new window row. Returns act_quant(o) [H*D] (bf16 on NAX, fp32 otherwise;
    the wo_a input)."""
    new = packed.reshape(1, 1, -1)
    old = cache[1]
    old_len = min(start, c.window_size, 0 if old is None else int(old.shape[1]))
    kv = mx.concatenate([old[:, :old_len], new], 1) if old_len else new
    cache[1] = kv[:, -c.window_size:]
    idx = _window_idx(c.window_size, old_len)
    pooled, ci = compress_index(att, x, qr, cache, shared, start, c)
    return split_attention(q.reshape(-1), kv, pooled, idx, ci, att.attn_sink, cos, sin, c)


def decode_attention(att, x, xq, cache, shared, start, c, tiles=False):
    """Attention.__call__ for one token. x: [dim] bf16 (attn_norm output), xq: act_quant(x)."""
    ratio = c.compress_ratios[att._layer]
    trellis = isinstance(att.wq_a, TrellisLinear)
    if trellis:
        qa, kv_in = att.wq_a(x), att.wkv(x)
    else:
        qa, kv_in = gemv_fp8(xq, att.wq_a, att.wkv, tiles)
    cos, sin = _cos_sin(c, bool(ratio), start)
    qr, qrq, packed = attn_mid(att, qa, kv_in, cos, sin, c)
    if trellis:
        q = _trellis_q(att, qr[None], cos, sin, c, tiles).reshape(-1)
    else:
        q = wqb_rope(att, qrq, cos, sin, c, tiles)
    oq = attention_core(att, x, qr, q, packed, cache, shared, start, cos, sin, c)
    if trellis:
        return _trellis_out(att, oq[None], c, tiles, tiles).reshape(-1)
    yq = woa(att, oq, c, tiles)
    return gemv_fp8(yq, att.wo_b, tiles=tiles)[0]


# ---- batched decode: B requests, one token each --------------------------------------------
MAX_BATCH = DN.MAX_ROWS


def mix_nb(blk, kind, c, res, pre_in, sub=None, post=None, comb=None):
    """mix() for B requests (rows of res [B, hc*dim], pre_in [B, hc], sub [B, dim], post [B, hc],
    comb [B, hc*hc]); each request runs the kernels on its own slice."""
    b_n = res.shape[0]
    hc, dim = c.hc_mult, c.dim
    n = hc * dim
    nparts = dim // 64
    mixw = (2 + hc) * hc
    eps, hc_eps = _scalars(c)
    dummy = _dummy(mx.float32)
    posted = sub is not None
    partial, hout, xpre = DL.kernel("mix_partial_b")(
        inputs=[res, blk[f"hc_{kind}_fn"], sub if posted else dummy, post if posted else dummy,
                comb if posted else dummy, pre_in],
        template=[("HC", hc), ("DIM", dim), ("MIX", mixw), ("NPART", nparts), ("POST", posted)],
        grid=(nparts * 64, b_n, 1), threadgroup=(64, 1, 1),
        output_shapes=[(b_n * nparts * (mixw + 2),), (b_n * n if posted else 1,), (b_n * dim,)],
        output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16])
    h = hout.reshape(b_n, n) if posted else res
    norm = blk.attn_norm if kind == "attn" else blk.ffn_norm
    coef, xn, xq = DL.kernel("mix_final_b")(
        inputs=[partial, xpre, norm.weight, blk[f"hc_{kind}_scale"], blk[f"hc_{kind}_base"], eps, hc_eps],
        template=[("HC", hc), ("DIM", dim), ("MIX", mixw), ("NPART", nparts), ("ITERS", c.hc_sinkhorn_iters),
                  ("TPG", 1024)],
        grid=((dim // 1024 + 1) * 1024, b_n, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * mixw,), (b_n * dim,), (b_n * dim,)], output_dtypes=[mx.float32, mx.bfloat16, _aq_dtype()])
    return coef.reshape(b_n, mixw), xn.reshape(b_n, dim), xq.reshape(b_n, dim), h


def _mma_split(tiles, groups):
    """K split for fp8_mma8: enough threadgroups to fill the GPU, whole scale groups each."""
    for ks in ((1,) if tiles >= 2048 else (2, 1) if tiles >= 512 else (4, 2, 1)):
        if groups % ks == 0:
            return ks
    return 1


def _aff_mma_split(tiles, groups):
    """K split for aff_mma8 (fixed per matrix, so results do not depend on the vector count)."""
    for ks in ((1,) if tiles >= 2048 else (4, 2, 1)):
        if groups % ks == 0:
            return ks
    return 1


def gemv_fp8_nb(x, a, b=None, mma=None):
    """gemv_fp8 for x [B, K]: one weight read for all B vectors. MXFP8: bit for bit gemv_fp8
    per vector without matrix tiles (mma=False); default DM.use_mma(B). Affine projections
    always run on matrix tiles (rows kernels are ALU bound there), which give a vector the
    same result for any B, as gemv_fp8(tiles=True) does."""
    b_n = x.shape[0]
    na, k = a.weight.shape[0], a.input_dims
    nb = 0 if b is None else b.weight.shape[0]
    assert na % 4 == 0 and nb % 4 == 0
    formats = _pair_formats(a, b)
    affine = _affine(formats)
    use_tile = affine or ((DM.use_mma(b_n) if mma is None else mma) and formats == (DM.MXFP8, DM.MXFP8))
    if (
        use_tile
        and DN.nax_enabled()
        and DN.format_supported(formats[0], na, k)
        and (b is None or DN.format_supported(formats[1], nb, k))
    ):
        return DN.gemv_pair_nax(x, a, b)
    if use_tile and na % 8 == 0 and nb % 8 == 0:
        tiles = (na + nb) // 8
        group = max(f[2] for f in formats)
        ks = _aff_mma_split(tiles, k // group) if affine else _mma_split(tiles, k // 32)
        ya, yb = DL.kernel("gemv_fp8_mma", formats)(
            inputs=_pair_inputs(x, a, b),
            template=[("NA", na), ("NB_ROWS", nb), ("K", k), ("NB", b_n), ("KS", ks)],
            grid=(tiles * ks * 32, 1, 1), threadgroup=(ks * 32, 1, 1),
            output_shapes=[(b_n * na,), (b_n * max(nb, 1),)], output_dtypes=[mx.bfloat16, mx.bfloat16])
        return ya.reshape(b_n, na), (yb.reshape(b_n, nb) if b is not None else None)
    if (
        formats == (DM.MXFP8, DM.MXFP8)
        and x.dtype in (mx.bfloat16, mx.float32)
        and 2 <= b_n <= MAX_BATCH
        and (na + nb) >= 1024
        and k % 256 == 0
    ):
        is_bf16 = x.dtype == mx.bfloat16
        elem_b = 2 if is_bf16 else 4
        kt = 512 if (is_bf16 and k % 512 == 0 and b_n * 512 * elem_b <= 16384) else 256
        if b_n * kt * elem_b <= 24576:
            if (na + nb) < 2048:
                # 1792 rows (wq_a+wkv): R=2, NSG=4 -> 224 TGs = ~3 waves on 76-core G14.
                r, nsg = 2, 4
            else:
                r, nsg = (4, 8) if b_n <= 6 else (2, 8) if b_n <= 8 else (2, 4)
            kname = "gemv_fp8_nb_tgx_pair_bf16" if is_bf16 else "gemv_fp8_nb_tgx_pair_fp32"
            ya, yb = DL.kernel(kname)(
                inputs=_pair_inputs(x, a, b),
                template=[("NA", na), ("NB_ROWS", nb), ("K", k), ("NB", b_n), ("R", r), ("NSG", nsg), ("KT", kt)],
                grid=((na + nb + nsg * r - 1) // (nsg * r) * (nsg * 32), 1, 1), threadgroup=(nsg * 32, 1, 1),
                output_shapes=[(b_n * na,), (b_n * max(nb, 1),)], output_dtypes=[mx.bfloat16, mx.bfloat16])
            return ya.reshape(b_n, na), (yb.reshape(b_n, nb) if b is not None else None)
    ya, yb = DL.kernel("gemv_fp8_nb", formats)(
        inputs=_pair_inputs(x, a, b),
        template=[("NA", na), ("NB_ROWS", nb), ("K", k), ("NB", b_n)],
        grid=((na + nb + 7) // 8 * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(b_n * na,), (b_n * max(nb, 1),)], output_dtypes=[mx.bfloat16, mx.bfloat16])
    return ya.reshape(b_n, na), (yb.reshape(b_n, nb) if b is not None else None)


def _cos_sin_nb(c, compressed, starts):
    n = len(starts)
    if n == 0:
        half = c.rope_head_dim // 2
        return _empty((0, half), mx.float32), _empty((0, half), mx.float32)
    start0 = int(starts[0])
    if n == 1 or all(int(starts[j]) == start0 + j for j in range(1, n)):
        from .language import _rope_table

        params = (
            c.rope_head_dim,
            c.compress_rope_theta if compressed else c.rope_theta,
            c.original_seq_len if compressed else 0,
            c.rope_factor,
            c.beta_fast,
            c.beta_slow,
        )
        cos, sin = _rope_table(params, (start0, start0 + n, 1))
        return cos.reshape(n, -1), sin.reshape(n, -1)
    trig = [_cos_sin(c, compressed, s) for s in starts]
    return mx.stack([t[0] for t in trig]), mx.stack([t[1] for t in trig])


def attn_mid_nb(att, qa, kv_in, cos, sin, c):
    """attn_mid for B rows (each row: the single-row kernel)."""
    b_n = qa.shape[0]
    eps, _ = _scalars(c)
    qr, qrq, packed = DL.kernel("attn_mid_b")(
        inputs=[qa, kv_in, att.q_norm.weight, att.kv_norm.weight, cos, sin, eps],
        template=[("QR", c.q_lora_rank), ("HD", c.head_dim), ("RD", c.rope_head_dim)],
        grid=(1024, b_n, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * c.q_lora_rank,), (b_n * c.q_lora_rank,), (b_n * (c.head_dim + c.head_dim // 32),)],
        output_dtypes=[mx.bfloat16, _aq_dtype(), mx.uint8])
    return qr.reshape(b_n, -1), qrq.reshape(b_n, -1), packed.reshape(b_n, -1)


def wqb_rope_nb(att, qrq, cos, sin, c, mma):
    """wqb_rope for B rows: bit for bit per row without matrix tiles (mma=False); affine
    wq_b always runs on matrix tiles (as gemv_fp8_nb)."""
    b_n = qrq.shape[0]
    nq = c.n_heads * c.head_dim
    tmpl = [("N", nq), ("K", c.q_lora_rank), ("HD", c.head_dim), ("RD", c.rope_head_dim), ("NB", b_n)]
    fmt = DM.weight_format(att.wq_b)
    affine = _affine((fmt,))
    if affine or (mma and fmt == DM.MXFP8):
        if DN.nax_enabled() and DN.format_supported(fmt, nq, c.q_lora_rank):
            return DN.wqb_rope_nax(att, qrq, cos, sin, c)
        ks = (_aff_mma_split if affine else _mma_split)(nq // 8, c.q_lora_rank // fmt[2])
        return DL.kernel("wqb_rope_mma", (fmt,))(
            inputs=[qrq, *_wb(att.wq_b), cos, sin], template=tmpl + [("KS", ks)],
            grid=(nq // 8 * ks * 32, 1, 1), threadgroup=(ks * 32, 1, 1),
            output_shapes=[(b_n * nq,)], output_dtypes=[mx.bfloat16])[0].reshape(b_n, nq)
    if (
        fmt == DM.MXFP8
        and qrq.dtype in (mx.bfloat16, mx.float32)
        and 2 <= b_n <= MAX_BATCH
        and c.q_lora_rank % 256 == 0
        and nq % 16 == 0
    ):
        is_bf16 = qrq.dtype == mx.bfloat16
        elem_b = 2 if is_bf16 else 4
        kt = 512 if (is_bf16 and c.q_lora_rank % 512 == 0 and b_n * 512 * elem_b <= 16384) else 256
        if b_n * kt * elem_b <= 24576:
            kname = "wqb_rope_nb_tgx_pair_bf16" if is_bf16 else "wqb_rope_nb_tgx_pair_fp32"
            return DL.kernel(kname, (fmt,))(
                inputs=[qrq, *_wb(att.wq_b), cos, sin],
                template=tmpl + [("KT", kt)],
                grid=(nq // 16 * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(b_n * nq,)], output_dtypes=[mx.bfloat16])[0].reshape(b_n, nq)
    return DL.kernel("wqb_rope_nb", (fmt,))(
        inputs=[qrq, *_wb(att.wq_b), cos, sin], template=tmpl,
        grid=(nq // 8 * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(b_n * nq,)], output_dtypes=[mx.bfloat16])[0].reshape(b_n, nq)


def woa_nb(att, oq, c, mma):
    """woa (with act_quant) for B rows: bit for bit per row without matrix tiles (mma=False)."""
    b_n = oq.shape[0]
    wq, ws = _woa_mxfp8(att)
    rows = c.o_groups * c.o_lora_rank
    k = c.n_heads * c.head_dim // c.o_groups
    if mma and DN.nax_enabled():
        return DN.woa_nax(oq, wq, ws, c)
    tmpl = [("R", c.o_lora_rank), ("K", k), ("G", c.o_groups), ("NB", b_n)]
    if mma:
        name, tmpl = "woa_mma", tmpl + [("KS", 2)]
    elif (
        2 <= b_n <= MAX_BATCH
        and oq.dtype in (mx.bfloat16, mx.float32)
        and k % 256 == 0
        and c.o_lora_rank % 32 == 0
    ):
        is_bf16 = oq.dtype == mx.bfloat16
        kt = 512 if (is_bf16 and k % 512 == 0 and b_n * 512 * 2 <= 16384) else 256
        name = "woa_nb_tgx_pair_bf16" if is_bf16 else "woa_nb_tgx_pair_fp32"
        tmpl = tmpl + [("KT", kt)]
    else:
        name = "woa_nb"
    return DL.kernel(name)(
        inputs=[oq, wq, ws], template=tmpl, grid=(rows // 32 * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(b_n * rows,)], output_dtypes=[_aq_dtype()])[0].reshape(b_n, rows)


def hc_post_nb(f, h, post, comb, c):
    b_n = f.shape[0]
    hc, dim = c.hc_mult, c.dim
    return DL.kernel("hc_post_b")(
        inputs=[f, h, post, comb], template=[("HC", hc), ("DIM", dim)],
        grid=(hc * dim, b_n, 1), threadgroup=(256, 1, 1),
        output_shapes=[(b_n * hc * dim,)], output_dtypes=[mx.bfloat16])[0]


@lru_cache(maxsize=None)
def _arange_i32(n):
    a = mx.arange(n, dtype=mx.int32)
    mx.eval(a)
    return a


def batched_attention(att, q, packed, x, qr, caches, shareds, starts, cos, sin, c):
    """Attention for B requests whose windows are full (start >= window_size): one window
    shift for the batch, compress_index_nb, then the split attention with a
    request grid axis. Each request's keys, their order and the arithmetic are those of
    attention_core (window rows old[1:] + new are exactly the rows it attends to). Returns
    act_quant(o) [B, H*D], or None when a request's window is not full yet."""
    b_n, w = q.shape[0], c.window_size
    if any(
        s < w or caches[r][1] is None or caches[r][1].shape[1] != w for r, s in enumerate(starts)
    ):
        return None
    old = mx.concatenate([caches[r][1] for r in range(b_n)], 0)
    win = mx.concatenate([old[:, 1:], packed[:, None, :]], 1)
    for r in range(b_n):
        caches[r][1] = win[r : r + 1]
    parts = compress_index_nb(att, x, qr, caches, shareds, starts, c) if c.compress_ratios[att._layer] else None
    return window_attention_bq(att, q, win, parts, shareds[0], cos, sin, c)


def window_attention_bq(
    att, q, win, parts, memo, cos, sin, c, win_offs=None, window=None, win_idx=None
):
    """Split attention of B queries with a query grid axis.

    Query b attends to ``window`` rows (default ``window_size``) either via a
    contiguous slice starting at ``win_offs[b]`` (``win_idx is None``) or via
    explicit per-query row indices ``win_idx[b]`` (``[B, window]`` int32, used
    for multi-branch speculative trees), plus its compressed rows and selected
    indices ``parts[b]``. Uses Single-Pass Split-K Flash-Decoding MLA with
    query-invariant split counts so every query is 0.0-ULP bit-identical to
    ``split_attention``.
    """
    b_n, w = q.shape[0], window or c.window_size
    h, d = c.n_heads, c.head_dim
    if parts is not None:
        # Layers that reuse a source layer's rows get the same arrays back: build once.
        # The entry holds those arrays, so an identity match can never be a recycled id().
        key = [a for p in parts for a in p]
        cat = memo.get("_batched_compressed")
        if cat is None or len(cat[0]) != len(key) or any(a is not b for a, b in zip(cat[0], key)):
            ncs = [int(p.shape[1]) for p, _ in parts]
            cs_ = [int(i.shape[-1]) for _, i in parts]
            cmax = max(max(cs_), 1)
            ci = mx.concatenate([mx.pad(i.reshape(1, -1).astype(mx.int32), [(0, 0), (0, cmax - i.shape[-1])], constant_values=-1)
                                 if i.shape[-1] < cmax else i.reshape(1, -1).astype(mx.int32) for _, i in parts], 0)
            if all(p is parts[0][0] for p, _ in parts):
                # One array for the block (compress_index_block): a query's indices stay below
                # its own row count, so all queries can read the block's rows.
                offs = [0] * b_n
                pooled = parts[0][0].reshape(-1, parts[0][0].shape[-1]) if ncs[0] else _dummy(mx.uint8)
            else:
                # Each query's selected rows (slot j reads row j): whole arrays grow with the context.
                # Consecutive queries of one request share a gather.
                valid = (ci >= 0) & (ci < mx.array(ncs, mx.int32)[:, None])
                slots = mx.where(valid, ci, 0)
                rows, offs, total, r = [], [], 0, 0
                while r < b_n:
                    p, cnt = parts[r][0], cs_[r]
                    end = r + 1
                    while end < b_n and parts[end][0] is p and cs_[end] == cnt:
                        end += 1
                    if ncs[r] and cnt:
                        rows.append(mx.take(p.reshape(-1, p.shape[-1]), slots[r:end, :cnt].reshape(-1), axis=0))
                        offs += [total + j * cnt for j in range(end - r)]
                        total += (end - r) * cnt
                    else:
                        offs += [total] * (end - r)
                    r = end
                ncs = [cs_[r] if ncs[r] else 0 for r in range(b_n)]
                pooled = mx.concatenate(rows, 0) if rows else _dummy(mx.uint8)
                # Power-of-two lengths bound the cached aranges while the selection width grows.
                ci = mx.where(valid, _arange_i32(1 << (cmax - 1).bit_length())[:cmax], -1)
            cat = (key, pooled, ncs, cs_, offs, ci, cmax)
            memo["_batched_compressed"] = cat
        _, pooled, ncs, cs_, offs, ci, cmax = cat
    else:
        pooled, ncs, cs_, offs, ci, cmax = _dummy(mx.uint8), [0] * b_n, [0] * b_n, [0] * b_n, _dummy(mx.int32), 1
    use_tree_wi = win_idx is not None
    if use_tree_wi:
        wi_arr = win_idx.reshape(-1).astype(mx.int32)
        wis = w
        nw_bound = int(win.shape[1]) if win.ndim >= 2 else int(win.size // (d + d // 32))
        win_offs = [0] * b_n
    else:
        wi_arr = _arange_i32(w)
        wis = 0
        nw_bound = w
        if win_offs is None:
            win_offs = [r * w for r in range(b_n)]
    if not use_tree_wi and DN.sparse_attention_supported(h, d):
        bk = DN.ATTN_BLOCK_KEYS
        nbs = [max(1, (w + cr + bk - 1) // bk) for cr in cs_]
        nbmax = max(nbs)
        meta = mx.array([[w, cs_[r], nw_bound, ncs[r], nbs[r], offs[r], cmax, nbmax, win_offs[r]] for r in range(b_n)], mx.int32)
        return DN.sparse_attention_nax(
            q, win, pooled, wi_arr, ci, att.attn_sink, cos, sin, meta, d, h,
            c.rope_head_dim, nbmax, _const((d**-0.5,)),
        )
    if _flash_splitk_supported(h, d):
        nss = [_flash_split_count(h, w + cr) for cr in cs_]
        nsmax = max(nss)
        meta = mx.array([[w, cs_[r], nw_bound, ncs[r], nss[r], offs[r], cmax, nsmax, win_offs[r]] for r in range(b_n)], mx.int32)
        tmpl = [("D", d), ("H", h), ("WIS", wis)]
        pv_part, m_part, d_part = DL.kernel("attn_flash_splitk_bq")(
            inputs=[q, win, pooled, wi_arr, ci, meta, _const((d**-0.5,))],
            template=tmpl,
            grid=(h // 8 * 512, nsmax, b_n),
            threadgroup=(512, 1, 1),
            output_shapes=[(b_n * h * nsmax * d,), (b_n * h * nsmax,), (b_n * h * nsmax,)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        return DL.kernel("o_merge_flash_splitk_bq")(
            inputs=[pv_part, m_part, d_part, att.attn_sink, meta, cos, sin],
            template=[("NH", h), ("HD", d), ("RD", c.rope_head_dim), ("TPG", 256)],
            grid=((h * d // 32 + 7) // 8 * 256, b_n, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(b_n * h * d,)],
            output_dtypes=[_aq_dtype()],
        )[0].reshape(b_n, h * d)
    nbs = [max(1, (w + cr + 63) // 64) for cr in cs_]
    nbmax = max(nbs)
    meta = mx.array([[w, cs_[r], nw_bound, ncs[r], nbs[r], offs[r], cmax, nbmax, win_offs[r]] for r in range(b_n)], mx.int32)
    tmpl = [("D", d), ("H", h), ("WIS", wis)]
    grid = (h // 8 * 1024, nbmax, b_n)
    s, bmax = DL.kernel("attn_scores_bq")(
        inputs=[q, win, pooled, wi_arr, ci, meta, _const((d**-0.5,))],
        template=tmpl, grid=grid, threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * h * nbmax * 64,), (b_n * h * nbmax,)], output_dtypes=[mx.float32, mx.float32])
    pv, den = DL.kernel("attn_pv_bq")(
        inputs=[win, pooled, wi_arr, ci, meta, s, bmax],
        template=tmpl, grid=grid, threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * h * nbmax * d,), (b_n * h * nbmax,)], output_dtypes=[mx.float32, mx.float32])
    return DL.kernel("o_merge_bq")(
        inputs=[pv, den, bmax, att.attn_sink, meta, cos, sin],
        template=[("NH", h), ("HD", d), ("RD", c.rope_head_dim), ("TPG", 1024)],
        grid=((h * d // 32 + 31) // 32 * 1024, b_n, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * h * d,)], output_dtypes=[_aq_dtype()])[0].reshape(b_n, h * d)


def flush_pending_post(shared, shape, c):
    """Materialize a deferred inter-layer hc_post into ``h`` (0.0 ULP bit-exact)."""
    pending = shared.pop("_pending_post", None)
    if pending is None:
        return None
    f, h2, fo, fc = pending
    if f.ndim == 1:
        return hc_post(f, h2, fo, fc, c).reshape(shape)
    return hc_post_nb(f, h2, fo, fc, c).reshape(shape)


def decode_block_nb(blk, h, pre, caches, shareds, starts, c, together=True):
    """decode_block for B requests at their own positions. h: [B, 1, hc, dim] bf16, pre:
    [B, 1, hc]; caches / shareds / starts: per request. Weight-streaming kernels run once for
    the batch; window, compressor, indexer and attention run per request."""
    b_n = h.shape[0]
    hc, dim = c.hc_mult, c.dim
    att = blk.attn
    ratio = c.compress_ratios[att._layer]
    pending = shareds[0].pop("_pending_post", None)
    if pending is not None:
        sub_p, h_p, post_p, comb_p = pending
        coef_a, x, xq, hf = mix_nb(
            blk, "attn", c, h_p, pre.reshape(b_n, hc),
            sub=sub_p, post=post_p, comb=comb_p,
        )
    else:
        hf = h.reshape(b_n, hc * dim)
        coef_a, x, xq, _ = mix_nb(blk, "attn", c, hf, pre.reshape(b_n, hc))
    ap, ao, ac = coef_a[:, :hc], coef_a[:, hc:2 * hc], coef_a[:, 2 * hc:]
    tiles = DM.use_mma(b_n) or getattr(blk, "_omlx_verify_exact", False)
    # Below MMA_MIN_BATCH, MXFP8 projections take matrix tiles only where requests verify
    # together (their shared verify runs on tiles); the rows kernels are faster there.
    mx_tiles = DM.use_mma(b_n) or (together and getattr(blk, "_omlx_verify_exact", False))
    exact = getattr(blk, "_omlx_verify_exact", False)
    qa, kv_in = _qa_kv_nb(att, x, xq, mx_tiles, exact)
    cos, sin = _cos_sin_nb(c, bool(ratio), starts)
    qr, qrq, packed = attn_mid_nb(att, qa, kv_in, cos, sin, c)
    q = _q_nb(att, qr, qrq, cos, sin, c, mx_tiles, exact)
    oq = batched_attention(att, q, packed, x, qr, caches, shareds, starts, cos, sin, c)
    if oq is None:   # a request still filling its window: per-request attention
        xs, qrs, qs, ps = mx.split(x, b_n), mx.split(qr, b_n), mx.split(q, b_n), mx.split(packed, b_n)
        cs, ss = mx.split(cos, b_n), mx.split(sin, b_n)
        oq = mx.concatenate([attention_core(att, xs[r].reshape(-1), qrs[r].reshape(-1), qs[r].reshape(-1), ps[r].reshape(-1),
                                            caches[r], shareds[r], starts[r], cs[r].reshape(-1), ss[r].reshape(-1), c)[None]
                             for r in range(b_n)])
    a = blk.sum_ranks(_out_nb(att, oq, c, tiles, mx_tiles, exact))
    coef_f, x2, _, h2 = mix_nb(blk, "ffn", c, hf, ap, sub=a, post=ao, comb=ac)
    fp, fo, fc = coef_f[:, :hc], coef_f[:, hc:2 * hc], coef_f[:, 2 * hc:]
    f = blk.sum_ranks(_ffn_nb(blk, x2, c, tiles))
    if shareds[0].get("_defer_post"):
        shareds[0]["_pending_post"] = (f, h2, fo, fc)
        return h2.reshape(b_n, 1, hc, dim), fp.reshape(b_n, 1, hc)
    h3 = hc_post_nb(f, h2, fo, fc, c)
    return h3.reshape(b_n, 1, hc, dim), fp.reshape(b_n, 1, hc)


def decode_block_verify(blk, h, pre, cache, shared, start, c):
    """Block.__call__ for an MTP verify block: R consecutive tokens of one request at
    positions start .. start + R - 1 (h: [1, R, hc, dim] bf16, pre: [1, R, hc]).

    Every token gets bit for bit what decode_block computes for it when the tokens are
    decoded one at a time, so speculative decoding cannot change greedy output:
      * the stages that stream weights run once for the R rows with the batch-invariant
        kernels (no matrix tiles: each row is the single-token arithmetic);
      * the compressor and indexer run once for the block (compress_index_block: projections
        row by row, each token's selection masked to the keys it sees) when every token
        selects index_topk keys, else token by token, each token with its own shared-state
        dict, since a token only sees the cache up to itself;
      * the sparse attention runs once for the block, each token over the window
        attention_core would build for it (window_attention_bq), or token by token while
        the window is still filling.
    The verify rollback states that Attention and Compressor record for a block
    (DSparkMixin.mtp_partial_rollback) are rebuilt from the same rows.
    """
    h3, fp = decode_block_verify_nb(blk, h, pre, [cache], [shared], [start], c)
    return h3, fp


def decode_block_short_prefill(blk, h, pre, cache, shared, start, c):
    """Block.__call__ for a short-suffix prefill (2 <= R <= MAX_BATCH) of one request.

    Uses the exact same fused batch-invariant kernels as ``decode_block_verify``
    (0.0-ULP parity with single-token decode) without triggering MTP verify hooks.
    """
    h3, fp = decode_block_verify_nb(blk, h, pre, [cache], [shared], [start], c)
    return h3, fp


def build_linear_window_indices(r_n: int, window_size: int, old_len: int) -> np.ndarray:
    """Exact ``[r_n, window_size]`` int32 window row indices for ``r_n`` consecutive tokens.

    Addresses ``full = concat(old[:, :old_len], new[0..r_n-1])`` and matches
    ``_window_idx(window_size, old_len + j)`` entry-for-entry (leading ``-1``
    padding while the sliding window is filling) so batched ``window_attention_bq``
    is 0.0-ULP bit-identical to ``r_n`` sequential ``split_attention`` calls.
    """
    if r_n < 1:
        raise ValueError("r_n must be positive")
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if old_len < 0 or old_len > window_size:
        raise ValueError(f"old_len {old_len} outside [0, {window_size}]")
    starts = old_len + np.arange(r_n, dtype=np.int32)[:, None] - window_size + 1
    idx = starts + np.arange(window_size, dtype=np.int32)[None, :]
    return np.where(idx >= 0, idx, -1).astype(np.int32)


def short_prefill_fused_eligible(
    length: int,
    *,
    inputs_embeds_is_none: bool,
    ced_tail_is_none: bool,
    skip_decoder: bool,
    start: int,
    has_sink_penalty: bool,
    stages_supported: bool,
) -> bool:
    """Whether a short-suffix prefill (``2 <= length <= MAX_BATCH``) can route through
    the fused ``decode_block_verify`` pipeline at 0.0-ULP single-token parity.

    When a model uses BOS-sink routing guards (``has_sink_penalty``), token 0 at
    ``start == 0`` omits the sink penalty while tokens ``> 0`` apply it; requiring
    ``start > 0`` whenever ``has_sink_penalty`` is set preserves exact routing.
    """
    return (
        2 <= int(length) <= MAX_BATCH
        and inputs_embeds_is_none
        and ced_tail_is_none
        and not skip_decoder
        and (not has_sink_penalty or int(start) > 0)
        and stages_supported
    )


def _verify_attention(att, x, qr, q, packed, cos, sin, cache, shared, start, c):
    """The per-request part of a verify block (decode_block_verify): window, compressor,
    indexer and sparse attention of R consecutive tokens from `start`, with the rollback
    states. Returns act_quant(o) [R, H*D]."""
    prepared = _verify_prepare(att, x, qr, q, packed, cos, sin, cache, shared, start, c)
    if prepared[0] == "done":
        return prepared[1]
    if prepared[0] == "bq_idx":
        _, full, parts, memo, win_idx = prepared
        return window_attention_bq(att, q, full, parts, memo, cos, sin, c, win_idx=win_idx)
    _, full, parts, memo = prepared
    return window_attention_bq(att, q, full, parts, memo, cos, sin, c, win_offs=list(range(1, x.shape[0] + 1)))


def _verify_prepare(att, x, qr, q, packed, cos, sin, cache, shared, start, c):
    r_n = x.shape[0]
    layer = att._layer
    ratio = c.compress_ratios[layer]
    state = getattr(cache, "_mtp_verify_state", None)
    old = cache[1]
    old_len = min(start, c.window_size, 0 if old is None else int(old.shape[1]))
    pooling = state is not None and ratio > 1 and layer in c.kv_source_layers
    if pooling:
        rem = start % ratio
        pending = [(cache[4][:, :rem], cache[5][:, :rem])] if rem else []
    tokens = shared.setdefault("_verify_tokens", [{} for _ in range(r_n)])
    w = c.window_size
    new = packed.reshape(1, r_n, -1)
    full = mx.concatenate([old[:, :old_len], new], 1) if old_len else new
    cache[1] = full[:, -w:]
    parts = None
    if ratio and block_index_ok(c, start):
        # Records the compressor's verify state itself.
        parts = compress_index_block(att, x, qr, cache, tokens[0], start, c)
        pooling = False
    elif ratio:
        parts = []
        for j in range(r_n):
            parts.append(compress_index(att, x[j], qr[j], cache, tokens[j], start + j, c))
            if pooling:
                # Compressor.__call__ recorded (pending rows + this token's projection).
                kv, gate = state["compressor"]
                pending.append((kv[:, -1:], gate[:, -1:]))
    if old_len == w:
        result = ("bq", full, parts, tokens[0])
    else:
        win_idx = mx.array(build_linear_window_indices(r_n, w, old_len), mx.int32)
        result = ("bq_idx", full, parts, tokens[0], win_idx)
    if state is not None:
        # Attention.__call__'s verify-block window: the kept rows, then the block's rows.
        state["window"] = full
        if pooling:
            state["compressor"] = tuple(mx.concatenate([p[i] for p in pending], 1) for i in (0, 1))
    return result


def decode_block_verify_nb(blk, h, pre, caches, shareds, starts, c):
    """decode_block_verify for B requests' verify blocks of R tokens each (h: [B, R, hc,
    dim], pre: [B, R, hc]; caches / shareds / starts per request). The weight-streaming
    kernels run once for all B * R rows; they are per-row arithmetic (rows kernels, or
    matrix tiles whose padded columns never mix), so each request gets the result its own
    decode_block_verify gives. The window, compressor, indexer and attention run per
    request."""
    b_n, r_n = h.shape[0], h.shape[1]
    t_n = b_n * r_n
    hc, dim = c.hc_mult, c.dim
    att = blk.attn
    ratio = c.compress_ratios[att._layer]
    pending = shareds[0].pop("_pending_post", None)
    if pending is not None:
        sub_p, h_p, post_p, comb_p = pending
        coef_a, x, xq, hf = mix_nb(
            blk, "attn", c, h_p, pre.reshape(t_n, hc),
            sub=sub_p, post=post_p, comb=comb_p,
        )
    else:
        hf = h.reshape(t_n, hc * dim)
        coef_a, x, xq, _ = mix_nb(blk, "attn", c, hf, pre.reshape(t_n, hc))
    ap, ao, ac = coef_a[:, :hc], coef_a[:, hc:2 * hc], coef_a[:, 2 * hc:]
    tiles = getattr(blk, "_omlx_verify_exact", False)
    # One request keeps one-token decode's MXFP8 row kernels; several requests run on matrix
    # tiles, as their batched decode does.
    mx_tiles = tiles and b_n > 1
    qa, kv_in = _qa_kv_nb(att, x, xq, mx_tiles, True)
    positions = [s + j for s in starts for j in range(r_n)]
    cos, sin = _cos_sin_nb(c, bool(ratio), positions)
    qr, qrq, packed = attn_mid_nb(att, qa, kv_in, cos, sin, c)
    q = _q_nb(att, qr, qrq, cos, sin, c, mx_tiles, True)
    if b_n == 1:
        oq = _verify_attention(att, x, qr, q, packed, cos, sin, caches[0], shareds[0], starts[0], c)
    else:
        w = c.window_size
        rows = [slice(r * r_n, (r + 1) * r_n) for r in range(b_n)]
        all_full = all(
            min(starts[r], w, 0 if caches[r][1] is None else int(caches[r][1].shape[1])) == w
            for r in range(b_n)
        )
        if all_full and (not ratio or all(block_index_ok(c, s) for s in starts)):
            fulls = []
            for r, sl in enumerate(rows):
                full = mx.concatenate([caches[r][1][:, :w], packed[sl].reshape(1, r_n, -1)], 1)
                caches[r][1] = full[:, -w:]
                state = getattr(caches[r], "_mtp_verify_state", None)
                if state is not None:
                    state["window"] = full
                fulls.append(full)
            win = mx.concatenate(fulls, 0)
            tokens_list = [shareds[r].setdefault("_verify_tokens", [{} for _ in range(r_n)])[0] for r in range(b_n)]
            parts = compress_index_block_nb(att, x, qr, caches, tokens_list, starts, r_n, c) if ratio else None
            memo = shareds[0].setdefault("_verify_batch", {})
            win_offs = [r * (w + r_n) + j + 1 for r in range(b_n) for j in range(r_n)]
            oq = window_attention_bq(att, q, win, parts, memo, cos, sin, c, win_offs=win_offs)
        else:
            prepared = [
                _verify_prepare(att, x[sl], qr[sl], q[sl], packed[sl], cos[sl], sin[sl],
                                caches[r], shareds[r], starts[r], c)
                for r, sl in enumerate(rows)
            ]
            if all(p[0] == "bq" for p in prepared):
                win = mx.concatenate([p[1] for p in prepared], 0)
                parts = None if prepared[0][2] is None else [part for p in prepared for part in p[2]]
                memo = shareds[0].setdefault("_verify_batch", {})
                win_offs = [r * (w + r_n) + j + 1 for r in range(b_n) for j in range(r_n)]
                oq = window_attention_bq(att, q, win, parts, memo, cos, sin, c, win_offs=win_offs)
            else:
                oq = mx.concatenate([
                    p[1]
                    if p[0] == "done"
                    else (
                        window_attention_bq(
                            att, q[sl], p[1], p[2], p[3], cos[sl], sin[sl], c, win_idx=p[4]
                        )
                        if p[0] == "bq_idx"
                        else window_attention_bq(
                            att, q[sl], p[1], p[2], p[3], cos[sl], sin[sl], c, win_offs=list(range(1, r_n + 1))
                        )
                    )
                    for p, sl in zip(prepared, rows)
                ], 0)
    a = blk.sum_ranks(_out_nb(att, oq, c, tiles, mx_tiles, True))
    coef_f, x2, _, h2 = mix_nb(blk, "ffn", c, hf, ap, sub=a, post=ao, comb=ac)
    fp, fo, fc = coef_f[:, :hc], coef_f[:, hc:2 * hc], coef_f[:, 2 * hc:]
    f = blk.sum_ranks(_ffn_nb(blk, x2, c, tiles))
    if shareds[0].get("_defer_post"):
        shareds[0]["_pending_post"] = (f, h2, fo, fc)
        return h2.reshape(b_n, r_n, hc, dim), fp.reshape(b_n, r_n, hc)
    h3 = hc_post_nb(f, h2, fo, fc, c)
    return h3.reshape(b_n, r_n, hc, dim), fp.reshape(b_n, r_n, hc)


def compress_index_tree(att, x, qr, cache, shared, start, c, tree):
    """Exact CSA2 compressor and indexer over an N-node speculative tree (N <= 16).

    Handles both ratio == 1 and ratio > 1, candidate pre-filtering, and exact
    logical-to-physical ID remapping so every tree node attends ONLY to the
    committed prefix plus compressed groups completed along its own ancestor
    spine. Records spine-compaction tensors in ``cache._mtp_verify_state``
    without polluting ``cache[2]`` / ``cache[3]`` with side-branch rows.
    """
    from .language import rope
    from .speculative_tree import build_tree_compressed_plan

    layer = att._layer
    ratio = c.compress_ratios[layer]
    if not ratio:
        return None
    kv_source = layer in c.kv_source_layers
    index_source = layer in c.index_source_layers
    if not (kv_source or index_source):
        return shared["tree_parts"]

    r_n = int(x.shape[0])
    x3 = x.reshape(1, r_n, -1)
    state = getattr(cache, "_mtp_verify_state", None)

    if kv_source:
        plan = build_tree_compressed_plan(tree.parent_idx, start, ratio)
        if cache[2] is None:
            cache[2] = pack_activation(
                mx.zeros((1, 0, c.head_dim), x.dtype),
                bits=4,
                group_size=16,
                e4m3_scale=True,
            )
        prefix_kv = cache[2][:, : plan.prefix_groups]
        if cache[3] is None:
            cache[3] = pack_activation(
                mx.zeros((1, 0, c.index_head_dim), x.dtype), bits=4
            )
        prefix_idx_k = cache[3][:, : plan.prefix_groups]

        comp = att.compressor
        proj = _compress_proj_nax(comp, x3)
        m_groups = len(plan.completing_nodes)
        if ratio == 1:
            kv_raw = proj[0] if proj is not None else _rows(comp.wkv, x3)
            group_latent = comp.norm(kv_raw) if m_groups > 0 else None
        else:
            if proj is not None:
                kv_p, gate_p = proj
            else:
                x32 = x3.astype(mx.float32)
                kv_p, gate_p = _rows(comp.wkv, x32), _rows(comp.wgate, x32)
            if plan.rem:
                full_kv = mx.concatenate([cache[4][:, : plan.rem], kv_p], 1)
                full_gate = mx.concatenate([cache[5][:, : plan.rem], gate_p], 1)
            else:
                full_kv, full_gate = kv_p, gate_p
            if state is not None:
                state["compressor"] = (full_kv, full_gate)
            if m_groups > 0:
                g_idx = mx.array(plan.group_gather_indices.reshape(-1), mx.int32)
                g_kv = mx.take(full_kv[0], g_idx, axis=0).reshape(1, m_groups, ratio, -1)
                g_gate = mx.take(full_gate[0], g_idx, axis=0).reshape(1, m_groups, ratio, -1)
                pooled_l = mx.sum(g_kv * mx.softmax(g_gate, axis=2), axis=2)
                group_latent = comp.norm(pooled_l.astype(x.dtype))
            else:
                group_latent = None

        if group_latent is not None:
            tree_group_kv = pack_activation(
                rope(group_latent, plan.group_positions, c, True),
                bits=4,
                group_size=16,
                e4m3_scale=True,
            )
            if hasattr(att, "indexer"):
                tree_group_idx_k = pack_activation(
                    rope(
                        att.indexer.k_norm(_index_wk(att.indexer, group_latent)),
                        plan.group_positions,
                        c,
                        True,
                    ),
                    bits=4,
                )
            else:
                tree_group_idx_k = _empty(
                    (1, 0, c.index_head_dim // 2 + c.index_head_dim // 32), mx.uint8
                )
            pooled_all = (
                mx.concatenate([prefix_kv, tree_group_kv], 1)
                if plan.prefix_groups
                else tree_group_kv
            )
        else:
            tree_group_kv = _empty((1, 0, c.head_dim // 2 + c.head_dim // 16), mx.uint8)
            tree_group_idx_k = _empty(
                (1, 0, c.index_head_dim // 2 + c.index_head_dim // 32), mx.uint8
            )
            pooled_all = prefix_kv

        if state is not None:
            state["tree_prefix_kv"] = prefix_kv
            state["tree_group_kv"] = tree_group_kv
            state["tree_prefix_idx_k"] = prefix_idx_k
            state["tree_group_idx_k"] = tree_group_idx_k
            state["tree_compress_plan"] = plan
        shared["tree_kv"] = pooled_all
        shared["tree_prefix_idx_k"] = prefix_idx_k
        shared["tree_group_idx_k"] = tree_group_idx_k
        shared["tree_compress_plan"] = plan

    if index_source:
        idx = att.indexer
        plan = shared["tree_compress_plan"]
        prefix_idx_k = shared["tree_prefix_idx_k"]
        tree_group_idx_k = shared["tree_group_idx_k"]
        q_positions = [start + p for p in tree.pos_offsets]
        q_idx, w_idx = _index_queries(idx, x3, qr.reshape(1, r_n, -1), q_positions)
        pg = plan.prefix_groups
        m_groups = len(plan.completing_nodes)
        total_w = pg + plan.max_new_groups

        if 0 <= c.candidate_source_layer < layer:
            cand_logical = idx.candidate_rows(shared["tree_candidates"])
            full_idx_k = (
                mx.concatenate([prefix_idx_k, tree_group_idx_k], 1)
                if pg and m_groups
                else (tree_group_idx_k if m_groups else prefix_idx_k)
            )
            if plan.max_new_groups > 0:
                is_new = cand_logical >= pg
                step = mx.where(
                    is_new, mx.minimum(cand_logical - pg, plan.max_new_groups - 1), 0
                )
                in_range = cand_logical < pg + plan.max_new_groups
                qlg_mx = mx.array(plan.query_local_groups, mx.int32)
                mapped_loc = mx.take_along_axis(qlg_mx[None], step, axis=-1)
                phys_cand = mx.where(
                    is_new,
                    mx.where(in_range & (mapped_loc >= 0), pg + mapped_loc, -1),
                    cand_logical,
                )
            else:
                phys_cand = mx.where(cand_logical < pg, cand_logical, -1)
            n_full = int(full_idx_k.shape[1])
            if n_full > 0 and phys_cand.shape[-1] > 0:
                scores = packed_index_scores(
                    q_idx, full_idx_k, w_idx, n_full - 1, 1, phys_cand
                )
                phys_ids = index_select(
                    scores, min(c.index_topk, int(phys_cand.shape[-1])), phys_cand
                )
            else:
                phys_ids = _empty((1, r_n, 0), mx.int32)
        else:
            if pg > 0:
                prefix_scores = packed_index_scores(
                    q_idx, prefix_idx_k, w_idx, pg - 1, 1
                )
            else:
                prefix_scores = _empty((1, r_n, 0), mx.float32)

            if plan.max_new_groups > 0 and m_groups > 0:
                raw_tree_scores = packed_index_scores(
                    q_idx, tree_group_idx_k, w_idx, m_groups - 1, 1
                )
                qlg = plan.query_local_groups
                qlg_arr = mx.array(np.maximum(qlg, 0), mx.int32)
                qlg_valid = mx.array(qlg >= 0, mx.bool_)
                gathered = mx.take_along_axis(raw_tree_scores[0], qlg_arr, axis=-1)
                tree_scores = mx.where(qlg_valid, gathered, -mx.inf)[None]
                scores = (
                    mx.concatenate([prefix_scores, tree_scores], axis=-1)
                    if pg > 0
                    else tree_scores
                )
            else:
                scores = prefix_scores

            if total_w > 0:
                k_sel = min(c.index_topk, total_w)
                logical_ids = index_select(scores, k_sel)
                if layer == c.candidate_source_layer:
                    bs = c.candidate_block_size
                    n_blocks = (total_w + bs - 1) // bs
                    pad_w = n_blocks * bs - total_w
                    padded = (
                        mx.pad(scores, [(0, 0), (0, 0), (0, pad_w)], constant_values=-mx.inf)
                        if pad_w
                        else scores
                    )
                    block_scores = padded.reshape(1, r_n, n_blocks, bs).max(-1)
                    latest_b = mx.array(
                        [(v - 1) // bs if v > 0 else -1 for v in plan.query_visible_groups],
                        mx.int32,
                    )[None, :, None]
                    block_scores = mx.where(
                        mx.arange(n_blocks, dtype=mx.int32)[None, None, :] == latest_b,
                        mx.inf,
                        block_scores,
                    )
                    shared["tree_candidates"] = index_select(
                        block_scores, min(c.candidate_topk_blocks, n_blocks)
                    )
                if plan.max_new_groups > 0:
                    is_new = logical_ids >= pg
                    step = mx.where(is_new, logical_ids - pg, 0)
                    qlg_mx = mx.array(plan.query_local_groups, mx.int32)
                    mapped_loc = mx.take_along_axis(qlg_mx[None], step, axis=-1)
                    phys_ids = mx.where(
                        is_new,
                        mx.where(mapped_loc >= 0, pg + mapped_loc, -1),
                        logical_ids,
                    )
                else:
                    phys_ids = logical_ids
            else:
                phys_ids = _empty((1, r_n, 0), mx.int32)
                if layer == c.candidate_source_layer:
                    shared["tree_candidates"] = _empty((1, r_n, 0), mx.int32)
        shared["tree_idx"] = phys_ids

    kv, ids = shared["tree_kv"], shared["tree_idx"]
    shared["tree_parts"] = [(kv, ids[:, j : j + 1]) for j in range(r_n)]
    return shared["tree_parts"]


def decode_block_verify_tree(blk, h, pre, cache, shared, start, c, tree):
    """Block.__call__ for an N-node speculative verification tree (N <= 16).

    Reuses all weight-streaming fused kernels (mix_nb, wq_a+wkv, attn_mid_nb,
    TG-cached wq_b+RoPE, expert-grouped MXFP4 MoE, inter-layer hc_post deferral)
    with exact per-node RoPE positions, causal tree window attention indices,
    and causal CSA2 tree compression/indexing. Strictly 0.0-ULP bit-identical
    to decode_block_verify when tree.is_linear is True.
    """
    from .speculative_tree import build_tree_window_indices

    r_n = int(h.shape[1])
    hc, dim = c.hc_mult, c.dim
    att = blk.attn
    ratio = c.compress_ratios[att._layer]
    pending = shared.pop("_pending_post", None)
    if pending is not None:
        sub_p, h_p, post_p, comb_p = pending
        coef_a, x, xq, hf = mix_nb(
            blk, "attn", c, h_p, pre.reshape(r_n, hc),
            sub=sub_p, post=post_p, comb=comb_p,
        )
    else:
        hf = h.reshape(r_n, hc * dim)
        coef_a, x, xq, _ = mix_nb(blk, "attn", c, hf, pre.reshape(r_n, hc))
    ap, ao, ac = coef_a[:, :hc], coef_a[:, hc : 2 * hc], coef_a[:, 2 * hc :]
    tiles = getattr(blk, "_omlx_verify_exact", False)
    qa, kv_in = _qa_kv_nb(att, x, xq, False, True)
    positions = [start + p for p in tree.pos_offsets]
    cos, sin = _cos_sin_nb(c, bool(ratio), positions)
    qr, qrq, packed = attn_mid_nb(att, qa, kv_in, cos, sin, c)
    q = _q_nb(att, qr, qrq, cos, sin, c, False, True)

    old = cache[1]
    old_len = min(start, c.window_size, 0 if old is None else int(old.shape[1]))
    new = packed.reshape(1, r_n, -1)
    full = mx.concatenate([old[:, :old_len], new], 1) if old_len else new
    state = getattr(cache, "_mtp_verify_state", None)
    if state is not None:
        state["window"] = full
        state["tree"] = tree
        state["old_len"] = old_len
    # Leave cache[1] valid for inspection until mtp_tree_commit compacts onto accept_path.
    cache[1] = full[:, -c.window_size :]

    win_idx_np = build_tree_window_indices(tree.parent_idx, c.window_size, old_len)
    win_idx = mx.array(win_idx_np, mx.int32)
    parts = compress_index_tree(att, x, qr, cache, shared, start, c, tree) if ratio else None
    memo = shared.setdefault("_verify_tree_memo", {})
    oq = window_attention_bq(
        att, q, full, parts, memo, cos, sin, c, win_idx=win_idx
    )
    a = blk.sum_ranks(_out_nb(att, oq, c, tiles, False, True))
    coef_f, x2, _, h2 = mix_nb(blk, "ffn", c, hf, ap, sub=a, post=ao, comb=ac)
    fp, fo, fc = coef_f[:, :hc], coef_f[:, hc : 2 * hc], coef_f[:, 2 * hc :]
    f = blk.sum_ranks(_ffn_nb(blk, x2, c, tiles))
    if shared.get("_defer_post"):
        shared["_pending_post"] = (f, h2, fo, fc)
        return h2.reshape(1, r_n, hc, dim), fp.reshape(1, r_n, hc)
    h3 = hc_post_nb(f, h2, fo, fc, c)
    return h3.reshape(1, r_n, hc, dim), fp.reshape(1, r_n, hc)


def draft_block_nb(blk, h, pre, items, c):
    """A DSpark stage over B requests' draft blocks (h: [B, R, hc, dim], pre: [B, R, hc]):
    every block row attends to its request's full context ring (items) and its whole block,
    one window of window_size + R rows."""
    b_n, r_n = h.shape[0], h.shape[1]
    t_n = b_n * r_n
    hc, dim, w = c.hc_mult, c.dim, c.window_size
    att = blk.attn
    hf = h.reshape(t_n, hc * dim)
    coef_a, x, xq, _ = mix_nb(blk, "attn", c, hf, pre.reshape(t_n, hc))
    ap, ao, ac = coef_a[:, :hc], coef_a[:, hc:2 * hc], coef_a[:, 2 * hc:]
    mma = DM.use_mma(t_n)
    qa, kv_in = gemv_fp8_nb(xq, att.wq_a, att.wkv, mma=mma)
    cos, sin = _cos_sin_nb(c, False, [item.offset + j for item in items for j in range(r_n)])
    _, qrq, packed = attn_mid_nb(att, qa, kv_in, cos, sin, c)
    q = wqb_rope_nb(att, qrq, cos, sin, c, mma)
    block = packed.reshape(b_n, r_n, -1)
    win = mx.concatenate([part for b, item in enumerate(items) for part in (pack_activation(item.keys[0, 0]), block[b])])
    span = w + r_n
    oq = window_attention_bq(att, q, win, None, {}, cos, sin, c, win_offs=[b * span for b in range(b_n) for _ in range(r_n)], window=span)
    a = gemv_fp8_nb(woa_nb(att, oq, c, mma), att.wo_b, mma=mma)[0]
    coef_f, x2, _, h2 = mix_nb(blk, "ffn", c, hf, ap, sub=a, post=ao, comb=ac)
    fp, fo, fc = coef_f[:, :hc], coef_f[:, hc:2 * hc], coef_f[:, 2 * hc:]
    f = DM.fused_decode_moe_nb(blk.ffn, x2, c, mma=mma)[0]
    h3 = hc_post_nb(f, h2, fo, fc, c)
    return h3.reshape(b_n, r_n, hc, dim), fp.reshape(b_n, r_n, hc)


def supported(blk, c):
    """Support check for a decoder block (cached on the block): the layouts the fused
    kernels read (MXFP8 or affine attention projections with FP8-quantized inputs, an exactly
    MXFP8-representable bf16 wo_a, MXFP4 / MXFP8 / affine routed and MXFP8 / affine shared
    experts) and the shapes they assume. Anything else keeps the unfused path. A supported
    block keeps its wo_a as MXFP8 only (see _woa_mxfp8)."""
    ok = getattr(blk, "_fused_decode_ok", None)
    if ok is None:
        att = blk.attn
        ok = bool(
            c.hc_mult == 4
            and c.dim % 1024 == 0
            and c.head_dim % 256 == 0   # split_attention's layout (V4.1: 512)
            and c.n_heads % 8 == 0
            and (
                (
                    all(_fused_projection(getattr(att, n)) for n in ("wq_a", "wkv", "wq_b", "wo_b"))
                    and DM.supported(blk.ffn, _empty((1, 1, c.dim), mx.bfloat16), c)
                )
                or _trellis_ok(blk, c)
            )
            and _woa_mxfp8(att) is not None
        )
        object.__setattr__(blk, "_fused_decode_ok", ok)
    return ok


def decode_block(blk, h, pre, cache, shared, start, c):
    """Block.__call__ for one token. h: [1, 1, hc, dim] bf16, pre: [1, 1, hc] fp32."""
    hc, dim = c.hc_mult, c.dim
    pending = shared.pop("_pending_post", None)
    if pending is not None:
        sub_p, h_p, post_p, comb_p = pending
        coef_a, x, xq, hf = mix(
            blk, "attn", c, h_p, pre.reshape(-1),
            sub=sub_p, post=post_p, comb=comb_p,
        )
    else:
        hf = h.reshape(-1)
        coef_a, x, xq, _ = mix(blk, "attn", c, hf, pre.reshape(-1))
    ap, ao, ac = coef_a[:hc], coef_a[hc:2 * hc], coef_a[2 * hc:]
    tiles = getattr(blk, "_omlx_verify_exact", False)
    a = blk.sum_ranks(decode_attention(blk.attn, x, xq, cache, shared, start, c, tiles))
    coef_f, x2, _, h2 = mix(blk, "ffn", c, hf, ap, sub=a, post=ao, comb=ac)
    fp, fo, fc = coef_f[:hc], coef_f[hc:2 * hc], coef_f[2 * hc:]
    if tiles or isinstance(blk.ffn.experts, TrellisExperts):
        f = _ffn_nb(blk, x2.reshape(1, -1), c, True).reshape(-1)
    else:
        f = DM.fused_decode_moe(blk.ffn, x2.reshape(1, 1, -1), c)[0].reshape(-1)
    f = blk.sum_ranks(f)
    if shared.get("_defer_post"):
        shared["_pending_post"] = (f, h2, fo, fc)
        return h2.reshape(1, 1, hc, dim), fp.reshape(1, 1, hc)
    h3 = hc_post(f, h2, fo, fc, c)
    return h3.reshape(1, 1, hc, dim), fp.reshape(1, 1, hc)
