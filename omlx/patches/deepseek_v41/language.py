# SPDX-License-Identifier: MIT
"""MLX reference port of DeepSeek V4.1 CSA2 and single-pass mHC.

The official inference code is the numerical specification. Unlike its global
shared_attn and module buffers, all persistent state belongs to request caches.
Batch rows are evaluated independently so late admission cannot share history.
"""

import math
import threading
from contextlib import contextmanager, nullcontext
from functools import cache, lru_cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.pipeline import PipelineMixin
from mlx_lm.models.switch_layers import SwitchLinear

from omlx.custom_kernels.attention import fast as attention_fast
from omlx.custom_kernels.nax import is_nax_available
from omlx.custom_kernels.quant_matmul import fast as quant_fast
from omlx.prefill.packed import packed_batch_of
from omlx.utils.hardware import get_max_working_set_bytes

from ...oqh.trellis import TrellisExperts, fold_shared
from ..deepseek_v4.switch_layers import _block_config, _build_mxfp4_blocks
from . import decode_fused, growth
from .a8 import dense_a8_pair, routed_experts_a8, shared_expert_a8
from .activation import (
    quantize_paired_swiglu_activation,
    quantize_swiglu_activation,
    rope_activation,
)
from .cache import DeepseekV41Cache
from .engram import Engram, NgramHash, build_compressed_token_map
from .head import project_argmax, project_logits
from .hyper_connection import (
    PROJECTION_WIDTH_MULTIPLE,
    fused_hc_post,
    fused_hc_post_pre_norm,
    fused_hc_pre_norm,
    fused_hc_projection,
    sinkhorn,
)
from .kernels import (
    index_select,
    packed_index_scores,
    packed_index_topk,
    packed_sparse_attention,
)
from .mtp import DSparkMixin
from .packed_attention import nax_packed_sparse_attention
from .quantization import QuantizedProjection, pack_activation, quantize_activation
from .routing import combine_sorted_experts


@mx.compile
def norm(x, weight, eps):
    f = x.astype(mx.float32)
    return (f * mx.rsqrt(mx.mean(f * f, -1, keepdims=True) + eps) * weight).astype(
        x.dtype
    )


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x):
        return norm(x, self.weight, self.eps)


def _rope_freqs(d, base, original_seq_len, factor, beta_fast, beta_slow):
    """DeepSeek-V4.1-Flash-1017 inference/model.py precompute_freqs_cis frequencies, fp32.

    Every elementwise step is the reference's own fp32 operation in the reference's order
    (exponent i/d, reciprocal, YaRN ramp and blend). The one transcendental, base**e, is
    taken correctly rounded. The reference evaluates it with CUDA powf, which is not
    correctly rounded, so its accuracy is unspecified; Metal's pow (upstream oMLX computed
    the table on the GPU) is within 1 ulp on these exponents, i.e. at most 0.0015 rad of
    angle at position 200k. The exact value is the closest to the reference formula and the
    same on every platform; the table is built once per parameter set on the host.
    """
    return _rope_freqs_cached(int(d), float(base), int(original_seq_len), float(factor), float(beta_fast), float(beta_slow))


@cache
def _rope_freqs_cached(d, base, original_seq_len, factor, beta_fast, beta_slow):
    exps = (np.arange(0, d, 2, dtype=np.float32) / np.float32(d)).astype(np.float32)
    try:
        import mpmath

        mpmath.mp.prec = 128
        powers = np.array(
            [float(mpmath.power(mpmath.mpf(base), mpmath.mpf(float(e)))) for e in exps],
            np.float64,
        )
    except ImportError:  # float64 pow: < 1 ulp(double), so fp32 rounding is correct
        powers = np.power(np.float64(base), exps.astype(np.float64))
    freqs = (np.float32(1.0) / powers.astype(np.float32)).astype(np.float32)
    if original_seq_len > 0:
        def corrected(rotations):
            return d * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected(beta_fast)), 0)
        high = min(math.ceil(corrected(beta_slow)), d - 1)
        ramp = np.clip(
            ((np.arange(d // 2, dtype=np.float32) - np.float32(low)) / np.float32(max(high - low, 1e-3))).astype(np.float32),
            0, 1,
        ).astype(np.float32)
        smooth = (np.float32(1) - ramp).astype(np.float32)
        freqs = (
            ((freqs / np.float32(factor)).astype(np.float32) * (np.float32(1) - smooth)).astype(np.float32)
            + (freqs * smooth).astype(np.float32)
        ).astype(np.float32)
    return freqs


def _rope_positions(positions):
    """The _rope_table key of positions: (start, stop, step) of an arithmetic run with a
    nonzero step, else ("at", *positions) (e.g. batched decode rows, which may repeat)."""
    if isinstance(positions, range) and positions.step:
        return positions.start, positions.stop, positions.step
    values = np.asarray(positions, np.int64).reshape(-1)  # host sync unless a list or range
    step = int(values[1] - values[0]) if len(values) > 1 else 0
    if step and np.all(np.diff(values) == step):
        return int(values[0]), int(values[-1]) + step, step
    return ("at", *(int(v) for v in values))


@lru_cache(maxsize=32)   # a decode step or verify block needs one range per RoPE variant
def _rope_table(params, key):
    """cos/sin of the reference's fp32 angles fl32(pos * freq) (torch.outer output is fp32),
    evaluated in float64 and rounded once to fp32: correctly rounded except when the exact
    value lies within ~2^-29 relative of an fp32 midpoint. Computed once per position range
    and shared by every layer of the step."""
    freqs = _rope_freqs(*params)
    pos = np.array(key[1:]) if key[0] == "at" else np.arange(*key)
    angles = (pos.astype(np.float32)[:, None] * freqs[None, :]).astype(np.float32).astype(np.float64)
    return mx.array(np.cos(angles).astype(np.float32)), mx.array(np.sin(angles).astype(np.float32))


@mx.compile
def _rope_apply(x, cos, sin, inverse):
    d = cos.shape[-1] * 2
    shape = (1, cos.shape[0], *([1] * (x.ndim - 3)), d // 2)
    cos, sin = cos.reshape(shape), sin.reshape(shape)
    if inverse:
        sin = -sin  # freqs_cis.conj()
    tail = x[..., -d:].astype(mx.float32).reshape(*x.shape[:-1], d // 2, 2)
    a, b = tail[..., 0], tail[..., 1]
    # Complex product in fp32 (fusion/FMA of a*c - b*s is unspecified in the reference).
    rotated = mx.stack([a * cos - b * sin, a * sin + b * cos], -1)
    return mx.concatenate([x[..., :-d], rotated.reshape(*x.shape[:-1], d).astype(x.dtype)], -1)


def rope(
    x,
    positions,
    config,
    compressed,
    inverse=False,
    quantize=False,
    heads_major=False,
    groups=0,
):
    """RoPE of x [B, L, ..., D] at positions; quantize: act_quant of the result; heads_major:
    x is [B, H, L, D] and the result [B, L, H, D]. When groups > 0, returns grouped
    [B, groups, L, (H / groups) * D] layout directly."""
    params = (
        config.rope_head_dim,
        config.compress_rope_theta if compressed else config.rope_theta,
        config.original_seq_len if compressed else 0,
        config.rope_factor,
        config.beta_fast,
        config.beta_slow,
    )
    cos, sin = _rope_table(params, _rope_positions(positions))
    if (
        mx.default_device() == mx.gpu
        and x.size
        and x.ndim >= 3
        and (x.ndim == 4 or (not heads_major and not groups))
        and x.shape[-1] % 32 == 0
        and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and cos.shape[0] == x.shape[2 if heads_major else 1]
    ):
        return rope_activation(
            x, cos, sin, inverse, quantize, heads_major, groups=groups
        )
    if heads_major:
        x = x.transpose(0, 2, 1, 3)
    out = _rope_apply(x, cos, sin, inverse)
    out = quantize_activation(out) if quantize else out
    if groups > 0:
        b, length, heads, dim = out.shape
        return out.reshape(b, length, groups, (heads // groups) * dim).transpose(
            0, 2, 1, 3
        )
    return out


def candidate_block_ids(scores, lengths, count, block):
    width = scores.shape[-1]
    if not width:
        return mx.zeros((*scores.shape[:-1], 0), dtype=mx.int32)
    padded = mx.pad(
        scores,
        [(0, 0)] * (scores.ndim - 1) + [(0, -width % block)],
        constant_values=-float("inf"),
    )
    grouped = padded.reshape(*scores.shape[:-1], -1, block).max(-1)
    n = grouped.shape[-1]
    grouped = mx.where(
        (lengths > 0) & (mx.arange(n) == (lengths - 1) // block), float("inf"), grouped
    )
    chosen = mx.argsort(-grouped, axis=-1)[..., : min(count, n)]
    chosen = mx.sort(chosen, axis=-1).astype(mx.int32)
    valid = mx.take_along_axis(grouped, chosen, -1) > -float("inf")
    return mx.where(valid, chosen, -1)


def sparse_attention(q, selected, indices, sink, scale):
    scores = (
        mx.einsum("bshd,bskd->bshk", q.astype(mx.float32), selected.astype(mx.float32))
        * scale
    )
    scores = mx.where(indices[:, :, None, :] >= 0, scores, -float("inf"))
    sinks = mx.broadcast_to(sink[None, None, :, None], (*scores.shape[:-1], 1))
    weights = mx.softmax(mx.concatenate([scores, sinks], -1), axis=-1)[..., :-1]
    return mx.einsum("bshk,bskd->bshd", weights, selected.astype(mx.float32)).astype(
        q.dtype
    )


class Compressor(nn.Module):
    def __init__(self, c, ratio):
        super().__init__()
        self.wkv = nn.Linear(c.dim, c.head_dim, bias=False)
        self.norm = RMSNorm(c.head_dim, c.norm_eps)
        self.ratio = ratio
        if ratio > 1:
            self.wgate = nn.Linear(c.dim, c.head_dim, bias=False)

    def __call__(self, x, cache, start):
        r = self.ratio
        if r == 1:
            return self.norm(self.wkv(x))
        kv, gate = self.wkv(x.astype(mx.float32)), self.wgate(x.astype(mx.float32))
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
        return self.norm(pooled.astype(x.dtype))


class Indexer(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.wq_b = nn.Linear(
            c.q_lora_rank, c.index_n_heads * c.index_head_dim, bias=False
        )
        self.weights_proj = nn.Linear(c.dim, c.index_n_heads, bias=False)
        if layer in c.kv_source_layers:
            self.wk = nn.Linear(c.head_dim, c.index_head_dim, bias=False)
            self.k_norm = RMSNorm(c.index_head_dim, c.norm_eps)
        self._config, self._layer = c, layer

    def update_keys(self, latent, cache, shared, start, end, ratio, dtype, latent_start=None):
        """A kv-source layer's index keys of the rows start..end (cache[3], shared["index_k"]);
        latent: their compressed rows (None when none completes)."""
        c = self._config
        if self._layer not in c.kv_source_layers:
            return
        # CED keeps the query path on the tail while the key path still
        # spans the full chunk; latent_start marks that wider key origin.
        kv_start = start if latent_start is None else int(latent_start)
        kv_end = (
            end
            if latent_start is None
            else kv_start + (0 if latent is None else latent.shape[1])
        )
        previous = cache[3]
        previous = (
            previous[:, : kv_start // ratio]
            if previous is not None
            else pack_activation(mx.zeros((1, 0, c.index_head_dim), dtype), bits=4)
        )
        if latent is not None:
            pos = range(kv_start // ratio * ratio, kv_end // ratio * ratio, ratio)
            key = pack_activation(
                rope(self.k_norm(self.wk(latent)), pos, c, True), bits=4
            )
            previous = growth.append(cache, 3, previous, key, kv_start // ratio)
        shared["index_k"] = cache[3] = previous

    def candidate_rows(self, blocks):
        """The candidate key ids [1, L, n * block] of candidate blocks [1, L, n] (-1 stays -1)."""
        c = self._config
        candidates = blocks[..., None] * c.candidate_block_size + mx.arange(
            c.candidate_block_size
        )
        return mx.where(blocks[..., None] >= 0, candidates, -1).reshape(
            1, blocks.shape[1], blocks.shape[-1] * c.candidate_block_size
        )

    def select(self, q, weights, shared, start, ratio):
        """The selected compressed indices of the query rows q / weights from start."""
        c, layer = self._config, self._layer
        key = shared["index_k"]
        if not 0 <= c.candidate_source_layer < layer:
            idx, blocks = packed_index_topk(
                q,
                key,
                weights,
                start,
                ratio,
                c.index_topk,
                block_count=(
                    c.candidate_topk_blocks if layer == c.candidate_source_layer else 0
                ),
                block_size=c.candidate_block_size,
            )
            if layer == c.candidate_source_layer:
                shared["candidates"] = blocks
            return idx
        candidates = self.candidate_rows(shared["candidates"])
        scores = packed_index_scores(q, key, weights, start, ratio, candidates)
        count = min(c.index_topk, scores.shape[-1])
        if mx.default_device() == mx.gpu:
            return index_select(scores, count, candidates)
        order = mx.argsort(-scores, axis=-1)[..., :count].astype(mx.int32)
        valid = mx.take_along_axis(scores, order, axis=-1) > -float("inf")
        idx = mx.take_along_axis(candidates, order, -1)
        # Keep chronological order; invalid slots are masked by attention.
        return mx.sort(mx.where(valid, idx, -1), axis=-1)

    def __call__(self, x, qr, latent, cache, shared, start, ratio, latent_start=None):
        c = self._config
        end = start + x.shape[1]
        self.update_keys(latent, cache, shared, start, end, ratio, x.dtype, latent_start)
        q = self.wq_b(qr).reshape(1, x.shape[1], c.index_n_heads, c.index_head_dim)
        q = quantize_activation(rope(q, range(start, end), c, True), bits=4)
        # Reference: weights_proj(x) * scale is a tensor of the activation dtype (bf16).
        weights = (
            self.weights_proj(x)
            * mx.array(c.index_head_dim**-0.5 * c.index_n_heads**-0.5, mx.float32)
        ).astype(x.dtype).astype(mx.float32)
        return self.select(q, weights, shared, start, ratio)


class Attention(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self._config, self._layer = c, layer
        self.attn_sink = mx.zeros((c.n_heads,), mx.float32)
        self.wq_a = nn.Linear(c.dim, c.q_lora_rank, bias=False)
        self.q_norm = RMSNorm(c.q_lora_rank, c.norm_eps)
        self.wq_b = nn.Linear(c.q_lora_rank, c.n_heads * c.head_dim, bias=False)
        self.wkv = nn.Linear(c.dim, c.head_dim, bias=False)
        self.kv_norm = RMSNorm(c.head_dim, c.norm_eps)
        self.wo_a = nn.Linear(
            c.n_heads * c.head_dim // c.o_groups, c.o_groups * c.o_lora_rank, bias=False
        )
        self.wo_b = nn.Linear(c.o_groups * c.o_lora_rank, c.dim, bias=False)
        if layer in c.kv_source_layers:
            self.compressor = Compressor(c, c.compress_ratios[layer])
        if layer in c.index_source_layers:
            self.indexer = Indexer(c, layer)

    def _input_projections(self, x):
        pair = dense_a8_pair(self.wq_a, self.wkv, x)
        if pair is not None:
            return pair
        if all(
            isinstance(p, QuantizedProjection) and p.quantize_input
            for p in (self.wq_a, self.wkv)
        ):
            quantized = quantize_activation(x)
            return (
                self.wq_a.project_quantized(quantized),
                self.wkv.project_quantized(quantized),
            )
        return self.wq_a(x), self.wkv(x)

    def __call__(self, x, cache, shared, start, ced_kv=None, ced_kv_start=None):
        c, layer = self._config, self._layer
        ratio, length = c.compress_ratios[layer], x.shape[1]
        verify_tree = shared.get("_verify_tree")
        if verify_tree is not None:
            from .speculative_tree import build_tree_window_indices

            rope_positions = [start + p for p in verify_tree.pos_offsets]
        else:
            positions = mx.arange(start, start + length)
            rope_positions = range(start, start + length)
        query, kv_input = self._input_projections(x)
        qr = self.q_norm(query)
        q = rope(
            self.wq_b(qr).reshape(1, length, c.n_heads, c.head_dim),
            rope_positions,
            c,
            bool(ratio),
        )
        new = pack_activation(rope(self.kv_norm(kv_input), rope_positions, c, bool(ratio)))
        old = cache[1]
        # CED clears the stale window whenever bounded replay skips tokens.
        old_len = min(start, c.window_size, 0 if old is None else int(old.shape[1]))
        kv = mx.concatenate([old[:, :old_len], new], 1) if old_len else new
        verify_state = getattr(cache, "_mtp_verify_state", None)
        if verify_state is not None:
            verify_state["window"] = kv
            if verify_tree is not None:
                verify_state["tree"] = verify_tree
                verify_state["old_len"] = old_len
        cache[1] = kv[:, -c.window_size :]
        # List only the causal local window, including the current token.
        if verify_tree is not None:
            idx = mx.array(
                build_tree_window_indices(verify_tree.parent_idx, c.window_size, old_len),
                mx.int32,
            )[None]
        elif start == 0:
            local = mx.maximum(positions[:, None] - c.window_size + 1, 0)
            local = local + mx.arange(min(length, c.window_size))
            valid = (local >= max(0, start - old_len)) & (local <= positions[:, None])
            idx = mx.where(valid, local - (start - old_len), -1)[None]
        else:
            local = positions[:, None] - c.window_size + 1 + mx.arange(c.window_size)
            valid = (local >= max(0, start - old_len)) & (local <= positions[:, None])
            idx = mx.where(valid, local - (start - old_len), -1)[None]
        pooled = mx.zeros((1, 0, c.head_dim // 2 + c.head_dim // 16), mx.uint8)
        ci = mx.zeros((1, length, 0), mx.int32)
        if ratio and verify_tree is not None:
            decode_fused.compress_index_tree(
                self, x[0], qr[0], cache, shared, start, c, verify_tree
            )
            pooled, ci = shared["tree_kv"], shared["tree_idx"]
        elif ratio:
            latent = None
            if layer in c.kv_source_layers:
                # CED: global KV projects the full encoder-final hidden state
                # (ced_kv) even though queries only attend from the tail.
                kv_x = x if ced_kv is None else ced_kv
                kv_start = start if ced_kv_start is None else int(ced_kv_start)
                latent = self.compressor(kv_x, cache, kv_start)
                if cache[2] is None:
                    cache[2] = pack_activation(
                        mx.zeros((1, 0, c.head_dim), x.dtype),
                        bits=4,
                        group_size=16,
                        e4m3_scale=True,
                    )
                shared["kv"] = cache[2][:, : kv_start // ratio]
            if layer in c.index_source_layers:
                shared["idx"] = self.indexer(
                    x, qr, latent, cache, shared, start, ratio, latent_start=ced_kv_start
                )
            if latent is not None:
                compressed = rope(
                    latent,
                    range(kv_start // ratio * ratio, (kv_start + kv_x.shape[1]) // ratio * ratio, ratio),
                    c,
                    True,
                )
                compressed = pack_activation(
                    compressed, bits=4, group_size=16, e4m3_scale=True
                )
                shared["kv"] = cache[2] = growth.append(
                    cache, 2, shared["kv"], compressed, kv_start // ratio
                )
            ci, pooled = shared["idx"], shared["kv"]
        if verify_tree is not None:
            out = packed_sparse_attention(
                q, kv, pooled, idx, ci, self.attn_sink, c.head_dim**-0.5
            )
            heads_major = False
        else:
            out = nax_packed_sparse_attention(
                q,
                kv,
                pooled,
                ci,
                self.attn_sink,
                c.head_dim**-0.5,
                start,
                ratio,
                c.window_size,
            )
            if out is not None:
                heads_major = True
            elif (
                length > 8
                and c.n_heads == 64
                and c.head_dim == 512
                and q.dtype == mx.bfloat16
                and attention_fast.has_symbol("packed_sparse_attention")
            ):
                out = attention_fast.packed_sparse_attention(
                    q.transpose(0, 2, 1, 3),
                    kv[:, None],
                    pooled,
                    ci[:, None].astype(mx.uint32),
                    self.attn_sink,
                    c.head_dim**-0.5,
                    start,
                    max(ratio, 1),
                    c.window_size,
                )
                heads_major = True
            else:
                out = packed_sparse_attention(
                    q, kv, pooled, idx, ci, self.attn_sink, c.head_dim**-0.5
                )
                heads_major = False
        # DeepSeek-V4.1-Flash model.py Attention.forward (1017, and the current Flash repo):
        # "quantize/dequantize o before einsum", act_quant(o, 32, ue8m0, inplace=True) over
        # each group's values. At df42c109 it fed bf16 o to wo_a directly, as upstream oMLX did.
        # The 32-groups of a head's o equal those of o.reshape(1, length, o_groups, -1).
        if (
            "scales" in self.wo_a
            and mx.default_device() == mx.gpu
            and (is_nax_available() or length <= 64)
        ):
            grouped = rope(
                out,
                rope_positions,
                c,
                bool(ratio),
                inverse=True,
                quantize=True,
                heads_major=heads_major,
                groups=c.o_groups,
            )
            projected = mx.quantized_matmul(
                grouped,
                self.wo_a.weight.reshape(c.o_groups, c.o_lora_rank, -1),
                self.wo_a.scales.reshape(c.o_groups, c.o_lora_rank, -1),
                None,
                transpose=True,
                group_size=self.wo_a.group_size,
                bits=self.wo_a.bits,
                mode=self.wo_a.mode,
            )
            return self.wo_b(projected.transpose(0, 2, 1, 3).reshape(1, length, -1))
        grouped = rope(
            out, rope_positions, c, bool(ratio), inverse=True, quantize=True, heads_major=heads_major
        ).reshape(1, length, c.o_groups, -1)
        weight = self.wo_a.weight
        if "scales" in self.wo_a:
            weight = mx.dequantize(
                weight,
                self.wo_a.scales,
                None,
                group_size=self.wo_a.group_size,
                bits=self.wo_a.bits,
                mode=self.wo_a.mode,
                dtype=mx.bfloat16,
            )
        weight = weight.reshape(c.o_groups, c.o_lora_rank, -1)
        return self.wo_b(mx.einsum("bsgd,grd->bsgr", grouped, weight).flatten(-2))


class Expert(nn.Module):
    def __init__(self, c, switched=False):
        super().__init__()

        def linear(a, b):
            return (
                SwitchLinear(a, b, c.n_routed_experts, bias=False)
                if switched
                else nn.Linear(a, b, bias=False)
            )

        self.w1, self.w3 = (
            linear(c.dim, c.moe_inter_dim),
            linear(c.dim, c.moe_inter_dim),
        )
        self.w2 = linear(c.moe_inter_dim, c.dim)
        self._limit = c.swiglu_limit

    @property
    def quantizes_input(self):
        return all(
            isinstance(p, QuantizedProjection) and p.quantize_input
            for p in (self.w1, self.w3)
        )

    def __call__(
        self,
        x,
        indices=None,
        weights=None,
        sorted_indices=False,
        *,
        input_quantized=False,
    ):
        if input_quantized and not self.quantizes_input:
            raise ValueError(
                "Prequantized input requires matching quantized projections"
            )
        projections = (self.w1, self.w3, self.w2)
        if (
            indices is not None
            and weights is not None
            and not sorted_indices
            and x.dtype == mx.bfloat16
            and mx.default_device() != mx.cpu
            and all(
                isinstance(p, QuantizedProjection)
                and (
                    (p.mode in ("mxfp4", "mxfp8") and p.group_size == 32)
                    or (
                        p.mode == "affine"
                        and p.bits in (2, 3, 4, 6, 8)
                        and p.get("biases") is not None
                    )
                )
                and p.quantize_input
                for p in projections
            )
            and 1 <= x.size // self.w1.input_dims <= 8
            and x.size // self.w1.input_dims == indices.size // indices.shape[-1]
            and indices.size > 0
            and weights.size == indices.size
            and quant_fast.has_symbol("grouped_expert")
        ):
            # Short DSpark verification blocks share the decode execution
            # pipeline, retaining a distinct quantized input for each token.
            inp = (x if input_quantized else quantize_activation(x)).reshape(
                -1, 1, self.w1.input_dims
            )
            ids = indices.reshape(-1).astype(mx.uint32)
            lhs = mx.arange(ids.size, dtype=mx.uint32) // indices.shape[-1]

            def gather(value, projection, left):
                return mx.gather_qmm(
                    value,
                    projection.weight,
                    projection.scales,
                    projection.get("biases"),
                    lhs_indices=left,
                    rhs_indices=ids,
                    transpose=True,
                    group_size=projection.group_size,
                    bits=projection.bits,
                    mode=projection.mode,
                )

            # Keep these nodes unevaluated for one native execution pipeline.
            gate = gather(inp, self.w1, lhs)
            up = gather(inp, self.w3, lhs)
            y = quantize_swiglu_activation(
                gate, up, weights.reshape(-1), x.dtype, self._limit
            )
            down = gather(y, self.w2, mx.arange(ids.size, dtype=mx.uint32))
            return quant_fast.grouped_expert(gate, up, y, down).reshape(
                *indices.shape, 1, x.shape[-1]
            )
        block_plan = None
        block_kind = None
        if sorted_indices:
            kinds = [
                (
                    p._native_block_kind(x, True)
                    if isinstance(p, QuantizedProjection)
                    else None
                )
                for p in projections
            ]
            if kinds[0] is not None and all(kind == kinds[0] for kind in kinds):
                block_kind = kinds[0]
                bm, variant = _block_config(indices.size, block_kind)
                meta, count = _build_mxfp4_blocks(indices, self.w1.num_experts, bm)
                block_plan = (meta, count, variant)

        def project(module, value):
            if indices is None:
                return module(value)
            if isinstance(module, QuantizedProjection):
                return module(value, indices, sorted_indices, block_plan)
            return module(value, indices, sorted_indices=sorted_indices)

        dtype = x.dtype
        pair = None
        if (
            block_plan is not None
            and block_kind == "mxfp4"
            and self.w1.quantize_input == self.w3.quantize_input
            and self.w1.output_dims == self.w3.output_dims
            and quant_fast.has_symbol("mxfp4_gather_qmm_pair_concat_blocks")
        ):
            inp = (
                quantize_activation(x)
                if self.w1.quantize_input and not input_quantized
                else x
            )
            pair = quant_fast.mxfp4_gather_qmm_pair_concat_blocks(
                inp,
                self.w1.weight,
                self.w1.scales,
                self.w3.weight,
                self.w3.scales,
                *block_plan,
            )
            gate = pair[..., : self.w1.output_dims]
            up = pair[..., self.w1.output_dims :]
        elif (
            block_kind == "affine"
            and self.w1.bits == self.w3.bits
            and self.w1.group_size == self.w3.group_size
            and self.w1.quantize_input == self.w3.quantize_input
            and self.w1.output_dims == self.w3.output_dims
            and quant_fast.has_symbol("affine_gather_qmm_pair_concat_blocks")
        ):
            inp = (
                quantize_activation(x)
                if self.w1.quantize_input and not input_quantized
                else x
            )
            meta, count, variant = block_plan
            pair = quant_fast.affine_gather_qmm_pair_concat_blocks(
                inp,
                self.w1.weight,
                self.w1.scales,
                self.w1.biases,
                self.w3.weight,
                self.w3.scales,
                self.w3.biases,
                meta,
                count,
                self.w1.group_size,
                self.w1.bits,
                variant,
            )
            gate = pair[..., : self.w1.output_dims]
            up = pair[..., self.w1.output_dims :]
        elif (
            isinstance(self.w1, QuantizedProjection)
            and isinstance(self.w3, QuantizedProjection)
            and self.w1.quantize_input == self.w3.quantize_input
        ):
            inp = (
                quantize_activation(x)
                if self.w1.quantize_input and not input_quantized
                else x
            )
            gate = self.w1.project_quantized(inp, indices, sorted_indices, block_plan)
            up = self.w3.project_quantized(inp, indices, sorted_indices, block_plan)
        else:
            gate = project(self.w1, x)
            up = project(self.w3, x)
        if (
            isinstance(self.w2, QuantizedProjection)
            and self.w2.quantize_input
            and gate.size
            and gate.shape == up.shape
            and gate.shape[-1] % 32 == 0
            and dtype in (mx.float32, mx.float16, mx.bfloat16)
            and mx.default_device() != mx.cpu
            and (weights is None or weights.size == gate.size // gate.shape[-1])
        ):
            y = (
                quantize_paired_swiglu_activation(pair, weights, dtype, self._limit)
                if pair is not None
                else quantize_swiglu_activation(gate, up, weights, dtype, self._limit)
            )
            return self.w2.project_quantized(y, indices, sorted_indices, block_plan)
        gate, up = gate.astype(mx.float32), up.astype(mx.float32)
        if self._limit:
            gate = mx.minimum(gate, self._limit)
            up = mx.clip(up, -self._limit, self._limit)
        y = nn.silu(gate) * up
        if weights is not None:
            y *= weights[..., None, None]
        return project(self.w2, y.astype(dtype))


BOS_SINK_EXPERTS = {
    15: (355,),
    16: (3,),
    18: (147,),
    20: (180,),
    21: (320,),
    22: (121,),
    23: (268,),
    24: (339,),
    25: (244,),
    26: (170,),
    27: (223,),
    28: (7,),
    29: (18, 243),
    30: (50,),
    31: (370,),
    33: (332,),
    34: (344,),
    35: (282, 316, 364),
    37: (290,),
}


class Gate(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.weight = mx.zeros((c.n_routed_experts, c.dim))
        self.bias = mx.zeros((c.n_routed_experts,))
        if c.vision_enabled:
            self.bias_vl = mx.zeros((c.n_routed_experts,))
        self._config = c
        sinks = BOS_SINK_EXPERTS.get(layer) if c.bos_sink_guard else None
        if sinks:
            self._sink_penalty = (
                mx.zeros((c.n_routed_experts,)).at[mx.array(sinks)].add(-1e4)
            )

    def routing_bias(self):
        if "_sink_penalty" not in self:
            return self.bias
        bias = getattr(self, "_routing_bias", None)
        if bias is None:
            bias = self.bias + self._sink_penalty
            object.__setattr__(self, "_routing_bias", bias)
        return bias

    def __call__(self, x, image_mask, sequence_start=False):
        c = self._config
        raw = (x.astype(mx.float32) @ self.weight.astype(mx.float32).T) / c.gate_temp
        scores = (
            mx.softmax(raw, -1)
            if c.score_func == "softmax"
            else (
                mx.sigmoid(raw)
                if c.score_func == "sigmoid"
                else mx.sqrt(mx.logaddexp(raw, 0))
            )
        )
        bias = self.bias
        if image_mask is not None and "bias_vl" in self:
            bias = mx.where(image_mask[..., None], self.bias_vl, bias)
        if "_sink_penalty" in self:
            penalty = self._sink_penalty
            if sequence_start:
                penalty = mx.where(mx.arange(x.shape[-2])[:, None] > 0, penalty, 0.0)
            bias = bias + penalty
        idx = mx.argsort(-(scores + bias), axis=-1)[..., : c.n_activated_experts]
        weights = mx.take_along_axis(scores, idx, -1)
        if c.norm_topk_prob and c.n_activated_experts > 1:
            weights /= mx.sum(weights, -1, keepdims=True) + 1e-20
        return idx, weights * c.route_scale


class MoE(nn.Module):
    def __init__(self, c, layer=None):
        super().__init__()
        self.gate, self.experts, self.shared_experts = (
            Gate(c, layer),
            Expert(c, True),
            Expert(c),
        )
        self._a8_min_tokens = c.a8_prefill_min_tokens if c.a8_prefill else None

    def trellis_block(self):
        """The trellis experts with the shared expert folded into their launches, or None."""
        block = getattr(self, "_trellis_block", None)
        if block is None:
            shared = self.shared_experts
            block = (
                isinstance(self.experts, TrellisExperts)
                and fold_shared(
                    self.experts,
                    (shared.w1, shared.w3, shared.w2),
                    self.gate._config.n_activated_experts,
                )
            ) or False
            object.__setattr__(self, "_trellis_block", block)
        return block or None

    def __call__(self, x, image_mask, sequence_start=False, *, routing=None):
        idx, weights = (
            self.gate(x, image_mask, sequence_start) if routing is None else routing
        )
        if isinstance(self.experts, TrellisExperts):
            block = self.trellis_block()
            if block is not None:
                return block(x, idx, weights)
            routed = self.experts(x, idx, scores=weights, weighted_sum=True)
            shared = self.shared_experts(x)
            return (routed.astype(mx.float32) + shared.astype(mx.float32)).astype(
                x.dtype
            )
        routed_quantized = self.experts.quantizes_input
        shared_quantized = self.shared_experts.quantizes_input
        # Quantization is row-local; reuse it before routing duplicates token rows.
        quantized = (
            quantize_activation(x) if routed_quantized or shared_quantized else x
        )
        routed_input = quantized if routed_quantized else x
        if x.shape[1] >= 32 and idx.size >= 64:
            shape = idx.shape
            flat = idx.reshape(-1)
            order = mx.argsort(flat)
            inverse = mx.argsort(order)
            a8 = self._a8_min_tokens is not None
            routed = (
                routed_experts_a8(
                    self.experts, x, flat, order, weights, self._a8_min_tokens
                )
                if a8
                else None
            )
            if routed is None:
                selected = routed_input.reshape(-1, x.shape[-1])[order // shape[-1]][
                    :, None, :
                ]
                routed = self.experts(
                    selected,
                    flat[order],
                    weights.reshape(-1)[order],
                    sorted_indices=True,
                    input_quantized=routed_quantized,
                )
            shared = shared_expert_a8(self.shared_experts, x) if a8 else None
            if shared is None:
                shared = self.shared_experts(
                    quantized if shared_quantized else x,
                    input_quantized=shared_quantized,
                )
            combined = combine_sorted_experts(routed, inverse, shared)
            if combined is not None:
                return combined
            routed = routed[inverse].reshape(*shape, x.shape[-1])
        else:
            routed = self.experts(
                routed_input[..., None, None, :],
                idx,
                weights,
                input_quantized=routed_quantized,
            ).squeeze(-2)
            shared = self.shared_experts(
                quantized if shared_quantized else x, input_quantized=shared_quantized
            )
        return (routed.astype(mx.float32).sum(-2) + shared.astype(mx.float32)).astype(
            x.dtype
        )


# Each cross-rank transfer finishes on the host before GPU work reads it. A
# GPU command buffer that waits for a slower rank fails after about 5 s, and
# this model's stages are uneven by design. It also fixes the order in which
# rows pair their transfers across ranks.


def _receive_stage(h, pre, source):
    """(h, pre) from the rank holding the preceding layers; h keeps its dtype."""
    payload = mx.distributed.recv_like(
        mx.zeros((*h.shape[:-1], h.shape[-1] + 1), mx.float32), source
    )
    mx.eval(payload)
    return payload[..., :-1].astype(h.dtype), payload[..., -1]


def _send_stage(h, pre, destination):
    """One transfer: pre must stay fp32, and bf16 h widens without loss."""
    payload = mx.concatenate([h.astype(mx.float32), pre[..., None]], axis=-1)
    mx.eval(mx.distributed.send(payload, destination))


def _gather_stage(x):
    """Rank 0's rows of ``x``: it holds the last layers."""
    gathered = mx.distributed.all_gather(x)
    mx.eval(gathered)
    return gathered[: x.shape[0]]


# The server pins the cache limit to total memory (#300). Wide prefill bounds
# the pool instead, so odd-size buffers do not pile up through a chunk.
_PREFILL_CACHE_CAP = 8 << 30
_PREFILL_CACHE_SHARE = 16


@cache
def _prefill_cache_limit():
    return min(_PREFILL_CACHE_CAP, get_max_working_set_bytes() // _PREFILL_CACHE_SHARE)


# The cache limit is process-global and each engine runs on its own thread, so
# scopes can exit out of order. Only the last scope to exit restores the limit.
_prefill_cache_scope_lock = threading.Lock()
_prefill_cache_scope_depth = 0
_prefill_cache_scope_saved = None


@contextmanager
def _prefill_cache_scope():
    """Bound the allocator pool for one wide-prefill layer loop."""
    global _prefill_cache_scope_depth, _prefill_cache_scope_saved
    with _prefill_cache_scope_lock:
        if _prefill_cache_scope_depth == 0:
            _prefill_cache_scope_saved = mx.set_cache_limit(_prefill_cache_limit())
        _prefill_cache_scope_depth += 1
    try:
        yield
    finally:
        with _prefill_cache_scope_lock:
            _prefill_cache_scope_depth -= 1
            if _prefill_cache_scope_depth == 0:
                mx.set_cache_limit(_prefill_cache_scope_saved)


@mx.compile
def _hc_mix_weights(mixes, scale, base, n, hc_eps, iters):
    pre = mx.sigmoid(mixes[..., :n] * scale[0] + base[:n]) + hc_eps
    post = 2 * mx.sigmoid(mixes[..., n : 2 * n] * scale[1] + base[n : 2 * n])
    comb = (mixes[..., 2 * n :] * scale[2] + base[2 * n :]).reshape(
        *mixes.shape[:-1], n, n
    )
    comb = mx.softmax(comb, -1) + hc_eps
    return pre, post, sinkhorn(comb, hc_eps, iters)


@mx.compile
def _hc_mixes(x, fn, scale, base, n, norm_eps, hc_eps, iters):
    flat = x.flatten(-2).astype(mx.float32)
    mixes = (flat @ fn.T) * mx.rsqrt(mx.mean(flat * flat, -1, keepdims=True) + norm_eps)
    return _hc_mix_weights(mixes, scale, base, n, hc_eps, iters)


def hc_mixes(x, fn, scale, base, c):
    # One row keeps the FP32 GEMV. Multi-row MLX matmuls run at TF32 on M5.
    if (
        x.ndim == 4
        and x.shape[1] >= 2
        and x.shape[-2] == c.hc_mult == 4
        and x.shape[-1] > 0
        and x.dtype == mx.bfloat16
        and fn.dtype == mx.float32
        and fn.shape == (24, 4 * x.shape[-1])
        and (4 * x.shape[-1]) % PROJECTION_WIDTH_MULTIPLE == 0
        and mx.default_device() == mx.gpu
    ):
        mixes = fused_hc_projection(x, fn, c.norm_eps)
        return _hc_mix_weights(
            mixes, scale, base, c.hc_mult, c.hc_eps, c.hc_sinkhorn_iters
        )
    return _hc_mixes(
        x, fn, scale, base, c.hc_mult, c.norm_eps, c.hc_eps, c.hc_sinkhorn_iters
    )


@mx.compile
def hc_pre(x, pre):
    return mx.sum(x.astype(mx.float32) * pre[..., None], axis=-2).astype(x.dtype)


def hc_pre_norm(x, pre, weight, eps):
    if (
        x.ndim == 4
        and x.size
        and x.shape[-2] == 4
        and x.shape[-1] <= 8192
        and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and pre.dtype == mx.float32
        and pre.shape == x.shape[:-1]
        and weight.shape == (x.shape[-1],)
        and weight.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and mx.default_device() == mx.gpu
    ):
        return fused_hc_pre_norm(x, pre, weight, eps)
    return norm(hc_pre(x, pre), weight, eps)


@mx.compile
def _hc_post_reference(x, residual, post, comb):
    return (
        post[..., None] * x[..., None, :]
        + mx.einsum("bsij,bsid->bsjd", comb, residual.astype(mx.float32))
    ).astype(x.dtype)


def hc_post(x, residual, post, comb):
    if (
        x.ndim == 3
        and x.size
        and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and residual.dtype == x.dtype
        and residual.shape == (*x.shape[:-1], 4, x.shape[-1])
        and post.shape == (*x.shape[:-1], 4)
        and comb.shape == (*x.shape[:-1], 4, 4)
        and post.dtype == mx.float32
        and comb.dtype == mx.float32
        and mx.default_device() == mx.gpu
    ):
        return fused_hc_post(x, residual, post, comb)
    return _hc_post_reference(x, residual, post, comb)


def hc_post_pre_norm(x, residual, post, comb, pre, weight, eps):
    """Fuse hc_post + hc_pre_norm into one pass when on GPU with 4 streams (0.0 ULP)."""
    if (
        x.ndim == 3
        and x.size
        and x.shape[-1] <= 8192
        and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and residual.dtype == x.dtype
        and residual.shape == (*x.shape[:-1], 4, x.shape[-1])
        and post.shape == (*x.shape[:-1], 4)
        and comb.shape == (*x.shape[:-1], 4, 4)
        and pre.shape == (*x.shape[:-1], 4)
        and post.dtype == mx.float32
        and comb.dtype == mx.float32
        and pre.dtype == mx.float32
        and weight.shape == (x.shape[-1],)
        and weight.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and mx.default_device() == mx.gpu
    ):
        return fused_hc_post_pre_norm(x, residual, post, comb, pre, weight, eps)
    h_out = hc_post(x, residual, post, comb)
    return h_out, hc_pre_norm(h_out, pre, weight, eps)


class Block(nn.Module):
    # Set on tensor-parallel ranks, whose sublayers return partial sums.
    _tensor_group = None

    def __init__(self, c, layer):
        super().__init__()
        self._config = c
        self.attn, self.ffn = Attention(c, layer), MoE(c, layer)
        self.attn_norm, self.ffn_norm = (
            RMSNorm(c.dim, c.norm_eps),
            RMSNorm(c.dim, c.norm_eps),
        )
        size = (2 + c.hc_mult) * c.hc_mult
        for kind in ("attn", "ffn"):
            self[f"hc_{kind}_fn"] = mx.zeros((size, c.hc_mult * c.dim))
            self[f"hc_{kind}_base"] = mx.zeros((size,))
            self[f"hc_{kind}_scale"] = mx.ones((3,))
        if layer in c.engram_layer_ids:
            self.engram = Engram(c, list(c.engram_layer_ids).index(layer))

    def sum_ranks(self, x):
        group = self._tensor_group
        return x if group is None else mx.distributed.all_sum(x, group=group)

    def __call__(
        self, h, pre, cache, shared, start, image_mask, ced_tail=None, *, next_attn_norm=None
    ):
        if (
            ced_tail is None
            and image_mask is None
            and h.shape[0] == 1
            and h.shape[1] == 1
            and getattr(cache, "_mtp_verify_state", None) is None
            and ("_sink_penalty" not in self.ffn.gate or start > 0)
            and decode_fused.supported(self, self._config)
        ):
            shared.pop("_precomputed_attn_x", None)
            return decode_fused.decode_block(self, h, pre, cache, shared, start, self._config)
        if (
            (shared.get("_verify_rows") or shared.get("_fused_short_prefill"))
            and ced_tail is None
            and image_mask is None
        ):
            shared.pop("_precomputed_attn_x", None)
            if shared.get("_verify_rows") and getattr(cache, "_mtp_verify_state", None) is not None:
                verify_tree = shared.get("_verify_tree")
                if verify_tree is not None:
                    return decode_fused.decode_block_verify_tree(
                        self, h, pre, cache, shared, start, self._config, verify_tree
                    )
                return decode_fused.decode_block_verify(self, h, pre, cache, shared, start, self._config)
            return decode_fused.decode_block_short_prefill(self, h, pre, cache, shared, start, self._config)
        pre_x = shared.pop("_precomputed_attn_x", None)
        ced_kv = ced_kv_start = None
        if ced_tail is not None:
            # CED bounded replay: queries, SWA KV and MoE run on the tail
            # only. The midpoint CSA2 layer still projects global KV from the
            # full encoder-final hidden states it receives as ced_kv.
            tail = min(int(ced_tail), h.shape[1])
            full_len = h.shape[1]
            if hasattr(self.attn, "compressor"):
                ap, ao, ac = hc_mixes(
                    h,
                    self.hc_attn_fn,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    self._config,
                )
                x = (
                    pre_x
                    if pre_x is not None and pre_x.shape[1] == full_len
                    else hc_pre_norm(h, pre, self.attn_norm.weight, self.attn_norm.eps)
                )
                ced_kv, ced_kv_start = x, start
                ap, ao, ac = ap[:, -tail:], ao[:, -tail:], ac[:, -tail:]
            else:
                h, pre = h[:, -tail:], pre[:, -tail:]
                ap, ao, ac = hc_mixes(
                    h,
                    self.hc_attn_fn,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    self._config,
                )
                x = hc_pre_norm(
                    h, pre, self.attn_norm.weight, self.attn_norm.eps
                )
            if tail < full_len:
                cache[1] = None
            h, pre, x = h[:, -tail:], pre[:, -tail:], x[:, -tail:]
            if image_mask is not None:
                image_mask = image_mask[:, -tail:]
            start = start + full_len - tail
        else:
            ap, ao, ac = hc_mixes(
                h, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, self._config
            )
            x = (
                pre_x
                if pre_x is not None and pre_x.shape[1] == h.shape[1]
                else hc_pre_norm(h, pre, self.attn_norm.weight, self.attn_norm.eps)
            )
        attn_out = self.sum_ranks(
            self.attn(
                x, cache, shared, start, ced_kv=ced_kv, ced_kv_start=ced_kv_start
            )
        )
        h, fx = hc_post_pre_norm(
            attn_out, h, ao, ac, ap, self.ffn_norm.weight, self.ffn_norm.eps
        )
        fp, fo, fc = hc_mixes(
            h, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self._config
        )
        ffn_out = self.sum_ranks(self.ffn(fx, image_mask, start == 0))
        if next_attn_norm is not None:
            h, next_x = hc_post_pre_norm(
                ffn_out, h, fo, fc, fp, next_attn_norm.weight, next_attn_norm.eps
            )
            shared["_precomputed_attn_x"] = next_x
        else:
            h = hc_post(ffn_out, h, fo, fc)
        return h, fp


_BLOCK_CALL = Block.__call__


def _join_ids(held, rows):
    width = rows.shape[-1] - held.shape[-1]
    if width:
        held = mx.pad(held, [(0, 0), (0, 0), (0, width)], constant_values=-1)
    return mx.concatenate([held, rows], 1)


def _ced_decoder_input(h, pre, cache, mid, shared, length, tail, skip):
    held = cache[mid].pending()
    if held is not None:
        length += held[0].shape[1]
        keep = tail - h.shape[1]
        if keep:
            h = mx.concatenate([held[0][:, -keep:], h], 1)
            pre = mx.concatenate([held[1][:, -keep:], pre], 1)
            shared["idx"] = _join_ids(held[2][:, -keep:], shared["idx"])
            if "candidates" in shared:
                shared["candidates"] = _join_ids(
                    held[3][:, -keep:], shared["candidates"]
                )
    if length > tail:
        for layer in cache[mid + 1 :]:
            layer[1] = None
    if skip:
        candidates = shared.get("candidates", mx.zeros((1, 0, 0), mx.int32))
        cache[mid].set_pending((h, pre, shared["idx"], candidates))
    elif held is not None:
        cache[mid].set_pending(None)
    return h, pre


class LanguageModel(DSparkMixin, PipelineMixin, nn.Module):
    def __init__(self, config):
        super().__init__()
        self._config = config
        config.validate()
        self.embed = nn.Embedding(config.vocab_size, config.dim)
        self.layers = [Block(config, i) for i in range(config.n_layers)]
        self.norm = RMSNorm(config.dim, config.norm_eps)
        self.head = nn.Linear(config.dim, config.vocab_size, bias=False)
        if config.preserve_mtp:
            from .dspark import make_stages

            self.mtp = make_stages(config)
        self._hasher = None
        from ..mlx_lm_mtp import get_mtp_depth, is_mtp_active, is_mtp_depth_fixed

        self.configure_mtp(config.preserve_mtp and is_mtp_active(), get_mtp_depth())
        self._omlx_mtp_depth_fixed = is_mtp_depth_fixed()

    def make_dspark_cache(self):
        from .dspark import make_cache

        return make_cache(self._config)

    def forward_spec(self, input_ids, main_hidden, cache, *, temperature=0.0):
        from .dspark import forward_spec

        return forward_spec(
            self, input_ids, main_hidden, cache, temperature=temperature
        )

    def set_tokenizer(self, tokenizer):
        mapping, _ = build_compressed_token_map(tokenizer)
        self.set_token_map(mapping)

    def set_token_map(self, token_map):
        if self._config.engram_layer_ids:
            self._hasher = NgramHash(self._config, token_map)

    @property
    def repacked_bytes(self):
        return sum(getattr(layer.attn, "_woa_saved_bytes", 0) for layer in self.layers)

    def make_cache(self):
        return [
            DeepseekV41Cache(
                self._config.compress_ratios[i]
                if i in self._config.kv_source_layers
                else 0
            )
            for i in range(self.start_idx, self.start_idx + len(self.pipeline_layers))
        ]

    def _stage(self):
        """(global layer id, block) for the layers this rank holds."""
        return list(enumerate(self.pipeline_layers, self.start_idx))

    def _next_engram(self, stage, layer_id):
        """The first Engram block after ``layer_id`` in this stage, or None."""
        return next(
            (i for i, layer in stage if i > layer_id and "engram" in layer), None
        )

    def prefetch_engram(self, next_ids, current_ids, cache=None):
        """Start the next prefill chunk's first Engram table while this chunk runs.

        Table 0 is consumed immediately after layer 0; the next chunk's read
        otherwise starts only at its first Engram layer. Hashes and history are
        already known at the chunk boundary, so a byte-bounded worker can finish
        the read during this chunk's GPU work. The carry stays in a separate
        manager until the next forward activates it; the current forward's drain
        cannot discard it.
        """
        hasher = getattr(self, "_hasher", None)
        current = getattr(self, "_engram_prefetch", None)
        following = getattr(self, "_engram_next_prefetch", None)
        if hasher is None or current is None or following is None:
            return
        current_ids = np.asarray(current_ids, dtype=np.int64)
        next_ids = np.asarray(next_ids, dtype=np.int64)
        if current_ids.ndim != 2 or next_ids.ndim != 2:
            return
        if current_ids.shape[1] == 0:
            # A new request's first chunk starts with no active rows; discard
            # any stale carry left by a different request before installing the
            # current table read.
            following.drain()
            current_ids_are_empty = True
        else:
            current_ids_are_empty = False
            if following.has_pending():
                # Activate the carry that belongs to this chunk. A carry from
                # another request can still be installed; its requested IDs
                # will mismatch at the layer and fall back to a synchronous read.
                self._engram_prefetch, self._engram_next_prefetch = (
                    following,
                    current,
                )
                current, following = following, current
                current.activate()
        if next_ids.shape[1] == 0:
            return
        stage = self._stage()
        first = self._next_engram(stage, -1)
        if first is None:
            return
        engram_ids = list(self._config.engram_layer_ids)
        ix = engram_ids.index(first)
        depth = self._config.engram_max_ngram_size - 1
        history = None
        if cache:
            try:
                history = np.asarray(cache[0][6], dtype=np.int64)
            except (IndexError, TypeError, ValueError):
                history = None
        batch = int(next_ids.shape[0])
        if history is None or history.ndim != 2 or history.shape[0] != batch:
            history = np.full((batch, depth), -1, dtype=np.int64)
        elif history.shape[1] != depth:
            history = np.full((batch, depth), -1, dtype=np.int64)
        if not current_ids_are_empty:
            if current_ids.shape[0] != batch:
                history = np.full((batch, depth), -1, dtype=np.int64)
            else:
                tokens = hasher.token_map[current_ids]
                history = np.concatenate([history, tokens], axis=1)[:, -depth:]
        hashes, _ = hasher(next_ids, history)
        ids = hashes[:, :, ix]
        embed = self.layers[first].engram.embed
        if current_ids_are_empty:
            current.submit(embed, ids)
        else:
            following.submit_carry(
                embed, ids, defer=self._next_engram(stage, first) is not None
            )

    def _stage_output(self, h, pre, skip_logits):
        """Hand the stage to the next rank, then logits from rank 0's hidden."""
        if self.pipeline_rank != 0:
            _send_stage(h, pre, self.pipeline_rank - 1)
        x = self.norm(hc_pre(h, pre))
        if self.pipeline_size > 1:
            x = _gather_stage(x)
        return x if skip_logits else project_logits(x, self.head.weight)

    def project_argmax(self, x, *, return_max=False):
        """Fused top-1 vocabulary argmax from normed hidden states (0.0 ULP)."""
        return project_argmax(x, self.head.weight, return_max=return_max)

    def _batched_decode_ok(self, shape, cache, masks, inputs_embeds, capture, kwargs):
        """One token per request at a valid position, through supported fused layers.

        Batches wider than the fused kernels are split into MAX_BATCH-row chunks.
        """
        b_n, width = shape
        if not (
            width == 1
            and b_n >= 2
            and inputs_embeds is None
            and kwargs.get("mtp_verify_states") is None
            and not kwargs.get("_ced_prefill", False)
        ):
            return False
        if capture:
            targets = set(self._config.dspark_target_layer_ids)
            if (
                not targets
                or self.pipeline_size > 1
                or not targets <= {i for i, _ in self._stage()}
            ):
                return False
        if masks is not None and not bool(np.all(np.asarray(masks))):
            return False
        # A pending decoder replay runs on its row in the per-row path.
        if any(item.has_pending() for item in cache):
            return False
        if self._config.bos_sink_guard and any(
            cache[0].extract(row).empty() for row in range(b_n)
        ):
            return False
        return all(not item.empty() for item in cache) and self._stages_decode_fused()

    def _restore_pending(self, rc, mid, length, ced_tail):
        current = rc[mid]
        replay = current.deferred
        if replay is None:
            return
        if ced_tail is not None and length >= ced_tail:
            for layer in rc[mid + 1 :]:
                layer[1] = None
            current.deferred = None
            return
        tokens, step = replay.tokens, replay.step
        offset = current.size() - len(tokens)
        temporary = self.make_cache()
        if replay.previous:
            for item, state, live in zip(temporary, replay.previous, rc, strict=True):
                item.cache = list(state)
                ratio = item.compress_ratio
                rows = offset // ratio if ratio else 0
                for slot in (2, 3):
                    item[slot] = live[slot][:, :rows]
        for start in range(0, len(tokens), step):
            if replay.guard is not None:
                replay.guard(step, offset + start)
            self._forward(
                mx.array([tokens[start : start + step]]),
                cache=temporary,
                skip_logits=True,
                _ced_prefill=True,
                next_prefill_tokens=step,
            )
            mx.eval([layer.state for layer in temporary])
        current.set_pending(temporary[mid].pending())
        current.deferred = None

    def _replay_decoder(self, rc, stage, mid, capture=False):
        """Run the decoder layers on the window a CED chunk skipped, so their
        window caches match a chunk that ran them. With ``capture``, returns the
        DSpark target-layer hidden of that window."""
        h, pre, idx, candidates = rc[mid].pending()
        start = rc[mid].size() - h.shape[1]
        shared = {
            "kv": rc[mid][2],
            "index_k": rc[mid][3],
            "idx": idx,
            "candidates": candidates,
        }
        captured = {}
        for j in range(mid + 1, len(stage)):
            i, layer = stage[j]
            if capture and i in self._config.dspark_target_layer_ids:
                captured[i] = mx.mean(h, axis=2)
            h, pre = layer(h, pre, rc[j], shared, start, None, ced_tail=h.shape[1])
            mx.async_eval(h, pre)
        rc[mid].set_pending(None)
        return captured

    def _stages_decode_fused(self):
        """Whether the fused decode supports the layers of every stage.

        The batched path changes the stage transfers, so the stages agree once.
        Each rank asks at the same forward: the checks before it read only the
        requests, which every stage shares.
        """
        agreed = getattr(self, "_fused_stages", None)
        if agreed is None:
            agreed = all(
                decode_fused.supported(layer, self._config)
                for layer in self.pipeline_layers
            )
            if self.pipeline_size > 1:
                # On the CPU stream: no GPU command buffer waits for a peer.
                votes = mx.distributed.all_sum(mx.array(int(agreed)), stream=mx.cpu)
                mx.eval(votes)
                agreed = votes.item() == self.pipeline_size
            self._fused_stages = agreed
        return agreed

    def _forward_decode_batched(self, input_ids, cache, skip_logits=False, capture=False):
        """_forward for B single-token requests with weights shared within each chunk.

        Same per-request semantics as the row loop below (positions, caches, Engram history,
        cache bookkeeping). decode_fused.decode_block_nb, Engram (each request's row projected
        on its own) and project_logits give each request its single-request result: bit for
        bit below decode_moe.MMA_MIN_BATCH requests, and within the fp32 summation rounding of
        the simdgroup-matrix GEMVs from there on.
        """
        c = self._config
        b_n = input_ids.shape[0]
        if b_n > decode_fused.MAX_BATCH:
            results, hiddens, rows = [], [], [[] for _ in cache]
            for start in range(0, b_n, decode_fused.MAX_BATCH):
                end = min(start + decode_fused.MAX_BATCH, b_n)
                chunk = [
                    DeepseekV41Cache.merge([item.extract(r) for r in range(start, end)])
                    for item in cache
                ]
                out = self._forward_decode_batched(input_ids[start:end], chunk, skip_logits, capture)
                if capture:
                    out, hidden = out
                    hiddens.append(hidden)
                results.append(out)
                for i, item in enumerate(chunk):
                    rows[i].extend(item.extract(r) for r in range(end - start))
            for item, updated in zip(cache, rows):
                item.adopt_rows(updated)
                item.advance(1)
            logits = mx.concatenate(results, axis=0)
            return (logits, mx.concatenate(hiddens, axis=0)) if capture else logits
        rcs = [[item.extract(row) for item in cache] for row in range(b_n)]
        starts = []
        for rc in rcs:
            start = rc[0].size()
            if any(item.size() != start for item in rc):
                raise ValueError("DeepSeek V4.1 cache offsets diverged across layers")
            starts.append(start)
        hashes, histories = None, None
        if self._hasher is not None:
            per_row = [self._hasher(input_ids[r : r + 1], rcs[r][0][6], None) for r in range(b_n)]
            hashes = np.concatenate([p[0] for p in per_row], 0)
            histories = [p[1] for p in per_row]
        h = self.embed(input_ids)
        h = mx.repeat(h[..., None, :], c.hc_mult, -2)
        pre = mx.broadcast_to((mx.arange(c.hc_mult) == 0).astype(mx.float32), h.shape[:-1])
        if self.pipeline_rank < self.pipeline_size - 1:
            h, pre = _receive_stage(h, pre, self.pipeline_rank + 1)
        shareds = [{} for _ in range(b_n)]
        captured = {}
        engram_ids = list(c.engram_layer_ids)
        stage = self._stage()
        shared_rows = getattr(self, "mtp_shared_verify_rows", None)
        together = callable(shared_rows) and shared_rows() > 0
        prefetch = getattr(self, "_engram_prefetch", None)
        with prefetch.forward() if prefetch is not None else nullcontext():
            if prefetch is not None and hashes is not None:
                plan = [
                    (layer.engram.embed, hashes[:, :, engram_ids.index(i)])
                    for i, layer in stage
                    if "engram" in layer
                ]
                if plan:
                    prefetch.submit_plan(plan)
            for j, (i, layer) in enumerate(stage):
                if "engram" in layer:
                    flushed = decode_fused.flush_pending_post(shareds[0], h.shape, c)
                    if flushed is not None:
                        h = flushed
                    ix = engram_ids.index(i)
                    if prefetch is not None:
                        mx.async_eval(h, pre)
                    h = layer.engram(h, hashes[:, :, ix], None)
                    if prefetch is not None:
                        prefetch.notify_consumed(layer.engram.embed)
                if capture and i in c.dspark_target_layer_ids:
                    flushed = decode_fused.flush_pending_post(shareds[0], h.shape, c)
                    if flushed is not None:
                        h = flushed
                    captured[i] = mx.mean(h, axis=2)
                shareds[0]["_defer_post"] = (
                    j + 1 < len(stage)
                    and "engram" not in stage[j + 1][1]
                    and not (capture and stage[j + 1][0] in c.dspark_target_layer_ids)
                )
                h, pre = decode_fused.decode_block_nb(
                    layer, h, pre, [rcs[r][j] for r in range(b_n)], shareds, starts, c, together
                )
                # Submit each layer: the GPU runs it while the next one is built.
                pending = shareds[0].get("_pending_post")
                if pending is not None:
                    mx.async_eval(*pending, pre)
                else:
                    mx.async_eval(h, pre)
                for r in range(b_n):
                    rc = rcs[r]
                    rc[j].set_offset(starts[r] + 1)
                    if histories is not None and j == 0:
                        rc[j][6] = mx.array(histories[r], mx.int64)
                    for slot in range(1, 7):
                        if rc[j][slot] is None:
                            width = c.index_head_dim if slot == 3 else c.head_dim
                            empty = mx.zeros((1, 0, width), h.dtype)
                            if slot == 1:
                                empty = pack_activation(empty)
                            elif slot == 2:
                                empty = pack_activation(empty, 4, 16, True)
                            elif slot == 3:
                                empty = pack_activation(empty, 4)
                            rc[j][slot] = mx.zeros((1, 0), mx.int64) if slot == 6 else empty
        flushed = decode_fused.flush_pending_post(shareds[0], h.shape, c)
        if flushed is not None:
            h = flushed
        logits = self._stage_output(h, pre, skip_logits)
        for i, item in enumerate(cache):
            item.adopt_rows([rcs[r][i] for r in range(b_n)])
            item.advance(1)
        if capture:
            return logits, mx.concatenate([captured[i] for i in c.dspark_target_layer_ids], axis=-1)
        return logits

    def _batched_verify_ok(self, input_ids, cache, masks, inputs_embeds, kwargs):
        """B >= 2 requests' MTP verify blocks of one width, run through the fused layers:
        the B * R rows fit the multi-vector kernels and no request has a pending replay."""
        b_n, r_n = input_ids.shape
        if not (
            b_n >= 2
            and b_n * r_n <= decode_fused.MAX_BATCH
            and inputs_embeds is None
            and not kwargs.get("_ced_prefill", False)
            and self._stage()[0][1]._tensor_group is None
        ):
            return False
        if masks is not None and not bool(np.all(np.asarray(masks))):
            return False
        if any(item.has_pending() for item in cache):
            return False
        return all(not item.empty() for item in cache) and self._stages_decode_fused()

    def _batched_short_prefill_ok(self, input_ids, cache, masks, inputs_embeds, capture, kwargs):
        """B >= 2 unpadded short-suffix prefill requests (2 <= R, B*R <= MAX_BATCH)
        eligible for shared-weight fused verification kernels."""
        b_n, r_n = input_ids.shape
        if not (
            b_n >= 2
            and r_n >= 2
            and b_n * r_n <= decode_fused.MAX_BATCH
            and inputs_embeds is None
            and kwargs.get("mtp_verify_states") is None
            and not kwargs.get("_ced_prefill", False)
            and self._stage()[0][1]._tensor_group is None
        ):
            return False
        if capture:
            targets = set(self._config.dspark_target_layer_ids)
            if (
                not targets
                or self.pipeline_size > 1
                or not targets <= {i for i, _ in self._stage()}
            ):
                return False
        if masks is not None and not bool(np.all(np.asarray(masks))):
            return False
        if any(item.has_pending() for item in cache):
            return False
        if self._config.bos_sink_guard and any(
            cache[0].extract(row).empty() for row in range(b_n)
        ):
            return False
        return all(not item.empty() for item in cache) and self._stages_decode_fused()

    def _forward_verify_batched(self, input_ids, cache, verify_states, capture, skip_logits=False):
        """_forward for B requests' verify or short-suffix blocks ([B, R] tokens): each
        request gets the result of its own verify forward (decode_fused.decode_block_verify_nb),
        with weights read once for all B * R rows. When verify_states is provided,
        verify_states[r] holds request r's per-layer rollback states."""
        c = self._config
        b_n, r_n = input_ids.shape
        rcs = [[item.extract(row) for item in cache] for row in range(b_n)]
        starts = []
        for r, rc in enumerate(rcs):
            start = rc[0].size()
            if any(item.size() != start for item in rc):
                raise ValueError("DeepSeek V4.1 cache offsets diverged across layers")
            starts.append(start)
            if verify_states is not None:
                for item, state in zip(rc, verify_states[r]):
                    item._mtp_verify_state = state
        hashes, histories = None, None
        if self._hasher is not None:
            per_row = [self._hasher(input_ids[r : r + 1], rcs[r][0][6], None) for r in range(b_n)]
            hashes = np.concatenate([p[0] for p in per_row], 0)
            histories = [p[1] for p in per_row]
        h = self.embed(input_ids)
        h = mx.repeat(h[..., None, :], c.hc_mult, -2)
        pre = mx.broadcast_to((mx.arange(c.hc_mult) == 0).astype(mx.float32), h.shape[:-1])
        if self.pipeline_rank < self.pipeline_size - 1:
            h, pre = _receive_stage(h, pre, self.pipeline_rank + 1)
        shareds = [{} for _ in range(b_n)]
        captured = {}
        engram_ids = list(c.engram_layer_ids)
        stage = self._stage()
        prefetch = getattr(self, "_engram_prefetch", None)
        with prefetch.forward() if prefetch is not None else nullcontext():
            if prefetch is not None and hashes is not None:
                plan = [
                    (layer.engram.embed, hashes[:, :, engram_ids.index(i)])
                    for i, layer in stage
                    if "engram" in layer
                ]
                if plan:
                    prefetch.submit_plan(plan)
            for j, (i, layer) in enumerate(stage):
                if "engram" in layer:
                    flushed = decode_fused.flush_pending_post(shareds[0], h.shape, c)
                    if flushed is not None:
                        h = flushed
                    ix = engram_ids.index(i)
                    if prefetch is not None:
                        mx.async_eval(h, pre)
                    h = layer.engram(h, hashes[:, :, ix], None)
                    if prefetch is not None:
                        prefetch.notify_consumed(layer.engram.embed)
                if capture and i in c.dspark_target_layer_ids:
                    flushed = decode_fused.flush_pending_post(shareds[0], h.shape, c)
                    if flushed is not None:
                        h = flushed
                    captured[i] = mx.mean(h, axis=2)
                shareds[0]["_defer_post"] = (
                    j + 1 < len(stage)
                    and "engram" not in stage[j + 1][1]
                    and not (capture and stage[j + 1][0] in c.dspark_target_layer_ids)
                )
                h, pre = decode_fused.decode_block_verify_nb(
                    layer, h, pre, [rcs[r][j] for r in range(b_n)], shareds, starts, c
                )
                pending = shareds[0].get("_pending_post")
                if pending is not None:
                    mx.async_eval(*pending, pre)
                else:
                    mx.async_eval(h, pre)
                for r in range(b_n):
                    rc = rcs[r]
                    rc[j].set_offset(starts[r] + r_n)
                    if histories is not None and j == 0:
                        rc[j][6] = mx.array(histories[r], mx.int64)
                    for slot in range(1, 7):
                        if rc[j][slot] is None:
                            width = c.index_head_dim if slot == 3 else c.head_dim
                            empty = mx.zeros((1, 0, width), h.dtype)
                            if slot == 1:
                                empty = pack_activation(empty)
                            elif slot == 2:
                                empty = pack_activation(empty, 4, 16, True)
                            elif slot == 3:
                                empty = pack_activation(empty, 4)
                            rc[j][slot] = mx.zeros((1, 0), mx.int64) if slot == 6 else empty
        flushed = decode_fused.flush_pending_post(shareds[0], h.shape, c)
        if flushed is not None:
            h = flushed
        logits = self._stage_output(h, pre, skip_logits)
        if verify_states is not None:
            for rc in rcs:
                for item in rc:
                    del item._mtp_verify_state
        for i, item in enumerate(cache):
            item.adopt_rows([rcs[r][i] for r in range(b_n)])
            item.advance(r_n)
        if capture:
            if set(captured) != set(c.dspark_target_layer_ids):
                raise ValueError("Incomplete DSpark target hidden capture")
            return logits, mx.concatenate([captured[i] for i in c.dspark_target_layer_ids], axis=-1)
        return logits

    def _finalize_cache_layer(self, item, new_end, dtype, history=None):
        c = self._config
        item.set_offset(new_end)
        if history is not None:
            item[6] = mx.array(history, mx.int64)
        for slot in range(1, 7):
            if item[slot] is None:
                width = c.index_head_dim if slot == 3 else c.head_dim
                empty = mx.zeros((1, 0, width), dtype)
                if slot == 1:
                    empty = pack_activation(empty)
                elif slot == 2:
                    empty = pack_activation(empty, 4, 16, True)
                elif slot == 3:
                    empty = pack_activation(empty, 4)
                item[slot] = mx.zeros((1, 0), mx.int64) if slot == 6 else empty

    def _packed_block(self, layer, j, i, h, pre, active, rc, shared_rows, ced_mid):
        c = self._config
        exact_min = max(32, -(-4 * c.n_routed_experts // c.n_activated_experts))

        if i == ced_mid and any(tail is not None for *_, tail in active):
            if hasattr(layer.attn, "compressor"):
                ap, ao, ac = hc_mixes(
                    h, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, c
                )
                x = hc_pre_norm(h, pre, layer.attn_norm.weight, layer.attn_norm.eps)
                attn_parts, h_parts, ap_parts, ao_parts, ac_parts = [], [], [], [], []
                new_active = []
                cursor = 0
                for r, b, e, st, tail in active:
                    if tail is not None:
                        keep = min(int(tail), e - b)
                        sl = e - keep
                        new_st = st + (e - b) - keep
                        if keep < e - b:
                            rc[r][j][1] = None
                        attn_parts.append(
                            layer.attn(
                                x[:, sl:e],
                                rc[r][j],
                                shared_rows[r],
                                new_st,
                                ced_kv=x[:, b:e],
                                ced_kv_start=st,
                            )
                        )
                        h_parts.append(h[:, sl:e])
                        ap_parts.append(ap[:, sl:e])
                        ao_parts.append(ao[:, sl:e])
                        ac_parts.append(ac[:, sl:e])
                        new_active.append((r, cursor, cursor + keep, new_st, tail))
                        cursor += keep
                    else:
                        attn_parts.append(
                            layer.attn(x[:, b:e], rc[r][j], shared_rows[r], st)
                        )
                        h_parts.append(h[:, b:e])
                        ap_parts.append(ap[:, b:e])
                        ao_parts.append(ao[:, b:e])
                        ac_parts.append(ac[:, b:e])
                        new_active.append((r, cursor, cursor + (e - b), st, None))
                        cursor += e - b
                h = mx.concatenate(h_parts, axis=1)
                ap = mx.concatenate(ap_parts, axis=1)
                ao = mx.concatenate(ao_parts, axis=1)
                ac = mx.concatenate(ac_parts, axis=1)
                attn_out = mx.concatenate(attn_parts, axis=1)
                active = new_active
            else:
                h_parts, pre_parts, new_active = [], [], []
                cursor = 0
                for r, b, e, st, tail in active:
                    if tail is not None:
                        keep = min(int(tail), e - b)
                        sl = e - keep
                        new_st = st + (e - b) - keep
                        if keep < e - b:
                            rc[r][j][1] = None
                        h_parts.append(h[:, sl:e])
                        pre_parts.append(pre[:, sl:e])
                        new_active.append((r, cursor, cursor + keep, new_st, tail))
                        cursor += keep
                    else:
                        h_parts.append(h[:, b:e])
                        pre_parts.append(pre[:, b:e])
                        new_active.append((r, cursor, cursor + (e - b), st, None))
                        cursor += e - b
                h = mx.concatenate(h_parts, axis=1)
                pre = mx.concatenate(pre_parts, axis=1)
                active = new_active
                ap, ao, ac = hc_mixes(
                    h, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, c
                )
                x = hc_pre_norm(h, pre, layer.attn_norm.weight, layer.attn_norm.eps)
                attn_out = mx.concatenate(
                    [
                        layer.attn(x[:, b:e], rc[r][j], shared_rows[r], st)
                        for r, b, e, st, _ in active
                    ],
                    axis=1,
                )
        else:
            ap, ao, ac = hc_mixes(
                h, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, c
            )
            x = hc_pre_norm(h, pre, layer.attn_norm.weight, layer.attn_norm.eps)
            attn_out = mx.concatenate(
                [
                    layer.attn(x[:, b:e], rc[r][j], shared_rows[r], st)
                    for r, b, e, st, _ in active
                ],
                axis=1,
            )

        h, fx = hc_post_pre_norm(
            attn_out, h, ao, ac, ap, layer.ffn_norm.weight, layer.ffn_norm.eps
        )
        fp, fo, fc = hc_mixes(
            h, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, c
        )
        if len(active) == 1:
            ffn_out = layer.ffn(fx, None, active[0][3] == 0)
        elif all(e - b >= exact_min for _, b, e, _, _ in active):
            gates = [
                layer.ffn.gate(fx[:, b:e], None, st == 0) for _, b, e, st, _ in active
            ]
            idx = mx.concatenate([g[0] for g in gates], axis=1)
            weights = mx.concatenate([g[1] for g in gates], axis=1)
            ffn_out = layer.ffn(fx, None, routing=(idx, weights))
        else:
            ffn_out = mx.concatenate(
                [layer.ffn(fx[:, b:e], None, st == 0) for _, b, e, st, _ in active],
                axis=1,
            )
        h = hc_post(ffn_out, h, fo, fc)
        return h, fp, active

    def _forward_packed(
        self,
        input_ids,
        cache,
        batch,
        *,
        skip_logits,
        capture,
        ced_prefill,
        prime_decoder,
    ):
        c = self._config
        stage = self._stage()
        if not skip_logits:
            raise ValueError("Packed prefill requires skip_logits=True")
        if self.pipeline_size != 1 or stage[0][1]._tensor_group is not None:
            raise ValueError("Packed prefill requires a single unsharded rank")
        if c.engram_layer_ids and self._hasher is None:
            raise ValueError(
                "DeepSeek V4.1 requires its tokenizer-derived Engram token map"
            )
        num_rows = len(batch.rows)
        rc = [[cache[j].caches[r] for j in range(len(stage))] for r in range(num_rows)]
        for r in range(num_rows):
            for i, item in enumerate(rc[r], self.start_idx):
                ratio = c.compress_ratios[i] if i in c.kv_source_layers else 0
                if item.compress_ratio is None:
                    item.compress_ratio = ratio
                elif item.compress_ratio != ratio:
                    raise ValueError("DeepSeek V4.1 cache compression layout mismatch")

        ced_mid = c.n_layers // 2
        mid = ced_mid - self.start_idx
        targets = c.dspark_target_layer_ids
        prime_dec = bool(prime_decoder and targets and min(targets) > ced_mid)
        orig_starts, orig_lens = [], []
        skip_decoder_rows, out_lens = [], []
        replayed_rows = [None] * num_rows
        captured_rows = [{} for _ in range(num_rows)]
        active = []
        for r, (row, (begin, end)) in enumerate(zip(batch.rows, batch.spans)):
            length = end - begin
            ced_chunk = bool(c.ced_prefill and ced_prefill and length > c.window_size)
            ced_tail = c.ced_tail() if ced_chunk else None
            skip_dec = bool(
                ced_tail is not None
                and (not capture or prime_dec)
                and (row.next_prefill_tokens or 0) > c.window_size
            )
            self._restore_pending(rc[r], mid, length, ced_tail)
            if rc[r][mid].has_pending() and not ced_chunk:
                replayed_rows[r] = self._replay_decoder(rc[r], stage, mid, prime_dec)
            start = rc[r][0].size()
            if any(item.size() != start for item in rc[r]):
                raise ValueError("DeepSeek V4.1 cache offsets diverged across layers")
            orig_starts.append(start)
            orig_lens.append(length)
            skip_decoder_rows.append(skip_dec)
            out_lens.append(min(ced_tail, length) if ced_tail is not None else length)
            active.append((r, begin, end, start, ced_tail))

        h = mx.repeat(self.embed(input_ids)[..., None, :], c.hc_mult, -2)
        pre = mx.broadcast_to(
            (mx.arange(c.hc_mult) == 0).astype(mx.float32), h.shape[:-1]
        )
        engram_ids = list(c.engram_layer_ids)
        row_hashes, row_histories = [None] * num_rows, [None] * num_rows
        if self._hasher is not None:
            for r, (begin, end) in enumerate(batch.spans):
                hashes_r, history_r = self._hasher(
                    input_ids[:, begin:end], rc[r][0][6], None
                )
                row_hashes[r] = hashes_r
                row_histories[r] = history_r
        shared_rows = [{} for _ in range(num_rows)]

        prefetch = getattr(self, "_engram_prefetch", None)
        following_prefetch = getattr(self, "_engram_next_prefetch", None)
        if following_prefetch is not None:
            following_prefetch.drain()
        prefill_backpressure = input_ids.shape[1] >= 256
        lagged = None
        h_dtype = h.dtype
        with (
            _prefill_cache_scope() if prefill_backpressure else nullcontext(),
            prefetch.forward() if prefetch is not None else nullcontext(),
        ):
            if (
                prefetch is not None
                and self._hasher is not None
                and active
                and all(e - b >= 64 for _, b, e, _, _ in active)
            ):
                plan = [
                    (
                        layer.engram.embed,
                        np.concatenate(
                            [row_hashes[r][:, :, engram_ids.index(i)] for r, *_ in active],
                            axis=1,
                        ),
                    )
                    for i, layer in stage
                    if "engram" in layer
                ]
                if plan:
                    prefetch.submit_plan(plan)
            for j, (i, layer) in enumerate(stage):
                if "engram" in layer and active:
                    ix = engram_ids.index(i)
                    if all(e - b >= 64 for _, b, e, _, _ in active):
                        if prefetch is not None:
                            mx.async_eval(h, pre)
                        packed_ids = np.concatenate(
                            [row_hashes[r][:, :, ix] for r, *_ in active], axis=1
                        )
                        h = layer.engram(h, packed_ids, None)
                        if prefetch is not None:
                            prefetch.notify_consumed(layer.engram.embed)
                    else:
                        h = mx.concatenate(
                            [
                                layer.engram(h[:, b:e], row_hashes[r][:, :, ix], None)
                                for r, b, e, _, _ in active
                            ],
                            axis=1,
                        )
                if capture and i in c.dspark_target_layer_ids:
                    for r, b, e, *_ in active:
                        captured_rows[r][i] = mx.mean(h[:, b:e], axis=2)
                if active:
                    h, pre, active = self._packed_block(
                        layer, j, i, h, pre, active, rc, shared_rows, ced_mid
                    )
                    if i == ced_mid:
                        keep_h, keep_pre, next_active = [], [], []
                        cursor = 0
                        for r, b, e, st, tail in active:
                            hr, pr = h[:, b:e], pre[:, b:e]
                            if tail is not None:
                                hr, pr = _ced_decoder_input(
                                    hr,
                                    pr,
                                    rc[r],
                                    j,
                                    shared_rows[r],
                                    orig_lens[r],
                                    tail,
                                    skip_decoder_rows[r],
                                )
                            if skip_decoder_rows[r]:
                                continue
                            keep_h.append(hr)
                            keep_pre.append(pr)
                            size = hr.shape[1]
                            st -= size - (e - b)
                            next_active.append((r, cursor, cursor + size, st, tail))
                            cursor += size
                        if next_active:
                            if next_active != active:
                                h = mx.concatenate(keep_h, axis=1)
                                pre = mx.concatenate(keep_pre, axis=1)
                            active = next_active
                            exact_min = max(
                                32, -(-4 * c.n_routed_experts // c.n_activated_experts)
                            )
                            if (
                                len(active) > 1
                                and any(tail is not None for *_, tail in active)
                                and not all(e - b >= exact_min for _, b, e, _, _ in active)
                            ):
                                tail_rows = [
                                    (r, h[:, b:e], pre[:, b:e], st, tail)
                                    for r, b, e, st, tail in active
                                ]
                                for r, hr, pr, st, tail in tail_rows:
                                    for dj, (di, dlayer) in enumerate(
                                        stage[j + 1 :], start=j + 1
                                    ):
                                        if capture and di in c.dspark_target_layer_ids:
                                            captured_rows[r][di] = mx.mean(hr, axis=2)
                                        hr, pr = dlayer(
                                            hr,
                                            pr,
                                            rc[r][dj],
                                            shared_rows[r],
                                            st,
                                            None,
                                            ced_tail=tail,
                                        )
                                        mx.async_eval(hr, pr)
                                for dj in range(j + 1, len(stage)):
                                    for r in range(num_rows):
                                        self._finalize_cache_layer(
                                            rc[r][dj],
                                            orig_starts[r] + orig_lens[r],
                                            h_dtype,
                                        )
                                for r in range(num_rows):
                                    self._finalize_cache_layer(
                                        rc[r][j],
                                        orig_starts[r] + orig_lens[r],
                                        h_dtype,
                                        row_histories[r] if j == 0 else None,
                                    )
                                break
                        else:
                            active = []
                    if active:
                        if prefill_backpressure:
                            mx.async_eval(h, pre)
                            if lagged is not None:
                                mx.eval(*lagged)
                            lagged = (h, pre)
                        else:
                            mx.async_eval(h, pre)
                for r in range(num_rows):
                    self._finalize_cache_layer(
                        rc[r][j],
                        orig_starts[r] + orig_lens[r],
                        h_dtype,
                        row_histories[r] if j == 0 else None,
                    )
        for r in range(num_rows):
            for item in rc[r]:
                item.advance(orig_lens[r])
        logits = mx.zeros((1, input_ids.shape[1], c.dim), h_dtype)
        if capture:
            row_hiddens = []
            for r in range(num_rows):
                if skip_decoder_rows[r]:
                    row_hiddens.append(None)
                    continue
                if not targets or set(captured_rows[r]) != set(targets):
                    raise ValueError("Incomplete DSpark target hidden capture")
                hidden = mx.concatenate(
                    [captured_rows[r][i][:, -out_lens[r] :] for i in targets],
                    axis=-1,
                )
                if replayed_rows[r]:
                    before = [replayed_rows[r][i] for i in targets]
                    hidden = mx.concatenate([mx.concatenate(before, -1), hidden], 1)
                row_hiddens.append(hidden)
            return logits, row_hiddens
        return logits

    def _forward(
        self, input_ids, cache=None, inputs_embeds=None, token_types=None, **kwargs
    ):
        c = self._config
        cache = self.make_cache() if cache is None else cache
        stage = self._stage()
        skip_logits = bool(kwargs.get("skip_logits", False))
        if len(cache) != len(stage):
            raise ValueError("DeepSeek V4.1 cache layer count mismatch")
        packed_batch = packed_batch_of(cache)
        if packed_batch is not None:
            return self._forward_packed(
                input_ids,
                cache,
                packed_batch,
                skip_logits=skip_logits,
                capture=bool(kwargs.get("return_dspark_hidden", False)),
                ced_prefill=bool(kwargs.get("_ced_prefill", False)),
                prime_decoder=bool(kwargs.get("_dspark_prime", False)),
            )
        for i, item in enumerate(cache, self.start_idx):
            ratio = c.compress_ratios[i] if i in c.kv_source_layers else 0
            if item.compress_ratio is None:
                item.compress_ratio = ratio  # Upgrade a legacy full snapshot.
            elif item.compress_ratio != ratio:
                raise ValueError("DeepSeek V4.1 cache compression layout mismatch")
        if c.engram_layer_ids and self._hasher is None:
            raise ValueError(
                "DeepSeek V4.1 requires its tokenizer-derived Engram token map"
            )
        masks = cache[0].make_mask(input_ids.shape[1])
        capture = bool(kwargs.get("return_dspark_hidden", False))
        if self._batched_decode_ok(input_ids.shape, cache, masks, inputs_embeds, capture, kwargs):
            return self._forward_decode_batched(input_ids, cache, skip_logits, capture)
        verify_rows = kwargs.get("mtp_verify_states")
        if verify_rows is not None and input_ids.shape[0] > 1:
            if not self._batched_verify_ok(input_ids, cache, masks, inputs_embeds, kwargs):
                raise ValueError("DeepSeek V4.1 cannot verify these requests together")
            return self._forward_verify_batched(input_ids, cache, verify_rows, capture, skip_logits)
        if verify_rows is None and self._batched_short_prefill_ok(
            input_ids, cache, masks, inputs_embeds, capture, kwargs
        ):
            return self._forward_verify_batched(input_ids, cache, None, capture, skip_logits)
        if capture and input_ids.shape[0] != 1:
            raise ValueError(
                "DSpark target capture currently requires one unpadded row"
            )
        captured, replayed, skip_decoder = {}, None, False
        engram_ids = list(c.engram_layer_ids)
        results, rows = [], [[] for _ in stage]
        for row in range(input_ids.shape[0]):
            valid = (
                np.ones(input_ids.shape[1], bool)
                if masks is None
                else np.asarray(masks[row])
            )
            positions = np.flatnonzero(valid)
            if not len(positions):
                width = c.dim if skip_logits else c.vocab_size
                results.append(mx.zeros((1, input_ids.shape[1], width)))
                for i, item in enumerate(cache):
                    rows[i].append(item.extract(row))
                continue
            begin, end = int(positions[0]), int(positions[-1]) + 1
            if capture and (begin != 0 or end != input_ids.shape[1]):
                raise ValueError("DSpark target capture requires an unpadded row")
            if end - begin != len(positions):
                raise ValueError("Prefill padding must be contiguous")
            rc = [item.extract(row) for item in cache]
            verify_states = kwargs.get("mtp_verify_states")
            verify = verify_states is not None
            ced_chunk = (
                c.ced_prefill
                and kwargs.get("_ced_prefill", False)
                and verify_states is None
                and end - begin > c.window_size
            )
            mid = c.n_layers // 2 - self.start_idx
            # DSpark prompt priming reads the decoder target layers. When they all
            # follow the midpoint, a skipped chunk captures nothing (the next
            # chunk restarts the draft context) and a replay captures its window.
            targets = c.dspark_target_layer_ids
            prime_decoder = bool(kwargs.get("_dspark_prime")) and bool(targets)
            prime_decoder = prime_decoder and min(targets) > c.n_layers // 2
            ced_tail = c.ced_tail() if ced_chunk else None
            if 0 <= mid < len(rc):
                self._restore_pending(rc, mid, end - begin, ced_tail)
                if rc[mid].has_pending() and not ced_chunk:
                    replayed = self._replay_decoder(rc, stage, mid, prime_decoder)
            if verify_states is not None:
                for item, state in zip(rc, verify_states):
                    item._mtp_verify_state = state
            start = rc[0].size()
            if any(item.size() != start for item in rc):
                raise ValueError("DeepSeek V4.1 cache offsets diverged across layers")
            ids = input_ids[row : row + 1, begin:end]
            image_mask = ids == c.image_token_id if inputs_embeds is not None else None
            verify_tree = kwargs.get("_verify_tree") if verify_states is not None else None
            h = (
                self.embed(ids)
                if inputs_embeds is None
                else inputs_embeds[row : row + 1, begin:end]
            )
            hashes, history = (None, None)
            if self._hasher is not None:
                hashes, history = self._hasher(
                    ids,
                    rc[0][6],
                    image_mask,
                    parent_idx=verify_tree.parent_idx if verify_tree is not None else None,
                )
            h = mx.repeat(h[..., None, :], c.hc_mult, -2)
            pre = mx.broadcast_to(
                (mx.arange(c.hc_mult) == 0).astype(mx.float32), h.shape[:-1]
            )
            # Agree on fused-decode stage support across pipeline ranks BEFORE
            # _receive_stage so ranks never deadlock between all_sum and recv.
            short_prefill_candidate = (
                verify_states is None
                and 2 <= end - begin <= decode_fused.MAX_BATCH
                and inputs_embeds is None
                and ced_tail is None
            )
            short_prefill_stages_ok = (
                self._stages_decode_fused()
                if (short_prefill_candidate and self.pipeline_size > 1)
                else None
            )
            # A prefill helper ran the layers before this stage on another Mac.
            stage_input = kwargs.get("_stage_input")
            if stage_input is not None:
                h, pre = stage_input["h"], stage_input["pre"]
            elif self.pipeline_rank < self.pipeline_size - 1:
                h, pre = _receive_stage(h, pre, self.pipeline_rank + 1)
            shared = {} if stage_input is None else dict(stage_input["shared"])
            if verify_tree is not None:
                shared["_verify_tree"] = verify_tree
            # Only cache-only scheduler calls may omit decoder logits. A short
            # contiguous suffix retains its existing window rather than
            # pretending that a full replay window was present in this chunk.
            ced_mid = c.n_layers // 2
            skip_decoder = (
                ced_tail is not None
                and (not capture or prime_decoder)
                and image_mask is None
                and self.pipeline_size == 1
                and stage[0][1]._tensor_group is None
                and int(kwargs.get("next_prefill_tokens") or 0) > c.window_size
            )
            # An MTP verify block OR a short-suffix prefill (2 <= T <= MAX_BATCH, e.g.
            # after KV prefix cache hit) runs through the fused decode kernels token-exactly
            # (decode_fused.decode_block_verify) when every stage layer supports them.
            if (
                verify_states is not None
                and inputs_embeds is None
                and 1 <= end - begin <= decode_fused.MAX_BATCH
                and all(decode_fused.supported(layer, c) for _, layer in stage)
            ):
                shared["_verify_rows"] = True
            elif (
                short_prefill_candidate
                and not skip_decoder
                and decode_fused.short_prefill_fused_eligible(
                    end - begin,
                    inputs_embeds_is_none=True,
                    ced_tail_is_none=True,
                    skip_decoder=False,
                    start=start,
                    has_sink_penalty=(
                        c.bos_sink_guard
                        or any("_sink_penalty" in layer.ffn.gate for _, layer in stage)
                    ),
                    stages_supported=(
                        short_prefill_stages_ok
                        if short_prefill_stages_ok is not None
                        else all(decode_fused.supported(layer, c) for _, layer in stage)
                    ),
                )
            ):
                shared["_fused_short_prefill"] = True
            fused_block_rows = bool(
                shared.get("_verify_rows") or shared.get("_fused_short_prefill")
            )
            prefetch = getattr(self, "_engram_prefetch", None)
            following_prefetch = getattr(self, "_engram_next_prefetch", None)
            release_carry = (
                following_prefetch.start_deferred
                if following_prefetch is not None
                else None
            )
            # A fully lazy prefill loop pins every intermediate until the logits
            # eval (+14.5GB per 2048-token chunk). Prefill bounds that under a
            # bounded pool: each layer is submitted, then the previous layer is
            # waited on, so the CPU builds layer k+1 while the GPU runs layer k
            # and at most two layers' intermediates are alive. Decode/verify
            # widths are only submitted (async_eval).
            prefill_backpressure = end - begin >= 256
            lagged = None
            with (
                _prefill_cache_scope() if prefill_backpressure else nullcontext(),
                prefetch.forward(release_carry)
                if prefetch is not None
                else nullcontext(),
            ):
                if prefetch is not None and hashes is not None:
                    plan = [
                        (layer.engram.embed, hashes[:, :, engram_ids.index(i)])
                        for i, layer in stage
                        if "engram" in layer
                    ]
                    if plan:
                        prefetch.submit_plan(
                            plan, verify=verify, on_done=release_carry
                        )
                for j, (i, layer) in enumerate(stage):
                    if "engram" in layer:
                        shared.pop("_precomputed_attn_x", None)
                        flushed = decode_fused.flush_pending_post(shared, h.shape, c)
                        if flushed is not None:
                            h = flushed
                        ix = engram_ids.index(i)
                        if prefetch is not None:
                            mx.async_eval(h, pre)
                        h = layer.engram(h, hashes[:, :, ix], image_mask, verify=verify)
                        if prefetch is not None:
                            prefetch.notify_consumed(layer.engram.embed)
                    if (
                        capture
                        and i in c.dspark_target_layer_ids
                        and not (skip_decoder and i > ced_mid)
                    ):
                        flushed = decode_fused.flush_pending_post(shared, h.shape, c)
                        if flushed is not None:
                            h = flushed
                        captured[i] = mx.mean(h, axis=2)
                    query_start = start
                    if ced_tail is not None and i > ced_mid:
                        query_start = start + end - begin - h.shape[1]
                    if i <= ced_mid or not skip_decoder:
                        can_defer = False
                        next_attn_norm = None
                        if (
                            ced_tail is None
                            and image_mask is None
                            and not skip_decoder
                            and j + 1 < len(stage)
                            and type(layer).__call__ is _BLOCK_CALL
                        ):
                            next_i, next_layer = stage[j + 1]
                            if (
                                type(next_layer).__call__ is _BLOCK_CALL
                                and "engram" not in next_layer
                                and not (capture and next_i in c.dspark_target_layer_ids)
                            ):
                                if fused_block_rows or (
                                    h.shape[0] == 1
                                    and h.shape[1] == 1
                                    and getattr(rc[j + 1], "_mtp_verify_state", None) is None
                                    and ("_sink_penalty" not in next_layer.ffn.gate or query_start > 0)
                                    and decode_fused.supported(next_layer, c)
                                ):
                                    can_defer = True
                                elif (
                                    not (
                                        h.shape[0] == 1
                                        and h.shape[1] == 1
                                        and getattr(rc[j], "_mtp_verify_state", None) is None
                                        and ("_sink_penalty" not in layer.ffn.gate or query_start > 0)
                                        and decode_fused.supported(layer, c)
                                    )
                                ):
                                    next_attn_norm = next_layer.attn_norm
                        shared["_defer_post"] = can_defer
                        if not fused_block_rows and not (
                            ced_tail is None
                            and image_mask is None
                            and h.shape[0] == 1
                            and h.shape[1] == 1
                            and getattr(rc[j], "_mtp_verify_state", None) is None
                            and ("_sink_penalty" not in layer.ffn.gate or query_start > 0)
                            and decode_fused.supported(layer, c)
                        ):
                            flushed = decode_fused.flush_pending_post(shared, h.shape, c)
                            if flushed is not None:
                                h = flushed
                        h, pre = layer(
                            h,
                            pre,
                            rc[j],
                            shared,
                            query_start,
                            image_mask,
                            ced_tail=ced_tail if i >= ced_mid else None,
                            next_attn_norm=next_attn_norm,
                        )
                    if i == ced_mid and ced_tail is not None:
                        shared.pop("_precomputed_attn_x", None)
                        h, pre = _ced_decoder_input(
                            h, pre, rc, j, shared, end - begin, ced_tail, skip_decoder
                        )
                        if image_mask is not None and h.shape[1] > end - begin:
                            image_mask = mx.pad(
                                image_mask, [(0, 0), (h.shape[1] - (end - begin), 0)]
                            )
                    if prefill_backpressure:
                        pre_x = shared.get("_precomputed_attn_x")
                        current_state = (h, pre) if pre_x is None else (h, pre, pre_x)
                        mx.async_eval(*current_state)
                        if lagged is not None:
                            mx.eval(*lagged)
                        lagged = current_state
                    else:
                        # The GPU runs this layer while the next one is built.
                        pending = shared.get("_pending_post")
                        if pending is not None:
                            mx.async_eval(*pending, pre)
                        else:
                            pre_x = shared.get("_precomputed_attn_x")
                            if pre_x is not None:
                                mx.async_eval(h, pre, pre_x)
                            else:
                                mx.async_eval(h, pre)
                    rc[j].set_offset(start + end - begin)
                    if history is not None and j == 0:
                        rc[j][6] = mx.array(history, mx.int64)
                    for slot in range(1, 7):
                        if rc[j][slot] is None:
                            width = c.index_head_dim if slot == 3 else c.head_dim
                            empty = mx.zeros((1, 0, width), h.dtype)
                            if slot == 1:
                                empty = pack_activation(empty)
                            elif slot == 2:
                                empty = pack_activation(empty, 4, 16, True)
                            elif slot == 3:
                                empty = pack_activation(empty, 4)
                            rc[j][slot] = (
                                mx.zeros((1, 0), mx.int64) if slot == 6 else empty
                            )
                    rows[j].append(rc[j])
            shared.pop("_precomputed_attn_x", None)
            flushed = decode_fused.flush_pending_post(shared, h.shape, c)
            if flushed is not None:
                h = flushed
            stage_capture = kwargs.get("_stage_capture")
            if stage_capture is not None:
                stage_capture.update(h=h, pre=pre, shared=shared)
            if h.shape[1] > end - begin:
                h, pre = h[:, begin - end :], pre[:, begin - end :]
            if skip_decoder:
                width = c.dim if skip_logits else c.vocab_size
                logits = mx.zeros((1, h.shape[1], width), h.dtype)
            else:
                logits = self._stage_output(h, pre, skip_logits)
            # The scheduler discards this tail-only result. Ordinary forward
            # calls still return real logits for every input token.
            results.append(
                mx.pad(
                    logits,
                    [
                        (0, 0),
                        (begin, input_ids.shape[1] - end),
                        (0, 0),
                    ],
                )
            )
        for i, item in enumerate(cache):
            # Rows ran in place on the copies extract() handed out; a batch keeps them as
            # rows rather than re-concatenating every slot of every layer each step.
            item.adopt_rows(rows[i])
            item.advance(input_ids.shape[1])
        if skip_decoder and len(results) == 1 and end - begin >= ced_tail:
            first, last, step = cache[mid].replay_span
            if last != start or step != end - begin:
                first = start
            cache[mid].replay_span = first, start + end - begin, end - begin
        width = max(row.shape[1] for row in results)
        results = [
            row
            if row.shape[1] == width
            else mx.pad(row, [(0, 0), (width - row.shape[1], 0), (0, 0)])
            for row in results
        ]
        logits = mx.concatenate(results, 0)
        if capture:
            if skip_decoder:
                return logits, None
            if not c.dspark_target_layer_ids or set(captured) != set(
                c.dspark_target_layer_ids
            ):
                raise ValueError("Incomplete DSpark target hidden capture")
            hidden = mx.concatenate(
                [captured[i][:, -logits.shape[1] :] for i in c.dspark_target_layer_ids],
                axis=-1,
            )
            if replayed:
                # The replayed window directly precedes this forward's rows.
                before = [replayed[i] for i in c.dspark_target_layer_ids]
                hidden = mx.concatenate([mx.concatenate(before, -1), hidden], 1)
            return logits, hidden
        return logits
