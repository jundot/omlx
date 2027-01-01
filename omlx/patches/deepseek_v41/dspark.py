# SPDX-License-Identifier: MIT
"""V4.1 DSpark stages, following the published single-pass mHC forward.

The physical context ring is shared with the V4 implementation. Draft keys
never enter that ring. Server acceptance/rollback is a separate integration.
"""

from dataclasses import replace

import mlx.core as mx
import mlx.nn as nn

from omlx.steering import rows as steering_rows

from ..mlx_lm_mtp.deepseek_v4_dspark import DSparkContextCache
from . import decode_fused
from .head import head_logits, project_logits
from .language import Attention, Block, RMSNorm, hc_mixes, hc_post, hc_pre, rope
from .quantization import QuantizedProjection, pack_activation, quantize_activation


class DSparkAttention(Attention):
    def context_rows(self, main_x, start):
        positions = range(start, start + main_x.shape[1])
        kv = decode_fused.tensor_unit_rows(self.wkv, main_x)
        kv = self.wkv(main_x) if kv is None else kv
        return quantize_activation(
            rope(self.kv_norm(kv), positions, self._config, False)
        )

    def append_context(self, main_x, cache, *, start_offset=None):
        start = cache.offset if start_offset is None else start_offset
        kv = self.context_rows(main_x, start)
        cache.append(kv[:, None], start_offset=start_offset)

    def append_context_rows(self, main_xs, caches):
        """append_context for several requests' newly committed rows in one projection."""
        c = self._config
        positions = [
            p
            for x, item in zip(main_xs, caches)
            for p in range(item.offset, item.offset + x.shape[1])
        ]
        kv = quantize_activation(
            rope(self.kv_norm(self.wkv(mx.concatenate(main_xs, axis=1))), positions, c, False)
        )
        at = 0
        for x, item in zip(main_xs, caches):
            item.append(kv[:, None, at : at + x.shape[1]])
            at += x.shape[1]

    def __call__(self, x, cache):
        c = self._config
        caches = cache if isinstance(cache, list) else [cache]
        batch, length, _ = x.shape
        positions = [p for item in caches for p in range(item.offset, item.offset + length)]

        def flat(t):
            return t.reshape(1, batch * length, *t.shape[2:])

        q = rope(
            flat(self.wq_b(self.q_norm(self.wq_a(x))).reshape(batch, length, c.n_heads, c.head_dim)),
            positions,
            c,
            False,
        ).reshape(batch, length, c.n_heads, c.head_dim)
        draft_kv = quantize_activation(
            rope(flat(self.kv_norm(self.wkv(x))), positions, c, False)
        ).reshape(batch, length, -1)
        sizes = [item.keys.shape[2] for item in caches]
        top = max(sizes)
        rings = mx.concatenate(
            [mx.pad(item.keys[:, 0], [(0, 0), (top - size, 0), (0, 0)]) for item, size in zip(caches, sizes)]
        )
        kv = mx.concatenate([rings, draft_kv], axis=1)
        mask = None
        if min(sizes) != top:
            mask = mx.arange(top + length) >= mx.array([top - size for size in sizes])[:, None, None, None]
        # V4.1 does not apply V4's per-head query RMS normalization.
        # The checkpoint's sink and attention accumulation are FP32. SDPA
        # requires a matching sink dtype, so promote this small draft block
        # instead of rounding the learned sink down to BF16.
        out = (
            mx.fast.scaled_dot_product_attention(
                q.astype(mx.float32).transpose(0, 2, 1, 3),
                kv[:, None].astype(mx.float32),
                kv[:, None].astype(mx.float32),
                scale=c.head_dim**-0.5,
                mask=mask,
                sinks=self.attn_sink.astype(mx.float32),
            )
            .transpose(0, 2, 1, 3)
            .astype(q.dtype)
        )
        out = rope(flat(out), positions, c, False, inverse=True).reshape(
            batch, length, c.n_heads, c.head_dim
        )
        # 1017 reference DSparkAttention: act_quant(o) before the wo_a einsum.
        grouped = quantize_activation(out.reshape(batch, length, c.o_groups, -1))
        weight = self.wo_a.weight
        if isinstance(self.wo_a, nn.QuantizedLinear):
            weight = mx.dequantize(
                weight,
                self.wo_a.scales,
                self.wo_a.get("biases"),
                group_size=self.wo_a.group_size,
                bits=self.wo_a.bits,
                mode=self.wo_a.mode,
                dtype=mx.bfloat16,
            )
        weight = weight.reshape(c.o_groups, c.o_lora_rank, -1)
        return self.wo_b(mx.einsum("bsgd,grd->bsgr", grouped, weight).flatten(-2))


class MarkovHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed = nn.Embedding(c.vocab_size, c.dspark_markov_rank)
        self.head = nn.Linear(c.dspark_markov_rank, c.vocab_size, bias=False)

    def __call__(self, ids):
        embedding = self.embed(ids)
        return (
            project_logits(embedding, self.head.weight),
            embedding,
        )


class ConfidenceHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.proj = nn.Linear(c.dim + c.dspark_markov_rank, 1, bias=False)

    def unpack(self):
        p = self.proj
        if isinstance(p, QuantizedProjection):
            self.proj = nn.Linear(p.input_dims, 1, bias=False)
            self.proj.weight = mx.dequantize(
                p.weight,
                p.scales,
                p.get("biases"),
                group_size=p.group_size,
                bits=p.bits,
                mode=p.mode,
            )

    def __call__(self, h, markov):
        joined = mx.concatenate([h, markov], axis=-1).astype(mx.float32)
        return (joined @ self.proj.weight.astype(mx.float32).T).squeeze(-1)

    def split(self, h):
        """The logits of ``h`` alone, and the weights for the Markov embedding."""
        weight = self.proj.weight[0].astype(mx.float32)
        return h.astype(mx.float32) @ weight[: h.shape[-1]], weight[h.shape[-1] :]


class DSparkBlock(Block):
    def __init__(self, c, stage):
        experts, active = c.get_moe_config(c.n_layers + stage)
        draft = replace(
            c,
            n_routed_experts=experts,
            n_activated_experts=active,
            engram_layer_ids=(),
            engram_num_embeddings=(),
            # Drafts keep the A16 path, as their dense projections do.
            a8_prefill=False,
        )
        super().__init__(draft, c.n_layers + stage)
        self.attn = DSparkAttention(draft, c.n_layers + stage)
        if stage == 0:
            self.main_proj = nn.Linear(
                c.dim * len(c.dspark_target_layer_ids), c.dim, bias=False
            )
            self.main_norm = RMSNorm(c.dim, c.norm_eps)
        if stage == c.n_mtp_layers - 1:
            self.norm = RMSNorm(c.dim, c.norm_eps)
            self.markov_head = MarkovHead(c)
            self.confidence_head = ConfidenceHead(c)

    def steering(self, n):
        packs = steering_rows.scoped_packs(n)
        if packs is None:
            return None
        stage = self.attn._layer - self._config.n_layers
        return steering_rows.Steer(
            packs, lambda x, writer: steering_rows.project_draft(x, packs, stage, writer)
        )

    def __call__(self, h, pre, cache):
        c = self._config
        items = cache if isinstance(cache, list) else [cache]
        if (
            h.shape[0] * h.shape[1] <= decode_fused.MAX_BATCH
            and all(item.keys is not None and item.keys.shape[2] == c.window_size for item in items)
            and decode_fused.supported(self, c)
        ):
            rings = [pack_activation(item.keys[0, 0]) for item in items]
            trig = decode_fused.draft_trig(c, [item.offset for item in items], h.shape[1])
            return decode_fused.draft_block_nb(self, h, pre, rings, *trig, c, {})
        steer = self.steering(h.shape[0])
        ap, ao, ac = hc_mixes(
            h, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, self._config
        )
        attn = self.attn(self.attn_norm(hc_pre(h, pre)), cache)
        attn = attn if steer is None else steer(attn, "attn")
        h = hc_post(attn, h, ao, ac)
        fp, fo, fc = hc_mixes(
            h, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self._config
        )
        ffn = self.ffn(self.ffn_norm(hc_pre(h, ap)), None)
        ffn = ffn if steer is None else steer(ffn, "ffn")
        h = hc_post(ffn, h, fo, fc)
        return h, fp

    def queue_block(self, model, main_hidden, row, anchor, cache, depth):
        """proposal_forward for a verify whose last committed row (``row``, an array) the
        host does not know yet, from the first stage. Returns the draft logits, what
        ConfidenceHead.split gives for the block, and every stage's context rows of
        ``main_hidden``, or None where the fused stages do not run."""
        c = model._config
        ready = all(
            item.keys is not None
            and item.keys.shape[2] == c.window_size
            and decode_fused.supported(stage, stage._config)
            for stage, item in zip(model.mtp, cache)
        )
        if not ready or not 1 <= depth <= min(c.dspark_block_size, decode_fused.MAX_BATCH):
            return None
        start, rows = cache[0].offset, main_hidden.shape[1]
        projected = decode_fused.tensor_unit_rows(self.main_proj, main_hidden)
        projected = self.main_norm(self.main_proj(main_hidden) if projected is None else projected)
        cos, sin = decode_fused.draft_trig(c, [start + 1], rows + depth - 1)
        at = row + mx.arange(depth)
        slots = mx.arange(c.window_size)
        age = (start + row - slots) % c.window_size
        held = mx.where(age <= row, c.window_size + row - age, slots)
        context = [stage.attn.context_rows(projected, start) for stage in model.mtp]
        # mlx: launches of different command buffers overlap, a barrier stops all of its own.
        mx.async_eval(context)
        rings = [
            pack_activation(mx.concatenate([item.keys[0, 0], kv[0]]))[held]
            for item, kv in zip(cache, context)
        ]
        mx.async_eval(rings)
        h, pre = _block_input(model, anchor.reshape(1, 1), depth)
        shared = {}
        for stage, ring in zip(model.mtp, rings):
            h, pre = decode_fused.draft_block_nb(
                stage, h, pre, [ring], cos[at], sin[at], stage._config, shared
            )
        _, hidden, sums = decode_fused._expand(decode_fused.residual_of(h, shared), c)
        normed = decode_fused._norm_quant(*decode_fused._normed(model.mtp[-1].norm, hidden, sums, c))[0]
        confidence = model.mtp[-1].confidence_head.split(hidden)
        mx.async_eval(confidence)
        return head_logits(model.head, normed[None], draft=True), confidence, context


def make_stages(c):
    if c.dspark_block_size <= 0 or c.n_mtp_layers <= 0 or not c.dspark_target_layer_ids:
        raise ValueError("MTP preservation requires a complete DSpark configuration")
    if any(i < 0 or i >= c.n_layers for i in c.dspark_target_layer_ids):
        raise ValueError("Invalid DSpark target layer")
    if len(c.compress_ratios) < c.n_layers + c.n_mtp_layers or any(
        c.compress_ratios[c.n_layers : c.n_layers + c.n_mtp_layers]
    ):
        raise ValueError("DSpark stages require uncompressed local attention")
    return [DSparkBlock(c, i) for i in range(c.n_mtp_layers)]


def make_cache(c):
    return [DSparkContextCache(c.window_size) for _ in range(c.n_mtp_layers)]


def forward_spec(model, input_ids, main_hidden, cache, *, temperature=0.0):
    """Seed context on the first call; subsequently propose a full draft block.

    main_hidden must contain only newly committed target positions. Calls after
    priming append exactly one position, matching the published DSpark contract.
    Returned proposals still require verification by the target model.
    """
    c = model._config
    if not c.preserve_mtp:
        raise ValueError("This checkpoint was loaded without DSpark weights")
    if len(cache) != len(model.mtp) or len({item.offset for item in cache}) != 1:
        raise ValueError("DSpark stage cache offsets differ")
    if input_ids.ndim != 2 or input_ids.shape[1] != 1:
        raise ValueError("DSpark requires one initial token per batch row")
    if (
        main_hidden.ndim != 3
        or main_hidden.shape[0] != input_ids.shape[0]
        or main_hidden.shape[-1] != c.dim * len(c.dspark_target_layer_ids)
    ):
        raise ValueError("Invalid DSpark target hidden shape")
    initial = cache[0].offset == 0
    if main_hidden.shape[1] < 1 or (not initial and main_hidden.shape[1] != 1):
        raise ValueError("DSpark decode appends exactly one committed target position")
    first = model.mtp[0]
    main_x = first.main_norm(first.main_proj(main_hidden))
    for stage, item in zip(model.mtp, cache):
        stage.attn.append_context(main_x, item)
    if initial:
        return None
    logits, h = proposal_forward(model, input_ids, cache)
    final = model.mtp[-1]
    proposed, biases, embeddings = [input_ids[:, 0]], [], []
    for i in range(c.dspark_block_size):
        bias, embedding = final.markov_head(proposed[-1])
        step = logits[:, i] + bias
        token = (
            mx.argmax(step, axis=-1)
            if temperature == 0
            else mx.random.categorical(step / temperature)
        )
        proposed.append(token.astype(input_ids.dtype))
        biases.append(step)
        embeddings.append(embedding)
    return (
        mx.stack(proposed, axis=1),
        mx.stack(biases, axis=1),
        final.confidence_head(h, mx.stack(embeddings, axis=1)),
    )


def proposal_forward(model, input_ids, cache, draft_length=None):
    """Compute parallel draft logits; the shared loop applies Markov biases."""
    h = proposal_hidden(model, input_ids, cache, draft_length)
    final = model.mtp[-1]
    return head_logits(model.head, final.norm(h), draft=True), h


def proposal_hidden(model, input_ids, cache, draft_length=None):
    """The last stage's output of proposal_forward, before its norm and vocabulary head
    (several requests' blocks can share one head projection)."""
    c = model._config
    width = max(1, min(draft_length or c.dspark_block_size, c.dspark_block_size))
    h, pre = _block_input(model, input_ids, width)
    for stage, item in zip(model.mtp, cache):
        h, pre = stage(h, pre, item)
    return hc_pre(h, pre)


def _block_input(model, input_ids, width):
    c = model._config
    input_ids = input_ids.reshape(input_ids.shape[0], -1)[:, -1:]
    ids = mx.concatenate(
        [
            input_ids,
            mx.full(
                (input_ids.shape[0], width - 1),
                c.dspark_noise_token_id,
                dtype=input_ids.dtype,
            ),
        ],
        axis=1,
    )
    h = mx.repeat(model.embed(ids)[..., None, :], c.hc_mult, -2)
    pre = mx.broadcast_to((mx.arange(c.hc_mult) == 0).astype(mx.float32), h.shape[:-1])
    return h, pre
