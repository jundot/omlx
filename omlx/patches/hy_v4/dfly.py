# SPDX-License-Identifier: Apache-2.0
"""DFly2 and DFly2.1, the block drafters in Hy4 and Hy4-flash checkpoints.

A draft block is ``[bonus, MASK x N]`` at positions ``a .. a+N``, where ``a``
is the bonus token's position. The bonus embedding and target's last committed
hidden state are fused into slot 0, or slots 0-2 with ``fuse012``. Five
single-stream pre-norm layers run over the block; layer ``i`` attends to

* the latent KV cache of target layer ``dfly_target_kv_layers[i]`` at the
  slots that target layer's indexer selected for the last committed row
  (every committed slot while the context is shorter than the indexer's
  top-k), and
* the block's own keys, causally.

The drafter keeps no KV cache of its own. DFly2 corrects draft row ``k + 1``
with the previous token's embedding before the shared LM head. DFly2.1
samples draft ``k`` from row ``k`` (including the anchor), and corrects the
logits with a low-rank, slot-scaled residual conditioned on the previous token.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.mla import MultiLinear

from .config import ModelConfig, TextConfig


@dataclass
class DFlyConfig:
    layers: int
    block_size: int
    mask_token_id: int
    kv_layers: tuple[int, ...]
    index_layers: tuple[int, ...]
    ffn_width: int
    post_proj_norm: bool
    sample_from_anchor: bool = False
    enable_lm_head_fp32: bool | None = None
    use_mtp_fuse012: bool = False
    enable_hidden_correction: bool = True
    hidden_correction_intermediate_size: int | None = None
    enable_logit_correction: bool = False
    logit_correction_intermediate_size: int | None = None
    logit_correction_rank: int = 128
    logit_correction_num_slots: int = 0
    enable_confidence_head: bool = False
    confidence_head_with_lc: bool = False
    has_own_lm_head: bool = False

    @classmethod
    def from_model(cls, config: ModelConfig, ffn_width: int, post_proj_norm: bool):
        n = config.dfly_num_hidden_layers
        if type(n) is not int or n < 1:
            raise ValueError(
                f"dfly_num_hidden_layers must be a positive integer, got {n!r}"
            )
        text = config.text_config
        kinds = text.attention_kinds
        # Hy4 shared layers inherit the last sparse indexer's selection.
        first_indexed = next(
            (
                i
                for i, kind in enumerate(kinds)
                if kind == "sparse"
                and (text.is_flash or text.indexer_types[i] == "full")
            ),
            len(kinds),
        )
        kv = config.dfly_target_kv_layers
        index = config.dfly_target_index_layer
        if index is None:
            index = kv
        for field, layers in (
            ("dfly_target_kv_layers", kv),
            ("dfly_target_index_layer", index),
        ):
            if not isinstance(layers, (list, tuple)) or len(layers) != n:
                raise ValueError(f"{field} needs one target layer per DFly layer")
            for layer in layers:
                if type(layer) is not int or not 0 <= layer < len(kinds):
                    raise ValueError(f"{field} has an invalid target layer: {layer!r}")
                if kinds[layer] != "sparse":
                    raise ValueError(f"{field} target layer {layer} is not sparse")
                if field == "dfly_target_index_layer" and layer < first_indexed:
                    raise ValueError(f"{field} layer {layer} has no index selection")
        mask = config.dfly_mask_token_id
        if type(mask) is not int or not 0 <= mask < text.vocab_size:
            raise ValueError(
                "dfly_mask_token_id must be an integer in the target vocabulary, "
                f"got {mask!r}"
            )
        if config.dfly_context_local_window:
            raise ValueError("DFly local-window context is not supported")
        if not config.dfly_attn_causal or config.dfly_enable_ihc:
            raise ValueError("Only the causal, single-stream DFly layout is supported")
        block = config.dfly_block_size
        if block is None:
            speculative = config.speculative_config
            if speculative is not None and not isinstance(speculative, dict):
                raise ValueError("speculative_config must be an object")
            depth = (speculative or {}).get("num_speculative_tokens", 5)
            if type(depth) is not int or depth < 1:
                raise ValueError(
                    f"num_speculative_tokens must be a positive integer, got {depth!r}"
                )
            block = depth + 1
        elif type(block) is not int or block < 2:
            raise ValueError(
                f"dfly_block_size must be an integer of at least 2, got {block!r}"
            )
        for flag in (
            "dfly_enable_hidden_correction",
            "dfly_enable_logit_correction",
            "dfly_sample_from_anchor",
            "dfly_has_own_lm_head",
            "dfly_enable_lm_head_fp32",
            "dfly_use_mtp_fuse012",
            "dfly_enable_confidence_head",
            "dfly_confidence_head_with_lc",
        ):
            value = getattr(config, flag)
            if value is None and flag in (
                "dfly_enable_hidden_correction",
                "dfly_enable_lm_head_fp32",
            ):
                continue
            if not isinstance(value, bool):
                raise ValueError(f"{flag} must be a boolean, got {value!r}")
        fusion = config.dfly_mtp_fusion
        if fusion is None:
            fusion = "fuse012" if config.dfly_use_mtp_fuse012 else "slot0"
        if fusion not in ("slot0", "fuse012"):
            raise ValueError(f"Unsupported DFly fusion: {fusion!r}")
        logit_correction = config.dfly_enable_logit_correction
        hidden_correction = config.dfly_enable_hidden_correction
        if hidden_correction is None:
            hidden_correction = not logit_correction
        if hidden_correction and logit_correction:
            raise ValueError("DFly cannot enable both hidden and logit correction")
        rank = config.dfly_logit_correction_rank
        if type(rank) is not int or rank < 1:
            raise ValueError(
                "dfly_logit_correction_rank must be a positive integer, "
                f"got {rank!r}"
            )
        slots = config.dfly_logit_correction_num_slots
        if slots is None:
            slots = 0
        # Scales index draft tokens, not hidden rows, even with anchor sampling.
        if logit_correction and (
            type(slots) is not int or (slots != 0 and slots < block - 1)
        ):
            raise ValueError(
                "dfly_logit_correction_num_slots must be 0 or an integer "
                f"covering all {block - 1} drafts, got {slots!r}"
            )
        return cls(
            layers=n,
            block_size=block,
            mask_token_id=mask,
            kv_layers=tuple(kv),
            index_layers=tuple(index),
            ffn_width=ffn_width,
            post_proj_norm=post_proj_norm,
            sample_from_anchor=config.dfly_sample_from_anchor,
            has_own_lm_head=config.dfly_has_own_lm_head,
            enable_lm_head_fp32=config.dfly_enable_lm_head_fp32,
            use_mtp_fuse012=fusion == "fuse012",
            enable_hidden_correction=hidden_correction,
            hidden_correction_intermediate_size=(
                config.dfly_hidden_correction_intermediate_size
            ),
            enable_logit_correction=logit_correction,
            logit_correction_intermediate_size=(
                config.dfly_logit_correction_intermediate_size
            ),
            logit_correction_rank=rank,
            logit_correction_num_slots=slots,
            enable_confidence_head=config.dfly_enable_confidence_head,
            confidence_head_with_lc=config.dfly_confidence_head_with_lc,
        )


class DFlyAttention(nn.Module):
    """Gated MLA with sinks over shared target KV plus the block's own keys."""

    def __init__(self, args: TextConfig, post_proj_norm: bool):
        super().__init__()
        heads = args.num_attention_heads
        nope, rope, value = (
            args.qk_nope_head_dim,
            args.qk_rope_head_dim,
            args.v_head_dim,
        )
        d = args.hidden_size
        self.num_heads = heads
        self.nope = nope
        self.rope_dim = rope
        self.v_head_dim = value
        self.rank = args.kv_lora_rank
        self.scale = (nope + rope) ** -0.5
        self.q_a_proj = nn.Linear(d, args.q_lora_rank, bias=False)
        self.q_a_layernorm = nn.RMSNorm(args.q_lora_rank, eps=args.rms_norm_eps)
        self.q_b_proj = nn.Linear(args.q_lora_rank, heads * (nope + rope), bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(d, self.rank + rope, bias=False)
        self.kv_a_layernorm = nn.RMSNorm(self.rank, eps=args.rms_norm_eps)
        self.embed_q = MultiLinear(nope, self.rank, heads)
        self.unembed_out = MultiLinear(self.rank, value, heads)
        self.linear_gate = nn.Linear(d, heads * value, bias=False)
        self.o_proj = nn.Linear(heads * value, d, bias=False)
        self.learnable_sink_param = mx.zeros((heads,), dtype=mx.float32)
        if post_proj_norm:
            self.post_proj_norm = nn.RMSNorm(d, eps=args.rms_norm_eps)
        self.rope = nn.RoPE(rope, traditional=True, base=args.rope_theta("sparse"))

    def __call__(self, x, start, history):
        """``history`` is (latent [1, 1, S, rank], k_pe [1, 1, S, rope], valid).

        ``valid`` is an [S] mask of usable history slots, or None for all.
        """
        b, width, _ = x.shape
        gate = mx.sigmoid(self.linear_gate(x)).reshape(
            b, width, self.num_heads, self.v_head_dim
        )
        qr = self.q_a_layernorm(self.q_a_proj(x))
        q = self.q_b_proj(qr).reshape(b, width, self.num_heads, -1).swapaxes(1, 2)
        q_nope, q_pe = mx.split(q, [self.nope], axis=-1)
        latent, k_pe = mx.split(self.kv_a_proj_with_mqa(x), [self.rank], axis=-1)
        latent = self.kv_a_layernorm(latent)[:, None]
        k_pe = self.rope(k_pe.reshape(b, 1, width, self.rope_dim), start)
        q_pe = self.rope(q_pe, start)
        hist_latent, hist_pe, hist_valid = history
        latent = mx.concatenate([hist_latent.astype(latent.dtype), latent], axis=2)
        k_pe = mx.concatenate([hist_pe.astype(k_pe.dtype), k_pe], axis=2)
        past = hist_latent.shape[2]
        rows = mx.arange(width)[:, None]
        cols = mx.arange(past + width)[None]
        allowed = (cols < past) | (cols - past <= rows)
        if hist_valid is not None:
            allowed = allowed & mx.concatenate(
                [hist_valid, mx.ones((width,), dtype=mx.bool_)]
            )
        scores = (q_pe * self.scale) @ k_pe.swapaxes(-1, -2)
        scores = mx.where(
            allowed, scores, mx.array(mx.finfo(scores.dtype).min, scores.dtype)
        )
        out = mx.fast.scaled_dot_product_attention(
            self.embed_q(q_nope),
            latent,
            latent,
            scale=self.scale,
            mask=scores,
            sinks=self.learnable_sink_param.astype(x.dtype),
        )
        out = self.unembed_out(out).swapaxes(1, 2) * gate
        out = self.o_proj(out.reshape(b, width, -1))
        if "post_proj_norm" in self:
            out = self.post_proj_norm(out)
        return out


class DFlyMLP(nn.Module):
    def __init__(self, hidden: int, width: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, width, bias=False)
        self.up_proj = nn.Linear(hidden, width, bias=False)
        self.down_proj = nn.Linear(width, hidden, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlyLayer(nn.Module):
    def __init__(self, args: TextConfig, cfg: DFlyConfig):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.self_attn = DFlyAttention(args, cfg.post_proj_norm)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )
        self.mlp = DFlyMLP(args.hidden_size, cfg.ffn_width)

    def __call__(self, x, start, history):
        x = x + self.self_attn(self.input_layernorm(x), start, history)
        return x + self.mlp(self.post_attention_layernorm(x))


class DFlyFusion(nn.Module):
    """Project the anchor once; apply per-channel gates to slot 0 or slots 0-2."""

    def __init__(self, args: TextConfig, use_fuse012: bool):
        super().__init__()
        d = args.hidden_size
        self.use_fuse012 = use_fuse012
        self.enorm = nn.RMSNorm(d, eps=args.rms_norm_eps)
        self.hnorm = nn.RMSNorm(d, eps=args.rms_norm_eps)
        self.eh_proj = nn.Linear(2 * d, d, bias=False)
        self.gate = mx.zeros((d,))
        if use_fuse012:
            self.gate1 = mx.zeros((d,))
            self.gate2 = mx.zeros((d,))

    def __call__(self, x, hidden):
        anchor = x[:, :1]
        fused = self.eh_proj(
            mx.concatenate([self.enorm(anchor), self.hnorm(hidden)], axis=-1)
        )
        if not self.use_fuse012:
            return mx.concatenate([anchor + self.gate * fused, x[:, 1:]], axis=1)
        width = min(3, x.shape[1])
        gates = mx.stack([self.gate, self.gate1, self.gate2])[:width]
        # The reference uses addcmul with one cast back to the activation dtype.
        delta = gates.astype(mx.float32) * fused.astype(mx.float32)
        rows = x[:, :width].astype(mx.float32) + delta
        return mx.concatenate([rows.astype(x.dtype), x[:, width:]], axis=1)


class _DFlyConditionedProjection(nn.Module):
    def __init__(self, args: TextConfig, width: int, output_size: int):
        super().__init__()
        d = args.hidden_size
        self.hidden_norm = nn.RMSNorm(d, eps=args.rms_norm_eps)
        self.embed_norm = nn.RMSNorm(d, eps=args.rms_norm_eps)
        self.gate_proj = nn.Linear(2 * d, width, bias=False)
        self.up_proj = nn.Linear(2 * d, width, bias=False)
        self.down_proj = nn.Linear(width, output_size, bias=False)

    def _residual(self, hidden, previous):
        z = mx.concatenate(
            [self.hidden_norm(hidden), self.embed_norm(previous)], axis=-1
        )
        return self.down_proj(nn.silu(self.gate_proj(z)) * self.up_proj(z))


class DFlyCorrection(_DFlyConditionedProjection):
    """Add the conditioned MLP residual in hidden space."""

    def __init__(self, args: TextConfig, width: int):
        super().__init__(args, width, args.hidden_size)

    def __call__(self, hidden, previous):
        return hidden + self._residual(hidden, previous)


class DFlyLogitCorrection(_DFlyConditionedProjection):
    """Project a slot-scaled, low-rank residual into the shared vocabulary."""

    def __init__(self, args: TextConfig, cfg: DFlyConfig):
        width = cfg.logit_correction_intermediate_size or args.hidden_size
        rank = cfg.logit_correction_rank
        super().__init__(args, width, rank)
        self.out_proj = nn.Linear(rank, args.vocab_size, bias=False)
        if cfg.logit_correction_num_slots:
            self.slot_scale = mx.ones((cfg.logit_correction_num_slots,))

    def __call__(self, hidden, previous, index):
        low_rank = self._residual(hidden, previous)
        if "slot_scale" in self:
            low_rank = low_rank * self.slot_scale[index].astype(low_rank.dtype)
        return self.out_proj(low_rank)


class DFlyConfidenceHead(nn.Module):
    """Checkpoint weights for the confidence predictor, not used to sample."""

    def __init__(self, args: TextConfig, cfg: DFlyConfig):
        super().__init__()
        width = args.hidden_size
        if cfg.enable_logit_correction and cfg.confidence_head_with_lc:
            width += cfg.logit_correction_rank
        self.proj = nn.Linear(width, 1)


class DFlyModel(nn.Module):
    def __init__(self, args: TextConfig, cfg: DFlyConfig, correction_width: int):
        super().__init__()
        self.cfg = cfg
        self.layers = [DFlyLayer(args, cfg) for _ in range(cfg.layers)]
        self.final_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.mtp_fusion = DFlyFusion(args, cfg.use_mtp_fuse012)
        if cfg.has_own_lm_head:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        if cfg.enable_hidden_correction:
            self.hidden_correction = DFlyCorrection(
                args, cfg.hidden_correction_intermediate_size or correction_width
            )
        if cfg.enable_logit_correction:
            self.logit_correction = DFlyLogitCorrection(args, cfg)
        if cfg.enable_confidence_head:
            self.confidence_head = DFlyConfidenceHead(args, cfg)

    def block_hidden(self, embed, target_hidden, bonus, start, histories, width):
        """Final-normed hidden of the block ``[bonus, MASK x (width - 1)]``.

        ``target_hidden`` is the target's [1, 1, D] post-norm hidden of the
        last committed row and ``start`` the bonus token's position.
        """
        ids = mx.concatenate(
            [
                bonus.reshape(1, 1).astype(mx.int32),
                mx.full((1, width - 1), self.cfg.mask_token_id, dtype=mx.int32),
            ],
            axis=1,
        )
        x = embed(ids)
        x = self.mtp_fusion(x, target_hidden.astype(x.dtype))
        for layer, history in zip(self.layers, histories):
            x = layer(x, start, history)
        return self.final_norm(x)

    def correct(self, embed, hidden, previous):
        """Hidden of one draft slot corrected with its previous token."""
        if not self.cfg.enable_hidden_correction:
            return hidden
        prev = embed(previous.reshape(-1, 1).astype(mx.int32))[:, 0]
        return self.hidden_correction(hidden, prev.astype(hidden.dtype))

    def correct_logits(self, embed, hidden, previous, index, logits):
        """Correct [B, V] logits for zero-based draft index using [B, D] hidden."""
        if not self.cfg.enable_logit_correction:
            return logits
        prev = embed(previous.astype(mx.int32)).astype(hidden.dtype)
        return logits + self.logit_correction(hidden, prev, index).astype(logits.dtype)
