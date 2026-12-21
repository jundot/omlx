# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5 (NemoChonk) language decoder model with sequential MTP support."""

import logging
import weakref
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_vlm.models.base import LanguageModelOutput

from .. import qwen35_verify_qmm
from ..mlx_lm_mtp import prompt_priming
from .config import MistralLarge5LayerSpec, TextConfig
from .gdp import MistralGDPAttention, gdp_recurrence
from .kernels import affine_decode_head, affine_q4_decode_head, wide_read2_rms_norm
from .moe import (
    ClampedReLU2FeedForward,
    MistralLatentMoE,
    WideResidualConnection,
    WideResidualReadout,
)
from .mtp import MistralLarge5MTP
from .sparse_mqa import MistralSparseMQAAttention

logger = logging.getLogger(__name__)


def _is_recurrent_cache(cache: Any) -> bool:
    return isinstance(cache, ArraysCache)


class MistralLarge5DecoderLayer(nn.Module):
    """One wide-residual hybrid block: GDP or SparseMQA mixer + optional FFN/MoE."""

    def __init__(self, config: TextConfig, spec: MistralLarge5LayerSpec) -> None:
        super().__init__()
        self.spec = spec
        self.layer_idx = spec.layer_idx
        self.is_linear_attention = spec.is_linear_attention
        self.has_indexer = spec.has_indexer

        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_wide_residual = WideResidualConnection(
            config.num_residual_streams, config.wide_residual_max_forget
        )

        if spec.is_linear_attention:
            self.self_attn: nn.Module = MistralGDPAttention(config)
        else:
            self.self_attn = MistralSparseMQAAttention(
                config, has_indexer=spec.has_indexer
            )

        self.post_attention_layernorm: nn.RMSNorm | None = None
        self.ffn_wide_residual: WideResidualConnection | None = None
        self.mlp: nn.Module | None = None

        if spec.has_ffn:
            self.post_attention_layernorm = nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.ffn_wide_residual = WideResidualConnection(
                config.num_residual_streams, config.wide_residual_max_forget
            )
            if spec.is_moe:
                self.mlp = MistralLatentMoE(
                    config, has_shortcut=True, uses_wide_residual=True
                )
            else:
                self.mlp = ClampedReLU2FeedForward(
                    config.hidden_size,
                    config.intermediate_size,
                    config.activation_tanh_clamp_scale,
                )

    def __call__(
        self,
        streams: mx.array,
        mask: Any | None = None,
        cache: Any | None = None,
        shared_topk_idx: mx.array | None = None,
        gdn_sink: list[Any] | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        if (
            self.is_linear_attention
            and not self.training
            and mask is None
            and isinstance(cache, ArraysCache)
            and cache.lengths is None
            and cache[0] is not None
            and cache[1] is not None
            and streams.shape[0] >= 1
            and 1 <= streams.shape[1] <= 16
            and streams.shape[0] * streams.shape[1] <= 16
            and (gdn_sink is not None or streams.shape[1] == 1)
            and streams.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
            # A compiled layer cannot read routes back to the host to fill slots.
            and not (self.spec.is_moe and self.mlp.switch_mlp.offloaded)
            and not qwen35_verify_qmm.is_row_exact_armed()
        ):
            output = self._verify_gdp(streams, cache, gdn_sink)
            return output, shared_topk_idx
        return self._forward(streams, mask, cache, shared_topk_idx, gdn_sink)

    def _verify_gdp(
        self, streams: mx.array, cache: ArraysCache, sink: list | None
    ) -> mx.array:
        armed = qwen35_verify_qmm._is_armed()
        capture = sink is not None
        key = (
            f"_gdp_block_{int(armed)}_{int(capture)}"
            f"_{streams.shape[0]}_{streams.shape[1]}"
        )
        block = getattr(self, key, None)
        if block is None:
            layer = weakref.ref(self)

            def forward(x, conv, state):
                local = ArraysCache(size=2)
                local[0], local[1] = conv, state
                captured = [] if capture else None
                y, _ = layer()._forward(x, None, local, None, captured)
                if capture:
                    return y, local[0], local[1], captured[0]
                return y, local[0], local[1]

            object.__setattr__(self, key, mx.compile(forward, inputs=self.children()))
            y, _ = self._forward(streams, None, cache, None, sink)
        else:
            if capture:
                y, conv, state, rollback = block(streams, cache[0], cache[1])
                sink.append(rollback)
            else:
                y, conv, state = block(streams, cache[0], cache[1])
            cache[0], cache[1] = conv, state
            cache.advance(streams.shape[1])
        if armed and self.layer_idx == 8:
            mx.async_eval(y)
        return y

    def _forward(self, streams, mask, cache, shared_topk_idx, gdn_sink):
        shortcut_in = None
        if isinstance(self.mlp, MistralLatentMoE):
            assert self.mlp.shortcut_wide_residual is not None
            assert self.mlp.shortcut_norm is not None
            mixer_in, shortcut_in = wide_read2_rms_norm(
                streams,
                self.attention_wide_residual.read_logit,
                self.input_layernorm.weight,
                self.mlp.shortcut_wide_residual.read_logit,
                self.mlp.shortcut_norm.weight,
                self.input_layernorm.eps,
            )
        else:
            mixer_in = self.attention_wide_residual.read_normed(
                streams, self.input_layernorm
            )

        if self.is_linear_attention:
            mixer_out = self.self_attn(
                mixer_in, mask=mask, cache=cache, gdn_sink=gdn_sink
            )
            next_topk = shared_topk_idx
        else:
            mixer_out, next_topk = self.self_attn(
                mixer_in, mask=mask, cache=cache, shared_topk_idx=shared_topk_idx
            )

        streams = self.attention_wide_residual.write(streams, mixer_out)

        if self.mlp is not None:
            assert self.ffn_wide_residual is not None
            assert self.post_attention_layernorm is not None
            ffn_in = self.ffn_wide_residual.read_normed(
                streams, self.post_attention_layernorm
            )
            if isinstance(self.mlp, MistralLatentMoE):
                assert shortcut_in is not None
                ffn_out = self.mlp(ffn_in, shortcut_in)
            else:
                ffn_out = self.mlp(ffn_in)
            streams = self.ffn_wide_residual.write(streams, ffn_out)

        return streams, next_topk


class MistralLarge5Model(nn.Module):
    """Mistral Large 5 trunk with 3-stream wide residuals and hybrid GDP/DSA blocks."""

    def __init__(self, config: TextConfig) -> None:
        super().__init__()
        self.config = config
        self.specs = config.layer_specs()
        self.num_residual_streams = config.num_residual_streams

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            MistralLarge5DecoderLayer(config, spec) for spec in self.specs
        ]
        self.wide_residual_readout = WideResidualReadout(config.num_residual_streams)
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.fa_idx = next(
            (i for i, spec in enumerate(self.specs) if not spec.is_linear_attention),
            None,
        )
        self.ssm_idx = next(
            (i for i, spec in enumerate(self.specs) if spec.is_linear_attention),
            None,
        )

    def __call__(
        self,
        inputs: mx.array | None,
        cache: list[Any] | None = None,
        inputs_embeds: mx.array | None = None,
        gdn_sink: list[Any] | None = None,
    ) -> mx.array:
        if inputs_embeds is not None:
            h = inputs_embeds
        else:
            assert inputs is not None
            h = self.embed_tokens(inputs)

        layer_caches: list[Any] = (
            cache if cache is not None else [None] * len(self.layers)
        )

        fa_mask: Any | None = None
        if self.fa_idx is not None:
            fa_cache = layer_caches[self.fa_idx]
            fa_kv = fa_cache[0] if isinstance(fa_cache, CacheList) else fa_cache
            fa_mask = create_attention_mask(h, fa_kv)

        ssm_mask = (
            create_ssm_mask(h, layer_caches[self.ssm_idx])
            if self.ssm_idx is not None
            else None
        )

        streams = mx.broadcast_to(
            mx.expand_dims(h, axis=-2),
            (h.shape[0], h.shape[1], self.num_residual_streams, h.shape[2]),
        )

        shared_topk: mx.array | None = None
        for layer, layer_cache in zip(self.layers, layer_caches):
            mask = ssm_mask if layer.is_linear_attention else fa_mask
            streams, shared_topk = layer(
                streams,
                mask=mask,
                cache=layer_cache,
                shared_topk_idx=shared_topk,
                gdn_sink=gdn_sink,
            )

        return self.wide_residual_readout.read_normed(streams, self.norm)


class LanguageModel(nn.Module):
    """Mistral Large 5 CausalLM with bundled sequential MTP speculative decoding."""

    def __init__(self, config: TextConfig) -> None:
        super().__init__()
        self.args = config
        self.config = config
        self.model_type = config.model_type
        self.model = MistralLarge5Model(config)
        self.unemb_logits_in_fp32 = bool(config.unemb_logits_in_fp32)
        self._omlx_mtp_decode_enabled = False
        self._omlx_mtp_chain = False
        self._omlx_mtp_multi_request = False
        self._omlx_mtp_batch_rollback = False
        self._omlx_mtp_max_batch = 2
        self._omlx_mtp_depth = 3
        self._omlx_mtp_depth_fixed = False
        if not config.tie_word_embeddings:
            self.lm_head: nn.Linear | None = nn.Linear(
                config.hidden_size, config.vocab_size, bias=False
            )
        else:
            self.lm_head = None

    @property
    def layers(self) -> list[MistralLarge5DecoderLayer]:
        return self.model.layers

    def attach_mtp(self) -> None:
        """Instantiate the bundled sequential MTP module when weights are available."""
        if self.config.mtp_config and "mtp" not in self:
            self.mtp = MistralLarge5MTP(self.config, self.config.mtp_config)

    def configure_mtp(
        self, enabled: bool, depth: int = 3, *, depth_fixed: bool = False
    ) -> None:
        """Configure oMLX's Lightning MTP flags when the bundled head is attached."""
        has_head = "mtp" in self
        active = bool(enabled and has_head)
        self._omlx_mtp_decode_enabled = active
        self._omlx_mtp_chain = active
        self._omlx_mtp_multi_request = active
        self._omlx_mtp_batch_rollback = active
        self._omlx_mtp_max_batch = 2
        self._omlx_mtp_head_hidden_normed = True
        max_depth = int((self.config.mtp_config or {}).get("depth", 3))
        self._omlx_mtp_depth = max(1, min(int(depth), max_depth))
        self._omlx_mtp_depth_fixed = bool(depth_fixed)

    def get_mtp_module(self) -> MistralLarge5MTP | None:
        if self._omlx_mtp_decode_enabled and "mtp" in self:
            return self.mtp
        return None

    def make_cache(self) -> list[Any]:
        caches: list[Any] = []
        for layer in self.model.layers:
            if layer.is_linear_attention:
                caches.append(ArraysCache(size=2))
            elif layer.has_indexer:
                caches.append(CacheList(KVCache(), KVCache()))
            else:
                caches.append(KVCache())
        return caches

    def make_mtp_cache(self) -> list[Any]:
        if "mtp" not in self:
            return []
        return self.mtp.make_cache()

    def _project_logits(self, h: mx.array) -> mx.array:
        if self.unemb_logits_in_fp32:
            h = h.astype(mx.float32)
        if self.lm_head is not None:
            head = self.lm_head
            if (
                not self.training
                and h.dtype == mx.float32
                and h.ndim == 3
                and 1 <= h.shape[0] * h.shape[1] <= 10
                and h.shape[2] % 512 == 0
                and type(head) is nn.QuantizedLinear
                and head.mode == "affine"
                and head.bits == 8
                and head.group_size == 64
                and head.weight.shape[0] % 8 == 0
                and head.weight.shape[1] == h.shape[2] // 4
                and head.scales.shape == (head.weight.shape[0], h.shape[2] // 64)
                and head.biases.shape == head.scales.shape
                and head.weight.dtype == mx.uint32
                and head.scales.dtype == head.biases.dtype == mx.bfloat16
                and "bias" not in head
                and mx.default_device() == mx.gpu
                and not qwen35_verify_qmm.is_row_exact_armed()
            ):
                rows = h.shape[0] * h.shape[1]
                if h.shape[0] > 1:
                    out = affine_decode_head(
                        h.reshape(1, rows, h.shape[2]),
                        head.weight,
                        head.scales,
                        head.biases,
                    )
                    return out.reshape(h.shape[0], h.shape[1], head.weight.shape[0])
                return affine_decode_head(h, head.weight, head.scales, head.biases)
            return head(h)
        return self.model.embed_tokens.as_linear(h)

    def _get_mtp_draft_lm_head(
        self,
    ) -> tuple[mx.array, mx.array, mx.array] | None:
        """Lazily build and cache a 4-bit affine shadow lm_head for MTP draft steps."""
        head = self.lm_head
        cached = self.__dict__.get("_mtp_draft_lm_head")
        if cached is not None and cached[0] is head:
            return cached[1]
        if not (
            head is not None
            and type(head) is nn.QuantizedLinear
            and head.mode == "affine"
            and head.bits >= 6
            and head.group_size == 64
            and head.weight.shape[0] >= 65536
            and head.weight.shape[0] % 8 == 0
            and head.weight.shape[1] * 32 == 3072 * head.bits
            and head.scales.shape == (head.weight.shape[0], 48)
            and head.biases.shape == head.scales.shape
            and head.weight.dtype == mx.uint32
            and head.scales.dtype == head.biases.dtype == mx.bfloat16
            and "bias" not in head
            and mx.default_device() == mx.gpu
        ):
            object.__setattr__(self, "_mtp_draft_lm_head", (head, None))
            return None

        vocab = head.weight.shape[0]
        chunk_rows = 32768
        w_chunks: list[mx.array] = []
        s_chunks: list[mx.array] = []
        b_chunks: list[mx.array] = []
        for start in range(0, vocab, chunk_rows):
            end = min(start + chunk_rows, vocab)
            w_bf16 = mx.dequantize(
                head.weight[start:end],
                head.scales[start:end],
                head.biases[start:end],
                group_size=head.group_size,
                bits=head.bits,
                mode=head.mode,
            ).astype(mx.bfloat16)
            wq_c, sc_c, bi_c = mx.quantize(
                w_bf16, group_size=64, bits=4, mode="affine"
            )
            sc_c = sc_c.astype(mx.bfloat16)
            bi_c = bi_c.astype(mx.bfloat16)
            mx.eval(wq_c, sc_c, bi_c)
            w_chunks.append(wq_c)
            s_chunks.append(sc_c)
            b_chunks.append(bi_c)
        wq = mx.contiguous(mx.concatenate(w_chunks, axis=0))
        scales = mx.contiguous(mx.concatenate(s_chunks, axis=0))
        biases = mx.contiguous(mx.concatenate(b_chunks, axis=0))
        mx.eval(wq, scales, biases)
        bundle = (wq, scales, biases)
        object.__setattr__(self, "_mtp_draft_lm_head", (head, bundle))
        return bundle

    def _project_mtp_draft_logits(self, h: mx.array) -> mx.array:
        """Project MTP draft logits via the lossless Q4 shadow head when eligible."""
        if (
            not self.training
            and h.ndim == 3
            and 1 <= h.shape[0] * h.shape[1] <= 8
            and h.shape[2] == 3072
            and mx.default_device() == mx.gpu
            and not qwen35_verify_qmm.is_row_exact_armed()
        ):
            draft_head = self._get_mtp_draft_lm_head()
            if draft_head is not None:
                wq, scales, biases = draft_head
                h_f32 = h.astype(mx.float32)
                rows = h.shape[0] * h.shape[1]
                if h.shape[0] > 1:
                    out = affine_q4_decode_head(
                        h_f32.reshape(1, rows, 3072), wq, scales, biases
                    )
                    return out.reshape(h.shape[0], h.shape[1], wq.shape[0])
                return affine_q4_decode_head(h_f32, wq, scales, biases)
        return self._project_logits(h)

    def mtp_forward(
        self,
        h: mx.array,
        input_ids: mx.array,
        cache: list[Any] | None = None,
        return_hidden: bool = False,
        logits_keep: int = 0,
    ) -> Any:
        """Run one sequential MTP draft step and project logits via shared lm_head."""
        if "mtp" not in self:
            raise RuntimeError("mtp_forward called without attached MTP module")
        inputs_embeds = self.model.embed_tokens(input_ids)
        out_h = self.mtp(inputs_embeds, h, cache=cache)
        logits_src = (
            out_h[:, -logits_keep:, :]
            if logits_keep and out_h.shape[1] > logits_keep
            else out_h
        )
        logits = self._project_mtp_draft_logits(logits_src)
        return (logits, out_h) if return_hidden else logits

    def rollback_speculative_cache(
        self,
        caches: list[Any],
        gdn_states: list[Any] | None,
        accepted: Any,
        block_size: int,
    ) -> int:
        """Rewind KV caches and replay/select GDP recurrent states to accepted prefix(es)."""
        block_size = int(block_size)
        if isinstance(accepted, mx.array):
            accepted_list = [int(v) for v in accepted.reshape(-1).tolist()]
        elif isinstance(accepted, (list, tuple)):
            accepted_list = [int(v) for v in accepted]
        else:
            accepted_list = [int(accepted)]

        if not accepted_list:
            return 0
        n_keep_list = [a + 1 for a in accepted_list]
        if all(nk >= block_size for nk in n_keep_list):
            return max(accepted_list)

        n_recurrent = sum(1 for c in caches if c is not None and _is_recurrent_cache(c))
        if n_recurrent and len(gdn_states or ()) < n_recurrent:
            raise RuntimeError(
                f"mistral_large5 rollback: {len(gdn_states or ())} captured GDP "
                f"states for {n_recurrent} recurrent layers"
            )

        uniform = len(set(n_keep_list)) == 1
        kv_leaves: list[Any] = []
        gdn_idx = 0
        for cache in caches:
            if cache is None:
                continue
            if _is_recurrent_cache(cache):
                assert gdn_states is not None
                entry = gdn_states[gdn_idx]
                gdn_idx += 1
                if entry and entry[0] == "snapshot":
                    _, state_hist, conv_input, kernel_size = entry
                    batch = int(state_hist.shape[0])
                    row_keeps = (
                        n_keep_list * batch
                        if len(n_keep_list) == 1 and batch > 1
                        else n_keep_list
                    )
                    if len(set(row_keeps)) == 1:
                        nk = row_keeps[0]
                        trim = block_size - nk
                        cache[0] = conv_input[:, nk : nk + kernel_size - 1]
                        cache[1] = state_hist[:, nk - 1]
                        if trim > 0:
                            cache.advance(-trim)
                    else:
                        row_idx = mx.arange(batch, dtype=mx.int32)
                        state_idx = mx.array(
                            [nk - 1 for nk in row_keeps], dtype=mx.int32
                        )
                        cache[1] = state_hist[row_idx, state_idx]
                        conv_pos = (
                            mx.array(row_keeps, dtype=mx.int32)[:, None]
                            + mx.arange(kernel_size - 1, dtype=mx.int32)[None, :]
                        )
                        cache[0] = mx.take_along_axis(
                            conv_input, conv_pos[:, :, None], axis=1
                        )
                        trims = mx.array(
                            [block_size - nk for nk in row_keeps], dtype=mx.int32
                        )
                        if cache.lengths is not None:
                            cache.lengths = cache.lengths + trims.astype(
                                cache.lengths.dtype
                            )
                        if getattr(cache, "left_padding", None) is not None:
                            cache.left_padding = cache.left_padding + trims.astype(
                                cache.left_padding.dtype
                            )
                else:
                    (
                        q,
                        k,
                        v,
                        g,
                        beta,
                        init_state,
                        conv_input,
                        kernel_size,
                        mask,
                    ) = entry
                    batch = int(q.shape[0])
                    row_keeps = (
                        n_keep_list * batch
                        if len(n_keep_list) == 1 and batch > 1
                        else n_keep_list
                    )
                    if len(set(row_keeps)) == 1:
                        nk = row_keeps[0]
                        trim = block_size - nk
                        _, state_n = gdp_recurrence(
                            q[:, :nk],
                            k[:, :nk],
                            v[:, :nk],
                            g[:, :nk],
                            beta[:, :nk],
                            state=init_state,
                            mask=mask[:, :nk] if mask is not None else None,
                        )
                        cache[0] = conv_input[:, nk : nk + kernel_size - 1]
                        cache[1] = state_n
                        if trim > 0:
                            cache.advance(-trim)
                    else:
                        max_keep = max(row_keeps)
                        ends = mx.array(row_keeps, dtype=mx.int32)
                        step_mask = (
                            mx.arange(max_keep, dtype=mx.int32)[None, :]
                            < ends[:, None]
                        )
                        combined_mask = (
                            step_mask
                            if mask is None
                            else step_mask & mask[:, :max_keep].astype(mx.bool_)
                        )
                        _, state_n = gdp_recurrence(
                            q[:, :max_keep],
                            k[:, :max_keep],
                            v[:, :max_keep],
                            g[:, :max_keep],
                            beta[:, :max_keep],
                            state=init_state,
                            mask=combined_mask,
                        )
                        conv_pos = (
                            ends[:, None]
                            + mx.arange(kernel_size - 1, dtype=mx.int32)[None, :]
                        )
                        cache[0] = mx.take_along_axis(
                            conv_input, conv_pos[:, :, None], axis=1
                        )
                        cache[1] = state_n
                        trims = mx.array(
                            [block_size - nk for nk in row_keeps], dtype=mx.int32
                        )
                        if cache.lengths is not None:
                            cache.lengths = cache.lengths + trims.astype(
                                cache.lengths.dtype
                            )
                        if getattr(cache, "left_padding", None) is not None:
                            cache.left_padding = cache.left_padding + trims.astype(
                                cache.left_padding.dtype
                            )
            else:
                subs = getattr(cache, "caches", None)
                if subs is not None:
                    kv_leaves.extend(c for c in subs if c is not None)
                else:
                    kv_leaves.append(cache)

        active_kv = [c for c in kv_leaves if not getattr(c, "is_speculating", False)]
        if active_kv:
            if uniform:
                trim = block_size - n_keep_list[0]
                if trim > 0:
                    for leaf in active_kv:
                        leaf.trim(trim)
            else:
                try:
                    from mlx_vlm.speculative import cache_state as vlm_cache_state

                    vlm_cache_state._trim_append_caches(
                        active_kv, n_keep_list, block_size
                    )
                except ImportError:
                    max_keep = max(n_keep_list)
                    uniform_trim = block_size - max_keep
                    extra = [max_keep - nk for nk in n_keep_list]
                    for leaf in active_kv:
                        if uniform_trim > 0:
                            leaf.trim(uniform_trim)
                        if any(extra):
                            leaf.prepare(right_padding=extra)
                            leaf.finalize()

        return max(accepted_list)

    def __call__(
        self,
        inputs: mx.array | None,
        cache: list[Any] | None = None,
        inputs_embeds: mx.array | None = None,
        skip_logits: bool = False,
        return_hidden: bool = False,
        **kwargs: Any,
    ) -> LanguageModelOutput:
        n_confirmed = kwargs.pop("n_confirmed", 0)
        gdn_sink: list[Any] | None = [] if return_hidden else None
        out = self.model(
            inputs, cache=cache, inputs_embeds=inputs_embeds, gdn_sink=gdn_sink
        )
        if (
            not return_hidden
            and not n_confirmed
            and inputs is not None
            and inputs_embeds is None
            and self._omlx_mtp_decode_enabled
            and "mtp" in self
        ):
            try:
                prompt_priming.maybe_capture(self, inputs, out, cache)
            except Exception:
                logger.debug("MTP prompt-priming capture failed", exc_info=True)
        logits = out[:, -1:, :1] if skip_logits else self._project_logits(out)
        if return_hidden:
            return LanguageModelOutput(
                logits=logits, hidden_states=out, gdn_states=gdn_sink
            )
        return LanguageModelOutput(logits=logits)
