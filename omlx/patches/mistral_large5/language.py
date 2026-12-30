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
from mlx_vlm.speculative.cache_state import _trim_append_caches

from .. import qwen35_verify_qmm
from ..mlx_lm_mtp import prompt_priming
from ..moe_verify_gather import ExpertReads
from ..qwen35_verify_sdpa_split import ChainKVCache
from . import kv_affine8
from .config import MistralLarge5LayerSpec, TextConfig
from .gdp import MistralGDPAttention, gdp_recurrence
from .kernels import (
    DRAFT_SCAN_BLOCK,
    affine_decode_head,
    affine_q4_decode_head,
    decode_exact_linear,
    draft_candidate_head,
    draft_scan_rows,
    wide_read2_rms_norm,
)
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
        expert_reads: ExpertReads | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        if (
            self.is_linear_attention
            and not self.training
            and mask is None
            and isinstance(cache, ArraysCache)
            and cache.lengths is None
            and cache[0] is not None
            and cache[1] is not None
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
        return self._forward(
            streams, mask, cache, shared_topk_idx, gdn_sink, expert_reads
        )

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
        return y

    def _prepare_ffn(
        self, streams, mask, cache, shared_topk_idx, gdn_sink, expert_reads=None
    ):
        shortcut_in = None
        routes = None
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
            switch = self.mlp.switch_mlp
            if (
                expert_reads is not None
                and switch.offloaded
                and switch.can_overlap(streams.shape, self.mlp.top_k)
            ):
                routes = switch.prepare_routes(
                    *self.mlp._route(shortcut_in), expert_reads
                )
            elif expert_reads is not None:
                expert_reads.settle()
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

        ffn_in = None
        if self.mlp is not None:
            assert self.ffn_wide_residual is not None
            assert self.post_attention_layernorm is not None
            ffn_in = self.ffn_wide_residual.read_normed(
                streams, self.post_attention_layernorm
            )
        return streams, next_topk, ffn_in, shortcut_in, routes

    def _forward(
        self, streams, mask, cache, shared_topk_idx, gdn_sink, expert_reads=None
    ):
        if isinstance(self.mlp, MistralLatentMoE):
            ane_shortcut = self.__dict__.get("_omlx_ane_shortcut_state")
            mask_ok = (
                mask is None
                if self.is_linear_attention
                else (mask is None or mask == "causal")
            )
            if (
                ane_shortcut is not None
                and not self.training
                and mask_ok
                and streams.ndim == 4
                and streams.shape[0] == 1
                and ane_shortcut.accepts(int(streams.shape[1]))
                and not self.mlp.switch_mlp.offloaded
                and not qwen35_verify_qmm.is_row_exact_armed()
            ):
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
                return ane_shortcut.forward_layer(
                    self,
                    streams,
                    mixer_in,
                    shortcut_in,
                    mask=mask,
                    cache=cache,
                    shared_topk_idx=shared_topk_idx,
                    gdn_sink=gdn_sink,
                )
        streams, next_topk, ffn_in, shortcut_in, routes = self._prepare_ffn(
            streams, mask, cache, shared_topk_idx, gdn_sink, expert_reads
        )
        if self.mlp is not None:
            if isinstance(self.mlp, MistralLatentMoE):
                assert shortcut_in is not None
                ffn_out = self.mlp(ffn_in, shortcut_in, routes)
            else:
                ffn_out = self.mlp(ffn_in)
            streams = self.ffn_wide_residual.write(streams, ffn_out)

        return streams, next_topk


_HAND_OFF_MIN_TOKENS = 256
_DECODE_HAND_OFF_LAYERS = 8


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
        expert_batch_step: int = 0,
    ) -> mx.array:
        if inputs_embeds is not None:
            h = inputs_embeds
        else:
            assert inputs is not None
            h = self.embed_tokens(inputs)

        layer_caches: list[Any] = (
            cache if cache is not None else [None] * len(self.layers)
        )
        streams = mx.broadcast_to(
            mx.expand_dims(h, axis=-2),
            (h.shape[0], h.shape[1], self.num_residual_streams, h.shape[2]),
        )
        if expert_batch_step and all(
            hasattr(layer.mlp.switch_mlp, "prefill")
            for layer in self.layers
            if layer.spec.is_moe
        ):
            return self._wide_prefill(streams, layer_caches, expert_batch_step)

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

        causal_cfg = self.__dict__.get("_omlx_ane_causal_pipeline_config")
        ane_seq = int(self.__dict__.get("_omlx_ane_prefill_sequence_length", 0) or 0)
        ane_active = bool(
            (causal_cfg is not None and causal_cfg.active)
            or (
                ane_seq > 0
                and (
                    self.__dict__.get("_omlx_ane_mlp_prefill_count", 0)
                    or self.__dict__.get("_omlx_ane_gdn_prefill_count", 0)
                )
            )
        )
        if (
            ane_active
            and not self.training
            and gdn_sink is None
            and streams.shape[0] == 1
            and not isinstance(fa_mask, mx.array)
            and ssm_mask is None
            and not qwen35_verify_qmm.is_row_exact_armed()
        ):
            if hasattr(causal_cfg, "run"):
                if causal_cfg.accepts(streams.shape[1]) and cache is not None:
                    streams = causal_cfg.run(self, streams, h, layer_caches)
                    return self.wide_residual_readout.read_normed(streams, self.norm)
                causal_cfg = None
                ane_seq = 0
            eff_seq = (
                causal_cfg.sequence_length
                if causal_cfg is not None and causal_cfg.active
                else ane_seq
            )
            if eff_seq > 0 and int(streams.shape[1]) > eff_seq:
                from .ane_prefill import run_mistral5_ane_tiled

                streams = run_mistral5_ane_tiled(
                    self,
                    streams,
                    h,
                    layer_caches,
                    sequence_length=eff_seq,
                    causal_cfg=causal_cfg,
                )
                return self.wide_residual_readout.read_normed(streams, self.norm)

        prefill = h.shape[1] > _HAND_OFF_MIN_TOKENS and cache is not None
        shared_topk: mx.array | None = None
        with ExpertReads() as expert_reads:
            for layer, layer_cache in zip(self.layers, layer_caches):
                mask = ssm_mask if layer.is_linear_attention else fa_mask
                streams, shared_topk = layer(
                    streams,
                    mask=mask,
                    cache=layer_cache,
                    shared_topk_idx=shared_topk,
                    gdn_sink=gdn_sink,
                    expert_reads=expert_reads,
                )
                if prefill and layer is not self.layers[-1]:
                    mx.async_eval(streams, layer_cache.state)
                elif (
                    cache is not None
                    and not prefill
                    and expert_reads.slots is None
                    and (layer.layer_idx + 1) % _DECODE_HAND_OFF_LAYERS == 0
                ):
                    mx.async_eval(streams)

        return self.wide_residual_readout.read_normed(streams, self.norm)

    def _wide_prefill(self, streams, caches, step):
        chunks = mx.split(streams, list(range(step, streams.shape[1], step)), axis=1)
        topk = [None] * len(chunks)
        for layer, cache in zip(self.layers, caches):
            kv = cache[0] if isinstance(cache, CacheList) else cache
            shared, routes = [], []
            for i, chunk in enumerate(chunks):
                mask = (
                    create_ssm_mask(chunk, cache)
                    if layer.is_linear_attention
                    else create_attention_mask(chunk, kv)
                )
                if not layer.spec.is_moe:
                    chunks[i], topk[i] = layer(chunk, mask, cache, topk[i])
                    continue
                chunks[i], topk[i], ffn_in, shortcut, _ = layer._prepare_ffn(
                    chunk, mask, cache, topk[i], None
                )
                shared.append(ffn_in)
                routes.append(layer.mlp._routed_inputs(shortcut))
            if routes:
                outputs = layer.mlp.switch_mlp.prefill(routes)
                chunks = [
                    layer.ffn_wide_residual.write(x, layer.mlp._combine(f, y))
                    for x, f, y in zip(chunks, shared, outputs)
                ]
        return self.wide_residual_readout.read_normed(
            mx.concatenate(chunks, axis=1), self.norm
        )


class LanguageModel(nn.Module):
    """Mistral Large 5 CausalLM with bundled sequential MTP speculative decoding."""

    _omlx_mtp_max_verify_rows = 256
    _omlx_mtp_wide_copy_rows = 256
    _omlx_mtp_wide_after_one_window = True

    def __init__(self, config: TextConfig) -> None:
        super().__init__()
        self.args = config
        self.config = config
        self.model_type = config.model_type
        self.model = MistralLarge5Model(config)
        self.unemb_logits_in_fp32 = bool(config.unemb_logits_in_fp32)
        self._omlx_mtp_decode_enabled = False
        self._omlx_mtp_chain = False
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
        self._omlx_mtp_head_hidden_normed = True
        max_depth = int((self.config.mtp_config or {}).get("depth", 3))
        self._omlx_mtp_depth = max(1, min(int(depth), max_depth))
        self._omlx_mtp_depth_fixed = bool(depth_fixed)

    def configure_kv_affine8(self, enabled: bool) -> None:
        """Cache the trunk's sparse-attention K/V as 8-bit rows (``kv_affine8``)."""
        if self.config.head_dim % kv_affine8.GROUP or (
            self.config.v_head_dim % kv_affine8.GROUP
        ):
            raise ValueError("8-bit K/V rows need head dims that are multiples of 64")
        self.config.kv_affine8 = enabled
        for layer in self.model.layers:
            if not layer.is_linear_attention:
                layer.self_attn.kv_affine8 = enabled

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
                and h.shape[0] * h.shape[1] <= 10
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
            ):
                out = affine_decode_head(
                    h.reshape(1, -1, h.shape[2]), head.weight, head.scales, head.biases
                )
                return out.reshape(*h.shape[:2], -1)
            return decode_exact_linear(head, h)
        return decode_exact_linear(self.model.embed_tokens.as_linear, h)

    def _get_mtp_draft_lm_head(
        self,
    ) -> tuple[mx.array, mx.array, mx.array] | None:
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
            weight = mx.dequantize(
                head.weight[start:end],
                head.scales[start:end],
                head.biases[start:end],
                group_size=head.group_size,
                bits=head.bits,
                mode=head.mode,
            )
            wq_c, sc_c, bi_c = mx.quantize(weight, group_size=64, bits=4, mode="affine")
            mx.eval(wq_c, sc_c, bi_c)
            w_chunks.append(wq_c)
            s_chunks.append(sc_c)
            b_chunks.append(bi_c)
        wq = mx.concatenate(w_chunks, axis=0)
        scales = mx.concatenate(s_chunks, axis=0)
        biases = mx.concatenate(b_chunks, axis=0)
        mx.eval(wq, scales, biases)
        bundle = (wq, scales, biases)
        object.__setattr__(self, "_mtp_draft_lm_head", (head, bundle))
        return bundle

    def _get_mtp_draft_scan(self, width: int) -> tuple[mx.array, mx.array] | None:
        head = self.lm_head
        cached = self.__dict__.get("_mtp_draft_scan")
        if cached is not None and cached[0] is head:
            return cached[1]
        scan = None
        if (
            type(head) is nn.QuantizedLinear
            and head.mode == "affine"
            and head.bits == 8
            and head.group_size == 64
            and head.weight.shape[0] >= 65536
            and head.weight.shape[1] == width // 4
            and head.scales.shape == (head.weight.shape[0], width // 64)
            and head.biases.shape == head.scales.shape
            and head.weight.dtype == mx.uint32
            and head.scales.dtype == head.biases.dtype == mx.bfloat16
            and "bias" not in head
            and width % 512 == 0
            and head.weight.shape[0] % DRAFT_SCAN_BLOCK == 0
        ):
            chunks = []
            for start in range(0, head.weight.shape[0], 4096):
                rows = slice(start, start + 4096)
                weight = mx.dequantize(
                    head.weight[rows],
                    head.scales[rows],
                    head.biases[rows],
                    group_size=head.group_size,
                    bits=head.bits,
                    mode=head.mode,
                )
                chunks.append(draft_scan_rows(weight))
                mx.eval(chunks[-1])
            scan = tuple(
                mx.concatenate([chunk[i] for chunk in chunks], axis=0)
                for i in range(2)
            )
            mx.eval(scan)
        object.__setattr__(self, "_mtp_draft_scan", (head, scan))
        return scan

    def _project_mtp_draft_logits(
        self, h: mx.array, candidates: bool = False
    ) -> mx.array:
        if (
            not self.training
            and h.ndim == 3
            and 1 <= h.shape[0] * h.shape[1] <= 8
            and mx.default_device() == mx.gpu
        ):
            if candidates:
                scan = self._get_mtp_draft_scan(h.shape[2])
                if scan is not None:
                    head = self.lm_head
                    x = h.astype(mx.float32).reshape(1, -1, h.shape[2])
                    return draft_candidate_head(
                        x, head.weight, head.scales, head.biases, *scan
                    ).reshape(*h.shape[:2], -1)
            draft_head = self._get_mtp_draft_lm_head()
            if draft_head is not None:
                x = h.astype(mx.float32).reshape(1, -1, 3072)
                return affine_q4_decode_head(x, *draft_head).reshape(*h.shape[:2], -1)
        return self._project_logits(h)

    def mtp_forward(
        self,
        h: mx.array,
        input_ids: mx.array,
        cache: list[Any] | None = None,
        return_hidden: bool = False,
        logits_keep: int = 0,
        candidates: bool = False,
    ) -> Any:
        """Run one sequential MTP draft step and project logits via shared lm_head.

        ``candidates`` lets a step score only the head's likeliest rows for each
        draft row and return ``-inf`` for the rest. A caller that draws the draft
        from those logits as they are asks for it; one that masks or reweights
        logits must not.
        """
        if "mtp" not in self:
            raise RuntimeError("mtp_forward called without attached MTP module")
        out_h = self.mtp(h, input_ids, self.model.embed_tokens, cache)
        logits_src = (
            out_h[:, -logits_keep:, :]
            if logits_keep and out_h.shape[1] > logits_keep
            else out_h
        )
        logits = self._project_mtp_draft_logits(logits_src, candidates)
        return (logits, out_h) if return_hidden else logits

    mtp_forward._omlx_draft_candidates = True

    def mtp_chain_caches(self, cache: list[KVCache]) -> list[ChainKVCache] | None:
        """Return tails that keep draft-chain rows out of the head cache."""
        indexer = self.mtp.layers[0].self_attn.indexer
        if indexer is None or cache[0].offset < indexer.index_topk:
            return None
        return [ChainKVCache(c) for c in cache]

    def rollback_speculative_cache(
        self,
        caches: list[Any],
        gdn_states: list[Any] | None,
        accepted: Any,
        block_size: int,
    ) -> int:
        """Rewind KV caches and replay GDP recurrent states to the accepted prefix."""
        accepted = (
            [int(a) for a in accepted]
            if isinstance(accepted, (list, tuple))
            else [int(accepted)]
        )
        block_size = int(block_size)
        keeps = [a + 1 for a in accepted]
        if min(keeps) >= block_size:
            return max(accepted)

        n_recurrent = sum(1 for c in caches if c is not None and _is_recurrent_cache(c))
        if n_recurrent and len(gdn_states or ()) < n_recurrent:
            raise RuntimeError(
                f"mistral_large5 rollback: {len(gdn_states or ())} captured GDP "
                f"states for {n_recurrent} recurrent layers"
            )

        uniform = len(set(keeps)) == 1
        ends = mx.array(keeps, dtype=mx.int32)
        kv_leaves: list[Any] = []
        gdn_idx = 0
        for cache in caches:
            if cache is None:
                continue
            if not _is_recurrent_cache(cache):
                subs = getattr(cache, "caches", None)
                if subs is None:
                    kv_leaves.append(cache)
                else:
                    kv_leaves.extend(c for c in subs if c is not None)
                continue
            assert gdn_states is not None
            entry = gdn_states[gdn_idx]
            gdn_idx += 1
            if entry and entry[0] == "snapshot":
                _, state_hist, conv_input, kernel_size = entry
                if uniform:
                    cache[1] = state_hist[:, keeps[0] - 1]
                else:
                    cache[1] = state_hist[mx.arange(len(keeps)), ends - 1]
            else:
                q, k, v, g, beta, init_state, conv_input, kernel_size, mask = entry
                n = max(keeps)
                if mask is not None:
                    mask = mask[:, :n]
                if not uniform:
                    steps = mx.arange(n, dtype=mx.int32)[None, :] < ends[:, None]
                    mask = steps if mask is None else steps & mask.astype(mx.bool_)
                _, state = gdp_recurrence(
                    q[:, :n],
                    k[:, :n],
                    v[:, :n],
                    g[:, :n],
                    beta[:, :n],
                    state=init_state,
                    mask=mask,
                )
                cache[1] = state
            if uniform:
                cache[0] = conv_input[:, keeps[0] : keeps[0] + kernel_size - 1]
            else:
                window = ends[:, None] + mx.arange(kernel_size - 1, dtype=mx.int32)
                cache[0] = mx.take_along_axis(conv_input, window[:, :, None], axis=1)
            cache.advance(ends - block_size)

        _trim_append_caches(kv_leaves, keeps, block_size)
        return max(accepted)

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
            inputs,
            cache=cache,
            inputs_embeds=inputs_embeds,
            gdn_sink=gdn_sink,
            expert_batch_step=kwargs.get("expert_batch_step", 0),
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
