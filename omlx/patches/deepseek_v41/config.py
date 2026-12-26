# SPDX-License-Identifier: MIT
"""DeepSeek V4.1 configuration; field defaults follow the official reference."""

from dataclasses import dataclass, fields, replace
from typing import Any, Literal


@dataclass(frozen=True)
class TensorSplit:
    """An uneven tensor-parallel split, as each rank's share in whole units.

    ``attention`` counts output groups (each holds ``n_heads / o_groups``
    heads) and ``experts`` counts equal blocks of every routed and shared
    expert's neurons. The planner picks the block width, so ``experts`` totals
    ``moe_inter_dim / width``. Both are listed in rank order.
    """

    attention: tuple[int, ...]
    experts: tuple[int, ...]

    @classmethod
    def from_dict(cls, payload: Any) -> "TensorSplit | None":
        if not payload:
            return None
        try:
            attention = tuple(int(part) for part in payload["attention"])
            experts = tuple(int(part) for part in payload["experts"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid DeepSeek V4.1 tensor split") from exc
        return cls(attention, experts)

    def validate(self, config: "ModelConfig", size: int) -> None:
        if len(self.attention) != size or len(self.experts) != size:
            raise ValueError(f"DeepSeek V4.1 tensor split must list {size} ranks")
        if min(self.attention + self.experts) < 1:
            raise ValueError("every DeepSeek V4.1 tensor-parallel rank needs a share")
        if config.n_heads % config.o_groups or sum(self.attention) != config.o_groups:
            raise ValueError(
                f"DeepSeek V4.1 attention split must total {config.o_groups} "
                "output groups"
            )
        if config.moe_inter_dim % sum(self.experts):
            raise ValueError(
                f"DeepSeek V4.1 expert split of {sum(self.experts)} blocks does "
                f"not divide {config.moe_inter_dim} neurons"
            )

    def bounds(self, kind: str, rank: int, length: int) -> tuple[int, int]:
        """``rank``'s [start, end) of an axis of ``length`` split by ``kind``."""

        parts = self.experts if kind == "experts" else self.attention
        total = sum(parts)
        if length % total:
            raise ValueError(f"axis of {length} cannot be split in {total} parts")
        step = length // total
        start = sum(parts[:rank]) * step
        return start, start + parts[rank] * step


@dataclass
class ModelConfig:
    """Field names are exactly the config JSON keys. The defaults are a small model that
    `python model.py` can run, not the released shapes -- though the scale-independent
    values (norm_eps, score_func, hc_*, engram_*) do match it."""

    # runtime limits rather than model shape: they size the KV caches
    max_batch_size: int = 4
    max_seq_len: int = 4096
    temperature: float = 1
    dtype: Literal["bf16", "fp8"] = "fp8"
    expert_dtype: Literal["fp4"] | None = "fp4"
    vocab_size: int = 129280
    dim: int = 1024
    moe_inter_dim: int = 1024
    n_layers: int = 5
    n_mtp_layers: int = (
        1  # extra draft layers appended after the backbone, indices n_layers..
    )
    n_heads: int = 16
    # moe
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    n_activated_experts: int = 2
    score_func: Literal["softmax", "sigmoid", "sqrtsoftplus"] = "sqrtsoftplus"
    gate_temp: float = 1.0
    norm_topk_prob: bool = True
    route_scale: float = 1.0
    swiglu_limit: float = 0.0
    # attention: latent q/kv projections, plus a LoRA-factorised output projection over o_groups
    q_lora_rank: int = 256
    head_dim: int = 128
    rope_head_dim: int = 32
    norm_eps: float = 1e-20
    o_groups: int = 8
    o_lora_rank: int = 256
    # sparse attention: every layer attends over a sliding window, and may add compressed KV on top
    window_size: int = 128
    # one entry per layer, MTP layers included: 0 = sliding window only, r = KV compressed r-to-1
    compress_ratios: tuple[int, ...] = (0, 2, 2, 1, 1, 0)
    # layers sharing a ratio also share one compressed KV and one indexer, produced by the first
    kv_source_layers: tuple[int, ...] = (1, 3)
    index_source_layers: tuple[int, ...] = (1, 3)
    # rope, with YaRN extrapolation when original_seq_len > 0. Compressed KV rotates at its own
    # theta because one latent stands for compress_ratio tokens, so its positions are further apart.
    compress_rope_theta: float = 40000.0
    original_seq_len: int = 0
    rope_theta: float = 10000.0
    rope_factor: float = 40
    beta_fast: int = 32
    beta_slow: int = 1
    # the indexer: a small extra attention that scores compressed positions, so each query can keep
    # just `index_topk` of them. Names match DeepSeek-V3.2-Exp, where this mechanism first appeared.
    index_n_heads: int = 16
    index_head_dim: int = 64
    index_topk: int = 64
    # candidate pre-filtering: candidate_source_layer < 0 turns it off and the other two are unused
    candidate_source_layer: int = -1
    candidate_topk_blocks: int = 0
    candidate_block_size: int = 0
    # hyper-connections: the residual stream is carried as hc_mult parallel copies
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    # engram: n-gram hash lookups added into the residual stream at a few layers
    engram_layer_ids: tuple[int, ...] = ()
    engram_num_embeddings: tuple[
        int, ...
    ] = ()  # unpadded table rows; each rank allocates ceil(rows / world_size)
    engram_max_ngram_size: int = 1
    engram_vocab_size: int = (
        0  # bucket size each (n-gram size, head) starts searching primes from
    )
    engram_n_heads: int = 0
    engram_head_dim: int = 0
    engram_pad_id: int = (
        2  # token that fills n-gram slots with no history; matches training
    )
    # size of the compressed tokenizer vocab; every hash multiplier is derived from it
    engram_compressed_vocab_size: int = 0
    # vision (VL); vision_n_layers == 0 disables the vision path
    vision_n_layers: int = 0
    vision_dim: int = 1024
    vision_n_heads: int = 16
    vision_inter_dim: int = 2816
    vision_patch_size: int = 14
    vision_rope_theta: float = 10000.0
    vision_downsample_ratio: int = 3
    vision_max_n_token: int = 1024
    vision_min_pixels: int = 544 * 544
    vision_max_wh_ratio: int | None = None
    # raw id of <｜deepseek_image｜>; every position of an image span carries this id in input_ids
    image_token_id: int = 129264
    # Draft weights and standalone forward are separate from server verification.
    preserve_mtp: bool = False
    ced_prefill: bool = False
    bos_sink_guard: bool = False
    # Prefill chunks of at least a8_prefill_min_tokens tokens with INT8
    # activations on GPUs with INT8 tensor units.
    a8_prefill: bool = False
    a8_prefill_min_tokens: int = 128
    dspark_block_size: int = 0
    dspark_noise_token_id: int = 0
    dspark_target_layer_ids: tuple[int, ...] = ()
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 0
    dspark_n_activated_experts: int = 0

    @property
    def vision_enabled(self) -> bool:
        return self.vision_n_layers > 0

    def get_moe_config(self, layer_id: int) -> tuple[int, int]:
        """Return the routed/activated expert counts for a given layer."""
        if layer_id < self.n_layers:
            return self.n_routed_experts, self.n_activated_experts
        return (
            self.dspark_n_routed_experts or self.n_routed_experts,
            self.dspark_n_activated_experts or self.n_activated_experts,
        )

    model_type: str = "deepseek_v41"

    @classmethod
    def from_dict(cls, config):
        text = config.get("text_config") or config
        aliases = {
            "hidden_size": "dim",
            "moe_intermediate_size": "moe_inter_dim",
            "num_hidden_layers": "n_layers",
            "num_attention_heads": "n_heads",
            "num_experts_per_tok": "n_activated_experts",
            "scoring_func": "score_func",
            "routed_scaling_factor": "route_scale",
            "qk_rope_head_dim": "rope_head_dim",
            "rms_norm_eps": "norm_eps",
            "sliding_window": "window_size",
            "kv_source_layer_ids": "kv_source_layers",
            "index_source_layer_ids": "index_source_layers",
            "candidate_source_layer_id": "candidate_source_layer",
            "engram_pad_token_id": "engram_pad_id",
            "num_nextn_predict_layers": "n_mtp_layers",
            "dspark_num_experts_per_tok": "dspark_n_activated_experts",
            "max_position_embeddings": "max_seq_len",
        }
        values = {aliases.get(k, k): v for k, v in text.items()}
        values["preserve_mtp"] = bool(
            config.get("omlx_deepseek_v41", {}).get("preserve_mtp", False)
        )
        rope = text.get("rope_scaling") or {}
        values.update(
            {
                aliases.get(k, k): v
                for k, v in config.items()
                if k in ("image_token_id", "model_type")
            }
        )
        values.update(
            {
                "original_seq_len": rope.get("original_max_position_embeddings", 0),
                "rope_factor": rope.get("factor", 1),
                "beta_fast": rope.get("beta_fast", 32),
                "beta_slow": rope.get("beta_slow", 1),
            }
        )
        vision = config.get("vision_config")
        if vision:
            va = {
                "num_hidden_layers": "n_layers",
                "hidden_size": "dim",
                "num_attention_heads": "n_heads",
                "intermediate_size": "inter_dim",
                "max_image_tokens": "max_n_token",
            }
            values.update({"vision_" + va.get(k, k): v for k, v in vision.items()})
        fields_set = {f.name for f in fields(cls)}
        result = cls(**{k: v for k, v in values.items() if k in fields_set})
        result.validate()
        return result

    def validate(self):
        if len(self.compress_ratios) < self.n_layers:
            raise ValueError("compress_ratios must cover every backbone layer")
        if self.n_heads % self.o_groups or self.head_dim % 32:
            raise ValueError(
                "Attention heads must divide into groups; head_dim must divide by 32"
            )
        if self.rope_head_dim % 2 or self.rope_head_dim > min(
            self.head_dim, self.index_head_dim
        ):
            raise ValueError("Invalid RoPE head dimension")
        if self.index_head_dim % 32 or self.n_shared_experts != 1:
            raise ValueError("Expected 32-aligned index heads and one shared expert")
        if not 1 <= self.n_activated_experts <= self.n_routed_experts:
            raise ValueError("Invalid routed expert count")
        source = None
        index = None
        for i, ratio in enumerate(self.compress_ratios[: self.n_layers]):
            if i in self.kv_source_layers:
                source = i
                index = None
            if i in self.index_source_layers:
                index = i
            if ratio and (
                source is None or index is None or self.compress_ratios[source] != ratio
            ):
                raise ValueError(f"Layer {i} has no compatible KV/index source")
        if len(self.engram_layer_ids) != len(self.engram_num_embeddings):
            raise ValueError("Engram layer/table counts differ")
        if self.ced_prefill and not self.ced_layout_supported():
            raise ValueError("CED prefill is not supported by this layer layout")

    def pipeline_stage_starts(self) -> tuple[int, ...]:
        """Layers a later pipeline stage may start at.

        A compressed-attention layer reads the KV, index and candidate state
        of earlier source layers from the forward's shared state, so a stage
        may not start between a source and a layer that reads it.
        """

        def sources(layer):
            if not self.compress_ratios[layer]:
                return ()
            kv = max(i for i in self.kv_source_layers if i <= layer)
            index = max(i for i in self.index_source_layers if i <= layer)
            if 0 <= self.candidate_source_layer < index:
                return (kv, index, self.candidate_source_layer)
            return (kv, index)

        return tuple(
            start
            for start in range(1, self.n_layers)
            if all(
                source >= start
                for layer in range(start, self.n_layers)
                for source in sources(layer)
            )
        )

    def tensor_shard(
        self, size: int, rank: int = 0, split: "TensorSplit | None" = None
    ) -> "ModelConfig":
        """The shapes tensor-parallel ``rank`` of ``size`` holds.

        A rank keeps whole attention heads, output groups and expert neurons.
        Without ``split`` every rank holds an equal share; with one, ``rank``
        holds its own share of output groups and expert units.
        """

        if split is None:
            for name in ("n_heads", "o_groups", "moe_inter_dim"):
                if getattr(self, name) % size:
                    raise ValueError(
                        f"DeepSeek V4.1 {name} ({getattr(self, name)}) is not "
                        f"divisible by {size} ranks"
                    )
            return replace(
                self,
                n_heads=self.n_heads // size,
                o_groups=self.o_groups // size,
                moe_inter_dim=self.moe_inter_dim // size,
            )
        split.validate(self, size)
        return replace(
            self,
            n_heads=split.attention[rank] * (self.n_heads // self.o_groups),
            o_groups=split.attention[rank],
            moe_inter_dim=self.moe_inter_dim
            // sum(split.experts)
            * split.experts[rank],
        )

    def ced_tail(self, layer: int | None = None) -> int:
        """Rows the midpoint, or a later ``layer``, computes for an exact last row and
        exact windows behind it. Each layer also reads its window in front of them.

        Layers share a count in pairs, so that their buffers are reused."""
        layer = self.n_layers // 2 if layer is None else layer
        depth = (self.n_layers - 1 - layer) | 1
        return depth * (self.window_size - 1) + 1

    def ced_span(self, rows: int) -> int:
        """The input rows whose keys the windows of the last ``rows`` rows read."""
        return max(rows, 1) + self.window_size - 1

    def ced_layout_supported(self) -> bool:
        # CED requires an even split whose midpoint CSA2 layer owns the whole
        # ratio-1 decoder half: it projects global KV from encoder-final
        # hidden states while decoder queries attend from the SWA tail.
        mid = self.n_layers // 2
        return (
            self.n_layers % 2 == 0
            and self.window_size > 0
            and mid in self.kv_source_layers
            and mid in self.index_source_layers
            and self.compress_ratios[mid] == 1
            and all(r == 1 for r in self.compress_ratios[mid + 1 : self.n_layers])
            and not any(
                i in self.kv_source_layers for i in range(mid + 1, self.n_layers)
            )
            and all(i < mid for i in self.engram_layer_ids)
        )
