# SPDX-License-Identifier: Apache-2.0
"""Configuration and hybrid layer-pattern parsing for Mistral Large 5 (NemoChonk)."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

RELEASE_VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)

_HYBRID_MIXER_SYMBOLS = {
    "M": "linear_attention",
    "*": "full_attention",
}
_HYBRID_FFN_SYMBOLS = {
    "-": "dense",
    "E": "moe",
}


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str]]:
    """Split a Mistral Large 5 hybrid_layer_pattern into mixer and FFN lists per block."""
    mixers: list[str] = []
    ffns: list[str] = []
    for index, symbol in enumerate(pattern):
        if symbol in _HYBRID_MIXER_SYMBOLS:
            mixers.append(_HYBRID_MIXER_SYMBOLS[symbol])
            ffns.append("none")
        elif symbol in _HYBRID_FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _HYBRID_FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern "
                f"{pattern!r}: blocks are a mixer (M or *) and at most one FFN (- or E)."
            )
    return mixers, ffns


def blocks_of_sublayers(pattern: str) -> list[int]:
    """Map each sublayer index in hybrid_layer_pattern to its decoder block index."""
    blocks: list[int] = []
    block = -1
    for symbol in pattern:
        if symbol in _HYBRID_MIXER_SYMBOLS:
            block += 1
        blocks.append(block)
    return blocks


def _expand_pattern(values: list[str], target_len: int) -> list[str]:
    if len(values) == target_len:
        return list(values)
    if len(values) == 1:
        return values * target_len
    if target_len % len(values) == 0:
        return values * (target_len // len(values))
    raise ValueError(f"Cannot expand pattern of length {len(values)} to {target_len}")


@dataclass(frozen=True)
class MistralLarge5LayerSpec:
    """Architecture spec of one Mistral Large 5 decoder block."""

    layer_idx: int
    mixer_type: str
    ffn_type: str
    use_sparse: bool
    has_indexer: bool

    @property
    def is_linear_attention(self) -> bool:
        return self.mixer_type == "linear_attention"

    @property
    def is_moe(self) -> bool:
        return self.ffn_type == "moe"

    @property
    def has_ffn(self) -> bool:
        return self.ffn_type != "none"


@dataclass
class TextConfig:
    """Text decoder configuration for Mistral Large 5."""

    model_type: str = "mistral_large5"
    vocab_size: int = 262144
    hidden_size: int = 3072
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 1
    head_dim: int = 256
    v_head_dim: int | None = None
    intermediate_size: int = 12288
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 1048576
    tie_word_embeddings: bool = False
    hybrid_layer_pattern: str = ""
    layer_types: list[str] = field(default_factory=list)
    ffn_layer_types: list[str] = field(default_factory=list)
    index_topk_pattern: list[str] = field(default_factory=list)
    activation_tanh_clamp_scale: float = 16.0
    num_residual_streams: int = 3
    wide_residual_max_forget: float = 0.1
    linear_num_key_heads: int = 24
    linear_num_value_heads: int = 24
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    linear_decay_lower_bound: float | None = None
    n_routed_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 4096
    moe_latent_size: int = 768
    n_shared_experts: int = 1
    routed_scaling_factor: float = 3.16
    use_load_balancing_bias: bool = True
    router_bias_space: str = "score"
    scoring_func: str = "sigmoid"
    norm_topk_prob: bool = True
    index_topk: int | None = 2048
    index_n_heads: int = 4
    index_head_dim: int = 128
    indexer_norm_eps: float = 1e-6
    unemb_logits_in_fp32: bool = True
    mtp_config: dict[str, Any] | None = None
    num_nextn_predict_layers: int = 0
    eos_token_id: int = 2
    bos_token_id: int = 1

    def __post_init__(self) -> None:
        if not self.layer_types or not self.ffn_layer_types:
            if not self.hybrid_layer_pattern:
                raise ValueError(
                    "MistralLarge5 TextConfig requires hybrid_layer_pattern or layer_types/ffn_layer_types"
                )
            self.layer_types, self.ffn_layer_types = parse_hybrid_layer_pattern(
                self.hybrid_layer_pattern
            )
            self.num_hidden_layers = len(self.layer_types)
        if not self.index_topk_pattern and self.index_topk is not None:
            self.index_topk_pattern = [
                "F" if lt == "full_attention" else "D" for lt in self.layer_types
            ]
        if self.v_head_dim is None:
            self.v_head_dim = self.head_dim
        if self.num_nextn_predict_layers == 0 and isinstance(self.mtp_config, dict):
            self.num_nextn_predict_layers = int(self.mtp_config.get("n_layers", 1))

    def layer_specs(self) -> list[MistralLarge5LayerSpec]:
        use_dsa = self.index_topk is not None
        specs: list[MistralLarge5LayerSpec] = []
        for idx in range(self.num_hidden_layers):
            mixer = self.layer_types[idx]
            if not use_dsa or mixer != "full_attention":
                is_sparse = False
                has_indexer = False
            elif idx < len(self.index_topk_pattern):
                mode = self.index_topk_pattern[idx]
                is_sparse = mode in ("F", "S")
                has_indexer = mode == "F"
            else:
                is_sparse = True
                has_indexer = True
            specs.append(
                MistralLarge5LayerSpec(
                    layer_idx=idx,
                    mixer_type=mixer,
                    ffn_type=self.ffn_layer_types[idx],
                    use_sparse=is_sparse,
                    has_indexer=has_indexer,
                )
            )
        return specs

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TextConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in raw.items() if k in valid})


@dataclass
class VisionConfig:
    """Pixtral vision encoder configuration for Mistral Large 5."""

    model_type: str = "pixtral"
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 30
    num_attention_heads: int = 16
    head_dim: int = 128
    num_channels: int = 3
    image_size: int = 1540
    patch_size: int = 14
    rope_theta: float = 10000.0
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-5

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "VisionConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in raw.items() if k in valid})


@dataclass
class ModelConfig:
    """Top-level configuration for Mistral Large 5 VLM/LLM checkpoints."""

    text_config: TextConfig
    vision_config: VisionConfig | None = None
    model_type: str = "mistral_large5"
    spatial_merge_size: int = 2
    image_token_index: int = 10
    image_break_token_id: int = 12
    image_end_token_id: int = 13
    projector_gelu_tanh_approximate: bool = True
    add_pre_mm_projector_layer_norm: bool = True
    adapter_bias: bool = False
    eos_token_id: int = 2
    quantization: dict[str, Any] | None = None

    @property
    def image_token_id(self) -> int:
        return self.image_token_index

    @property
    def vocab_size(self) -> int:
        return self.text_config.vocab_size

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ModelConfig":
        if "text_config" in raw:
            text_cfg = TextConfig.from_dict(raw["text_config"])
            vis_raw = raw.get("vision_config")
            vis_cfg = VisionConfig.from_dict(vis_raw) if isinstance(vis_raw, dict) else None
            return cls(
                text_config=text_cfg,
                vision_config=vis_cfg,
                model_type=raw.get("model_type", "mistral_large5"),
                spatial_merge_size=int(raw.get("spatial_merge_size", 2)),
                image_token_index=int(raw.get("image_token_index", raw.get("image_token_id", 10))),
                image_break_token_id=int(raw.get("image_break_token_id", 12)),
                image_end_token_id=int(raw.get("image_end_token_id", 13)),
                projector_gelu_tanh_approximate=bool(
                    raw.get("projector_gelu_tanh_approximate", True)
                ),
                add_pre_mm_projector_layer_norm=bool(
                    raw.get("add_pre_mm_projector_layer_norm", True)
                ),
                adapter_bias=bool(raw.get("adapter_bias", False)),
                eos_token_id=int(raw.get("eos_token_id", text_cfg.eos_token_id)),
                quantization=raw.get("quantization") or raw.get("quantization_config"),
            )
        return cls.from_mistral_params(raw)

    @classmethod
    def from_mistral_params(cls, params: dict[str, Any]) -> "ModelConfig":
        """Build a normalized ModelConfig directly from a Mistral params.json dict."""
        pattern = params["hybrid_layer_pattern"]
        layer_types, ffn_layer_types = parse_hybrid_layer_pattern(pattern)
        if len(pattern) != params["n_layers"]:
            raise ValueError(
                f"hybrid_layer_pattern has {len(pattern)} sublayers, expected {params['n_layers']}"
            )
        gdp = params["gdp"]
        decay = gdp.get("decay") or {}
        wide_res = params["residual"]["wide_residual"]
        moe = params["moe"]
        dsa = params.get("dsa") or {}
        index_topk_pattern: list[str] = []
        if dsa and dsa.get("topk"):
            sharing_str = dsa.get("sharing")
            if sharing_str is not None:
                sub_sharing = _expand_pattern(sharing_str.split(","), len(pattern))
                block_sharing = [
                    mode for mode, ch in zip(sub_sharing, pattern, strict=True) if ch in "M*"
                ]
                index_topk_pattern = [
                    {"full": "F", "shared": "S", "off": "D"}[mode] for mode in block_sharing
                ]
            else:
                index_topk_pattern = [
                    "F" if lt == "full_attention" else "D" for lt in layer_types
                ]
        renorm = moe.get("renorm_strategy", "NORMALIZED_SIGMOID")
        text_cfg = TextConfig(
            model_type="mistral_large5",
            vocab_size=int(params["vocab_size"]),
            hidden_size=int(params["dim"]),
            num_hidden_layers=len(layer_types),
            num_attention_heads=int(params["n_heads"]),
            num_key_value_heads=int(params["n_kv_heads"]),
            head_dim=int(params["head_dim"]),
            v_head_dim=params.get("v_head_dim") or int(params["head_dim"]),
            intermediate_size=int(params["hidden_dim"]),
            rms_norm_eps=float(params.get("norm_eps", 1e-5)),
            max_position_embeddings=int(params.get("max_position_embeddings", 1048576)),
            tie_word_embeddings=bool(params.get("tied_embeddings", False)),
            hybrid_layer_pattern=pattern,
            layer_types=layer_types,
            ffn_layer_types=ffn_layer_types,
            index_topk_pattern=index_topk_pattern,
            activation_tanh_clamp_scale=float(params.get("squared_relu_tanh_clamp_scale", 16.0)),
            num_residual_streams=int(wide_res["num_residuals"]),
            wide_residual_max_forget=float(wide_res["retention"]["max_forget"]),
            linear_num_key_heads=int(gdp["n_qk_heads"]),
            linear_num_value_heads=int(gdp["n_v_heads"]),
            linear_key_head_dim=int(gdp["qk_head_dim"]),
            linear_value_head_dim=int(gdp["v_head_dim"]),
            linear_conv_kernel_dim=int(gdp["conv_kernel_size"]),
            linear_num_householder=int(gdp["num_householder"]),
            linear_decay_lower_bound=decay.get("lower_bound"),
            n_routed_experts=int(moe["num_experts"]),
            num_experts_per_tok=int(moe["num_experts_per_tok"]),
            moe_intermediate_size=int(moe["expert_hidden_dim"]),
            moe_latent_size=int(moe["expert_latent_dim"]),
            n_shared_experts=int(moe.get("num_shared_experts", 1)),
            routed_scaling_factor=float(moe.get("routed_scale", 1.0)),
            use_load_balancing_bias=bool(moe.get("use_load_balancing_bias", True)),
            router_bias_space=str(moe.get("router_bias_space", "score")),
            scoring_func="sigmoid" if renorm == "NORMALIZED_SIGMOID" else "softmax",
            norm_topk_prob=renorm in ("NORMALIZED_SIGMOID", "WEIGHTS"),
            index_topk=int(dsa["topk"]) if dsa.get("topk") else None,
            index_n_heads=int(dsa.get("n_heads", 4)),
            index_head_dim=int(dsa.get("head_dim", 128)),
            indexer_norm_eps=float(dsa.get("norm_eps", 1e-6)),
            unemb_logits_in_fp32=bool(params.get("unemb_logits_in_fp32", True)),
            mtp_config=params.get("mtp"),
        )
        vis_raw = params.get("vision_encoder")
        vis_cfg = None
        spatial_merge = 2
        img_tok = 10
        img_brk = 12
        img_end = 13
        gelu_tanh = True
        pre_ln = True
        adapter_bias = False
        if isinstance(vis_raw, dict):
            vision_heads = int(vis_raw["num_attention_heads"])
            if vision_heads <= 0:
                raise ValueError("vision_encoder.num_attention_heads must be positive")
            vis_cfg = VisionConfig(
                model_type="pixtral",
                hidden_size=int(vis_raw["hidden_size"]),
                intermediate_size=int(vis_raw["intermediate_size"]),
                num_hidden_layers=int(vis_raw["num_hidden_layers"]),
                num_attention_heads=vision_heads,
                head_dim=int(vis_raw["hidden_size"]) // vision_heads,
                num_channels=int(vis_raw.get("num_channels", 3)),
                image_size=int(vis_raw.get("max_image_size", vis_raw.get("image_size", 1540))),
                patch_size=int(vis_raw.get("patch_size", 14)),
                rope_theta=float(vis_raw.get("rope_theta", 10000.0)),
                hidden_act="silu",
                rms_norm_eps=1e-5,
            )
            spatial_merge = int(vis_raw.get("spatial_merge_size", 2))
            img_tok = int(vis_raw.get("image_token_id", 10))
            img_brk = int(vis_raw.get("image_break_token_id", 12))
            img_end = int(vis_raw.get("image_end_token_id", 13))
            gelu_tanh = bool(vis_raw.get("projector_gelu_tanh_approximate", True))
            pre_ln = bool(vis_raw.get("add_pre_mm_projector_layer_norm", True))
            adapter_bias = bool(vis_raw.get("adapter_bias", False))
        return cls(
            text_config=text_cfg,
            vision_config=vis_cfg,
            model_type="mistral_large5",
            spatial_merge_size=spatial_merge,
            image_token_index=img_tok,
            image_break_token_id=img_brk,
            image_end_token_id=img_end,
            projector_gelu_tanh_approximate=gelu_tanh,
            add_pre_mm_projector_layer_norm=pre_ln,
            adapter_bias=adapter_bias,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a clean HuggingFace/MLX config.json dictionary."""
        out: dict[str, Any] = {
            "architectures": [
                "MistralLarge5ForConditionalGeneration"
                if self.vision_config is not None
                else "MistralLarge5ForCausalLM"
            ],
            "model_type": self.model_type,
            "eos_token_id": self.eos_token_id,
            "text_config": {
                k: getattr(self.text_config, k)
                for k in self.text_config.__dataclass_fields__
            },
        }
        if self.vision_config is not None:
            out["vision_config"] = {
                k: getattr(self.vision_config, k)
                for k in self.vision_config.__dataclass_fields__
            }
            out["spatial_merge_size"] = self.spatial_merge_size
            out["image_token_index"] = self.image_token_index
            out["image_break_token_id"] = self.image_break_token_id
            out["image_end_token_id"] = self.image_end_token_id
            out["projector_gelu_tanh_approximate"] = self.projector_gelu_tanh_approximate
            out["add_pre_mm_projector_layer_norm"] = self.add_pre_mm_projector_layer_norm
            out["adapter_bias"] = self.adapter_bias
        if self.quantization is not None:
            out["quantization"] = self.quantization
        return out


def release_config(path: Path) -> dict | None:
    """The config.json a Mistral Large 5 release directory implies, or None."""
    params_path = path / "params.json"
    if not params_path.is_file():
        return None
    params = json.loads(params_path.read_text())
    if "hybrid_layer_pattern" not in params:
        return None
    return ModelConfig.from_mistral_params(params).to_dict()


def release_shards(path: Path) -> list[Path]:
    """Return only the native checkpoint shards, excluding auxiliary tensors."""
    return sorted(f for f in path.glob("consolidated*.safetensors") if f.is_file())


def runtime_config(path: Path) -> dict | None:
    """Recognize native releases with both tokenizer and weights available."""
    if not (path / "tekken.json").is_file() or not release_shards(path):
        return None
    return release_config(path)
