# SPDX-License-Identifier: Apache-2.0
"""Ling Flash (``bailing_moe_v3_vl``) on the oMLX VLM engine.

The text model is the vendored Ling 3.x ``bailing_hybrid`` module. The vision
tower is mlx-vlm's Qwen3-VL encoder without DeepStack, followed by a
LayerNorm-only merger and Ling's two-layer ``linear_proj``.
"""

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from safetensors import SafetensorError, safe_open

MODEL_TYPE = "bailing_moe_v3_vl"
_QUALNAME = f"mlx_lm.models.{MODEL_TYPE}"

LING_DSPARK_BLOCK = 5
LING_DSPARK_WINDOW = 2048
_LING_DSPARK_TAPS = (55, 63, 71)
_LING_DSPARK_WEIGHTS = "draft_model.safetensors"
_LING_DSPARK_FILES = (
    "config.json",
    f"{_LING_DSPARK_WEIGHTS}.index.json",
    _LING_DSPARK_WEIGHTS,
)
_LING_DSPARK_CONFIG = {
    "architectures": ["LingV3ForCausalLMDSparkMLA"],
    "attention_type": "mla",
    "num_hidden_layers": 3,
    "num_target_layers": 72,
    "target_layer_ids": list(_LING_DSPARK_TAPS),
    "block_size": LING_DSPARK_BLOCK,
    "swa_window_size": LING_DSPARK_WINDOW,
    "markov_head_type": "vanilla",
    "confidence_head_with_markov": True,
    "layer_group_size": 1,
    "first_k_dense_replace": 0,
    "num_nextn_predict_layers": 0,
    "quantization_config": None,
}


@dataclass(frozen=True)
class LingDSparkBundle:
    files: tuple[Path, Path, Path]
    model_args: dict
    mask_token_id: int
    tensors: dict[str, tuple[tuple[int, ...], str]]

    @property
    def weights(self) -> Path:
        return self.files[2]


def apply_ling_vl_patch() -> None:
    """Make ``mlx_lm.models.bailing_moe_v3_vl`` resolve to oMLX's model."""
    from . import model

    sys.modules[_QUALNAME] = model


def is_ling_dspark_target(config: dict) -> bool:
    """Identify Ling 3.3 Flash targets, not Ling 3.2 nextn checkpoints."""
    if not isinstance(config, dict):
        return False
    text = config.get("text_config")
    return (
        config.get("model_type") == MODEL_TYPE
        and isinstance(text, dict)
        and text.get("num_hidden_layers") == 72
        and text.get("index_compress_ratio") == 4
        and text.get("num_nextn_predict_layers") == 0
    )


def has_ling_dspark_head_wise_gate(bundle: object) -> bool:
    """Check the release's head-wise MLA gate before the draft overrides are merged."""
    if not isinstance(bundle, dict):
        return False
    text = bundle.get("text_config")
    draft = bundle.get("dspark_config")
    key = "gated_attention_proj_granularity_type"
    return (
        isinstance(text, dict)
        and text.get(key) == "head_wise"
        and isinstance(draft, dict)
        and draft.get(key, "head_wise") == "head_wise"
    )


def ling_dspark_shapes(args, rank: int) -> dict[str, tuple[int, ...]]:
    """Names and shapes for the released, unpacked MLA/Markov draft."""
    h, v = args.hidden_size, args.vocab_size
    n, k, q = args.num_attention_heads, args.kv_lora_rank, args.q_lora_rank
    d, r, value = args.qk_nope_head_dim, args.qk_rope_head_dim, args.v_head_dim
    shapes = {
        "dspark.target_proj.weight": (h, len(_LING_DSPARK_TAPS) * h),
        "dspark.target_norm.weight": (h,),
        "dspark.final_layernorm.weight": (h,),
        "dspark.markov_head.markov_w1.weight": (v, rank),
        "dspark.markov_head.markov_w2.weight": (v, rank),
        "dspark.confidence_head.proj.weight": (1, h + rank),
        "dspark.confidence_head.proj.bias": (1,),
    }
    layer = {
        "input_layernorm.weight": (h,),
        "post_attention_layernorm.weight": (h,),
        "attention.q_a_proj.weight": (q, h),
        "attention.q_a_layernorm.weight": (q,),
        "attention.q_b_proj.weight": (n * (d + r), q),
        "attention.kv_a_proj_with_mqa.weight": (k + r, h),
        "attention.kv_a_layernorm.weight": (k,),
        "attention.kv_b_proj.weight": (n * (d + value), k),
        "attention.g_proj.weight": (n, h),
        "attention.dense.weight": (h, n * value),
        "mlp.gate.weight": (args.num_experts, h),
        "mlp.gate.expert_bias": (args.num_experts,),
    }
    experts = {f"experts.{i}": 1 for i in range(args.num_experts)}
    experts["shared_experts"] = args.num_shared_experts
    for path, size in experts.items():
        width = size * args.moe_intermediate_size
        layer[f"mlp.{path}.gate_proj.weight"] = (width, h)
        layer[f"mlp.{path}.up_proj.weight"] = (width, h)
        layer[f"mlp.{path}.down_proj.weight"] = (h, width)
    for i in range(args.num_hidden_layers):
        shapes.update({f"dspark.layers.{i}.{k}": s for k, s in layer.items()})
    return shapes


# Required decoder inputs other than the fixed fields in _LING_DSPARK_CONFIG.
# Keep discovery independent of MLX and reject incomplete decoder metadata, even
# where the missing argument doesn't affect tensor shapes (e.g. router top-k).
_LING_DSPARK_POSITIVE_INTS = (
    "hidden_size",
    "vocab_size",
    "intermediate_size",
    "moe_intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "num_experts",
    "num_experts_per_tok",
    "num_shared_experts",
    "n_group",
    "topk_group",
    "group_norm_size",
    "max_position_embeddings",
    "head_dim",
    "kv_lora_rank",
    "q_lora_rank",
    "qk_rope_head_dim",
    "qk_nope_head_dim",
    "v_head_dim",
)
_LING_DSPARK_POSITIVE_NUMBERS = ("rms_norm_eps", "rope_theta", "routed_scaling_factor")


def read_ling_dspark_bundle(
    folder: str | Path, target_text: dict, *, follow_symlinks: bool = True
) -> LingDSparkBundle:
    """Validate config, index and shard headers without loading tensor data."""
    folder = Path(folder)
    config_path, index_path, weights = files = tuple(
        folder / name for name in _LING_DSPARK_FILES
    )
    if not follow_symlinks and (folder.is_symlink() or any(p.is_symlink() for p in files)):
        raise ValueError("Incomplete or linked Ling DSpark bundle")
    if not all(p.is_file() for p in files):
        raise ValueError("Incomplete Ling DSpark bundle")
    try:
        bundle = json.loads(config_path.read_text())
        index = json.loads(index_path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError("Unreadable Ling DSpark metadata") from exc
    if not has_ling_dspark_head_wise_gate(bundle):
        raise ValueError(
            "Unsupported Ling DSpark bundle: expected head_wise attention gate "
            "in text_config without a conflicting dspark_config override"
        )
    draft = bundle["dspark_config"]
    if (
        bundle.get("dspark_bundle_format") != "namespaced_safetensors"
        or type(bundle.get("dspark_bundle_version")) is not int
        or bundle["dspark_bundle_version"] != 1
        or any(
            k not in draft or type(draft[k]) is not type(v) or draft[k] != v
            for k, v in _LING_DSPARK_CONFIG.items()
        )
        or any(type(tap) is not int for tap in draft["target_layer_ids"])
        or draft.get("sample_from_anchor", True) is not True
    ):
        raise ValueError("Unsupported Ling DSpark bundle")
    # The outer bundle describes the target and can legitimately advertise a
    # quantized target. Only the draft's explicit null declaration applies here.
    args = {**bundle["text_config"], **draft, "index_compress_ratio": 1}
    if (
        args.get("model_type") != "bailing_hybrid"
        or any(
            type(args.get(k)) is not int or args[k] <= 0
            for k in _LING_DSPARK_POSITIVE_INTS
        )
        or any(
            type(args.get(k)) not in (int, float) or not 0 < args[k] < math.inf
            for k in _LING_DSPARK_POSITIVE_NUMBERS
        )
        or args.get("use_bias", False) is not False
        or args.get("use_qkv_bias", False) is not False
        or args.get("moe_router_enable_expert_bias", True) is not True
        or args["num_experts_per_tok"] > args["num_experts"]
        or args["topk_group"] > args["n_group"]
        or args["num_experts"] % args["n_group"] != 0
    ):
        raise ValueError("Invalid Ling DSpark decoder metadata")
    mask, rank = draft.get("mask_token_id"), draft.get("markov_rank")
    if (
        draft["num_target_layers"] != target_text.get("num_hidden_layers")
        or target_text.get("num_nextn_predict_layers", 0) != 0
        or any(args[k] != target_text.get(k) for k in ("hidden_size", "vocab_size"))
        or type(mask) is not int
        or not 0 <= mask < args["vocab_size"]
        or type(rank) is not int
        or rank <= 0
    ):
        raise ValueError("Incompatible DSpark target, mask token or Markov rank")

    mapping = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(mapping, dict) or args["num_experts"] > len(mapping):
        raise ValueError("Unexpected Ling DSpark tensor index")
    shapes = ling_dspark_shapes(SimpleNamespace(**args), rank)
    if mapping != dict.fromkeys(shapes, weights.name):
        raise ValueError("Unexpected Ling DSpark tensor index")
    tensors = {
        name: (shape, "F32" if name.endswith(".expert_bias") else "BF16")
        for name, shape in shapes.items()
    }
    metadata = index.get("metadata")
    size = metadata.get("total_size") if isinstance(metadata, dict) else None
    if type(size) is not int or size != sum(
        math.prod(shape) * (4 if dtype == "F32" else 2)
        for shape, dtype in tensors.values()
    ):
        raise ValueError("Incorrect Ling DSpark tensor byte count")
    try:
        with safe_open(weights, framework="np") as shard:
            if set(shard.keys()) != tensors.keys():
                raise ValueError("Ling DSpark tensor names do not match the index")
            for name, (shape, dtype) in tensors.items():
                tensor = shard.get_slice(name)
                if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != dtype:
                    raise ValueError(f"Invalid {name}: expected {shape} {dtype}")
    except (OSError, SafetensorError) as exc:
        raise ValueError("Unreadable Ling DSpark tensor manifest") from exc
    return LingDSparkBundle(files, args, mask, tensors)


def find_ling_dspark_bundle(
    model_path: str | Path, config: dict, *, follow_symlinks: bool = True
) -> LingDSparkBundle | None:
    if not is_ling_dspark_target(config):
        return None
    try:
        return read_ling_dspark_bundle(
            Path(model_path) / "dspark",
            config["text_config"],
            follow_symlinks=follow_symlinks,
        )
    except (OSError, ValueError):
        return None


def ling_dspark_weights(model_path: str | Path, config: dict) -> Path | None:
    """Locate an admissible bundled BF16 draft without MLX or tensor loads."""
    bundle = find_ling_dspark_bundle(model_path, config)
    return bundle.weights if bundle is not None else None


def with_nextn_default(config: dict) -> dict:
    """Declare the nextn layer the released Ling 3.2 config leaves out.

    The checkpoint ships one nextn layer as ``model.layers.<num_hidden_layers>``
    while ``text_config`` has no ``num_nextn_predict_layers``. The model drops
    the layer again when a checkpoint has no weights for it.
    """
    text = config.get("text_config")
    if (
        config.get("model_type") != MODEL_TYPE
        or not isinstance(text, dict)
        or "num_nextn_predict_layers" in text
    ):
        return config
    return {**config, "text_config": {**text, "num_nextn_predict_layers": 1}}
