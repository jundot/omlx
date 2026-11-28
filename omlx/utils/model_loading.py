# SPDX-License-Identifier: Apache-2.0
"""Model loading helpers with post-load transforms."""

from __future__ import annotations

import json
import logging
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from ..patches.arrays_cache_metadata import apply_arrays_cache_metadata_patch
from ..patches.deepseek_v4 import apply_pooling_cache_support
from ..patches.inkling2 import INKLING2_MODEL_TYPES
from ..patches.inkling2.loader import is_mlx_vlm_quantization, mlx_vlm_quantization
from ..patches.inkling2.loopcd import apply_loopcd
from ..patches.inkling2.model import TextArgs
from ..patches.mlx_vlm_minimax_m3_compat import adopt_expert_global_scales
from ..patches.qwen35_yarn import apply_qwen35_yarn_patch, set_context_window
from ..patches.raon1_mini import normalize_raon1_mini_model_file

try:
    import mlx_vlm.utils as mlx_vlm_utils
except ImportError:
    # mlx-vlm: absent from a CUDA cluster worker's venv (#4739).
    mlx_vlm_utils = None

logger = logging.getLogger(__name__)

_VLM_TEXT_PREFIX = "language_model."
# HF/checkpoint order vs runtime module-tree order for the VLM text stack.
# ``sanitize`` swaps the former to the latter; class_predicate matches the latter.
_CKPT_TEXT_PREFIX = "model.language_model."
_RUNTIME_TEXT_PREFIX = "language_model.model."

_MATERIALIZE_EVAL_CHUNK = 8

_MLX_LM_LOAD_CONFIG_PATCHED = False
_vlm_trust_remote_code = ContextVar("omlx_vlm_trust_remote_code", default=False)

_REMOTE_CODE_METADATA_PATTERNS = [
    "*.json",
    "*.py",
    "tokenizer.model",
    "*.tiktoken",
    "tiktoken.model",
    "*.txt",
    "*.jsonl",
    "*.jinja",
]


def ensure_model_code_trusted(
    config: dict[str, Any],
    *,
    model_path: str | Path,
    trust_remote_code: bool,
) -> None:
    """Reject a custom MLX architecture before any safetensors are opened."""

    model_file = config.get("model_file")
    if model_file is not None and not trust_remote_code:
        raise ValueError(
            f"The model at {model_path} requires importing and running a custom "
            f"module ({model_file!r}) to build its architecture. This is disabled "
            "by default. Enable Trust Remote Code for this model if you trust it."
        )


def _patch_mlx_vlm_model_file_trust() -> None:
    get_model_and_args = mlx_vlm_utils.get_model_and_args
    load_model = mlx_vlm_utils.load_model

    def checked_get_model_and_args(config, model_path=None):
        if model_path is not None:
            ensure_model_code_trusted(
                config,
                model_path=model_path,
                trust_remote_code=_vlm_trust_remote_code.get(),
            )
        return get_model_and_args(config, model_path=model_path)

    def load_model_with_trust(model_path, *args, trust_remote_code=False, **kwargs):
        token = _vlm_trust_remote_code.set(trust_remote_code)
        try:
            return load_model(
                model_path, *args, trust_remote_code=trust_remote_code, **kwargs
            )
        finally:
            _vlm_trust_remote_code.reset(token)

    mlx_vlm_utils.get_model_and_args = checked_get_model_and_args
    mlx_vlm_utils.load_model = load_model_with_trust


if mlx_vlm_utils is not None:
    _patch_mlx_vlm_model_file_trust()


def preflight_text_remote_code(
    path_or_repo: str,
    *,
    tokenizer_config: dict[str, Any] | None = None,
    trust_remote_code: bool = False,
) -> None:
    """Resolve custom-code gates before mlx-lm starts loading model weights.

    ``mlx_lm.load`` constructs and materialises the model before it creates the
    tokenizer. A custom ``AutoTokenizer`` therefore used to reject an untrusted
    repository only after a very large checkpoint was already resident. Read
    metadata first and, only when it advertises custom Transformers code, ask
    the real tokenizer loader to resolve the same trust decision up front.
    """

    if trust_remote_code:
        return

    from mlx_lm import utils as lm_utils

    metadata_path = lm_utils._download(
        path_or_repo,
        allow_patterns=_REMOTE_CODE_METADATA_PATTERNS,
    )
    config = lm_utils.load_config(metadata_path)
    ensure_model_code_trusted(
        config,
        model_path=metadata_path,
        trust_remote_code=False,
    )

    def _read_json(name: str) -> dict[str, Any]:
        try:
            payload = json.loads((Path(metadata_path) / name).read_text())
        except (OSError, TypeError, ValueError):
            return {}
        return payload if isinstance(payload, dict) else {}

    tokenizer_metadata = _read_json("tokenizer_config.json")
    if not config.get("auto_map") and not tokenizer_metadata.get("auto_map"):
        return

    safe_tokenizer_config = dict(tokenizer_config or {})
    # The per-model setting is authoritative. Never let a stale caller-provided
    # dictionary opt into code execution behind the security toggle.
    safe_tokenizer_config["trust_remote_code"] = False
    lm_utils.load_tokenizer(
        metadata_path,
        safe_tokenizer_config,
        eos_token_ids=config.get("eos_token_id"),
    )


def lm_load_compat(path_or_repo: str, *, trust_remote_code: bool = False, **kwargs):
    """Forward the configured trust setting to the model and tokenizer loaders."""
    kwargs["tokenizer_config"] = {
        **(kwargs.get("tokenizer_config") or {}),
        "trust_remote_code": trust_remote_code,
    }
    preflight_text_remote_code(
        path_or_repo,
        tokenizer_config=kwargs.get("tokenizer_config"),
        trust_remote_code=trust_remote_code,
    )
    from mlx_lm import load

    return load(path_or_repo, trust_remote_code=trust_remote_code, **kwargs)


def _add_glm5_next_nextn_quant_keys(cfg: dict, quant: dict) -> None:
    """Mirror the GLM nextn sanitizer's trailing-layer to MTP path mapping."""
    text = cfg.get("text_config")
    if not isinstance(text, dict):
        text = cfg
    if not any(
        config.get("model_type") in ("glm5_next", "glm5_next_text")
        for config in (cfg, text)
    ):
        return
    n_layers = text.get("num_hidden_layers")
    n_nextn = text.get("num_nextn_predict_layers", 0)
    if not isinstance(n_layers, int) or not isinstance(n_nextn, int):
        return
    extras: dict[str, dict | bool] = {}
    for key, val in quant.items():
        if not isinstance(val, dict) and val is not False:
            continue
        for i in range(n_nextn):
            # These are the source prefixes accepted by glm5_next_vlm_runtime.
            for root in (_CKPT_TEXT_PREFIX, _RUNTIME_TEXT_PREFIX, "model."):
                prefix = f"{root}layers.{n_layers + i}."
                if not key.startswith(prefix):
                    continue
                tail = key[len(prefix) :]
                if tail in ("shared_head.head", "embed_tokens") or tail.startswith(
                    ("shared_head.head.", "embed_tokens.")
                ):
                    continue
                if tail == "shared_head.norm":
                    mapped = "norm"
                elif tail in ("eh_proj", "enorm", "hnorm"):
                    mapped = tail
                else:
                    mapped = f"block.{tail}"
                target = f"{_VLM_TEXT_PREFIX}mtp.{i}.{mapped}"
                if target not in quant and target not in extras:
                    extras[target] = val
    quant.update(extras)


def _add_mla_split_quant_keys(quant: dict) -> None:
    """Inherit kv_b_proj's recipe after explicit split-path aliases exist."""
    extras: dict[str, dict | bool] = {}
    for key, val in quant.items():
        if (not isinstance(val, dict) and val is not False) or not key.endswith(
            ".self_attn.kv_b_proj"
        ):
            continue
        stem = key[: -len("kv_b_proj")]
        for half in ("embed_q", "unembed_out"):
            target = stem + half
            if target not in quant and target not in extras:
                extras[target] = val
    quant.update(extras)


def expand_per_layer_quant_keys(cfg: dict) -> dict:
    """Add module-tree-path variants of per-layer quantization keys.

    mlx-lm's ``nn.quantize`` class_predicate matches the runtime module-tree
    path directly (``if p in config["quantization"]``), but oQ / HF
    checkpoints key per-layer overrides by other conventions:

    - bare safetensors tensor base name (``"lm_head"``), which the VLM text
      tree nests under ``language_model.`` (``"language_model.lm_head"``).
    - HF checkpoint order ``model.language_model.layers.N.*``, which
      ``sanitize`` swaps to module-tree order
      ``language_model.model.layers.N.*``.

    Without the matching variant the lookup misses, the global bits are used,
    and the layer is built at the wrong bit-width.

    Mutates *cfg* in place and returns it for convenience.
    """
    for config_key in ("quantization", "quantization_config"):
        quant = cfg.get(config_key)
        if not isinstance(quant, dict):
            continue
        extras: dict[str, dict | bool] = {}
        for key, val in quant.items():
            if not isinstance(val, dict) and val is not False:
                continue
            if key.startswith(_CKPT_TEXT_PREFIX):
                # model.language_model.X -> language_model.model.X
                variant = _RUNTIME_TEXT_PREFIX + key[len(_CKPT_TEXT_PREFIX) :]
            elif key.startswith(_VLM_TEXT_PREFIX):
                # language_model.X -> X
                variant = key[len(_VLM_TEXT_PREFIX) :]
            else:
                # X -> language_model.X
                variant = _VLM_TEXT_PREFIX + key
            if variant not in quant and variant not in extras:
                extras[variant] = val
            # Mirror the glm5_next sanitize() renames for per-tensor quant
            # overrides: nn.quantize matches the runtime module paths, so an
            # unmapped key would fall back to the global bit recipe.
            for cand in (key, variant):
                fg = None
                if ".hc_attn_" in cand:
                    fg = cand.replace(".hc_attn_", ".attn_hc.")
                elif ".hc_ffn_" in cand:
                    fg = cand.replace(".hc_ffn_", ".ffn_hc.")
                elif ".self_attn." in cand:
                    head, tail = cand.split(".self_attn.", 1)
                    if tail.split(".", 1)[0] in (
                        "f_a_proj",
                        "f_b_proj",
                        "A_log",
                        "dt_bias",
                    ):
                        fg = f"{head}.self_attn.forget_gate.{tail}"
                if fg and fg not in quant and fg not in extras:
                    extras[fg] = val
            # Laguna router overrides: published checkpoints key the
            # per-layer quantization spec by ``mlp.gate``, but the model's
            # actual module-tree path is ``mlp.gate.proj`` (the router is
            # ``LagunaTopKRouter.proj``, not ``gate`` itself).  Without the
            # matching key, ``nn.quantize`` falls back to the global bits
            # and builds the router at the wrong width, causing a shape
            # mismatch during strict weight loading.
            if key.endswith(".mlp.gate"):
                proj_variant = key + ".proj"
                if proj_variant not in quant and proj_variant not in extras:
                    extras[proj_variant] = val
        if extras:
            quant.update(extras)
        _add_glm5_next_nextn_quant_keys(cfg, quant)
        # sanitize splits MLA kv_b_proj using its own recipe. Inherit it only
        # after explicit split and nextn overrides have their runtime aliases.
        _add_mla_split_quant_keys(quant)
        if str(cfg.get("model_type", "")).startswith("minimax_m3"):
            # The mlx-lm adapter stores the vendored mlx-vlm tree under
            # ``Model.inner`` and sanitize() re-roots checkpoint weights to
            # the same path. MiniMax's MoE gates are 8-bit while the rest is
            # 4-bit, so the per-layer override must follow that adapter root.
            # Without it, an 8-bit packed gate is constructed as 4-bit and
            # fails on the first token with weight (..., 1536), scales
            # (..., 96), bits=4.
            inner_extras = {
                f"inner.{key}": val
                for key, val in list(quant.items())
                if isinstance(val, dict) and not key.startswith("inner.")
            }
            for key, val in inner_extras.items():
                quant.setdefault(key, val)
    return cfg


def expand_glm_moe_dsa_fused_quant_keys(cfg: dict) -> dict:
    """Add quantization specs for GLM DSA fused MoE gate/up layers.

    The oMLX GLM DSA patch fuses ``switch_mlp.gate_proj`` and
    ``switch_mlp.up_proj`` into ``switch_mlp.gate_up_proj``.  mlx-lm's loader
    chooses a module's quantizer from ``config["quantization"][path]`` before
    falling back to the global quantization settings.  GLM-5.1-MXFP4-Q8 ships
    per-layer MXFP4 specs for the split gate/up modules, but no fused path
    entry, so the fallback incorrectly quantizes ``gate_up_proj`` as affine and
    strict loading asks for missing ``gate_up_proj.biases`` tensors.

    Mutates *cfg* in place and returns it for convenience.
    """
    if cfg.get("model_type") != "glm_moe_dsa":
        return cfg

    for config_key in ("quantization", "quantization_config"):
        quant = cfg.get(config_key)
        if not isinstance(quant, dict):
            continue

        extras: dict[str, dict] = {}
        for gate_path, gate_spec in list(quant.items()):
            if not gate_path.endswith(".mlp.switch_mlp.gate_proj"):
                continue
            if not isinstance(gate_spec, dict):
                continue

            base_path = gate_path[: -len(".gate_proj")]
            up_path = f"{base_path}.up_proj"
            fused_path = f"{base_path}.gate_up_proj"
            if fused_path in quant:
                continue

            up_spec = quant.get(up_path)
            if isinstance(up_spec, dict) and up_spec == gate_spec:
                extras[fused_path] = dict(gate_spec)

        if extras:
            quant.update(extras)

    return cfg


def normalize_encoder_quantization_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Translate legacy encoder quantization metadata for mlx-vlm."""
    if "quantization" in cfg:
        return cfg

    quantization_config = cfg.get("quantization_config")
    if quantization_config is None:
        quantization_config = (cfg.get("text_config") or {}).get("quantization_config")
        if quantization_config is not None:
            cfg["quantization_config"] = quantization_config
    if quantization_config is None:
        return cfg

    method = quantization_config.get("quant_method")
    formats = {
        "compressed-tensors": (32, 4, "affine"),
        "mxfp4": (32, 4, "mxfp4"),
        "nvfp4": (16, 4, "nvfp4"),
        "mxfp8": (32, 8, "mxfp8"),
    }
    if method in formats:
        group_size, bits, mode = formats[method]
        quantization = {"group_size": group_size, "bits": bits, "mode": mode}
        cfg["quantization"] = quantization
        cfg["quantization_config"] = quantization
    elif method in ("awq", "gptq", "bitnet"):
        logger.warning("Quantization method %s is not supported for encoders", method)
    return cfg


def normalize_qwen35_text_config(cfg: dict) -> dict:
    """Use mlx-lm's Qwen3.5 names for text-only Hugging Face checkpoints."""
    model_type = cfg.get("model_type")
    if model_type in ("qwen3_5_text", "qwen3_5_moe_text"):
        cfg["model_type"] = model_type.removesuffix("_text")
    return cfg


def normalize_hy_v3_rope_config(cfg: dict) -> dict:
    """Adapt legacy Hy-MT2 RoPE settings to mlx-lm's ``hy_v3`` schema.

    Tencent's Hy-MT2 checkpoints publish the RoPE base as a root-level
    ``rope_theta`` value, while the Hy3 model implementation consumes a
    structured ``rope_parameters`` mapping. Fill that mapping only when it is
    absent (or explicitly null) so newer checkpoints with an authoritative
    structured configuration pass through unchanged.

    Mutates *cfg* in place and returns it for convenience.
    """
    if (
        cfg.get("model_type") == "hy_v3"
        and cfg.get("rope_parameters") is None
        and cfg.get("rope_theta") is not None
    ):
        cfg["rope_parameters"] = {
            "rope_theta": cfg["rope_theta"],
            "rope_type": "default",
        }
    return cfg


def normalize_laguna_compressed_quant(cfg: dict) -> dict:
    """Map Laguna compressed-tensors metadata to mlx-lm quantization settings.

    mlx-lm's legacy compressed-tensors handling assumes int4 affine
    ``{group_size: 32, bits: 4}``, which is wrong for Laguna's float-quantized
    (FP8) and nvfp4-pack-quantized checkpoints. Setting
    ``config["quantization"]`` short-circuits that legacy branch; the vendored
    Laguna ``sanitize`` converts the tensors to match these settings.

    Mutates *cfg* in place and returns it for convenience.
    """
    if cfg.get("model_type") != "laguna":
        return cfg
    if isinstance(cfg.get("quantization"), dict):
        return cfg
    qc = cfg.get("quantization_config")
    if not isinstance(qc, dict) or qc.get("quant_method") != "compressed-tensors":
        return cfg

    group = qc.get("config_groups", {}).get("group_0", {})
    fmt = qc.get("format") or group.get("format")
    weights = group.get("weights") or {}
    if fmt == "float-quantized":
        # FP8 block weights are requantized to 8-bit affine by sanitize.
        cfg["quantization"] = {"group_size": 64, "bits": 8}
    elif fmt == "nvfp4-pack-quantized":
        cfg["quantization"] = {
            "group_size": weights.get("group_size", 16),
            "bits": weights.get("num_bits", 4),
            "mode": "nvfp4",
        }
    elif fmt == "pack-quantized":
        cfg["quantization"] = {
            "group_size": weights.get("group_size", 32),
            "bits": weights.get("num_bits", 4),
        }
    return cfg


def normalize_bailing_hybrid_fp8_quant(cfg: dict) -> dict:
    """Map Ling mixed FP8/MXFP4 checkpoints to MLX runtime formats.

    Ling 3.0 Flash FP8 checkpoints store E4M3 weights with float32
    ``weight_scale_inv`` tensors on a 128x128 block grid. MLX has no native
    matmul for that layout, so the vendored model sanitizer dequantizes each
    block and requantizes it to 8-bit affine. Declaring the matching runtime
    quantization here makes ``mlx_lm.utils.load_model`` construct
    ``QuantizedLinear`` modules for the generated ``scales`` sidecars.

    The FP4 release keeps non-expert projections in that FP8 layout, but stores
    routed expert projections as packed MXFP4 with E8M0 scales. Those tensors
    already match MLX's native MXFP4 representation after a byte reinterpret,
    so add per-module overrides for the runtime ``SwitchGLU`` paths.

    Mutates *cfg* in place and returns it for convenience.
    """
    if cfg.get("model_type") != "bailing_hybrid":
        return cfg
    if isinstance(cfg.get("quantization"), dict):
        return cfg
    qc = cfg.get("quantization_config")
    if not isinstance(qc, dict) or qc.get("quant_method") != "fp8":
        return cfg

    quantization: dict[str, Any] = {"group_size": 64, "bits": 8}
    if qc.get("routed_experts_quant_method") == "mxfp4":
        group_size = int(qc.get("routed_experts_group_size", 32))
        first_sparse_layer = int(cfg.get("first_k_dense_replace", 0))
        num_hidden_layers = int(cfg.get("num_hidden_layers", 0))
        expert_quantization = {
            "group_size": group_size,
            "bits": 4,
            "mode": "mxfp4",
        }
        bases = [
            f"model.layers.{layer_idx}.mlp.switch_mlp"
            for layer_idx in range(first_sparse_layer, num_hidden_layers)
        ]
        # Sanitize moves the nextn layer, MXFP4 experts included, to mtp.0.
        if int(cfg.get("num_nextn_predict_layers") or 0):
            bases.append("mtp.0.mlp.switch_mlp")
        for base in bases:
            for projection in ("gate_proj", "up_proj", "down_proj"):
                quantization[f"{base}.{projection}"] = dict(expert_quantization)

    cfg["quantization"] = quantization
    return cfg


def normalize_mimo_mxfp4_quant(cfg: dict) -> dict:
    """Keep official MiMo MXFP4 experts packed during model loading."""
    if cfg.get("model_type") not in {"mimo_v2", "mimo_v2_flash"} or isinstance(
        cfg.get("quantization"), dict
    ):
        return cfg
    qc = cfg.get("quantization_config") or {}
    if qc.get("store_dtype") == "mxfp4":
        cfg["quantization"] = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    return cfg


def normalize_inkling2_modelopt_quant(cfg: dict) -> dict:
    """Drop the ModelOpt quantization_config of Inkling 2 releases.

    The releases declare their native NVFP4 and MXFP8 experts as ModelOpt NVFP4.
    The Inkling 2 loader builds the expert carriers itself, and mlx-lm's ModelOpt
    branch would otherwise infer a format for them and fail.
    """
    if cfg.get("model_type") not in INKLING2_MODEL_TYPES or isinstance(
        cfg.get("quantization"), dict
    ):
        return cfg
    qc = cfg.get("quantization_config")
    if isinstance(qc, dict) and qc.get("quant_method") == "modelopt":
        del cfg["quantization_config"]
    return cfg


def normalize_inkling2_mlx_vlm_quant(cfg: dict) -> dict:
    """Move an mlx-vlm-layout Inkling 2 quantization onto runtime paths.

    Checkpoints quantized through mlx-vlm key ``quantization`` by mlx-vlm's
    module names (``language_model.model.layers.N.self_attn.q_proj``). The
    runtime fuses some of those modules, and mlx-lm applies the per-path specs
    to the runtime module tree, so the keys are rewritten before it does.
    """
    if cfg.get("model_type") not in INKLING2_MODEL_TYPES:
        return cfg
    quant = cfg.get("quantization")
    if not isinstance(quant, dict) or not is_mlx_vlm_quantization(quant):
        return cfg
    text = TextArgs.from_dict(cfg.get("text_config") or {})
    cfg["quantization"] = mlx_vlm_quantization(quant, text)
    return cfg


def normalize_inkling2_expert_quant(cfg: dict) -> dict:
    """Keep mlx-lm from quantizing the Inkling 2 expert carriers.

    The Inkling 2 model builds its expert carriers from the checkpoint. mlx-lm
    infers a spec for a quantized module the config does not name, and that
    fails on the native NVFP4 and MXFP8 experts that mlx-lm conversions keep.
    """
    if cfg.get("model_type") not in INKLING2_MODEL_TYPES:
        return cfg
    quant = cfg.get("quantization")
    if not isinstance(quant, dict):
        return cfg
    layers = TextArgs.from_dict(cfg.get("text_config") or {}).num_hidden_layers
    for idx in range(layers):
        for which in ("w13", "w2"):
            quant.setdefault(f"model.layers.{idx}.mlp.experts.{which}", False)
    return cfg


def _patch_mlx_lm_load_config() -> None:
    """Wrap ``mlx_lm.utils.load_config`` to expand per-layer quant keys."""
    global _MLX_LM_LOAD_CONFIG_PATCHED
    if _MLX_LM_LOAD_CONFIG_PATCHED:
        return

    try:
        import mlx_lm.utils as _lu
    except ImportError:
        return

    _original = _lu.load_config

    def _patched(model_path, *args, **kwargs):
        cfg = _original(model_path, *args, **kwargs)
        normalize_qwen35_text_config(cfg)
        normalize_hy_v3_rope_config(cfg)
        # Cluster ranks load MiniMax through mlx-lm, not the patched mlx-vlm.
        adopt_expert_global_scales(cfg)
        normalize_inkling2_mlx_vlm_quant(cfg)
        normalize_inkling2_expert_quant(cfg)
        expand_per_layer_quant_keys(cfg)
        expand_glm_moe_dsa_fused_quant_keys(cfg)
        normalize_laguna_compressed_quant(cfg)
        normalize_bailing_hybrid_fp8_quant(cfg)
        normalize_mimo_mxfp4_quant(cfg)
        normalize_inkling2_modelopt_quant(cfg)
        normalize_raon1_mini_model_file(cfg)
        return cfg

    _lu.load_config = _patched
    _MLX_LM_LOAD_CONFIG_PATCHED = True


def _checkpoint_has_t5_weights(model_path: str | Path) -> bool:
    """Detect t5 packing from tensor headers without materializing weights."""
    import safetensors

    weights = {}
    scales = {}
    for shard in sorted(Path(model_path).glob("*.safetensors")):
        with safetensors.safe_open(str(shard), framework="numpy") as f:
            for key in f.keys():
                if key.endswith(".weight"):
                    tensor = f.get_slice(key)
                    if tensor.get_dtype() == "U8":
                        weights[key[:-7]] = tensor.get_shape()
                elif key.endswith(".scales"):
                    scales[key[:-7]] = f.get_slice(key).get_shape()

    for prefix, shape in weights.items():
        scale_shape = scales.get(prefix)
        if (
            len(shape) == 2
            and scale_shape is not None
            and len(scale_shape) == 2
            and shape[0] == scale_shape[0]
            and scale_shape[1] > 0
            and shape[1] in (13 * scale_shape[1], 26 * scale_shape[1])
        ):
            return True
    return False


def _config_model_type(model_path: str | Path) -> str | None:
    """The checkpoint's declared ``model_type``, or None when unreadable."""
    try:
        config = json.loads((Path(model_path) / "config.json").read_text())
    except (OSError, ValueError):
        return None
    value = config.get("model_type") if isinstance(config, dict) else None
    return value if isinstance(value, str) else None


def maybe_apply_pre_load_patches(
    model_name: str,
    model_settings: Any | None = None,
    for_vlm: bool = False,
) -> None:
    """Apply patches that need to run *before* mlx_lm.load() runs.

    Dispatches:

    - DeepSeek V4 patch (PR 1192) when ``config.json`` declares a
      ``deepseek_v4*`` model_type.
    - Step 3.7 Flash text-only wrapper (PR 1325) when ``config.json``
      declares ``model_type == "step3p7"``.
    - MiMo V2.5 text backbone (PR 1219) when ``config.json`` declares
      ``model_type == "mimo_v2"``. The vendored model intentionally ignores
      the base checkpoint's vision, audio, speech, and MTP weights.
    - Ling 3.0 Flash mixed MLA/KDA model when ``config.json`` declares
      ``model_type == "bailing_hybrid"``. The vendored module is registered
      as ``mlx_lm.models.bailing_hybrid`` before mlx-lm resolves its classes.
    - Raon-1 mini RDA/MLA hybrid when ``config.json`` declares
      ``model_type == "raon1_mini"``. The checkpoint's ``model_file`` is
      served by the vendored ``mlx_lm.models.raon1_mini`` instead of being
      imported.
    - Llama 4 attention offset patch when ``config.json`` declares
      ``model_type == "llama4"`` directly or under ``text_config``.
    - GLM-5.2 ``glm_moe_dsa`` patch (mlx-lm PR 1410) when ``config.json``
      declares ``model_type == "glm_moe_dsa"``. Required because pinned
      mlx-lm exposes it as a bare DeepSeek-V3.2 subclass and cannot load
      checkpoints whose shared DSA layers carry no indexer weights.
    - Lightning MTP patch (PR 990 + PR 15) when the config declares MTP heads
      on a supported model_type. Always applied for sanitize correctness;
      head attachment is gated by ``model_settings.mtp_enabled``.
    - mlx-vlm side MTP runtime + nested-visual patches when ``for_vlm`` is
      True. Required so persisted ``mtp.*`` weights can bind to the
      LanguageModel tree even when ``mtp_enabled`` is False (otherwise
      strict load fails on a Qwen3.6 *-mtp VLM and the engine falls back
      to LLM, losing vision). VLMBatchedEngine passes ``for_vlm=True``;
      BatchedEngine / LLM loaders keep the default.
    - mlx-vlm MoE VLM sanitize patch when ``for_vlm`` is True and the
      checkpoint is a Qwen3.6 MoE VLM without declared MTP heads.
      Pre-converted mlx-lm exports ship ``switch_mlp`` weights; stock
      mlx-vlm ``sanitize`` unconditionally pops ``experts.gate_up_proj``
      and crashes with KeyError unless the mlx_vlm_mtp sanitize replacement
      is installed first. ``for_vlm=True`` is only passed by
      ``VLMBatchedEngine``, so no separate ``vision_config`` gate is needed.
    Safe to call repeatedly; the patches are idempotent.
    """
    from ..model_settings import validate_moe_expert_offload
    from ..oqh.loading import install_load_hook, require_native

    # Before any patch captures a model class's load_weights (see the Bonsai
    # note below). The hook only acts on weights that hold oQh tensors.
    install_load_hook()

    if model_settings is not None:
        validate_moe_expert_offload(
            {
                "moe_expert_offload_resident_fraction": getattr(
                    model_settings, "moe_expert_offload_resident_fraction", 0.25
                ),
                **{
                    key: getattr(model_settings, key, False)
                    for key in (
                        "moe_expert_offload_enabled",
                        "mtp_enabled",
                        "vlm_mtp_enabled",
                        "dflash_enabled",
                    )
                },
            },
            model_type=_config_model_type(model_name),
        )

    if getattr(model_settings, "moe_expert_offload_enabled", False):
        from ..patches.moe_offload_compat import moe_offload_compatibility

        supported, reason = moe_offload_compatibility(model_name)
        if not supported:
            raise ValueError(reason)

    # Reset the process-wide MTP flag so non-MTP-compatible models (or
    # models with mtp_enabled=False) are not polluted by a prior model
    # load that left the flag True.
    from ..patches.mlx_lm_mtp import set_mtp_active

    set_mtp_active(False)

    # Same for the mlx-vlm attach flag: the patched Qwen3.5 classes read it, also
    # in VLMs outside the MTP branch below (minicpmv4_7). Exports that declare
    # MTP heads without mtp.* weights (issue #1426) fail strict load if attached.
    has_mtp_weights = False
    if for_vlm:
        try:
            from ..patches.mlx_vlm_mtp import set_mtp_attach_enabled
        except Exception:
            pass
        else:
            has_mtp_weights = _checkpoint_has_mtp_weights(model_name)
            set_mtp_attach_enabled(has_mtp_weights)

    _patch_mlx_lm_load_config()

    # Machine-conditioned, model-independent: reroute sorted gather_qmm
    # around the defective M5 NAX kernels (issue #2267). Install is cheap
    # and self-gating — a canary at the first matching call decides
    # whether to intervene at all.
    from ..patches.m5_gather_qmm import apply_m5_gather_qmm_workaround

    if apply_m5_gather_qmm_workaround():
        logger.info("M5 sorted gather_qmm reroute installed (issue #2267)")

    # Model-independent: ArraysCache.extract lacks the None-slot guard its
    # filter/extend/merge siblings have; early-aborted requests on
    # CacheList(KVCache, ArraysCache) models crash without it.
    from ..patches.arrays_cache_extract import apply_arrays_cache_extract_guard

    apply_arrays_cache_extract_guard()

    from ..patches.batched_decode_qmm import apply_batched_decode_qmm_patch

    apply_batched_decode_qmm_patch()

    # Model-independent: unused ArraysCache padding metadata otherwise grows
    # lazy graphs until a long-lived BatchGenerator hits the Metal resource limit.
    apply_arrays_cache_metadata_patch()

    # Model-independent: honors yarn rope entries on every Qwen3.5-family
    # attention, whatever model loaded first.
    apply_qwen35_yarn_patch()
    set_context_window(model_name, getattr(model_settings, "max_context_window", None))

    # Model-independent: mlx-lm hybrid caches must combine left- and
    # right-padding constraints, and filtering an empty BatchKVCache must not
    # move its logical offset below zero.
    from ..patches.hybrid_batch_cache import apply_hybrid_batch_cache_fixes

    apply_hybrid_batch_cache_fixes()

    config_path = Path(model_name) / "config.json"
    if not config_path.exists():
        return
    try:
        config = json.loads(config_path.read_text())
    except Exception as e:
        logger.debug(
            "Could not read %s for pre-load patch dispatch: %s", config_path, e
        )
        return

    normalize_qwen35_text_config(config)
    require_native(config)

    # Bonsai t5 load patch must run FIRST — before any other patch that wraps
    # load_weights on a model subclass (e.g. mlx_vlm_mtp qwen35_vlm_runtime).
    # Those patches capture cls.load_weights as original_load_weights; if our
    # patch isn't already on nn.Module.load_weights at that point, the MTP
    # wrapper chain bypasses us entirely.
    quant_cfg = config.get("quantization") or {}
    quant_bits = quant_cfg.get("bits") if isinstance(quant_cfg, dict) else None
    # Ordinary 1-bit and 2-bit affine checkpoints run on stock MLX kernels.
    has_t5_weights = quant_bits == 2 and _checkpoint_has_t5_weights(model_name)
    if has_t5_weights:
        try:
            from ..patches.bonsai_t5_load import apply_bonsai_t5_load_patch
        except Exception as e:
            logger.debug("bonsai t5 load patch import failed: %s", e)
        else:
            if apply_bonsai_t5_load_patch():
                logger.info(
                    "Bonsai t5 load patch applied for %s "
                    "(t5 uint8 weights allowed past strict shape check)",
                    model_name,
                )

    model_type = config.get("model_type")
    if for_vlm and model_type in {"qwen3_5", "qwen3_5_moe", "qwen4_exp"}:
        from ..patches.qwen35_ssm_mask import apply_qwen35_ssm_mask_patch

        apply_qwen35_ssm_mask_patch()

    if for_vlm and model_type == "qwen3_5":
        from ..patches.mlx_vlm_qwen35_base_compat import (
            apply_mlx_vlm_qwen35_base_compat_patch,
            needs_base_compat,
        )

        if needs_base_compat(config) and apply_mlx_vlm_qwen35_base_compat_patch():
            logger.info(
                "Qwen3.5 base-checkpoint mlx-vlm compatibility patch applied for %s",
                model_name,
            )

    if for_vlm and model_type in {"moondream1", "moondream2"}:
        from ..patches.moondream2_compat import apply_moondream2_compat_patch

        if apply_moondream2_compat_patch():
            logger.info("Moondream2 compatibility patch applied for %s", model_name)

    if model_type == "deepseek_v41":
        from ..patches.deepseek_v41 import apply_patch

        apply_patch()
    if model_type == "ernie5_5_moe":
        apply_pooling_cache_support()
    if not for_vlm and model_type == "deepseek_v41":
        # Cluster ranks are mlx-lm servers; see the patch docstring.
        from ..patches.deepseek_v41_mlx_lm import apply_deepseek_v41_mlx_lm_patch

        if apply_deepseek_v41_mlx_lm_patch():
            logger.info("DeepSeek V4.1 mlx-lm registration applied for %s", model_name)
    if (
        isinstance(model_type, str)
        and model_type.startswith("deepseek_v4")
        and not model_type.startswith("deepseek_v41")
    ):
        from ..patches.deepseek_v4 import apply_deepseek_v4_patch

        if apply_deepseek_v4_patch():
            logger.info("DeepSeek V4 pre-load patch applied for %s", model_name)

    if model_type == "step3p7":
        from ..patches.step3p7 import apply_step3p7_patch

        if apply_step3p7_patch():
            logger.info("Step 3.7 pre-load patch applied for %s", model_name)

    if model_type in {"mimo_v2", "mimo_v2_flash"}:
        from ..patches.mimo_v2 import apply_mimo_v2_patch

        if apply_mimo_v2_patch():
            logger.info("MiMo V2 text pre-load patch applied for %s", model_name)

    if model_type == "bailing_hybrid":
        from ..patches.bailing_hybrid import apply_bailing_hybrid_patch

        if apply_bailing_hybrid_patch():
            logger.info("Ling 3.0 Flash pre-load patch applied for %s", model_name)

    if model_type == "raon1_mini":
        from ..patches.raon1_mini import apply_raon1_mini_patch

        if apply_raon1_mini_patch():
            logger.info("Raon-1 mini pre-load patch applied for %s", model_name)

    if model_type == "laguna":
        # MLX-LM dynamically imports the architecture and tokenizer-configured
        # parser during ``lm_load_compat``; register both before that load starts.
        from ..patches.laguna import apply_laguna_patch

        if apply_laguna_patch():
            logger.info("Laguna pre-load patch applied for %s", model_name)

    if model_type == "k2_horizon":
        from ..patches.k2_horizon import apply_k2_horizon_patch

        if apply_k2_horizon_patch():
            logger.info("K2 Horizon pre-load patch applied for %s", model_name)

    if model_type == "hy_v3":
        from ..patches.hy_v3 import apply_hy_v3_patch

        if apply_hy_v3_patch():
            logger.info("Hy3 pre-load patch applied for %s", model_name)

    if model_type in ("hy_v4_vl", "hy_v4_flash"):
        from ..patches.hy_v4 import apply_patch as apply_hy_v4_patch

        if apply_hy_v4_patch():
            logger.info("Hy4 pre-load patch applied for %s", model_name)

    # Cluster autoconfigure reads these guards from the source, so the types
    # are a literal here and not INKLING2_MODEL_TYPES.
    inkling2_types = {"inkling2", "inkling2_loop"}
    if model_type in inkling2_types:
        from ..patches.inkling2 import apply_inkling2_patch

        if apply_inkling2_patch():
            logger.info("Inkling 2 pre-load patch applied for %s", model_name)

    text_config = config.get("text_config")
    text_model_type = (
        text_config.get("model_type") if isinstance(text_config, dict) else None
    )
    if model_type == "llama4" or text_model_type == "llama4":
        from ..patches.llama4_attention import apply_llama4_attention_patch

        if apply_llama4_attention_patch():
            logger.info("Llama 4 attention patch applied for %s", model_name)

    if model_type == "glm_moe_dsa":
        from ..patches.glm_moe_dsa import apply_glm_moe_dsa_patch

        if apply_glm_moe_dsa_patch():
            logger.info("GLM MoE DSA pre-load patch applied for %s", model_name)
    minimax_m3_types = {"minimax_m3", "minimax_m3_vl"}
    if not for_vlm and (
        model_type in minimax_m3_types or text_model_type in minimax_m3_types
    ):
        # The mlx-lm side of the same model. A cluster rank is an
        # ``mlx_lm.server``, so without this it cannot resolve the model type at
        # all and MiniMax-M3 is unservable across Macs — see the patch docstring.
        from ..patches.minimax_m3_mlx_lm import apply_minimax_m3_mlx_lm_patch

        if apply_minimax_m3_mlx_lm_patch():
            logger.info("MiniMax-M3 mlx-lm registration applied for %s", model_name)

    if not for_vlm and model_type == "glm5_next":
        # Same reason as MiniMax-M3: cluster ranks are mlx-lm servers.
        from ..patches.glm5_next_mlx_lm import apply_glm5_next_mlx_lm_patch

        if apply_glm5_next_mlx_lm_patch():
            logger.info("GLM-5.3 mlx-lm registration applied for %s", model_name)

    if for_vlm and (
        model_type in minimax_m3_types or text_model_type in minimax_m3_types
    ):
        from ..patches.mlx_vlm_minimax_m3_compat import (
            apply_mlx_vlm_minimax_m3_compat_patch,
        )

        if apply_mlx_vlm_minimax_m3_compat_patch():
            logger.info(
                "MiniMax M3 mlx-vlm compatibility patch applied for %s",
                model_name,
            )

    if for_vlm and model_type == "unlimited-ocr":
        from ..patches.mlx_vlm_unlimited_ocr_compat import (
            apply_mlx_vlm_unlimited_ocr_compat_patch,
        )

        if apply_mlx_vlm_unlimited_ocr_compat_patch():
            logger.info(
                "Unlimited-OCR mlx-vlm compatibility patch applied for %s",
                model_name,
            )

    if for_vlm and model_type in ("inkling", "inkling_mm_model"):
        from ..patches.mlx_vlm_inkling_compat import (
            apply_mlx_vlm_inkling_compat_patch,
        )

        if apply_mlx_vlm_inkling_compat_patch():
            logger.info(
                "Inkling mlx-vlm compatibility patch applied for %s",
                model_name,
            )

    if for_vlm and model_type == "bailing_moe_v3_vl":
        from ..patches.mlx_vlm_bailing_moe_v3_vl_compat import (
            apply_mlx_vlm_bailing_moe_v3_vl_compat_patch,
        )

        if apply_mlx_vlm_bailing_moe_v3_vl_compat_patch():
            logger.info(
                "Ling 3.0 Flash VL mlx-vlm compatibility patch applied for %s",
                model_name,
            )

    if for_vlm and model_type == "muse_glimmer":
        from ..patches.mlx_vlm_muse_glimmer_compat import (
            apply_mlx_vlm_muse_glimmer_compat_patch,
        )

        if apply_mlx_vlm_muse_glimmer_compat_patch():
            logger.info(
                "Muse Glimmer mlx-vlm compatibility patch applied for %s",
                model_name,
            )

    if for_vlm and model_type == "minicpmv4_7":
        from ..patches.minicpm47 import (
            apply_minicpm47_serving_patch,
            validate_target_config,
        )

        validate_target_config(config)
        apply_minicpm47_serving_patch()

    if for_vlm and model_type == "qwen4_exp":
        from ..patches.mlx_vlm_qwen4_exp_compat import (
            apply_mlx_vlm_qwen4_exp_compat_patch,
            configure_qwen4_exp_runtime,
        )

        if apply_mlx_vlm_qwen4_exp_compat_patch():
            logger.info(
                "Qwen4-Exp mlx-vlm compatibility patch applied for %s",
                model_name,
            )
        mtp_requested = bool(
            model_settings is not None and getattr(model_settings, "mtp_enabled", False)
        )
        mtp_checkpoint_prefix = _checkpoint_qwen4_mtp_weight_prefix(model_name)
        mtp_active = mtp_requested and mtp_checkpoint_prefix is not None
        if mtp_requested and mtp_checkpoint_prefix is None:
            logger.warning(
                "Qwen4-Exp Lightning MTP was requested for %s, but no embedded "
                "MTP tensors were found",
                model_name,
            )

        from ..patches.mlx_lm_mtp import (
            apply_mlx_lm_mtp_patch,
            set_mtp_active,
            set_mtp_depth,
        )

        set_mtp_active(mtp_active)
        depth = (
            getattr(model_settings, "mtp_adaptive_max_depth", None)
            if model_settings is not None
            else None
        )
        fixed = getattr(model_settings, "mtp_fixed_depth", None)
        if fixed:
            set_mtp_depth(int(fixed), fixed=True)
        else:
            sidecar_depth = _qwen4_mtp_sidecar_draft_depth(model_name)
            set_mtp_depth(
                int(depth)
                if depth is not None
                else sidecar_depth
                if sidecar_depth is not None
                else 3
            )
        if mtp_active and not apply_mlx_lm_mtp_patch():
            logger.warning(
                "Qwen4-Exp Lightning MTP dispatch patch failed for %s; "
                "speculative decoding will remain inactive",
                model_name,
            )
            set_mtp_active(False)
            mtp_active = False
        configure_qwen4_exp_runtime(
            model_name,
            mode=(
                "mmap"
                if model_settings is not None
                and getattr(model_settings, "qwen4_ple_ssd_offload", False)
                else "resident"
                if model_settings is not None
                else None
            ),
            mtp_enabled=mtp_active,
        )

    if for_vlm and model_type == "glm5_next":
        from ..patches.mlx_vlm_glm5_next_compat import (
            apply_mlx_vlm_glm5_next_compat_patch,
        )

        if apply_mlx_vlm_glm5_next_compat_patch():
            logger.info(
                "GLM-5.3 mlx-vlm compatibility patch applied for %s",
                model_name,
            )

    # Apply the MTP patch whenever the model has MTP heads on a compatible
    # model_type — even when mtp_enabled is False. The patch is required
    # for *sanitize correctness*: stock mlx-lm Model.sanitize triggers a
    # +1 norm shift whenever it sees mtp.* keys (assuming a raw HF
    # checkpoint), which double-shifts an already-converted MLX model and
    # corrupts the output (garbage tokens). PR 990's sanitize gates the
    # shift on "unsanitized conv1d" instead.
    #
    # The batched DFlash drafter rides the Lightning MTP verify path, so its
    # patches are installed even when the checkpoint declares no MTP heads.
    dflash_batched = dflash_batched_supported(
        model_type, "vlm" if for_vlm else "batched"
    ) and dflash_batched_requested(model_settings, model_name)
    minimax_dspark = None
    if for_vlm and (
        model_type in minimax_m3_types or text_model_type in minimax_m3_types
    ):
        from ..patches.minimax_m3_dspark import bundled_dspark_path

        minimax_dspark = bundled_dspark_path(model_name)
    if model_type in inkling2_types:
        from ..patches.inkling2.dspark import bundled_inkling2_dspark_path

        # Inkling 2 bundles its DSpark draft as mtp.safetensors.
        minimax_dspark = bundled_inkling2_dspark_path(model_name)
    if _is_mtp_compatible(config, model_type) or dflash_batched or minimax_dspark:
        mtp_requested = bool(
            model_settings is not None and getattr(model_settings, "mtp_enabled", False)
        )
        # A VLM config can retain mtp_num_hidden_layers after conversion
        # stripped the actual head tensors. Keep the construction-time decode
        # flag off unless both the user toggle and persisted native head agree;
        # the independent attach flag below still binds real heads when decode
        # is disabled so strict mlx-vlm loading remains lossless.
        mtp_enabled = (
            (
                bool(mtp_requested and minimax_dspark)
                or _native_vlm_mtp_eligible(
                    config,
                    model_type,
                    model_settings,
                    has_mtp_weights=bool(has_mtp_weights),
                )
            )
            if for_vlm
            else mtp_requested
        )
        from ..patches.mlx_lm_mtp import (
            apply_mlx_lm_mtp_patch,
            set_mtp_active,
            set_mtp_depth,
        )

        if apply_mlx_lm_mtp_patch():
            set_mtp_active(mtp_enabled)
            # mtp_adaptive_max_depth is the MAX draft depth; an adaptive
            # controller picks 1..max per sequence from rolling accept/latency
            # estimates, so prose/chat settles at 1 and predictable text
            # climbs. mtp_fixed_depth skips the controller and drafts exactly
            # that many tokens every cycle. Note: depth >= 2
            # verify forwards route through the verify-shape qmm kernels
            # (M >= 3), whose numerics can diverge from the unrouted path at
            # bf16 tail-ULP level.
            depth = getattr(model_settings, "mtp_adaptive_max_depth", None)
            fixed = getattr(model_settings, "mtp_fixed_depth", None)
            if fixed:
                set_mtp_depth(int(fixed), fixed=True)
            elif (
                model_type == "qwen3_5"
                and (text_config or config).get("hidden_size") == 5120
                and (text_config or config).get("num_hidden_layers") == 64
            ):
                # Qwen 27B keeps an adaptive ceiling of at least four tokens.
                set_mtp_depth(max(4, int(depth or 4)))
            elif depth is not None:
                set_mtp_depth(int(depth))
            elif model_type.startswith(("qwen3_5", "qwen3_6")):
                sidecar_depth = _qwen35_mtp_sidecar_draft_depth(model_name)
                set_mtp_depth(
                    sidecar_depth
                    if sidecar_depth is not None
                    else 4
                    if model_type == "qwen3_5" and _nax_available()
                    else 3
                )
            elif model_type.startswith("nemotron_h"):
                # The stock nemotron_h head is depth-1 trained; the adaptive
                # controller's exploration costs ~10% throughput vs fixed
                # depth 1 on it.
                set_mtp_depth(1)
            elif model_type in ("gemma4", "gemma4_unified"):
                # The fused multi-row verify kernel keeps gemma4 global-layer
                # attention near-flat in L, so depths 4..8 are genuinely
                # competitive on predictable text (26B code hit 1.89x at d4+
                # vs 1.53x capped at 3); the controller still settles shallow
                # on low-accept content.
                set_mtp_depth(8)
            elif model_type in ("inkling", "inkling_mm_model"):
                # The checkpoint ships one MTP block per draft depth; cap
                # the chain at the shipped depth (8 on Inkling Small).
                mtp_cfg = config.get("mtp_config") or {}
                set_mtp_depth(int(mtp_cfg.get("num_nextn_predict_layers", 0) or 0) or 3)
            elif model_type == "qwen3_5" and _nax_available():
                # The M5 packed verify kernels keep a 5-row verify close to
                # a 4-row one on dense Qwen, so depth 4 pays there.
                set_mtp_depth(4)
            elif model_type in ("deepseek_v41", "ernie5_5_moe"):
                # DSpark drafts a whole dspark_block_size block per cycle.
                block = (text_config or config).get("dspark_block_size")
                set_mtp_depth(int(block) if block else 3)
            else:
                set_mtp_depth(3)
            if mtp_enabled:
                if minimax_dspark is not None:
                    backend = "bundled DSpark"
                elif _has_dspark_heads(config):
                    backend = "embedded DSpark"
                else:
                    backend = "Lightning MTP"
                # DSpark is declared in config only, so only Lightning MTP is probed.
                if backend == "Lightning MTP" and not _checkpoint_has_mtp_weights(
                    model_name
                ):
                    logger.warning(
                        "Lightning MTP is inactive for %s (model_type=%s): the "
                        "config declares MTP heads but the checkpoint has no MTP "
                        "weights",
                        model_name,
                        model_type,
                    )
                else:
                    logger.info(
                        "Speculative backend selected for %s: %s "
                        "(model_type=%s, active)",
                        model_name,
                        backend,
                        model_type,
                    )
            elif for_vlm and mtp_requested and not has_mtp_weights:
                logger.warning(
                    "Native VLM MTP requested for %s but no persisted MTP "
                    "weights were found; standard decode remains active",
                    model_name,
                )
            else:
                logger.debug(
                    "Native MTP patch applied for %s for sanitize correctness "
                    "(model has MTP heads but native decode is disabled)",
                    model_name,
                )

        # mlx-vlm side: only relevant when entering through VLMBatchedEngine
        # (e.g. ``qwen3_5_moe`` with vision_config). The mlx-lm patch alone
        # can't attach an MTP head to the mlx-vlm classes — apply the
        # parallel runtime patch so MTPModule is instantiated on
        # ``LanguageModel.__init__``.
        #
        # Applied regardless of ``mtp_enabled``: with MTP off, persisted
        # ``mtp.*`` weights still need a binding site on the language model
        # tree or mlx-vlm's strict load_weights fails with "parameters not
        # in model" (issue #1404). MTP decode invocation stays gated by
        # ``is_mtp_active()`` downstream, so MTP off + module attached
        # behaves identically to a stock no-MTP model at inference time
        # (with a small constant memory cost for the unused MTPModule).
        #
        # ``for_vlm=False`` skips this branch on BatchedEngine
        # paths so mlx-vlm classes are not touched when the load goes
        # through mlx-lm only.
        if for_vlm:
            try:
                from ..patches.mlx_vlm_mtp import (
                    apply_mlx_vlm_mtp_patch,
                    apply_mlx_vlm_mtp_runtime_patch,
                )
            except Exception:
                pass
            else:
                # Sanitize-preservation patch runs unconditionally: the
                # stock mlx-vlm Model.sanitize strips every ``mtp.*`` key,
                # so without this an MTP head with persisted weights would
                # load at random init (0% accept). When mtp.* weights are
                # absent the patch is a no-op on the affected paths.
                if apply_mlx_vlm_mtp_patch():
                    if mtp_enabled:
                        logger.info(
                            "mlx-vlm MTP sanitize patch applied for %s",
                            model_name,
                        )
                    else:
                        logger.debug(
                            "mlx-vlm MTP sanitize patch applied for %s "
                            "(mtp_enabled=False; allows persisted mtp.* "
                            "weights to bind)",
                            model_name,
                        )
                if apply_mlx_vlm_mtp_runtime_patch(model_type):
                    if not has_mtp_weights and _has_mtp_heads(config):
                        logger.info(
                            "mlx-vlm runtime MTP patch applied for %s "
                            "(config declares mtp heads but checkpoint "
                            "ships no mtp.* weights; MTPModule attachment "
                            "skipped to keep strict load_weights happy)",
                            model_name,
                        )
                    elif mtp_enabled:
                        logger.info(
                            "mlx-vlm runtime MTP patch applied for %s",
                            model_name,
                        )
                    else:
                        logger.debug(
                            "mlx-vlm runtime MTP patch applied for %s "
                            "(mtp_enabled=False; head attached for weight "
                            "load only)",
                            model_name,
                        )
    elif (
        model_type != "qwen4_exp"
        and model_settings is not None
        and getattr(model_settings, "mtp_enabled", False)
    ):
        logger.warning(
            "mtp_enabled=True for %s but model is incompatible "
            "(model_type=%r, mtp_heads=%s); MTP path will be inactive",
            model_name,
            model_type,
            _has_mtp_heads(config),
        )

    # Pre-converted mlx-lm Qwen3.6 MoE VLMs (e.g. mlx-community mxfp4) ship
    # switch_mlp weights under language_model.model.* and often declare
    # mtp_num_hidden_layers=0. The mlx_vlm_mtp sanitize replacement skips
    # unfuse when switch_mlp is already present; stock mlx-vlm sanitize
    # unconditionally pops experts.gate_up_proj and VLM load fails with
    # KeyError → LLM fallback (vision silently dropped, issue #1261). That
    # sanitize patch was previously only wired through _is_mtp_compatible
    # above; apply it here for non-MTP MoE VLMs. Runtime MTP patch stays in
    # the branch above.
    if (
        for_vlm
        and model_type
        and model_type.startswith("qwen3_5_moe")
        and not _is_mtp_compatible(config, model_type)
    ):
        try:
            from ..patches.mlx_vlm_mtp import apply_mlx_vlm_mtp_patch
        except Exception as e:
            logger.debug("qwen3_6 MoE VLM sanitize patch import failed: %s", e)
        else:
            if apply_mlx_vlm_mtp_patch():
                logger.debug(
                    "mlx-vlm qwen3_6 MoE VLM sanitize patch applied for %s "
                    "(no MTP heads; switch_mlp load correctness)",
                    model_name,
                )

    # mlx-vlm Qwen3.5-family GDN layers normalize q/k like the mlx-lm path.
    if for_vlm and (
        str(model_type or "").startswith("qwen3_5")
        or str(text_model_type or "").startswith("qwen3_5")
    ):
        try:
            from ..patches.qwen35_gdn_prework import apply_qwen35_vlm_qk_norm_patch
        except Exception as e:
            logger.warning("Qwen3.5 VLM q/k norm patch import failed: %s", e)
        else:
            apply_qwen35_vlm_qk_norm_patch()

    # qwen3_5_moe covers Qwen3.6 too (HF config sets model_type=qwen3_5_moe).
    # The nested-visual sanitize wrap remaps language_model.model.visual.*
    # to vision_tower.* for Qwen3.6's nested ViT layout. Wraps whichever
    # Model.sanitize is current (stock mlx-vlm or mlx_vlm_mtp runtime), so
    # the call has to land after apply_mlx_vlm_mtp_runtime_patch above.
    # VLM-only: mlx-lm paths never instantiate mlx-vlm classes,
    # so touching them there is just dead weight.
    if for_vlm and model_type and model_type.startswith("qwen3_5_moe"):
        try:
            from ..patches.qwen3_6_nested_visual import (
                apply_qwen3_6_nested_visual_patch,
            )
        except Exception as e:
            logger.debug("qwen3_6 nested-visual patch import failed: %s", e)
        else:
            if apply_qwen3_6_nested_visual_patch():
                logger.info(
                    "qwen3_6 nested-visual sanitize wrap applied for %s",
                    model_name,
                )


def _has_dspark_heads(config: dict) -> bool:
    """True for checkpoints with an embedded DSpark drafter."""
    cfgs = (config, config.get("text_config") or {})
    for cfg in cfgs:
        if int(cfg.get("dspark_block_size", 0) or 0) <= 0:
            continue
        target_ids = cfg.get("dspark_target_layer_ids") or ()
        if target_ids:
            return True
    return False


def _has_mtp_heads(config: dict) -> bool:
    """True iff the model config declares any MTP head layers."""
    if _has_dspark_heads(config):
        return True
    # Hy4 and Hy4-flash ship a DFly2 block drafter.
    if int(config.get("dfly_num_hidden_layers", 0) or 0) > 0:
        return True
    if int(config.get("mtp_num_hidden_layers", 0) or 0) > 0:
        return True
    if int(config.get("num_nextn_predict_layers", 0) or 0) > 0:
        return True
    text_cfg = config.get("text_config") or config.get("llm_config") or {}
    if int(text_cfg.get("mtp_num_hidden_layers", 0) or 0) > 0:
        return True
    if int(text_cfg.get("num_nextn_predict_layers", 0) or 0) > 0:
        return True
    # Inkling nests the head declaration under a top-level mtp_config.
    mtp_cfg = config.get("mtp_config") or {}
    return int(mtp_cfg.get("num_nextn_predict_layers", 0) or 0) > 0


_MTP_WEIGHT_PREFIXES = (
    "mtp.",
    "language_model.mtp.",
    "model.mtp.",
    "model.language_model.mtp.",
    "model.dfly_layers.",
    "language_model.dfly.",
)


def _nextn_weight_prefixes_from_config(config: dict) -> tuple[str, ...]:
    """Return every supported weight prefix for native nextn layers."""
    cfgs = (config, config.get("text_config") or {})
    n_mtp = max(int(c.get("num_nextn_predict_layers", 0) or 0) for c in cfgs)
    if n_mtp <= 0:
        return ()
    n_main = max(int(c.get("num_hidden_layers", 0) or 0) for c in cfgs)
    if n_main <= 0:
        return ()
    return tuple(
        prefix
        for i in range(n_mtp)
        for prefix in (
            f"model.layers.{n_main + i}.",
            f"language_model.model.layers.{n_main + i}.",
            f"model.language_model.layers.{n_main + i}.",
        )
    )


def _nextn_weight_prefixes(model_path: str | Path) -> tuple[str, ...]:
    """Weight-key prefixes for MTP layers stored as extra decoder layers.

    DeepSeek-V3-style checkpoints (GLM-5.2 among them) keep their MTP head
    as ``model.layers.<num_hidden_layers + i>.*`` rather than ``mtp.*``;
    the model patch's sanitize remaps them at load/convert time, so for
    detection purposes those layers count as MTP weights.
    """
    try:
        config = json.loads((Path(model_path) / "config.json").read_text())
    except Exception:
        return ()
    if config.get("model_type") == "qwen4_exp":
        # The dedicated Qwen4 runtime constructs a root-level MTP module and
        # can bind only the embedded mtp.* layouts. Extra nextn decoder layers
        # must not make generic callers report this checkpoint as compatible.
        return ()
    return _nextn_weight_prefixes_from_config(config)


def _checkpoint_weight_prefix(
    model_path: str | Path,
    prefixes: tuple[str, ...],
) -> str | None:
    """Return the first supported prefix present in a checkpoint."""
    p = Path(model_path)
    if not p.is_dir():
        return None

    index_path = p / "model.safetensors.index.json"
    if index_path.exists():
        try:
            data = json.loads(index_path.read_text())
            weight_map = data.get("weight_map") or {}
            for prefix in prefixes:
                if any(key.startswith(prefix) for key in weight_map):
                    return prefix
            return None
        except Exception as e:
            logger.debug("Failed to read %s for mtp weight scan: %s", index_path, e)

    shards = sorted(p.glob("*.safetensors"))
    if not shards:
        return None
    try:
        import safetensors
    except Exception as e:
        logger.debug("safetensors import failed for mtp weight scan: %s", e)
        return None

    for shard in shards:
        try:
            with safetensors.safe_open(str(shard), framework="numpy") as f:
                keys = tuple(f.keys())
                for prefix in prefixes:
                    if any(key.startswith(prefix) for key in keys):
                        return prefix
        except Exception as e:
            logger.debug("Failed to read %s header for mtp weight scan: %s", shard, e)
    return None


def _checkpoint_qwen4_mtp_weight_prefix(model_path: str | Path) -> str | None:
    """Return the Qwen4 MTP checkpoint layout supported by the runtime."""
    embedded_prefix = _checkpoint_weight_prefix(model_path, _MTP_WEIGHT_PREFIXES)
    if embedded_prefix is not None:
        return embedded_prefix

    sidecar_path = _qwen4_mtp_sidecar_path(model_path)
    if sidecar_path is None:
        return None
    sidecar_prefix = _checkpoint_weight_prefix(
        sidecar_path,
        ("fc_embedding.", "fc_hidden.", "layers."),
    )
    return "mtp/" if sidecar_prefix is not None else None


def _qwen4_mtp_sidecar_config(
    model_path: str | Path,
) -> tuple[Path, dict[str, Any]] | None:
    """Return the validated standalone Qwen4 Lightning MTP sidecar config."""
    return _qwen_mtp_sidecar_config(
        model_path,
        family="Qwen4",
        expected_model_type="qwen4_exp_mtp",
    )


def _qwen_mtp_sidecar_config(
    model_path: str | Path,
    *,
    family: str,
    expected_model_type: str,
) -> tuple[Path, dict[str, Any]] | None:
    """Return a validated standalone Qwen MTP sidecar config."""
    model_path = Path(model_path)
    sidecar_path = model_path / "mtp"
    config_path = sidecar_path / "config.json"
    if not config_path.is_file():
        return None
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        logger.debug(
            "Failed to read %s MTP sidecar config %s: %s",
            family,
            config_path,
            e,
        )
        return None
    if not isinstance(config, dict):
        logger.warning(
            "%s MTP sidecar config %s must contain an object",
            family,
            config_path,
        )
        return None
    if config.get("model_type") != expected_model_type:
        return None
    return sidecar_path, config


def _qwen4_mtp_sidecar_path(model_path: str | Path) -> Path | None:
    """Resolve a standalone Qwen4 Lightning MTP checkpoint directory."""
    sidecar = _qwen4_mtp_sidecar_config(model_path)
    return sidecar[0] if sidecar is not None else None


def _qwen4_mtp_sidecar_draft_depth(model_path: str | Path) -> int | None:
    """Map a Qwen4 MTP sidecar's verify block size to native draft depth."""
    sidecar = _qwen4_mtp_sidecar_config(model_path)
    return _qwen_mtp_sidecar_draft_depth(sidecar, family="Qwen4")


def _qwen35_mtp_sidecar_draft_depth(model_path: str | Path) -> int | None:
    """Map a Qwen3.5/3.6 MTP sidecar block size to native draft depth."""
    sidecar = _qwen_mtp_sidecar_config(
        model_path,
        family="Qwen3",
        expected_model_type="qwen3_5_mtp",
    )
    return _qwen_mtp_sidecar_draft_depth(sidecar, family="Qwen3")


def _qwen_mtp_sidecar_draft_depth(
    sidecar: tuple[Path, dict[str, Any]] | None,
    *,
    family: str,
) -> int | None:
    """Map a Qwen sidecar's verify block size to native draft depth."""
    if sidecar is None:
        return None

    sidecar_path, config = sidecar
    config_path = sidecar_path / "config.json"
    block_size = config.get("block_size")
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, int)
        or block_size < 2
    ):
        logger.warning(
            "%s MTP sidecar config %s has invalid block_size=%r; "
            "using the native default draft depth",
            family,
            config_path,
            block_size,
        )
        return None
    return block_size - 1


def _checkpoint_has_mtp_weights(model_path: str | Path) -> bool:
    """True iff the checkpoint at *model_path* ships any MTP weight tensor.

    Matches both the ``mtp.*`` naming and compatible nextn layouts (extra
    decoder layers past ``num_hidden_layers``, see ``_nextn_weight_prefixes``).
    Qwen4-Exp is intentionally restricted to ``mtp.*`` because its dedicated
    runtime cannot bind native nextn layers.

    Some Qwen3.6 MoE VLM exports declare ``mtp_num_hidden_layers > 0`` in
    ``config.json`` but strip the MTP weights during conversion (e.g.
    ``unsloth/Qwen3.6-35B-A3B-UD-MLX-*bit``). Attaching ``MTPModule`` for
    such a checkpoint causes mlx-vlm's strict ``load_weights`` to fail with
    "Missing N parameters: language_model.mtp.*", the engine falls back to
    LLM, and vision is silently dropped (issue #1426).

    Reads ``model.safetensors.index.json`` when present (no shard I/O).
    Falls back to safetensors metadata headers, including MiMo's separate
    ``mtp/model_mtp.safetensors`` sidecar. If neither contains MTP weights,
    callers skip attaching the MTP module.
    """
    from ..model_classification import is_nemotron_omni

    config_path = Path(model_path) / "config.json"
    if is_nemotron_omni(_config_model_type(model_path)):
        config = json.loads(config_path.read_text())
        if config.get("omlx_mtp") is not None:
            from ..patches.nemotron_omni_quantization import native_mtp_sidecar

            return native_mtp_sidecar(model_path, config) is not None
    if _checkpoint_qwen4_mtp_weight_prefix(model_path) is not None:
        return True
    prefixes = _MTP_WEIGHT_PREFIXES + _nextn_weight_prefixes(model_path)
    if _checkpoint_weight_prefix(model_path, prefixes) is not None:
        return True
    return _checkpoint_weight_prefix(Path(model_path) / "mtp", prefixes) is not None


# Model types whose engine runs DFlash as a block drafter, by engine type.
_DFLASH_BATCHED_MODEL_TYPES = {
    "vlm": (
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4_exp",
        "minicpmv4_7",
        "glm5_next",
        "gemma4",
        "gemma4_unified",
        "muse_glimmer",
    ),
    "batched": (
        "qwen3_5",
        "qwen3_5_moe",
        "qwen3",
        "qwen3_moe",
        "laguna",
        "mimo_v2",
        "mimo_v2_flash",
    ),
}


def dflash_batched_supported(model_type: str | None, engine_type: str | None) -> bool:
    """True when DFlash runs as a block drafter inside the batched engine."""
    return model_type in _DFLASH_BATCHED_MODEL_TYPES.get(engine_type or "", ())


def dflash_compatibility(
    model_type: str | None, engine_type: str | None
) -> tuple[bool, str]:
    """``(supported, reason)`` for the admin DFlash toggle."""
    if dflash_batched_supported(model_type, engine_type):
        return True, ""
    return False, (
        "DFlash supports Qwen3, Qwen3.5/3.6, Qwen3.8 Flash Next, Laguna, MiMo V2, "
        "GLM-5.3, Gemma 4, "
        "Muse Glimmer and MiniCPM-V 4.7 models "
        f"(model_type='{model_type or ''}', "
        f"engine='{engine_type}')"
    )


def bundled_dflash_draft(model_path: str | Path | None) -> str | None:
    """A DFlash draft shipped inside the target checkpoint (MiMo's ``dflash/``)."""
    if not model_path:
        return None
    path = Path(model_path) / "dflash"
    if (path / "config.json").is_file() and any(path.glob("*.safetensors")):
        return str(path)
    return None


def dflash_draft_for(
    model_settings: Any | None, model_path: str | Path | None
) -> str | None:
    """The configured DFlash draft, else one bundled with the target."""
    if model_settings is None or not getattr(model_settings, "dflash_enabled", False):
        return None
    configured = getattr(model_settings, "dflash_draft_model", None)
    if configured and configured.startswith("~"):
        configured = str(Path(configured).expanduser())
    return configured or bundled_dflash_draft(model_path)


def dflash_batched_requested(
    model_settings: Any | None, model_path: str | Path | None = None
) -> bool:
    return dflash_draft_for(model_settings, model_path) is not None


def _nax_available() -> bool:
    try:
        from ..custom_kernels.nax import is_nax_available
    except ImportError:
        return False
    return bool(is_nax_available())


def _native_vlm_mtp_eligible(
    config: dict,
    model_type: str | None,
    model_settings: Any | None,
    *,
    has_mtp_weights: bool,
) -> bool:
    """True iff a VLM load may enable native-head MTP decode.

    Head attachment is intentionally a separate decision: mlx-vlm must bind
    persisted ``mtp.*`` tensors even when decode is disabled. This predicate
    controls only BatchGenerator draft+verify activation.
    """
    return bool(
        model_settings is not None
        and getattr(model_settings, "mtp_enabled", False)
        and has_mtp_weights
        and _is_mtp_compatible(config, model_type)
    )


def _is_mtp_compatible(config: dict, model_type: str | None) -> bool:
    """Decide whether the Lightning MTP patch can be applied to this model.

    Supports Qwen3.5/3.6 (mlx-lm PR 990), DeepSeek-V4-Flash (Blaizzy/mlx-lm
    fork PR 15), MiMo V2/2.6 Flash, GLM-5.2 (glm_moe_dsa), Nemotron-H hybrids
    (nemotron_h), Ling 3.x Flash (bailing_hybrid) and Gemma 4 merged-assistant
    checkpoints (gemma4 and gemma4_unified, VLM path only). The model also has
    to declare MTP heads in the config; otherwise the patch is a no-op.
    """
    if not _has_mtp_heads(config):
        return False
    if not model_type:
        return False
    from ..model_classification import is_nemotron_omni

    if is_nemotron_omni(model_type):
        return True
    return (
        model_type.startswith("qwen3_5")
        or model_type.startswith("qwen3_6")
        or model_type.startswith("deepseek_v4")
        or model_type in ("mimo_v2", "mimo_v2_flash")
        or model_type.startswith("nemotron_h")
        or model_type == "glm_moe_dsa"
        or model_type == "glm5_next"
        or model_type in ("gemma4", "gemma4_unified")
        or model_type in ("inkling", "inkling_mm_model")
        or model_type == "step3p7"
        or model_type == "bailing_hybrid"
        or model_type in ("hy_v4_vl", "hy_v4_flash")
        or model_type == "ernie5_5_moe"
    )


def lightning_mtp_supported(model_path: str | Path) -> bool:
    """Whether the Lightning MTP toggle accepts this checkpoint.

    Same gates as the admin toggle: not paroquant, MTP heads on a supported
    model type (Qwen4-Exp uses its own runtime), and MTP tensors in the weights.
    """
    try:
        config = json.loads((Path(model_path) / "config.json").read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict):
        return False
    quantization = config.get("quantization_config") or {}
    if str(quantization.get("quant_method") or "").lower() == "paroquant":
        return False
    model_type = config.get("model_type")
    if model_type in INKLING2_MODEL_TYPES:
        from ..patches.inkling2.dspark import bundled_inkling2_dspark_path

        return bundled_inkling2_dspark_path(model_path) is not None
    if model_type == "qwen4_exp":
        if not _has_mtp_heads(config):
            return False
    elif not _is_mtp_compatible(config, model_type):
        return False
    return _checkpoint_has_mtp_weights(model_path)


def mimo_mtp_sidecar_config(model_name: str | Path) -> dict[str, str] | None:
    """Model-config override that loads ``<model>/mtp/model_mtp.safetensors``.

    MiMo V2 MLX conversions usually drop the next-token-prediction layers;
    the upstream ``model_mtp.safetensors`` placed under ``mtp/`` restores
    Lightning MTP decoding (``mimo_v2`` sanitize splits and dequantizes it).
    """
    mtp_sidecar = Path(model_name).expanduser() / "mtp" / "model_mtp.safetensors"
    if not mtp_sidecar.is_file():
        return None
    logger.info("Loading MiMo MTP sidecar from %s", mtp_sidecar)
    return {"omlx_mtp_sidecar": str(mtp_sidecar)}


def load_text_model(
    model_name: str,
    tokenizer_config: dict[str, Any] | None = None,
    model_settings: Any | None = None,
):
    """Load an LLM model/tokenizer pair via mlx-lm."""
    maybe_apply_pre_load_patches(model_name, model_settings=model_settings)
    trust_remote_code = (
        bool(getattr(model_settings, "trust_remote_code", False))
        if model_settings is not None
        else False
    )
    load_kwargs = {}
    sidecar_config = mimo_mtp_sidecar_config(model_name)
    if sidecar_config is not None:
        load_kwargs["model_config"] = sidecar_config
    return lm_load_compat(
        model_name,
        tokenizer_config=tokenizer_config,
        trust_remote_code=trust_remote_code,
        **load_kwargs,
    )


def materialize_lazy_state(model: Any) -> None:
    """Force-evaluate every mx.array in the model tree on the loader thread.

    mlx-vlm's load() runs `mx.eval(model.language_model.parameters())`, which
    leaves frozen buffers (RoPE freqs and similar) plus sibling sub-trees
    (vision_tower, audio_tower) as lazy arrays bound to the loader thread's
    default stream. When a different thread (e.g. an EngineCore per-engine
    executor introduced in #1304) later runs forward, mx.eval hits "no
    Stream(gpu, X) in current thread" because those lazy ops target a stream
    that only exists on the loader thread. Materializing the whole tree here
    makes every leaf array safe to read from any thread afterwards.
    """
    arrays = [v for _, v in tree_flatten(model) if isinstance(v, mx.array)]

    # tree_flatten only descends Module/list/dict containers and skips
    # underscore-prefixed attributes. Lazy arrays held by plain helper
    # objects hung off modules (e.g. mlx-vlm's PixtralRotaryEmbedding, a
    # non-Module class whose inv_freq is built at construction time) stay
    # invisible to it and keep their loader-thread stream binding. Scan one
    # attribute level below every module for such containers as well.
    def _scan_plain_object(obj: Any) -> None:
        for attr in vars(obj).values():
            if isinstance(attr, mx.array):
                arrays.append(attr)

    modules = model.modules() if hasattr(model, "modules") else []
    for module in modules:
        # nn.Module splits attribute storage: arrays and containers live in
        # the Module's dict payload (where tree_flatten skips underscore
        # keys), while plain helper objects land in the instance __dict__.
        values = list(vars(module).values())
        if isinstance(module, dict):
            values.extend(dict.values(module))
        for value in values:
            if isinstance(value, mx.array):
                arrays.append(value)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if not isinstance(item, (nn.Module, mx.array)) and hasattr(
                        item, "__dict__"
                    ):
                        _scan_plain_object(item)
            elif not isinstance(value, (nn.Module, dict)) and hasattr(
                value, "__dict__"
            ):
                _scan_plain_object(value)

    if arrays:
        # Evaluate in bounded chunks rather than one mx.eval(arrays). A single
        # eval over the whole parameter tree submits one Metal command buffer
        # spanning every array; on a multi-hundred-GB checkpoint (e.g. the raw
        # BF16 Qwen3.8-Flash-Next base, ~336 GB / 1676 arrays) that buffer
        # exceeds the GPU command-buffer watchdog and aborts the process with
        # "[METAL] Command buffer execution failed: Caused GPU Timeout Error
        # (kIOGPUCommandBufferCallbackErrorTimeout)". Chunking bounds each
        # command buffer; small models see only a handful of chunks. See #3179.
        for start in range(0, len(arrays), _MATERIALIZE_EVAL_CHUNK):
            mx.eval(arrays[start : start + _MATERIALIZE_EVAL_CHUNK])


def checkpoint_has_bf16_leaves(model_path: str) -> bool:
    """Whether the checkpoint on disk still carries bfloat16 tensors.

    The fp16 activation recast only has work to do when it does: a checkpoint
    already stored in float16 makes the toggle a no-op, so the admin UI uses
    this to gate it out. Reads only the safetensors headers (a few KB each) and
    stops at the first bfloat16 tensor.
    """
    if not model_path:
        return False
    try:
        shards = sorted(Path(model_path).glob("*.safetensors"))
    except OSError:
        return False
    for shard in shards:
        try:
            with open(shard, "rb") as handle:
                header_len = int.from_bytes(handle.read(8), "little")
                # A non-safetensors file, such as a git-lfs pointer, reads as a
                # huge length.
                if header_len > shard.stat().st_size:
                    continue
                header = json.loads(handle.read(header_len))
        except (OSError, ValueError):
            continue
        if not isinstance(header, dict):
            continue
        for name, spec in header.items():
            if (
                name != "__metadata__"
                and isinstance(spec, dict)
                and spec.get("dtype") == "BF16"
            ):
                return True
    return False


def cast_bf16_params_to_fp16(model: Any) -> int:
    """Recast every bfloat16 parameter of a loaded model to float16.

    M1/M2 GPUs emulate bfloat16 but run float16 natively. The activation dtype
    follows the non-quantized leaves (scales, biases, norms, embeddings), so
    recasting them moves the forward onto the native path. Quantized U32
    payloads are untouched.

    A value outside the float16 range raises ValueError before any leaf
    changes. Leaves are then swapped one chunk at a time, so peak memory grows
    by one chunk instead of a second copy of every bfloat16 leaf.

    Returns the number of tensors recast.
    """
    pending = [
        (key, value)
        for key, value in tree_flatten(model.parameters())
        if isinstance(value, mx.array) and value.dtype == mx.bfloat16
    ]
    count = len(pending)
    fp16_max = mx.finfo(mx.float16).max
    # Reductions only, so this pass allocates no tensor-sized temporaries.
    for start in range(0, count, _MATERIALIZE_EVAL_CHUNK):
        bounds = [
            bound
            for _, value in pending[start : start + _MATERIALIZE_EVAL_CHUNK]
            for bound in (mx.max(value), mx.min(value))
        ]
        mx.eval(bounds)
        if any(abs(bound.item()) > fp16_max for bound in bounds):
            raise ValueError("a bfloat16 tensor exceeds the float16 range")
    while pending:
        # Rebinding ``pending`` drops the previous chunk's bfloat16 originals.
        chunk = pending[:_MATERIALIZE_EVAL_CHUNK]
        pending = pending[_MATERIALIZE_EVAL_CHUNK:]
        converted = [(key, value.astype(mx.float16)) for key, value in chunk]
        mx.eval([value for _, value in converted])
        # mx.eval returns once the float16 copies are ready, but the command
        # buffer's completion handler still holds the bfloat16 inputs; wait
        # for it so they are freed before the next chunk allocates.
        mx.synchronize()
        model.update(tree_unflatten(converted))
        del chunk, converted
    if count:
        # Read by numerics_revision_for_model so bfloat16 KV blocks are not reused.
        model._omlx_fp16_recast = True
    return count


def apply_activation_fp16(model: Any, model_settings: Any = None) -> None:
    """Run the float16 recast when the model settings enable it."""
    if not getattr(model_settings, "activation_fp16_enabled", False):
        return
    try:
        recast = cast_bf16_params_to_fp16(model)
    except Exception:
        logger.warning(
            "fp16 activation recast failed; staying on bfloat16", exc_info=True
        )
        return
    if recast:
        logger.info("activation dtype: bfloat16 -> float16 (%d tensors)", recast)
    else:
        logger.info("activation dtype: no bfloat16 leaves; nothing to recast")


def apply_post_load_transforms(model: Any, model_settings: Any = None) -> Any:
    """Apply optional post-load model transforms based on settings.

    Currently supports:
    - Bonsai t5: free unused bias tensors (the symmetric t5 kernels never
      read them; the repacked safetensors carries them for format compat)
    - IndexCache: skip redundant indexer computation in DSA layers

    Args:
        model: A loaded mlx-lm model instance.
        model_settings: A ModelSettings instance (or None).

    Returns:
        The (possibly patched) model.
    """
    # t5 bias recovery for text-engine loads (~420 MB on Bonsai-27B).
    # VLMBatchedEngine calls free_t5_biases explicitly; this covers the
    # BatchedEngine / LLM path, and is a no-op for non-t5 models.
    try:
        from ..patches.bonsai_t5_load import free_t5_biases

        freed = free_t5_biases(model)
        if freed > 0:
            logger.info("t5 bias tensors freed: %.0f MB recovered", freed / 1e6)
    except Exception:
        logger.debug("t5 bias free skipped", exc_info=True)

    if model_settings is None:
        return model

    index_cache_freq = getattr(model_settings, "index_cache_freq", None)
    if index_cache_freq is not None and index_cache_freq >= 2:
        from ..patches.index_cache import apply_index_cache

        applied = apply_index_cache(model, index_cache_freq)
        if applied:
            logger.info(f"IndexCache applied: freq={index_cache_freq}")

    apply_loopcd(model, model_settings)
    return model


def maybe_load_custom_quantization(
    model_name: str,
    *,
    is_vlm: bool,
) -> tuple[Any, Any] | None:
    """Load models that require a custom upstream quantization loader.

    Returns ``None`` when the model does not declare a known custom
    quantization method. The custom loaders (e.g. paroquant) handle
    their own tokenizer/processor wiring, so omlx's tokenizer_config
    and trust_remote_code are not forwarded.
    """
    config_path = Path(model_name) / "config.json"
    if not config_path.exists():
        return None

    try:
        config = json.loads(config_path.read_text())
    except Exception as e:
        logger.debug(
            "Could not read %s for custom quantization dispatch: %s",
            config_path,
            e,
        )
        return None

    quant_config = config.get("quantization_config")
    quant_method = quant_config.get("quant_method") if quant_config else None

    if not quant_method:
        return None

    if quant_method.lower() == "compressed-tensors":
        from ..patches import qwen38_modelopt_mixed

        if qwen38_modelopt_mixed.is_supported_config(config):
            if not is_vlm:
                raise ValueError(
                    "The supported Qwen3.8 ModelOpt mixed checkpoint is a VLM; "
                    "refusing the text-only fallback loader"
                )
            return qwen38_modelopt_mixed.load(model_name)

    if quant_method.lower() == "paroquant":
        try:
            from paroquant.inference.backends.mlx.load import load as paro_load
        except ImportError as e:
            raise ImportError(
                "This model uses ParoQuant. Install it separately with: "
                'pip install "paroquant[mlx]"'
            ) from e

        model, processor, loaded_is_vlm = paro_load(model_name, force_text=not is_vlm)
        if is_vlm and not loaded_is_vlm:
            raise ValueError(
                "ParoQuant loader returned a text-only model for VLM load: "
                f"{model_name}"
            )
    else:
        # The quant method may be already supported by mlx-lm; simply return None.
        return None

    return model, processor
