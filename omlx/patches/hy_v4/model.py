# SPDX-License-Identifier: Apache-2.0
"""mlx-vlm model module for Hy4 (``hy_v4_vl``) and Hy4-flash (``hy_v4_flash``).

Registered as ``mlx_vlm.models.hy_v4_vl`` and ``mlx_vlm.models.hy_v4_flash``.
Image features replace the image placeholder slots of the prompt embeddings;
the prompt's rotary positions come from ``rope_index``. The DFly drafter is
attached as ``language_model.dfly`` when the checkpoint ships it.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_vlm.models.base import InputEmbeddingsFeatures

from ..mlx_lm_mtp import get_mtp_depth, is_mtp_active, is_mtp_depth_fixed
from .config import ModelConfig, TextConfig, VisionConfig
from .dfly import DFlyConfig, DFlyModel
from .language import LanguageModel
from .rope import rope_index
from .vision import VisionModel, grid_rows

__all__ = [
    "Model",
    "ModelConfig",
    "TextConfig",
    "VisionConfig",
    "LanguageModel",
    "VisionModel",
]

_FP8_BLOCK = 128
_SKIPPED_PREFIXES = (
    "visual.",
    "model.mtp_layers.",
)
_VISION_PREFIX = "vit."
_DFLY_PREFIX = "model.dfly_layers."
_DFLY_CONFIDENCE_PREFIX = _DFLY_PREFIX + "confidence_head."
_MLX_DFLY_PREFIX = "language_model.dfly."
_EXPERT_NAMES = ("gate_proj", "up_proj", "down_proj")
_DFLY_FFN_RATIO = 3
_DFLY_CORRECTION_GROUP = 128
_DFLY_CORRECTION_PROJECTIONS = (*_EXPERT_NAMES, "out_proj")
_FLOAT_DTYPES = (mx.bfloat16, mx.float16, mx.float32)
# oQ's streaming discovery supplies logical safetensors dtype names.
_DFLY_DENSE_DTYPES = (*_FLOAT_DTYPES, "BF16", "F16", "F32")


# Float tensors oQ keeps at their checkpoint precision (FP32): the
# hyper-connection mixes, attention sinks, the router bias and the compressed
# indexer's key pooling.
_FP32_KEYS = (
    ".hc_attn_layer.",
    ".hc_mlp_layer.",
    ".hc_head.",
    "learnable_sink_param",
    "e_score_correction_bias",
    ".compressed_indexer.",
)


def cast_predicate(key: str) -> bool:
    """Whether oQ may cast this float tensor to the model dtype."""
    return not any(part in key for part in _FP32_KEYS)


def dequantize_block_fp8(weight: mx.array, scale: mx.array) -> mx.array:
    """E4M3 bytes [..., R, C] times a [..., ceil(R/128), ceil(C/128)] scale grid."""
    *lead, rows, cols = weight.shape
    pad_r, pad_c = (-rows) % _FP8_BLOCK, (-cols) % _FP8_BLOCK
    w = mx.from_fp8(weight, dtype=mx.float32)
    if pad_r or pad_c:
        w = mx.pad(w, [(0, 0)] * len(lead) + [(0, pad_r), (0, pad_c)])
    w = w.reshape(
        *lead,
        (rows + pad_r) // _FP8_BLOCK,
        _FP8_BLOCK,
        (cols + pad_c) // _FP8_BLOCK,
        _FP8_BLOCK,
    )
    w = w * scale.astype(mx.float32)[..., :, None, :, None]
    w = w.reshape(*lead, rows + pad_r, cols + pad_c)[..., :rows, :cols]
    return w.astype(mx.bfloat16)


def _fp8_scale_base(key: str) -> str | None:
    if key.endswith("_scale_inv"):
        return key[: -len("_scale_inv")]
    if key.endswith(".weight_scale"):
        return key[: -len("_scale")]
    return None


def _sanitize_experts(weights, layer, args, mxfp8):
    prefix = f"model.layers.{layer}.mlp"
    fused = weights.pop(f"{prefix}.experts.gate_up_proj", None)
    if fused is not None:
        mid = fused.shape[-2] // 2
        parts = {
            "gate_proj": fused[:, :mid],
            "up_proj": fused[:, mid:],
            "down_proj": weights.pop(f"{prefix}.experts.down_proj"),
        }
    elif f"{prefix}.experts.0.gate_proj.weight" in weights:
        parts = {
            name: mx.stack(
                [
                    weights.pop(f"{prefix}.experts.{e}.{name}.weight")
                    for e in range(args.n_routed_experts)
                ]
            )
            for name in _EXPERT_NAMES
        }
    else:
        return
    for name, w in parts.items():
        target = f"{prefix}.switch_mlp.{name}"
        if mxfp8:
            packed, scales = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")
            weights[f"{target}.weight"] = packed
            weights[f"{target}.scales"] = scales
        else:
            weights[f"{target}.weight"] = w


def _split_kv_b(weights, layer, args, prefix=None, dims=None):
    prefix = prefix or f"model.layers.{layer}.self_attn"
    w = weights.pop(f"{prefix}.kv_b_proj.weight", None)
    if w is None:
        return
    heads, nope, _, value = dims or args.head_dims(layer)
    w = w.reshape(heads, nope + value, args.kv_lora_rank)
    weights[f"{prefix}.embed_q.weight"] = mx.contiguous(w[:, :nope, :].swapaxes(-1, -2))
    weights[f"{prefix}.unembed_out.weight"] = mx.contiguous(w[:, nope:, :])


def _has_native_dfly(config: ModelConfig) -> bool:
    return (
        config.dfly_sample_from_anchor
        or config.dfly_mtp_fusion == "fuse012"
        or (config.dfly_mtp_fusion is None and config.dfly_use_mtp_fuse012)
        or config.dfly_enable_logit_correction
        or config.dfly_has_own_lm_head
    )


def _dfly_config(config: ModelConfig) -> DFlyConfig:
    text = config.text_config
    cfg = DFlyConfig.from_model(
        config, _DFLY_FFN_RATIO * text.hidden_size, post_proj_norm=text.is_flash
    )
    # Legacy DFly2 loads and converted checkpoints omitted these unused weights.
    if not _has_native_dfly(config):
        cfg.enable_confidence_head = False
    return cfg


def _detach_dfly(lm):
    if isinstance(lm, nn.Module) and "dfly" in lm:
        lm.configure_mtp(False)
        for layer in lm.layers:
            layer.self_attn._captured_topk = None
        lm._dfly_cache = None
        del lm["dfly"]


def _check_dfly_scale(key, scale, shape):
    if scale.shape != shape or scale.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"{key} must be a floating scale of shape {shape}")
    if not mx.all(mx.isfinite(scale) & (scale >= 0)).item():
        raise ValueError(f"{key} must contain finite nonnegative scales")


def _decode_dfly_fp8(weights, prefix):
    for key in list(weights):
        base = _fp8_scale_base(key)
        if base is None:
            continue
        weight = weights.get(base)
        if (
            weight is None
            or weight.ndim != 2
            or weight.dtype != mx.uint8
            or (base == prefix + "lm_head.weight" and key != base + "_scale")
        ):
            raise ValueError(f"{base} has an unsupported or duplicate FP8 scale: {key}")
        grid = tuple((n + _FP8_BLOCK - 1) // _FP8_BLOCK for n in weight.shape)
        _check_dfly_scale(key, weights[key], grid)
        weights[base] = dequantize_block_fp8(weight, weights.pop(key))


def _prepare_dfly_correction(weights, base, shape, converted):
    key = base + "weight"
    scales, biases = base + "scales", base + "biases"
    packed, scale, meta = (
        base + suffix for suffix in ("weight_packed", "weight_scale", "weight_shape")
    )
    raw = packed in weights or meta in weights
    if not raw and scales not in weights and biases not in weights:
        return False
    rows, cols = shape
    group = _DFLY_CORRECTION_GROUP
    if cols % group:
        raise ValueError(f"{base} has a partial INT4 group at input width {cols}")
    storage_shape = (rows, cols // 8)
    scale_shape = (rows, cols // group)
    if raw:
        if (
            converted
            or not all(k in weights for k in (packed, scale, meta))
            or any(k in weights for k in (key, scales, biases, key + "_scale_inv"))
        ):
            raise ValueError(f"{base} has incomplete or conflicting packed INT4 weights")
        logical = weights[meta]
        if (
            logical.shape != (2,)
            or logical.dtype != mx.int64
            or tuple(logical.tolist()) != shape
        ):
            raise ValueError(f"{meta} must be int64 and describe logical shape {shape}")
        word = weights[packed]
        if word.dtype != mx.int32 or word.shape != storage_shape:
            raise ValueError(f"{packed} must be int32 with shape {storage_shape}")
        weights[key] = weights.pop(packed).view(mx.uint32)
        weights[scales] = weights.pop(scale)
        del weights[meta]
    else:
        if not all(k in weights for k in (key, scales, biases)):
            raise ValueError(f"{base} requires an affine INT4 weight/scales/biases triplet")
        word = weights[key]
        if word.dtype != mx.uint32 or word.shape != storage_shape:
            raise ValueError(f"{key} must be uint32 with shape {storage_shape}")
    _check_dfly_scale(scales, weights[scales], scale_shape)
    # Compressed-tensors uses offset-binary nibbles (signed value = code - 8).
    offset = -8 * weights[scales]
    if raw:
        if not mx.all(mx.isfinite(offset)).item():
            raise ValueError(f"{scales} produce non-finite affine offsets")
        weights[biases] = offset
    else:
        bias = weights[biases]
        if (
            bias.shape != scale_shape
            or bias.dtype != weights[scales].dtype
            or not mx.all(mx.isfinite(bias) & (bias == offset)).item()
        ):
            raise ValueError(f"{biases} must be finite symmetric INT4 offsets")
    return True


def _native_dfly_shapes(args, cfg, dims, converted):
    d, width = args.hidden_size, cfg.ffn_width
    q_rank, kv_rank = args.q_lora_rank, args.kv_lora_rank
    heads, nope, rope, value = dims
    layer = {
        "input_layernorm.weight": (d,),
        "post_attention_layernorm.weight": (d,),
        "mlp.gate_proj.weight": (width, d),
        "mlp.up_proj.weight": (width, d),
        "mlp.down_proj.weight": (d, width),
        "self_attn.q_a_proj.weight": (q_rank, d),
        "self_attn.q_a_layernorm.weight": (q_rank,),
        "self_attn.q_b_proj.weight": (heads * (nope + rope), q_rank),
        "self_attn.kv_a_proj_with_mqa.weight": (kv_rank + rope, d),
        "self_attn.kv_a_layernorm.weight": (kv_rank,),
        "self_attn.kv_b_proj.weight": (heads * (nope + value), kv_rank),
        "self_attn.learnable_sink_param": (heads,),
        "self_attn.linear_gate.weight": (heads * value, d),
        "self_attn.o_proj.weight": (d, heads * value),
    }
    if cfg.post_proj_norm:
        layer["self_attn.post_proj_norm.weight"] = (d,)
    if converted:
        del layer["self_attn.kv_b_proj.weight"]
        layer["self_attn.embed_q.weight"] = (heads, kv_rank, nope)
        layer["self_attn.unembed_out.weight"] = (heads, value, kv_rank)

    expected = {
        "final_norm.weight": (d,),
        "mtp_fusion.eh_proj.weight": (d, 2 * d),
        "mtp_fusion.enorm.weight": (d,),
        "mtp_fusion.hnorm.weight": (d,),
        "mtp_fusion.gate": (d,),
    }
    if cfg.use_mtp_fuse012:
        expected["mtp_fusion.gate1"] = expected["mtp_fusion.gate2"] = (d,)
    if cfg.has_own_lm_head:
        expected["lm_head.weight"] = (args.vocab_size, d)
    if cfg.enable_hidden_correction:
        width = cfg.hidden_correction_intermediate_size or d
        expected.update(
            {
                "hidden_correction.hidden_norm.weight": (d,),
                "hidden_correction.embed_norm.weight": (d,),
                "hidden_correction.gate_proj.weight": (width, 2 * d),
                "hidden_correction.up_proj.weight": (width, 2 * d),
                "hidden_correction.down_proj.weight": (d, width),
            }
        )
    if cfg.enable_logit_correction:
        width = cfg.logit_correction_intermediate_size or d
        rank = cfg.logit_correction_rank
        slots = cfg.logit_correction_num_slots
        expected.update(
            {
                "logit_correction.hidden_norm.weight": (d,),
                "logit_correction.embed_norm.weight": (d,),
                "logit_correction.gate_proj.weight": (width, 2 * d),
                "logit_correction.up_proj.weight": (width, 2 * d),
                "logit_correction.down_proj.weight": (rank, width),
                "logit_correction.out_proj.weight": (args.vocab_size, rank),
            }
        )
        if slots:
            expected["logit_correction.slot_scale"] = (slots,)
    if cfg.enable_confidence_head:
        width = d
        if cfg.enable_logit_correction and cfg.confidence_head_with_lc:
            width += cfg.logit_correction_rank
        expected["confidence_head.proj.weight"] = (1, width)
        expected["confidence_head.proj.bias"] = (1,)
    layers = "layers." if converted else ""
    expected.update(
        {f"{layers}{i}.{key}": shape for i in range(cfg.layers) for key, shape in layer.items()}
    )
    return expected


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.vision_tower = (
            None if config.vision_config is None else VisionModel(config.vision_config)
        )
        self.language_model = LanguageModel(config.text_config)
        self.language_model.media_token_ids = (
            config.image_token_id,
            config.video_token_id,
        )
        if config.dfly_num_hidden_layers:
            text = config.text_config
            dfly = _dfly_config(config)
            self.language_model.dfly = DFlyModel(text, dfly, text.hidden_size)
            self.language_model.configure_mtp(is_mtp_active(), get_mtp_depth())
            self.language_model._omlx_mtp_depth_fixed = is_mtp_depth_fixed()

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    def encode_image(self, pixel_values, image_grid_thw=None, **kwargs):
        """[image tokens, hidden] features of the images, in order."""
        if self.vision_tower is None:
            raise ValueError("This Hy4 checkpoint was loaded without a vision tower")
        if image_grid_thw is None:
            raise ValueError("Hy4 image input needs image_grid_thw")
        return self.vision_tower(pixel_values, image_grid_thw)

    def get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        embeds = self.language_model.model.embed_tokens(input_ids)
        features = kwargs.get("cached_image_features")
        if pixel_values is None and features is None:
            return InputEmbeddingsFeatures(inputs_embeds=embeds)
        if kwargs.get("pixel_values_videos") is not None:
            raise ValueError("Hy4 video input is not supported")
        grids = kwargs.get("image_grid_thw")
        if features is None:
            features = self.encode_image(pixel_values, grids)
        elif grids is None:
            raise ValueError("Hy4 image input needs image_grid_thw")

        ids = np.asarray(input_ids)
        slots = np.flatnonzero(ids == self.config.image_token_id)
        if len(slots) != features.shape[0]:
            raise ValueError(
                f"{features.shape[0]} image features for {len(slots)} image tokens"
            )
        flat = embeds.reshape(-1, embeds.shape[-1])
        flat[mx.array(slots)] = features.astype(embeds.dtype)

        mask = kwargs.get("mask")
        planes, deltas = rope_index(
            ids,
            self.config.image_token_id,
            grid_rows(grids),
            self.config.vision_config.spatial_merge_size,
            None if mask is None else np.asarray(mask),
        )
        return InputEmbeddingsFeatures(
            inputs_embeds=flat.reshape(embeds.shape),
            position_ids=mx.array(planes),
            rope_deltas=mx.array(deltas),
        )

    def __call__(self, input_ids, pixel_values=None, mask=None, cache=None, **kwargs):
        if pixel_values is not None:
            merged = self.get_input_embeddings(
                input_ids, pixel_values, mask=mask, **kwargs
            )
            kwargs["inputs_embeds"] = merged.inputs_embeds
            kwargs["position_ids"] = merged.position_ids
        return self.language_model(input_ids, cache=cache, **kwargs)

    def sanitize(self, weights: dict) -> dict:
        draft = {k: v for k, v in weights.items() if k.startswith(_DFLY_PREFIX)}
        converted = {k: v for k, v in weights.items() if k.startswith(_MLX_DFLY_PREFIX)}
        if draft and converted:
            raise ValueError("Checkpoint mixes raw and sanitized DFly weights")
        if converted:
            self._sanitize_dfly(converted, _MLX_DFLY_PREFIX)
        elif not draft:
            _detach_dfly(self.language_model)
        out = self._sanitize_dfly(draft, _DFLY_PREFIX) if draft else {}
        if any(k.startswith("language_model.") for k in weights):
            if not draft:
                return weights
            target = {k: v for k, v in weights.items() if not k.startswith(_DFLY_PREFIX)}
            return {**target, **out}
        args = self.config.text_config
        weights = {
            k: v
            for k, v in weights.items()
            if not k.startswith(_SKIPPED_PREFIXES + (_DFLY_PREFIX,))
        }
        self._sanitize_vision(weights)
        # mlx-vlm's FP8 transform already turned 2D block-FP8 linears into
        # MXFP8 when it ran; keep the routed experts in the same format then.
        experts_mxfp8 = any(k.endswith(".scales") for k in weights)
        for key in [k for k in weights if _fp8_scale_base(k)]:
            base = _fp8_scale_base(key)
            if base in weights and weights[base].dtype == mx.uint8:
                weights[base] = dequantize_block_fp8(weights[base], weights.pop(key))

        for i in range(args.num_hidden_layers):
            _sanitize_experts(weights, i, args, experts_mxfp8)
            _split_kv_b(weights, i, args)

        for k, v in weights.items():
            if k.startswith(("model.", "lm_head.")):
                k = "language_model." + k
            out[k] = v
        return out

    def _sanitize_vision(self, weights):
        """Rename ``vit.*`` to ``vision_tower.*`` and drop it without a vision config.

        The patch embedding and the 1x1 projector conv become matrices; the 2x2
        projector conv becomes a channels-last kernel.
        """
        for key in [k for k in weights if k.startswith(_VISION_PREFIX)]:
            value = weights.pop(key)
            if self.config.vision_config is None:
                continue
            name = "vision_tower." + key[len(_VISION_PREFIX) :]
            name = name.replace("perceive.proj.0.", "perceive.proj_conv.")
            name = name.replace("perceive.proj.2.", "perceive.proj_out.")
            if value.ndim == 4:
                if name.endswith("proj_conv.weight"):
                    value = value.transpose(0, 2, 3, 1)
                else:
                    value = value.reshape(value.shape[0], -1)
            weights[name] = value

    def _sanitize_dfly(self, weights, prefix):
        config = self.config
        args = config.text_config
        dims = args.head_dims(args.attention_kinds.index("sparse"))
        converted = prefix == _MLX_DFLY_PREFIX
        native = _has_native_dfly(config)
        packed = {}
        if native:
            cfg = _dfly_config(config)
            shapes = _native_dfly_shapes(args, cfg, dims, converted)
            if cfg.enable_logit_correction:
                for name in _DFLY_CORRECTION_PROJECTIONS:
                    path = f"logit_correction.{name}."
                    shape = shapes[path + "weight"]
                    if _prepare_dfly_correction(weights, prefix + path, shape, converted):
                        packed[path + "weight"] = (name, shape)
        elif not converted:
            weights = {
                k: v for k, v in weights.items() if not k.startswith(_DFLY_CONFIDENCE_PREFIX)
            }
        if not converted:
            _decode_dfly_fp8(weights, prefix)

        if native:
            expected = {prefix + name for name in shapes}
            for name, shape in shapes.items():
                key = prefix + name
                if name in packed:
                    base = key.removesuffix("weight")
                    expected.update((base + "scales", base + "biases"))
                    continue
                if key not in weights:
                    raise ValueError(f"Missing DFly2.1 weight: {key}")
                value = weights[key]
                dtypes = (mx.bfloat16, "BF16") if name == "lm_head.weight" else _DFLY_DENSE_DTYPES
                if value.dtype not in dtypes:
                    raise ValueError(f"{key} has unsupported dtype {value.dtype}")
                if value.shape != shape:
                    raise ValueError(f"{key} has shape {value.shape}, expected {shape}")
            extra = weights.keys() - expected
            if extra:
                raise ValueError(f"Unexpected DFly2.1 weights: {', '.join(sorted(extra))}")
        else:
            for key, value in weights.items():
                if key.startswith(prefix + "lm_head."):
                    raise ValueError(f"Unexpected DFly lm_head weight: {key}")
                if value.dtype not in _DFLY_DENSE_DTYPES or key.endswith((".scales", ".biases")):
                    raise ValueError(f"{key} has unsupported dtype or storage")
            layer = "layers.0" if converted else "0"
            expected_rows = {
                f"{layer}.mlp.gate_proj.weight": _DFLY_FFN_RATIO * args.hidden_size,
                "hidden_correction.gate_proj.weight": (
                    config.dfly_hidden_correction_intermediate_size or args.hidden_size
                ),
            }
            for name, rows in expected_rows.items():
                key = prefix + name
                got = weights.get(key)
                if got is not None and got.shape[0] != rows:
                    raise ValueError(f"{key} has {got.shape[0]} rows, expected {rows}")

        lm = self.language_model
        if packed and isinstance(lm, nn.Module) and "dfly" in lm:
            correction = lm.dfly.logit_correction
            # Install only these modules before mlx-vlm applies the target's defaults.
            for name, (rows, cols) in packed.values():
                current = correction[name]
                if (
                    isinstance(current, nn.QuantizedLinear)
                    and (current.bits, current.group_size, current.mode)
                    == (4, _DFLY_CORRECTION_GROUP, "affine")
                ):
                    continue
                correction[name] = nn.QuantizedLinear(
                    cols, rows, bias=False, group_size=_DFLY_CORRECTION_GROUP,
                    bits=4, mode="affine",
                )
        if converted:
            return weights
        out = {}
        for key, value in weights.items():
            name = key[len(prefix) :]
            if name.split(".", 1)[0].isdigit():
                name = "layers." + name
            out[_MLX_DFLY_PREFIX + name] = value
        for i in range(config.dfly_num_hidden_layers):
            _split_kv_b(out, i, args, f"{_MLX_DFLY_PREFIX}layers.{i}.self_attn", dims)
        return out
