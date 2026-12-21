# SPDX-License-Identifier: Apache-2.0
"""oQ export of a Mistral Large 5 (NemoChonk) release directory.

oQ reads params.json, consolidated-*.safetensors and tekken.json as released.
The routed experts are native MXFP4 and pass through at oQ4, the BF16 trunk
follows the oQ plan, and the vision tower keeps its release precision. oQ3.5
follows the oQ3 plan and keeps the routed up projections, which feed the
squared ReLU, in the release MXFP4. Levels below oQ3 are refused.
Calibration runs the runtime decoder blocks one at a time on the release
weights, each block on a single-shot prefill of every sample.
"""

import json
import re
from collections import Counter
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask
from transformers import PreTrainedTokenizerFast

from ... import oq
from .config import ModelConfig, TextConfig, blocks_of_sublayers
from .language import LanguageModel
from .processing import tekken_tokenizer, write_processor_configs, write_tokenizer_files
from .qscale_snap import snap_qscaled_bf16

MODEL_TYPE = "mistral_large5"
_PREFIX = "language_model."
_DRAFT_PREFIX = _PREFIX + "mtp."
_BLOCKS = _PREFIX + "model.layers."
_SUBLAYER = re.compile(r"layers\.(\d+)\.(.+)")
_MTP_LAYER = re.compile(r"mtp_layers\.(\d+)\.(.+)")
_EXPERT = re.compile(r"experts\.(\d+)\.(w[12])\.weight")
_ROUTED_UP = re.compile(re.escape(_BLOCKS) + r"\d+\.mlp\.switch_mlp\.w1")
_RELEASE_EXPERTS = {"bits": 4, "group_size": 32, "mode": "mxfp4"}
_FUSED_PART = re.compile(
    r"attention\.(wq|wk|wv|wo_gate|w_decay|w_beta|[qkv]_conv1d)\.weight"
)
_CONNECTION = re.compile(
    r"(attention|ffn|shortcut_moe)"
    r"(?:_connection\.(?:reader|writer|writer\.discount)|_reader)\."
    r"(read|write|retention)_logit"
)
_AFFINE_EXPERT = re.compile(
    r"(language_model\.model\.layers\.\d+\.mlp\.switch_mlp\.w[12])\.biases"
)
_WIDE_RESIDUALS = {
    "attention": "attention_wide_residual",
    "ffn": "ffn_wide_residual",
    "shortcut_moe": "mlp.shortcut_wide_residual",
}
_RENAMES = (
    ("attention_norm.", "input_layernorm."),
    ("ffn_norm.", "post_attention_layernorm."),
    ("shortcut_moe_pre_norm.", "mlp.shortcut_norm."),
    ("attention.decay.", "self_attn."),
    ("attention.wo.", "self_attn.o_proj."),
    ("attention.", "self_attn."),
    ("ffn.ffn.", "mlp."),
    ("gate.", "mlp.gate."),
    ("routed_expert_", "mlp.routed_expert_"),
    ("shared_experts.", "mlp.shared_experts."),
    ("router_biases", "mlp.router_biases"),
)
_GDP_FUSIONS = (
    ("wqkv_gate", ("wq", "wk", "wv", "wo_gate")),
    ("w_decay_beta", ("w_decay", "w_beta")),
    ("conv1d", ("q_conv1d", "k_conv1d", "v_conv1d")),
)
_MQA_FUSIONS = (("qkv_proj", ("wq", "wk", "wv")),)
_TOP = {
    "tok_embeddings.weight": "model.embed_tokens.weight",
    "norm.weight": "model.norm.weight",
    "wide_residual_readout.read_logit": "model.wide_residual_readout.read_logit",
    "output.weight": "lm_head.weight",
    "mtp_norm.weight": "mtp.norm.weight",
    "mtp_norm_e.weight": "mtp.norm_e.weight",
    "mtp_norm_h.weight": "mtp.norm_h.weight",
    "mtp_linear.weight": "mtp.eagle_linear.weight",
}
_VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)
_VISION_TOP = {
    "vision_encoder.ln_pre.weight": "vision_tower.ln_pre.weight",
    "pre_mm_projector_norm.weight": "multi_modal_projector.norm.weight",
    "patch_merger.merging_layer.weight": (
        "multi_modal_projector.patch_merger.merging_layer.weight"
    ),
    "vision_language_adapter.w_in.weight": "multi_modal_projector.linear_1.weight",
    "vision_language_adapter.w_out.weight": "multi_modal_projector.linear_2.weight",
}
_VISION_BLOCKS = "vision_encoder.transformer.layers."
_VISION_BLOCK = {
    "attention.wq.weight": "attention.q_proj.weight",
    "attention.wk.weight": "attention.k_proj.weight",
    "attention.wv.weight": "attention.v_proj.weight",
    "attention.wo.weight": "attention.o_proj.weight",
    "attention_norm.weight": "attention_norm.weight",
    "feed_forward.w1.weight": "feed_forward.gate_proj.weight",
    "feed_forward.w2.weight": "feed_forward.down_proj.weight",
    "feed_forward.w3.weight": "feed_forward.up_proj.weight",
    "ffn_norm.weight": "ffn_norm.weight",
}
_VISION_ROPE = ("attention.wq.weight", "attention.wk.weight")
_FLOAT32 = ("_logit", ".A_log", ".dt_bias", ".router_biases")
_FLOAT_MODULES = (
    ".self_attn.w_decay_beta",
    ".self_attn.conv1d",
    ".indexer.wk",
    ".indexer.weights_proj",
)


def release_config(path):
    """The config.json a Mistral Large 5 release directory implies, or None."""
    params_path = Path(path) / "params.json"
    if not params_path.is_file():
        return None
    params = json.loads(params_path.read_text())
    if "hybrid_layer_pattern" not in params:
        return None
    return ModelConfig.from_mistral_params(params).to_dict()


def check_level(config, oq_level):
    if config.get("model_type") == MODEL_TYPE and oq_level > 4:
        raise ValueError(
            f"oQ{oq_level:g} needs more than the MXFP4 routed experts of the "
            "Mistral Large 5 release. oQ4 keeps those experts as they are; "
            "choose oQ4 or a lower level."
        )
    if config.get("model_type") == MODEL_TYPE and oq_level < 3:
        raise ValueError(
            f"oQ{oq_level:g} puts the Mistral Large 5 routed experts below 3 bits, "
            "where quality drops sharply; choose oQ3 or a higher level."
        )


def plan_level(config, oq_level):
    """The level whose plan a build follows, and whether it keeps the routed up."""
    if config.get("model_type") == MODEL_TYPE and oq_level == 3.5:
        return 3, True
    return oq_level, False


def routed_up_formats(paths):
    return {
        path: dict(_RELEASE_EXPERTS) for path in paths if _ROUTED_UP.fullmatch(path)
    }


def quant_override(path, config):
    """oQ's fixed format for ``path``: False keeps it in floating point."""
    if config.get("model_type") != MODEL_TYPE:
        return None
    if path.endswith(_FLOAT_MODULES):
        return False
    if path.endswith(".indexer.wq_b"):
        return dict(oq._GLM_INDEXER_Q8)
    return None


def _rename(rest):
    match = _CONNECTION.fullmatch(rest)
    if match:
        return f"{_WIDE_RESIDUALS[match[1]]}.{match[2]}_logit"
    for old, new in _RENAMES:
        if rest.startswith(old):
            return new + rest[len(old) :]
    raise ValueError(f"Unmapped Mistral Large 5 tensor: {rest}")


def _vision(key, value, heads, head_dim):
    if key == "vision_encoder.patch_conv.weight":
        return "vision_tower.patch_conv.weight", value.transpose(0, 2, 3, 1)
    if key in _VISION_TOP:
        return _VISION_TOP[key], value
    layer, _, part = key.removeprefix(_VISION_BLOCKS).partition(".")
    if part in _VISION_ROPE:
        rows, cols = value.shape
        value = (
            value.reshape(heads, head_dim // 2, 2, cols)
            .transpose(0, 2, 1, 3)
            .reshape(rows, cols)
        )
    return f"vision_tower.transformer.layers.{layer}.{_VISION_BLOCK[part]}", value


_QSCALE_SUFFIX = ".qscale_weight"
_TRACKED_DTYPES = {"BF16": mx.bfloat16, "F16": mx.float16, "F32": mx.float32}


def _tracked_qscale_snap(value, scale):
    """Record a two-source qscale snap in oQ's streaming sanitize plan."""
    if not isinstance(scale, oq._TrackedTensor):
        return value._unreplayable()
    weight_expr, scale_expr = value.as_expr(), scale.as_expr()
    if weight_expr is None or scale_expr is None:
        return value._unreplayable(extra_sources=scale.sources)
    sources = list(value.sources)
    sources.extend(source for source in scale.sources if source not in sources)
    return oq._TrackedTensor(
        value.shape,
        value.dtype,
        sources=sources,
        transform="expr",
        expr=(
            "qscale_snap",
            weight_expr,
            scale_expr,
            _TRACKED_DTYPES.get(value.dtype),
        ),
    )


def _snap_qscaled_weight(key, value, qscale_keys, weights):
    """Snap a qscaled BF16 ``key`` to its FP8 grid, if it has a qscale."""
    scale_key = qscale_keys.get(key)
    if scale_key is None:
        return value
    if isinstance(value, oq._TrackedTensor):
        if value.dtype != "BF16":
            return value
        return _tracked_qscale_snap(value, weights[scale_key])
    if value.dtype != mx.bfloat16:
        # Packed MXFP4 experts carry `.weight_scale`, not `.qscale_weight`; never
        # reinterpret a non-BF16 tensor through the qscale path.
        return value
    snapped = snap_qscaled_bf16(value, weights[scale_key], xp=mx)
    return snapped.astype(value.dtype)


def sanitizer(config, *, text_only):
    """oQ's replayable sanitize: release keys to the runtime model's parameters."""
    text = config["text_config"]
    blocks = blocks_of_sublayers(text["hybrid_layer_pattern"])
    linear = {
        f"{_PREFIX}model.layers.{index}"
        for index, kind in enumerate(text["layer_types"])
        if kind == "linear_attention"
    }
    vision = config.get("vision_config") or {}

    def sanitize(weights):
        qscale_keys = {
            key[: -len(_QSCALE_SUFFIX)] + ".weight": key
            for key in weights.keys()
            if key.endswith(_QSCALE_SUFFIX)
        }
        out, parts, experts = {}, {}, {}
        for key, value in weights.items():
            if key.endswith(_QSCALE_SUFFIX):
                continue
            value = _snap_qscaled_weight(key, value, qscale_keys, weights)
            if key.startswith(_VISION_PREFIXES):
                if not text_only:
                    name, value = _vision(
                        key, value, vision["num_attention_heads"], vision["head_dim"]
                    )
                    out[name] = value
                continue
            if match := _SUBLAYER.fullmatch(key):
                stem = f"{_PREFIX}model.layers.{blocks[int(match[1])]}"
            elif match := _MTP_LAYER.fullmatch(key):
                stem = f"{_DRAFT_PREFIX}layers.{match[1]}"
            else:
                out[_PREFIX + _TOP[key]] = value
                continue
            rest = match[2]
            if expert := _EXPERT.fullmatch(rest):
                experts.setdefault((stem, expert[2]), {})[int(expert[1])] = value
            elif part := _FUSED_PART.fullmatch(rest):
                parts.setdefault(stem, {})[part[1]] = value
            else:
                out[f"{stem}.{_rename(rest)}"] = value
        for stem, found in parts.items():
            for fused, names in _GDP_FUSIONS if stem in linear else _MQA_FUSIONS:
                tensors = [found.pop(name) for name in names]
                if fused == "conv1d":
                    tensors = [mx.expand_dims(tensor, -1) for tensor in tensors]
                out[f"{stem}.self_attn.{fused}.weight"] = mx.concatenate(tensors)
            if found:
                raise ValueError(f"Unmapped Mistral Large 5 tensors in {stem}: {found}")
        for (stem, projection), members in experts.items():
            out[f"{stem}.mlp.switch_mlp.{projection}.weight"] = mx.stack(
                [members[index] for index in range(text["n_routed_experts"])]
            )
        for name, value in out.items():
            if name.endswith(_FLOAT32):
                out[name] = value.astype(mx.float32)
        return out

    sanitize._omlx_cast_predicate = lambda name: not name.endswith(_FLOAT32)
    return sanitize


def write_sidecars(source, output, config):
    """Tokenizer, chat template and, with a vision tower, image processor files."""
    output = Path(output)
    write_tokenizer_files(
        tekken_tokenizer(Path(source) / "tekken.json"), output, config
    )
    write_processor_configs(ModelConfig.from_dict(config), output)


def calibration_bytes(index, config):
    """Release bytes resident while calibration runs the largest decoder block."""
    blocks = blocks_of_sublayers(config["text_config"]["hybrid_layer_pattern"])
    per_block, trunk = Counter(), 0
    for key, (_, _, start, end, _, _) in index._index.items():
        if match := _SUBLAYER.fullmatch(key):
            per_block[blocks[int(match[1])]] += end - start
        elif key in _TOP and not _TOP[key].startswith("mtp."):
            trunk += end - start
    return trunk + max(per_block.values())


def _load(module, plan, prefix, keys):
    weights, specs = {}, {}
    for key in keys:
        name = key.removeprefix(prefix)
        info = plan.source_quant_info(key)
        if info is None:
            weights[name] = plan.pop(key)
            continue
        stem = name.removesuffix(".weight")
        weights[f"{stem}.weight"], weights[f"{stem}.scales"] = plan.pop_packed(key)
        specs[stem] = {k: info[k] for k in ("group_size", "bits", "mode")}
    nn.quantize(module, class_predicate=lambda path, _: specs.get(path, False))
    module.load_weights(list(weights.items()), strict=True)


def _blocks(language, plan):
    for index, layer in enumerate(language.layers):
        prefix = _layer_prefix(index)
        _load(layer, plan, prefix, [k for k in plan if k.startswith(prefix)])
        yield index, layer
        oq._release_weights(layer)
        mx.clear_cache()


def _load_language(source, config):
    language = LanguageModel(TextConfig.from_dict(config["text_config"]))
    index = oq._LazyTensorIndex(oq._source_weight_files(source), config=config)
    plan = oq._DiscoveredPlan(
        oq._discover_sanitize_plan(sanitizer(config, text_only=True), index), index
    )
    blocks, language.model.layers = language.model.layers, []
    trunk = [k for k in plan if not k.startswith((_DRAFT_PREFIX, _BLOCKS))]
    _load(language, plan, _PREFIX, trunk)
    language.model.layers = blocks
    return language, _blocks(language, plan)


def _calibration(source, config, dataset, num_samples, seq_length):
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tekken_tokenizer(Path(source) / "tekken.json")
    )
    tokens = oq._load_calibration_data(tokenizer, dataset, num_samples, seq_length)
    if tokens is None or len(tokens) == 0:
        raise ValueError(
            "Mistral Large 5 calibration requires nonempty calibration data"
        )
    return *_load_language(source, config), tokens


def _layer_prefix(index):
    return f"{_BLOCKS}{index}."


def _embedded(language, tokens):
    width = language.config.num_residual_streams
    states = []
    for row in tokens:
        h = language.model.embed_tokens(row[None])
        states.append(
            (mx.broadcast_to(h[:, :, None], (*h.shape[:2], width, h.shape[-1])), None)
        )
    return states


def _forward(language, index, states, before_row=None):
    layer = language.layers[index]
    outputs = []
    for streams, topk in states:
        if before_row is not None:
            before_row()
        mask = (
            None
            if layer.is_linear_attention
            else create_attention_mask(streams[:, :, 0])
        )
        out = layer(streams, mask=mask, shared_topk_idx=topk)
        mx.eval(out[0])
        outputs.append(out)
    return outputs


def collect_checkpoint_imatrix(
    model_path,
    config,
    *,
    calib_dataset,
    num_samples,
    seq_length,
    progress_callback,
    progress_start,
    progress_end,
):
    """oQe imatrix of every decoder linear and the output head of a release."""
    language, blocks, tokens = _calibration(
        model_path, config, calib_dataset, num_samples, seq_length
    )
    collector = oq.OQImatrixCollector()
    states = _embedded(language, tokens)
    total = len(language.layers)
    for index, layer in blocks:
        collector.install(layer, name_prefix=_layer_prefix(index))
        states = _forward(language, index, states)
        collector.restore(layer)
        oq._emit_progress(
            progress_callback,
            "imatrix",
            progress_start + (progress_end - progress_start) * (index + 1) / total,
            f"Mistral Large 5 calibration layer {index + 1}/{total}",
        )
    readout, norm = language.model.wide_residual_readout, language.model.norm
    for streams, _ in states:
        head_input = readout.read_normed(streams, norm)
        collector.collect_dense(f"{_PREFIX}lm_head", language.lm_head, head_input)
    entries = collector.entries
    return entries, {
        "forward": "layerwise_forward",
        "processed_samples": len(tokens),
        "coverage": oq._imatrix_expert_coverage_stats(entries),
        "requires_expert_counts": True,
        "uncalibrated_policy": "preserve_source_precision",
    }


def _perturb(layer, prefix, config, oq_level):
    for name, module in layer.named_modules():
        packed = "scales" in module
        if not (packed or isinstance(module, nn.Linear)):
            continue
        bits, group_size, _ = oq._get_predicate_bits(
            f"{prefix}{name}.weight", config, oq_level, oq._OQ_DEFAULT_GROUP_SIZE
        )
        if bits is None or (packed and bits >= module.bits):
            continue
        weight = module.weight
        if packed:
            weight = mx.dequantize(
                weight,
                module.scales,
                group_size=module.group_size,
                bits=module.bits,
                mode=module.mode,
            )
        if weight.shape[-1] % group_size:
            continue
        quantized = mx.quantize(weight, group_size=group_size, bits=bits)
        if packed:
            module.weight, module.scales, module.biases = quantized
            module.bits, module.group_size, module.mode = bits, group_size, "affine"
        else:
            module.weight = mx.dequantize(*quantized, group_size=group_size, bits=bits)


def measure_sensitivity(
    model_path, config, oq_level, *, calib_dataset, num_samples, seq_length
):
    """Relative output error of each decoder block quantized as ``oq_level`` plans."""
    language, blocks, tokens = _calibration(
        model_path, config, calib_dataset, num_samples, seq_length
    )
    states = _embedded(language, tokens)
    scores = {}
    for index, layer in blocks:
        outputs = _forward(language, index, states)
        _perturb(layer, _layer_prefix(index), config, oq_level)
        perturbed = _forward(language, index, states)
        error = power = 0.0
        for (reference, _), (actual, _) in zip(outputs, perturbed):
            reference = reference.astype(mx.float32)
            error += mx.sum(mx.square(reference - actual)).item()
            power += mx.sum(mx.square(reference)).item()
        scores[index] = error / max(power, 1e-10)
        states = outputs
    return scores


def _layer_grams(source, config, names):
    language, blocks, tokens = _calibration(
        source,
        config,
        oq._OQE_REFINE_CALIB_DATASET,
        oq._OQE_REFINE_SAMPLES,
        oq._OQE_REFINE_SEQ_LENGTH,
    )
    states = _embedded(language, tokens)
    layers = {oq._extract_layer_index(name) for name in names}
    for index, layer in blocks:
        if index not in layers:
            states = _forward(language, index, states)
            continue
        prefix = _layer_prefix(index)
        children = dict(layer.named_modules())
        collector = oq._OQGramCollector(
            frozenset(prefix + n for n in children if prefix + n not in names)
        )
        collector.install(layer, name_prefix=prefix)
        states = _forward(language, index, states, collector.begin_forward)
        collector.restore(layer)
        modules = {n: children[n[len(prefix) :]] for n in names if n.startswith(prefix)}
        yield index, modules, collector
        collector.switch_rows.clear()


def write_oqh(source, config, writer, stats, progress):
    """oQh pass over the planned modules, against release Grams."""
    layers = {oq._extract_layer_index(name) for name in writer.specs}
    grams = _layer_grams(source, config, set(writer.specs))
    for done, (index, modules, collector) in enumerate(grams, start=1):
        writer.process(collector, modules, stats)
        writer.layer_done(index)
        progress(done, len(layers))


def refine_experts(source, config, output, weight_map, quantization, *, progress):
    """oQe code refinement of the affine routed experts, against release Grams."""
    names = {match[1] for key in weight_map if (match := _AFFINE_EXPERT.fullmatch(key))}
    if not names:
        return {"status": "skipped", "reason": "no affine routed experts"}
    return oq._refine_expert_grams(
        output,
        weight_map,
        quantization,
        names,
        _layer_grams(source, config, names),
        progress,
    )
