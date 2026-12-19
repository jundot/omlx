# SPDX-License-Identifier: Apache-2.0
"""Header-only eligibility checks for the experimental expert offload setting."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from ..oqh import offload as trellis_offload
from ..oqh.format import CONFIG_KEY, is_oqh_config

_SUPPORTED_TYPES = frozenset(
    {
        "deepseek_v41",
        "deepseek_v4",
        "qwen4_exp",
        "qwen4_moe",
        "flint",
        "qwen3_5_moe",
        "gemma4",
        "olmoe",
        "glm_moe_dsa",
        "glm5_next",
        "minicpmv4_7",
        "inkling2_loop",
        "bailing_hybrid",
        "mimo_v2",
        "mimo_v2_flash",
        "ernie5_5_moe",
    }
)


def moe_offload_compatibility(model_path):
    """Return eligibility and a reason without loading any model tensors."""
    try:
        path = Path(model_path).expanduser().resolve()
        config = path / "config.json"
        raw = json.loads(config.read_text())
        kind = raw.get("model_type")
        trellis = trellis_offload.is_trellis(raw)
        if kind not in _SUPPORTED_TYPES and not (
            trellis and kind in trellis_offload.SWITCH_TYPES
        ):
            return False, "MoE expert offload is not supported for this model type."
        if is_oqh_config(raw) and kind != "deepseek_v41" and not trellis:
            return (
                False,
                "MoE expert offload does not read oQh experts of this model type.",
            )
        files = [config, *path.glob("*.safetensors")]
        index = path / "model.safetensors.index.json"
        if index.exists():
            files.append(index)
        signature = tuple(
            (str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(files)
        )
        return _inspect(str(path), signature)
    except (OSError, TypeError, ValueError, KeyError):
        return False, "Could not verify the expert checkpoint layout."


@lru_cache(maxsize=128)
def _inspect(path, signature):
    raw = json.loads((Path(path) / "config.json").read_text())
    kind = raw["model_type"]
    if kind == "deepseek_v41":
        from .deepseek_v41.moe_offload import estimate_expert_savings

        try:
            if estimate_expert_savings(path, 0.125) > 0:
                return True, ""
        except KeyError as error:
            return False, f"Could not read the expert layout: missing {error.args[0]}"
        except ValueError as error:
            return False, f"Could not read the expert layout: {error}"
        return False, "The checkpoint has no offloadable routed experts."

    from .moe_expert_offload import CheckpointExpertStore, _qwen35_checkpoint_prefix

    if trellis_offload.is_trellis(raw):
        try:
            oqh_switch_layout(raw, CheckpointExpertStore(path))
        except (KeyError, ValueError) as error:
            return False, f"Could not read the expert layout: {error}"
        return True, ""

    text = raw.get("text_config", raw)
    if kind == "bailing_hybrid":
        count = int(text.get("num_experts") or 0)
        first_moe = int(text.get("first_k_dense_replace") or 0)
        moe_freq = text.get("moe_layer_freq") or 1
    elif kind in (
        "glm_moe_dsa",
        "deepseek_v4",
        "glm5_next",
        "inkling2_loop",
        "mimo_v2",
        "mimo_v2_flash",
        "ernie5_5_moe",
    ):
        count = int(text.get("n_routed_experts") or 0)
        first_moe = int(text.get("first_k_dense_replace") or 0)
        moe_freq = text.get("moe_layer_freq") or 1
    else:
        count = int(text.get("num_experts") or 0)
        first_moe, moe_freq = 0, 1
    # mimo_v2's moe_layer_freq is a per-layer list, not an integer period.
    if isinstance(moe_freq, list):
        sparse_layers = {i for i, f in enumerate(moe_freq) if f}
        if not sparse_layers:
            return False, "The checkpoint has no routed expert layers."
        moe_freq = 1
    else:
        moe_freq = int(moe_freq)
        sparse_layers = None
    layers = int(text.get("num_hidden_layers") or 0)
    hidden = int(text.get("hidden_size") or 0)
    intermediate = int(
        text.get(
            "intermediate_size"
            if kind in ("olmoe", "inkling2_loop")
            else "moe_intermediate_size"
        )
        or 0
    )
    if min(count, layers, hidden, intermediate) <= 0 or (
        kind == "gemma4" and not text.get("enable_moe_block")
    ):
        return False, "The model does not have the supported MoE geometry."
    # glm5_next picks sparse layers per layer, not by frequency.
    if kind == "glm5_next":
        types = text.get("mlp_layer_types")
        if not isinstance(types, list) or len(types) != layers:
            return False, "The model does not have the supported MoE geometry."
        sparse_layers = {i for i, t in enumerate(types) if t == "sparse"}
        if not sparse_layers:
            return False, "The model does not have the supported MoE geometry."
    if kind == "flint":
        sparse_layers = trellis_offload.flint_expert_layers(text, layers)
        if not sparse_layers:
            return False, "The checkpoint has no routed expert layers."
    store = CheckpointExpertStore(path)
    if min(layers - first_moe, moe_freq) <= 0:
        return False, "The model does not have the supported MoE geometry."
    paths = []
    for layer in range(layers):
        if layer < first_moe or layer % moe_freq:
            continue  # dense layer (GLM's first_k_dense_replace)
        if sparse_layers is not None and layer not in sparse_layers:
            continue  # dense layer (glm5_next's mlp_layer_types)
        if kind in ("olmoe", "glm_moe_dsa", "bailing_hybrid"):
            parent = f"model.layers.{layer}.mlp"
            prefix = parent + ".switch_mlp"
        elif kind in ("qwen4_exp", "qwen4_moe", "qwen3_5_moe", "minicpmv4_7"):
            parent = f"language_model.model.layers.{layer}.mlp"
            prefix = parent + ".switch_mlp"
        elif kind == "deepseek_v4":
            parent = f"model.layers.{layer}.ffn"
            prefix = parent + ".switch_mlp"
        elif kind in ("mimo_v2", "mimo_v2_flash"):
            parent = f"model.layers.{layer}.mlp"
            prefix = parent + ".switch_mlp"
        elif kind == "ernie5_5_moe":
            parent = f"model.layers.{layer}.ffn"
            prefix = parent + ".switch_mlp"
        elif kind in ("flint", "glm5_next"):
            parent = f"language_model.model.layers.{layer}.mlp"
            prefix = parent + ".switch_mlp"
        elif kind == "inkling2_loop":
            parent = f"model.layers.{layer}.mlp"
            prefix = parent + ".experts"
        else:
            parent = f"language_model.model.layers.{layer}.experts"
            prefix = parent + ".switch_glu"
        if kind in ("qwen3_5_moe", "qwen4_moe", "minicpmv4_7"):
            prefix = _qwen35_checkpoint_prefix(store, prefix)
        paths.append(prefix)
    try:
        _quantized_sizes(store, raw, count, hidden, intermediate, paths)
    except ValueError as error:
        return False, str(error)
    return True, ""


def oqh_switch_layout(raw, store):
    """Validate v2 routed layers and count each expert's pageable bytes."""
    count, hidden, intermediate, paths = trellis_offload.switch_geometry(raw)
    entries = raw[CONFIG_KEY]["tensors"]
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Invalid trellis tensor metadata")
    sizes, quantized = {}, []
    first = "w13" if raw["model_type"] == "inkling2_loop" else "gate_proj"
    for prefix in paths:
        if first == "gate_proj" and not (
            store.has(f"{prefix}.gate_up_proj.tq_words")
            or store.has(f"{prefix}.gate_proj.weight")
        ):
            prefix = f"language_model.{prefix}"
        if store.has(f"{prefix}.gate_up_proj.tq_words") or any(
            f"{prefix}.{proj}" in entries for proj in trellis_offload.PAGED_FIELDS
        ):
            if store.has(f"{prefix}.{first}.weight"):
                raise ValueError(f"Conflicting expert formats: {prefix}")
            sizes[prefix] = trellis_offload.expert_bytes(
                raw, prefix, count, hidden, intermediate, store.spec
            )
        else:
            quantized.append(prefix)
    if quantized:
        sizes.update(
            _quantized_sizes(store, raw, count, hidden, intermediate, quantized)
        )
    return count, sizes


def _quantized_sizes(store, raw, count, hidden, intermediate, paths):
    kind = raw["model_type"]
    quant = raw.get("quantization", raw.get("text_config", {}).get("quantization"))
    from .moe_expert_offload import (
        _PACKED_DISK_LAYOUTS,
        _PACKED_WEIGHT_DTYPES,
        _SCALE_SUFFIXES,
    )

    layout = _PACKED_DISK_LAYOUTS.get(kind, {})
    proj_names = layout.get("proj", {})
    sizes = {}
    if kind == "inkling2_loop":
        projs = (("w13", 2 * intermediate, hidden), ("w2", hidden, intermediate))
    elif kind == "ernie5_5_moe":
        # LatentMoE routes through moe_latent_size, not hidden_size.
        latent = int(
            raw.get("text_config", raw).get("moe_latent_size") or 0
        ) or hidden
        projs = (
            ("gate_proj", intermediate, latent),
            ("up_proj", intermediate, latent),
            ("down_proj", latent, intermediate),
        )
    else:
        projs = (
            ("gate_proj", intermediate, hidden),
            ("up_proj", intermediate, hidden),
            ("down_proj", hidden, intermediate),
        )
    for prefix in paths:
        parent = prefix.rsplit(".", 1)[0]
        disk_parent = parent
        if "parent" in layout:
            disk_parent = parent.rsplit(".", 1)[0] + "." + layout["parent"]
        per_expert = not store.has(f"{prefix}.{projs[0][0]}.weight")
        if per_expert and (
            trellis_offload.is_trellis(raw)
            or kind
            not in (
                "qwen4_exp",
                "gemma4",
                "olmoe",
                "glm_moe_dsa",
                "mimo_v2",
                "mimo_v2_flash",
                "ernie5_5_moe",
            )
        ):
            raise ValueError(
                f"Checkpoint is missing expert tensor: {prefix}.{projs[0][0]}.weight"
            )
        size = 0
        for proj, output, width in projs:
            key = prefix + "." + proj
            dproj = proj_names.get(proj, proj)
            n_slabs = 1 if per_expert else count
            for expert in range(count) if per_expert else (None,):
                base = (
                    f"{disk_parent}.experts.{expert}.{dproj}"
                    if per_expert
                    else key
                )
                wname = base + ".weight"
                if not store.has(wname):
                    raise ValueError(f"Checkpoint is missing expert tensor: {wname}")
                _, wdtype = store.spec(wname)
                if wdtype in _PACKED_WEIGHT_DTYPES:
                    # Native packed slab: the quantization contract is the
                    # disk layout itself; no config `quantization` needed.
                    size += _native_pair_bytes(
                        store, base, output, width, kind, n_slabs
                    )
                    continue
                if not isinstance(quant, dict):
                    raise ValueError(
                        "Expert offload requires an MLX quantized checkpoint."
                    )
                spec = quant.get(key, quant)
                if not isinstance(spec, dict):
                    raise ValueError(f"Unsupported expert quantization: {key}")
                bits = spec.get("bits", 4)
                group = spec.get("group_size", 64)
                mode = spec.get("mode", "affine")
                if mode == "affine":
                    valid = bits in (2, 3, 4, 5, 6, 8)
                elif mode == "nvfp4":
                    valid = kind == "inkling2_loop" and (bits, group) == (4, 16)
                else:
                    valid = (bits, group) == {"mxfp4": (4, 32), "mxfp8": (8, 32)}.get(
                        mode
                    )
                if not valid:
                    raise ValueError(f"Unsupported expert quantization: {key}")
                if mode == "nvfp4" and (
                    not store.has(key + ".global_scale")
                    or store.spec(key + ".global_scale") != ((count,), "F32")
                ):
                    raise ValueError(
                        f"Unsupported expert tensor shape or dtype: {key}"
                    )
                if (
                    not isinstance(group, int)
                    or group <= 0
                    or width % group
                    or width * bits % 32
                ):
                    raise ValueError(f"Unsupported expert packing: {key}")
                if store.has(base + ".bias"):
                    raise ValueError("Per-expert linear bias is not supported.")
                fields = (
                    ("weight", "scales", "biases")
                    if mode == "affine"
                    else ("weight", "scales")
                )
                for field in fields:
                    name = base + "." + field
                    shape = (
                        output,
                        width * bits // 32 if field == "weight" else width // group,
                    )
                    if not per_expert:
                        shape = (count, *shape)
                    dtypes = (
                        {"U32"}
                        if field == "weight"
                        else ({"F16", "BF16", "F32"} if mode == "affine" else {"U8"})
                    )
                    size += _tensor_bytes(store, name, shape, dtypes)
        sizes[prefix] = size // count
    return sizes


def _native_pair_bytes(store, base, output, width, kind, n_slabs):
    """Per-slab bytes for one native packed weight + its scale tensor.

    The slot tensors a native pair feeds are the mlx packed layout: the
    packed weight moves bit-identical (byte count equal to the uint32 view),
    and scales expand to ``[output, width // 32]`` exponent bytes — that
    post-expansion size is what residency accounting must charge.
    """
    wname = base + ".weight"
    wbytes = store.plan_tensor(wname).nbytes // n_slabs
    # 4-bit packs store width/2 bytes per row; 8-bit packs store width.
    if wbytes not in (output * width // 2, output * width):
        raise ValueError(f"Unsupported expert tensor shape or dtype: {wname}")
    rows, groups = output, width // 32
    for suffix in _SCALE_SUFFIXES:
        sname = base + "." + suffix
        if not store.has(sname):
            continue
        shape, dtype = store.spec(sname)
        if len(shape) < 2:
            raise ValueError(f"Unsupported expert tensor shape or dtype: {sname}")
        sm, sn = shape[-2], shape[-1]
        if dtype == "F32":
            # ue8m0 blocks (ernie5_5's repack): a 128x128 value grid the
            # loader collapses to exponent bytes; powers of two are a family
            # contract, verified at load — only that family gets a pass here.
            if kind != "ernie5_5_moe" or sm * 128 < rows or sn * 4 < groups:
                raise ValueError(
                    f"Unsupported expert tensor shape or dtype: {sname}"
                )
        elif dtype not in ("U8", "F8_E8M0"):
            continue
        elif rows % sm or groups % sn:
            raise ValueError(f"Unsupported expert tensor shape or dtype: {sname}")
        return wbytes + rows * groups
    raise ValueError(f"Checkpoint is missing expert scales: {base}")


def _tensor_bytes(store, name, shape, dtypes):
    if not store.has(name):
        raise ValueError(f"Checkpoint is missing expert tensor: {name}")
    actual_shape, dtype = store.spec(name)
    if actual_shape != shape or dtype not in dtypes:
        raise ValueError(f"Unsupported expert tensor shape or dtype: {name}")
    return store.plan_tensor(name).nbytes
