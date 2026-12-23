# SPDX-License-Identifier: Apache-2.0
"""Checkpoint layout of routed trellis experts."""

import math

from ..custom_kernels.trellis import codes
from .format import CONFIG_KEY, TRELLIS_VERSION
from .targets import scheme_for

_FIELDS = ("tq_words", "tq_rscale", "tq_osign")
PAGED_FIELDS = {"gate_up_proj": _FIELDS, "down_proj": (*_FIELDS, "tq_isign")}
SWITCH_TYPES = frozenset(
    {
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen4_exp",
        "qwen4_moe",
        "glm5_next",
        "hy_v4_vl",
        "hy_v4_flash",
        "ernie5_5_moe",
        "inkling2_loop",
        "flint",
        "mistral_large5",
    }
)


def is_trellis(config):
    record = config.get(CONFIG_KEY)
    return isinstance(record, dict) and record.get("version") == TRELLIS_VERSION


def expert_bytes(config, prefix, count, hidden, inter, spec):
    """Check a routed stack against its headers and count one expert's bytes."""
    if not 0 < count < 1024 or min(hidden, inter) <= 0 or hidden % 128 or inter % 128:
        raise ValueError(f"Invalid trellis expert dimensions: {prefix}")
    entries = config[CONFIG_KEY].get("tensors") or {}
    if not isinstance(entries, dict):
        raise ValueError("Invalid trellis tensor metadata")
    # A non-gated expert stores w1 alone in gate_up_proj.
    gated = getattr(scheme_for(config), "gated_experts", True)
    gate_rows = 2 * inter if gated else inter
    code = None
    size = 0
    for proj, fields in PAGED_FIELDS.items():
        name = f"{prefix}.{proj}"
        entry = entries.get(name)
        if not isinstance(entry, dict) or entry.get("code") not in codes.SPEC:
            raise ValueError(f"Missing or invalid trellis code: {name}")
        if code is not None and code != entry["code"]:
            raise ValueError(f"Inconsistent trellis codes: {prefix}")
        code = entry["code"]
        gate = proj == "gate_up_proj"
        n, k = (gate_rows, hidden) if gate else (hidden, inter)
        rot = min(k & -k, 4096)
        signs = (k // rot, rot // 32)
        shapes = {
            "tq_words": (count, n, k * codes.SPEC[code]["W"] // 256),
            "tq_rscale": (count, n),
            "tq_osign": (count, n // 128, 4),
            "tq_isign": signs if gate else (count, *signs),
        }
        for field, shape in shapes.items():
            key = f"{name}.{field}"
            dtype = "F32" if field == "tq_rscale" else "U32"
            if spec(key) != (shape, dtype):
                raise ValueError(f"Invalid trellis expert tensor: {key}")
            if field in fields:
                size += 4 * math.prod(shape[1:])
    return size


def flint_expert_layers(text, layers):
    """Return the Flint layers that route tokens to experts."""
    return set(range(layers)).difference(text.get("mlp_only_layers") or ())


def switch_geometry(config):
    """Return the dimensions and paths of routed backbone layers."""
    kind = config["model_type"]
    if kind not in SWITCH_TYPES:
        raise ValueError(f"Unsupported trellis expert layout: {kind}")
    text = config.get("text_config", config)
    count = int(text.get("num_experts") or text.get("n_routed_experts") or 0)
    layers = int(text["num_hidden_layers"])
    indices = range(layers)
    path = "mlp.switch_mlp"
    hidden = text["hidden_size"]
    inter = text.get("moe_intermediate_size")
    if kind == "flint":
        indices = sorted(flint_expert_layers(text, layers))
    elif kind == "inkling2_loop":
        inter, path = text["intermediate_size"], "mlp.experts"
    elif kind == "ernie5_5_moe":
        hidden, path = text["moe_latent_size"], "ffn.switch_mlp"
        indices = range(text.get("first_k_dense_replace", 1), layers)
    elif kind in ("glm5_next", "hy_v4_vl", "hy_v4_flash"):
        hidden = text.get("routed_expert_hidden_size") or hidden
        types = text.get("mlp_layer_types")
        if types is None and kind != "glm5_next":
            types = ["dense"] + ["sparse"] * (layers - 1)
        if not isinstance(types, list) or len(types) != layers:
            raise ValueError("Invalid trellis layer count")
        indices = [i for i, t in enumerate(types) if t == "sparse"]
    elif kind == "mistral_large5":
        # The experts run in the latent space; ffn_layer_types picks the layers.
        hidden = text["moe_latent_size"]
        types = text.get("ffn_layer_types")
        if not isinstance(types, list) or len(types) != layers:
            raise ValueError("Invalid trellis layer count")
        indices = [i for i, t in enumerate(types) if t == "moe"]
    if not indices or count <= 0 or min(hidden, inter) <= 0:
        raise ValueError("Invalid routed expert geometry")
    return count, hidden, inter, [f"model.layers.{i}.{path}" for i in indices]
