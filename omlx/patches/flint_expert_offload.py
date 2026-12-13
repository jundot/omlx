# SPDX-License-Identifier: Apache-2.0
"""Stream Flint's routed trellis experts from their checkpoint shards."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..custom_kernels.trellis import codes
from ..oqh.format import CONFIG_KEY, TRELLIS_VERSION
from ..oqh.quantize import ROT_OUT, rot_in_for
from .moe_slot_cache import SlotCache

_FIELDS = {
    "gate_up_proj": ("tq_words", "tq_rscale", "tq_osign"),
    "down_proj": ("tq_words", "tq_rscale", "tq_osign", "tq_isign"),
}


def trellis_layout(config, store):
    """Validate the routed tensors and return bytes per expert in each sparse layer."""
    record = config[CONFIG_KEY]
    if not isinstance(record, dict) or record.get("version") != TRELLIS_VERSION:
        raise ValueError("Flint expert offload requires trellis oQh format version 2.")
    specs = record.get("tensors")
    if not isinstance(specs, dict):
        raise ValueError("Missing Flint trellis tensor specifications.")
    count = config["num_experts"]
    hidden = config["hidden_size"]
    inter = config["moe_intermediate_size"]
    if (
        not 0 < count < 1024
        or min(hidden, inter) <= 0
        or hidden % ROT_OUT
        or inter % ROT_OUT
    ):
        raise ValueError("Unsupported Flint trellis expert geometry.")
    sizes = {}
    for layer in range(config["num_hidden_layers"]):
        if layer in config.get("mlp_only_layers", []):
            continue
        path = f"language_model.model.layers.{layer}.mlp.switch_mlp"
        size = 0
        code = None
        for proj, fields in _FIELDS.items():
            base = f"{path}.{proj}"
            spec = specs.get(base)
            if not isinstance(spec, dict) or spec.get("code") not in codes.SPEC:
                raise ValueError(f"Missing or unsupported trellis code: {base}")
            if code is not None and spec["code"] != code:
                raise ValueError(f"Mismatched routed trellis code: {base}")
            code = spec["code"]
            gate = proj == "gate_up_proj"
            n, k = (2 * inter, hidden) if gate else (hidden, inter)
            rot = rot_in_for(k)
            signs = (k // rot, rot // 32)
            parts = {
                "tq_words": ((count, n, k * codes.SPEC[code]["W"] // 256), "U32"),
                "tq_rscale": ((count, n), "F32"),
                "tq_osign": ((count, n // ROT_OUT, ROT_OUT // 32), "U32"),
                "tq_isign": (signs if gate else (count, *signs), "U32"),
            }
            for field, expected in parts.items():
                name = f"{base}.{field}"
                if not store.has(name) or store.spec(name) != expected:
                    raise ValueError(
                        f"Missing or incompatible Flint trellis tensor: {name}"
                    )
                if field in fields:
                    size += store.plan_expert(name, 0).nbytes
        sizes[path] = size
    if not sizes:
        raise ValueError("The checkpoint has no routed expert layers.")
    return sizes


class OffloadedFlintExperts(nn.Module):
    """Run Flint's routed expert calls with a bounded trellis slot cache."""

    def __init__(self, experts, capacity, view):
        super().__init__()
        self.experts = experts
        self.cache = SlotCache(experts, capacity, view, tuple(_FIELDS), fields=_FIELDS)
        self.experts._blocks.clear()

    def _run(self, rows, indices, needed):
        cache = self.cache
        if any(e not in cache.slot_of for e in needed):
            # Trellis launchers capture views of the words, scales and sign arrays.
            self.experts._blocks.clear()
        cache.ensure_ids(needed)
        return self.experts(rows, cache.map[indices])

    def __call__(self, x, indices):
        cache = self.cache
        if cache.warm:
            return self.experts(x, cache.map[indices])
        ids = np.asarray(indices.reshape(-1).tolist(), dtype=np.int32)
        unique, inverse = np.unique(ids, return_inverse=True)
        if len(unique) <= cache.capacity:
            return self._run(x, indices, unique)
        order = np.argsort(inverse, kind="stable")
        ends = np.cumsum(np.bincount(inverse))
        rows = x.reshape(-1, x.shape[-1])
        k = indices.shape[-1]
        outs = []
        start = 0
        for offset in range(0, len(unique), cache.capacity):
            experts = unique[offset : offset + cache.capacity]
            end = ends[offset + len(experts) - 1]
            positions = order[start:end]
            result = self._run(
                rows[mx.array(positions // k)],
                mx.array(ids[positions])[:, None],
                experts,
            )
            mx.eval(result)
            outs.append(result[:, 0])
            start = end
        flat = mx.concatenate(outs)[mx.array(np.argsort(order))]
        return flat.reshape(*indices.shape, x.shape[-1])
