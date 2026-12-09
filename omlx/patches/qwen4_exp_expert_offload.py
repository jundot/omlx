# SPDX-License-Identifier: Apache-2.0
"""Expert offload for native floating-point and rotated Qwen4-Exp checkpoints."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort
from mlx_vlm.models.linear import DECODE_BLOCK_SIZE

from ..oqh.format import (
    FORMAT_VERSION,
    MAX_BLOCK,
    SUPPORTED_BITS,
    is_oqh_config,
    oqh_paths,
)
from ..oqh.modules import QMV_MAX_ROWS
from . import moe_expert_offload as offload
from .moe_slot_cache import SlotCache


def supports_layout(config):
    text = config.get("text_config", config)
    if config.get("model_type") == "flint":
        block = config.get("omlx_oqh")
        return isinstance(block, dict) and block.get("version") == FORMAT_VERSION
    return config.get("model_type") == "qwen4_exp" and (
        is_oqh_config(config)
        or (
            text.get("num_hidden_layers", 0) > 0
            and config.get("quantization", text.get("quantization")) is None
        )
    )


class ExpertView:
    def __init__(self, store):
        self.store = store
        self.sources = {}

    def add(self, proj, field, key, shape, dtypes, half=None):
        if not self.store.has(key):
            raise ValueError(f"Checkpoint is missing expert tensor: {key}")
        actual, dtype = self.store.spec(key)
        if actual != shape or dtype not in dtypes:
            raise ValueError(f"Unsupported expert tensor shape or dtype: {key}")
        self.sources.setdefault(proj, {})[field] = (key, half)

    def plan(self, proj, field, expert):
        key, half = self.sources[proj][field]
        plan = self.store.plan_expert(key, expert)
        if half is None:
            return plan
        size = plan.nbytes // 2
        return plan._replace(
            offset=plan.offset + half * size,
            nbytes=size,
            shape=(plan.shape[0] // 2, plan.shape[1]),
        )


def expert_views(config, store):
    """Map each backbone switch to the byte ranges used by its runtime projections."""
    text = config.get("text_config", config)
    n, layers, hidden, inter = (
        int(text[key])
        for key in (
            "num_experts",
            "num_hidden_layers",
            "hidden_size",
            "moe_intermediate_size",
        )
    )
    if min(n, layers, hidden, inter) <= 0:
        raise ValueError("Invalid expert geometry")
    rotated = is_oqh_config(config)
    if rotated and not isinstance(config["omlx_oqh"], dict):
        raise ValueError("Invalid oQh format record")
    specs = oqh_paths(config)
    views = {}
    floats = {"BF16", "F16", "F32"}
    dense = text.get("mlp_only_layers", []) if config["model_type"] == "flint" else []
    for layer in range(layers):
        if layer in dense:
            continue
        parent = f"language_model.model.layers.{layer}.mlp"
        path = parent + ".switch_mlp"
        prefix = offload._qwen35_checkpoint_prefix(store, path)
        view = ExpertView(store)
        for proj in offload._PROJS:
            key = prefix + "." + proj
            down = proj == "down_proj"
            out, width = (hidden, inter) if down else (inter, hidden)
            if store.has(key + ".bias"):
                raise ValueError(f"Unsupported expert bias: {key}")
            if not rotated:
                if store.has(key + ".weight"):
                    view.add(proj, "weight", key + ".weight", (n, out, width), floats)
                    continue
                raw = f"model.language_model.layers.{layer}.mlp.experts."
                raw += "down_proj" if down else "gate_up_proj"
                if not store.has(raw):
                    raw += ".weight"
                half = None if down else int(proj == "up_proj")
                view.add(
                    proj,
                    "weight",
                    raw,
                    (n, out if down else 2 * out, width),
                    floats,
                    half,
                )
                continue
            spec = specs.get(key, {})
            if not isinstance(spec, dict):
                raise ValueError(f"Invalid rotated expert specification: {key}")
            bits, block, group = (
                spec.get("bits"),
                spec.get("block"),
                spec.get("group_size"),
            )
            if (
                bits not in SUPPORTED_BITS
                or width * bits % 32
                or not isinstance(block, int)
                or not 128 <= block <= MAX_BLOCK
                or block & (block - 1)
                or width % block
            ):
                raise ValueError(f"Unsupported rotated expert packing: {key}")
            signs = key + ".oqh_signs"
            if not store.has(signs) or store.spec(signs) not in [
                ((width // block, block), dtype) for dtype in ("BF16", "F16")
            ]:
                raise ValueError(f"Unsupported rotation signs: {key}")
            view.add(
                proj, "weight", key + ".weight", (n, out, width * bits // 32), {"U32"}
            )
            if group is None:
                view.add(proj, "rscale", key + ".rscale", (n, out), {"BF16", "F16"})
            else:
                if group not in (32, 64, 128) or width % group:
                    raise ValueError(f"Unsupported rotated expert group: {key}")
                for field in ("oqh_scales", "oqh_biases"):
                    view.add(
                        proj,
                        field,
                        key + "." + field,
                        (n, out, width // group),
                        {"BF16", "F16"},
                    )
        views[path] = view
    if not views:
        raise ValueError("The checkpoint has no routed expert layers.")
    return views


class OffloadedQwenSwitch(nn.Module):
    """Run the original floating-point or rotated switch on bounded expert slots."""

    def __init__(self, glu, capacity, view):
        super().__init__()
        self.switch = glu
        self.cache = SlotCache(glu, capacity, view, offload._PROJS, fields=view.sources)

    def __call__(self, x, indices):
        cache = self.cache
        k = indices.shape[-1]
        rotated = hasattr(self.switch, "oqh_experts")
        sort = indices.size >= 64
        if rotated:
            x = self.switch.oqh_rotated_input(x)
            # MLX selects matrix kernels by routes per logical expert. Slot
            # count must not push a decode-sized gather across that threshold.
            sort = (
                sort
                and indices.size // k > QMV_MAX_ROWS
                and indices.size >= 4 * cache.n_experts
            )
        elif (
            not self.switch.training
            and x.ndim == 3
            and 1 < x.shape[1] <= DECODE_BLOCK_SIZE
        ):
            sort = x.shape[0] * k >= 64

        def project(rows, slots):
            values = mx.expand_dims(rows, (-2, -3))
            shape = slots.shape
            if sort:
                values, slots, inverse = _gather_sort(values, slots)
            if rotated:
                result = self.switch.oqh_experts(values, slots, sort)
            else:
                glu = self.switch
                up = glu.up_proj(values, slots, sorted_indices=sort)
                gate = glu.gate_proj(values, slots, sorted_indices=sort)
                result = glu.down_proj(
                    glu.activation(up, gate), slots, sorted_indices=sort
                )
            if sort:
                result = _scatter_unsort(result, inverse, shape)
            return result.squeeze(-2)

        if cache.warm or indices.size <= cache.capacity:
            cache.ensure(indices)
            return project(x, cache.map[indices])
        ids = np.asarray(indices.reshape(-1).tolist(), dtype=np.int32)
        experts, inverse = np.unique(ids, return_inverse=True)
        if len(experts) <= cache.capacity:
            cache.ensure_ids(experts)
            return project(x, cache.map[indices])
        rows = x.reshape(-1, x.shape[-1])
        order = np.argsort(inverse, kind="stable")
        counts = np.bincount(inverse)
        ends = np.cumsum(counts)
        outputs = []
        start = 0
        for group in range(0, len(experts), cache.capacity):
            active = experts[group : group + cache.capacity]
            cache.ensure_ids(active)
            end = ends[group + len(active) - 1]
            positions = order[start:end]
            n_routes = len(positions)
            if sort and indices.size >= 4 * cache.n_experts:
                minimum = max(16, 4 * cache.capacity)
                if n_routes < minimum:
                    positions = np.pad(positions, (0, minimum - n_routes), mode="edge")
            slots = cache.map[mx.array(ids[positions])][:, None]
            output = project(rows[mx.array(positions // k)], slots)[:n_routes]
            mx.eval(output)
            outputs.append(output)
            start = end
        routed = mx.concatenate(outputs)[mx.array(np.argsort(order))]
        return routed.reshape(*indices.shape, x.shape[-1])
