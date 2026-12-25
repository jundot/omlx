# SPDX-License-Identifier: Apache-2.0
"""Expert offload for the DeepSeek V4 / GLM-5.x-flash MoE block.

The ``deepseek_v4`` and ``glm5_next`` checkpoints run their routed experts
through this package's own :class:`~omlx.patches.deepseek_v4.switch_layers
.SwitchGLU`, which the common adapter cannot wrap: it is not the stock
mlx-lm module, and its forward carries native Metal fast paths (the
``deepseek_*_gather_qmm`` block kernels, the gate/up pair kernels and the
native ``moe_weighted_sum``). Re-implementing that forward would fork
it, so this adapter keeps the module and swaps what it computes on.

Each projection's parameters are replaced, before lazy weights materialize,
by slot tensors of ``capacity`` experts; expert ids are translated to slot
ids and the module's own ``__call__`` runs unchanged on them. Every kernel
decision inside it is a function of the routes, the projections' quantization
metadata and the tensors' shapes — ``num_experts`` is a property of the
weight shape, so it follows the slots — and every use of an index is a
gather, so a route computes the same numbers against its slot as it would
against its expert. A miss reads the expert's gate, up and down slabs from
the checkpoint's own safetensors with positional reads on a bounded pool, as
the GLM DSA and DeepSeek V4.1 adapters do.

Over-capacity prefill, where one call routes to more distinct experts than
the cache holds, is chunked on expert boundaries exactly as the other
adapters do: each expert is installed at most once per call, chunks run
under the module's own forward with one route per row, and the weighted sum,
when the module's own forward would have applied it natively, is applied to
the reassembled routes the way the caller does when the kernel is
unavailable.
"""

from __future__ import annotations

from collections import Counter
import logging
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ...custom_kernels.quant_matmul import fast as quant_fast
from ...scheduler import _sync_and_clear_cache
from ..moe_expert_offload import (
    _DTYPES,
    STAGING_AVAILABLE,
    CheckpointExpertStore,
    _GLUStoreView,
    _configure_staging,
    _is_mtp_path,
    _minimum_experts,
    _resolve_model_dir,
)
from ..moe_slot_cache import SlotCache, _fields, expert_groups
from .switch_layers import _sort_threshold

logger = logging.getLogger(__name__)

_PROJS = ("gate_proj", "up_proj", "down_proj")


def is_deepseek_v4_switch_glu(obj) -> bool:
    """This package's SwitchGLU (never an already-wrapped one)."""
    return (
        type(obj).__name__ == "SwitchGLU"
        and type(obj).__module__ == "omlx.patches.deepseek_v4.switch_layers"
    )


def _is_quantized(lin) -> bool:
    return type(lin).__name__ == "QuantizedSwitchLinear" and all(
        hasattr(lin, a) for a in ("group_size", "bits", "mode")
    )


def resolve_view(glu, store: CheckpointExpertStore, path: str):
    """Validate the checkpoint against the module; ``(view, None)`` or ``(None, reason)``.

    The checkpoint must hold the stacked ``gate_proj``/``up_proj``/``down_proj``
    tensors under the module's tree path, in shapes the module's projections
    match and a storage dtype the store can read.
    """
    for proj in _PROJS:
        lin = glu.get(proj)
        if lin is None or not _is_quantized(lin):
            return None, f"{proj} is not a QuantizedSwitchLinear"
        if "bias" in lin:
            return None, f"{proj} has per-expert bias (unsupported)"
    view = _GLUStoreView(store, path)
    for proj in _PROJS:
        lin = glu[proj]
        for field in _fields(lin):
            name = view._name(proj, field, 0)
            if not store.has(name):
                return None, f"checkpoint has no tensor {name!r}"
            shape, dtype = store.spec(name)
            if shape != tuple(lin[field].shape):
                return (
                    None,
                    f"{name!r} shape {shape} != expected {tuple(lin[field].shape)}",
                )
            if dtype not in _DTYPES:
                return None, f"{name!r} has unsupported dtype {dtype!r}"
    return view, None


class OffloadedSwitchGLU(nn.Module):
    """DeepSeek V4 SwitchGLU whose experts live in a :class:`SlotCache`."""

    def __init__(self, glu, capacity: int, view: _GLUStoreView):
        super().__init__()
        # A plain attribute, like the other adapters: the module with the slot
        # tensors stays out of the tree so parameter walks see the wrapper.
        self.cache = SlotCache(glu, capacity, view, projs=_PROJS)
        # Fetch/compute overlap in decode: the GPU stays busy while slow
        # reads of missing experts are pending.
        self._overlap = True

    def projections(self):
        return self.cache.glu.projections()

    def _glu_routes(self, flat_x: mx.array, flat: list, pos: list, k: int) -> mx.array:
        """The experts' output for the flat route positions ``pos`` only.

        Each route gets its token's row and its expert's slot, running the same
        unsorted gather kernel as the full decode call, so every row is
        bit-identical to it.
        """
        rows = mx.take(flat_x, mx.array([p // k for p in pos], dtype=mx.int32), axis=0)
        slots = mx.array([self.cache.slot_of[flat[p]] for p in pos], dtype=mx.int32)
        return self.cache.glu(rows, slots.reshape(-1, 1))[:, 0, :]

    def _forward_overlap(
        self,
        x: mx.array,
        indices: mx.array,
        scores=None,
        weighted_sum=False,
        flat: list[int] | None = None,
    ) -> mx.array:
        """Decode step that keeps the GPU busy while slow reads are pending."""
        c = self.cache
        if flat is None:
            flat = indices.reshape(-1).tolist()
        hit = [e in c.slot_of for e in flat]
        hit_pos = [p for p, h in enumerate(hit) if h]
        flat_x = x.reshape(-1, x.shape[-1])
        k = indices.shape[-1]
        y_hit = None

        def on_slow_read():
            nonlocal y_hit
            if hit_pos:
                y_hit = self._glu_routes(flat_x, flat, hit_pos, k)
                mx.async_eval(y_hit)
            return y_hit

        slow = c.ensure_ids(flat, on_slow_read)
        if y_hit is None:
            out = c.glu(
                x, mx.take(c.map, indices), scores=scores, weighted_sum=weighted_sum
            )
        else:
            miss_pos = [p for p, h in enumerate(hit) if not h]
            y = mx.concatenate(
                [y_hit, self._glu_routes(flat_x, flat, miss_pos, k)], axis=0
            )
            back = [0] * len(flat)
            for row, p in enumerate(hit_pos + miss_pos):
                back[p] = row
            out = mx.take(y, mx.array(back, dtype=mx.int32), axis=0)
            out = out.reshape(indices.shape + (y.shape[-1],))
        if slow:
            mx.async_eval(out)
        return out

    def _forward_expert_major(self, flat_x: mx.array, ids: list[int], k: int):
        """Routes sorted by expert (resident first), cut into chunks of ``capacity`` experts."""
        c = self.cache
        d_model = flat_x.shape[-1]
        ids_np = np.asarray(ids, dtype=np.int64)
        order, sorted_ids, cuts = expert_groups(c, ids_np)
        outs = []
        try:
            for i, (start, end) in enumerate(zip(cuts[:-1], cuts[1:])):
                chunk_ids = sorted_ids[start:end]
                c.ensure_ids(np.unique(chunk_ids).tolist())
                slots = mx.take(c.map, mx.array(chunk_ids, dtype=mx.int32))
                t_idx = mx.array(order[start:end] // k, dtype=mx.int32)
                xe = mx.take(flat_x, t_idx, axis=0)
                o = c.glu(xe, slots.reshape(-1, 1))[:, 0, :]
                if i + 2 < len(cuts):
                    c.read_ahead(
                        np.unique(sorted_ids[cuts[i + 1] : cuts[i + 2]]).tolist()
                    )
                mx.eval(o)
                outs.append(o)
        finally:
            c.release_read_ahead()
        out = mx.concatenate(outs, axis=0)
        inverse = np.empty(order.size, dtype=np.int32)
        inverse[order] = np.arange(order.size, dtype=np.int32)
        return mx.take(out, mx.array(inverse), axis=0).reshape(-1, k, d_model)

    def __call__(self, x: mx.array, indices: mx.array, scores=None, weighted_sum=False):
        c = self.cache
        flat_i = indices.reshape(-1, indices.shape[-1])
        n_tok, k = flat_i.shape
        if k > c.capacity:
            raise ValueError("Expert cache capacity is smaller than routing top-k")
        fits = n_tok * k <= c.capacity or n_tok == 1
        ids = None
        if not fits:
            ids = flat_i.reshape(-1).tolist()
            fits = len(set(ids)) <= c.capacity
        if fits:
            if (
                self._overlap
                and not c.warm
                and indices.size < _sort_threshold(*c.glu.projections())
                and c.view.reader()[1] is not None
            ):
                return self._forward_overlap(
                    x, indices, scores=scores, weighted_sum=weighted_sum, flat=ids
                )
            if not c.warm:
                if ids is None:
                    c.ensure(indices)
                else:
                    c.ensure_ids(ids)
            slots = mx.take(c.map, indices)
            return c.glu(x, slots, scores=scores, weighted_sum=weighted_sum)
        y = self._forward_expert_major(x.reshape(-1, x.shape[-1]), ids, k)
        y = y.reshape(indices.shape + (x.shape[-1],))
        # Sum exactly when the module's own forward would have: it returns the
        # routes unsummed unless the call is sorted, carries float32 scores of
        # top-k 6 or 8 on half-precision activations, and the native kernel is
        # present — and the caller applies the scores itself otherwise.
        if (
            weighted_sum
            and scores is not None
            and indices.size
            >= _sort_threshold(c.glu.gate_proj, c.glu.up_proj, c.glu.down_proj)
            and scores.shape[-1] in (6, 8)
            and scores.dtype == mx.float32
            and y.dtype in (mx.float16, mx.bfloat16)
            and quant_fast.has_symbol("moe_weighted_sum")
        ):
            y = (y * scores[..., None]).sum(axis=-2).astype(y.dtype)
        return y


def _iter_deepseek_v4_switch_glus(model):
    seen = set()

    def walk(parent, key, obj, path):
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if is_deepseek_v4_switch_glu(obj):
            yield (parent, key, obj, path)
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield from walk(obj, k, v, f"{path}.{k}" if path else k)
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                yield from walk(obj, i, v, f"{path}.{i}")

    yield from walk(None, None, model, "")


def apply_deepseek_v4_moe_expert_offload(
    model,
    model_path: str | Path,
    resident_fraction: float = 0.25,
    *,
    mtp_resident: bool = False,
) -> int:
    """Wrap every covered DeepSeek V4 SwitchGLU; returns the number wrapped.

    Same contract as ``apply_moe_expert_offload``: runs before lazy weights
    materialize and skips (with a logged reason) any module the checkpoint
    does not cover.

    ``mtp_resident`` keeps the embedded MTP draft head's experts fully
    resident (glm5_next Lightning MTP + offload): the head is one decoder
    layer whose drafts the streamed backbone verifies, so streaming its
    experts would add SSD latency to every draft step. With the flag off,
    the head wraps like any other layer, exactly as before.
    """
    targets = list(_iter_deepseek_v4_switch_glus(model))
    if not targets:
        return 0
    model_dir = _resolve_model_dir(model_path)
    if model_dir is None:
        return 0
    minimum = _minimum_experts(model_dir)
    store = CheckpointExpertStore(model_dir)
    if not store:
        logger.warning(
            "deepseek_v4 moe expert offload: no safetensors under %s", model_dir
        )
        return 0
    wrapped = 0
    total_bytes = resident_bytes = 0
    staging_sizes = Counter()
    for parent, key, glu, path in targets:
        if mtp_resident and _is_mtp_path(path):
            continue
        view, reason = resolve_view(glu, store, path)
        if view is None:
            logger.info(
                "deepseek_v4 moe expert offload: skipping %s (%s)", path, reason
            )
            continue
        n_experts = glu[_PROJS[0]]["weight"].shape[0]
        capacity = min(n_experts, max(minimum, round(n_experts * resident_fraction)))
        layer_bytes = sum(
            int(np.prod(glu[proj][field].shape)) * glu[proj][field].dtype.size
            for proj in _PROJS
            for field in _fields(glu[proj])
        )
        total_bytes += layer_bytes
        resident_bytes += layer_bytes * capacity // n_experts
        new = OffloadedSwitchGLU(glu, capacity, view)
        if STAGING_AVAILABLE and not mtp_resident and capacity < n_experts:
            staging_sizes |= Counter(plan.nbytes for _, plan in new.cache._plans(0))
        if isinstance(parent, nn.Module):
            setattr(parent, key, new)
        else:
            parent[key] = new
        wrapped += 1
        _sync_and_clear_cache()

    if staging_sizes:
        _configure_staging(store, staging_sizes)

    # glm5_next decoder layers compile their FFN block at decode shapes
    # (mlx_vlm glm5_next language.py ``compile_ffn``). The offloaded block
    # manages slots host-side — LFU map, pread fetches — and cannot be
    # traced into a compiled graph: ``tolist()`` inside a trace dies with
    # "eval during function transformations". Layers that implement
    # ``compile_around_experts`` keep their pre/post-MoE FFN compiled while
    # running only the offloaded experts eagerly; others fall back to eager.
    for module in model.modules():
        if not getattr(module, "compile_ffn", False):
            continue
        if any(isinstance(c, OffloadedSwitchGLU) for c in module.modules()):
            if hasattr(module, "compile_around_experts"):
                module.compile_around_experts()
            else:
                module.compile_ffn = False
                module._ffn_c = None

    if wrapped:
        logger.info(
            "deepseek_v4 moe expert offload: wrapped %d layers at %.1f%% residency "
            "(expert tables: %.2f GB total, %.2f GB resident)%s",
            wrapped,
            100 * resident_fraction,
            total_bytes / 1e9,
            resident_bytes / 1e9,
            ", draft head resident" if mtp_resident else "",
        )
    return wrapped


__all__ = [
    "OffloadedSwitchGLU",
    "apply_deepseek_v4_moe_expert_offload",
    "is_deepseek_v4_switch_glu",
    "resolve_view",
]
