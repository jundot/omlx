# SPDX-License-Identifier: Apache-2.0
"""Flint routed experts written in the rotated oQh version 1 format."""

from __future__ import annotations

import math

import mlx.core as mx

from .. import oq
from . import flint_quantize
from . import format as fmt
from .writer import OqhWriter


class FlintWriter(OqhWriter):
    """Write Flint's routed projections with the v1 rounding recipe."""

    def __init__(
        self,
        refine,
        target_bits,
        shapes,
        scheme,
        shard_index,
        progress,
        dtype,
        group_size,
    ):
        self.refine = refine
        self.output = refine.output
        self.weight_map = refine.weight_map
        self.target_bits = target_bits
        self.shapes = shapes
        self.scheme = scheme
        self.shard_index = shard_index
        self.progress = progress
        self.dtype = dtype
        self.group_size = group_size
        self.entries = {}
        self._out = {}
        self._signs = {}
        self._completed = 0
        self._total = sum(math.prod(shapes[name]) for name in target_bits)

    def _signs_for(self, name, width):
        key, block = self.scheme.rotation(name, width)
        if key not in self._signs:
            self._signs[key] = mx.array(fmt.make_signs(key, width), mx.float32)
        return self._signs[key], block

    def _quantize(self, weight, gram, bits, signs, block):
        if self.group_size is None:
            packed, scale, before, after = flint_quantize.quantize(
                weight, gram, bits, signs, block
            )
            return {"weight": packed, "rscale": scale}, before, after
        packed, scales, biases, before, after = flint_quantize.quantize_affine(
            weight, gram, bits, signs, block, self.group_size
        )
        return (
            {
                "weight": packed,
                "oqh_scales": scales,
                "oqh_biases": biases,
            },
            before,
            after,
        )

    def process(self, collector, modules, stats):
        rest = {
            name: module
            for name, module in modules.items()
            if name not in self.target_bits
        }
        owners = {}
        for name, module in modules.items():
            if name in self.target_bits:
                owners.setdefault(collector.owner(name), []).append((name, module))
        for owner, items in owners.items():
            for name, module in items:
                count, rows, width = self.shapes[name]
                bits = self.target_bits[name]
                signs, block = self._signs_for(name, width)
                ranges = []
                for first, stop in collector.expert_ranges(owner, count, width, rows):
                    gram = oq._shrunk_gram(collector.switch_gram(owner, first, stop))
                    weight = oq._float_experts(module, first, stop)
                    parts, before, after = self._quantize(
                        weight, gram, bits, signs, block
                    )
                    ranges.append(parts)
                    stats["oqh_before"] = stats.get("oqh_before", 0.0) + before
                    stats["oqh_after"] = stats.get("oqh_after", 0.0) + after
                    self._completed += (stop - first) * rows * width
                    self.progress(self._completed, self._total)
                    del gram, weight
                    mx.clear_cache()
                for suffix in ranges[0]:
                    value = mx.concatenate([part[suffix] for part in ranges], 0)
                    if suffix != "weight":
                        value = value.astype(self.dtype)
                    self._out[f"{name}.{suffix}"] = value
                self._out[f"{name}.oqh_signs"] = signs.reshape(-1, block).astype(
                    self.dtype
                )
                self.entries[name] = fmt.config_entry(bits, block, self.group_size)
                stats["oqh_tensors"] = len(self.entries)
            collector.switch_rows.pop(owner)
            mx.clear_cache()
        oq._refine_captured(collector, rest, self, stats)

    def finish(self):
        missing = sorted(set(self.target_bits) - set(self.entries))
        if missing:
            raise RuntimeError(
                f"oQh: {len(missing)} tensors got no calibration input, first: {missing[:3]}"
            )
        self.refine.finish()
        self._flush_oqh()
