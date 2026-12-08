"""The oQh pass of an oQ build.

The main oQ pass writes every tensor except the oQh targets. This pass walks
the original model layer by layer like the oQe refinement, collects each
target's input Gram and writes every target in oQh format version 2 (see
``omlx.oqh.trellis``) into new shards, as trellis codes from ``quantize`` at the
code ``targets.trellis_plan`` gave it. The other affine tensors the walk sees
get the usual oQe code refinement.
"""

from __future__ import annotations

import functools
import math

import mlx.core as mx
import numpy as np

from .. import oq
from . import quantize, targets

_MIN_TILES = 16384
_RANGE_FLOAT32_BYTES = 8 << 30


def _float_weight(module) -> mx.array:
    """The module's weight as floats, dequantizing a quantized calibration source."""
    w = module.weight
    if mx.issubdtype(w.dtype, mx.floating):
        return w
    return mx.dequantize(
        w,
        module.scales,
        getattr(module, "biases", None),
        group_size=module.group_size,
        bits=module.bits,
        mode=getattr(module, "mode", "affine"),
    )


class OqhWriter:
    """Writes oQh targets; the other refinable tensors go to the oQe refine writer.

    progress(done, total) is called with trellis tiles after each search step.
    """

    def __init__(
        self,
        refine,
        plan: dict,
        shapes: dict,
        scheme,
        shard_index,
        progress,
        search=None,
    ):
        self.refine = refine
        self.scheme = scheme
        self.output = refine.output
        self.weight_map = refine.weight_map
        self.specs = plan["tensors"]
        self.shapes = shapes
        self.shard_index = shard_index
        self.progress = progress
        self.entries: dict[str, dict] = {}
        self.done: set[str] = set()
        self.engine = quantize.Engine(search)
        self.total_tiles = sum(math.prod(shapes[p]) // 256 for p in self.specs)
        self._out: dict[str, mx.array] = {}
        self._parts: dict[str, dict[int, dict]] = {}

    def _emit(self, path, code, experts, shared_isign, total, first, tensors):
        parts = self._parts.setdefault(path, {})
        parts[first] = tensors
        if sum(len(t["tq_words"]) for t in parts.values()) < total:
            return
        ranges = [parts[f] for f in sorted(parts)]
        del self._parts[path]
        joined = {
            name: np.concatenate([t[name] for t in ranges])
            for name in ("tq_words", "tq_rscale", "tq_osign")
        }
        joined["tq_isign"] = ranges[0]["tq_isign"]
        if not experts:
            for name in ("tq_words", "tq_rscale", "tq_osign"):
                joined[name] = joined[name][0]
        elif not shared_isign:
            joined["tq_isign"] = np.stack([joined["tq_isign"]] * total)
        for name, value in joined.items():
            self._out[f"{path}.{name}"] = mx.array(value)
        self.entries[path] = {"code": code}

    def _start(
        self,
        path,
        w,
        grams,
        key_path,
        factors,
        experts,
        shared_isign=True,
        span=None,
    ):
        code = self.specs[key_path]["code"]
        n_exp, n, k = w.shape
        first, total = span or (0, n_exp)
        key = self.scheme.rotation(key_path, k)[0]
        ineg = quantize.negative_signs(key, k)
        if key not in factors:
            factors[key] = quantize.factor(grams.reshape(-1, k, k), ineg)
        oneg = np.stack(
            [
                quantize.negative_signs(f"{path}.{e}", n)
                for e in range(first, first + n_exp)
            ]
        )
        done = functools.partial(
            self._emit, path, code, experts, shared_isign, total, first
        )
        self.engine.jobs.append(quantize.Job(code, w, ineg, oneg, factors[key], done))

    def _dense(self, gram, items) -> None:
        factors = {}
        shared = {}
        for name, module in items:
            w = _float_weight(module)
            self.done.add(name)
            base, proj = name.rsplit(".", 1)
            if base.endswith(".shared_expert") and proj != "down_proj":
                shared.setdefault(base, {})[proj] = (name, w)
                continue
            self._start(name, w[None], gram, name, factors, experts=False)
        for base, parts in shared.items():
            (gate, wg), (_, wu) = parts["gate_proj"], parts["up_proj"]
            w = mx.concatenate([wg, wu])[None]
            self._start(f"{base}.gate_up_proj", w, gram, gate, factors, experts=False)

    def _experts(self, collector, owner, items) -> None:
        by = {targets.expert_projection(n)[1]: (n, m) for n, m in items}
        n_exp = int(items[0][1].weight.shape[0])
        self.done.update(n for n, _ in items)
        jobs = []
        if "gate" in by:
            (gate, gm), (_, um) = by["gate"], by["up"]
            base = targets.expert_projection(gate)[0]

            def weights(a, b, gm=gm, um=um):
                return mx.concatenate(
                    [oq._float_experts(gm, a, b), oq._float_experts(um, a, b)], 1
                )

            n, k = self.shapes[gate][-2:]
            jobs.append((f"{base}.gate_up_proj", gate, weights, True, 2 * n, k))
        if "down" in by:
            down, dm = by["down"]
            base = targets.expert_projection(down)[0]
            jobs.append(
                (
                    f"{base}.down_proj",
                    down,
                    functools.partial(oq._float_experts, dm),
                    False,
                    *self.shapes[down][-2:],
                )
            )
        for path, key_path, weights, shared_isign, n, k in jobs:
            step = max(1, _RANGE_FLOAT32_BYTES // (4 * k * (n + k)))
            for a in range(0, n_exp, step):
                b = min(n_exp, a + step)
                self._start(
                    path,
                    weights(a, b),
                    collector.switch_gram(owner, a, b),
                    key_path,
                    {},
                    experts=True,
                    shared_isign=shared_isign,
                    span=(a, n_exp),
                )
                self._step_while(_MIN_TILES)

    def _step_while(self, min_tiles: int) -> None:
        while self.engine.jobs and self.engine.pending_tiles() >= min_tiles:
            self.engine.step()
            self.progress(self.engine.tiles_done, self.total_tiles)

    def process(self, collector, modules: dict, stats: dict) -> None:
        mine = {n: m for n, m in modules.items() if n in self.specs}
        rest = {n: m for n, m in modules.items() if n not in self.specs}
        owners: dict[str, list] = {}
        for name, module in mine.items():
            owners.setdefault(collector.aliases.get(name, name), []).append(
                (name, module)
            )
        for owner, items in owners.items():
            if owner in collector.grams:
                self._dense(collector.grams[owner], items)
            elif owner in collector.switch_rows:
                self._experts(collector, owner, items)
                collector.switch_rows.pop(owner)
            mx.clear_cache()
        stats["oqh_tensors"] = len(self.done)
        oq._refine_captured(collector, rest, self, stats)
        self._step_while(_MIN_TILES)
        mx.clear_cache()

    def spec(self, base: str):
        return self.refine.spec(base)

    def read(self, base: str):
        return self.refine.read(base)

    def write(self, base: str, packed) -> None:
        self.refine.write(base, packed)

    def layer_done(self, layer_idx: int) -> None:
        self.refine.layer_done(layer_idx)
        if sum(v.nbytes for v in self._out.values()) >= oq._MAX_SHARD_BYTES:
            self._flush_oqh()

    def _flush_oqh(self) -> None:
        if not self._out:
            return
        self.shard_index += 1
        shard = f"model-{self.shard_index:05d}-of-PLACEHOLDER.safetensors"
        mx.save_safetensors(
            str(self.output / shard), self._out, metadata={"format": "mlx"}
        )
        for key in self._out:
            self.weight_map[key] = shard
        self._out = {}
        mx.clear_cache()

    def finish(self) -> None:
        missing = sorted(set(self.specs) - self.done)
        if missing:
            raise RuntimeError(
                f"oQh: {len(missing)} tensors got no calibration input, "
                f"first: {missing[:3]}"
            )
        self._step_while(1)
        self.refine.finish()
        self._flush_oqh()
