# SPDX-License-Identifier: MIT
"""oQh tensors of a DeepSeek V4.1 export.

The main export leaves out the modules the oQh plan covers. This pass loads the
source model and runs the calibration text through it a few layers at a time
(iter_layer_grams); the pass writes those modules in oQh format version 2
against their Grams and adds whole layers to the export, so each layer's
expert tensors stay in one shard.
"""

import json
import logging
import math
from pathlib import Path

import mlx.core as mx

from ... import oq
from ...oqh import targets
from ...oqh.writer import _MIN_TILES, OqhWriter
from .calibration import (
    _map_slot_indices,
    _memory_guard_headroom,
    calibration_moe_offload_fraction,
)
from .config import ModelConfig
from .loading import load
from .moe_offload import (
    ExpertOffloadPlan,
    admission_bytes,
    fit_resident_fraction,
)

logger = logging.getLogger(__name__)

# Measured extra workspace: refine writer/dequant, oQh trellis ranges and shards.
_GRAM_PASS_REFINE_RESERVE_BYTES = 16 * 1024**3
_GRAM_PASS_OQH_RESERVE_BYTES = 60 * 1024**3


def _gram_pass_samples(num_samples: int) -> int:
    # de, fr, es and code draws added by _load_oqe_refine_calibration.
    return int(num_samples) + 4 * int(oq._OQE_REFINE_EXTRA_SAMPLES)


def _gram_pass_workspace_bytes(
    source, num_samples: int, seq_length: int, layers_per_pass: int
) -> int:
    raw = json.loads((Path(source) / "config.json").read_text())
    config = ModelConfig.from_dict(raw)
    samples = _gram_pass_samples(num_samples)
    seq = int(seq_length)
    # w3 aliases w1's captured rows; down has its own.
    rows_per_sample = (
        seq * config.n_activated_experts * (config.dim + config.moe_inter_dim) * 2
    )
    # Residual stream, pre and shared sparse-index/KV state per sample.
    shared_tokens = config.index_topk + 2 * config.hc_mult
    if config.candidate_source_layer >= 0 and config.candidate_block_size > 0:
        blocks = min(
            config.candidate_topk_blocks,
            max(1, math.ceil(seq / config.candidate_block_size)),
        )
        shared_tokens += blocks
    shared_tokens += max(1, config.index_head_dim // 2)
    stream_per_sample = seq * config.hc_mult * config.dim * 2 + seq * shared_tokens * 4
    return (
        int(layers_per_pass) * samples * rows_per_sample + samples * stream_per_sample
    )


def _gram_pass_reserve_bytes(source, reserve_bytes: int) -> int:
    raw = json.loads((Path(source) / "config.json").read_text())
    mapping = json.loads((Path(source) / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    plan = ExpertOffloadPlan(source, raw, mapping, ModelConfig.from_dict(raw), 1.0)
    try:
        layer_bytes = max(plan.layer_bytes.values(), default=0)
    finally:
        plan.close()
    return min(max(0, int(reserve_bytes)), 10 * layer_bytes)


def _calibration_gram_fraction(
    source,
    requested_fraction: float | None,
    *,
    num_samples: int,
    seq_length: int,
    layers_per_pass: int,
    reserve_bytes: int,
) -> float | None:
    ceiling, soft, used = _memory_guard_headroom()
    if ceiling <= 0:
        return requested_fraction
    workspace = _gram_pass_workspace_bytes(
        source, num_samples, seq_length, layers_per_pass
    ) + _gram_pass_reserve_bytes(source, reserve_bytes)
    samples = _gram_pass_samples(num_samples)
    limit = min(ceiling, soft) if soft > 0 else ceiling
    if requested_fraction is None:
        resident = admission_bytes(
            source, 1.0, engram_ssd_offload=True, mtp_resident=False
        )
        if resident + workspace > limit - used:
            raise RuntimeError(
                "V4.1 gram pass with MoE expert offload disabled needs about "
                f"{oq._format_size(resident + workspace)} resident memory and Gram "
                f"workspace for {samples} calibration samples "
                f"({layers_per_pass} layers per pass), above the "
                f"{oq._format_size(max(0, limit - used))} available under the oMLX "
                "Memory Guard settings. Enable MoE expert offload for this model "
                "in Model Settings, unload other models, or free memory."
            )
        return None
    budget = limit - used - workspace
    if budget <= 0:
        raise RuntimeError(
            "V4.1 gram pass needs about "
            f"{oq._format_size(workspace)} of Gram workspace for {samples} "
            f"calibration samples ({layers_per_pass} layers per pass), above the "
            f"{oq._format_size(max(0, limit - used))} available under the oMLX "
            "Memory Guard settings. Unload other models or free memory."
        )
    fitted = fit_resident_fraction(
        source, budget, engram_ssd_offload=True, mtp_resident=False
    )
    if fitted is None:
        raise RuntimeError(
            "V4.1 gram pass for "
            f"{samples} calibration samples ({layers_per_pass} layers per pass) "
            f"needs about {oq._format_size(workspace)} of Gram workspace; even the "
            "minimum MoE expert offload resident fraction does not fit the "
            f"{oq._format_size(max(0, limit - used))} available under the oMLX "
            "Memory Guard settings. Unload other models or free memory."
        )
    if fitted < requested_fraction:
        logger.info(
            "V4.1 gram pass with MoE offload: resident fraction %g -> %g "
            "(%d calibration samples, %d layers per pass, workspace %s)",
            requested_fraction,
            fitted,
            samples,
            layers_per_pass,
            oq._format_size(workspace),
        )
        return float(fitted)
    return requested_fraction


class _OffloadedGramCapture(oq._ImatrixCaptureWrapper):
    def __init__(self, module, collector, name, slots, mapping_cache):
        super().__init__(module, name, collector)
        object.__setattr__(self, "_slots", slots)
        object.__setattr__(self, "_mapping_cache", mapping_cache)

    def __call__(self, *args, **kwargs):
        if args:
            indices = args[1] if len(args) > 1 else kwargs.get("indices")
            if indices is not None:
                mx.eval(indices)
                cache = self._mapping_cache
                if cache[0] is indices:
                    mapped = cache[1]
                else:
                    mapped = _map_slot_indices(self._slots, indices)
                    cache[0], cache[1] = indices, mapped
                if mapped is not None and mapped.size and (mapped >= 0).all():
                    self._collector.collect_switch(
                        self._name, self._module, args[0], mapped
                    )
        return self._module(*args, **kwargs)


def _install_offloaded_gram_capture(layer, collector, prefix, names):
    oe = getattr(getattr(layer, "ffn", None), "experts", None)
    slots = getattr(oe, "slots", None)
    if slots is None:
        return []
    expert = slots.expert
    handles = []
    mapping_cache = [None, None]
    for proj in ("w1", "w3", "w2"):
        name = f"{prefix}ffn.experts.{proj}"
        if name not in names:
            continue
        module = getattr(expert, proj, None)
        if module is None:
            continue
        setattr(
            expert,
            proj,
            _OffloadedGramCapture(module, collector, name, slots, mapping_cache),
        )
        handles.append((expert, proj, module))
    return handles


def _restore_offloaded_gram_capture(handles):
    for expert, proj, module in handles:
        setattr(expert, proj, module)


class _OffloadedRangeField:
    def __init__(self, owner, field):
        self._owner = owner
        self._field = field
        self.shape = owner._fields[field]

    def __getitem__(self, key):
        if not isinstance(key, slice):
            raise TypeError("Offloaded source weights are read by range slices")
        return self._owner._fetch(key)[self._field]


class _OffloadedSourceExperts:
    def __init__(self, plan, prefix, proj):
        self._plan = plan
        self._prefix = prefix
        self._proj = proj
        spec = plan.layers[prefix][proj]
        self.bits = spec.get("bits") if spec else None
        self.mode = spec.get("mode") if spec else None
        self.group_size = spec.get("group_size", 32) if spec else None
        sample = plan.fetch(prefix, proj, 0)
        self._fields = {
            key: (plan.count, *tuple(value.shape)) for key, value in sample.items()
        }
        self._range = None
        self._range_fields = None

    def __contains__(self, key):
        return key in self._fields

    def get(self, key, default=None):
        return _OffloadedRangeField(self, key) if key in self._fields else default

    def __getattr__(self, key):
        fields = object.__getattribute__(self, "_fields")
        if key in fields:
            return _OffloadedRangeField(self, key)
        raise AttributeError(key)

    def _fetch(self, key):
        first, stop, step = key.indices(self._fields["weight"][0])
        if step != 1 or first >= stop:
            raise ValueError("Unsupported offloaded source expert range")
        if self._range == (first, stop):
            return self._range_fields
        parts = [
            self._plan.fetch(self._prefix, self._proj, expert)
            for expert in range(first, stop)
        ]
        stacked = {
            name: mx.stack([part[name] for part in parts]) for name in self._fields
        }
        self._range = (first, stop)
        self._range_fields = stacked
        return stacked


def plan_widths(
    inventory, allocation, layer_scores, routed_scores=None
) -> dict[str, int]:
    """{module: bits} of the oQh targets within their affine plan's bytes."""
    shapes, planned = {}, {}
    for name, spec in allocation.items():
        shape = tuple(inventory[name]["shape"])
        if spec.get("mode", "affine") != "affine":
            continue
        if not targets.DEEPSEEK_V41.is_target(name, shape):
            continue
        shapes[name] = shape
        planned[name] = spec
    whole = targets.whole_units(planned)
    planned = {name: spec for name, spec in planned.items() if name in whole}
    return targets.reinvest(shapes, planned, layer_scores, routed_scores=routed_scores)


def planned_bytes(inventory, allocation, names) -> int:
    """Bytes the affine plan gives these modules."""
    return sum(
        targets._affine_bytes(tuple(inventory[n]["shape"]), allocation[n])
        for n in names
    )


def expert_layer(name: str) -> int:
    return int(name.split("layers.")[1].split(".")[0])


def iter_layer_grams(
    source,
    names: set[str],
    *,
    num_samples: int,
    seq_length: int,
    layers_per_pass: int = 2,
    reserve_bytes: int = _GRAM_PASS_REFINE_RESERVE_BYTES,
):
    """Yield (layer, {name: module}, Gram collector) for the layers of names, in order.

    Loads the source model and runs the oQe refinement calibration text through
    it a few layers at a time, as pipeline stages: each row's stream (h, pre and
    the shared cross-layer state) carries over to the next group, so no layer
    runs twice. A layer's collector holds its named modules' inputs until the
    caller resumes the generator.
    """
    layers = sorted({expert_layer(name) for name in names})
    requested_fraction = calibration_moe_offload_fraction(source)
    calibration_fraction = _calibration_gram_fraction(
        source,
        requested_fraction,
        num_samples=num_samples,
        seq_length=seq_length,
        layers_per_pass=layers_per_pass,
        reserve_bytes=reserve_bytes,
    )
    model, processor = load(
        source,
        engram_ssd_offload=True,
        moe_expert_offload_resident_fraction=calibration_fraction,
    )
    try:
        plan = getattr(model, "_moe_offload_plan", None)
        tokens = oq._load_calibration_data(
            processor.tokenizer,
            oq._OQE_REFINE_CALIB_DATASET,
            num_samples,
            seq_length,
        )
        if tokens is None or len(tokens) == 0:
            raise ValueError("V4.1 expert calibration requires nonempty text")
        core = model.language_model
        stages = (core.start_idx, core.end_idx)
        # Each row's stream after the layers run so far, the next stage's input.
        streams = [None] * len(tokens)
        stage_start = 0
        for start in range(0, len(layers), layers_per_pass):
            group = layers[start : start + layers_per_pass]
            collectors = {}
            offload_handles = {}
            core.start_idx, core.end_idx = stage_start, group[-1] + 1
            try:
                for i in group:
                    prefix = f"language_model.layers.{i}."
                    skip = frozenset(
                        prefix + n
                        for n, _ in core.layers[i].named_modules()
                        if prefix + n not in names
                    )
                    collector = oq._OQGramCollector(skip)
                    collector.install(core.layers[i], name_prefix=prefix)
                    offload_handles[i] = _install_offloaded_gram_capture(
                        core.layers[i], collector, prefix, names
                    )
                    collectors[i] = collector
                for k, row in enumerate(tokens):
                    for collector in collectors.values():
                        collector.begin_forward()
                    capture = {}
                    kwargs = {"skip_logits": True, "_stage_capture": capture}
                    if streams[k] is not None:
                        kwargs["_stage_input"] = streams[k]
                    mx.eval(core(row[None], cache=core.make_cache(), **kwargs))
                    shared = capture["shared"].values()
                    mx.eval(
                        capture["h"],
                        capture["pre"],
                        [v for v in shared if isinstance(v, mx.array)],
                    )
                    streams[k] = capture
            finally:
                core.start_idx, core.end_idx = stages
                for i in group:
                    _restore_offloaded_gram_capture(offload_handles.get(i, ()))
                    collectors[i].restore(core.layers[i])
            stage_start = group[-1] + 1
            for i in group:
                prefix = f"language_model.layers.{i}."
                modules = dict(core.layers[i].named_modules())
                named = {}
                for n in names:
                    if not n.startswith(prefix):
                        continue
                    relative = n[len(prefix) :]
                    module = modules.get(relative)
                    if module is None and relative.startswith("ffn.experts."):
                        if plan is None:
                            raise KeyError(n)
                        module = _OffloadedSourceExperts(
                            plan,
                            f"language_model.layers.{i}.ffn.experts",
                            relative.rsplit(".", 1)[-1],
                        )
                    if module is None:
                        raise KeyError(n)
                    named[n] = module
                yield i, named, collectors[i]
                collectors[i].switch_rows.clear()
                mx.clear_cache()
    finally:
        model.close()
        del model, processor
        mx.synchronize()
        mx.clear_cache()


class _Unrefined:
    output = None
    weight_map: dict = {}

    def layer_done(self, layer_idx):
        return None

    def finish(self):
        return None


class _ExportWriter(OqhWriter):
    def __init__(self, sink, plan, shapes, progress, search):
        scheme = targets.DEEPSEEK_V41
        super().__init__(_Unrefined(), plan, shapes, scheme, 0, progress, search)
        self.sink, self.bytes = sink, 0
        self._min_tiles = min(self._min_tiles, _MIN_TILES)

    def process(self, collector, modules, stats):
        super().process(collector, modules, stats)
        self._step_while(1)
        mx.clear_cache()

    def _flush_oqh(self):
        self._step_while(1)
        if self._out:
            self.sink.add(self._out)
            self.bytes += sum(v.nbytes for v in self._out.values())
            self._out = {}


def write_oqh(
    source,
    writer,
    widths: dict[str, int],
    shapes: dict[str, tuple],
    layer_scores: dict,
    *,
    routed_scores: dict | None = None,
    num_samples: int,
    seq_length: int,
    layers_per_pass: int = 2,
    progress,
    search,
) -> dict:
    """Write the planned modules in oQh format version 2 from the source model.

    Returns {"entries": {module: config entry}, "bytes": written bytes}.
    """
    plan = targets.trellis_plan(
        widths, shapes, layer_scores, routed_scores=routed_scores
    )
    export = _ExportWriter(writer, plan, shapes, progress, search)
    grams = iter_layer_grams(
        source,
        set(widths),
        num_samples=num_samples,
        seq_length=seq_length,
        layers_per_pass=layers_per_pass,
        reserve_bytes=_GRAM_PASS_OQH_RESERVE_BYTES,
    )
    for i, modules, collector in grams:
        export.process(collector, modules, {})
        export.layer_done(i)
        logger.info("V4.1 oQh: layer %d done", i)
    export.finish()
    return {"entries": export.entries, "bytes": export.bytes}
