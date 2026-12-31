# SPDX-License-Identifier: MIT
"""oQh tensors of a DeepSeek V4.1 export.

The main export leaves out the modules the oQh plan covers. This pass loads the
source model and runs the calibration text through it a few layers at a time
(iter_layer_grams); the pass writes those modules in oQh format version 2
against their Grams and adds whole layers to the export, so each layer's
expert tensors stay in one shard.
"""

import logging

import mlx.core as mx

from ... import oq
from ...oqh import targets
from ...oqh.writer import OqhWriter
from .loading import load

logger = logging.getLogger(__name__)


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
):
    """Yield (layer, {name: module}, Gram collector) for the layers of names, in order.

    Loads the source model and runs the oQe refinement calibration text through
    it a few layers at a time, as pipeline stages: each row's stream (h, pre and
    the shared cross-layer state) carries over to the next group, so no layer
    runs twice. A layer's collector holds its named modules' inputs until the
    caller resumes the generator.
    """
    layers = sorted({expert_layer(name) for name in names})
    model, processor = load(source, engram_ssd_offload=True)
    try:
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
                for i, collector in collectors.items():
                    collector.restore(core.layers[i])
            stage_start = group[-1] + 1
            for i in group:
                prefix = f"language_model.layers.{i}."
                modules = dict(core.layers[i].named_modules())
                named = {
                    n: modules[n[len(prefix) :]] for n in names if n.startswith(prefix)
                }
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
    )
    for i, modules, collector in grams:
        export.process(collector, modules, {})
        export.layer_done(i)
        logger.info("V4.1 oQh: layer %d done", i)
    export.finish()
    return {"entries": export.entries, "bytes": export.bytes}
