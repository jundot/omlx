# SPDX-License-Identifier: Apache-2.0
"""Layer-streamed Fisher sensitivity for DeepSeek V4.1 with MoE expert offload."""

import functools
import json
import logging
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from ... import oq as core_oq
from ... import oq_sensitivity
from .calibration import _memory_guard_headroom
from .config import ModelConfig
from .moe_offload import ExpertOffloadPlan, fit_resident_fraction
from .quantization import QuantizedProjection

logger = logging.getLogger(__name__)

_CAPTURE_OVERHEAD = 4 * 1024**3
_SENSITIVITY_RESERVE_BYTES = 8 * 1024**3


def offloaded_sensitivity_fraction(
    source,
    requested_fraction: float | None,
    *,
    config: dict,
    num_samples: int,
    seq_length: int,
) -> float | None:
    if requested_fraction is None:
        return None
    ceiling, soft, used = _memory_guard_headroom()
    if ceiling <= 0:
        return requested_fraction
    text = config.get("text_config") or config
    dim = int(text.get("hidden_size") or text.get("dim"))
    moe_inter = int(text.get("moe_intermediate_size") or text.get("moe_inter_dim"))
    n_layers = int(text.get("num_hidden_layers") or text.get("n_layers"))
    n_routed = int(text.get("n_routed_experts") or text.get("n_experts"))
    hc_mult = int(text.get("hc_mult", 1))
    samples = int(num_samples)
    seq = int(seq_length)
    capture = samples * n_layers * seq * hc_mult * dim * 2
    raw = json.loads((Path(source) / "config.json").read_text())
    mapping = json.loads((Path(source) / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    plan = ExpertOffloadPlan(source, raw, mapping, ModelConfig.from_dict(raw), 1.0)
    try:
        layer_bytes = max(plan.layer_bytes.values(), default=0)
    finally:
        plan.close()
    w2_dequant = n_routed * dim * moe_inter * 2
    deltas = samples * seq * hc_mult * dim * 4
    fetch_peak = 2 * layer_bytes
    width_peak = layer_bytes + w2_dequant + w2_dequant // 4
    workspace = (
        capture
        + _CAPTURE_OVERHEAD
        + max(fetch_peak, width_peak)
        + deltas
        + _SENSITIVITY_RESERVE_BYTES
    )
    limit = min(ceiling, soft) if soft > 0 else ceiling
    budget = limit - used - workspace
    if budget <= 0:
        raise RuntimeError(
            "V4.1 sensitivity with MoE offload needs about "
            f"{core_oq._format_size(workspace)} of layer-streaming workspace, "
            f"above the {core_oq._format_size(max(0, limit - used))} available "
            "under the oMLX Memory Guard settings. Unload other models or free "
            "memory."
        )
    fitted = fit_resident_fraction(
        source, budget, engram_ssd_offload=True, mtp_resident=False
    )
    if fitted is None:
        raise RuntimeError(
            "V4.1 sensitivity with MoE offload needs about "
            f"{core_oq._format_size(workspace)} of layer-streaming workspace; "
            "even the minimum MoE expert offload resident fraction does not fit "
            f"the {core_oq._format_size(max(0, limit - used))} available under "
            "the oMLX Memory Guard settings. Unload other models or free memory."
        )
    if fitted < requested_fraction:
        logger.info(
            "V4.1 sensitivity with MoE offload: resident fraction %g -> %g "
            "(%d calibration samples, workspace %s)",
            requested_fraction,
            fitted,
            samples,
            core_oq._format_size(workspace),
        )
        return float(fitted)
    return requested_fraction


class _TrackedShared(dict):
    def __init__(self, target):
        super().__init__(target)
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "reads", set())
        object.__setattr__(self, "writes", set())

    def __getitem__(self, key):
        self.reads.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.reads.add(key)
        return super().get(key, default)

    def __contains__(self, key):
        self.reads.add(key)
        return super().__contains__(key)

    def __setitem__(self, key, value):
        self.writes.add(key)
        self._target[key] = value
        super().__setitem__(key, value)


class _CaptureBlock:
    def __init__(self, index, block, rows, outputs, last_index):
        object.__setattr__(self, "_index", index)
        object.__setattr__(self, "_block", block)
        object.__setattr__(self, "_rows", rows)
        object.__setattr__(self, "_outputs", outputs)
        object.__setattr__(self, "_last_index", last_index)

    def __contains__(self, name):
        return name in self._block

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_block"), name)

    def __call__(self, h, pre, cache, shared, start, image_mask=None, ced_tail=None):
        rows = object.__getattribute__(self, "_rows")
        block = object.__getattribute__(self, "_block")
        before = dict(shared)
        cache_snapshot = cache.extract(0)
        tracked = _TrackedShared(shared)
        out = block(h, pre, cache, tracked, start, image_mask, ced_tail=ced_tail)
        rows.append(
            (
                h,
                pre,
                cache_snapshot,
                before,
                dict(shared),
                tuple(sorted(tracked.reads)),
                tuple(sorted(tracked.writes)),
                start,
                image_mask,
                ced_tail,
            )
        )
        if object.__getattribute__(self, "_index") == object.__getattribute__(
            self, "_last_index"
        ):
            object.__getattribute__(self, "_outputs").append(out)
        return out


def _capture_layer_calls(model, calib_data, progress=None):
    core = model.language_model
    layers = list(core.layers)
    rows = [[] for _ in layers]
    last_outputs = []
    last = len(layers) - 1
    wrapped = [
        _CaptureBlock(i, layer, rows[i], last_outputs, last)
        for i, layer in enumerate(layers)
    ]
    total = len(calib_data)
    try:
        core.layers = wrapped
        for index, row in enumerate(calib_data):
            cache = core.make_cache()
            out = core(row[None], cache=cache, skip_logits=True)
            mx.eval(out, [item.state for item in cache])
            del out, cache
            mx.clear_cache()
            if progress is not None:
                progress("capture", index + 1, total)
            if (index + 1) % 8 == 0 or index + 1 == total:
                logger.info(
                    "V4.1 sensitivity: captured %d/%d samples",
                    index + 1,
                    total,
                )
    finally:
        core.layers = layers
    if any(len(r) != len(last_outputs) for r in rows) or not last_outputs:
        raise RuntimeError("V4.1 sensitivity capture missed decoder layers")
    return rows, last_outputs


def _full_expert(plan, prefix, template):
    expert_cls = type(template)
    expert = expert_cls.__new__(expert_cls)
    nn.Module.__init__(expert)
    expert._limit = template._limit
    for proj in ("w1", "w3", "w2"):
        sample = plan.fetch(prefix, proj, 0)
        parts = [sample]
        for number in range(1, plan.count):
            parts.append(plan.fetch(prefix, proj, number))
        fields = {key: mx.stack([part[key] for part in parts]) for key in sample}
        del parts
        mx.eval(list(fields.values()))
        original = getattr(template, proj)
        if isinstance(original, QuantizedProjection):
            module = QuantizedProjection(
                fields["weight"],
                fields["scales"],
                bits=original.bits,
                mode=original.mode,
                biases=fields.get("biases"),
                group_size=original.group_size,
                quantize_input=original.quantize_input,
            )
        else:
            module = type(original).__new__(type(original))
            nn.Module.__init__(module)
            module.weight = fields["weight"]
        setattr(expert, proj, module)
    return expert


def _run_block_h(block, record, h):
    _h, pre, cache, shared_before, _, _, _, start, image_mask, ced_tail = record
    out = block(
        h,
        pre,
        cache.extract(0),
        dict(shared_before),
        start,
        image_mask,
        ced_tail=ced_tail,
    )
    return out[0]


def _is_differentiable_state(value):
    return isinstance(value, mx.array) and mx.issubdtype(value.dtype, mx.floating)


def _shared_layout(record):
    before, after = record[3], record[4]
    reads, writes = record[5], record[6]
    read_keys = tuple(key for key in reads if _is_differentiable_state(before.get(key)))
    write_keys = tuple(
        key for key in writes if _is_differentiable_state(after.get(key))
    )
    return read_keys, write_keys


def _run_block_state(block, record, read_keys, write_keys, h, pre, *shared_values):
    (
        _h,
        _pre,
        cache,
        shared_before,
        _after,
        _reads,
        _writes,
        start,
        image_mask,
        ced_tail,
    ) = record
    shared = dict(shared_before)
    for key, value in zip(read_keys, shared_values):
        shared[key] = value
    out = block(
        h,
        pre,
        cache.extract(0),
        shared,
        start,
        image_mask,
        ced_tail=ced_tail,
    )
    return (out[0], out[1], *(shared[key] for key in write_keys))


def _head_cotangent(core, h, pre, key):
    reference, categorical = oq_sensitivity._output(core._stage_output(h, pre, False))
    sample = oq_sensitivity._sample(mx.stop_gradient(reference), categorical, key)

    def log_likelihood(hidden, pre_state):
        out = core._stage_output(hidden, pre_state, False)
        return oq_sensitivity._picked(
            oq_sensitivity._output(out)[0], sample, categorical
        )

    _, grads = mx.vjp(
        log_likelihood,
        [h, pre],
        [mx.array(1.0, dtype=mx.float32)],
    )
    mx.eval(grads)
    return grads[0], grads[1]


def measure_offloaded_sensitivity(
    model,
    tokenizer,
    config,
    oq_level,
    *,
    calib_dataset="code_multilingual",
    num_samples=64,
    seq_length=256,
    hadamard=False,
    progress=None,
):
    calib_data = core_oq._load_calibration_data(
        tokenizer,
        dataset=calib_dataset,
        num_samples=num_samples,
        seq_length=seq_length,
    )
    if calib_data is None:
        return {}
    routed = core_oq._sensitivity_routes(config, oq_level, hadamard)
    core = model.language_model
    plan = model._moe_offload_plan
    blocks = list(core.layers)
    groups = ["other", "routed"] if routed else ["other"]
    with oq_sensitivity._differentiable(model):
        rows, last_outputs = _capture_layer_calls(model, calib_data, progress=progress)
        n_rows = len(last_outputs)
        keys = mx.random.split(mx.random.key(0), n_rows)
        cotangents = [
            [
                _head_cotangent(core, h, pre, subkey)
                for subkey in mx.random.split(keys[row], oq_sensitivity._LABEL_SAMPLES)
            ]
            for row, (h, pre) in enumerate(last_outputs)
        ]
        del last_outputs
        state_cots = [[{} for _ in cotangents[row]] for row in range(n_rows)]
        fisher = [{group: {} for group in groups} for _ in range(n_rows)]
        for layer in range(len(blocks) - 1, -1, -1):
            block = blocks[layer]
            records = rows[layer]
            rows[layer] = None
            original = block.ffn.experts
            prefix = f"language_model.layers.{layer}.ffn.experts"
            template = original.slots.expert
            full = _full_expert(plan, prefix, template)
            block.ffn.experts = full
            try:
                targets = core_oq._block_sensitivity_targets(
                    block, config, oq_level, routed=routed
                )
                propagated = []
                propagated_states = []
                for row, record in enumerate(records):
                    h_in, pre_in = record[0], record[1]
                    before, after = record[3], record[4]
                    read_keys, write_keys = _shared_layout(record)
                    primals = [h_in, pre_in] + [before[key] for key in read_keys]

                    def step(
                        *values,
                        block=block,
                        record=record,
                        read_keys=read_keys,
                        write_keys=write_keys,
                    ):
                        return _run_block_state(
                            block, record, read_keys, write_keys, *values
                        )

                    passed = []
                    next_states = []
                    for index, (cotangent_h, cotangent_pre) in enumerate(
                        cotangents[row]
                    ):
                        state_after = state_cots[row][index]
                        out_cots = [cotangent_h, cotangent_pre] + [
                            state_after.get(key, mx.zeros_like(after[key]))
                            for key in write_keys
                        ]
                        _, grads = mx.vjp(step, primals, out_cots)
                        read_grads = {
                            key: grads[2 + i] for i, key in enumerate(read_keys)
                        }
                        new_state = {}
                        for key, old in before.items():
                            if not _is_differentiable_state(old):
                                continue
                            grad = read_grads.get(key)
                            if key in write_keys:
                                new_state[key] = (
                                    grad if grad is not None else mx.zeros_like(old)
                                )
                                continue
                            carry = state_after.get(key)
                            if grad is None:
                                if carry is not None:
                                    new_state[key] = carry
                            elif carry is None:
                                new_state[key] = grad
                            else:
                                new_state[key] = grad + carry
                        passed.append((grads[0], grads[1]))
                        next_states.append(new_state)
                    mx.eval(
                        [value for pair in passed for value in pair]
                        + [value for state in next_states for value in state.values()]
                    )
                    propagated.append(passed)
                    propagated_states.append(next_states)
                for group in groups:
                    tensors = targets.get(group)
                    runs = [
                        functools.partial(_run_block_h, block, record, record[0])
                        for record in records
                    ]
                    deltas = oq_sensitivity._deltas(runs, tensors) if tensors else None
                    for row in range(n_rows):
                        delta = None if deltas is None else deltas[row]
                        value = 0.0
                        for cotangent_h, _cotangent_pre in cotangents[row]:
                            dot = oq_sensitivity._token_dot(cotangent_h, delta)
                            value = value + dot * dot / oq_sensitivity._LABEL_SAMPLES
                        fisher[row][group][layer] = value
                    mx.eval([fisher[row][group][layer] for row in range(n_rows)])
                cotangents = propagated
                state_cots = propagated_states
            finally:
                block.ffn.experts = original
                del targets, full
                mx.clear_cache()
            done = len(blocks) - layer
            if progress is not None:
                progress("measure", done, len(blocks))
            logger.info(
                "V4.1 sensitivity: layer %d done (%d/%d)",
                layer,
                done,
                len(blocks),
            )
    scores = {group: dict.fromkeys(range(len(blocks)), 0.0) for group in groups}
    for row_fisher in fisher:
        oq_sensitivity._add_normalized(scores, row_fisher)
    return core_oq._sensitivity_from_maps(scores, config, oq_level)
