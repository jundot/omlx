# SPDX-License-Identifier: Apache-2.0
"""Three staggered Nano prefill tiles on the M4 Max GPU and its one Neural Engine.

The Neural Engine runs every attention input projection and both shared-expert
projections. The GPU runs the routed experts and everything else. Within one
tile these mostly wait for each other, so up to three consecutive 2048-token
tiles run part of a layer apart: while the GPU works on one, the Neural Engine
serves another. The operation order comes from list scheduling with measured durations.
"""

from __future__ import annotations

import logging
import time

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import CacheList

from ...custom_kernels.quant_matmul import ane as ane_fast
from ..moe_routes import sort_routes
from . import prefill_m3
from .ane_prefill import (
    _compile_planned_banks,
    _is_eligible_affine_linear,
    _pad_tokenwise,
    _run_layer_chunk,
)
from .kernels import project, wide_read2_rms_norm
from .moe import MistralLatentMoE, _expert_output, clamped_relu2

logger = logging.getLogger(__name__)

TILE = 2048
# Shorter tiles are faster on the GPU alone.
_MIN_SINGLE = 1792
_MIN_LAST = 1024
_MAX_TILES = 3
_SLOTS = 4
# clamped_relu2 reaches 16**2, which W2 sums would carry out of FP16 range.
_W2_SCALE = 16.0
# Milliseconds per 2048-token tile on a 40-core M4 Max.
_COST = {
    "wqkv": 17.0,
    "qkv": 5.0,
    "gdp": 6.8,
    "mqa": 14.0,
    "experts_up": 14.5,
    "experts_down": 10.4,
    "shared_w1": 5.1,
    "shared_w2": 5.6,
    "shared_gpu": 8.2,
    "dense": 22.0,
    "small": 0.4,
}


def supported_chip() -> bool:
    return prefill_m3._CHIP == "Apple M4 Max"


def _operations(kinds, tiles):
    """Map each operation to its unit, duration and dependencies.

    ``kinds`` holds one ``(is_linear_attention, mlp)`` pair per layer, where
    ``mlp`` is ``"moe"``, ``"dense"`` or ``None``.
    """
    cost, ops = _COST, {}
    for tile in range(tiles):
        previous = []
        for i, (linear, mlp) in enumerate(kinds):
            at = (tile, i)
            ops["attn_in", *at] = ("ane", cost["wqkv" if linear else "qkv"], previous)
            needs = [("attn_in", *at), *previous]
            if tile:
                # Each tile reads the cache the previous one leaves behind.
                needs.append(("attn", tile - 1, i))
            ops["attn", *at] = ("gpu", cost["gdp" if linear else "mqa"], needs)
            last = ("attn", *at)
            if mlp == "moe":
                ops["up", *at] = ("gpu", cost["experts_up"], previous)
                ops["down", *at] = ("gpu", cost["experts_down"], [("up", *at)])
                if tiles > 1:
                    ops["shared_w1", *at] = ("ane", cost["shared_w1"], [last])
                    ops["act", *at] = ("gpu", cost["small"], [("shared_w1", *at)])
                    ops["shared_w2", *at] = ("ane", cost["shared_w2"], [("act", *at)])
                    shared = ("shared_w2", *at)
                else:
                    ops["shared", *at] = ("gpu", cost["shared_gpu"], [last])
                    shared = ("shared", *at)
                last = ("write", *at)
                ops[last] = ("gpu", cost["small"], [("down", *at), shared])
            elif mlp == "dense":
                ops["dense", *at] = ("gpu", cost["dense"], [last])
                last = ("dense", *at)
            previous = [last]
    return ops


def plan_order(kinds, tiles):
    """Order operations for one GPU queue and one Neural Engine queue."""
    ops = _operations(kinds, tiles)
    followers = {name: [] for name in ops}
    for name, (_, _, needs) in ops.items():
        for need in needs:
            followers[need].append(name)
    # Longest remaining path. Insertion order puts every need first.
    rank = {}
    for name in reversed(ops):
        rank[name] = ops[name][1] + max((rank[f] for f in followers[name]), default=0)

    waiting = {name: len(needs) for name, (_, _, needs) in ops.items()}
    ready = {name: 0.0 for name, count in waiting.items() if not count}
    free, end, picked = {"gpu": 0.0, "ane": 0.0}, {}, []
    launches = []

    def slot_free(name):
        """When the slot of the next launch has been read, or None."""
        if ops[name][0] == "gpu" or len(launches) < _SLOTS:
            return 0.0
        return end.get(followers[launches[-_SLOTS]][0])

    while ready:
        starts = {}
        for name, at in ready.items():
            slot = slot_free(name)
            if slot is not None:
                starts[name] = max(at, free[ops[name][0]], slot)
        name = min(starts, key=lambda n: (starts[n], -rank[n]))
        unit, duration, _ = ops[name]
        end[name] = free[unit] = starts[name] + duration
        del ready[name]
        picked.append(name)
        if unit == "ane":
            launches.append(name)
        for follower in followers[name]:
            waiting[follower] -= 1
            if not waiting[follower]:
                ready[follower] = max(end[need] for need in ops[follower][2])

    # A launch packs its input on the GPU queue, so encode it as soon as its
    # own inputs are encoded, without changing the Neural Engine order.
    order, done = [], set()
    started = 0

    def launch():
        nonlocal started
        while started < len(launches):
            needs = list(ops[launches[started]][2])
            if started >= _SLOTS:
                needs += followers[launches[started - _SLOTS]]
            if not all(need in done for need in needs):
                return
            order.append(launches[started])
            started += 1

    launch()
    for name in picked:
        if ops[name][0] == "gpu":
            order.append(name)
            done.add(name)
            launch()
    return order


def _attention_linear(layer):
    attn = layer.self_attn
    return attn.wqkv_gate if layer.is_linear_attention else attn.qkv_proj


def _mlp_kind(layer):
    if layer.mlp is None:
        return None
    return "moe" if isinstance(layer.mlp, MistralLatentMoE) else "dense"


class AnePairPipeline:
    """Compiled Neural Engine programs plus the operation orders that use them."""

    active = True
    sequence_length = TILE
    tiles = _MAX_TILES

    def __init__(self, layers):
        self.pairs = 0
        self._slot = 0
        kinds = [(layer.is_linear_attention, _mlp_kind(layer)) for layer in layers]
        self._orders = {n: plan_order(kinds, n) for n in range(1, _MAX_TILES + 1)}
        first, second, keys = [], [], []
        for i, layer in enumerate(layers):
            linears = [("attn_in", _attention_linear(layer))]
            if isinstance(layer.mlp, MistralLatentMoE):
                shared = layer.mlp.shared_experts
                linears += [("shared_w1", shared.w1), ("shared_w2", shared.w2)]
            for name, linear in linears:
                half = linear.weight.shape[0] // 2
                first.append({"linear": linear, "start": 0, "end": half})
                second.append({"linear": linear, "start": half, "end": 2 * half})
                keys.append((name, i))
        models0, models1, _, self.programs = _compile_planned_banks(
            first, second, sequence_length=TILE, dual_ane=False
        )
        self._models = dict(zip(keys, zip(models0, models1), strict=True))
        for pair in self._models.values():
            ane_fast.ane_pair_shared_inputs(*pair)

    def iter_models(self):
        return [model for pair in self._models.values() for model in pair]

    def _launch(self, key, x):
        slot, self._slot = self._slot, (self._slot + 1) % _SLOTS
        models = self._models[key]
        token = ane_fast.ane_dual_launch(
            mx.contiguous(_pad_tokenwise(x, TILE)), *models, slot=slot
        )
        mx.async_eval(token)
        return token, models, slot, x.shape[1]

    @staticmethod
    def _take(launched):
        token, models, slot, rows = launched
        y = ane_fast.ane_dual_consume(token, *models, slot=slot)
        return y[:, :rows] if rows < TILE else y

    def accepts(self, rows: int) -> bool:
        return rows >= _MIN_SINGLE

    def run(self, inner, streams, hidden, caches):
        """Run a prompt chunk of at least ``_MIN_SINGLE`` tokens through all layers."""
        done, out = 0, []
        while (left := streams.shape[1] - done) >= _MIN_SINGLE:
            tiles = min(max(1, (left + TILE - _MIN_LAST) // TILE), _MAX_TILES)
            rows = min(left, tiles * TILE)
            cut = slice(done, done + rows)
            out.append(
                self._run_tiles(inner.layers, streams[:, cut], hidden[:, cut], caches)
            )
            done += rows
        if left:
            out.append(
                _run_layer_chunk(inner, streams[:, done:], hidden[:, done:], caches)
            )
        return out[0] if len(out) == 1 else mx.concatenate(out, axis=1)

    def _run_tiles(self, layers, streams, hidden, caches):
        cuts = list(range(TILE, streams.shape[1], TILE))
        states = [mx.contiguous(x) for x in mx.split(streams, cuts, axis=1)]
        embeds = mx.split(hidden, cuts, axis=1)
        mx.async_eval(states)
        topk = [None] * len(states)
        work = {}
        for name, tile, i in self._orders[len(states)]:
            layer, cache = layers[i], caches[i]
            w = work.setdefault((tile, i), {})
            if name in ("attn_in", "up") and "x" not in w:
                w["x"], w["routed_in"] = _read_inputs(layer, states[tile])
            if name == "attn_in":
                w[name] = self._launch((name, i), w["x"])
            elif name == "up":
                w[name] = _experts_up(layer.mlp, w.pop("routed_in"))
                mx.async_eval(w[name][0])
            elif name == "down":
                w[name] = _experts_down(layer.mlp, *w.pop("up"))
                mx.async_eval(w[name])
            elif name == "attn":
                projected = self._take(w.pop("attn_in"))
                # Keep the key: "up" may follow and must not read the new state.
                x, w["x"], attn = w["x"], None, layer.self_attn
                if layer.is_linear_attention:
                    y = attn._forward_from_projections(
                        projected, attn.w_decay_beta(x), cache=cache
                    )
                else:
                    kv = cache[0] if isinstance(cache, CacheList) else cache
                    y, topk[tile] = attn._forward_from_qkv(
                        projected,
                        x,
                        mask=create_attention_mask(embeds[tile], kv),
                        cache=cache,
                        shared_topk_idx=topk[tile],
                    )
                states[tile] = layer.attention_wide_residual.write(states[tile], y)
                pending = [states[tile], cache.state]
                if layer.mlp is not None:
                    w["ffn_in"] = mx.contiguous(
                        layer.ffn_wide_residual.read_normed(
                            states[tile], layer.post_attention_layernorm
                        )
                    )
                    pending.append(w["ffn_in"])
                mx.async_eval(pending)
            elif name == "shared_w1":
                w[name] = self._launch((name, i), w.pop("ffn_in"))
            elif name == "act":
                h = clamped_relu2(
                    self._take(w.pop("shared_w1")), layer.mlp.shared_experts.clamp_scale
                )
                w[name] = h * (1 / _W2_SCALE)
                mx.async_eval(w[name])
            elif name == "shared_w2":
                w[name] = self._launch((name, i), w.pop("act"))
            elif name == "shared":
                w[name] = layer.mlp.shared_experts(w.pop("ffn_in"))
                mx.async_eval(w[name])
            else:
                if name == "dense":
                    y = layer.mlp(w.pop("ffn_in"))
                elif "shared" in w:
                    y = w.pop("down") + w.pop("shared")
                else:
                    y = w.pop("down") + self._take(w.pop("shared_w2")) * _W2_SCALE
                states[tile] = layer.ffn_wide_residual.write(states[tile], y)
                mx.async_eval(states[tile])
        if len(states) == 1:
            return states[0]
        self.pairs += 1
        return mx.concatenate(states, axis=1)


def _read_inputs(layer, state):
    """Return the attention input and, with routed experts, theirs."""
    if not isinstance(layer.mlp, MistralLatentMoE):
        x = layer.attention_wide_residual.read_normed(state, layer.input_layernorm)
        return mx.contiguous(x), None
    x, routed_in = wide_read2_rms_norm(
        state,
        layer.attention_wide_residual.read_logit,
        layer.input_layernorm.weight,
        layer.mlp.shortcut_wide_residual.read_logit,
        layer.mlp.shortcut_norm.weight,
        layer.input_layernorm.eps,
    )
    return mx.contiguous(x), routed_in


def _experts_up(moe, shortcut_in):
    x, indices, scores = moe._routed_inputs(shortcut_in)
    if not prefill_m3.can_pair_experts(moe.switch_mlp, x, indices):
        # Finish here: only the paired layout splits between the projections.
        y = moe.switch_mlp(x, indices, scores=scores, weighted_sum=True)
        return y, None, None
    tokens, row_map, ids, inverse = sort_routes(mx.expand_dims(x, (-2, -3)), indices)
    h, blocks = prefill_m3.experts_up(moe.switch_mlp, tokens, row_map, ids)
    return h, blocks, (inverse, indices, scores)


def _experts_down(moe, h, blocks, routes):
    if blocks is not None:
        h = prefill_m3.experts_down(moe.switch_mlp, h, blocks)
        h = _expert_output(h, *routes, True)
    return project(moe.routed_expert_up_proj, moe.routed_expert_norm(h))


def _eligible(layers) -> bool:
    for layer in layers:
        linears = [_attention_linear(layer)]
        if isinstance(layer.mlp, MistralLatentMoE):
            shared, switch = layer.mlp.shared_experts, layer.mlp.switch_mlp
            if switch.offloaded or shared.clamp_scale != 16.0:
                return False
            linears += [shared.w1, shared.w2]
        if not all(
            _is_eligible_affine_linear(linear) and linear.weight.shape[0] % 128 == 0
            for linear in linears
        ):
            return False
    # The durations describe Nano. Other sizes would need their own order.
    return bool(layers) and all(
        layer.input_layernorm.weight.shape[0] == 3072 for layer in layers
    )


def build(layers) -> AnePairPipeline | None:
    """Compile the pipeline, or return None where it does not apply."""
    if (
        not supported_chip()
        or not ane_fast.ane_fw_events_available()
        or not ane_fast.has_symbol("ane_dual_launch")
        or not _eligible(layers)
    ):
        return None
    start = time.perf_counter()
    pipeline = AnePairPipeline(layers)
    logger.info(
        "Mistral5 paired ANE prefill enabled in %.2fs: %d matrices, %d programs",
        time.perf_counter() - start,
        len(pipeline._models),
        pipeline.programs,
    )
    return pipeline
