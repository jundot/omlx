# SPDX-License-Identifier: Apache-2.0
"""Lay the adapter's per-projection LoRA under the vendored qwen4_exp forward.

The reference lays every adapter LoRA *inside* a projection: ``addLoraSlice(pair,
input, lowRank, dst, rows, dstStride, dstOffset)`` adds ``(input @ a^T) @
b_eff^T`` into a column slice of that projection's output, and the input is
exactly what the stock forward feeds that projection. oMLX holds one weight
tensor per projection, shared by every application that visits it, while the
adapter folds ``b_eff`` per pass, so a fold-at-load copy is not available. A
projection is wrapped instead: it runs stock and the wrapper adds the slice to
the slice the reference documented for it.

Which slot applies is a forward-schedule decision, so the loop trunk publishes
it per application with :func:`select_application` and the wrappers read it back
with :func:`active_loras`. An application with no slot publishes nothing -- every
one at ``T=1``, plus the prelude and the unadapted tail at ``T>1`` -- so its
projections run stock.

A wrapper replaces ``__call__`` on a subclass made for the one module, because
Python takes ``module(x)`` from the type and an instance attribute never
shadows the class method.

Three reference details are load-bearing:

* MoE. The router LoRA is FP32 on the *scores*, applied between the router
  projection and the select kernel (``MoE.cpp:addRoutes`` calls ``adjustScores``
  right after ``addGgufFloat``), so it feeds top-k and the score weights. oMLX
  softmaxes inside the MoE block, so the wrapper replaces the *block* call, not
  ``mlp.gate``, and adds the delta to raw scores before the stock softmax.
* Shared expert. oMLX scales it with a dedicated ``shared_expert_gate``, so
  ``mlp.gate`` emits ``num_experts`` routed slots and holds no shared slot to
  protect; ``addExtractSharedGate`` has no counterpart here by construction.
* GDN. ``in_proj_qkv`` is the leading ``conv_dim`` slice of Splash's packed GDN
  projection, ``in_proj_z`` the following ``value_dim`` and ``in_proj_b`` /
  ``in_proj_a`` the two gate heads after them. oMLX splits that pack into four
  projections over one input, so the slice at offset 0 of each of its own outputs
  is the same math. The same holds for attention ``q``/``k``/``v``.

Widths are never guessed: a slice is as wide as the staged ``b_eff``, checked
against the projection it lands in.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Optional

import mlx.core as mx

from .materialize import CodaLoRA, CoreLoRA

logger = logging.getLogger(__name__)

# Staging keys (materialize._proj_name) grouped by the module that owns them.
GDN_PROJECTIONS = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
GDN_OUTPUT_PROJECTION = "out_proj"
ATTENTION_PROJECTIONS = ("q_proj", "k_proj", "v_proj")
ATTENTION_OUTPUT_PROJECTION = "o_proj"
SHARED_EXPERT_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
ROUTER_PROJECTION = "gate"


def slice_width(pair) -> int:
    """The reference's slice width: the rows of the pair's effective B."""
    return pair.lora_b.shape[0] if isinstance(pair, CoreLoRA) else pair.b_eff.shape[0]


@dataclass
class ApplicationLoRAS:
    """The adapter slot for one application, folded for its pass.

    ``b_eff`` returns the effective B for a staged key: the gated fold for a core
    pass, the stored fold for a coda layer. Folds are cached per key, so a pair
    read at several sites is folded once per application.
    """

    projections: dict
    alpha: float
    pass_index: int
    rem_index: int
    _folded: dict = field(default_factory=dict, repr=False)

    def b_eff(self, key: str) -> mx.array:
        pair = self.projections[key]
        folded = self._folded.get(key)
        if folded is None:
            raw = (
                pair.b_eff(self.alpha, self.pass_index, self.rem_index)
                if isinstance(pair, CoreLoRA)
                else pair.b_eff
            )
            folded = mx.array(raw)
            self._folded[key] = folded
        return folded


#: ``id(weight layer) -> ApplicationLoRAS``, dropped as its application ends.
_active: dict = {}


def select_application(weight_layer, loras: dict, alpha: float, pass_index: int, rem_index: int) -> None:
    """Publish the adapter slot that ``weight_layer``'s wrappers will read.

    An empty mapping publishes nothing, which is how an unadapted application
    keeps the stock path.
    """
    if loras:
        _active[id(weight_layer)] = ApplicationLoRAS(loras, alpha, pass_index, rem_index)


def retire_application(weight_layer) -> None:
    """Drop a completed application's slot, so no fold outlives it."""
    _active.pop(id(weight_layer), None)


def clear_applications() -> None:
    """Drop every published slot, at the end of a run."""
    _active.clear()


def active_loras(module) -> Optional[ApplicationLoRAS]:
    """The slot for the weight layer that owns ``module``, or ``None`` when it has none."""
    return _active.get(module._omlx_loop_owner_id)


@contextmanager
def applications_retired():
    """Hide every published slot, so wrapped projections run stock underneath."""
    published = dict(_active)
    _active.clear()
    try:
        yield
    finally:
        _active.clear()
        _active.update(published)


def _add_slice(output: mx.array, x: mx.array, a, b: mx.array) -> mx.array:
    """``output += (x @ a^T) @ b^T`` over its whole width, in float32.

    ``a`` is ``[rank, in]`` and ``b`` ``[out, rank]``, pre-scaled by ``alpha/rank``
    and by the pass/remaining gate, as ``bEff`` is in the reference ABI.
    """
    delta = (x.astype(mx.float32) @ mx.array(a).astype(mx.float32).T) @ b.astype(mx.float32).T
    return (output.astype(mx.float32) + delta).astype(output.dtype)


def _wrapper_class(module):
    """The module's adapter-wrapper class, made once per module class.

    Only ``__call__`` differs, so the subclass shares everything else with the
    stock class; ``_wrapper_for`` records it on the stock class so an
    already-wrapped module of the same class is recognised.
    """
    stock = type(module)
    cls = type("LoopAdapter" + stock.__name__, (stock,), {})
    cls._omlx_loop_wrapped_from = stock
    return cls


def _is_wrapped(module) -> bool:
    """Whether ``module`` already carries the adapter wrapper."""
    return getattr(type(module), "_omlx_loop_wrapped_from", None) is not None


def _wrap_projection(module, name: str, value_from: Optional[str] = None) -> None:
    """Wrap one projection so its output gains the slot's pair for that key.

    ``value_from`` names the mixer projection whose output is the pair's input.
    Splash's packed GDN region and oMLX's split projections agree on that region,
    not on the projection that finally writes it out.
    """
    projection = getattr(module, name)
    # Re-stamp on every call: re-wrapping a layer re-points its projections.
    projection._omlx_loop_owner_id = id(module)
    if _is_wrapped(projection):
        return
    stock_call = type(projection).__call__

    def __call__(self, x):
        output = stock_call(self, x)
        selected = active_loras(module)
        if selected is None or name not in selected.projections:
            return output
        pair = selected.projections[name]
        source = getattr(module, value_from)(x) if value_from else x
        return _add_slice(output, source, pair.lora_a, selected.b_eff(name))

    wrapper = _wrapper_class(projection)
    wrapper.__call__ = __call__
    projection.__class__ = wrapper


def _wrap_mixer(layer, mixer) -> None:
    """Wrap a GDN or full-attention mixer's projections."""
    mixer._omlx_loop_owner_id = id(layer)
    if layer.is_linear:
        names = [(name, None) for name in GDN_PROJECTIONS]
        names.append((GDN_OUTPUT_PROJECTION, "in_proj_z"))
    else:
        names = [(name, None) for name in ATTENTION_PROJECTIONS]
        names.append((ATTENTION_OUTPUT_PROJECTION, "v_proj"))
    for name, value_from in names:
        _wrap_projection(mixer, name, value_from)


def _wrap_shared_expert(layer, mlp) -> None:
    """Wrap the shared expert's three projections."""
    expert = mlp.shared_expert
    expert._omlx_loop_owner_id = id(layer)
    for name in SHARED_EXPERT_PROJECTIONS:
        _wrap_projection(expert, name)


def _moe_after_gates(mlp, x: mx.array, gates: mx.array) -> mx.array:
    """The stock MoE tail from its gate probabilities, minus the router call.

    A copy of ``Qwen3_5MoeSparseMoeBlock.__call__`` from the first line after its
    ``mx.softmax``: the router LoRA has to reach the scores, which the stock block
    never exposes before it softmaxes them.
    """
    k = mlp.top_k
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    inds = mx.stop_gradient(inds)
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if mlp.norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    y = mlp.switch_mlp(x, inds)
    y = (y * scores[..., None]).sum(axis=-2)
    shared_y = mlp.shared_expert(x)
    return y + mlp._shared_expert_scale(x) * shared_y


def _wrap_moe(layer, mlp) -> None:
    """Wrap the MoE block so the router delta lands on the scores pre-softmax."""
    mlp._omlx_loop_owner_id = id(layer)
    if _is_wrapped(mlp):
        return
    stock_call = type(mlp).__call__

    def __call__(self, x):
        selected = active_loras(self)
        if selected is None or ROUTER_PROJECTION not in selected.projections:
            return stock_call(self, x)
        pair = selected.projections[ROUTER_PROJECTION]
        scores = self.gate(x)
        width = slice_width(pair)
        if width != scores.shape[-1]:
            raise ValueError(f"router LoRA is {width} wide but mlp.gate emits {scores.shape[-1]} slots")
        scores = _add_slice(scores, x, pair.lora_a, selected.b_eff(ROUTER_PROJECTION))
        with applications_retired():
            # Only the router slot is re-applied here; the shared expert below
            # still adds its own slices, so it is hidden and then run explicitly.
            gates = mx.softmax(scores, axis=-1, precise=True)
            return _moe_after_gates(self, x, gates)

    wrapper = _wrapper_class(mlp)
    wrapper.__call__ = __call__
    mlp.__class__ = wrapper


def _wrap_layer(layer) -> None:
    """Wrap every adapter-carrying module of a decoder layer."""
    if getattr(layer, "_omlx_loop_lora_wrapped", False):
        return
    _wrap_mixer(layer, layer["linear_attn"] if layer.is_linear else layer["self_attn"])
    _wrap_moe(layer, layer["mlp"])
    _wrap_shared_expert(layer, layer["mlp"])
    layer._omlx_loop_lora_wrapped = True


def apply_qwen4_lora_patch(model) -> int:
    """Wrap the adapter-carrying modules of ``model``'s decoder layers.

    Idempotent per layer. A wrapper costs one dict lookup when no slot is
    published, so a model without the adapter -- and every application of an
    adapted model that has no slot -- keeps the stock path. Returns the number of
    layers wrapped by this call.
    """
    layers = [layer for layer in model.layers if not getattr(layer, "_omlx_loop_lora_wrapped", False)]
    for layer in layers:
        _wrap_layer(layer)
    return len(layers)


def is_lora_patch_applied(model) -> bool:
    """Whether every decoder layer of ``model`` carries the wrappers."""
    layers = getattr(model, "layers", None)
    return bool(layers) and all(getattr(layer, "_omlx_loop_lora_wrapped", False) for layer in layers)


def projection_widths(layer) -> dict:
    """The output width of every projection a staged pair can land in."""
    mixer = layer["linear_attn"] if layer.is_linear else layer["self_attn"]
    if layer.is_linear:
        names = GDN_PROJECTIONS + (GDN_OUTPUT_PROJECTION,)
    else:
        names = ATTENTION_PROJECTIONS + (ATTENTION_OUTPUT_PROJECTION,)
    widths = {name: getattr(mixer, name).weight.shape[0] for name in names}
    output, value = (
        (GDN_OUTPUT_PROJECTION, "in_proj_z")
        if layer.is_linear
        else (ATTENTION_OUTPUT_PROJECTION, "v_proj")
    )
    widths[output] = getattr(mixer, value).weight.shape[0]
    mlp = layer["mlp"]
    widths[ROUTER_PROJECTION] = mlp.gate.weight.shape[0]
    expert = mlp.shared_expert
    widths.update(
        {name: getattr(expert, name).weight.shape[0] for name in SHARED_EXPERT_PROJECTIONS}
    )
    return widths


def check_slot_widths(layer, loras: dict) -> None:
    """Fail loudly when a staged pair cannot fit the projection it lands in.

    The reference asserts the same bound in ``addLoraSlice``
    (``dstOffset + outWidth <= dstStride``); here the offset is always 0 and the
    stride is the projection's own output width, so the two have to be equal.
    """
    widths = projection_widths(layer)
    for key, pair in loras.items():
        actual = slice_width(pair)
        if key not in widths:
            raise ValueError(f"layer has no projection for adapter LoRA {key}")
        if actual != widths[key]:
            raise ValueError(f"adapter LoRA {key} is {actual} wide but its projection is {widths[key]}")
