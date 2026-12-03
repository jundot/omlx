# SPDX-License-Identifier: Apache-2.0
"""Divert the vendored qwen4_exp trunk to the recurrent loop host.

``Qwen4ExpModel.__call__`` applies its 48 decoder layers in one loop over
``zip(self.layers, cache)``. A recurrent-depth forward applies some of those weight
layers more than once, so its trunk iterates the schedule's application plan
instead. That substitution is the diversion; the only adapter math it inserts is
the stream-level math from :mod:`~.math`, in the order the reference applies it.

Per application, mirroring ``LoopedQwen4ExpTarget::addPrefillLayer``:

1. at a pass's first core layer, the workspace entry *replaces* the stream;
2. at every core layer of a pass after the first, that core step's cross-pass
   mixer replaces the stream, and the LoRA slot is published for the layer;
3. the weight layer runs, cache included;
4. the boundary saves record the stream the application produced, and the
   contrastive exit -- disabled by this checkpoint's ``loop_cd_omega == 0`` --
   runs on it.

Two invariants hold this together:

* The diversion is reached only through :func:`attach_loop_adapter`, which
  :func:`~.host.apply_qwen4_loop_adapter` calls after it loads and validates a
  checkpoint. Without it the trunk IS the stock trunk, so a disabled model is
  bit-identical and no adapter tensor is ever read.
* Each application owns its cache, so the speculative transaction sees and
  rolls back every recurrent pass independently.
"""

from __future__ import annotations

import importlib
import logging

import mlx.core as mx

from .host import LoopState
from .lora_patch import retire_application, select_application
from .math import cross_pass_mixer, loop_cd_hidden, workspace_entry
from .schedule import Visit

logger = logging.getLogger(__name__)


def _trunk_module():
    """The live ``mlx_vlm.models.qwen4_exp.language`` module, or ``None``."""
    try:
        return importlib.import_module("mlx_vlm.models.qwen4_exp.language")
    except ImportError as exc:
        logger.info("loop forward patch: mlx_vlm qwen4_exp unavailable (%s)", exc)
        return None


def _gate(base, pass_delta, rem_delta, v: Visit) -> mx.array:
    """One per-pass gate row: ``base + pass_delta[pass] + rem_delta[rem]``.

    Rows are clamped to the stored delta height, as ``clampSlot`` does, so a pass
    beyond the last stored row reuses it instead of reading out of bounds.
    """
    value = mx.array(base).astype(mx.float32)
    for rows, index in ((pass_delta, v.gate_row_index), (rem_delta, v.rem_index)):
        if rows is not None:
            value = value + mx.array(rows[min(index, rows.shape[0] - 1)]).astype(mx.float32)
    return value


def _stream_in(h: mx.array, v: Visit, adapter, state: LoopState) -> mx.array:
    """Apply the stream-level adapter math a visit carries before its layer runs.

    Only the first core layer of a pass after the first replaces the stream with
    the workspace entry; every core layer of those passes then runs its own core
    step's cross-pass mixer, which is what makes the LoRA slot per application.
    """
    if v.workspace_entry:
        ws = adapter.workspace
        h = workspace_entry(
            state.anchor,
            state.m_prev,
            mx.array(ws["norm_s.weight"]),
            mx.array(ws["norm_a.weight"]),
            mx.array(ws["entry_a"]),
            mx.array(ws["entry_b"]),
            mx.tanh(_gate(ws["g_state_base"], ws["g_state_pass"], ws["g_state_rem"], v)),
            _gate(ws["g_mix_base"], ws["g_mix_pass"], ws["g_mix_rem"], v),
        )
    if v.use_adapter:
        mixer = adapter.mixers[v.core_index]
        h = cross_pass_mixer(
            h,
            state.m_prev,
            mx.array(mixer["norm.weight"]),
            mx.array(mixer["mix_a"]),
            mx.array(mixer["mix_b"]),
            1.0 + _gate(mixer["delta_kappa"], mixer["dkappa_pass"], mixer["dkappa_rem"], v),
            _gate(mixer["gamma"], mixer["gamma_pass"], mixer["gamma_rem"], v),
        )
    return h


def attach_loop_adapter(model, config, schedule, weights) -> None:
    """Attach the adapter and the extra cache layers to the decoder trunk."""
    # nn.Module tracks tuple attributes as parameters through its setter.
    object.__setattr__(model, "_omlx_loop_slot", (config, schedule, weights))
    # Keep physical indices for callers that address the final pass by weight layer.
    object.__setattr__(
        model,
        "_omlx_loop_extra_cache_layers",
        tuple(range(schedule.core_start, schedule.core_end)) * (schedule.num_passes - 1),
    )


def _adapter_of(model):
    return getattr(model, "_omlx_loop_slot", None)


def detach_loop_adapter(model) -> None:
    """Drop the adapter recorded for the trunk."""
    if _adapter_of(model) is not None:
        del model._omlx_loop_slot
        del model._omlx_loop_extra_cache_layers


def _loop_call(
    self,
    inputs,
    inputs_embeds=None,
    mask=None,
    cache=None,
    position_ids=None,
    capture_layer_ids=None,
    hidden_sink=None,
    gdn_sink=None,
    **kwargs,
):
    """The trunk for a model carrying a loop adapter; the stock trunk otherwise."""
    del kwargs
    config, schedule, adapter = _adapter_of(self)
    lang = _trunk_module()
    if cache is not None and any(getattr(c, "_speculation", None) is not None for c in cache):
        gdn_sink = []
    hidden_states = self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
    hidden_states = mx.tile(hidden_states, (1, 1, self.args.hc_count))
    if cache is None:
        cache = [None] * schedule.applications

    fa_mask = lang._create_qwen3_5_attention_mask(hidden_states, cache[self.fa_idx])
    ssm_mask = lang.q35_language._create_qwen3_5_ssm_mask(hidden_states, cache[self.ssm_idx])
    if mask is not None and isinstance(mask, mx.array) and mask.ndim == 2:
        ssm_mask = mask

    capture = set(capture_layer_ids or [])
    target_verify = gdn_sink is not None
    # Each layer's tail residual write stays pending and is applied inside the next
    # hyper-connection norm, so it has to survive across applications.
    defer_write = lang.hc_fused.write_enabled()
    eager = (
        lang._EAGER_DISPATCH
        and hidden_states.shape[0] * hidden_states.shape[1] <= lang._EAGER_DISPATCH_MAX_ROWS
    )
    state = LoopState()
    write = None
    final_pass = schedule.num_passes - 1

    for v in schedule.plan():
        layer = self.layers[v.weight_layer]
        repeated = schedule.is_core(v.app)
        cache_index = (
            len(self.layers) + v.app - schedule.core_start
            if repeated and v.pass_index < final_pass
            else v.weight_layer
        )
        layer_cache = cache[cache_index]
        if write is not None and v.use_adapter:
            hidden_states = lang._hc_write(hidden_states, *write)
            write = None
        h_in = _stream_in(hidden_states, v, adapter, state)
        if v.use_adapter:
            select_application(
                layer, adapter.core_loras[v.core_index], config.lora_alpha, v.gate_row_index, v.rem_index
            )
        elif v.coda_index is not None:
            select_application(layer, adapter.coda_loras[v.coda_index], config.lora_alpha, 0, 0)

        try:
            hidden_states = layer(
                h_in,
                inputs,
                mask=ssm_mask if layer.is_linear else fa_mask,
                cache=layer_cache,
                position_ids=position_ids,
                gdn_sink=gdn_sink,
                target_verify=target_verify,
                write=write,
                defer_write=defer_write,
            )
        finally:
            retire_application(layer)
        if defer_write:
            hidden_states, write = hidden_states[0], hidden_states[1:]
        if write is not None and (
            v.saves_anchor or v.saves_m_prev or v.saves_cd_ref or v.runs_loop_cd
        ):
            hidden_states = lang._hc_write(hidden_states, *write)
            write = None
        if eager and (
            v.app < lang._EAGER_DISPATCH_WARMUP or v.app % lang._EAGER_DISPATCH_EVERY == 0
        ):
            mx.async_eval(hidden_states, *(write or ()))
        if hidden_sink is not None and v.weight_layer in capture and (
            not repeated or v.pass_index == final_pass
        ):
            if write is None:
                mixed = self.hyper_connection_mixer(hidden_states, target_verify=target_verify)
            else:
                mixed, hidden_states = self.hyper_connection_mixer(
                    hidden_states, target_verify=target_verify, write=write
                )
                write = None
            hidden_sink.append(mixed)

        # The saves record the stream a marked application produced, so they follow
        # the layer; the adapter math above precedes it.
        if v.saves_anchor:
            state.anchor = hidden_states
        if v.saves_m_prev:
            state.m_prev = hidden_states
        if v.saves_cd_ref:
            state.m_ref = hidden_states
        if v.runs_loop_cd:
            hidden_states = loop_cd_hidden(
                hidden_states,
                state.m_ref,
                config.loop_cd_omega,
                rms_match=config.loop_cd_rms_match,
            )

    mixed = None
    if write is not None:
        # The final mixer applies the last write and returns the residual.
        mixed, hidden_states = self.hyper_connection_mixer(
            hidden_states, target_verify=target_verify, write=write
        )

    if inputs_embeds is None and gdn_sink is None and not lang._MTP_ONE_ROW_STEP.get():
        host_ref = getattr(self, "_omlx_mtp_prime_host", None)
        host = host_ref() if host_ref is not None else None
        if host is not None:
            from omlx.patches.mlx_lm_mtp import prompt_priming

            if prompt_priming.capture_eligible(host, cache):
                prompt_priming.maybe_capture(host, inputs, hidden_states, cache)

    if hidden_sink is not None and capture_layer_ids == []:
        # Lightning MTP consumes all residual streams before the final mixer.
        hidden_sink.append(hidden_states)

    if mixed is None:
        mixed = self.hyper_connection_mixer(hidden_states, target_verify=target_verify)
    return mixed


#: The stock ``Qwen4ExpModel.__call__`` the diversion replaced, or ``None``.
_stock_call = None


def apply_qwen4_loop_patch() -> bool:
    """Divert the qwen4_exp trunk so a model carrying an adapter runs the loop.

    Idempotent, and safe to install before any checkpoint is known: the patched
    trunk runs the stock trunk whenever no adapter is attached to the model, so
    installing it cannot change the output of a model that does not use the adapter.
    """
    global _stock_call
    lang = _trunk_module()
    if lang is None:
        return False
    trunk_class = lang.Qwen4ExpModel
    if getattr(trunk_class.__call__, "_omlx_qwen4_loop", False):
        return False

    stock_call = trunk_class.__call__

    def __call__(self, inputs, inputs_embeds=None, mask=None, cache=None, **kwargs):
        if _adapter_of(self) is None:
            return stock_call(self, inputs, inputs_embeds, mask, cache, **kwargs)
        return _loop_call(self, inputs, inputs_embeds, mask, cache, **kwargs)

    __call__._omlx_qwen4_loop = True
    trunk_class.__call__ = __call__
    _stock_call = stock_call
    logger.info("qwen4_exp loop forward patch applied")
    return True


def revert_qwen4_loop_patch() -> bool:
    """Give the trunk class its stock ``__call__`` back.

    The diversion is process-global, so a caller that installs it without a model
    carrying an adapter -- a test harness -- has to undo it again.
    """
    global _stock_call
    lang = _trunk_module()
    if lang is None or _stock_call is None:
        return False
    trunk_class = lang.Qwen4ExpModel
    if not getattr(trunk_class.__call__, "_omlx_qwen4_loop", False):
        return False
    trunk_class.__call__ = _stock_call
    _stock_call = None
    logger.info("qwen4_exp loop forward patch reverted")
    return True


def is_forward_patch_applied() -> bool:
    """Whether the qwen4_exp trunk carries the loop diversion."""
    lang = _trunk_module()
    if lang is None:
        return False
    return getattr(lang.Qwen4ExpModel.__call__, "_omlx_qwen4_loop", False) is True
