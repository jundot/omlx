# SPDX-License-Identifier: Apache-2.0
"""Block-drafter hooks for target models without speculative rollback.

Qwen3, Qwen3-MoE, Laguna and MiMo V2 (mlx-lm) and Muse Glimmer and LFM3
(mlx-vlm) checkpoints draft with DFlash on the batched engines. Their forward returns
logits only, so this patch lets one forward also return chosen decoder-layer
outputs (prefill seeding and verify), feeds the drafter from ordinary
one-token steps, and rolls a rejected verify back by trimming the KV caches.
LFM3's convolution layers cannot trim: a verify logs their inputs, and the
rollback rebuilds each state from the committed ones. LFM3 also verifies draft
trees (``lfm3_tree``).

Layer outputs are recorded by wrapping the decoder layer class and running
the model's own forward, so its logits transform (Muse's output scale and
softcap) and any replacement of the inner model keep working. A target
speculates for one row unless its engine clears ``_omlx_drafter_single_row``:
rows that accept different counts need batch caches that roll back per row.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

from . import lfm3_tree

try:
    from mlx_vlm.models.lfm2 import language as lfm2
except ImportError:  # Cluster ranks can run without mlx-vlm.
    lfm2 = None

_CAPTURE = threading.local()
_CANNOT_TRIM = "drafter target cache cannot trim the rejected tokens"


class _Sink:
    """Keeps the outputs of the wanted decoder layers, by call order.

    ``convs`` collects the convolution inputs a verify needs for its rollback.
    """

    def __init__(self, wanted: set[int], convs: list | None):
        self.wanted = wanted
        self.convs = convs
        self.count = 0
        self.outputs: dict[int, Any] = {}

    def add(self, hidden: Any) -> None:
        if self.count in self.wanted:
            self.outputs[self.count] = hidden
        self.count += 1


def record(hidden: Any) -> None:
    """Report a decoder layer output from a loop that skips the layer call.

    MiMo's fused decode loop runs the layer math inline.
    """
    sink = getattr(_CAPTURE, "sink", None)
    if sink is not None:
        sink.add(hidden)


def _wrap_layer(layer_cls: Any) -> None:
    if getattr(layer_cls, "_omlx_drafter_capture_wrapped", False):
        return
    original_call = layer_cls.__call__

    def __call__(self, *args, **kwargs):
        out = original_call(self, *args, **kwargs)
        sink = getattr(_CAPTURE, "sink", None)
        if sink is not None:
            sink.add(out)
        return out

    layer_cls.__call__ = __call__
    layer_cls._omlx_drafter_capture_wrapped = True


def _wrap_conv(conv_cls: Any) -> None:
    if getattr(conv_cls, "_omlx_drafter_conv_wrapped", False):
        return
    original_call = conv_cls.__call__

    def __call__(self, x, mask=None, cache=None, gdn_sink=None):
        sink = getattr(_CAPTURE, "sink", None)
        if gdn_sink is None and sink is not None:
            gdn_sink = sink.convs
        return original_call(self, x, mask, cache, gdn_sink)

    conv_cls.__call__ = __call__
    conv_cls._omlx_drafter_conv_wrapped = True


def _patch_model(model_cls: Any) -> None:
    if getattr(model_cls, "_omlx_drafter_target", False):
        return
    original_call = model_cls.__call__

    def __call__(
        self,
        inputs=None,
        cache=None,
        *args,
        return_hidden: bool = False,
        n_confirmed: int = 0,
        capture_layer_ids=None,
        **kwargs,
    ):
        drafter = getattr(self, "_omlx_drafter", None)
        scope = getattr(drafter, "scope_uids", None)
        # An ordinary decode step keeps the committed token in the drafter
        # context.
        observe = bool(
            capture_layer_ids is None
            and not return_hidden
            and scope
            and inputs is not None
            and inputs.ndim == 2
            and tuple(inputs.shape) == (len(scope), 1)
        )
        if observe:
            capture_layer_ids = list(drafter.target_layer_ids)
        if not capture_layer_ids and not return_hidden:
            return original_call(self, inputs, cache, *args, **kwargs)
        last = len(self.model.layers) - 1
        convs = [] if return_hidden else None
        sink = _Sink({*(capture_layer_ids or ()), last}, convs)
        _CAPTURE.sink = sink
        try:
            out = original_call(self, inputs, cache, *args, **kwargs)
        finally:
            _CAPTURE.sink = None
        captures = [sink.outputs[i] for i in capture_layer_ids or ()]
        if observe:
            drafter.observe(scope, captures)
            return out
        logits = getattr(out, "logits", out)
        if return_hidden:
            # The last layer's output stands in for the head's hidden; block
            # drafters read only the captures.
            return SimpleNamespace(
                logits=logits,
                hidden_states=captures + [sink.outputs[last]],
                gdn_states=None if inputs.shape[0] == 1 and not convs else convs,
            )
        return SimpleNamespace(logits=logits, hidden_states=captures)

    def mtp_partial_rollback(self, cache, accepted: int, num_drafts: int) -> bool:
        rejected = int(num_drafts) - int(accepted)
        if rejected <= 0:
            return True
        return all(c.trim(rejected) == rejected for c in cache if c is not None)

    def rollback_speculative_cache(self, caches, gdn_states, accepted, block_size):
        if isinstance(gdn_states, lfm3_tree.TreeRows):
            gdn_states.commit(caches, int(accepted) + 1)
            return int(accepted)
        rows = [accepted] if isinstance(accepted, int) else accepted
        drops = [int(block_size) - 1 - int(count) for count in rows]
        if not any(drops):
            return max(rows)
        convs = {index: entry for index, *entry in gdn_states or ()}
        kv_caches = [c for index, c in enumerate(caches) if index not in convs]
        if isinstance(accepted, int):
            if not self.mtp_partial_rollback(kv_caches, accepted, int(block_size) - 1):
                raise RuntimeError(_CANNOT_TRIM)
        else:
            for cache in kv_caches:
                if getattr(cache, "is_speculating", False):
                    continue
                if cache.trim_rows(drops) != max(drops):
                    raise RuntimeError(_CANNOT_TRIM)
        kept = [int(count) + 1 for count in rows]
        for index, entry in convs.items():
            # One count may commit every row of a batch.
            lfm2.LanguageModel._restore_conv_cache(
                caches[index],
                *entry,
                kept * (entry[-1].shape[0] // len(kept)),
                self.config.conv_L_cache - 1,
            )
        return max(rows)

    model_cls.__call__ = __call__
    # MiMo keeps its own rollback, which checks the caches can trim first.
    if not hasattr(model_cls, "mtp_partial_rollback"):
        model_cls.mtp_partial_rollback = mtp_partial_rollback
    model_cls.rollback_speculative_cache = rollback_speculative_cache
    model_cls._omlx_drafter_single_row = True
    model_cls._omlx_drafter_target = True


def apply(model: Any) -> bool:
    """Install the drafter hooks on ``model``'s classes. Idempotent."""
    layers = getattr(getattr(model, "model", None), "layers", None)
    if not layers:
        return False
    for layer_cls in {type(layer) for layer in layers}:
        _wrap_layer(layer_cls)
    if lfm2 is not None and any(
        isinstance(getattr(layer, "conv", None), lfm2.ShortConv) for layer in layers
    ):
        _wrap_conv(lfm2.ShortConv)
        type(model).verify_draft_tree = lfm3_tree.verify
        type(model).takes_draft_tree = staticmethod(lfm3_tree.supports)
    _patch_model(type(model))
    return True
