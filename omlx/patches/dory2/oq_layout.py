# SPDX-License-Identifier: Apache-2.0
"""oQ's walk through Dory2.0, one layer visit at a time and in run order."""

import mlx.core as mx


def is_dory2_model(model) -> bool:
    return getattr(model, "model_type", None) == "dory2"


def walk_layers(model) -> list:
    """The decoder layers in run order: a recurrent layer once per loop."""
    core = model.model
    input_layers, recurrent_layers, output_layers = core.blocks
    return input_layers + recurrent_layers * core.args.n_recurrent_loops + output_layers


def walk_step(layer, walk: dict, step: int, h: mx.array) -> tuple[mx.array, dict]:
    """Run walk step ``step`` as ``Dory2Model`` runs that layer visit.

    Returns the output and what changed in ``walk``, which stays as it is.
    """
    core = walk["model"].model
    args = core.args
    caches = iter([None])
    masks = {"full_attention": "causal", "linear_attention": None}
    if step < args.n_input_layers:
        return layer(h, masks, caches), {}
    loop, position = divmod(step - args.n_input_layers, args.n_recurrent_layers)
    conditions = core.loop_conditions()
    if loop >= args.n_recurrent_loops:
        vectors = layer.loop_conditioning.vectors(conditions[-1])
        return layer(h, masks, caches, vectors), {}

    changed = {}
    seam = core.loop_seam.vectors(conditions[loop], loop)
    if step == args.n_input_layers:
        changed["input_h"] = changed["state"] = h
    input_h = changed.get("input_h", walk.get("input_h"))
    state = changed.get("state", walk.get("state"))
    if position == 0:
        h = core.enter_loop(loop, state, input_h, seam)
    vectors = layer.loop_conditioning.vectors(conditions[loop])
    h = layer(h, masks, caches, vectors)
    if position == args.n_recurrent_layers - 1:
        h = changed["state"] = core.leave_loop(state, input_h, h, seam)
    return h, changed
