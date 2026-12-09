# SPDX-License-Identifier: Apache-2.0
"""Record each offloaded MoE layer's input, router logits and routes, for fitting route predictors.

``OMLX_MOE_ROUTE_CAPTURE=<dir>`` appends, for every call of wrapped layer
``L`` (two-digit ``LL`` below):

- ``x_LL.bin``: the MoE input rows, ``[tokens, d_model]``, as the raw bits of
  the input's own dtype (named in ``x_dtype.txt``; bfloat16 does not survive
  a float16 round trip).
- ``logits_LL.f32``: this layer's router logits before softmax,
  ``[tokens, n_experts]``. float32 keeps the 10th/11th expert margin.
- ``routes_LL.i16``: the routes actually executed, ``[tokens, top_k]``.
- ``resident_LL.u8``: which experts were resident when the call began,
  ``n_experts`` bits packed per call. A predicted expert that was resident
  costs no read.
- ``calls_LL.i64``: ``(t_ns, forward, tokens)`` per call. ``forward`` counts
  calls of wrapped layer 0, so layers ``L`` and ``L + 1`` pair up by it;
  ``t_ns`` (``time.perf_counter_ns``) splits the file by request.

``layers.json`` maps each wrapped-layer index to its module path. Capture
evaluates the layer's input and routing at the call, which moves the sync
point and adds disk writes: the run is for data, not for timing. The MTP
depth controller picks verify widths from measured time, so a captured run
need not take the same forwards as an uncaptured one. Off unless the
variable is set.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

DIR = Path(os.environ["OMLX_MOE_ROUTE_CAPTURE"]) if os.environ.get("OMLX_MOE_ROUTE_CAPTURE") else None
ON = DIR is not None

_forward = -1
_x_dtype: str | None = None


def _append(name: str, array: np.ndarray) -> None:
    with (DIR / name).open("ab") as f:  # type: ignore[operator]
        f.write(array.tobytes())


def write_layers(paths: list[str]) -> None:
    """Record the module path of each wrapped layer, in wrapped-layer order."""
    (DIR / "layers.json").write_text(json.dumps({"paths": paths}) + "\n")  # type: ignore[operator]


def _bits(rows: mx.array) -> mx.array:
    return rows.view(mx.uint16) if rows.dtype.size == 2 else rows


def record(
    layer: int, x: mx.array, logits: mx.array, indices: mx.array, resident: list[int]
) -> None:
    """Append one call of ``layer``; ``resident`` lists its experts resident before the call."""
    global _forward, _x_dtype
    if layer == 0:
        _forward += 1
    t_ns = time.perf_counter_ns()
    rows = x.reshape(-1, x.shape[-1])
    scores = logits.reshape(-1, logits.shape[-1]).astype(mx.float32)
    routes = indices.reshape(-1, indices.shape[-1]).astype(mx.int16)
    mx.eval(rows, scores, routes)
    if _x_dtype is None:
        _x_dtype = str(rows.dtype)
        (DIR / "x_dtype.txt").write_text(_x_dtype + "\n")  # type: ignore[operator]
    mask = np.zeros(scores.shape[-1], dtype=bool)
    mask[resident] = True
    _append(f"x_{layer:02d}.bin", np.array(_bits(rows)))
    _append(f"logits_{layer:02d}.f32", np.array(scores))
    _append(f"routes_{layer:02d}.i16", np.array(routes))
    _append(f"resident_{layer:02d}.u8", np.packbits(mask))
    _append(f"calls_{layer:02d}.i64", np.array([t_ns, _forward, rows.shape[0]], dtype=np.int64))
