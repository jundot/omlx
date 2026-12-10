# SPDX-License-Identifier: Apache-2.0
"""Next-layer route predictors for decode prefetch of offloaded experts.

``OMLX_MOE_ROUTE_PREDICTOR`` selects what wrapped layer ``L`` uses to score
layer ``L + 1``'s experts from its own MoE input ``x_L``:

- ``gate``: layer ``L + 1``'s router itself (the input differs from the one
  that router will see, which is the whole prediction error);
- a ``.npz`` path: per-layer ``w`` ``[n_layers - 1, n_experts, d_model]`` and
  ``b`` ``[n_layers - 1, n_experts]``, scores ``x_L @ w[L].T + b[L]``, as
  written by the route-capture fit (notes/omlx-route-capture-20261209).

``OMLX_MOE_ROUTE_PREDICTOR_Q`` (default 8) is how many experts each token
names; the union over the call's tokens is prefetched. Off when unset. On
the 12-10 benches (a07efcf9, ridge predictor, K 30) q 8 was the only value in
the top two on every bench and on both the 48-token and the 16K request; q 4
and q 12 were clearly slower.
``OMLX_MOE_ROUTE_PREDICTOR_K`` (default 30, at least Q) is how many of each
token's top-ranked experts a guess may not evict: a resident ranked below Q
but within K is still likely to be routed (an offline replay of the 12-09
capture found 30% of rank 10-15 and 5.5% of rank 20-30 evictions routed, and
the fewest misses at K 30).
"""

from __future__ import annotations

import os
from collections.abc import Callable

import mlx.core as mx
import numpy as np

SOURCE = os.environ.get("OMLX_MOE_ROUTE_PREDICTOR")
ON = bool(SOURCE)
Q = int(os.environ.get("OMLX_MOE_ROUTE_PREDICTOR_Q", "8"))
K = max(Q, int(os.environ.get("OMLX_MOE_ROUTE_PREDICTOR_K", "30")))


def scorers(gates: list) -> list[Callable[[mx.array], mx.array] | None]:
    """One scorer per wrapped layer for the next layer's experts; the last layer gets ``None``.

    ``gates`` are the wrapped layers' routers in order.
    """
    if SOURCE == "gate":
        return [*gates[1:], None]
    data = np.load(SOURCE)
    w, b = data["w"], data["b"]
    if w.shape[0] != len(gates) - 1:
        raise ValueError(
            f"{SOURCE} holds {w.shape[0]} layer predictors for {len(gates)} wrapped layers; "
            "it was fitted on a different model"
        )
    weights = [
        mx.array(w[layer]).astype(mx.bfloat16) for layer in range(len(gates) - 1)
    ]
    biases = [mx.array(b[layer]).astype(mx.bfloat16) for layer in range(len(gates) - 1)]
    mx.eval(*weights, *biases)
    out: list[Callable[[mx.array], mx.array] | None] = [
        lambda x, weight=weight, bias=bias: x @ weight.T + bias
        for weight, bias in zip(weights, biases, strict=True)
    ]
    return [*out, None]
