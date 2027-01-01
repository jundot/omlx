# SPDX-License-Identifier: Apache-2.0

import json
from functools import lru_cache
from itertools import product
from pathlib import Path

from ..deepseek_v41.residency import checkpoint_signature
from ..moe_expert_offload import (
    CheckpointExpertStore,
    _GLUStoreView,
    _minimum_experts,
)
from ..moe_offload_compat import _tensor_bytes

_PROJS = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
_FIELDS = {"weight": "weight", "scales": "weight_scale_inv"}


class ErnieReleaseGluView(_GLUStoreView):
    """Reads one routed layer's experts under the release tensor names."""

    def __init__(self, store: CheckpointExpertStore, path: str):
        parts = path.split(".")
        layer = parts[parts.index("layers") + 1]
        super().__init__(
            store, f"model.layers.{layer}.block_sparse_moe", per_expert=True
        )

    def _name(self, proj: str, field: str, expert: int) -> str:
        return f"{self._prefix}.experts.{expert}.{_PROJS[proj]}.{_FIELDS[field]}"


def estimate_expert_savings(path, fraction):
    """Bytes offload keeps out of memory for the FP4 release, from headers only."""
    return _estimate_expert_savings(
        str(path), float(fraction), checkpoint_signature(path)
    )


@lru_cache(maxsize=32)
def _estimate_expert_savings(path, fraction, signature):
    config = json.loads((Path(path) / "config.json").read_text())
    count = config["n_routed_experts"]
    layers = range(config.get("first_k_dense_replace", 1), config["num_hidden_layers"])
    latent, inter = config["moe_latent_size"], config["moe_intermediate_size"]
    shapes = {"w1": (inter, latent), "w3": (inter, latent), "w2": (latent, inter)}
    store = CheckpointExpertStore(path)
    full = 0
    for layer, expert, proj in product(layers, range(count), shapes):
        name = f"model.layers.{layer}.block_sparse_moe.experts.{expert}.{proj}.weight"
        rows, cols = shapes[proj]
        full += _tensor_bytes(store, name, (rows, cols // 2), {"I8"})
        full += _tensor_bytes(
            store, name + "_scale_inv", (rows, cols // 32), {"F8_E8M0"}
        )
    capacity = min(count, max(_minimum_experts(path), round(count * fraction)))
    return full - full * capacity // count
