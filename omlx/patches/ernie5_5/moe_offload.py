# SPDX-License-Identifier: Apache-2.0
"""Expert offload for the ERNIE 5.5 HF release checkpoints.

The FP4 release stores routed experts one tensor per expert under the HF
names (``model.layers.{L}.block_sparse_moe.experts.{e}.{w1,w3,w2}.weight``
as int8 E2M1 pairs, plus ``.weight_scale_inv`` E8M0 scales per 32 values).
Those bytes are exactly what MLX mxfp4 consumes, so a slot fetch is a pure
view — the same reinterpret ``repack`` performs at eager load.
"""

import json
from functools import lru_cache
from pathlib import Path

from ...model_discovery import is_ernie5_5_release_config
from ..moe_expert_offload import (
    CheckpointExpertStore,
    _GLUStoreView,
    _minimum_experts,
)

_PROJS = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
_FIELDS = {"weight": "weight", "scales": "weight_scale_inv"}


def is_release_mxfp4(config) -> bool:
    """True for the FP4 release (mxfp4 routed experts), False for FP8."""
    return (
        is_ernie5_5_release_config(config)
        and config.get("quantization_config", {}).get("expert_dtype") == "mxfp4"
    )


class ErnieReleaseGluView(_GLUStoreView):
    """Checkpoint naming for one FP4-release routed layer.

    ``path`` is the module tree path of the ``SwitchGLU`` (with or without
    the ``language_model.`` prefix; both engine routings parse to the same
    layer index).
    """

    def __init__(self, store: CheckpointExpertStore, path: str):
        parts = path.split(".")
        layer = parts[parts.index("layers") + 1]
        super().__init__(
            store, f"model.layers.{layer}.block_sparse_moe", per_expert=True
        )

    def _name(self, proj: str, field: str, expert: int) -> str:
        return f"{self._prefix}.experts.{expert}.{_PROJS[proj]}.{_FIELDS[field]}"


def _signature(path):
    files = [Path(path) / "config.json", *Path(path).glob("*.safetensors")]
    index = Path(path) / "model.safetensors.index.json"
    if index.exists():
        files.append(index)
    return tuple(
        (str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in sorted(files)
    )


def estimate_expert_savings(path, fraction):
    """Bytes expert offload removes from RAM, or 0 when nothing streams.

    Header-only; raises ``ValueError`` for a layout the dialect view cannot
    fetch, so eligibility and the fetched bytes can never disagree.
    """
    return _estimate_expert_savings(str(path), float(fraction), _signature(path))


@lru_cache(maxsize=32)
def _estimate_expert_savings(path, fraction, signature):
    config = json.loads((Path(path) / "config.json").read_text())
    text = config.get("text_config", config)
    count = int(text["n_routed_experts"])
    # Default matches ModelConfig / switch_geometry: layer 0 is dense.
    first = int(text.get("first_k_dense_replace", 1))
    layers = int(text["num_hidden_layers"])
    latent = int(text["moe_latent_size"])
    inter = int(text["moe_intermediate_size"])
    # (out, in) per projection; mxfp4 packs two codes per byte, one E8M0
    # scale per 32 values.
    widths = {"w1": (inter, latent), "w3": (inter, latent), "w2": (latent, inter)}
    store = CheckpointExpertStore(path)
    full = 0
    for layer in range(first, layers):
        for expert in range(count):
            for proj, (out, width) in widths.items():
                base = (
                    f"model.layers.{layer}.block_sparse_moe"
                    f".experts.{expert}.{proj}"
                )
                for field, dtype, shape in (
                    (".weight", "I8", (out, width // 2)),
                    (".weight_scale_inv", "F8_E8M0", (out, width // 32)),
                ):
                    name = base + field
                    if not store.has(name):
                        raise ValueError(f"Checkpoint is missing expert tensor: {name}")
                    got, got_dtype = store.spec(name)
                    if got != shape or got_dtype != dtype:
                        raise ValueError(
                            f"Unsupported release expert tensor {name}: "
                            f"{got_dtype} {list(got)} != {dtype} {list(shape)}"
                        )
                    full += store.plan_tensor(name).nbytes
    capacity = min(count, max(_minimum_experts(path), round(count * fraction)))
    return full - full * capacity // count
