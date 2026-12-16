# SPDX-License-Identifier: Apache-2.0
"""Row-wise image-feature scatter for the pinned mlx-vlm Qwen3-VL family."""

from __future__ import annotations

import importlib

import mlx.core as mx
import numpy as np

_QWEN3_VL_MODULES = (
    "mlx_vlm.models.qwen3_vl.qwen3_vl",
    "mlx_vlm.models.qwen3_vl_moe.qwen3_vl_moe",
    "mlx_vlm.models.qwen3_5.qwen3_5",
    "mlx_vlm.models.clef.clef",
)


def masked_scatter(
    final_embedding: mx.array,
    image_mask_expanded: mx.array,
    scaled_image_features: mx.array,
) -> mx.array:
    """Write feature rows into the token rows selected by a broadcast token mask."""
    # mlx: int32 shape dimensions overflow on a 1-D view of a long embedding.
    hidden_size = final_embedding.shape[-1]
    rows = final_embedding.reshape(-1, hidden_size)
    token_rows = np.where(image_mask_expanded[..., 0].reshape(-1))[0]
    feature_rows = scaled_image_features.reshape(-1, hidden_size)
    if len(token_rows) != feature_rows.shape[0]:
        raise ValueError(
            "Image features and image tokens do not match: "
            f"tokens={len(token_rows)}, features={feature_rows.shape[0]}"
        )
    rows[mx.array(token_rows, mx.uint32)] = feature_rows
    return rows.reshape(final_embedding.shape)


def apply_mlx_vlm_masked_scatter_patch() -> None:
    """Route the Qwen3-VL family's image merge through ``masked_scatter``."""
    for name in _QWEN3_VL_MODULES:
        importlib.import_module(name).masked_scatter = masked_scatter
