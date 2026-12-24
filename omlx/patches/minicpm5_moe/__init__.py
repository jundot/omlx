# SPDX-License-Identifier: Apache-2.0
"""MiniCPM5 MoE support from mlx-vlm revision 7150870c0ebfd8e3b07f8bb41d0c7f939998b4f6."""

from pathlib import Path
from types import ModuleType

mlx_vlm: ModuleType | None

try:
    import mlx_vlm.models
    from mlx_vlm.prompt_utils import MODEL_CONFIG, MessageFormat
except ImportError:
    mlx_vlm = None


def apply_minicpm5_moe_patch() -> bool:
    """Register the upstream MiniCPM5 MoE package in the pinned mlx-vlm runtime."""
    if mlx_vlm is None:
        return False
    path = str(Path(__file__).parent / "vendor" / "mlx_vlm" / "models")
    if path in mlx_vlm.models.__path__:
        return False
    mlx_vlm.models.__path__.append(path)
    MODEL_CONFIG["minicpm5_moe"] = MessageFormat.TEXT_ONLY
    return True
