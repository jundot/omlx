# SPDX-License-Identifier: Apache-2.0
"""Keep the tokenizer's padding option out of the LLaVA image processor."""

from functools import wraps

from mlx_vlm.models.llava.processing_llava import LlavaProcessor


def apply_mlx_vlm_llava_compat_patch() -> bool:
    """Drop padding from mlx-vlm LLaVA processor calls; True on install."""
    original = LlavaProcessor.__call__
    if getattr(original, "_omlx_llava_compat", False):
        return False

    @wraps(original)
    def call(self, images=None, text=None, **kwargs):
        # transformers: image processors reject padding.
        kwargs.pop("padding", None)
        return original(self, images, text, **kwargs)

    call._omlx_llava_compat = True
    LlavaProcessor.__call__ = call
    return True
