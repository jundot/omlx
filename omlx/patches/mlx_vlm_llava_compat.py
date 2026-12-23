# SPDX-License-Identifier: Apache-2.0
"""Keep tokenizer kwargs out of the LLaVA image processor."""

from copy import copy
from functools import wraps


def apply_mlx_vlm_llava_compat_patch() -> bool:
    """Keep tokenizer kwargs out of mlx-vlm LLaVA's image processor; True on install."""
    from mlx_vlm.models.llava.processing_llava import LlavaProcessor
    from transformers.processing_utils import ImagesKwargs, TextKwargs

    original = LlavaProcessor.__call__
    if getattr(original, "_omlx_llava_compat", False):
        return False

    tokenizer_only = frozenset(TextKwargs.__annotations__) - frozenset(
        ImagesKwargs.__annotations__
    )

    @wraps(original)
    def _call(self, images=None, text=None, **kwargs):
        clone = copy(self)
        image_processor = self.image_processor

        def process_image(images, **image_kwargs):
            return image_processor(
                images,
                **{
                    key: value
                    for key, value in image_kwargs.items()
                    if key not in tokenizer_only
                },
            )

        clone.image_processor = process_image
        return original(clone, images, text, **kwargs)

    _call._omlx_llava_compat = True
    LlavaProcessor.__call__ = _call
    return True
