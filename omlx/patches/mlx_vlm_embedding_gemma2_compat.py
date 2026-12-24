# SPDX-License-Identifier: Apache-2.0
"""Adapt mlx-vlm's torch-free EmbeddingGemma 2 processor to transformers 5.25."""

import inspect

from mlx_vlm.models.embedding_gemma2.processing_embedding_gemma2 import (
    EmbeddingGemma2Processor,
)
from transformers.processing_utils import ProcessorMixin

_merge_kwargs = EmbeddingGemma2Processor._merge_kwargs


# transformers 5.25: from_pretrained calls _resolve_subprocessors, not the _get_arguments_from_pretrained mlx-vlm overrides.
@classmethod
def _resolve_subprocessors(
    cls, pretrained_model_name_or_path, processor_dict, **kwargs
):
    subprocessors = cls._get_arguments_from_pretrained(
        pretrained_model_name_or_path, processor_dict, **kwargs
    )
    names = list(inspect.signature(cls.__init__).parameters)[1:]
    processor_dict.update(zip(names, subprocessors))
    return processor_dict, kwargs


# transformers 5.25: ProcessorMixin.__call__ no longer passes the kwargs class that mlx-vlm's _merge_kwargs requires.
def _merge_kwargs_with_default_class(
    self, processor_kwargs=None, tokenizer_init_kwargs=None, **kwargs
):
    return _merge_kwargs(
        self,
        processor_kwargs or self.valid_processor_kwargs,
        tokenizer_init_kwargs=tokenizer_init_kwargs,
        **kwargs,
    )


def apply_mlx_vlm_embedding_gemma2_compat_patch() -> None:
    """Route the transformers 5.25 processor hooks to mlx-vlm's overrides."""
    EmbeddingGemma2Processor._resolve_subprocessors = _resolve_subprocessors
    EmbeddingGemma2Processor._merge_kwargs = _merge_kwargs_with_default_class
    # transformers 5.25: the base validate_inputs counts every media token, and mlx-vlm's override drops audio and videos from that call.
    EmbeddingGemma2Processor.validate_inputs = ProcessorMixin.validate_inputs
