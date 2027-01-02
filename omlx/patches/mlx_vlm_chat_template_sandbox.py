# SPDX-License-Identifier: Apache-2.0
"""Render mlx-vlm processor chat templates in a sandboxed Jinja environment."""

import importlib
from functools import wraps

from jinja2.sandbox import ImmutableSandboxedEnvironment

# mlx-vlm: these processors render chat templates with unsandboxed jinja2.
_PROCESSORS = {
    "phi3_v": ("mlx_vlm.models.phi3_v.processing_phi3_v", "Phi3VProcessor"),
    "phi3-v": ("mlx_vlm.models.phi3_v.processing_phi3_v", "Phi3VProcessor"),
    "phi3v": ("mlx_vlm.models.phi3_v.processing_phi3_v", "Phi3VProcessor"),
    "kimi_vl": ("mlx_vlm.models.kimi_vl.processing_kimi_vl", "KimiVLProcessor"),
    "ernie4_5_moe_vl": (
        "mlx_vlm.models.ernie4_5_moe_vl.processing_ernie4_5_moe_vl",
        "Ernie4_5_VLProcessor",
    ),
    "molmo": ("mlx_vlm.models.molmo.processing_molmo", "MolmoProcessor"),
    "molmo2": ("mlx_vlm.models.molmo2.processing", "Molmo2Processor"),
    "locateanything": (
        "mlx_vlm.models.locateanything.processing_locateanything",
        "LocateAnythingProcessor",
    ),
}
_ENVIRONMENT = ImmutableSandboxedEnvironment(extensions=["jinja2.ext.loopcontrols"])


def apply_chat_template_sandbox_patch(model_type: str | None) -> bool:
    """Render this model type's chat templates sandboxed, as transformers does."""
    # mlx-vlm: processors are looked up by the lower-cased model_type.
    model_type = (model_type or "").lower()
    if model_type not in _PROCESSORS:
        return False
    module_name, class_name = _PROCESSORS[model_type]
    processor_class = getattr(importlib.import_module(module_name), class_name)
    original = processor_class.apply_chat_template
    if getattr(original, "_omlx_sandboxed", False):
        return False

    @wraps(original)
    def apply_chat_template(
        self,
        conversation,
        chat_template=None,
        add_generation_prompt=False,
        tokenize=False,
        **kwargs,
    ):
        if chat_template is None:
            chat_template = getattr(self, "chat_template", None)
        if chat_template is None:
            chat_template = getattr(self.tokenizer, "chat_template", None)
        if chat_template is None:
            return original(
                self,
                conversation,
                add_generation_prompt=add_generation_prompt,
                tokenize=tokenize,
                **kwargs,
            )
        rendered = _ENVIRONMENT.from_string(chat_template).render(
            messages=conversation,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        if tokenize:
            return self.tokenizer.encode(rendered)
        return rendered

    apply_chat_template._omlx_sandboxed = True
    processor_class.apply_chat_template = apply_chat_template
    return True
