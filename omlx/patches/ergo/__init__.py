# SPDX-License-Identifier: Apache-2.0
"""Register Amazon Ergo (``model_type: ergo``) until mlx-lm supports it.

* ``mlx_lm.models.ergo``: the vendored MLX port, used only when the
  environment has no such module.
* ``mlx_lm.tool_parsers.ergo``: the ``<ctrl3>{json}<ctrl4>`` parser, set as
  the model's ``TOKENIZER_DEFAULTS["tool_parser_type"]`` so checkpoint files
  stay untouched (a cluster hashes every *.json in the model folder).
* ``TextStateMachine.from_tokenizer``: hands wrappers that carry the Ergo
  protocol (see :mod:`.protocol`) to the Ergo response reader.
"""

import importlib
import sys

_APPLIED = False


def apply_ergo_patch() -> bool:
    global _APPLIED
    if _APPLIED:
        return False
    for target, source in (
        ("mlx_lm.models.ergo", ".ergo_model"),
        ("mlx_lm.tool_parsers.ergo", ".tool_parser"),
    ):
        try:
            importlib.import_module(target)
        except ModuleNotFoundError as error:
            if error.name != target:
                raise
            module = importlib.import_module(source, __name__)
            sys.modules[target] = module
            package, name = target.rsplit(".", 1)
            setattr(importlib.import_module(package), name, module)

    model_module = importlib.import_module("mlx_lm.models.ergo")
    defaults = dict(getattr(model_module, "TOKENIZER_DEFAULTS", None) or {})
    defaults.setdefault("tool_parser_type", "ergo")
    model_module.TOKENIZER_DEFAULTS = defaults

    from .protocol import patch_text_state_machine

    patch_text_state_machine()
    _APPLIED = True
    return True
