# SPDX-License-Identifier: Apache-2.0
"""End qwen3_coder parameter values at their own close tag."""

import importlib
import re

# mlx-lm and mlx-vlm end a value at its first "</parameter>". A value may quote
# that tag; the element's own close is followed by the next parameter or the end.
_OWN_CLOSE = r"</parameter>(?=\s*(?:<parameter=|\Z))"

PARAMETER_PATTERNS = {
    "mlx_lm.tool_parsers.qwen3_coder": re.compile(
        rf"<parameter=(.*?){_OWN_CLOSE}", re.DOTALL
    ),
    "mlx_vlm.tools.parsers.qwen3_coder": re.compile(
        rf"<parameter=(.*?)({_OWN_CLOSE}|\Z)", re.DOTALL
    ),
}


def ensure_qwen3_coder_parameter_close(module_name: str) -> None:
    """Make the named qwen3_coder parser keep literal closes inside values."""
    module = importlib.import_module(module_name)
    module._parameter_regex = PARAMETER_PATTERNS[module_name]
