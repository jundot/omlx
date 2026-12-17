# SPDX-License-Identifier: Apache-2.0
"""Tokenizer and Pixtral multimodal processor loading for Mistral Large 5."""

import json
import re
from pathlib import Path
from typing import Any

from mlx_vlm.models.base import load_chat_template
from mlx_vlm.models.mistral3.processing_mistral3 import Mistral3Processor
from mlx_vlm.models.pixtral.image_processing_pixtral import PixtralImageProcessor
from transformers import AutoTokenizer, PreTrainedTokenizerFast

THINK_START = "[THINK]"
THINK_END = "[/THINK]"
TOOL_CALL_START = "[TOOL_CALLS]"
ARGS_MARKER = "[ARGS]"

_TOOL_CALL_RE = re.compile(r"\[TOOL_CALLS\]([^\[]+?)\[ARGS\](.*?)(?=\[TOOL_CALLS\]|$)", re.DOTALL)


def parse_mistral5_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse Mistral v13/v15 [TOOL_CALLS]name[ARGS]{...} payloads."""
    calls: list[dict[str, Any]] = []
    for match in _TOOL_CALL_RE.finditer(text):
        name = match.group(1).strip()
        raw_args = match.group(2).strip()
        try:
            args = json.loads(raw_args) if raw_args else {}
        except json.JSONDecodeError:
            args = raw_args
        calls.append({"name": name, "arguments": args})
    return calls


def load_tokenizer(path: Path, *, trust_remote_code: bool = False) -> Any:
    """Load the converted HuggingFace fast tokenizer without MistralCommonBackend."""
    tok_json = path / "tokenizer.json"
    if tok_json.exists():
        tokenizer = PreTrainedTokenizerFast.from_pretrained(str(path))
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            str(path),
            fix_mistral_regex=True,
            trust_remote_code=trust_remote_code,
        )
    load_chat_template(tokenizer, str(path))
    tokenizer.has_tool_calling = True
    tokenizer.tool_call_start = TOOL_CALL_START
    tokenizer.tool_call_end = ""
    tokenizer.tool_parser = parse_mistral5_tool_calls
    return tokenizer


def load_processor(path: Path, *, trust_remote_code: bool = False) -> Any:
    """Load a Mistral3Processor backed by the HF fast tokenizer and Pixtral image processor."""
    tokenizer = load_tokenizer(path, trust_remote_code=trust_remote_code)
    proc_cfg_path = path / "processor_config.json"
    proc_cfg = (
        json.loads(proc_cfg_path.read_text(encoding="utf-8"))
        if proc_cfg_path.exists()
        else {}
    )
    preproc_path = path / "preprocessor_config.json"
    if preproc_path.exists():
        image_processor = PixtralImageProcessor.from_pretrained(str(path))
    else:
        image_processor = PixtralImageProcessor()

    processor = Mistral3Processor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        patch_size=int(proc_cfg.get("patch_size", 14)),
        spatial_merge_size=int(proc_cfg.get("spatial_merge_size", 2)),
        image_token=str(proc_cfg.get("image_token", "[IMG]")),
        image_break_token=str(proc_cfg.get("image_break_token", "[IMG_BREAK]")),
        image_end_token=str(proc_cfg.get("image_end_token", "[IMG_END]")),
    )
    processor.chat_template = tokenizer.chat_template
    return processor
