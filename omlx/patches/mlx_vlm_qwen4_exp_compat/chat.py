# SPDX-License-Identifier: Apache-2.0
from types import MethodType

from mlx_vlm.tools.parsers import qwen3_coder

from ..ernie5_5.processing import TokenizedPrompt

_TURN_END = "<|im_end|>\n"


def install_segment_chat(processor) -> None:
    tokenizer = processor.tokenizer
    render = type(tokenizer).apply_chat_template

    def apply_chat_template(
        tokenizer, messages, tokenize=False, continue_final_message=False, **kwargs
    ):
        partial = (
            continue_final_message and messages and messages[-1]["role"] == "assistant"
        )
        if partial:
            kwargs["add_generation_prompt"] = False
        token_ids = render(
            tokenizer, messages, tokenize=True, return_dict=False, **kwargs
        )
        if partial:
            token_ids = token_ids[: -len(tokenizer.encode(_TURN_END))]
        if tokenize:
            return token_ids
        text = render(tokenizer, messages, tokenize=False, **kwargs)
        if partial:
            text = text.removesuffix(_TURN_END)
        return TokenizedPrompt(text, token_ids)

    tokenizer.apply_chat_template = MethodType(apply_chat_template, tokenizer)
    processor.apply_chat_template = tokenizer.apply_chat_template
    tokenizer.has_tool_calling = True
    tokenizer.tool_call_start = qwen3_coder.tool_call_start
    tokenizer.tool_call_end = qwen3_coder.tool_call_end
    tokenizer.tool_parser = qwen3_coder.parse_tool_call
