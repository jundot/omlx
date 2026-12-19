# SPDX-License-Identifier: Apache-2.0
from mlx_vlm.tools.parsers import qwen3_coder

from ..ernie5_5.processing import TokenizedPrompt

_TURN_END = "<|im_end|>\n"


def install_segment_chat(processor) -> None:
    tokenizer = processor.tokenizer
    render = tokenizer.apply_chat_template

    def apply_chat_template(
        messages, tokenize=False, continue_final_message=False, **kwargs
    ):
        # The Qwen4 tokenizer ignores continue_final_message and closes every turn.
        partial = continue_final_message and messages[-1]["role"] == "assistant"
        token_ids = render(messages, tokenize=True, return_dict=False, **kwargs)
        if partial:
            token_ids = token_ids[: -len(tokenizer.encode(_TURN_END))]
        if tokenize:
            return token_ids
        text = render(messages, tokenize=False, **kwargs)
        if partial:
            text = text.removesuffix(_TURN_END)
        return TokenizedPrompt(text, token_ids)

    processor.apply_chat_template = apply_chat_template
    tokenizer.has_tool_calling = True
    tokenizer.tool_call_start = qwen3_coder.tool_call_start
    tokenizer.tool_call_end = qwen3_coder.tool_call_end
    tokenizer.tool_parser = qwen3_coder.parse_tool_call
