# SPDX-License-Identifier: Apache-2.0
from mlx_vlm.tools.parsers import qwen3_coder

from ...exceptions import InvalidRequestError
from ..ernie5_5.processing import TokenizedPrompt


def install_segment_chat(processor) -> None:
    tokenizer = processor.tokenizer
    render = tokenizer.apply_chat_template

    def apply_chat_template(
        messages, tokenize=False, continue_final_message=False, **kwargs
    ):
        prefix = ""
        if continue_final_message:
            final = messages[-1] if messages else None
            if (
                not isinstance(final, dict)
                or final.get("role") != "assistant"
                or not isinstance(final.get("content"), str)
                or not final["content"]
                or final.get("tool_calls")
                or final.get("tool_responses")
                or final.get("reasoning_content")
                or kwargs.get("add_generation_prompt") is not False
                or kwargs.get("enable_thinking") is not False
                or kwargs.get("reasoning_effort") not in (None, "off")
                or not callable(getattr(tokenizer, "tokenize_segment", None))
            ):
                raise InvalidRequestError(
                    "A partial reply requires a text-only assistant prefix "
                    "with thinking and the generation prompt disabled.",
                    field="messages",
                )
            # Qwen4 closes historical assistant turns and ignores continue_final_message.
            messages = messages[:-1]
            kwargs["add_generation_prompt"] = True
            prefix = final["content"]
        token_ids = render(messages, tokenize=True, return_dict=False, **kwargs)
        if prefix:
            token_ids.extend(tokenizer.tokenize_segment(prefix, allow_special=False))
        if tokenize:
            return token_ids
        text = render(messages, tokenize=False, **kwargs)
        return TokenizedPrompt(text + prefix, token_ids)

    processor.apply_chat_template = apply_chat_template
    tokenizer.has_tool_calling = True
    tokenizer.tool_call_start = qwen3_coder.tool_call_start
    tokenizer.tool_call_end = qwen3_coder.tool_call_end
    tokenizer.tool_parser = qwen3_coder.parse_tool_call
