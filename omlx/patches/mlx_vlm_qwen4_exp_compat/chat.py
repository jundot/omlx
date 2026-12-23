# SPDX-License-Identifier: Apache-2.0
import logging
from pathlib import Path
from types import MethodType

from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment
from mlx_vlm.tools.parsers import qwen3_coder

from ...exceptions import InvalidRequestError
from ..ernie5_5.processing import TokenizedPrompt

logger = logging.getLogger(__name__)

_TURN_END = "<|im_end|>\n"


def _raise_template_error(message: str) -> None:
    raise TemplateError(message)


def install_segment_chat(processor) -> None:
    tokenizer = processor.tokenizer
    render = type(tokenizer).apply_chat_template
    name_or_path = getattr(tokenizer, "name_or_path", None)
    template_path = Path(name_or_path) / "chat_template.jinja" if name_or_path else None

    if template_path is not None and template_path.is_file():
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=["jinja2.ext.loopcontrols"],
        )
        env.policies["json.dumps_kwargs"] = {"ensure_ascii": False}
        env.globals["raise_exception"] = _raise_template_error
        jinja_template = env.from_string(template_path.read_text(encoding="utf-8"))
        logger.info(
            "Qwen4: using root chat_template.jinja override (%s)", template_path
        )

        def apply_chat_template(
            tokenizer, messages, tokenize=False, continue_final_message=False, **kwargs
        ):
            partial = (
                continue_final_message
                and messages
                and messages[-1]["role"] == "assistant"
            )
            if partial:
                kwargs["add_generation_prompt"] = False
            kwargs.pop("return_dict", None)
            try:
                text = jinja_template.render(
                    messages=messages,
                    continue_final_message=continue_final_message,
                    **kwargs,
                )
            except TemplateError as exc:
                raise InvalidRequestError(str(exc), field="messages") from exc
            if partial:
                if text.endswith(_TURN_END):
                    text = text.removesuffix(_TURN_END)
                else:
                    text = text.removesuffix(_TURN_END.rstrip("\n"))
            token_ids = tokenizer.encode(text)
            if tokenize:
                return token_ids
            return TokenizedPrompt(text, token_ids)

    else:

        def apply_chat_template(
            tokenizer, messages, tokenize=False, continue_final_message=False, **kwargs
        ):
            partial = (
                continue_final_message
                and messages
                and messages[-1]["role"] == "assistant"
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
