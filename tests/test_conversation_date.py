# SPDX-License-Identifier: Apache-2.0
"""The date a chat template prints must not change inside a conversation."""

from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlx.core as mx
import pytest
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from omlx import conversation_date
from omlx.engine.batched import BatchedEngine
from omlx.engine.vlm import VLMBatchedEngine

TEMPLATE = (
    "{%- set current_date = current_date | default("
    "strftime_now('%Y-%m-%d') if strftime_now is defined else none) -%}"
    "Date: {{ current_date }}\n"
    "{%- for m in messages %}[{{ m.role }}]"
    "{%- if m.content is string %}{{ m.content }}{% else %}"
    "{%- for part in m.content %}"
    "{{- '<img>' if part.type == 'image' else part.text }}"
    "{%- endfor %}{% endif %}{% endfor %}"
)
FIRST = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "one"},
]
SECOND = FIRST + [
    {"role": "assistant", "content": "ok"},
    {"role": "user", "content": "two"},
]


@pytest.fixture
def clock(monkeypatch):
    class Clock(datetime):
        current = datetime(2026, 12, 23, 23, 50)

        @classmethod
        def now(cls):
            return cls.current

    monkeypatch.setattr(conversation_date, "datetime", Clock)
    monkeypatch.setattr("transformers.utils.chat_template_utils.datetime", Clock)
    conversation_date._rendered_prompts.clear()
    yield Clock
    conversation_date._rendered_prompts.clear()


def make_tokenizer(template=TEMPLATE):
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"a": 0}, unk_token="a")),
        chat_template=template,
    )


def make_render(template=TEMPLATE):
    engine = BatchedEngine(model_name="date-test")
    engine._tokenizer = make_tokenizer(template)
    return lambda messages, **kwargs: engine._apply_chat_template(
        [dict(m) for m in messages], chat_template_kwargs=kwargs
    )


@pytest.mark.parametrize(
    "template",
    [TEMPLATE, 'Date: {{ strftime_now("%Y-%m-%d") }}\n' + TEMPLATE.split("\n", 1)[1]],
)
def test_conversation_keeps_its_date_and_new_ones_get_today(clock, template):
    render = make_render(template)
    assert render(FIRST) == "Date: 2026-12-23[system]Be brief.[user]one"
    clock.current = datetime(2026, 12, 24, 0, 10)
    assert render(SECOND) == (
        "Date: 2026-12-23[system]Be brief.[user]one[assistant]ok[user]two"
    )
    third = SECOND + [
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "three"},
    ]
    clock.current = datetime(2026, 12, 24, 1, 5)
    assert render(third).startswith("Date: 2026-12-23[")
    assert render(FIRST).startswith("Date: 2026-12-24[")


def test_conversation_gets_today_after_a_pause(clock):
    render = make_render()
    render(FIRST)
    clock.current = datetime(2026, 12, 24, 8, 0)
    assert render(SECOND).startswith("Date: 2026-12-24[")


def test_date_of_a_conversation_without_pauses_is_at_most_a_day_old(clock):
    render = make_render()
    messages = list(FIRST)
    for _ in range(4 * 48):
        prompt = render(messages)
        printed = datetime.fromisoformat(prompt[6:16]).date()
        assert clock.current.date() - printed <= timedelta(days=1)
        clock.current += timedelta(minutes=30)
        messages += SECOND[2:]


def test_repeated_prompt_with_example_turns_gets_today(clock):
    """A daily job that sends the same example turns starts a new conversation."""
    render = make_render()
    assert render(SECOND).startswith("Date: 2026-12-23[")
    clock.current = datetime(2026, 12, 24, 8, 0)
    assert render(SECOND).startswith("Date: 2026-12-24[")


def test_requested_date_wins(clock):
    render = make_render()
    render(FIRST)
    clock.current = datetime(2026, 12, 24, 0, 10)
    assert render(SECOND, current_date="2030-01-01").startswith("Date: 2030-01-01[")


def test_first_image_on_the_next_day_keeps_the_text_prefix(clock):
    engine = VLMBatchedEngine(model_name="date-test")
    engine._processor = make_tokenizer()
    engine._vlm_model = MagicMock()
    engine._vlm_model.config.model_type = "gemma3"
    engine._vlm_model.get_input_embeddings.return_value = SimpleNamespace(
        inputs_embeds=mx.zeros((1, 1, 1))
    )
    engine._vision_cache = None

    def encode(processor, images=None, prompts=None, **kwargs):
        return {
            "input_ids": mx.array([[ord(c) for c in prompts[0]]]),
            "pixel_values": mx.zeros((1, 1)),
        }

    with patch("mlx_vlm.utils.prepare_inputs", side_effect=encode):
        first = engine._prepare_vision_inputs(FIRST, [])[0]
        clock.current = datetime(2026, 12, 24, 0, 10)
        image_turn = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:,"}},
                {"type": "text", "text": "two"},
            ],
        }
        tokens, _, _, _, image_start, _ = engine._prepare_vision_inputs(
            SECOND[:3] + [image_turn], [Image.new("RGB", (4, 4))]
        )

    prompt = "".join(map(chr, tokens))
    assert prompt.startswith("".join(map(chr, first)))
    assert prompt.startswith("Date: 2026-12-23[")
    assert prompt[image_start:].startswith("[user]")
