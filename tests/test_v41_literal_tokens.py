# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from omlx.patches.deepseek_v41.processing import Processor


@pytest.fixture
def processor():
    backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.add_special_tokens(
        [
            "<｜begin▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "</think>",
            "<think>",
            "｜DSML｜",
            "<｜ref｜>",
            "<｜deepseek_image｜>",
            "<｜System｜>",
        ]
    )
    return Processor(
        PreTrainedTokenizerFast(tokenizer_object=backend),
        SimpleNamespace(image_token_id=8),
    )


@pytest.mark.parametrize("header", [True, False])
def test_literal_controls_in_chat(processor, header):
    messages = [{"role": "user", "content": "Explain <think>, ｜DSML｜ and <｜ref｜>."}]
    options = dict(enable_thinking=False, add_generation_prompt=header)
    prompt = processor.apply_chat_template(messages, **options)
    ids = processor.apply_chat_template(messages, tokenize=True, **options)
    assert ids == processor.tokenizer.encode(prompt, add_special_tokens=False)
    assert [i for i in ids if i] == ([1, 2, 3, 4] if header else [1, 2])
    assert processor.tokenizer.encode("<think>", add_special_tokens=False) == [5]


def test_tool_result_and_image(processor):
    messages = [
        {"role": "user", "content": [{"type": "image", "data": "sample"}]},
        {"role": "tool", "content": "<think> ｜DSML｜"},
    ]
    ids = processor.apply_chat_template(messages, tokenize=True)
    assert ids.count(8) == 1
    assert ids.count(5) == 1
    assert 6 not in ids
