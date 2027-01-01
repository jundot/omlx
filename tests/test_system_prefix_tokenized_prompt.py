from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, List

from omlx.engine.base import BaseEngine


@dataclass
class _TokenizedPrompt:
    token_ids: List[int]


class _DummyEngine(BaseEngine):
    def __init__(self, renderer: Any, tokenizer: Any = None) -> None:
        self._apply_chat_template = renderer
        self._tokenizer = tokenizer or SimpleNamespace(encode=lambda s: [ord(c) for c in s])

    @property
    def model_name(self) -> str:
        return "dummy"

    @property
    def model_type(self) -> str:
        return "llm"

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def generate(
        self,
        prompt: Any,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        **kwargs: Any,
    ) -> Any:
        return None

    async def stream_generate(self, *args: Any, **kwargs: Any) -> Any:
        yield None

    async def chat(self, *args: Any, **kwargs: Any) -> Any:
        return None

    async def stream_chat(self, *args: Any, **kwargs: Any) -> Any:
        yield None

    def get_stats(self) -> dict:
        return {}

    def get_cache_stats(self) -> dict:
        return {}


def test_tokenized_prompt_common_prefix_on_second_call() -> None:
    calls: List[str] = []

    def render(messages: List[dict], tools: Any, **kwargs: Any) -> _TokenizedPrompt:
        probe = messages[-1]["content"]
        calls.append(probe)
        tail = 100 if probe == "A" else 200
        return _TokenizedPrompt(token_ids=[1, 2, 3, 4, tail])

    engine = _DummyEngine(render)
    messages = [{"role": "system", "content": "Be helpful."}]

    assert engine._system_prefix_ids(messages, tools=None, chat_template_kwargs=None) is None
    assert calls == []

    prefix = engine._system_prefix_ids(messages, tools=None, chat_template_kwargs=None)
    assert prefix == [1, 2, 3, 4]
    assert calls == ["A", "B"]

    assert engine._system_prefix_ids(messages, tools=None, chat_template_kwargs=None) == [1, 2, 3, 4]
    assert calls == ["A", "B"]


def test_string_template_branch_unchanged() -> None:
    encoded: List[str] = []

    class _Tokenizer:
        def encode(self, text: str) -> List[int]:
            encoded.append(text)
            return [ord(c) for c in text]

    def render(messages: List[dict], tools: Any, **kwargs: Any) -> str:
        probe = messages[-1]["content"]
        return f"<|sys|>{messages[0]['content']}<|user|>{probe}"

    engine = _DummyEngine(render, tokenizer=_Tokenizer())
    messages = [{"role": "system", "content": "System"}]

    assert engine._system_prefix_ids(messages, tools=None, chat_template_kwargs=None) is None
    prefix = engine._system_prefix_ids(messages, tools=None, chat_template_kwargs=None)
    assert prefix == [ord(c) for c in "<|sys|>System<|user|>"]
    assert encoded == ["<|sys|>System<|user|>"]


def test_diverging_or_empty_token_ids_returns_none() -> None:
    def render_diverging(messages: List[dict], tools: Any, **kwargs: Any) -> _TokenizedPrompt:
        probe = messages[-1]["content"]
        return _TokenizedPrompt(token_ids=[10, 1] if probe == "A" else [20, 2])

    engine = _DummyEngine(render_diverging)
    messages = [{"role": "system", "content": "System"}]
    assert engine._system_prefix_ids(messages, tools=None, chat_template_kwargs=None) is None
    assert engine._system_prefix_ids(messages, tools=None, chat_template_kwargs=None) is None

    def render_empty(messages: List[dict], tools: Any, **kwargs: Any) -> _TokenizedPrompt:
        return _TokenizedPrompt(token_ids=[])

    engine_empty = _DummyEngine(render_empty)
    assert engine_empty._system_prefix_ids(messages, tools=None, chat_template_kwargs=None) is None
    assert engine_empty._system_prefix_ids(messages, tools=None, chat_template_kwargs=None) is None


def test_render_exception_is_swallowed_and_returns_none() -> None:
    def render_boom(messages: List[dict], tools: Any, **kwargs: Any) -> Any:
        raise RuntimeError("boom")

    engine = _DummyEngine(render_boom)
    messages = [{"role": "system", "content": "System"}]
    assert engine._system_prefix_ids(messages, tools=None, chat_template_kwargs=None) is None
    assert engine._system_prefix_ids(messages, tools=None, chat_template_kwargs=None) is None
