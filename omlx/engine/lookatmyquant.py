# SPDX-License-Identifier: Apache-2.0
"""LookAtMyQuant engine: serve LookAtMyQuant packed checkpoints in-process."""

from __future__ import annotations

import asyncio
import gc
import logging
import threading
from collections.abc import AsyncIterator
from typing import Any

from .base import ActivityTrackingMixin, BaseEngine, GenerationOutput

logger = logging.getLogger(__name__)

_STREAM_DONE = object()


class LookAtMyQuantEngine(ActivityTrackingMixin, BaseEngine):
    def __init__(self, model_name: str):
        super().__init__()
        self._model_name = model_name
        self._runtime: Any = None
        self._last_stats: dict[str, Any] = {}

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def model_type(self) -> str | None:
        return "lookatmyquant"

    @property
    def tokenizer(self) -> Any:
        return self._runtime.tokenizer if self._runtime is not None else None

    async def start(self) -> None:
        if self._runtime is not None:
            return
        try:
            from runtime_mlx import Runtime
        except ImportError as exc:
            raise ImportError(
                "lookatmyquant is required to serve its packed models. "
                'Install it with: pip install "omlx[lookatmyquant]"'
            ) from exc
        logger.info(f"Starting LookAtMyQuant engine: {self._model_name}")
        self._runtime = await asyncio.to_thread(Runtime.load, self._model_name)
        logger.info(f"LookAtMyQuant engine started: {self._model_name}")

    async def stop(self) -> None:
        if self._runtime is None:
            return
        self._runtime = None
        gc.collect()
        from ..engine_core import get_mlx_executor

        def release() -> None:
            import mlx.core as mx

            mx.synchronize()
            mx.clear_cache()

        await asyncio.get_running_loop().run_in_executor(get_mlx_executor(), release)

    def _warn_unsupported(self, tools: list[dict] | None) -> None:
        if tools:
            logger.warning(
                "%s: the LookAtMyQuant runtime does not support tool calling; "
                "tools were ignored",
                self._model_name,
            )

    def _encode(self, messages: list[dict[str, Any]], thinking: Any) -> list[int]:
        return self._runtime.encode_messages(messages, thinking=bool(thinking))

    def _thinking_flag(self, kwargs: dict) -> bool:
        return bool((kwargs.get("chat_template_kwargs") or {}).get("enable_thinking"))

    def _chunk_output(self, chunk: Any) -> GenerationOutput:
        if chunk.finish_reason is not None:
            self._last_stats = {
                "prompt_tps": chunk.prompt_tps,
                "generation_tps": chunk.generation_tps,
                "tokens_per_check": chunk.tokens_per_check,
            }
        return GenerationOutput(
            text=chunk.text,
            tokens=list(chunk.token_ids),
            new_text=chunk.text,
            prompt_tokens=chunk.prompt_tokens,
            completion_tokens=chunk.generation_tokens,
            finished=chunk.finish_reason is not None,
            finish_reason=chunk.finish_reason,
            prompt_tps=chunk.prompt_tps,
            generation_tps=chunk.generation_tps,
        )

    async def _stream_chunks(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> AsyncIterator[Any]:
        # The runtime has no top_k, min_p or penalty knobs; only temp/top_p map.
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        cancelled = threading.Event()

        def pump() -> None:
            try:
                for chunk in self._runtime.stream_tokens(
                    prompt_ids, max_tokens=max_tokens, temp=temperature, top_p=top_p
                ):
                    if cancelled.is_set():
                        break
                    asyncio.run_coroutine_threadsafe(queue.put(chunk), loop)
            except BaseException as exc:
                asyncio.run_coroutine_threadsafe(queue.put(exc), loop)
            finally:
                asyncio.run_coroutine_threadsafe(queue.put(_STREAM_DONE), loop)

        loop.run_in_executor(None, pump)
        try:
            while True:
                item = await queue.get()
                if item is _STREAM_DONE:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            cancelled.set()

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        tools: list[dict] | None = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        self._warn_unsupported(tools)
        prompt_ids = self._encode(messages, self._thinking_flag(kwargs))
        activity_id = self._begin_activity("chat_stream", self._model_name)
        try:
            async for chunk in self._stream_chunks(
                prompt_ids, max_tokens, temperature, top_p
            ):
                yield self._chunk_output(chunk)
        finally:
            self._end_activity(activity_id)

    async def stream_generate(
        self,
        prompt,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        stop: list[str] | None = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        if isinstance(prompt, list):
            prompt_ids = prompt
        else:
            prompt_ids = self._encode(
                [{"role": "user", "content": prompt}], self._thinking_flag(kwargs)
            )
        activity_id = self._begin_activity("generate_stream", self._model_name)
        try:
            async for chunk in self._stream_chunks(
                prompt_ids, max_tokens, temperature, top_p
            ):
                yield self._chunk_output(chunk)
        finally:
            self._end_activity(activity_id)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        tools: list[dict] | None = None,
        **kwargs,
    ) -> GenerationOutput:
        self._warn_unsupported(tools)
        prompt_ids = self._encode(messages, self._thinking_flag(kwargs))
        return await self._collect(prompt_ids, max_tokens, temperature, top_p)

    async def generate(
        self,
        prompt,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        stop: list[str] | None = None,
        **kwargs,
    ) -> GenerationOutput:
        if isinstance(prompt, list):
            prompt_ids = prompt
        else:
            prompt_ids = self._encode(
                [{"role": "user", "content": prompt}], self._thinking_flag(kwargs)
            )
        return await self._collect(prompt_ids, max_tokens, temperature, top_p)

    async def _collect(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> GenerationOutput:
        activity_id = self._begin_activity("generate", self._model_name)
        text = ""
        output = GenerationOutput(text="")
        try:
            async for chunk in self._stream_chunks(
                prompt_ids, max_tokens, temperature, top_p
            ):
                text += chunk.text
                output = self._chunk_output(chunk)
            return GenerationOutput(
                text=text,
                tokens=output.tokens,
                new_text=text,
                prompt_tokens=output.prompt_tokens,
                completion_tokens=output.completion_tokens,
                finish_reason=output.finish_reason,
                finished=True,
                prompt_tps=output.prompt_tps,
                generation_tps=output.generation_tps,
            )
        finally:
            self._end_activity(activity_id)

    def get_stats(self) -> dict[str, Any]:
        return {
            "model_name": self._model_name,
            "loaded": self._runtime is not None,
            "last_request": self._last_stats,
        }

    def get_cache_stats(self) -> dict[str, Any] | None:
        return None

    def __repr__(self) -> str:
        status = "running" if self._runtime is not None else "stopped"
        return f"<LookAtMyQuantEngine model={self._model_name} status={status}>"
