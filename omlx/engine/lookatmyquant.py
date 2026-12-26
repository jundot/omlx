# SPDX-License-Identifier: Apache-2.0
"""LookAtMyQuant engine: serve LookAtMyQuant packed checkpoints in-process."""

from __future__ import annotations

import asyncio
import logging
import threading
import uuid
from collections.abc import AsyncIterator
from typing import Any

import mlx.core as mx

from ..engine_core import get_mlx_executor
from ..exceptions import RequestAbortedError
from .base import (
    ActivityTrackingMixin,
    BaseEngine,
    GenerationOutput,
    _clear_teardown_references,
)

try:
    from runtime_mlx import Runtime
except ImportError:
    Runtime = None

logger = logging.getLogger(__name__)


class LookAtMyQuantEngine(ActivityTrackingMixin, BaseEngine):
    """Serve a LookAtMyQuant packed checkpoint through the vendor runtime.

    The runtime owns prefill and decode internally and exposes no Scheduler,
    so the enforcer has no watermark target here. Declaring that keeps it from
    reporting a wrapper-chain break that never existed.
    """

    _prefill_memory_guard_managed_externally = True
    supports_request_scoped_abort = True

    def __init__(self, model_name: str):
        super().__init__()
        self._model_name = model_name
        self._runtime: Any = None
        self._last_stats: dict[str, Any] = {}
        self._cancels: dict[str, threading.Event] = {}
        self._cancel_lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def model_type(self) -> str | None:
        return "lookatmyquant"

    @property
    def unsupported_request_fields(self) -> tuple[str, ...]:
        return (
            "tools",
            "stop",
            "logit_bias",
            "no_repeat_ngram_size",
            "repetition_context_size",
            "xtc_probability",
        )

    @property
    def tokenizer(self) -> Any:
        return self._runtime.tokenizer if self._runtime is not None else None

    async def start(self) -> None:
        if self._runtime is not None:
            return
        if Runtime is None:
            raise ImportError(
                "lookatmyquant is required to serve its packed models. "
                'Install it with: pip install "omlx[lookatmyquant]"'
            )
        logger.info("Starting LookAtMyQuant engine: %s", self._model_name)
        loop = asyncio.get_running_loop()
        self._runtime = await loop.run_in_executor(
            get_mlx_executor(), Runtime.load, self._model_name
        )
        logger.info("LookAtMyQuant engine started: %s", self._model_name)

    async def stop(self) -> None:
        if self._runtime is None:
            return
        # Cancel live pumps first: they hold the runtime and the single MLX
        # thread, so tearing down underneath them would free weights mid-decode.
        self.abort_all_requests_now()

        def release() -> None:
            # Release on the MLX thread: the runtime's weights are Metal
            # buffers, so they must be dropped and flushed where they live.
            _clear_teardown_references(self, none_attrs=("_runtime",))
            mx.synchronize()
            mx.clear_cache()

        await asyncio.get_running_loop().run_in_executor(get_mlx_executor(), release)
        self._last_stats = {}

    def _register_cancel(self, request_id: str) -> threading.Event:
        event = threading.Event()
        with self._cancel_lock:
            self._cancels[request_id] = event
        return event

    def _release_cancel(self, request_id: str, event: threading.Event) -> None:
        event.set()
        with self._cancel_lock:
            self._cancels.pop(request_id, None)

    def abort_all_requests_now(self) -> int:
        """Signal every live pump to stop. Safe to call off the event loop."""
        with self._cancel_lock:
            events = list(self._cancels.values())
        for event in events:
            event.set()
        return len(events)

    async def abort_request(
        self,
        request_id: str,
        *,
        reason: str | None = None,
        error_code: str | None = None,
    ) -> bool:
        """Abort one live request; False when it is unknown or already finished."""
        with self._cancel_lock:
            event = self._cancels.pop(request_id, None)
        if event is None:
            return False
        event.set()
        return True

    async def abort_all_requests(
        self,
        *,
        reason: str | None = None,
        error_code: str | None = None,
    ) -> int:
        """Abort all active requests without stopping the engine."""
        return self.abort_all_requests_now()

    def _require_runtime(self) -> Any:
        runtime = self._runtime
        if runtime is None:
            raise RuntimeError(
                f"{self._model_name} is not loaded; the LookAtMyQuant engine "
                "was stopped while a request was in flight"
            )
        return runtime

    def count_chat_tokens(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        is_partial: bool | None = None,
    ) -> int:
        thinking = bool((chat_template_kwargs or {}).get("enable_thinking"))
        return len(self._require_runtime().encode_messages(messages, thinking=thinking))

    def _encode(self, messages: list[dict[str, Any]], thinking: Any) -> list[int]:
        return self._require_runtime().encode_messages(
            messages, thinking=bool(thinking)
        )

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
        request_id: str | None = None,
    ) -> AsyncIterator[Any]:
        # The runtime has no top_k, min_p or penalty knobs; only temp/top_p map.
        runtime = self._require_runtime()
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        # Multi-prompt completions carry no id, and stop() must reach them too.
        request_id = request_id or str(uuid.uuid4())
        cancelled = self._register_cancel(request_id)

        def put(item: Any) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, item)

        def pump() -> None:
            try:
                for chunk in runtime.stream_tokens(
                    prompt_ids, max_tokens=max_tokens, temp=temperature, top_p=top_p
                ):
                    if cancelled.is_set():
                        raise RequestAbortedError(
                            "Request was aborted before it finished",
                            request_id=request_id,
                        )
                    put(chunk)
            except BaseException as exc:
                put(exc)
            finally:
                put(None)

        future = loop.run_in_executor(get_mlx_executor(), pump)
        try:
            while True:
                item = await queue.get()
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            self._release_cancel(request_id, cancelled)
            # The runtime cannot interrupt a decode step, so the pump is joined
            # rather than abandoned: the MLX thread is shared by every model.
            try:
                await future
            except Exception:
                logger.debug(
                    "%s: pump ended with an error during teardown",
                    self._model_name,
                    exc_info=True,
                )
            # An abort error's traceback holds this frame; drop the weights from it.
            runtime = None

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
        prompt_ids = self._encode(messages, self._thinking_flag(kwargs))
        activity_id = self._begin_activity("chat_stream", self._model_name)
        try:
            async for chunk in self._stream_chunks(
                prompt_ids,
                max_tokens,
                temperature,
                top_p,
                kwargs.get("_request_id"),
            ):
                yield self._chunk_output(chunk)
        finally:
            await self._finish_activity(activity_id)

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
                prompt_ids,
                max_tokens,
                temperature,
                top_p,
                kwargs.get("_request_id"),
            ):
                yield self._chunk_output(chunk)
        finally:
            await self._finish_activity(activity_id)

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
        prompt_ids = self._encode(messages, self._thinking_flag(kwargs))
        return await self._collect(
            prompt_ids, max_tokens, temperature, top_p, kwargs.get("_request_id")
        )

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
        return await self._collect(
            prompt_ids, max_tokens, temperature, top_p, kwargs.get("_request_id")
        )

    async def _collect(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
        request_id: str | None = None,
    ) -> GenerationOutput:
        activity_id = self._begin_activity("generate", self._model_name)
        text = ""
        tokens: list[int] = []
        output = GenerationOutput(text="")
        try:
            async for chunk in self._stream_chunks(
                prompt_ids, max_tokens, temperature, top_p, request_id
            ):
                text += chunk.text
                # The runtime emits its terminal chunk with an empty token_ids,
                # so the ids have to be accumulated as they stream past.
                tokens.extend(chunk.token_ids)
                output = self._chunk_output(chunk)
            return GenerationOutput(
                text=text,
                tokens=tokens,
                new_text=text,
                prompt_tokens=output.prompt_tokens,
                completion_tokens=output.completion_tokens,
                finish_reason=output.finish_reason,
                finished=True,
                prompt_tps=output.prompt_tps,
                generation_tps=output.generation_tps,
            )
        finally:
            await self._finish_activity(activity_id)

    def get_stats(self) -> dict[str, Any]:
        return {
            "engine_type": "lookatmyquant",
            "model_name": self._model_name,
            "loaded": self._runtime is not None,
            "last_request": self._last_stats,
        }

    def get_cache_stats(self) -> dict[str, Any] | None:
        return None

    def __repr__(self) -> str:
        status = "running" if self._runtime is not None else "stopped"
        return f"<LookAtMyQuantEngine model={self._model_name} {status}>"
