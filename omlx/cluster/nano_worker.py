# SPDX-License-Identifier: Apache-2.0
"""Bridge the rank-local MLX-LM HTTP implementation to queued Nano generation."""

from __future__ import annotations

from contextlib import contextmanager
from itertools import chain
from pathlib import Path
from threading import Lock
from weakref import WeakValueDictionary

from ..utils.psutil_compat import get_macos_vm_stats, virtual_memory
from .performance import NANO_MAX_CONTEXT
from .prefill_guard import build_guard


def _available_bytes() -> int:
    """Use the enforcer's free and reclaimable pages, without compression credit."""
    stats = get_macos_vm_stats()
    if stats is None:
        return int(virtual_memory().available)
    # Some file-backed pages are already counted as inactive.
    return stats["free"] + max(stats["inactive"], stats.get("external", 0))


def configure_nano_tokenizer(tokenizer) -> None:
    """Teach the worker's MLX-LM state machine Nano's single-token markers."""
    vocab = tokenizer.get_vocab()
    if "[THINK]" not in vocab or "[/THINK]" not in vocab:
        raise ValueError("Expected Nano reasoning delimiters")
    for boundary, text in (("start", "[THINK]"), ("end", "[/THINK]")):
        object.__setattr__(tokenizer, f"_think_{boundary}", text)
        object.__setattr__(tokenizer, f"_think_{boundary}_tokens", (vocab[text],))


class NanoWorker:
    """Run model work on the generation thread and stream on HTTP threads."""

    def __init__(self, model, group, execution, assignments, path, guard_tier, marker):
        from ..patches.mistral_large5.nano_service import NanoService

        self.marker = marker
        self.streaming = execution.nano_streaming
        self.telemetry = None
        self.active = {}
        self.contexts = WeakValueDictionary()
        self.lock = Lock()
        rank = group.rank()
        stage = assignments[rank]
        limit = min(
            NANO_MAX_CONTEXT,
            *(a.max_context_tokens or NANO_MAX_CONTEXT for a in assignments),
        )
        guard = build_guard(
            model,
            rank=rank,
            node_id=stage.node_id,
            layer_count=stage.end_layer - stage.start_layer,
            tensor_parallel_size=stage.tensor_parallel_size,
            memory_guard_tier=guard_tier,
            prefill_step_size=128,
        )
        self.service = NanoService(
            model,
            group,
            check=_available_bytes,
            max_context=limit,
            mtp_path=Path(path) if execution.nano_prediction else None,
            bounded_priority=execution.nano_priority,
            execution=execution,
            admit=guard.check_collective,
            on_start=self._start,
            on_token=self._token,
            on_batch=self._finish,
        )

    def _start(self, rows):
        for row in rows:
            number = row["request_id"]
            with self.lock:
                context = self.contexts.pop(number, None)
            transport = context.transport if context is not None else None
            uid = self.telemetry.begin_request(transport)
            self.active[number] = uid
            if context is not None:
                context.prompt_cache_count = row["cached_tokens"]
                self.telemetry.register_context(uid, context)
            self.telemetry.observe_context(
                uid,
                prompt_tokens=row["prompt_tokens"],
                cached_tokens=row["cached_tokens"],
            )

    def _token(self, number):
        self.telemetry.observe_token(self.active[number])

    def _finish(self, rows):
        for row in rows:
            self.telemetry.finish_request(
                self.active.pop(row["request_id"]), failed="error" in row
            )
        self.marker.update("ready", nano_last_batch=rows)

    def _generate(self, server, generator, request, args):
        if not generator.generation_available():
            raise RuntimeError("Nano generation thread stopped")
        tokenizer = generator.model_provider.tokenizer
        with self.lock:
            prompt, _, _, initial, vision = generator._tokenize(
                tokenizer, request, args
            )
            if vision is not None:
                raise ValueError("Nano generation supports text only")
            if hasattr(generator, "_make_state_machine"):
                stops, states = generator._make_state_machine(
                    generator.model_provider.model_key, tokenizer, args.stop_words
                )
            else:
                # MLX-LM versions using text readers match after decoding.
                stops = server.TextStateMachine.from_stop_words(args.stop_words)
                states = server.TextStateMachine.from_tokenizer(tokenizer)
            ctx = server.GenerationContext(
                has_thinking=tokenizer.has_thinking,
                has_tool_calling=tokenizer.has_tool_calling,
                tool_parser=tokenizer.tool_parser,
                text_sm=states,
                initial_state=initial,
                prompt=prompt,
                prompt_cache_count=0,
            )
            ctx.transport = getattr(request, "_omlx_transport_request_id", None)
            ticket = self.service.submit(
                prompt,
                max_tokens=args.max_tokens,
                interactive=request.nano_interactive,
            )
            ctx.stop = ticket.cancel
            self.contexts[ticket.request_id] = ctx
        tokens = ticket.tokens()
        first = next(tokens)
        replies = self._responses(
            server, tokenizer, stops, ticket, chain((first,), tokens), args.max_tokens
        )
        return ctx, replies if self.streaming else iter(list(replies))

    @staticmethod
    def _responses(server, tokenizer, stops, ticket, tokens, limit):
        matcher = stops.matcher() if hasattr(stops, "matcher") else None
        reader = None if matcher is not None else stops.reader()
        decoder = tokenizer.detokenizer
        try:
            for count, token in enumerate(tokens, 1):
                stopped = token in tokenizer.eos_token_ids or (
                    matcher is not None and matcher.advance(token)
                )
                reason = "stop" if stopped else "length" if count == limit else None
                if not stopped:
                    decoder.add_token(token)
                if reason is not None:
                    if token in tokenizer.eos_token_ids or count == limit:
                        # Propagate a failed final cache or memory check before success.
                        next(tokens, None)
                    decoder.finalize()
                text = decoder.last_segment
                if reader is not None:
                    text, reason = server._apply_stop_words(
                        reader, text, finish_reason=reason
                    )
                yield server.Response(text, token, 0.0, reason, ())
                if reason is not None:
                    break
        finally:
            ticket.cancel()

    @contextmanager
    def install(self, server, telemetry, mx, stream, failed):
        """Keep the stock HTTP protocol, tokenizer, tool parser and SSE framing."""
        self.telemetry = telemetry
        base = server.ResponseGenerator
        handle = server.APIHandler.handle_completion
        worker = self

        class NanoGenerator(base):
            def _generate(self):
                try:
                    mx.set_default_stream(stream)
                    worker.service.run(self._share_object)
                except Exception as exc:
                    failed(f"{type(exc).__name__}: {exc}")
                    raise

            def stop_and_join(self):
                worker.service.close()
                super().stop_and_join()

            def generate(self, request, generation_args, progress_callback=None):
                return worker._generate(server, self, request, generation_args)

        def complete(handler, request, stop_words):
            request.nano_interactive = (
                handler.body.get("nano_priority") == "interactive"
            )
            return handle(handler, request, stop_words)

        server.ResponseGenerator = NanoGenerator
        server.APIHandler.handle_completion = complete
        try:
            yield
        finally:
            server.APIHandler.handle_completion = handle
            server.ResponseGenerator = base
            self.service.close()
