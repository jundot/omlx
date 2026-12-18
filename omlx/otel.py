"""OpenTelemetry for oMLX: provider lifecycle, propagation and gen_ai span helpers.

Owner of the TracerProvider lifecycle, the gen_ai.* attribute writers, the
engine-method span decorator, and the deferred scheduler-phase span emitter.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import aclosing, contextmanager
from contextvars import ContextVar
from typing import Any

from opentelemetry import context as context_api, trace
from opentelemetry.baggage.propagation import W3CBaggagePropagator
from opentelemetry.propagate import set_global_textmap
from opentelemetry.propagators.composite import CompositePropagator
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes as genai
from opentelemetry.trace import Span, SpanKind, Status, StatusCode, set_span_in_context
from opentelemetry.trace.propagation.tracecontext import (
    TraceContextTextMapPropagator,
)

from ._version import __version__
from .request import Request, SamplingParams

logger = logging.getLogger(__name__)

# gen_ai attributes not yet published as constants in 0.66b2.
GEN_AI_REQUEST_REASONING_LEVEL = "gen_ai.request.reasoning.level"
GEN_AI_REQUEST_PREVIOUS_RESPONSE_ID = "gen_ai.request.previous_response.id"
GEN_AI_TOKEN_MODALITY = "gen_ai.token.modality"

# Scope-state key carrying the gated SERVER span to the route handler.
API_SPAN_STATE_KEY = "omlx.gen_ai.span"

_TRACER_NAME = "omlx"

# One snapshot to distinguish "caller supplied" from "dataclass default".
_SAMPLING_DEFAULTS = SamplingParams()


def _parse_kv(raw: str) -> dict[str, str]:
    """Parse a comma-separated ``k=v,k=v`` string into a dict."""
    headers: dict[str, str] = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair or "=" not in pair:
            continue
        key, _, value = pair.partition("=")
        headers[key.strip()] = value.strip()
    return headers


def init_otel(settings: Any, *, use_simple_processor: bool = False) -> None:
    """Build and register the global TracerProvider for oMLX.

    Idempotent: an already-registered provider is shut down (flushed) first so
    admin-driven restarts do not leak a processor or drop queued spans.
    """
    endpoint = settings.exporter_otlp_endpoint.strip()
    resource = Resource.create(
        {
            "service.name": "omlx-server",
            "service.version": __version__,
        }
    )

    exporter = _build_span_exporter(
        endpoint, settings.exporter_otlp_protocol, settings.endpoint_headers
    )
    processor = (
        SimpleSpanProcessor(exporter)
        if use_simple_processor
        else BatchSpanProcessor(exporter)
    )
    provider = TracerProvider(
        resource=resource,
        # A sampled parent decides; the ratio only roots new traces.
        sampler=ParentBased(root=TraceIdRatioBased(settings.sample_ratio)),
    )
    provider.add_span_processor(processor)

    existing = trace.get_tracer_provider()
    if isinstance(existing, TracerProvider):
        existing.shutdown()
        # set_tracer_provider() is a one-shot latch: a second call is dropped
        # with a log line, leaving the shut-down provider registered.
        trace._TRACER_PROVIDER = provider  # noqa: SLF001
    else:
        trace.set_tracer_provider(provider)

    set_global_textmap(
        CompositePropagator(
            [TraceContextTextMapPropagator(), W3CBaggagePropagator()]
        )
    )
    logger.info(
        "OTel enabled: endpoint=%s protocol=%s sample_ratio=%s",
        endpoint or "console",
        settings.exporter_otlp_protocol,
        settings.sample_ratio,
    )


def _build_span_exporter(base_url: str, protocol: str, headers: str):
    if not base_url:
        return ConsoleSpanExporter()
    parsed = _parse_kv(headers)
    if protocol == "grpc":
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter,
        )

        # gRPC targets a receiver endpoint, no per-signal path.
        return OTLPSpanExporter(endpoint=base_url, headers=parsed or None)
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
        OTLPSpanExporter,
    )

    # The HTTP exporter takes the full signal URL; the base URL has no path.
    return OTLPSpanExporter(
        endpoint=f"{base_url.rstrip('/')}/v1/traces", headers=parsed or None
    )


def shutdown_otel() -> None:
    """Flush and shut down the global provider."""
    provider = trace.get_tracer_provider()
    if isinstance(provider, TracerProvider):
        provider.shutdown()


def get_tracer() -> trace.Tracer:
    return trace.get_tracer(_TRACER_NAME, __version__)


@contextmanager
def model_load_span(model_id: str) -> "Iterator[Span | None]":
    """Span bracketing a cold model load, under the requesting SERVER span.

    A request that first touches an unloaded model spends most of its life in
    the engine start (weights, tokenizer, splash subprocess, readiness poll),
    which runs before any engine span opens. Without this the SERVER span's
    duration and its engine child's start leave the load as an unexplained gap.
    """
    if not otel_enabled():
        yield None
        return
    tracer = get_tracer()
    with tracer.start_as_current_span(
        f"model.load {model_id}",
        kind=SpanKind.INTERNAL,
        attributes={genai.GEN_AI_PROVIDER_NAME: "omlx", "omlx.model_id": model_id},
    ) as span:
        yield span


def otel_enabled() -> bool:
    """The live setting; False while settings are not initialized."""
    from .settings import get_settings_if_initialized

    settings = get_settings_if_initialized()
    return settings is not None and settings.otel.enabled


def mono_to_wall_ns(anchor_wall_ns: int, anchor_mono: float, mono: float) -> int:
    """Convert a ``time.monotonic()`` stamp to the ``time.time_ns()`` domain."""
    return int(anchor_wall_ns + (mono - anchor_mono) * 1_000_000_000)


def build_sampling_params(
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    frequency_penalty: float | None = None,
    presence_penalty: float | None = None,
    seed: int | None = None,
    stop: list[str] | None = None,
) -> SamplingParams:
    """Assemble a SamplingParams from resolved values, leaving defaults intact.

    The handler resolves sampling through get_sampling_params(); this folds the
    resolved values back into a SamplingParams so record_genai_request_attrs can
    apply its default-vs-supplied filter uniformly.
    """
    d = _SAMPLING_DEFAULTS
    return SamplingParams(
        max_tokens=d.max_tokens if max_tokens is None else max_tokens,
        temperature=d.temperature if temperature is None else temperature,
        top_p=d.top_p if top_p is None else top_p,
        top_k=d.top_k if top_k is None else top_k,
        frequency_penalty=(
            d.frequency_penalty if frequency_penalty is None else frequency_penalty
        ),
        presence_penalty=(
            d.presence_penalty if presence_penalty is None else presence_penalty
        ),
        seed=seed,
        stop=stop,
    )


def record_genai_request_attrs(
    span: Span,
    *,
    operation: str,
    provider: str,
    request_model: str,
    response_model: str | None = None,
    stream: bool = False,
    sampling: SamplingParams | None = None,
    token_modality: str | None = None,
    request_id: str | None = None,
) -> None:
    """Write the request-side gen_ai attributes, skipping None/default values."""
    span.set_attribute(genai.GEN_AI_OPERATION_NAME, operation)
    span.set_attribute(genai.GEN_AI_PROVIDER_NAME, provider)
    span.set_attribute(genai.GEN_AI_REQUEST_MODEL, request_model)
    span.set_attribute(genai.GEN_AI_REQUEST_STREAM, stream)
    if response_model:
        span.set_attribute(genai.GEN_AI_RESPONSE_MODEL, response_model)
    if token_modality:
        span.set_attribute(GEN_AI_TOKEN_MODALITY, token_modality)
    if request_id:
        span.set_attribute("omlx.request.id", request_id)

    if sampling is not None:
        d = _SAMPLING_DEFAULTS
        if sampling.max_tokens != d.max_tokens:
            span.set_attribute(genai.GEN_AI_REQUEST_MAX_TOKENS, sampling.max_tokens)
        if sampling.temperature != d.temperature:
            span.set_attribute(
                genai.GEN_AI_REQUEST_TEMPERATURE, sampling.temperature
            )
        if sampling.top_p != d.top_p:
            span.set_attribute(genai.GEN_AI_REQUEST_TOP_P, sampling.top_p)
        if sampling.top_k != d.top_k:
            span.set_attribute(genai.GEN_AI_REQUEST_TOP_K, sampling.top_k)
        if sampling.frequency_penalty != d.frequency_penalty:
            span.set_attribute(
                genai.GEN_AI_REQUEST_FREQUENCY_PENALTY, sampling.frequency_penalty
            )
        if sampling.presence_penalty != d.presence_penalty:
            span.set_attribute(
                genai.GEN_AI_REQUEST_PRESENCE_PENALTY, sampling.presence_penalty
            )
        if sampling.seed is not None:
            span.set_attribute(genai.GEN_AI_REQUEST_SEED, sampling.seed)
        if sampling.stop:
            span.set_attribute(genai.GEN_AI_REQUEST_STOP_SEQUENCES, list(sampling.stop))


def record_genai_usage_attrs(
    span: Span,
    *,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cached_tokens: int = 0,
    reasoning_tokens: int = 0,
    finish_reasons: list[str] | tuple[str, ...] = (),
    ttft_s: float | None = None,
) -> None:
    """Write usage and response attributes.

    A ``None`` token count means the provider never reported it (an aborted
    stream, a failed call) and the attribute stays absent: a collector reads
    an emitted ``0`` as confirmed zero cost and under-bills. An explicit
    ``0`` in the payload is present-and-zero and is recorded as ``0``.
    ``cache_read.input_tokens`` is a subset of ``input_tokens``, never an
    addition to it; the fresh portion is made explicit as
    ``omlx.usage.input_tokens_uncached`` so reconciliation cannot double-count.
    """
    if input_tokens is not None:
        span.set_attribute(genai.GEN_AI_USAGE_INPUT_TOKENS, input_tokens)
    if output_tokens is not None:
        span.set_attribute(genai.GEN_AI_USAGE_OUTPUT_TOKENS, output_tokens)
    if cached_tokens:
        span.set_attribute(genai.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS, cached_tokens)
        if input_tokens is not None:
            span.set_attribute(
                "omlx.usage.input_tokens_uncached", max(input_tokens - cached_tokens, 0)
            )
    if reasoning_tokens:
        span.set_attribute(genai.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS, reasoning_tokens)
    if finish_reasons:
        span.set_attribute(genai.GEN_AI_RESPONSE_FINISH_REASONS, list(finish_reasons))
    if ttft_s is not None:
        span.set_attribute(genai.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK, ttft_s)


def _first_choice_finish_reason(payload: dict[str, Any]) -> str | None:
    """Finish reason of a chat/completion payload (OpenAI shapes)."""
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return None
    reasons = [
        choice["finish_reason"]
        for choice in choices
        if isinstance(choice, dict) and choice.get("finish_reason")
    ]
    return reasons[0] if reasons else None


def record_genai_usage_payload(span: Span, payload: dict[str, Any]) -> None:
    """Record usage/finish/id/response-model from a wire request/response body.

    Accepts the OpenAI chat/completions, Responses, Anthropic Messages and
    rerank shapes plus their streaming chunk forms; anything unrecognized is
    skipped, so an unknown payload costs one dict lookup per key.
    """
    usage = payload.get("usage")
    if isinstance(usage, dict):
        input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
        output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))
        if input_tokens is not None:
            span.set_attribute(genai.GEN_AI_USAGE_INPUT_TOKENS, int(input_tokens))
        if output_tokens is not None:
            span.set_attribute(genai.GEN_AI_USAGE_OUTPUT_TOKENS, int(output_tokens))
        details = usage.get("input_tokens_details")
        if not isinstance(details, dict):
            details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and details.get("cached_tokens"):
            cached = int(details["cached_tokens"])
            span.set_attribute(genai.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS, cached)
            if input_tokens is not None:
                span.set_attribute(
                    "omlx.usage.input_tokens_uncached", max(int(input_tokens) - cached, 0)
                )
        output_details = usage.get("output_tokens_details")
        if not isinstance(output_details, dict):
            output_details = usage.get("completion_tokens_details")
        if isinstance(output_details, dict) and output_details.get("reasoning_tokens"):
            span.set_attribute(
                genai.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS,
                int(output_details["reasoning_tokens"]),
            )
    response_model = payload.get("model")
    if response_model:
        span.set_attribute(genai.GEN_AI_RESPONSE_MODEL, str(response_model))
    response_id = payload.get("id")
    if response_id:
        span.set_attribute(genai.GEN_AI_RESPONSE_ID, str(response_id))
    delta = payload.get("delta")
    finish = _first_choice_finish_reason(payload)
    if finish is None:
        # Anthropic: stop_reason on the message, message_delta, or message.
        finish = payload.get("stop_reason")
    if finish is None and isinstance(delta, dict):
        finish = delta.get("stop_reason")
    if finish:
        span.set_attribute(genai.GEN_AI_RESPONSE_FINISH_REASONS, [str(finish)])


def record_genai_wire_request_attrs(span: Span, payload: dict[str, Any]) -> None:
    """Record the request-side gen_ai attributes a client sent, verbatim.

    The wire form is the caller's contract: a default the server fills in for
    an omitted field belongs to the engine span, not here.
    """
    model = payload.get("model")
    if model:
        span.set_attribute(genai.GEN_AI_REQUEST_MODEL, str(model))
    if payload.get("stream") is not None:
        span.set_attribute(genai.GEN_AI_REQUEST_STREAM, bool(payload.get("stream")))
    if isinstance(n := payload.get("n"), int):
        span.set_attribute(genai.GEN_AI_REQUEST_CHOICE_COUNT, n)
    if payload.get("stop_sequences") or payload.get("stop"):
        stop = payload.get("stop_sequences") or payload.get("stop")
        if isinstance(stop, str):
            stop = [stop]
        if isinstance(stop, list):
            span.set_attribute(genai.GEN_AI_REQUEST_STOP_SEQUENCES, list(stop))
    reasoning = payload.get("reasoning")
    if isinstance(reasoning, dict) and reasoning.get("effort"):
        span.set_attribute(GEN_AI_REQUEST_REASONING_LEVEL, str(reasoning["effort"]))
    if payload.get("previous_response_id"):
        span.set_attribute(
            GEN_AI_REQUEST_PREVIOUS_RESPONSE_ID, str(payload["previous_response_id"])
        )
    sampling = {
        genai.GEN_AI_REQUEST_MAX_TOKENS: payload.get(
            "max_tokens", payload.get("max_completion_tokens")
        )
        or payload.get("max_output_tokens"),
        genai.GEN_AI_REQUEST_TEMPERATURE: payload.get("temperature"),
        genai.GEN_AI_REQUEST_TOP_P: payload.get("top_p"),
        genai.GEN_AI_REQUEST_TOP_K: payload.get("top_k"),
        genai.GEN_AI_REQUEST_FREQUENCY_PENALTY: payload.get("frequency_penalty"),
        genai.GEN_AI_REQUEST_PRESENCE_PENALTY: payload.get("presence_penalty"),
        genai.GEN_AI_REQUEST_SEED: payload.get("seed"),
    }
    for key, value in sampling.items():
        if value is not None:
            span.set_attribute(key, value)
    record_genai_content(
        span,
        input_messages=_wire_input_messages(payload),
        tool_definitions=payload.get("tools"),
    )


def _wire_input_messages(payload: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Input messages of a wire request, in the gen_ai message shape."""
    for key in ("messages", "input"):
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    if isinstance(prompt, list):
        return [{"role": "user", "content": str(item)} for item in prompt]
    documents = payload.get("documents")
    if isinstance(documents, list):
        return [
            {"role": "user", "content": str(doc)}
            for doc in documents
            if isinstance(doc, (str, dict))
        ]
    return None


def record_genai_sse_attrs(span: Span, text: str) -> None:
    """Record usage/id/finish from the ``data:`` frames of an SSE body."""
    for line in text.split("\n"):
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            payload = json.loads(data)
        except ValueError:
            continue
        if isinstance(payload, dict):
            record_genai_usage_payload(span, payload)
            response = payload.get("response")
            if isinstance(response, dict):
                record_genai_usage_payload(span, response)
            message = payload.get("message")
            if isinstance(message, dict):
                record_genai_usage_payload(span, message)


def _messages_to_anyvalue(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Serialize plain ``{"role","content"}`` dicts to the AnyValue part shape."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            parts = [{"type": "text", "content": content}]
        elif isinstance(content, list):
            parts = content
        else:
            parts = [{"type": "text", "content": str(content)}]
        out.append({"role": msg.get("role", "user"), "parts": parts})
    return out


def record_genai_content(
    span: Span,
    *,
    input_messages: list[dict[str, Any]] | None = None,
    output_messages: list[dict[str, Any]] | None = None,
    system_instructions: str | None = None,
    tool_definitions: list[dict[str, Any]] | None = None,
) -> None:
    """Write message content attributes; a no-op unless capture_content is on."""
    from .settings import get_settings

    if not get_settings().otel.capture_content:
        return
    if input_messages:
        span.set_attribute(
            genai.GEN_AI_INPUT_MESSAGES, _messages_to_anyvalue(input_messages)
        )
    if output_messages:
        span.set_attribute(
            genai.GEN_AI_OUTPUT_MESSAGES, _messages_to_anyvalue(output_messages)
        )
    if system_instructions:
        span.set_attribute("gen_ai.system_instructions", system_instructions)
    if tool_definitions:
        span.set_attribute("gen_ai.tool.definitions", tool_definitions)


_ENGINE_SPAN: ContextVar[Span | None] = ContextVar("omlx_engine_span", default=None)


def _input_messages(values: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Input carrier of an engine call: chat messages, prompt text, embed texts."""
    messages = values.get("messages")
    if isinstance(messages, list):
        return messages
    texts = values.get("texts")
    if isinstance(texts, list):
        return [
            {"role": "user", "content": text}
            for text in texts
            if isinstance(text, str)
        ]
    prompt = values.get("prompt")
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    return None


def _record_engine_output(span: Span, output: Any, ttft_s: float | None) -> None:
    """Record usage, finish reason and content from an engine call result.

    Accepts a GenerationOutput, an EmbeddingOutput/RerankOutput (a single
    token total), or the dict a streaming STT call yields. A result that
    carries no token fields at all (a TTS wav, a decision answer set) gets
    no usage attributes, not a row of zeros.
    """
    if isinstance(output, dict):
        if "prompt_tokens" not in output and "generation_tokens" not in output:
            return
        prompt = output.get("prompt_tokens")
        generation = output.get("generation_tokens")
        input_tokens = int(prompt) if prompt is not None else None
        output_tokens = int(generation) if generation is not None else None
        text = output.get("text")
        finish_reason = None
        cached_tokens = 0
    else:
        prompt = getattr(output, "prompt_tokens", None)
        input_tokens = int(prompt) if prompt is not None else None
        completion = getattr(output, "completion_tokens", None)
        if completion is None:
            # Embed/rerank shape: a single token total, no split.
            total = getattr(output, "total_tokens", None)
            if total:
                record_genai_usage_attrs(span, input_tokens=int(total), output_tokens=0)
            return
        output_tokens = int(completion)
        text = getattr(output, "text", None)
        finish_reason = getattr(output, "finish_reason", None)
        cached = getattr(output, "cached_tokens", None)
        cached_tokens = int(cached) if cached is not None else 0
    record_genai_usage_attrs(
        span,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
        finish_reasons=[finish_reason] if finish_reason else (),
        ttft_s=ttft_s,
    )
    if text:
        record_genai_content(
            span, output_messages=[{"role": "assistant", "content": text}]
        )


def genai_engine_span(
    operation: str,
    *,
    stream: bool = False,
    provider: str = "omlx",
    token_modality: str | None = None,
) -> Callable:
    """Decorate an engine inference method with a gen_ai INTERNAL span.

    One span per model call. Request attributes (effective sampling, tools,
    stream flag) are taken from the call arguments; usage, finish reason and
    TTFT from the final GenerationOutput, the embed/rerank token total, or
    the last chunk of a streaming transcription. The span is current while the
    method runs, so EngineCore.add_request captures it as the deferred parent
    of the scheduler phase spans.

    A decorated call nested inside another decorated call (chat -> generate,
    diffusion generate -> stream_generate) runs uninstrumented: the outer
    span already brackets the model call.
    """

    def decorate(func: Callable) -> Callable:
        signature = inspect.signature(func)

        def open_span(self: Any, args: tuple, kwargs: dict) -> Span | None:
            if not otel_enabled() or _ENGINE_SPAN.get() is not None:
                return None
            bound = signature.bind(self, *args, **kwargs)
            values = dict(bound.arguments)
            values.update(values.pop("kwargs", {}))
            model = getattr(self, "model_id", None) or getattr(self, "model_name", "") or ""
            span = get_tracer().start_span(
                f"{operation} {model}",
                kind=SpanKind.INTERNAL,
                attributes={
                    genai.GEN_AI_OPERATION_NAME: operation,
                    genai.GEN_AI_PROVIDER_NAME: provider,
                    genai.GEN_AI_REQUEST_MODEL: model,
                    genai.GEN_AI_REQUEST_STREAM: stream,
                },
            )
            record_genai_request_attrs(
                span,
                operation=operation,
                provider=provider,
                request_model=model,
                stream=stream,
                token_modality=token_modality,
                sampling=build_sampling_params(
                    max_tokens=values.get("max_tokens"),
                    temperature=values.get("temperature"),
                    top_p=values.get("top_p"),
                    top_k=values.get("top_k"),
                    frequency_penalty=values.get("frequency_penalty"),
                    presence_penalty=values.get("presence_penalty"),
                    seed=values.get("seed"),
                    stop=values.get("stop") or values.get("stop_sequences"),
                ),
                request_id=values.get("_request_id") or values.get("request_id"),
            )
            record_genai_content(
                span,
                input_messages=_input_messages(values),
                tool_definitions=values.get("tools"),
            )
            return span

        if inspect.isasyncgenfunction(func):

            @functools.wraps(func)
            async def async_gen_wrapper(self: Any, *args: Any, **kwargs: Any):
                span = open_span(self, args, kwargs)
                # Close the body generator on early exit; an ``async for``
                # broken by GeneratorExit leaves it to GC otherwise.
                async with aclosing(func(self, *args, **kwargs)) as body:
                    if span is None:
                        async for item in body:
                            yield item
                        return
                    # An async generator resumes in the consumer's context and
                    # is finalized in the closing caller's, so a context token
                    # attached in one resumption cannot be detached in another;
                    # the span is made current only while the body runs.
                    start = time.perf_counter()
                    last: Any = None
                    ttft_s: float | None = None
                    ctx = set_span_in_context(span)
                    token = _ENGINE_SPAN.set(span)
                    ctx_token = context_api.attach(ctx)
                    try:
                        it = body.__aiter__()
                        while True:
                            try:
                                item = await it.__anext__()
                            except StopAsyncIteration:
                                break
                            if ttft_s is None:
                                ttft_s = time.perf_counter() - start
                            last = item
                            context_api.detach(ctx_token)
                            _ENGINE_SPAN.reset(token)
                            try:
                                yield item
                            finally:
                                token = _ENGINE_SPAN.set(span)
                                ctx_token = context_api.attach(ctx)
                    except (GeneratorExit, asyncio.CancelledError):
                        # The consumer closed the stream or its task was
                        # cancelled: the turn is cut; control flow records no
                        # exception event.
                        span.set_status(Status(StatusCode.ERROR))
                        raise
                    except BaseException as exc:
                        span.record_exception(exc)
                        span.set_status(Status(StatusCode.ERROR, str(exc)))
                        raise
                    finally:
                        context_api.detach(ctx_token)
                        _ENGINE_SPAN.reset(token)
                        first_token_at = getattr(last, "first_token_at", None)
                        if first_token_at is not None:
                            ttft_s = max(0.0, first_token_at - start)
                        if last is not None:
                            _record_engine_output(span, last, ttft_s)
                        span.end()

            return async_gen_wrapper

        @functools.wraps(func)
        async def async_wrapper(self: Any, *args: Any, **kwargs: Any):
            span = open_span(self, args, kwargs)
            if span is None:
                return await func(self, *args, **kwargs)
            token = _ENGINE_SPAN.set(span)
            ctx_token = context_api.attach(set_span_in_context(span))
            start = time.perf_counter()
            try:
                result = await func(self, *args, **kwargs)
            except asyncio.CancelledError:
                span.set_status(Status(StatusCode.ERROR))
                raise
            except BaseException as exc:
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise
            finally:
                context_api.detach(ctx_token)
                _ENGINE_SPAN.reset(token)
            first_token_at = getattr(result, "first_token_at", None)
            ttft_s = max(0.0, first_token_at - start) if first_token_at else None
            _record_engine_output(span, result, ttft_s)
            span.end()
            return result

        return async_wrapper

    return decorate



def emit_phase_spans(
    ctx: Any,
    anchor_wall_ns: int,
    a_mono: float,
    *,
    model: str,
    prefill_started: float | None,
    gen_started: float | None,
    finished: float | None,
    cached_tokens: int = 0,
    output_tokens: int = 0,
) -> None:
    """Emit queued/prefill/decode child spans from explicit monotonic phase stamps.

    Shared by the in-process scheduler and the external Splash engine, which
    observe the same phases but keep them on different objects. Each span is
    omitted when either endpoint is None, so a missing phase costs nothing.
    """
    if ctx is None or not anchor_wall_ns:
        return

    tracer = get_tracer()

    if prefill_started is not None:
        span = tracer.start_span(
            "llm.queued",
            context=ctx,
            kind=SpanKind.INTERNAL,
            start_time=mono_to_wall_ns(anchor_wall_ns, a_mono, a_mono),
            attributes={genai.GEN_AI_REQUEST_MODEL: model},
        )
        span.end(end_time=mono_to_wall_ns(anchor_wall_ns, a_mono, prefill_started))

    if prefill_started is not None and gen_started is not None:
        span = tracer.start_span(
            "llm.prefill",
            context=ctx,
            kind=SpanKind.INTERNAL,
            start_time=mono_to_wall_ns(anchor_wall_ns, a_mono, prefill_started),
            attributes={genai.GEN_AI_REQUEST_MODEL: model},
        )
        if cached_tokens:
            span.set_attribute("omlx.cached_tokens", cached_tokens)
        span.end(end_time=mono_to_wall_ns(anchor_wall_ns, a_mono, gen_started))

    if gen_started is not None and finished is not None:
        span = tracer.start_span(
            "llm.decode",
            context=ctx,
            kind=SpanKind.INTERNAL,
            start_time=mono_to_wall_ns(anchor_wall_ns, a_mono, gen_started),
            attributes={genai.GEN_AI_REQUEST_MODEL: model},
        )
        span.set_attribute("omlx.output_tokens", output_tokens)
        decode_s = finished - gen_started
        if decode_s > 0:
            span.set_attribute("omlx.tokens_per_second", round(output_tokens / decode_s, 2))
        span.end(end_time=mono_to_wall_ns(anchor_wall_ns, a_mono, finished))


def emit_scheduler_spans(request: Request, model: str) -> None:
    """Materialize queued/prefill/decode child spans from Request timestamps.

    The scheduler runs on the MLX executor thread, so these phases cannot be
    wrapped live. They are emitted once at completion as children of the
    context captured at admission, via explicit start/end times converted from
    the Request's monotonic stamps into the wall-clock domain.
    """
    ctx = request.otel_context
    if ctx is None or not request.arrival_wall_ns:
        return

    anchor = request.arrival_wall_ns
    a_mono = request.arrival_time

    emit_phase_spans(
        ctx,
        anchor,
        a_mono,
        model=model,
        prefill_started=request.prefill_started_at,
        gen_started=request.generation_started_at,
        finished=request.finished_at,
        cached_tokens=request.cached_tokens,
        output_tokens=request.num_output_tokens,
    )
