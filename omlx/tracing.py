"""OpenTelemetry tracing for oMLX.

Owner of the TracerProvider lifecycle, the gen_ai.* attribute writers, and the
deferred scheduler-phase span emitter.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.propagate import set_global_textmap
from opentelemetry.baggage.propagation import W3CBaggagePropagator
from opentelemetry.propagators.composite import CompositePropagator
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import (
    TraceContextTextMapPropagator,
)

from opentelemetry.semconv._incubating.attributes import gen_ai_attributes as genai


from ._version import __version__
from .request import Request, SamplingParams

logger = logging.getLogger(__name__)

# gen_ai attributes not yet published as constants in 0.66b2.
GEN_AI_REQUEST_REASONING_LEVEL = "gen_ai.request.reasoning.level"
GEN_AI_REQUEST_PREVIOUS_RESPONSE_ID = "gen_ai.request.previous_response.id"
GEN_AI_TOKEN_MODALITY = "gen_ai.token.modality"
GEN_AI_REALTIME_SESSION_ID = "gen_ai.realtime_session.id"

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


def init_tracing(settings: Any, *, use_simple_processor: bool = False) -> None:
    """Build and register the global TracerProvider for oMLX.

    Idempotent: an already-registered provider is shut down (flushed) first so
    admin-driven restarts do not leak a processor or drop queued spans.
    """
    endpoint = settings.otlp_endpoint.strip()
    resource = Resource.create(
        {
            "service.name": "omlx-server",
            "service.version": __version__,
        }
    )

    exporter = _build_exporter(endpoint, settings.otlp_protocol, settings.otlp_headers)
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
        "Tracing enabled: endpoint=%s protocol=%s sample_ratio=%s",
        endpoint or "console",
        settings.otlp_protocol,
        settings.sample_ratio,
    )


def _build_exporter(endpoint: str, protocol: str, headers: str):
    if not endpoint:
        return ConsoleSpanExporter()
    parsed = _parse_kv(headers)
    if protocol == "grpc":
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter,
        )

        return OTLPSpanExporter(endpoint=endpoint, headers=parsed or None)
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
        OTLPSpanExporter,
    )

    return OTLPSpanExporter(endpoint=endpoint, headers=parsed or None)


def shutdown_tracing() -> None:
    """Flush and shut down the global provider."""
    provider = trace.get_tracer_provider()
    if isinstance(provider, TracerProvider):
        provider.shutdown()


def get_tracer() -> trace.Tracer:
    return trace.get_tracer(_TRACER_NAME, __version__)


def tracing_enabled() -> bool:
    """The live setting; False while settings are not initialized."""
    from .settings import get_settings_if_initialized

    settings = get_settings_if_initialized()
    return settings is not None and settings.tracing.enabled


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
    response_id: str | None = None,
    stream: bool = False,
    sampling: SamplingParams | None = None,
    previous_response_id: str | None = None,
    reasoning_level: str | None = None,
    output_type: str | None = None,
    choice_count: int | None = None,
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
    if response_id:
        span.set_attribute(genai.GEN_AI_RESPONSE_ID, response_id)
    if previous_response_id:
        span.set_attribute(
            GEN_AI_REQUEST_PREVIOUS_RESPONSE_ID, previous_response_id
        )
    if reasoning_level:
        span.set_attribute(GEN_AI_REQUEST_REASONING_LEVEL, reasoning_level)
    if output_type:
        span.set_attribute(genai.GEN_AI_OUTPUT_TYPE, output_type)
    if choice_count is not None:
        span.set_attribute(genai.GEN_AI_REQUEST_CHOICE_COUNT, choice_count)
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
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    reasoning_tokens: int = 0,
    finish_reasons: list[str] | tuple[str, ...] = (),
    ttft_s: float | None = None,
) -> None:
    """Write usage and response attributes."""
    span.set_attribute(genai.GEN_AI_USAGE_INPUT_TOKENS, input_tokens)
    span.set_attribute(genai.GEN_AI_USAGE_OUTPUT_TOKENS, output_tokens)
    if cached_tokens:
        span.set_attribute(genai.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS, cached_tokens)
    if reasoning_tokens:
        span.set_attribute(genai.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS, reasoning_tokens)
    if finish_reasons:
        span.set_attribute(genai.GEN_AI_RESPONSE_FINISH_REASONS, list(finish_reasons))
    if ttft_s is not None:
        span.set_attribute(genai.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK, ttft_s)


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

    if not get_settings().tracing.capture_content:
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


@contextmanager
def genai_inference_span(
    tracer: trace.Tracer,
    operation: str,
    model: str,
    *,
    provider: str,
    stream: bool = False,
) -> Iterator[Span]:
    """Yield an INTERNAL inference span named ``{operation} {model}``.

    Attaches the span to the current context so a Request created while it is
    active (via EngineCore.add_request) inherits it as its deferred parent.
    """
    with tracer.start_as_current_span(
        f"{operation} {model}",
        kind=SpanKind.INTERNAL,
        attributes={
            genai.GEN_AI_OPERATION_NAME: operation,
            genai.GEN_AI_PROVIDER_NAME: provider,
            genai.GEN_AI_REQUEST_MODEL: model,
            genai.GEN_AI_REQUEST_STREAM: stream,
        },
    ) as span:
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise
        except BaseException:
            # Client disconnect / abort (asyncio.CancelledError).
            span.set_status(Status(StatusCode.ERROR))
            raise

def emit_phase_spans(
    ctx: Any,
    anchor_wall_ns: int,
    a_mono: float,
    *,
    prefill_started: float | None,
    gen_started: float | None,
    finished: float | None,
    cached_tokens: int = 0,
    output_tokens: int = 0,
) -> None:
    """Emit prefill/decode child spans from explicit monotonic phase stamps.

    Shared by the in-process scheduler and the external Splash engine, which
    observe the same phases but keep them on different objects. Each span is
    omitted when either endpoint is None, so a missing phase costs nothing.
    """
    if ctx is None or not anchor_wall_ns:
        return

    tracer = get_tracer()

    if prefill_started is not None and gen_started is not None:
        span = tracer.start_span(
            "llm.prefill",
            context=ctx,
            kind=SpanKind.INTERNAL,
            start_time=mono_to_wall_ns(anchor_wall_ns, a_mono, prefill_started),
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
        )
        span.set_attribute("omlx.output_tokens", output_tokens)
        decode_s = finished - gen_started
        if decode_s > 0:
            span.set_attribute("omlx.tokens_per_second", round(output_tokens / decode_s, 2))
        span.end(end_time=mono_to_wall_ns(anchor_wall_ns, a_mono, finished))


def emit_scheduler_spans(request: Request) -> None:
    """Materialize queued/prefill/decode child spans from Request timestamps.

    The scheduler runs on the MLX executor thread, so these phases cannot be
    wrapped live. They are emitted once at completion as children of the
    context captured at admission, via explicit start/end times converted from
    the Request's monotonic stamps into the wall-clock domain.
    """
    ctx = request.otel_context
    if ctx is None or not request.arrival_wall_ns:
        return

    tracer = get_tracer()
    anchor = request.arrival_wall_ns
    a_mono = request.arrival_time

    prefill_started = request.prefill_started_at
    gen_started = request.generation_started_at
    finished = request.finished_at

    if prefill_started is not None:
        span = tracer.start_span(
            "llm.queued",
            context=ctx,
            kind=SpanKind.INTERNAL,
            start_time=mono_to_wall_ns(anchor, a_mono, a_mono),
        )
        span.end(end_time=mono_to_wall_ns(anchor, a_mono, prefill_started))

    emit_phase_spans(
        ctx,
        anchor,
        a_mono,
        prefill_started=prefill_started,
        gen_started=gen_started,
        finished=finished,
        cached_tokens=request.cached_tokens,
        output_tokens=request.num_output_tokens,
    )
