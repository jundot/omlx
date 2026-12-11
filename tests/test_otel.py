"""Tests for the OpenTelemetry layer in omlx/otel.py."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from opentelemetry import trace
from opentelemetry.context import get_current
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from omlx import settings as settings_mod
from omlx.engine.base import GenerationOutput
from omlx.request import Request, SamplingParams
from omlx.otel import (
    _build_span_exporter,  # noqa: PLC2701
    build_sampling_params,
    emit_phase_spans,
    emit_scheduler_spans,
    init_otel,
    mono_to_wall_ns,
    record_genai_content,
    record_genai_request_attrs,
    record_genai_usage_attrs,
    otel_enabled,
)


@pytest.fixture
def exporter():
    """Isolated SDK provider + in-memory exporter for the duration of a test."""
    global_exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(global_exporter))
    previous = trace._TRACER_PROVIDER  # noqa: SLF001
    trace._TRACER_PROVIDER = provider  # noqa: SLF001
    try:
        yield global_exporter
    finally:
        provider.shutdown()
        trace._TRACER_PROVIDER = previous  # noqa: SLF001


@pytest.fixture
def otel_on():
    """Force the settings singleton on, restoring it after the test."""
    saved = settings_mod._global_settings  # noqa: SLF001
    settings = settings_mod.GlobalSettings()
    settings.otel.enabled = True
    settings.otel.capture_content = True
    settings_mod._global_settings = settings  # noqa: SLF001
    try:
        yield settings
    finally:
        settings_mod._global_settings = saved  # noqa: SLF001


def test_otel_enabled_is_false_before_settings_exist():
    saved = settings_mod._global_settings  # noqa: SLF001
    settings_mod._global_settings = None  # noqa: SLF001
    try:
        assert otel_enabled() is False
    finally:
        settings_mod._global_settings = saved  # noqa: SLF001


def test_mono_to_wall_ns_shifts_monotonic_into_wall_clock():
    # 0.5s after the anchor, in the time_ns domain.
    result = mono_to_wall_ns(anchor_wall_ns=1_000_000_000, anchor_mono=10.0, mono=10.5)
    assert result == 1_500_000_000


def test_record_request_attrs_default_sampling_is_omitted(exporter):
    span = trace.get_tracer("t").start_span("chat")
    # Defaults: temperature 0.7, top_p 0.9, max_tokens 256 -> none recorded.
    record_genai_request_attrs(
        span,
        operation="chat",
        provider="openai",
        request_model="glm-4",
        response_model="glm-4-resolved",
        sampling=build_sampling_params(),
    )
    span.end()
    attrs = exporter.get_finished_spans()[0].attributes
    assert attrs["gen_ai.operation.name"] == "chat"
    assert attrs["gen_ai.provider.name"] == "openai"
    assert attrs["gen_ai.request.model"] == "glm-4"
    assert attrs["gen_ai.response.model"] == "glm-4-resolved"
    # Defaults must not leak into the span.
    assert "gen_ai.request.temperature" not in attrs
    assert "gen_ai.request.max_tokens" not in attrs


def test_record_request_attrs_nondefault_sampling_is_written(exporter):
    span = trace.get_tracer("t").start_span("chat")
    record_genai_request_attrs(
        span,
        operation="chat",
        provider="anthropic",
        request_model="claude-x",
        sampling=build_sampling_params(temperature=0.2, max_tokens=1024, seed=7),
    )
    span.end()
    attrs = exporter.get_finished_spans()[0].attributes
    assert attrs["gen_ai.request.temperature"] == 0.2
    assert attrs["gen_ai.request.max_tokens"] == 1024
    assert attrs["gen_ai.request.seed"] == 7


def test_record_usage_attrs_exact_values(exporter):
    span = trace.get_tracer("t").start_span("chat")
    record_genai_usage_attrs(
        span,
        input_tokens=120,
        output_tokens=45,
        cached_tokens=30,
        reasoning_tokens=10,
        finish_reasons=["stop"],
    )
    span.end()
    attrs = exporter.get_finished_spans()[0].attributes
    assert attrs["gen_ai.usage.input_tokens"] == 120
    assert attrs["gen_ai.usage.output_tokens"] == 45
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 30
    assert attrs["omlx.usage.input_tokens_uncached"] == 90
    assert attrs["gen_ai.usage.reasoning.output_tokens"] == 10
    assert attrs["gen_ai.response.finish_reasons"] == ("stop",)


def test_usage_absent_not_zero_on_unreported_counts(exporter):
    """Missing usage stays absent; a reported 0 stays 0."""
    span = trace.get_tracer("t").start_span("chat")
    record_genai_usage_attrs(span, output_tokens=5)
    span.end()
    attrs = exporter.get_finished_spans()[0].attributes
    assert "gen_ai.usage.input_tokens" not in attrs
    assert attrs["gen_ai.usage.output_tokens"] == 5

    span2 = trace.get_tracer("t").start_span("chat2")
    record_genai_usage_attrs(span2, input_tokens=0, output_tokens=0)
    span2.end()
    attrs = exporter.get_finished_spans()[1].attributes
    assert attrs["gen_ai.usage.input_tokens"] == 0
    assert attrs["gen_ai.usage.output_tokens"] == 0


def test_usage_payload_fresh_input_tokens_no_double_count(exporter):
    """cache_read is a subset of input_tokens; the fresh portion is explicit."""
    from omlx.otel import record_genai_usage_payload

    span = trace.get_tracer("t").start_span("server")
    record_genai_usage_payload(
        span, {"usage": {"prompt_tokens": 1200, "completion_tokens": 250,
                         "prompt_tokens_details": {"cached_tokens": 400}}}
    )
    span.end()
    attrs = exporter.get_finished_spans()[0].attributes
    assert attrs["gen_ai.usage.input_tokens"] == 1200
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 400
    assert attrs["omlx.usage.input_tokens_uncached"] == 800


def test_record_content_gated_by_capture_setting(exporter):
    from omlx.settings import GlobalSettings

    # Off: content is not recorded.
    saved = settings_mod._global_settings  # noqa: SLF001
    off = GlobalSettings()
    off.otel.capture_content = False
    settings_mod._global_settings = off  # noqa: SLF001
    span = trace.get_tracer("t").start_span("chat")
    record_genai_content(span, input_messages=[{"role": "user", "content": "hi"}])
    span.end()
    assert "gen_ai.input.messages" not in exporter.get_finished_spans()[0].attributes

    # On: content is recorded as an AnyValue part list.
    on = GlobalSettings()
    on.otel.capture_content = True
    settings_mod._global_settings = on  # noqa: SLF001
    span2 = trace.get_tracer("t").start_span("chat")
    record_genai_content(span2, input_messages=[{"role": "user", "content": "hi"}])
    span2.end()
    msgs = exporter.get_finished_spans()[1].attributes["gen_ai.input.messages"]
    assert msgs[0]["role"] == "user"
    assert msgs[0]["parts"][0] == {"type": "text", "content": "hi"}
    settings_mod._global_settings = saved  # noqa: SLF001


def test_emit_scheduler_spans_children_and_durations(exporter):
    tracer = trace.get_tracer("t")
    request = Request(request_id="r1", prompt="hello", sampling_params=SamplingParams())
    request.output_token_ids = [1, 2, 3, 4, 5]
    request.cached_tokens = 2
    request.arrival_wall_ns = 1_000_000_000

    with tracer.start_as_current_span("chat glm") as parent:
        request.otel_context = get_current()
        request.arrival_time = 0.0
        request.prefill_started_at = 0.5
        request.generation_started_at = 1.5
        request.finished_at = 3.5
    parent_span_id = parent.context.span_id

    emit_scheduler_spans(request, "glm-4")

    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert set(spans) == {"chat glm", "llm.queued", "llm.prefill", "llm.decode"}
    for phase in ("llm.queued", "llm.prefill", "llm.decode"):
        assert spans[phase].parent.span_id == parent_span_id
        assert spans[phase].attributes["gen_ai.request.model"] == "glm-4"

    # queued: [arrival, prefill_started] = 0.5s
    queued = spans["llm.queued"]
    assert (queued.end_time - queued.start_time) == 500_000_000
    # prefill: [prefill_started, gen_started] = 1.0s, records cached_tokens
    prefill = spans["llm.prefill"]
    assert (prefill.end_time - prefill.start_time) == 1_000_000_000
    assert prefill.attributes["omlx.cached_tokens"] == 2
    # decode: [gen_started, finished] = 2.0s, 5 tokens -> 2.5 tok/s
    decode = spans["llm.decode"]
    assert (decode.end_time - decode.start_time) == 2_000_000_000
    assert decode.attributes["omlx.output_tokens"] == 5
    assert decode.attributes["omlx.tokens_per_second"] == 2.5

def test_emit_phase_spans_emits_queue_from_prefill_start(exporter):
    tracer = trace.get_tracer("t")
    with tracer.start_as_current_span("chat inkling") as parent:
        ctx = get_current()
    parent_span_id = parent.context.span_id

    # Splash shape: the prefill start is derived from Splash's reported prefill
    # time, so the queue span covers stream-open to that point.
    emit_phase_spans(
        ctx,
        1_000_000_000,
        0.0,
        model="inkling",
        prefill_started=0.5,
        gen_started=1.0,
        finished=3.0,
        cached_tokens=4,
        output_tokens=6,
    )
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert set(spans) == {"chat inkling", "llm.queued", "llm.prefill", "llm.decode"}
    for phase in ("llm.queued", "llm.prefill", "llm.decode"):
        assert spans[phase].parent.span_id == parent_span_id
        assert spans[phase].attributes["gen_ai.request.model"] == "inkling"
    assert (spans["llm.queued"].end_time - spans["llm.queued"].start_time) == 500_000_000
    assert (spans["llm.prefill"].end_time - spans["llm.prefill"].start_time) == 500_000_000
    assert spans["llm.prefill"].attributes["omlx.cached_tokens"] == 4
    assert (spans["llm.decode"].end_time - spans["llm.decode"].start_time) == 2_000_000_000
    assert spans["llm.decode"].attributes["omlx.output_tokens"] == 6

    # A missing gen_started drops the prefill and decode spans; the queue span
    # stands, and a prefill start at the anchor is a zero-length queue span.
    exporter.clear()
    with tracer.start_as_current_span("chat inkling 2"):
        ctx2 = get_current()
    emit_phase_spans(ctx2, 1_000_000_000, 0.0, model="inkling", prefill_started=0.0, gen_started=None, finished=3.0)
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert set(spans) == {"chat inkling 2", "llm.queued"}
    assert spans["llm.queued"].start_time == spans["llm.queued"].end_time



def test_init_otel_replaces_the_registered_provider():
    class _S:
        exporter_otlp_endpoint = ""  # console exporter, no network
        exporter_otlp_protocol = "http/protobuf"
        sample_ratio = 1.0
        endpoint_headers = ""

    previous = trace._TRACER_PROVIDER  # noqa: SLF001
    first = TracerProvider()
    trace._TRACER_PROVIDER = first  # noqa: SLF001
    try:
        init_otel(_S())
        second = trace.get_tracer_provider()
        assert second is not first
        second.shutdown()

        # set_tracer_provider() is a one-shot latch, so a re-init must replace
        # the global by other means; otherwise every span keeps going to the
        # shut-down provider and is dropped.
        with patch(
            "opentelemetry.sdk.trace.export.ConsoleSpanExporter.export"
        ) as export:
            init_otel(_S(), use_simple_processor=True)
            third = trace.get_tracer_provider()
            assert third is not second
            third.get_tracer("t").start_span("after-re-init").end()
        assert export.called
        third.shutdown()
    finally:
        trace._TRACER_PROVIDER = previous  # noqa: SLF001


def test_http_exporter_appends_the_traces_path_to_the_base_url():
    exporter = _build_span_exporter("http://collector:4318/", "http/protobuf", "")
    assert exporter._endpoint == "http://collector:4318/v1/traces"  # noqa: SLF001

    # gRPC targets the receiver endpoint, which carries no signal path.
    exporter = _build_span_exporter("http://collector:4317", "grpc", "")
    assert exporter._endpoint == "collector:4317"  # noqa: SLF001


def _engine_class():
    """A fake engine with decorated chat / generate methods, batched-shaped."""
    from omlx.otel import genai_engine_span

    class _Engine:
        def __init__(self):
            self.calls = []

        @property
        def model_name(self):
            return "fake-model"

        @genai_engine_span("chat")
        async def chat(self, messages, **kwargs):
            self.calls.append("chat")
            result = await self.generate("prompt", **kwargs)
            return result

        @genai_engine_span("text_completion")
        async def generate(self, prompt, max_tokens=256, temperature=0.7, **kwargs):
            self.calls.append("generate")
            return GenerationOutput(
                text="hello",
                prompt_tokens=12,
                completion_tokens=5,
                finish_reason="stop",
                cached_tokens=4,
            )

    return _Engine


@pytest.mark.asyncio
async def test_engine_span_decorated_call_emits_one_span(exporter, otel_on):
    engine = _engine_class()()
    result = await engine.chat([{"role": "user", "content": "hi"}], temperature=0.2)
    assert result.text == "hello"
    # chat delegates to generate; the nested decorated call runs uninstrumented.
    assert engine.calls == ["chat", "generate"]
    spans = exporter.get_finished_spans()
    assert [s.name for s in spans] == ["chat fake-model"]
    attrs = spans[0].attributes
    assert attrs["gen_ai.operation.name"] == "chat"
    assert attrs["gen_ai.request.model"] == "fake-model"
    assert attrs["gen_ai.request.temperature"] == 0.2
    assert attrs["gen_ai.usage.input_tokens"] == 12
    assert attrs["gen_ai.usage.output_tokens"] == 5
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 4
    assert attrs["gen_ai.response.finish_reasons"] == ("stop",)
    # capture_content is on in the fixture.
    msgs = attrs["gen_ai.input.messages"]
    assert msgs[0]["parts"][0] == {"type": "text", "content": "hi"}


@pytest.mark.asyncio
async def test_engine_span_prefers_the_registry_model_id(exporter, otel_on):
    engine = _engine_class()()
    engine.model_id = "inkling 2"
    await engine.chat([{"role": "user", "content": "hi"}])
    spans = exporter.get_finished_spans()
    assert [s.name for s in spans] == ["chat inkling 2"]
    assert spans[0].attributes["gen_ai.request.model"] == "inkling 2"


@pytest.mark.asyncio
async def test_engine_span_disabled_otel_runs_untouched(exporter):
    saved = settings_mod._global_settings  # noqa: SLF001
    settings = settings_mod.GlobalSettings()
    settings.otel.enabled = False
    settings_mod._global_settings = settings  # noqa: SLF001
    try:
        engine = _engine_class()()
        result = await engine.chat([{"role": "user", "content": "hi"}])
        assert result.text == "hello"
        assert engine.calls == ["chat", "generate"]
        assert exporter.get_finished_spans() == ()
    finally:
        settings_mod._global_settings = saved  # noqa: SLF001


@pytest.mark.asyncio
async def test_engine_span_stream_closed_early_ends_span_with_error(
    exporter, otel_on
):
    from contextlib import aclosing

    from omlx.otel import genai_engine_span

    closed = []

    class _Engine:
        @property
        def model_name(self):
            return "fake-model"

        @genai_engine_span("chat", stream=True)
        async def stream_chat(self, messages, **kwargs):
            try:
                for i in range(5):
                    yield GenerationOutput(
                        text="tok", prompt_tokens=3, completion_tokens=i + 1
                    )
            finally:
                closed.append(True)

    engine = _Engine()
    stream = engine.stream_chat([{"role": "user", "content": "hi"}])
    first = await anext(stream)
    assert first.text == "tok"
    async with aclosing(stream):
        pass

    spans = exporter.get_finished_spans()
    assert [s.name for s in spans] == ["chat fake-model"]
    assert closed == [True]
    from opentelemetry.trace import StatusCode

    assert spans[0].status.status_code == StatusCode.ERROR
    attrs = spans[0].attributes
    assert attrs["gen_ai.usage.output_tokens"] == 1
    assert attrs["gen_ai.request.stream"] is True


@pytest.mark.asyncio
async def test_engine_span_abort_without_usage_stays_absent(exporter, otel_on):
    """An aborted stream whose last chunk carries no token fields must not
    report zeros: absent usage != confirmed zero cost."""
    from contextlib import aclosing

    from omlx.otel import genai_engine_span

    class _Chunk:
        # Present-but-null token counts: must stay absent, not be coerced to 0.
        prompt_tokens = None
        completion_tokens = None

        def __init__(self, text):
            self.text = text

    class _Engine:
        @property
        def model_name(self):
            return "fake-model"

        @genai_engine_span("chat", stream=True)
        async def stream_chat(self, messages, **kwargs):
            for _ in range(5):
                yield _Chunk("tok")

    engine = _Engine()
    stream = engine.stream_chat([{"role": "user", "content": "hi"}])
    await anext(stream)
    async with aclosing(stream):
        pass

    attrs = exporter.get_finished_spans()[0].attributes
    assert "gen_ai.usage.input_tokens" not in attrs
    assert "gen_ai.usage.output_tokens" not in attrs



@pytest.mark.asyncio
async def test_engine_span_stream_finalized_in_other_context(exporter, otel_on):
    """Client-abort teardown may run in a copied context (async-gen finalizers,
    anyio cancellation scopes); context tokens must not cross that boundary."""
    import asyncio
    import contextvars

    from opentelemetry.trace import StatusCode

    from omlx.otel import genai_engine_span

    class _Engine:
        @property
        def model_name(self):
            return "fake-model"

        @genai_engine_span("chat", stream=True)
        async def stream_chat(self, messages, **kwargs):
            for i in range(5):
                yield GenerationOutput(
                    text="tok", prompt_tokens=3, completion_tokens=i + 1
                )

    engine = _Engine()
    stream = engine.stream_chat([{"role": "user", "content": "hi"}])
    await anext(stream)
    ctx = contextvars.copy_context()
    await asyncio.get_running_loop().create_task(stream.aclose(), context=ctx)

    spans = exporter.get_finished_spans()
    assert [s.name for s in spans] == ["chat fake-model"]
    assert spans[0].status.status_code == StatusCode.ERROR


@pytest.mark.asyncio
async def test_engine_span_stream_cancellation_records_no_exception(
    exporter, otel_on
):
    """A cancelled consuming task cuts the turn: the span ends with error
    status, and CancelledError must not be recorded as an exception event."""
    import asyncio

    from opentelemetry.trace import StatusCode

    from omlx.otel import genai_engine_span

    class _Engine:
        @property
        def model_name(self):
            return "fake-model"

        @genai_engine_span("chat", stream=True)
        async def stream_chat(self, messages, **kwargs):
            for i in range(50):
                yield GenerationOutput(
                    text="tok", prompt_tokens=3, completion_tokens=i + 1
                )
                await asyncio.sleep(0)

    engine = _Engine()
    started = asyncio.Event()

    async def consume():
        async for _ in engine.stream_chat([{"role": "user", "content": "hi"}]):
            started.set()

    task = asyncio.create_task(consume())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    spans = exporter.get_finished_spans()
    assert [s.name for s in spans] == ["chat fake-model"]
    assert spans[0].status.status_code == StatusCode.ERROR
    assert [e.name for e in spans[0].events] == []


@pytest.mark.asyncio
async def test_engine_span_stream_full_iteration_ends_ok(exporter, otel_on):
    from opentelemetry.trace import StatusCode

    from omlx.otel import genai_engine_span

    class _Engine:
        @property
        def model_name(self):
            return "fake-model"

        @genai_engine_span("chat", stream=True)
        async def stream_chat(self, messages, **kwargs):
            for i in range(3):
                yield GenerationOutput(
                    text="tok",
                    prompt_tokens=3,
                    completion_tokens=i + 1,
                    finish_reason=None if i < 2 else "stop",
                )

    engine = _Engine()
    items = [c async for c in engine.stream_chat([{"role": "user", "content": "hi"}])]
    assert len(items) == 3
    spans = exporter.get_finished_spans()
    assert [s.name for s in spans] == ["chat fake-model"]
    assert spans[0].status.status_code == StatusCode.UNSET
    assert spans[0].attributes["gen_ai.usage.output_tokens"] == 3


def test_record_wire_request_attrs_from_openai_payload(exporter, otel_on):
    from omlx.otel import record_genai_wire_request_attrs

    span = trace.get_tracer("t").start_span("server")
    record_genai_wire_request_attrs(
        span,
        {
            "model": "gpt-thing",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "temperature": 0.3,
            "max_tokens": 99,
            "reasoning": {"effort": "high"},
            "previous_response_id": "resp_42",
        },
    )
    span.end()
    attrs = exporter.get_finished_spans()[0].attributes
    assert attrs["gen_ai.request.model"] == "gpt-thing"
    assert attrs["gen_ai.request.stream"] is True
    assert attrs["gen_ai.request.temperature"] == 0.3
    assert attrs["gen_ai.request.max_tokens"] == 99
    assert attrs["gen_ai.request.reasoning.level"] == "high"
    assert attrs["gen_ai.request.previous_response.id"] == "resp_42"


def test_record_usage_payload_shapes(exporter):
    from omlx.otel import record_genai_usage_payload

    span = trace.get_tracer("t").start_span("server")
    # OpenAI chat non-stream.
    record_genai_usage_payload(
        span,
        {
            "id": "chatcmpl-1",
            "model": "m",
            "choices": [{"finish_reason": "tool_calls"}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 6,
                "completion_tokens_details": {"reasoning_tokens": 4},
                "prompt_tokens_details": {"cached_tokens": 2},
            },
        },
    )
    span.end()
    attrs = exporter.get_finished_spans()[0].attributes
    assert attrs["gen_ai.response.id"] == "chatcmpl-1"
    assert attrs["gen_ai.response.model"] == "m"
    assert attrs["gen_ai.response.finish_reasons"] == ("tool_calls",)
    assert attrs["gen_ai.usage.input_tokens"] == 10
    assert attrs["gen_ai.usage.output_tokens"] == 6
    assert attrs["gen_ai.usage.reasoning.output_tokens"] == 4
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 2

    # Anthropic messages shape.
    span2 = trace.get_tracer("t").start_span("server2")
    record_genai_usage_payload(
        span2,
        {
            "id": "msg_1",
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 7, "output_tokens": 3},
        },
    )
    span2.end()
    attrs = exporter.get_finished_spans()[1].attributes
    assert attrs["gen_ai.usage.input_tokens"] == 7
    assert attrs["gen_ai.usage.output_tokens"] == 3
    assert attrs["gen_ai.response.finish_reasons"] == ("end_turn",)


def test_record_sse_attrs_reads_data_frames(exporter):
    from omlx.otel import record_genai_sse_attrs

    span = trace.get_tracer("t").start_span("server")
    record_genai_sse_attrs(
        span,
        'data: {"choices":[{"delta":{"content":"hi"}}]}\n'
        "\n"
        'data: {"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":2},'
        '"id":"chatcmpl-9"}\n'
        "\n"
        "data: [DONE]\n",
    )
    span.end()
    attrs = exporter.get_finished_spans()[0].attributes
    assert attrs["gen_ai.usage.input_tokens"] == 8
    assert attrs["gen_ai.usage.output_tokens"] == 2
    assert attrs["gen_ai.response.id"] == "chatcmpl-9"


def test_model_load_span_parents_children(exporter, otel_on):
    from omlx.otel import model_load_span

    with model_load_span("inkling 2"):
        trace.get_tracer("omlx").start_span("llm.prefill").end()
    spans = {s.name: s for s in exporter.get_finished_spans()}
    load = spans["model.load inkling 2"]
    assert load.attributes["omlx.model_id"] == "inkling 2"
    # The load span must be current so the engine work it brackets parents to it.
    assert spans["llm.prefill"].parent.span_id == load.context.span_id


def test_model_load_span_is_noop_when_tracing_off(exporter):
    from omlx.otel import model_load_span

    with model_load_span("inkling 2"):
        pass
    assert exporter.get_finished_spans() == ()
