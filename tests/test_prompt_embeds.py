import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import mlx.core as mx
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from mlx_lm.models import llama
from mlx_lm.models.cache import make_prompt_cache
from pydantic import ValidationError

from omlx.api.openai_models import ChatCompletionRequest, PromptEmbeds
from omlx.api.prompt_embeds import decode_prompt_embeds
from omlx.engine.batched import BatchedEngine
from omlx.exceptions import InvalidRequestError
from omlx.prompt_embeds import prompt_embedding_argument
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig


def _encoded(values: np.ndarray) -> str:
    return base64.b64encode(values.tobytes()).decode("ascii")


def _payload(*, dtype="float32", shape=(2, 4), values=None):
    if values is None:
        values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    return PromptEmbeds(dtype=dtype, shape=shape, data=_encoded(values))


def test_prompt_embeds_is_optional_and_absent_dump_is_unchanged():
    request = ChatCompletionRequest(
        model="test", messages=[{"role": "user", "content": "hi"}]
    )

    assert request.prompt_embeds is None
    assert "prompt_embeds" not in request.model_dump(exclude_none=True)


def test_prompt_embeds_rejects_unknown_dtype():
    with pytest.raises(ValidationError):
        _payload(dtype="float64")


@pytest.mark.parametrize("shape", [(0, 4), (2, 0), (2,), (1, 2, 3)])
def test_prompt_embeds_rejects_invalid_shape(shape):
    with pytest.raises(ValidationError):
        _payload(shape=shape)


def test_decode_prompt_embeds_validates_hidden_size():
    with pytest.raises(InvalidRequestError, match=r"expected.*\[k, 8\]"):
        decode_prompt_embeds(_payload(), hidden_size=8, max_prefix_tokens=4096)


def test_decode_prompt_embeds_validates_prefix_limit():
    payload = _payload(shape=(3, 4))
    with pytest.raises(InvalidRequestError, match="at most 2"):
        decode_prompt_embeds(payload, hidden_size=4, max_prefix_tokens=2)


def test_decode_prompt_embeds_rejects_bad_base64():
    payload = PromptEmbeds(dtype="float16", shape=(1, 4), data="not-base64!")
    with pytest.raises(InvalidRequestError, match="base64"):
        decode_prompt_embeds(payload, hidden_size=4, max_prefix_tokens=4096)


def test_decode_prompt_embeds_rejects_wrong_byte_count():
    payload = PromptEmbeds(
        dtype="float32", shape=(2, 4), data=base64.b64encode(b"short").decode()
    )
    with pytest.raises(InvalidRequestError, match="expected 32 bytes"):
        decode_prompt_embeds(payload, hidden_size=4, max_prefix_tokens=4096)


@pytest.mark.parametrize(
    "dtype,np_dtype,mx_dtype",
    [
        ("float16", np.float16, mx.float16),
        ("float32", np.float32, mx.float32),
    ],
)
def test_decode_prompt_embeds_preserves_shape_and_dtype(dtype, np_dtype, mx_dtype):
    values = np.arange(8, dtype=np_dtype).reshape(2, 4)
    decoded = decode_prompt_embeds(
        _payload(dtype=dtype, values=values),
        hidden_size=4,
        max_prefix_tokens=4096,
    )

    assert decoded.shape == (2, 4)
    assert decoded.dtype == mx_dtype
    np.testing.assert_array_equal(np.array(decoded), values)


def test_decode_prompt_embeds_supports_bfloat16_bits():
    values = mx.array([[1.0, -2.0, 3.5, 0.25]], dtype=mx.bfloat16)
    raw = np.array(values.view(mx.uint16)).tobytes()
    payload = PromptEmbeds(
        dtype="bfloat16", shape=(1, 4), data=base64.b64encode(raw).decode()
    )

    decoded = decode_prompt_embeds(payload, hidden_size=4, max_prefix_tokens=4096)

    assert decoded.dtype == mx.bfloat16
    assert mx.array_equal(decoded, values).item()


def _tiny_llama():
    model = llama.Model(
        llama.ModelArgs(
            model_type="llama",
            hidden_size=16,
            num_hidden_layers=1,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=32,
        )
    )
    mx.eval(model.parameters())
    return model


def _scheduler(model):
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    scheduler = Scheduler(
        model=model,
        tokenizer=tokenizer,
        config=SchedulerConfig(prefill_step_size=32, paged_cache_block_size=0),
    )
    scheduler._memory_limit_bytes = 0
    return scheduler


def test_prompt_embeds_prefill_matches_token_prefill_logits(monkeypatch):
    mx.random.seed(123)
    model = _tiny_llama()
    scheduler = _scheduler(model)
    monkeypatch.setattr(scheduler, "_supports_skip_lm_head", lambda: False)
    monkeypatch.setattr(scheduler, "_record_chunk_transient", MagicMock())
    monkeypatch.setattr(scheduler, "_maybe_record_fixed_state_bytes", MagicMock())
    monkeypatch.setattr(scheduler, "_check_post_prefill_memory", MagicMock())

    token_ids = [3, 4, 5, 6]
    normal = Request("normal", token_ids, SamplingParams(max_tokens=1))
    normal.prompt_token_ids = token_ids
    normal.num_prompt_tokens = len(token_ids)
    normal.remaining_tokens = token_ids
    scheduler.request_id_to_uid[normal.request_id] = 100
    normal_cache, normal_last = scheduler._do_external_prefill(
        normal, token_ids, make_prompt_cache(model)
    )
    normal_logits = model(mx.array([normal_last]), cache=normal_cache)

    prefix_ids = token_ids[:2]
    suffix_ids = token_ids[2:]
    prefix = model.model.embed_tokens(mx.array([prefix_ids]))[0]
    embedded = Request(
        "embedded",
        suffix_ids,
        SamplingParams(max_tokens=1),
        prompt_embeds=prefix,
    )
    scheduler.add_request(embedded)
    scheduler.request_id_to_uid[embedded.request_id] = 101
    prompt_cache, last = scheduler._do_external_prefill(
        embedded,
        embedded.prompt_token_ids,
        make_prompt_cache(model),
        prompt_embeds=scheduler._build_prompt_prefill_embeds(embedded),
    )
    embedded_logits = model(mx.array([last]), cache=prompt_cache)

    mx.eval(normal_logits, embedded_logits)
    normal_token = mx.argmax(normal_logits[:, -1], axis=-1)
    embedded_token = mx.argmax(embedded_logits[:, -1], axis=-1)
    mx.eval(normal_token, embedded_token)
    assert embedded.num_prompt_tokens == len(token_ids)
    assert mx.allclose(normal_logits, embedded_logits, atol=1e-5, rtol=1e-5).item()
    assert mx.array_equal(normal_token, embedded_token).item()


def test_prompt_prefill_embeds_resume_from_cached_offset():
    model = _tiny_llama()
    scheduler = _scheduler(model)
    prefix_ids = [3, 4]
    suffix_ids = [5, 6]
    prefix = model.model.embed_tokens(mx.array([prefix_ids]))[0]
    request = Request(
        "embedded-resume",
        suffix_ids,
        SamplingParams(max_tokens=1),
        prompt_embeds=prefix,
    )
    scheduler.add_request(request)
    full_embeds = mx.concatenate(
        [prefix[None], model.model.embed_tokens(mx.array([suffix_ids]))], axis=1
    )
    request.cached_tokens = 1

    resumed = scheduler._build_prompt_prefill_embeds(request)
    mx.eval(full_embeds, resumed)

    np.testing.assert_allclose(
        np.array(resumed), np.array(full_embeds[:, 1:]), rtol=0, atol=0
    )


@pytest.mark.asyncio
async def test_batched_engine_only_forwards_prompt_embeds_when_supplied():
    engine = BatchedEngine.__new__(BatchedEngine)
    engine._loaded = True
    engine._model = SimpleNamespace()
    engine._grammar_compiler = None
    engine._grammar_compiler_init_attempted = False
    engine._grammar_compiler_lock = MagicMock()
    engine._prepare_k2_tool_grammar = MagicMock()
    engine._pop_specprefill_kwargs = MagicMock(return_value={})
    core_generate = AsyncMock(
        return_value=SimpleNamespace(
            output_text="ok",
            prompt_tokens=3,
            completion_tokens=1,
            finish_reason="stop",
            tool_calls=None,
            logprobs=None,
            cached_tokens=0,
            first_token_at=None,
        )
    )
    engine._engine = SimpleNamespace(generate=core_generate)  # type: ignore[assignment]
    prefix = mx.zeros((2, 4))

    await engine.generate([1], max_tokens=1, prompt_embeds=prefix)

    forwarded_call = core_generate.await_args
    assert forwarded_call is not None
    assert forwarded_call.kwargs["prompt_embeds"] is prefix

    core_generate.reset_mock()
    await engine.generate([1], max_tokens=1)

    default_call = core_generate.await_args
    assert default_call is not None
    assert "prompt_embeds" not in default_call.kwargs


@pytest.mark.asyncio
async def test_batched_engine_stream_forwards_prompt_embeds_to_core():
    engine = BatchedEngine.__new__(BatchedEngine)
    engine._loaded = True
    engine._model = SimpleNamespace()
    engine._prepare_k2_tool_grammar = MagicMock()
    engine._pop_specprefill_kwargs = MagicMock(return_value={})

    class Core:
        def __init__(self):
            self.add_request = AsyncMock(return_value="request-1")
            self.abort_request = AsyncMock()

        async def stream_outputs(self, request_id):
            assert request_id == "request-1"
            yield SimpleNamespace(
                output_text="ok",
                new_text="ok",
                prompt_tokens=3,
                completion_tokens=1,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
                logprobs=None,
                cached_tokens=0,
            )

    core = Core()
    engine._engine = core  # type: ignore[assignment]
    prefix = mx.zeros((2, 4))

    outputs = [
        output
        async for output in engine.stream_generate(
            [1], max_tokens=1, prompt_embeds=prefix
        )
    ]

    call = core.add_request.await_args
    assert call is not None
    assert call.kwargs["prompt_embeds"] is prefix
    assert outputs[0].text == "ok"
    core.abort_request.assert_not_awaited()


def test_model_without_embedding_layer_is_unsupported():
    engine = BatchedEngine.__new__(BatchedEngine)
    engine._model = SimpleNamespace(
        config=SimpleNamespace(model_type="unknown", hidden_size=16)
    )

    assert engine.supports_prompt_embeds is False
    assert engine.prompt_embed_hidden_size is None


def test_deepseek_v41_model_declares_inputs_embeds():
    """The V4.1 wrapper forwards precomputed embeddings, so it must say so.

    Its ``__call__`` previously hid ``inputs_embeds`` inside ``**kwargs`` and
    dropped it unless ``pixel_values`` was set, which made capability detection
    report the model as unsupported even though the language model accepts
    embeddings directly.
    """
    import inspect

    from omlx.patches.deepseek_v41.model import Model as DeepSeekV41Model

    params = inspect.signature(DeepSeekV41Model.__call__).parameters
    assert "inputs_embeds" in params

    class _Wrapper:
        __call__ = DeepSeekV41Model.__call__

    assert prompt_embedding_argument(_Wrapper()) == "inputs_embeds"


@pytest.fixture
def prompt_embeds_client(monkeypatch):
    import omlx.server as server
    from omlx.settings import GlobalSettings

    engine = MagicMock()
    engine.supports_prompt_embeds = True
    engine.prompt_embed_hidden_size = 4
    engine.is_diffusion_model = False
    engine.supports_logprobs = True
    engine.message_extractor = None
    engine.tokenizer = MagicMock()
    engine.preflight_chat = AsyncMock(
        side_effect=HTTPException(status_code=418, detail="validated")
    )
    engine.start = AsyncMock()

    pool = MagicMock()
    pool._scheduler_config.paged_ssd_cache_dir = None
    pool.preload_pinned_models = AsyncMock()
    pool.check_ttl_expirations = AsyncMock()
    pool.shutdown = AsyncMock()
    pool.get_entry.return_value = None
    monkeypatch.setattr(server._server_state, "engine_pool", pool)
    monkeypatch.setattr(server._server_state, "global_settings", GlobalSettings())
    monkeypatch.setattr(
        server, "get_engine_for_model", AsyncMock(return_value=engine)
    )
    monkeypatch.setattr(server, "resolve_model_id", lambda model: model)
    monkeypatch.setattr(server, "get_model_settings_for_request", lambda model: None)
    monkeypatch.setattr(server, "validate_context_window", MagicMock())
    monkeypatch.setattr(
        server,
        "_extract_chat_messages",
        lambda *args, **kwargs: SimpleNamespace(
            messages=[], is_partial=False, native_reasoning=False
        ),
    )
    monkeypatch.setattr(
        server,
        "_prepare_prompt_off_loop",
        AsyncMock(return_value=(1, ("prompt", [1]))),
    )
    monkeypatch.setitem(
        server.app.dependency_overrides, server.verify_inference_api_key, lambda: True
    )
    with TestClient(server.app, raise_server_exceptions=False) as client:
        yield client, engine, server
    server.app.dependency_overrides.pop(server.verify_inference_api_key, None)


def _chat_body(payload):
    return {"model": "test", "messages": [], "prompt_embeds": payload}


def test_chat_endpoint_returns_400_for_unknown_dtype(prompt_embeds_client):
    client, _, _ = prompt_embeds_client
    values = np.zeros((1, 4), dtype=np.float64)
    response = client.post(
        "/v1/chat/completions",
        json=_chat_body(
            {"dtype": "float64", "shape": [1, 4], "data": _encoded(values)}
        ),
    )

    assert response.status_code == 400
    assert "float16" in response.text


def test_chat_endpoint_returns_400_for_bad_base64(prompt_embeds_client):
    client, _, _ = prompt_embeds_client
    response = client.post(
        "/v1/chat/completions",
        json=_chat_body({"dtype": "float16", "shape": [1, 4], "data": "bad!"}),
    )

    assert response.status_code == 400
    assert "base64" in response.text


def test_chat_endpoint_returns_400_for_hidden_size_mismatch(prompt_embeds_client):
    client, _, _ = prompt_embeds_client
    data = _encoded(np.zeros((1, 3), dtype=np.float16))
    response = client.post(
        "/v1/chat/completions",
        json=_chat_body({"dtype": "float16", "shape": [1, 3], "data": data}),
    )

    assert response.status_code == 400
    assert "[k, 4]" in response.text


def test_chat_endpoint_returns_400_for_prefix_limit(prompt_embeds_client):
    client, _, server = prompt_embeds_client
    server._server_state.global_settings.server.max_prompt_embed_tokens = 1
    values = np.zeros((2, 4), dtype=np.float16)
    response = client.post(
        "/v1/chat/completions",
        json=_chat_body(
            {"dtype": "float16", "shape": [2, 4], "data": _encoded(values)}
        ),
    )

    assert response.status_code == 400
    assert "at most 1" in response.text


def test_chat_endpoint_returns_400_for_unsupported_model(prompt_embeds_client):
    client, engine, _ = prompt_embeds_client
    engine.supports_prompt_embeds = False
    values = np.zeros((1, 4), dtype=np.float16)
    response = client.post(
        "/v1/chat/completions",
        json=_chat_body(
            {"dtype": "float16", "shape": [1, 4], "data": _encoded(values)}
        ),
    )

    assert response.status_code == 400
    assert "unsupported" in response.text


def test_chat_endpoint_forwards_decoded_prompt_embeds(prompt_embeds_client):
    client, engine, _ = prompt_embeds_client
    values = np.arange(8, dtype=np.float32).reshape(2, 4)
    response = client.post(
        "/v1/chat/completions",
        json=_chat_body(
            {"dtype": "float32", "shape": [2, 4], "data": _encoded(values)}
        ),
    )

    assert response.status_code == 418
    forwarded = engine.preflight_chat.await_args.kwargs["prompt_embeds"]
    assert forwarded.shape == (2, 4)
    np.testing.assert_array_equal(np.array(forwarded), values)
