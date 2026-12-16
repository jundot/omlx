# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-mlx (https://github.com/vllm-project/vllm-mlx).
"""
Pydantic models for OpenAI-compatible API.

These models define the request and response schemas for:
- Chat completions
- Text completions
- Tool calling
- MCP (Model Context Protocol) integration
"""

import json
import re
from typing import Annotated, Any, Dict, List, Optional, Union

from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator

from omlx.api.shared_models import (
    BaseUsage,
    IDPrefix,
    generate_id,
    get_unix_timestamp,
)

# =============================================================================
# Content Types
# =============================================================================


class ImageURL(BaseModel):
    """Base64 data URI for vision model input."""

    url: str  # "data:image/jpeg;base64,..."
    detail: Optional[str] = "auto"  # "low", "high", "auto"


class InputAudio(BaseModel):
    """Audio input data for multimodal models (OpenAI format)."""

    data: str  # Base64-encoded audio or data URI
    format: str = "wav"  # Audio format: wav, mp3, etc.


class FileContent(BaseModel):
    """File input for attachment preprocessing.

    ``file_data`` matches OpenAI Chat Completions file content parts.
    ``data`` is accepted as an oMLX legacy alias for dashboard clients.
    """

    filename: Optional[str] = None
    mime_type: Optional[str] = None
    file_data: Optional[str] = None
    data: Optional[str] = None
    file_id: Optional[str] = None


class ContentPart(BaseModel):
    """
    A part of a message content array.

    Supports:
    - text: Plain text content
    - image_url: Image input for vision models
    - image: Hugging Face style image input (``{"type": "image", "image": url}``)
    - input_audio: Audio input for multimodal audio models
    - video_url: Video input for supported multimodal models
    - file: Document or text input for attachment preprocessing
    """

    type: str  # "text", "image_url", "video_url", "input_audio", or "file"
    text: Optional[str] = None
    image_url: Optional[ImageURL] = None
    image: Optional[str] = None
    video_url: Optional[ImageURL] = None
    input_video: Optional[Union[ImageURL, str]] = None
    input_audio: Optional[InputAudio] = None
    file: Optional[FileContent] = None


# =============================================================================
# Messages
# =============================================================================


class Message(BaseModel):
    """
    A message in a chat conversation.

    Supports:
    - Simple text messages (role + content string)
    - Content array messages (role + content list with text parts)
    - Tool call messages (assistant with tool_calls)
    - Tool response messages (role="tool" with tool_call_id)
    """

    role: str
    content: Optional[Union[str, List[ContentPart], List[dict]]] = None
    # Reasoning/thinking content from <think> blocks (OpenAI reasoning_content field)
    reasoning_content: Optional[str] = None
    # For assistant messages with tool calls
    tool_calls: Optional[List[dict]] = None
    # For tool response messages (role="tool")
    tool_call_id: Optional[str] = None
    # Participant name, rendered into chat template (e.g. Kimi K2/K2.5 named assistants)
    name: Optional[str] = None
    # Continue from this message instead of starting a new turn (prefill / partial mode)
    partial: bool = False

    @field_validator("tool_calls", mode="before")
    @classmethod
    def _validate_tool_call_arguments(cls, v: Any) -> Any:
        """Validate arguments on each tool_call before the raw dict is stored.

        tool_calls is typed as List[dict] for flexibility, which bypasses
        FunctionCall's own validator. Re-run the same coercion here so
        malformed arguments surface as 422 instead of crashing the chat
        template on the next turn.
        """
        if not isinstance(v, list):
            return v
        for tc in v:
            if not isinstance(tc, dict):
                continue
            func = tc.get("function")
            if not isinstance(func, dict) or "arguments" not in func:
                continue
            func["arguments"] = _coerce_tool_call_arguments(func["arguments"])
        return v


# =============================================================================
# Tool Calling
# =============================================================================


# Deeply nested values break json.loads/json.dumps in a version-dependent way
# (RecursionError on 3.11-3.13, JSONDecodeError or SyntaxError on 3.14), and
# neither RecursionError nor SyntaxError is a ValueError, so both escape
# excepts written for decode errors. This validator re-parses a value the
# tool-call parser already decoded, from a deeper stack frame, so a value that
# was fine there can breach the limit here (#2545). Kept in this module rather
# than in tool_calling to avoid an import cycle; tool_calling imports it.
_DEEP_NEST_ERRORS = (RecursionError, SyntaxError)


def _coerce_tool_call_arguments(v: Any) -> str:
    """Normalize a tool_call.arguments value to a JSON-object string.

    Native tool-calling chat templates (Qwen3.5/3.6, GLM-4.x, MiniMax)
    iterate `arguments.items()`, which requires the echoed value to parse
    back into a dict. Rejecting malformed inputs here turns the silent 500
    in downstream template rendering into a clear 422 that tells the client
    what to fix. Dict inputs (non-spec but common) are coerced to JSON
    strings, empty/whitespace strings normalize to ``"{}"``, and any value
    that can't round-trip into a JSON object raises ValueError.
    """
    if isinstance(v, dict):
        try:
            return json.dumps(v, ensure_ascii=False)
        except _DEEP_NEST_ERRORS as e:
            raise ValueError(
                f"arguments are nested too deeply to serialize: {e}."
            ) from e
    if not isinstance(v, str):
        raise ValueError(
            f"arguments must be a JSON-encoded string, got {type(v).__name__}. "
            "Per the OpenAI spec tool_call.arguments is a string containing JSON, "
            'not a dict/list/number. Example: \'{"location": "Tokyo"}\'.'
        )
    stripped = v.strip()
    if not stripped:
        return "{}"
    try:
        parsed = json.loads(stripped)
    except (json.JSONDecodeError, ValueError, *_DEEP_NEST_ERRORS) as e:
        snippet = stripped if len(stripped) <= 120 else stripped[:117] + "..."
        raise ValueError(
            f"arguments must be valid JSON, got parse error: {e}. "
            "This usually means the client echoed a previous tool call "
            "with a malformed arguments value. Send arguments as a "
            'JSON-encoded object string like \'{"location": "Tokyo"}\'. '
            f"Received: {snippet!r}"
        ) from e
    if not isinstance(parsed, dict):
        raise ValueError(
            f"arguments must be a JSON object, got {type(parsed).__name__}. "
            "Tool-call arguments cannot be a list, number, or bare string. "
            'Example: \'{"location": "Tokyo"}\'.'
        )
    return v


class FunctionCall(BaseModel):
    """A function call with name and arguments."""

    name: str
    arguments: str  # JSON string

    @field_validator("name", mode="before")
    @classmethod
    def _normalize_name(cls, v: Any) -> str:
        return v.strip() if isinstance(v, str) else v

    @field_validator("arguments", mode="before")
    @classmethod
    def _validate_arguments_json(cls, v: Any) -> str:
        return _coerce_tool_call_arguments(v)


def _normalize_tool_namespace(value: Any) -> Any:
    """Represent explicit tool namespaces in the OpenAI function name."""
    if not isinstance(value, dict) or not isinstance(value.get("function"), dict):
        return value
    function = value["function"]
    namespace = value.get("namespace", function.get("namespace"))
    if namespace is None:
        return value
    description = namespace.get("description") if isinstance(namespace, dict) else None
    if description is not None and not isinstance(description, str):
        raise ValueError("Tool namespace description must be a string")
    namespace = namespace.get("name") if isinstance(namespace, dict) else namespace
    if not isinstance(namespace, str) or not namespace or "::" in namespace:
        raise ValueError("Tool namespace must be a nonempty name without '::'")
    name = function.get("name", "")
    if not isinstance(name, str) or not name:
        raise ValueError("Namespaced tool requires a function name")
    if "::" in name:
        prefix, name = name.split("::", 1)
        if prefix != namespace or not name or "::" in name:
            raise ValueError("Conflicting tool namespace and qualified name")
    function = {**function, "name": f"{namespace}::{name}"}
    function.pop("namespace", None)
    if description:
        function_description = function.get("description")
        if function_description is not None and not isinstance(function_description, str):
            raise ValueError("Tool function description must be a string")
        function["description"] = description + "\n" + (function_description or "")
    return {**value, "function": function}


class ToolCall(BaseModel):
    """A tool call from the model."""

    id: str
    type: str = "function"
    function: FunctionCall

    @model_validator(mode="before")
    @classmethod
    def _normalize_namespace(cls, value: Any) -> Any:
        return _normalize_tool_namespace(value)


class ToolDefinition(BaseModel):
    """Definition of a tool that can be called by the model."""

    type: str = "function"
    function: dict

    @model_validator(mode="before")
    @classmethod
    def _normalize_namespace(cls, value: Any) -> Any:
        return _normalize_tool_namespace(value)


# =============================================================================
# Structured Output (JSON Schema)
# =============================================================================


class ResponseFormatJsonSchema(BaseModel):
    """JSON Schema definition for structured output."""

    name: str
    description: Optional[str] = None
    schema_: dict = Field(alias="schema")  # JSON Schema specification
    strict: Optional[bool] = False

    class Config:
        populate_by_name = True


class ResponseFormat(BaseModel):
    """
    Response format specification for structured output.

    Supports:
    - "text": Default text output (no structure enforcement)
    - "json_object": Forces valid JSON output
    - "json_schema": Forces JSON matching a specific schema
    """

    type: str = "text"  # "text", "json_object", "json_schema"
    json_schema: Optional[ResponseFormatJsonSchema] = None


class StructuredOutputOptions(BaseModel):
    """vLLM-compatible structured output options.

    Exactly one field should be set. When passed via ``extra_body`` in the
    OpenAI client, the key is ``structured_outputs``.

    Supports:
    - json: JSON schema (dict or string) for logit-level enforcement
    - regex: Regular expression the output must match
    - choice: List of allowed string values (output will be exactly one)
    - grammar: EBNF/GBNF context-free grammar string
    """

    model_config = {"populate_by_name": True}

    json_schema: Optional[Union[str, dict]] = Field(None, alias="json")
    regex: Optional[str] = None
    choice: Optional[List[str]] = None
    grammar: Optional[str] = None


# =============================================================================
# Chat Completion
# =============================================================================


class StreamOptions(BaseModel):
    """Options for streaming responses."""

    include_usage: bool = False


def _check_ngram_window(size: int | None, window: int | None) -> None:
    if size and window and window < size:
        raise ValueError("ngram_window must be 0 or at least no_repeat_ngram_size")


# Boolean-like string, case-insensitive; leading/trailing whitespace/quotes tolerated.
# Word set = Pydantic's default str->bool set, so no previously-valid input is rejected.
_ENABLE_THINKING_BOOL_RE = re.compile(
    r'^\s*["\']?\s*(0|1|t|f|y|n|true|false|yes|no|on|off)\s*["\']?\s*$',
    re.IGNORECASE,
)
_ENABLE_THINKING_FALSE = {"0", "f", "n", "false", "no", "off"}


class ChatCompletionRequest(BaseModel):
    """Request for chat completion."""

    model: str
    messages: List[Message]
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    repetition_context_size: Optional[int] = Field(default=None, gt=0)
    no_repeat_ngram_size: int | None = Field(default=None, ge=0)
    ngram_window: int | None = Field(default=None, ge=0)
    # Not in OpenAI's API; vLLM and llama.cpp's server take the same field.
    # The model's own stop tokens don't end generation: only max_tokens and the
    # request's stop strings do.
    ignore_eos: bool = False
    max_tokens: Optional[int] = Field(
        default=None,
        gt=0,
        validation_alias=AliasChoices("max_tokens", "max_completion_tokens"),
    )
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    # llama.cpp extension: stream prompt_progress chunks during prefill.
    return_progress: bool = False
    stop: Optional[List[str]] = None
    min_p: float | None = None
    xtc_probability: float | None = None
    xtc_threshold: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    # Tool calling
    tools: Optional[List[ToolDefinition]] = None
    tool_choice: Optional[Union[str, dict]] = None  # "auto", "none", or specific tool
    # Structured output
    response_format: Optional[Union[ResponseFormat, dict]] = None
    # vLLM-compatible structured output (grammar, regex, choice, json)
    structured_outputs: Optional[Union[StructuredOutputOptions, dict]] = None
    # vLLM/OpenAI-compatible grammar alias, normalized to structured_outputs
    guided_grammar: Optional[str] = None
    # Chat template kwargs (e.g. enable_thinking, reasoning_effort)
    chat_template_kwargs: Optional[Dict[str, Any]] = None
    # Top-level alias used by OpenAI-compatible clients.
    enable_thinking: Optional[bool] = None
    # OpenAI-compatible reasoning depth; forwarded to the chat template.
    # Numbers stay numbers: models like Inkling take a numeric effort
    # (0.1-0.99) while Qwen3.8 uses strings ("low".."xhigh") — each chat
    # template validates its own vocabulary.
    reasoning_effort: Optional[Union[str, int, float]] = None
    # Thinking budget (max thinking tokens, None = unlimited)
    thinking_budget: Optional[int] = Field(default=None, ge=0)
    # System-wide GPU power cap in watts while this request runs. The lower of
    # this and the model setting applies.
    gpu_power_limit_w: Optional[int] = Field(default=None, ge=2, le=1000)
    # SpecPrefill: per-request enable/disable (None = use model setting)
    specprefill: Optional[bool] = None
    # SpecPrefill: per-request keep percentage (0.1-0.5, None = use model setting)
    specprefill_keep_pct: Optional[float] = None
    # SpecPrefill: per-request threshold override (min tokens to trigger, None = use model setting)
    specprefill_threshold: Optional[int] = None
    # Seed for reproducible generation (best-effort)
    seed: Optional[int] = None
    # Per-token log probabilities of the generated tokens
    logprobs: Optional[bool] = None
    top_logprobs: Optional[int] = Field(default=None, ge=0, le=20)
    logit_bias: dict[str, Any] | None = None

    @field_validator("stop", mode="before")
    @classmethod
    def coerce_stop(cls, v):
        """Accept stop as a single string (OpenAI compat) and wrap in a list."""
        if isinstance(v, str):
            return [v]
        return v

    @model_validator(mode="after")
    def check_ngram_window(self) -> "ChatCompletionRequest":
        _check_ngram_window(self.no_repeat_ngram_size, self.ngram_window)
        return self

    @model_validator(mode="after")
    def check_top_logprobs(self) -> "ChatCompletionRequest":
        if self.top_logprobs and not self.logprobs:
            raise ValueError("top_logprobs requires logprobs to be true")
        return self

    @field_validator("enable_thinking", mode="before")
    @classmethod
    def normalize_enable_thinking(cls, v):
        """Coerce the caller's enable_thinking to a bool; raise if not boolean-like."""
        if v is None or isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return bool(v)
        if isinstance(v, str):
            m = _ENABLE_THINKING_BOOL_RE.match(v)
            if m:
                return m.group(1).lower() not in _ENABLE_THINKING_FALSE
        raise ValueError(
            f"enable_thinking={v!r} is not a boolean; "
            "use true/false or on/off/yes/no (case-insensitive, spaces/quotes OK)"
        )

    @model_validator(mode="after")
    def normalize_top_level_enable_thinking(self) -> "ChatCompletionRequest":
        """Preserve the alias and reject contradictory request controls."""
        if self.enable_thinking is None:
            return self
        template_kwargs = dict(self.chat_template_kwargs or {})
        if "enable_thinking" in template_kwargs and (
            template_kwargs["enable_thinking"] is not self.enable_thinking
        ):
            raise ValueError(
                "enable_thinking conflicts with chat_template_kwargs.enable_thinking"
            )
        template_kwargs["enable_thinking"] = self.enable_thinking
        self.chat_template_kwargs = template_kwargs
        return self


class AssistantMessage(BaseModel):
    """Response message from the assistant."""

    role: str = "assistant"
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None


class TopLogprob(BaseModel):
    """Log probability of one token."""

    token: str
    logprob: float
    bytes: Optional[List[int]] = None


class ChatCompletionTokenLogprob(TopLogprob):
    """Log probability of a generated token and its most likely alternatives."""

    top_logprobs: List[TopLogprob] = Field(default_factory=list)


class ChoiceLogprobs(BaseModel):
    """Log probabilities of the tokens in a choice."""

    content: Optional[List[ChatCompletionTokenLogprob]] = None


class ChatCompletionChoice(BaseModel):
    """A single choice in chat completion response."""

    index: int = 0
    message: AssistantMessage
    logprobs: Optional[ChoiceLogprobs] = None
    finish_reason: Optional[str] = "stop"


class PromptTokensDetails(BaseModel):
    """Breakdown of prompt tokens used."""

    cached_tokens: Optional[int] = None
    audio_tokens: Optional[int] = None


class CompletionTokensDetails(BaseModel):
    """Breakdown of completion tokens used."""

    reasoning_tokens: int = 0


class Usage(BaseUsage):
    """Token usage statistics for OpenAI API.

    Extends BaseUsage with optional timing metrics (oMLX extension).
    When present, timing values are in seconds.
    """

    prompt_tokens_details: Optional[PromptTokensDetails] = None
    completion_tokens_details: Optional[CompletionTokensDetails] = None
    # Timing metrics (oMLX extension, seconds)
    model_load_duration: Optional[float] = None
    time_to_first_token: Optional[float] = None
    # Chat streaming only, measured from stream_chat_completion entry (not HTTP
    # endpoint arrival): first nonempty reasoning/content/structured-tool SSE
    # delta after all output filters. This may be later than model TTFT for tool
    # envelopes; Responses/Completions do not currently populate it.
    time_to_first_visible_token: Optional[float] = None
    total_time: Optional[float] = None
    prompt_eval_duration: Optional[float] = None
    generation_duration: Optional[float] = None
    prompt_tokens_per_second: Optional[float] = None
    generation_tokens_per_second: Optional[float] = None


class ChatCompletionResponse(BaseModel):
    """Response for chat completion."""

    id: str = Field(default_factory=lambda: generate_id(IDPrefix.CHAT_COMPLETION))
    object: str = "chat.completion"
    created: int = Field(default_factory=get_unix_timestamp)
    model: str
    choices: List[ChatCompletionChoice]
    usage: Usage = Field(default_factory=Usage)
    serving_model_id: Optional[str] = None


# =============================================================================
# Text Completion
# =============================================================================


class CompletionRequest(BaseModel):
    """Request for text completion."""

    model: str
    prompt: Union[str, List[str]]
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    repetition_context_size: Optional[int] = Field(default=None, gt=0)
    no_repeat_ngram_size: int | None = Field(default=None, ge=0)
    ngram_window: int | None = Field(default=None, ge=0)
    # Not in OpenAI's API; vLLM and llama.cpp's server take the same field.
    # The model's own stop tokens don't end generation: only max_tokens and the
    # request's stop strings do.
    ignore_eos: bool = False
    grammar: str | None = Field(
        default=None,
        validation_alias=AliasChoices("grammar", "guided_grammar"),
    )
    max_tokens: Optional[int] = Field(default=None, gt=0)
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    # llama.cpp extension: stream prompt_progress chunks during prefill.
    return_progress: bool = False
    stop: Optional[List[str]] = None
    min_p: float | None = None
    xtc_probability: float | None = None
    xtc_threshold: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    # Seed for reproducible generation (best-effort)
    seed: Optional[int] = None
    # Cap reasoning/thinking tokens (parity with /v1/chat/completions)
    thinking_budget: Optional[int] = Field(default=None, ge=0)
    gpu_power_limit_w: Optional[int] = Field(default=None, ge=2, le=1000)
    logprobs: Optional[int] = None
    echo: Optional[bool] = None
    logit_bias: dict[str, Any] | None = None

    @field_validator("stop", mode="before")
    @classmethod
    def coerce_stop(cls, v):
        """Accept stop as a single string (OpenAI compat) and wrap in a list."""
        if isinstance(v, str):
            return [v]
        return v

    @model_validator(mode="after")
    def check_ngram_window(self) -> "CompletionRequest":
        _check_ngram_window(self.no_repeat_ngram_size, self.ngram_window)
        return self


class CompletionChoice(BaseModel):
    """A single choice in text completion response."""

    index: int = 0
    text: str
    finish_reason: Optional[str] = "stop"


class CompletionResponse(BaseModel):
    """Response for text completion."""

    id: str = Field(default_factory=lambda: generate_id(IDPrefix.COMPLETION))
    object: str = "text_completion"
    created: int = Field(default_factory=get_unix_timestamp)
    model: str
    choices: List[CompletionChoice]
    usage: Usage = Field(default_factory=Usage)


# =============================================================================
# Tokenization (vLLM-compatible /tokenize and /detokenize)
# =============================================================================


class TokenizeCompletionRequest(BaseModel):
    """Tokenize a raw prompt the way /v1/completions does."""

    model: str | None = None
    prompt: str
    add_special_tokens: bool = True
    return_token_strs: bool = False


class TokenizeChatRequest(BaseModel):
    """Tokenize chat messages the way /v1/chat/completions renders them."""

    model: str | None = None
    messages: list[Message]
    tools: list[ToolDefinition] | None = None
    add_generation_prompt: bool = True
    continue_final_message: bool = False
    # None keeps the engine's own encoding, which differs between text and
    # VLM engines. vLLM defaults to False.
    add_special_tokens: bool | None = None
    return_token_strs: bool = False
    chat_template_kwargs: dict[str, Any] | None = None
    # Accepted for vLLM schema compatibility; rejected when set.
    chat_template: str | None = None

    @model_validator(mode="before")
    @classmethod
    def check_generation_prompt(cls, data: Any) -> Any:
        if (
            isinstance(data, dict)
            and data.get("continue_final_message")
            and data.get("add_generation_prompt")
        ):
            raise ValueError(
                "Cannot set both `continue_final_message` and "
                "`add_generation_prompt` to True."
            )
        return data


TokenizeRequest = TokenizeChatRequest | TokenizeCompletionRequest


class TokenizeResponse(BaseModel):
    """Response for /tokenize."""

    count: int
    max_model_len: int | None = None
    tokens: list[int]
    token_strs: list[str] | None = None


class DetokenizeRequest(BaseModel):
    """Request for /detokenize."""

    model: str | None = None
    tokens: list[Annotated[int, Field(ge=0)]]


class DetokenizeResponse(BaseModel):
    """Response for /detokenize."""

    prompt: str


# =============================================================================
# Models List
# =============================================================================


class ModelInfo(BaseModel):
    """Information about an available model."""

    id: str
    object: str = "model"
    created: int = Field(default_factory=get_unix_timestamp)
    owned_by: str = "omlx"
    model_type: str | None = None
    # vLLM-compatible extension: lets OpenAI-style clients discover the
    # effective context window from the listing without a separate call
    # to /v1/models/status (see #1308).
    max_model_len: int | None = None
    # Claude Desktop (Anthropic gateway mode) extensions. Only serialized on
    # derived Claude tier alias entries (see ClaudeTierModelInfo below);
    # excluded by default so standard entries omit tier-specific metadata.
    display_name: str | None = Field(default=None, exclude=True)
    created_at: str | None = Field(default=None, exclude=True)
    anthropic_family_tier: str | None = Field(default=None, exclude=True)
    is_family_default: bool | None = Field(default=None, exclude=True)
    max_tokens: int | None = Field(default=None, exclude=True)


class ClaudeTierModelInfo(ModelInfo):
    """ModelInfo for derived Claude Desktop tier aliases.

    Re-includes the Anthropic gateway metadata fields that the base class
    excludes, so only tier-alias entries carry ``display_name`` /
    ``created_at`` / ``anthropic_family_tier`` / ``is_family_default`` /
    ``max_tokens`` in /v1/models.
    """

    display_name: str | None = None
    created_at: str | None = None
    anthropic_family_tier: str | None = None
    is_family_default: bool | None = None
    max_tokens: int | None = None


class ModelsResponse(BaseModel):
    """Response for listing models."""

    object: str = "list"
    data: List[ModelInfo]


# =============================================================================
# MCP (Model Context Protocol)
# =============================================================================


class MCPToolInfo(BaseModel):
    """Information about an MCP tool."""

    name: str
    description: str
    server: str
    parameters: dict = Field(default_factory=dict)


class MCPToolsResponse(BaseModel):
    """Response for listing MCP tools."""

    tools: List[MCPToolInfo]
    count: int


class MCPServerInfo(BaseModel):
    """Information about an MCP server."""

    name: str
    state: str
    transport: str
    tools_count: int
    error: Optional[str] = None


class MCPServersResponse(BaseModel):
    """Response for listing MCP servers."""

    servers: List[MCPServerInfo]


class MCPExecuteRequest(BaseModel):
    """Request to execute an MCP tool."""

    model_config = {"populate_by_name": True}

    tool_name: str = Field(validation_alias=AliasChoices("tool_name", "tool"))
    arguments: dict = Field(default_factory=dict)


class MCPExecuteResponse(BaseModel):
    """Response from executing an MCP tool."""

    tool_name: str
    content: Optional[Union[str, list, dict]] = None
    is_error: bool = False
    error_message: Optional[str] = None


# =============================================================================
# Streaming (for SSE responses)
# =============================================================================


class ChatCompletionChunkDelta(BaseModel):
    """Delta content in a streaming chunk."""

    role: Optional[str] = None
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[dict]] = None


class ChatCompletionChunkChoice(BaseModel):
    """A single choice in a streaming chunk."""

    index: int = 0
    delta: ChatCompletionChunkDelta
    logprobs: Optional[ChoiceLogprobs] = None
    finish_reason: Optional[str] = None


class ChatCompletionChunk(BaseModel):
    """A streaming chunk for chat completion."""

    id: str = Field(default_factory=lambda: generate_id(IDPrefix.CHAT_COMPLETION))
    object: str = "chat.completion.chunk"
    created: int = Field(default_factory=get_unix_timestamp)
    model: str
    choices: List[ChatCompletionChunkChoice]
    usage: Optional[Usage] = None  # Present on last chunk when include_usage=true
