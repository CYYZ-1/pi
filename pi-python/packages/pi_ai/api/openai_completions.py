"""OpenAI Chat Completions API implementation.

Implements streaming via the OpenAI Chat Completions API with support for
tool calling and reasoning models. Also serves as the base for any
OpenAI-compatible API (DeepSeek, OpenRouter, Ollama, etc.).
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from pi_ai.types import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    Model,
    SimpleStreamOptions,
    StopReason,
    StreamOptions,
    TextContent,
    ToolCallContent,
    ThinkingContent,
    TokenUsage,
    Tool,
    ToolResultMessage,
    UserMessage,
    SystemMessage,
)
from pi_ai.utils import EventStream, StreamEvent
from pi_ai.auth import resolve_api_key, get_base_url


def _build_messages(context: Context) -> list[dict[str, Any]]:
    """Convert context messages to OpenAI format."""
    messages: list[dict[str, Any]] = []

    if context.system:
        messages.append({"role": "system", "content": context.system})

    for msg in context.messages:
        if isinstance(msg, SystemMessage):
            messages.append({"role": "system", "content": msg.content})

        elif isinstance(msg, UserMessage):
            content_parts = []
            for block in msg.content:
                if isinstance(block, TextContent):
                    content_parts.append({"type": "text", "text": block.text})
                elif isinstance(block, dict) and block.get("type") == "image":
                    content_parts.append(block)
            if len(content_parts) == 1 and content_parts[0]["type"] == "text":
                messages.append({"role": "user", "content": content_parts[0]["text"]})
            else:
                messages.append({"role": "user", "content": content_parts})

        elif isinstance(msg, AssistantMessage):
            content: dict[str, Any] = {"role": "assistant"}
            text_parts = []
            tool_calls = []

            for block in msg.content:
                if isinstance(block, TextContent):
                    text_parts.append(block.text)
                elif isinstance(block, ToolCallContent):
                    tool_calls.append({
                        "id": block.id,
                        "type": "function",
                        "function": {
                            "name": block.name,
                            "arguments": json.dumps(block.args),
                        },
                    })
                elif isinstance(block, ThinkingContent):
                    # OpenAI reasoning models use a different format
                    text_parts.append(block.text)

            if text_parts:
                content["content"] = "".join(text_parts)
            if tool_calls:
                content["tool_calls"] = tool_calls
            messages.append(content)

        elif isinstance(msg, ToolResultMessage):
            for result in msg.results:
                text = "".join(
                    c.text for c in result.content if isinstance(c, TextContent)
                )
                messages.append({
                    "role": "tool",
                    "tool_call_id": result.tool_call_id,
                    "content": text if not result.is_error else f"Error: {text}",
                })

    return messages


def _build_tools(tools: list[Tool]) -> list[dict[str, Any]]:
    """Convert tools to OpenAI function format."""
    return [t.to_openai_format() for t in tools]


def _get_base_url(model: Model, options: StreamOptions | SimpleStreamOptions | None = None) -> str:
    """Get the base URL for the API request."""
    opt = options
    if opt and opt.env and "OPENAI_BASE_URL" in opt.env:
        return opt.env["OPENAI_BASE_URL"].rstrip("/")

    base = get_base_url(model.provider)
    if base:
        return base

    # Default to OpenAI
    return "https://api.openai.com"


def _get_env_key_name(model: Model) -> str:
    """Get the environment variable name for the API key."""
    provider = model.provider
    if provider in ("deepseek", "openrouter", "ollama"):
        return f"{provider.upper()}_API_KEY"
    return "OPENAI_API_KEY"


def _build_payload(
    model: Model,
    context: Context,
    options: StreamOptions | SimpleStreamOptions | None = None,
) -> dict[str, Any]:
    """Build the OpenAI API request payload."""
    opt = options or StreamOptions()

    payload: dict[str, Any] = {
        "model": model.id,
        "messages": _build_messages(context),
        "stream": True,
    }

    if opt.max_tokens:
        # For o-series models, use max_completion_tokens
        if model.id.startswith("o"):
            payload["max_completion_tokens"] = opt.max_tokens
        else:
            payload["max_tokens"] = opt.max_tokens
    elif model.max_tokens:
        if model.id.startswith("o"):
            payload["max_completion_tokens"] = model.max_tokens
        else:
            payload["max_tokens"] = model.max_tokens

    if context.tools:
        payload["tools"] = _build_tools(context.tools)

    if opt.temperature is not None:
        payload["temperature"] = opt.temperature

    # Reasoning effort for o-series models
    if isinstance(opt, SimpleStreamOptions) and opt.reasoning:
        if model.id.startswith("o"):
            effort_map = {
                "low": "low",
                "medium": "medium",
                "high": "high",
            }
            level = opt.reasoning.value if hasattr(opt.reasoning, 'value') else opt.reasoning
            if level in effort_map:
                payload["reasoning_effort"] = effort_map[level]

    return payload


async def stream(
    model: Model,
    context: Context,
    options: StreamOptions | SimpleStreamOptions | None = None,
) -> EventStream:
    """Stream a completion from the OpenAI Chat Completions API."""
    opt = options or StreamOptions()
    event_stream = EventStream()

    # Resolve API key
    api_key = resolve_api_key(model.provider, opt.api_key, opt.env)
    if not api_key and model.provider in ("openai",):
        api_key = resolve_api_key("openai", opt.api_key, opt.env)
    if not api_key:
        event_stream.emit(StreamEvent(
            type="message_end",
            message=AssistantMessage(
                stop_reason=StopReason.ERROR,
                error_message=f"No API key found for {model.provider}. Set the appropriate environment variable.",
            ),
        ))
        event_stream.finish()
        return event_stream

    payload = _build_payload(model, context, opt)
    base_url = _get_base_url(model, opt)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    if opt.headers:
        for k, v in opt.headers.items():
            if v is not None:
                headers[k] = v

    # OpenRouter needs additional headers
    if model.provider == "openrouter":
        headers["HTTP-Referer"] = "https://github.com/pi-python"
        headers["X-Title"] = "Pi Python"

    # Emit message_start
    msg = AssistantMessage(model=model.id)
    event_stream.emit(StreamEvent(type="message_start", message=msg))

    try:
        timeout = (opt.timeout_ms or 600000) / 1000
        url = f"{base_url}/v1/chat/completions"

        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST", url, json=payload, headers=headers,
            ) as response:
                if response.status_code != 200:
                    error_body = await response.aread()
                    error_msg = f"OpenAI API error ({response.status_code}): {error_body.decode()}"
                    event_stream.emit(StreamEvent(
                        type="message_end",
                        message=AssistantMessage(
                            stop_reason=StopReason.ERROR,
                            error_message=error_msg,
                        ),
                    ))
                    event_stream.finish()
                    return event_stream

                # Parse SSE events
                tool_call_buffers: dict[int, dict[str, Any]] = {}
                usage = TokenUsage()

                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue

                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break

                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    choices = data.get("choices", [])
                    if not choices:
                        # Might be usage info
                        usage_data = data.get("usage")
                        if usage_data:
                            usage.input_tokens = usage_data.get("prompt_tokens", 0)
                            usage.output_tokens = usage_data.get("completion_tokens", 0)
                            usage.cache_read_tokens = usage_data.get("prompt_tokens_details", {}).get("cached_tokens", 0)
                        continue

                    choice = choices[0]
                    delta = choice.get("delta", {})
                    finish_reason = choice.get("finish_reason")

                    # Text content
                    content = delta.get("content")
                    if content:
                        event_stream.emit(StreamEvent(
                            type="message_update",
                            event=AssistantMessageEvent(
                                type="text_delta",
                                delta=content,
                            ),
                        ))

                    # Reasoning content (for o-series models)
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    if reasoning:
                        event_stream.emit(StreamEvent(
                            type="message_update",
                            event=AssistantMessageEvent(
                                type="thinking_delta",
                                delta=reasoning,
                            ),
                        ))

                    # Tool calls
                    tool_calls = delta.get("tool_calls")
                    if tool_calls:
                        for tc in tool_calls:
                            idx = tc.get("index", 0)
                            if idx not in tool_call_buffers:
                                tool_call_buffers[idx] = {
                                    "id": tc.get("id", ""),
                                    "name": tc.get("function", {}).get("name", ""),
                                    "args_json": "",
                                }
                                event_stream.emit(StreamEvent(
                                    type="message_update",
                                    event=AssistantMessageEvent(
                                        type="tool_call_start",
                                        tool_call_id=tc.get("id", ""),
                                        tool_call_name=tc.get("function", {}).get("name", ""),
                                    ),
                                ))

                            args_delta = tc.get("function", {}).get("arguments", "")
                            if args_delta:
                                tool_call_buffers[idx]["args_json"] += args_delta
                                event_stream.emit(StreamEvent(
                                    type="message_update",
                                    event=AssistantMessageEvent(
                                        type="tool_call_delta",
                                        tool_call_args_delta=args_delta,
                                    ),
                                ))

                    # Finish reason
                    if finish_reason:
                        stop_reason = _map_stop_reason(finish_reason)
                        # Finalize any pending tool calls
                        for idx in sorted(tool_call_buffers.keys()):
                            event_stream.emit(StreamEvent(
                                type="message_update",
                                event=AssistantMessageEvent(type="tool_call_end"),
                            ))
                        event_stream.emit(StreamEvent(
                            type="message_update",
                            event=AssistantMessageEvent(
                                type="stop",
                                stop_reason=stop_reason,
                            ),
                        ))

                # Usage from final chunk
                usage_data = data.get("usage") if 'data' in dir() else None
                if usage_data:
                    usage.input_tokens = usage_data.get("prompt_tokens", 0)
                    usage.output_tokens = usage_data.get("completion_tokens", 0)

                msg.usage = usage
                msg.model = model.id
                event_stream.emit(StreamEvent(type="message_end", message=msg))

    except httpx.TimeoutException:
        event_stream.emit(StreamEvent(
            type="message_end",
            message=AssistantMessage(
                stop_reason=StopReason.ERROR,
                error_message="Request timed out",
            ),
        ))
    except Exception as e:
        event_stream.emit(StreamEvent(
            type="message_end",
            message=AssistantMessage(
                stop_reason=StopReason.ERROR,
                error_message=f"Stream error: {e}",
            ),
        ))

    event_stream.finish()
    return event_stream


def _map_stop_reason(reason: str) -> StopReason:
    """Map OpenAI finish reason to our enum."""
    mapping = {
        "stop": StopReason.END_TURN,
        "tool_calls": StopReason.TOOL_USE,
        "function_call": StopReason.TOOL_USE,
        "length": StopReason.MAX_TOKENS,
        "content_filter": StopReason.ERROR,
    }
    return mapping.get(reason, StopReason.END_TURN)
