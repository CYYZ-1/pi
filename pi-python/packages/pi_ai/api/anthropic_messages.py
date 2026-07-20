"""Anthropic Messages API implementation.

Implements streaming via the Anthropic Messages API with support for
tool calling, thinking/reasoning, and prompt caching.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from pi_ai.types import (
    Api,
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
)
from pi_ai.utils import EventStream, StreamEvent
from pi_ai.auth import resolve_api_key


_ANTHROPIC_VERSION = "2023-06-01"


def _build_messages(context: Context) -> list[dict[str, Any]]:
    """Convert context messages to Anthropic format."""
    messages: list[dict[str, Any]] = []
    for msg in context.messages:
        if isinstance(msg, UserMessage):
            content = []
            for block in msg.content:
                if isinstance(block, TextContent):
                    content.append({"type": "text", "text": block.text})
                elif isinstance(block, dict) and block.get("type") == "image":
                    content.append(block)
            messages.append({"role": "user", "content": content})

        elif isinstance(msg, AssistantMessage):
            content = []
            for block in msg.content:
                if isinstance(block, TextContent):
                    content.append({"type": "text", "text": block.text})
                elif isinstance(block, ToolCallContent):
                    content.append({
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": block.args,
                    })
                elif isinstance(block, ThinkingContent):
                    if block.signature:
                        content.append({
                            "type": "thinking",
                            "thinking": block.text,
                            "signature": block.signature,
                        })
                    else:
                        content.append({"type": "text", "text": block.text})
            messages.append({"role": "assistant", "content": content})

        elif isinstance(msg, ToolResultMessage):
            content = []
            for result in msg.results:
                for block in result.content:
                    if isinstance(block, TextContent):
                        content.append({
                            "type": "tool_result",
                            "tool_use_id": result.tool_call_id,
                            "content": block.text,
                            "is_error": result.is_error,
                        })
            if content:
                messages.append({"role": "user", "content": content})

    return messages


def _build_tools(tools: list[Tool]) -> list[dict[str, Any]]:
    """Convert tools to Anthropic format."""
    return [t.to_anthropic_format() for t in tools]


def _build_payload(
    model: Model,
    context: Context,
    options: StreamOptions | SimpleStreamOptions | None = None,
) -> dict[str, Any]:
    """Build the Anthropic API request payload."""
    opt = options or StreamOptions()

    payload: dict[str, Any] = {
        "model": model.id,
        "messages": _build_messages(context),
        "max_tokens": opt.max_tokens or model.max_tokens,
        "stream": True,
    }

    if context.system:
        payload["system"] = context.system

    if context.tools:
        payload["tools"] = _build_tools(context.tools)

    if opt.temperature is not None:
        payload["temperature"] = opt.temperature

    # Thinking/reasoning support
    if isinstance(opt, SimpleStreamOptions) and opt.reasoning:
        level = opt.reasoning
        if level != ThinkingLevel.OFF if hasattr(ThinkingLevel, 'OFF') else level != "off":
            budget_tokens = {
                "minimal": 1024,
                "low": 4096,
                "medium": 10240,
                "high": 32768,
            }.get(level.value if hasattr(level, 'value') else level, 10240)
            payload["thinking"] = {
                "type": "enabled",
                "budget_tokens": budget_tokens,
            }

    return payload


async def stream(
    model: Model,
    context: Context,
    options: StreamOptions | SimpleStreamOptions | None = None,
) -> EventStream:
    """Stream a completion from the Anthropic Messages API."""
    opt = options or StreamOptions()
    event_stream = EventStream()

    api_key = resolve_api_key("anthropic", opt.api_key, opt.env)
    if not api_key:
        event_stream.emit(StreamEvent(
            type="message_end",
            message=AssistantMessage(
                stop_reason=StopReason.ERROR,
                error_message="No API key found for Anthropic. Set ANTHROPIC_API_KEY.",
            ),
        ))
        event_stream.finish()
        return event_stream

    payload = _build_payload(model, context, opt)
    headers = {
        "x-api-key": api_key,
        "anthropic-version": _ANTHROPIC_VERSION,
        "content-type": "application/json",
        "accept": "text/event-stream",
    }
    if opt.headers:
        for k, v in opt.headers.items():
            if v is not None:
                headers[k] = v

    # Emit message_start
    msg = AssistantMessage(model=model.id)
    event_stream.emit(StreamEvent(type="message_start", message=msg))

    try:
        timeout = (opt.timeout_ms or 600000) / 1000
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST",
                "https://api.anthropic.com/v1/messages",
                json=payload,
                headers=headers,
            ) as response:
                if response.status_code != 200:
                    error_body = await response.aread()
                    error_msg = f"Anthropic API error ({response.status_code}): {error_body.decode()}"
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
                current_content_block: dict[str, Any] | None = None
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

                    event_type = data.get("type", "")

                    if event_type == "content_block_start":
                        block = data.get("content_block", {})
                        current_content_block = block
                        if block.get("type") == "text":
                            event_stream.emit(StreamEvent(
                                type="message_update",
                                event=AssistantMessageEvent(type="text_delta", delta=""),
                            ))
                        elif block.get("type") == "tool_use":
                            event_stream.emit(StreamEvent(
                                type="message_update",
                                event=AssistantMessageEvent(
                                    type="tool_call_start",
                                    tool_call_id=block.get("id", ""),
                                    tool_call_name=block.get("name", ""),
                                ),
                            ))
                        elif block.get("type") == "thinking":
                            event_stream.emit(StreamEvent(
                                type="message_update",
                                event=AssistantMessageEvent(type="thinking_delta", delta=""),
                            ))

                    elif event_type == "content_block_delta":
                        delta = data.get("delta", {})
                        delta_type = delta.get("type", "")

                        if delta_type == "text_delta":
                            event_stream.emit(StreamEvent(
                                type="message_update",
                                event=AssistantMessageEvent(
                                    type="text_delta",
                                    delta=delta.get("text", ""),
                                ),
                            ))
                        elif delta_type == "input_json_delta":
                            event_stream.emit(StreamEvent(
                                type="message_update",
                                event=AssistantMessageEvent(
                                    type="tool_call_delta",
                                    tool_call_args_delta=delta.get("partial_json", ""),
                                ),
                            ))
                        elif delta_type == "thinking_delta":
                            event_stream.emit(StreamEvent(
                                type="message_update",
                                event=AssistantMessageEvent(
                                    type="thinking_delta",
                                    delta=delta.get("thinking", ""),
                                ),
                            ))

                    elif event_type == "content_block_stop":
                        if current_content_block and current_content_block.get("type") == "tool_use":
                            event_stream.emit(StreamEvent(
                                type="message_update",
                                event=AssistantMessageEvent(type="tool_call_end"),
                            ))
                        current_content_block = None

                    elif event_type == "message_delta":
                        delta_data = data.get("delta", {})
                        stop_reason_str = delta_data.get("stop_reason")
                        if stop_reason_str:
                            stop_reason = _map_stop_reason(stop_reason_str)
                            event_stream.emit(StreamEvent(
                                type="message_update",
                                event=AssistantMessageEvent(
                                    type="stop",
                                    stop_reason=stop_reason,
                                ),
                            ))
                        # Usage from message_delta
                        usage_data = data.get("usage", {})
                        if usage_data:
                            usage.output_tokens = usage_data.get("output_tokens", 0)

                    elif event_type == "message_start":
                        msg_data = data.get("message", {})
                        usage_data = msg_data.get("usage", {})
                        usage.input_tokens = usage_data.get("input_tokens", 0)
                        usage.cache_read_tokens = usage_data.get("cache_read_input_tokens", 0)
                        usage.cache_write_tokens = usage_data.get("cache_creation_input_tokens", 0)

                    elif event_type == "message_stop":
                        event_stream.emit(StreamEvent(
                            type="message_update",
                            event=AssistantMessageEvent(type="usage", usage=usage),
                        ))

                # Finalize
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
    """Map Anthropic stop reason to our enum."""
    mapping = {
        "end_turn": StopReason.END_TURN,
        "tool_use": StopReason.TOOL_USE,
        "stop_sequence": StopReason.STOP_SEQUENCE,
        "max_tokens": StopReason.MAX_TOKENS,
    }
    return mapping.get(reason, StopReason.END_TURN)
