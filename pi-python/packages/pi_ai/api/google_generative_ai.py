"""Google Generative AI API implementation.

Implements streaming via the Google Gemini API with support for
tool calling and thinking/reasoning.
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
)
from pi_ai.utils import EventStream, StreamEvent
from pi_ai.auth import resolve_api_key


def _build_contents(context: Context) -> list[dict[str, Any]]:
    """Convert context messages to Google Gemini format."""
    contents: list[dict[str, Any]] = []

    for msg in context.messages:
        if isinstance(msg, UserMessage):
            parts = []
            for block in msg.content:
                if isinstance(block, TextContent):
                    parts.append({"text": block.text})
            if parts:
                contents.append({"role": "user", "parts": parts})

        elif isinstance(msg, AssistantMessage):
            parts = []
            for block in msg.content:
                if isinstance(block, TextContent):
                    parts.append({"text": block.text})
                elif isinstance(block, ToolCallContent):
                    parts.append({
                        "functionCall": {
                            "name": block.name,
                            "args": block.args,
                        }
                    })
            if parts:
                contents.append({"role": "model", "parts": parts})

        elif isinstance(msg, ToolResultMessage):
            for result in msg.results:
                text = "".join(
                    c.text for c in result.content if isinstance(c, TextContent)
                )
                contents.append({
                    "role": "function",
                    "parts": [{
                        "functionResponse": {
                            "name": "tool",
                            "response": {"result": text},
                        }
                    }],
                })

    return contents


def _build_tools(tools: list[Tool]) -> list[dict[str, Any]]:
    """Convert tools to Google Gemini format."""
    declarations = []
    for tool in tools:
        declarations.append({
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        })
    return [{"functionDeclarations": declarations}]


def _build_payload(
    model: Model,
    context: Context,
    options: StreamOptions | SimpleStreamOptions | None = None,
) -> dict[str, Any]:
    """Build the Google Gemini API request payload."""
    opt = options or StreamOptions()

    payload: dict[str, Any] = {
        "contents": _build_contents(context),
        "generationConfig": {
            "maxOutputTokens": opt.max_tokens or model.max_tokens,
        },
    }

    if context.system:
        payload["systemInstruction"] = {"parts": [{"text": context.system}]}

    if context.tools:
        payload["tools"] = _build_tools(context.tools)

    if opt.temperature is not None:
        payload["generationConfig"]["temperature"] = opt.temperature

    # Thinking support
    if isinstance(opt, SimpleStreamOptions) and opt.reasoning and model.supports_thinking:
        level = opt.reasoning.value if hasattr(opt.reasoning, 'value') else opt.reasoning
        if level != "off":
            budget = {
                "minimal": 1024,
                "low": 4096,
                "medium": 10240,
                "high": 32768,
            }.get(level, 10240)
            payload["generationConfig"]["thinkingConfig"] = {
                "thinkingBudget": budget,
            }

    return payload


async def stream(
    model: Model,
    context: Context,
    options: StreamOptions | SimpleStreamOptions | None = None,
) -> EventStream:
    """Stream a completion from the Google Gemini API."""
    opt = options or StreamOptions()
    event_stream = EventStream()

    api_key = resolve_api_key("google", opt.api_key, opt.env)
    if not api_key:
        event_stream.emit(StreamEvent(
            type="message_end",
            message=AssistantMessage(
                stop_reason=StopReason.ERROR,
                error_message="No API key found for Google. Set GOOGLE_API_KEY or GEMINI_API_KEY.",
            ),
        ))
        event_stream.finish()
        return event_stream

    payload = _build_payload(model, context, opt)
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model.id}"
        f":streamGenerateContent?alt=sse&key={api_key}"
    )

    headers = {"Content-Type": "application/json"}
    if opt.headers:
        for k, v in opt.headers.items():
            if v is not None:
                headers[k] = v

    msg = AssistantMessage(model=model.id)
    event_stream.emit(StreamEvent(type="message_start", message=msg))

    try:
        timeout = (opt.timeout_ms or 600000) / 1000
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST", url, json=payload, headers=headers,
            ) as response:
                if response.status_code != 200:
                    error_body = await response.aread()
                    error_msg = f"Google API error ({response.status_code}): {error_body.decode()}"
                    event_stream.emit(StreamEvent(
                        type="message_end",
                        message=AssistantMessage(
                            stop_reason=StopReason.ERROR,
                            error_message=error_msg,
                        ),
                    ))
                    event_stream.finish()
                    return event_stream

                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue

                    data_str = line[6:]
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    candidates = data.get("candidates", [])
                    if not candidates:
                        continue

                    candidate = candidates[0]
                    content = candidate.get("content", {})
                    parts = content.get("parts", [])

                    for part in parts:
                        if "text" in part:
                            event_stream.emit(StreamEvent(
                                type="message_update",
                                event=AssistantMessageEvent(
                                    type="text_delta",
                                    delta=part["text"],
                                ),
                            ))
                        elif "functionCall" in part:
                            fc = part["functionCall"]
                            event_stream.emit(StreamEvent(
                                type="message_update",
                                event=AssistantMessageEvent(
                                    type="tool_call_start",
                                    tool_call_id=fc.get("name", ""),
                                    tool_call_name=fc.get("name", ""),
                                ),
                            ))
                            event_stream.emit(StreamEvent(
                                type="message_update",
                                event=AssistantMessageEvent(
                                    type="tool_call_delta",
                                    tool_call_args_delta=json.dumps(fc.get("args", {})),
                                ),
                            ))
                            event_stream.emit(StreamEvent(
                                type="message_update",
                                event=AssistantMessageEvent(type="tool_call_end"),
                            ))

                    # Check finish reason
                    finish_reason = candidate.get("finishReason")
                    if finish_reason:
                        stop_reason = _map_stop_reason(finish_reason)
                        event_stream.emit(StreamEvent(
                            type="message_update",
                            event=AssistantMessageEvent(
                                type="stop",
                                stop_reason=stop_reason,
                            ),
                        ))

                    # Usage metadata
                    usage_meta = data.get("usageMetadata")
                    if usage_meta:
                        usage = TokenUsage(
                            input_tokens=usage_meta.get("promptTokenCount", 0),
                            output_tokens=usage_meta.get("candidatesTokenCount", 0),
                            cache_read_tokens=usage_meta.get("cachedContentTokenCount", 0),
                        )
                        event_stream.emit(StreamEvent(
                            type="message_update",
                            event=AssistantMessageEvent(type="usage", usage=usage),
                        ))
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
    """Map Google finish reason to our enum."""
    mapping = {
        "STOP": StopReason.END_TURN,
        "FUNCTION_CALL": StopReason.TOOL_USE,
        "MAX_TOKENS": StopReason.MAX_TOKENS,
        "SAFETY": StopReason.ERROR,
    }
    return mapping.get(reason, StopReason.END_TURN)
