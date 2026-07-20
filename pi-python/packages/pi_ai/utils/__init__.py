"""Event stream utilities for streaming LLM responses.

Provides an async generator-based event stream that yields
AssistantMessageEvent objects as they arrive from the provider.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from typing import Any

from pi_ai.types import (
    AssistantMessage,
    AssistantMessageEvent,
    StreamEvent,
    StopReason,
    TextContent,
    ToolCallContent,
    ThinkingContent,
    TokenUsage,
)


class EventStream:
    """Async event stream for LLM responses.

    Collects events and builds a complete AssistantMessage.
    Can be iterated asynchronously to get streaming events.
    """

    def __init__(self) -> None:
        self._queue: asyncio.Queue[StreamEvent | None] = asyncio.Queue()
        self._message = AssistantMessage()
        self._finished = False
        self._current_tool_call: dict[str, Any] | None = None

    @property
    def message(self) -> AssistantMessage:
        """Get the current (partial or complete) assistant message."""
        return self._message

    @property
    def finished(self) -> bool:
        return self._finished

    def emit(self, event: StreamEvent) -> None:
        """Emit an event to the stream."""
        self._queue.put_nowait(event)
        # Update the accumulated message
        if event.type == "message_start" and event.message:
            self._message = event.message
        elif event.type == "message_update" and event.event:
            self._apply_event(event.event)
        elif event.type == "message_end" and event.message:
            # Final update with complete message
            if event.message.stop_reason:
                self._message.stop_reason = event.message.stop_reason
            if event.message.usage:
                self._message.usage = event.message.usage
            if event.message.error_message:
                self._message.error_message = event.message.error_message

    def finish(self) -> None:
        """Signal that the stream is complete."""
        self._finished = True
        self._queue.put_nowait(None)

    async def __aiter__(self) -> AsyncGenerator[StreamEvent, None]:
        """Iterate over events as they arrive."""
        while True:
            event = await self._queue.get()
            if event is None:
                return
            yield event

    def _apply_event(self, event: AssistantMessageEvent) -> None:
        """Apply a streaming event to the accumulated message."""
        if event.type == "text_delta" and event.delta:
            # Find or create the last text block
            if self._message.content and isinstance(self._message.content[-1], TextContent):
                self._message.content[-1].text += event.delta
            else:
                self._message.content.append(TextContent(text=event.delta))

        elif event.type == "thinking_delta" and event.delta:
            # Find or create the last thinking block
            if self._message.content and isinstance(self._message.content[-1], ThinkingContent):
                self._message.content[-1].text += event.delta
            else:
                self._message.content.append(ThinkingContent(text=event.delta))

        elif event.type == "tool_call_start":
            # Start a new tool call
            tc = ToolCallContent(
                id=event.tool_call_id or "",
                name=event.tool_call_name or "",
                args={},
            )
            self._message.content.append(tc)
            self._current_tool_call = {"id": tc.id, "name": tc.name, "args_json": ""}

        elif event.type == "tool_call_delta" and event.tool_call_args_delta:
            # Accumulate tool call arguments
            if self._current_tool_call is not None:
                self._current_tool_call["args_json"] += event.tool_call_args_delta

        elif event.type == "tool_call_end":
            # Finalize the tool call
            if self._current_tool_call is not None:
                import json
                args_json = self._current_tool_call.get("args_json", "")
                try:
                    args = json.loads(args_json) if args_json else {}
                except json.JSONDecodeError:
                    args = {}
                # Update the last tool call content block
                for block in reversed(self._message.content):
                    if isinstance(block, ToolCallContent) and block.id == self._current_tool_call["id"]:
                        block.args = args
                        break
                self._current_tool_call = None

        elif event.type == "stop" and event.stop_reason:
            self._message.stop_reason = event.stop_reason

        elif event.type == "usage" and event.usage:
            self._message.usage = event.usage


async def collect_stream(stream: EventStream) -> AssistantMessage:
    """Collect all events from a stream and return the final message."""
    async for _ in stream:
        pass
    return stream.message
