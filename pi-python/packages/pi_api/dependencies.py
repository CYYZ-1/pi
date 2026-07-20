"""Dependency injection and ApiAgent wrapper for the pi_api.

Provides FastAPI dependency functions and the ApiAgent class that
wraps pi_agent_core.Agent for HTTP-specific usage patterns.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any

from pi_agent_core.agent import Agent
from pi_agent_core.types import AgentEvent, AgentEventType, ToolDefinition
from pi_ai.types import Model, ThinkingLevel
from pi_ai.models import get_model

from pi_api.session import Session, SessionManager


# ─── Global State ─────────────────────────────────────────────────────────────

_session_manager: SessionManager | None = None
_default_tools: dict[str, ToolDefinition] = {}


def get_session_manager() -> SessionManager:
    """Get or create the global SessionManager instance."""
    global _session_manager
    if _session_manager is None:
        _session_manager = SessionManager()
        _session_manager.start_cleanup()
    return _session_manager


def register_default_tools(tools: dict[str, ToolDefinition]) -> None:
    """Register default tools that will be available in all sessions."""
    global _default_tools
    _default_tools = tools


def get_default_tools() -> dict[str, ToolDefinition]:
    """Get the registered default tools."""
    return _default_tools


# ─── Model Resolution ─────────────────────────────────────────────────────────

def parse_model_string(model_str: str) -> Model:
    """Parse a model string like 'anthropic:claude-sonnet-4-20250514' into a Model.

    Raises KeyError if the model is not found.
    """
    if ":" in model_str:
        provider, model_id = model_str.split(":", 1)
        return get_model(provider, model_id)

    # Try to find by model ID alone
    from pi_ai.models import list_models
    for model in list_models():
        if model.id == model_str:
            return model

    raise KeyError(f"Model not found: {model_str}")


def resolve_model(model_str: str | None) -> Model:
    """Resolve a model string or return the default model.

    If model_str is None, tries to find a model with an available API key.
    """
    if model_str is not None:
        return parse_model_string(model_str)

    # Fall back to default resolution
    from pi_ai.auth import resolve_api_key
    for provider, model_id in [
        ("anthropic", "claude-sonnet-4-20250514"),
        ("openai", "gpt-4o"),
        ("google", "gemini-2.5-flash"),
        ("deepseek", "deepseek-chat"),
    ]:
        if resolve_api_key(provider):
            try:
                return get_model(provider, model_id)
            except KeyError:
                continue

    return get_model("anthropic", "claude-sonnet-4-20250514")


# ─── ApiAgent ─────────────────────────────────────────────────────────────────

class ApiAgent:
    """HTTP-adapted wrapper around pi_agent_core.Agent.

    Provides methods tailored for API usage:
    - Non-streaming completion
    - SSE event generation
    - WebSocket event forwarding
    """

    def __init__(self, agent: Agent) -> None:
        self._agent = agent

    @property
    def agent(self) -> Agent:
        """Access the underlying Agent instance."""
        return self._agent

    async def complete(self, prompt: str) -> dict[str, Any]:
        """Run a non-streaming completion and return the final result.

        Returns a dict matching ChatResponse schema.
        """
        events: list[AgentEvent] = []

        def collect(event: AgentEvent) -> None:
            events.append(event)

        self._agent.subscribe(collect)

        try:
            new_messages = await self._agent.prompt(prompt)
        finally:
            self._agent.unsubscribe(collect)

        # Find the last assistant message
        from pi_agent_core.types import AgentAssistantMessage
        last_assistant: Any = None
        for msg in reversed(new_messages):
            if isinstance(msg, AgentAssistantMessage):
                last_assistant = msg.message
                break

        if last_assistant is None:
            return {
                "content": "",
                "thinking": "",
                "model": None,
                "stop_reason": None,
                "usage": None,
                "cost": None,
                "tool_calls": [],
                "error": "No assistant response generated",
            }

        # Build response
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []

        for block in last_assistant.content:
            if hasattr(block, "type"):
                if block.type == "text":
                    text_parts.append(block.text)
                elif block.type == "thinking":
                    thinking_parts.append(block.text)
                elif block.type == "toolCall":
                    tool_calls.append({
                        "id": block.id,
                        "name": block.name,
                        "args": block.args,
                    })

        usage_data = None
        if last_assistant.usage:
            usage_data = {
                "input_tokens": last_assistant.usage.input_tokens,
                "output_tokens": last_assistant.usage.output_tokens,
                "cache_read_tokens": last_assistant.usage.cache_read_tokens,
                "cache_write_tokens": last_assistant.usage.cache_write_tokens,
                "thinking_tokens": last_assistant.usage.thinking_tokens,
            }

        cost_data = None
        if last_assistant.cost:
            cost_data = {
                "input_cost": last_assistant.cost.input_cost,
                "output_cost": last_assistant.cost.output_cost,
                "cache_read_cost": last_assistant.cost.cache_read_cost,
                "cache_write_cost": last_assistant.cost.cache_write_cost,
                "currency": last_assistant.cost.currency,
            }

        return {
            "content": "".join(text_parts),
            "thinking": "".join(thinking_parts),
            "model": last_assistant.model,
            "stop_reason": last_assistant.stop_reason.value if last_assistant.stop_reason else None,
            "usage": usage_data,
            "cost": cost_data,
            "tool_calls": tool_calls,
            "error": last_assistant.error_message,
        }

    async def stream_events(self, prompt: str) -> AsyncGenerator[dict[str, Any], None]:
        """Run a streaming completion, yielding AgentEvents as dicts.

        Each yielded dict has 'type' and 'data' keys, suitable for
        serialization as SSE events.
        """
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def on_event(event: AgentEvent) -> None:
            """Forward agent events to the async queue."""
            event_data: dict[str, Any] = {
                "type": event.type.value,
                "data": _serialize_event_data(event),
            }
            queue.put_nowait(event_data)

            # Signal end on agent_end or error
            if event.type in (AgentEventType.AGENT_END, AgentEventType.ERROR):
                queue.put_nowait(None)

        self._agent.subscribe(on_event)

        # Run the agent prompt in a background task
        async def run_prompt() -> None:
            try:
                await self._agent.prompt(prompt)
            except Exception as e:
                queue.put_nowait({
                    "type": "error",
                    "data": {"error": str(e)},
                })
                queue.put_nowait(None)
            finally:
                self._agent.unsubscribe(on_event)

        task = asyncio.create_task(run_prompt())

        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield event
        finally:
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    async def websocket_loop(
        self,
        prompt: str,
        send_callback: Any,
    ) -> None:
        """Run a streaming completion, forwarding events via a WebSocket send callback.

        The send_callback should accept a dict and send it as a WebSocket message.
        """
        async for event in self.stream_events(prompt):
            await send_callback(event)


# ─── Serialization Helpers ────────────────────────────────────────────────────

def _serialize_event_data(event: AgentEvent) -> dict[str, Any]:
    """Serialize AgentEvent.data to a JSON-safe dict."""
    data = event.data.copy() if event.data else {}

    # Handle non-serializable objects in event data
    for key, value in data.items():
        if key == "message" and hasattr(value, "to_dict"):
            data[key] = value.to_dict()
        elif key == "tool_results":
            data[key] = [_serialize_tool_result(r) for r in value]
        elif key == "result" and hasattr(value, "__dict__"):
            data[key] = _serialize_tool_result(value)
        elif hasattr(value, "to_dict"):
            data[key] = value.to_dict()
        elif not isinstance(value, (str, int, float, bool, list, dict, type(None))):
            data[key] = str(value)

    return data


def _serialize_tool_result(result: Any) -> dict[str, Any]:
    """Serialize an AgentToolResult to a JSON-safe dict."""
    content_list = []
    for item in getattr(result, "content", []):
        if hasattr(item, "to_dict"):
            content_list.append(item.to_dict())
        elif isinstance(item, str):
            content_list.append({"type": "text", "text": item})
        else:
            content_list.append(str(item))

    return {
        "tool_call_id": getattr(result, "tool_call_id", ""),
        "content": content_list,
        "is_error": getattr(result, "is_error", False),
    }
