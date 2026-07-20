"""Agent - the main agent class with event-driven loop.

Provides a high-level interface for running agentic conversations:
- Register tools
- Subscribe to events
- Run prompts through the agent loop
- Handle tool calls automatically
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable, Awaitable

from pi_ai.types import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    Message,
    Model,
    SimpleStreamOptions,
    StopReason,
    TextContent,
    ToolCallContent,
    ToolResult,
    ToolResultMessage,
    UserMessage,
    ThinkingLevel,
)
from pi_ai.stream import stream_simple
from pi_ai.utils import EventStream, StreamEvent

from pi_agent_core.types import (
    AgentContext,
    AgentEvent,
    AgentEventType,
    AgentLoopConfig,
    AgentMessage,
    AgentAssistantMessage,
    AgentToolResult,
    AgentToolResultMessage,
    AgentUserMessage,
    BeforeToolCallResult,
    AfterToolCallResult,
    ToolDefinition,
    ToolExecutionMode,
)


class Agent:
    """Stateful agent with tool execution and event streaming.

    Usage:
        agent = Agent({
            "system_prompt": "You are a helpful assistant.",
            "model": get_model("anthropic", "claude-sonnet-4-20250514"),
        })

        agent.add_tool(ToolDefinition(
            name="read_file",
            description="Read a file",
            parameters={...},
            execute=read_file_fn,
        ))

        agent.subscribe(lambda event: ...)
        await agent.prompt("Hello!")
    """

    def __init__(self, initial_state: dict[str, Any] | None = None) -> None:
        state = initial_state or {}

        self._context = AgentContext(
            system_prompt=state.get("system_prompt"),
            model=state.get("model"),
            thinking_level=state.get("thinking_level", ThinkingLevel.OFF),
        )

        self._subscribers: list[Callable[[AgentEvent], None]] = []
        self._message_queue: asyncio.Queue[AgentMessage] = asyncio.Queue()
        self._running = False
        self._abort_event = asyncio.Event()

    # ─── Configuration ───────────────────────────────────────────────────

    @property
    def context(self) -> AgentContext:
        """Get the current agent context."""
        return self._context

    @property
    def messages(self) -> list[AgentMessage]:
        """Get all messages in the conversation."""
        return self._context.messages

    def add_tool(self, tool: ToolDefinition) -> None:
        """Register a tool that the agent can use."""
        self._context.tools[tool.name] = tool

    def remove_tool(self, name: str) -> None:
        """Remove a tool by name."""
        self._context.tools.pop(name, None)

    def set_model(self, model: Model) -> None:
        """Set the model to use."""
        self._context.model = model

    def set_system_prompt(self, prompt: str) -> None:
        """Set the system prompt."""
        self._context.system_prompt = prompt

    # ─── Events ──────────────────────────────────────────────────────────

    def subscribe(self, callback: Callable[[AgentEvent], None]) -> None:
        """Subscribe to agent events."""
        self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[AgentEvent], None]) -> None:
        """Unsubscribe from agent events."""
        self._subscribers.remove(callback)

    def _emit(self, event: AgentEvent) -> None:
        """Emit an event to all subscribers."""
        for callback in self._subscribers:
            try:
                callback(event)
            except Exception:
                pass  # Don't let subscriber errors break the agent

    # ─── Main Loop ───────────────────────────────────────────────────────

    async def prompt(self, text: str) -> list[AgentMessage]:
        """Send a prompt and run the agent loop until completion.

        Returns the new messages added during this run.
        """
        if not self._context.model:
            raise ValueError("No model configured. Call set_model() first.")

        # Add user message
        user_msg = AgentUserMessage.from_text(text)
        self._context.messages.append(user_msg)

        new_messages: list[AgentMessage] = [user_msg]

        self._emit(AgentEvent(type=AgentEventType.AGENT_START))

        try:
            while True:
                # Build LLM context
                llm_context = self._context.to_llm_context()

                # Emit turn start
                self._emit(AgentEvent(type=AgentEventType.TURN_START))

                # Stream from LLM
                options = SimpleStreamOptions(
                    reasoning=self._context.thinking_level if self._context.thinking_level != ThinkingLevel.OFF else None,
                )

                event_stream = await stream_simple(
                    self._context.model,
                    llm_context,
                    options,
                )

                # Process streaming events
                assistant_msg = AssistantMessage(model=self._context.model.id)
                self._emit(AgentEvent(
                    type=AgentEventType.MESSAGE_START,
                    data={"message": assistant_msg},
                ))

                async for event in event_stream:
                    if event.type == "message_update" and event.event:
                        ae = event.event
                        if ae.type == "text_delta":
                            self._emit(AgentEvent(
                                type=AgentEventType.MESSAGE_UPDATE,
                                data={"delta": ae.delta, "type": "text"},
                            ))
                        elif ae.type == "thinking_delta":
                            self._emit(AgentEvent(
                                type=AgentEventType.MESSAGE_UPDATE,
                                data={"delta": ae.delta, "type": "thinking"},
                            ))
                        elif ae.type == "tool_call_start":
                            self._emit(AgentEvent(
                                type=AgentEventType.MESSAGE_UPDATE,
                                data={"tool_call_id": ae.tool_call_id, "tool_call_name": ae.tool_call_name, "type": "tool_call_start"},
                            ))
                        elif ae.type == "stop":
                            if ae.stop_reason:
                                assistant_msg.stop_reason = ae.stop_reason

                    elif event.type == "message_end" and event.message:
                        assistant_msg = event.message

                # Add assistant message to context
                agent_assistant_msg = AgentAssistantMessage(message=assistant_msg)
                self._context.messages.append(agent_assistant_msg)
                new_messages.append(agent_assistant_msg)

                self._emit(AgentEvent(
                    type=AgentEventType.MESSAGE_END,
                    data={"message": assistant_msg},
                ))

                # Check if we need to execute tools
                tool_calls = assistant_msg.tool_calls
                if not tool_calls or assistant_msg.stop_reason == StopReason.ERROR:
                    # No tools to execute, we're done
                    self._emit(AgentEvent(type=AgentEventType.TURN_END, data={"message": assistant_msg}))
                    break

                # Execute tool calls
                tool_results = await self._execute_tool_calls(tool_calls, assistant_msg)

                # Add tool results to context
                tool_result_msg = AgentToolResultMessage(results=tool_results)
                self._context.messages.append(tool_result_msg)
                new_messages.append(tool_result_msg)

                self._emit(AgentEvent(type=AgentEventType.TURN_END, data={
                    "message": assistant_msg,
                    "tool_results": tool_results,
                }))

                # Continue the loop - the LLM will see the tool results

        except asyncio.CancelledError:
            self._emit(AgentEvent(type=AgentEventType.AGENT_END, data={"cancelled": True}))
        except Exception as e:
            self._emit(AgentEvent(type=AgentEventType.ERROR, data={"error": str(e)}))

        self._emit(AgentEvent(type=AgentEventType.AGENT_END, data={"messages": new_messages}))
        return new_messages

    async def _execute_tool_calls(
        self,
        tool_calls: list[ToolCallContent],
        assistant_message: AssistantMessage,
    ) -> list[AgentToolResult]:
        """Execute tool calls from an assistant message."""
        results: list[AgentToolResult] = []

        for tc in tool_calls:
            self._emit(AgentEvent(
                type=AgentEventType.TOOL_EXECUTION_START,
                data={"tool_call_id": tc.id, "tool_name": tc.name, "args": tc.args},
            ))

            result = await self._execute_single_tool(tc, assistant_message)
            results.append(result)

            self._emit(AgentEvent(
                type=AgentEventType.TOOL_EXECUTION_END,
                data={"tool_call_id": tc.id, "tool_name": tc.name, "result": result},
            ))

        return results

    async def _execute_single_tool(
        self,
        tool_call: ToolCallContent,
        assistant_message: AssistantMessage,
    ) -> AgentToolResult:
        """Execute a single tool call."""
        tool_def = self._context.tools.get(tool_call.name)

        if tool_def is None:
            return AgentToolResult(
                tool_call_id=tool_call.id,
                content=[TextContent(text=f"Unknown tool: {tool_call.name}")],
                is_error=True,
            )

        if tool_def.execute is None:
            return AgentToolResult(
                tool_call_id=tool_call.id,
                content=[TextContent(text=f"Tool has no execute function: {tool_call.name}")],
                is_error=True,
            )

        try:
            # Execute the tool
            result = await tool_def.execute(tool_call.args)

            # Handle different result types
            if isinstance(result, str):
                content = [TextContent(text=result)]
            elif isinstance(result, list):
                content = result
            elif isinstance(result, dict):
                content = [TextContent(text=json.dumps(result, indent=2))]
            else:
                content = [TextContent(text=str(result))]

            return AgentToolResult(
                tool_call_id=tool_call.id,
                content=content,
            )

        except Exception as e:
            return AgentToolResult(
                tool_call_id=tool_call.id,
                content=[TextContent(text=f"Tool execution error: {e}")],
                is_error=True,
            )

    def abort(self) -> None:
        """Abort the current agent run."""
        self._abort_event.set()

    def reset(self) -> None:
        """Reset the agent state, clearing all messages."""
        self._context.messages.clear()
        self._abort_event.clear()
