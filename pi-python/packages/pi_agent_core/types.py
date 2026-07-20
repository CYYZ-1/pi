"""Agent types - mirrors the TypeScript types from @earendil-works/pi-agent-core.

Defines the core types for the agent runtime including messages,
events, tool definitions, and configuration.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Awaitable, Union

from pi_ai.types import (
    AssistantMessage,
    Context,
    Message,
    Model,
    SimpleStreamOptions,
    StopReason,
    TextContent,
    Tool,
    ToolCallContent,
    ToolResultMessage,
    UserMessage,
    ThinkingLevel,
)


# ─── Agent Message Types ─────────────────────────────────────────────────────

@dataclass
class AgentUserMessage:
    """User message in the agent context."""
    role: str = "user"
    content: list[Any] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    @classmethod
    def from_text(cls, text: str) -> AgentUserMessage:
        return cls(content=[TextContent(text=text)])


@dataclass
class AgentAssistantMessage:
    """Assistant message in the agent context."""
    role: str = "assistant"
    message: AssistantMessage = field(default_factory=AssistantMessage)
    timestamp: float = field(default_factory=time.time)


@dataclass
class AgentToolResultMessage:
    """Tool result message in the agent context."""
    role: str = "tool_result"
    results: list[AgentToolResult] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


# Union of all agent message types
AgentMessage = Union[AgentUserMessage, AgentAssistantMessage, AgentToolResultMessage]


# ─── Tool Types ──────────────────────────────────────────────────────────────

@dataclass
class ToolDefinition:
    """A tool that the agent can execute.

    Combines the LLM tool schema with the actual execution function.
    """
    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    execute: Callable[..., Awaitable[Any]] | None = None

    def to_tool(self) -> Tool:
        """Convert to pi_ai Tool for LLM calls."""
        return Tool(
            name=self.name,
            description=self.description,
            parameters=self.parameters,
        )


@dataclass
class AgentToolResult:
    """Result from executing a tool in the agent context."""
    tool_call_id: str
    content: list[Any] = field(default_factory=list)
    is_error: bool = False
    details: Any = None
    terminate: bool = False

    def to_tool_result_message(self) -> ToolResultMessage:
        """Convert to pi_ai ToolResultMessage for LLM calls."""
        from pi_ai.types import ToolResult
        return ToolResultMessage(
            results=[
                ToolResult(
                    tool_call_id=self.tool_call_id,
                    content=self.content,
                    is_error=self.is_error,
                )
            ],
        )


# ─── Agent Context ───────────────────────────────────────────────────────────

@dataclass
class AgentContext:
    """Current agent state and context."""
    system_prompt: str | None = None
    model: Model | None = None
    messages: list[AgentMessage] = field(default_factory=list)
    tools: dict[str, ToolDefinition] = field(default_factory=dict)
    thinking_level: ThinkingLevel = ThinkingLevel.OFF
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_llm_context(self) -> Context:
        """Convert to pi_ai Context for LLM calls."""
        messages: list[Message] = []
        for msg in self.messages:
            if isinstance(msg, AgentUserMessage):
                messages.append(UserMessage(content=msg.content))
            elif isinstance(msg, AgentAssistantMessage):
                messages.append(msg.message)
            elif isinstance(msg, AgentToolResultMessage):
                tr_msg = msg.results[0].to_tool_result_message() if msg.results else None
                if tr_msg:
                    messages.append(tr_msg)

        tools = [t.to_tool() for t in self.tools.values()]
        return Context(
            system=self.system_prompt,
            messages=messages,
            tools=tools,
        )


# ─── Agent Events ────────────────────────────────────────────────────────────

class AgentEventType(str, Enum):
    """Types of events emitted by the agent."""
    AGENT_START = "agent_start"
    AGENT_END = "agent_end"
    TURN_START = "turn_start"
    TURN_END = "turn_end"
    MESSAGE_START = "message_start"
    MESSAGE_UPDATE = "message_update"
    MESSAGE_END = "message_end"
    TOOL_EXECUTION_START = "tool_execution_start"
    TOOL_EXECUTION_END = "tool_execution_end"
    ERROR = "error"


@dataclass
class AgentEvent:
    """An event emitted by the agent during execution."""
    type: AgentEventType
    data: dict[str, Any] = field(default_factory=dict)
    # Common fields:
    # - message: the message being started/updated/ended
    # - tool_call: the tool call being executed
    # - tool_result: the result of a tool execution
    # - error: error message


# ─── Configuration ───────────────────────────────────────────────────────────

class ToolExecutionMode(str, Enum):
    """How tool calls are executed."""
    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"


class QueueMode(str, Enum):
    """How queued messages are injectea"""
    ALL = "all"
    ONE_AT_A_TIME = "one_at_a_time"


@dataclass
class BeforeToolCallResult:
    """Result from beforeToolCall hook."""
    block: bool = False
    reason: str = ""


@dataclass
class AfterToolCallResult:
    """Result from afterToolCall hook - partial override of tool result."""
    content: list[Any] | None = None
    details: Any = None
    is_error: bool | None = None
    terminate: bool | None = None


# Callback types
BeforeToolCallFn = Callable[..., Awaitable[BeforeToolCallResult | None]]
AfterToolCallFn = Callable[..., Awaitable[AfterToolCallResult | None]]
ShouldStopAfterTurnFn = Callable[..., Awaitable[bool]]
ConvertToLlmFn = Callable[..., Awaitable[list[Message]] | list[Message]]
TransformContextFn = Callable[..., Awaitable[list[AgentMessage]]]
GetSteeringMessagesFn = Callable[..., Awaitable[list[AgentMessage]]]
GetFollowUpMessagesFn = Callable[..., Awaitable[list[AgentMessage]]]


@dataclass
class AgentLoopConfig:
    """Configuration for the agent loop."""
    model: Model
    convert_to_llm: ConvertToLlmFn | None = None
    transform_context: TransformContextFn | None = None
    get_api_key: Callable[..., Awaitable[str | None]] | None = None
    should_stop_after_turn: ShouldStopAfterTurnFn | None = None
    get_steering_messages: GetSteeringMessagesFn | None = None
    get_follow_up_messages: GetFollowUpMessagesFn | None = None
    tool_execution: ToolExecutionMode = ToolExecutionMode.PARALLEL
    before_tool_call: BeforeToolCallFn | None = None
    after_tool_call: AfterToolCallFn | None = None
    thinking_level: ThinkingLevel = ThinkingLevel.OFF
    temperature: float | None = None
    max_tokens: int | None = None
