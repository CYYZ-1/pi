"""pi_agent_core - Stateful agent with tool execution and event streaming.

Built on pi_ai, provides an agent loop that:
- Sends prompts to the LLM
- Handles tool calls by executing registered tools
- Emits events for UI updates
- Manages conversation state
"""

from pi_agent_core.agent import Agent
from pi_agent_core.types import (
    AgentMessage,
    AgentContext,
    AgentEvent,
    AgentEventType,
    AgentLoopConfig,
    ToolDefinition,
    AgentToolResult,
    ToolExecutionMode,
    QueueMode,
    BeforeToolCallResult,
    AfterToolCallResult,
)

__all__ = [
    "Agent",
    "AgentMessage",
    "AgentContext",
    "AgentEvent",
    "AgentEventType",
    "AgentLoopConfig",
    "ToolDefinition",
    "AgentToolResult",
    "ToolExecutionMode",
    "QueueMode",
    "BeforeToolCallResult",
    "AfterToolCallResult",
]
