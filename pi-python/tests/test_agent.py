"""Tests for pi_agent_core."""

import pytest
from pi_agent_core.types import (
    AgentContext,
    AgentUserMessage,
    AgentAssistantMessage,
    AgentToolResult,
    AgentEvent,
    ToolDefinition,
    ToolExecutionMode,
    AgentEventType,
)
from pi_agent_core.agent import Agent
from pi_ai.types import (
    Model,
    AssistantMessage,
    TextContent,
    ToolCallContent,
    StopReason,
    Context,
)


class TestAgentContext:
    def test_to_llm_context(self):
        ctx = AgentContext(
            system_prompt="You are helpful.",
            model=Model(id="test", name="Test", provider="test", api="test-api"),
        )
        ctx.messages.append(AgentUserMessage.from_text("Hello"))

        llm_ctx = ctx.to_llm_context()
        assert isinstance(llm_ctx, Context)
        assert llm_ctx.system == "You are helpful."
        assert len(llm_ctx.messages) == 1


class TestToolDefinition:
    def test_to_tool(self):
        td = ToolDefinition(
            name="test_tool",
            description="A test tool",
            parameters={"type": "object", "properties": {"x": {"type": "string"}}},
        )
        tool = td.to_tool()
        assert tool.name == "test_tool"
        assert tool.description == "A test tool"


class TestAgentToolResult:
    def test_to_tool_result_message(self):
        result = AgentToolResult(
            tool_call_id="call_1",
            content=[TextContent(text="result text")],
        )
        msg = result.to_tool_result_message()
        assert msg.role == "tool_result"
        assert len(msg.results) == 1


class TestAgent:
    def test_create_agent(self):
        agent = Agent({
            "system_prompt": "You are helpful.",
            "model": Model(id="test", name="Test", provider="test", api="test-api"),
        })
        assert agent.context.system_prompt == "You are helpful."

    def test_add_tool(self):
        agent = Agent({
            "model": Model(id="test", name="Test", provider="test", api="test-api"),
        })
        tool = ToolDefinition(name="test", description="Test", parameters={})
        agent.add_tool(tool)
        assert "test" in agent.context.tools

    def test_remove_tool(self):
        agent = Agent({
            "model": Model(id="test", name="Test", provider="test", api="test-api"),
        })
        tool = ToolDefinition(name="test", description="Test", parameters={})
        agent.add_tool(tool)
        agent.remove_tool("test")
        assert "test" not in agent.context.tools

    def test_subscribe(self):
        agent = Agent({
            "model": Model(id="test", name="Test", provider="test", api="test-api"),
        })
        events = []
        agent.subscribe(lambda e: events.append(e))
        agent._emit(AgentEvent(type=AgentEventType.AGENT_START))
        assert len(events) == 1
        assert events[0].type == AgentEventType.AGENT_START

    def test_reset(self):
        agent = Agent({
            "model": Model(id="test", name="Test", provider="test", api="test-api"),
        })
        agent.context.messages.append(AgentUserMessage.from_text("Hello"))
        agent.reset()
        assert len(agent.context.messages) == 0
