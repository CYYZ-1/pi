"""Tests for pi_ai - unified LLM API."""

import pytest
from pi_ai.types import (
    TextContent,
    ToolCallContent,
    ThinkingContent,
    UserMessage,
    AssistantMessage,
    ToolResultMessage,
    Tool,
    StopReason,
    ThinkingLevel,
    Context,
    Model,
    TokenUsage,
    CostInfo,
)


class TestContentTypes:
    def test_text_content(self):
        tc = TextContent(text="Hello")
        assert tc.type == "text"
        assert tc.text == "Hello"
        d = tc.to_dict()
        assert d == {"type": "text", "text": "Hello"}

    def test_tool_call_content(self):
        tc = ToolCallContent(id="call_1", name="read", args={"file_path": "/tmp/test.txt"})
        assert tc.type == "toolCall"
        assert tc.id == "call_1"
        assert tc.name == "read"
        d = tc.to_dict()
        assert d["type"] == "toolCall"
        assert d["id"] == "call_1"

    def test_thinking_content(self):
        tc = ThinkingContent(text="Let me think...")
        assert tc.type == "thinking"
        assert tc.text == "Let me think..."


class TestMessages:
    def test_user_message_from_text(self):
        msg = UserMessage.from_text("Hello!")
        assert msg.role == "user"
        assert len(msg.content) == 1
        assert isinstance(msg.content[0], TextContent)
        assert msg.content[0].text == "Hello!"

    def test_assistant_message_text(self):
        msg = AssistantMessage(content=[
            TextContent(text="Hello"),
            TextContent(text=" World"),
        ])
        assert msg.text == "Hello World"

    def test_assistant_message_tool_calls(self):
        msg = AssistantMessage(content=[
            TextContent(text="Let me read that file."),
            ToolCallContent(id="call_1", name="read", args={"file_path": "/tmp/test.txt"}),
        ])
        assert len(msg.tool_calls) == 1
        assert msg.tool_calls[0].name == "read"

    def test_assistant_message_thinking(self):
        msg = AssistantMessage(content=[
            ThinkingContent(text="I need to..."),
            TextContent(text="Here's the answer."),
        ])
        assert msg.thinking == "I need to..."


class TestTool:
    def test_to_anthropic_format(self):
        tool = Tool(
            name="read",
            description="Read a file",
            parameters={"type": "object", "properties": {"file_path": {"type": "string"}}},
        )
        d = tool.to_anthropic_format()
        assert d["name"] == "read"
        assert "input_schema" in d

    def test_to_openai_format(self):
        tool = Tool(
            name="read",
            description="Read a file",
            parameters={"type": "object", "properties": {"file_path": {"type": "string"}}},
        )
        d = tool.to_openai_format()
        assert d["type"] == "function"
        assert d["function"]["name"] == "read"


class TestModel:
    def test_model_creation(self):
        model = Model(
            id="test-model",
            name="Test Model",
            provider="test",
            api="test-api",
            max_tokens=4096,
            context_window=128000,
        )
        assert model.id == "test-model"
        assert model.supports_tools is True

    def test_model_to_dict(self):
        model = Model(id="test", name="Test", provider="test", api="test-api")
        d = model.to_dict()
        assert d["id"] == "test"
        assert d["provider"] == "test"


class TestContext:
    def test_context_creation(self):
        ctx = Context(
            system="You are helpful.",
            messages=[UserMessage.from_text("Hi")],
            tools=[Tool(name="test", description="Test tool", parameters={})],
        )
        assert ctx.system == "You are helpful."
        assert len(ctx.messages) == 1
        assert len(ctx.tools) == 1


class TestTokenUsage:
    def test_total_tokens(self):
        usage = TokenUsage(input_tokens=100, output_tokens=50)
        assert usage.total_tokens == 150


class TestCostInfo:
    def test_total_cost(self):
        cost = CostInfo(input_cost=0.01, output_cost=0.05)
        assert abs(cost.total_cost - 0.06) < 1e-9


class TestEnums:
    def test_stop_reason(self):
        assert StopReason.END_TURN.value == "end_turn"
        assert StopReason.TOOL_USE.value == "tool_use"

    def test_thinking_level(self):
        assert ThinkingLevel.OFF.value == "off"
        assert ThinkingLevel.HIGH.value == "high"
