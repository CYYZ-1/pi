"""Request and response schemas for the pi_api.

Uses Pydantic v2 models that map to the existing pi_ai and pi_agent_core types.
These schemas serve as the API contract and handle serialization/deserialization.
"""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, Field


# ─── Content Block Schemas ────────────────────────────────────────────────────

class TextContentSchema(BaseModel):
    """Text content block."""
    type: Literal["text"] = "text"
    text: str = ""


class ImageContentSchema(BaseModel):
    """Image content block - URL or base64."""
    type: Literal["image"] = "image"
    source: dict[str, Any] = Field(default_factory=dict)


class ToolCallContentSchema(BaseModel):
    """Tool call content block from an assistant message."""
    type: Literal["toolCall"] = "toolCall"
    id: str = ""
    name: str = ""
    args: dict[str, Any] = Field(default_factory=dict)


class ThinkingContentSchema(BaseModel):
    """Thinking/reasoning content block."""
    type: Literal["thinking"] = "thinking"
    text: str = ""


# ─── Token & Cost Schemas ─────────────────────────────────────────────────────

class TokenUsageSchema(BaseModel):
    """Token usage statistics."""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    thinking_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class CostInfoSchema(BaseModel):
    """Cost information for a request."""
    input_cost: float = 0.0
    output_cost: float = 0.0
    cache_read_cost: float = 0.0
    cache_write_cost: float = 0.0
    currency: str = "USD"

    @property
    def total_cost(self) -> float:
        return self.input_cost + self.output_cost + self.cache_read_cost + self.cache_write_cost


# ─── Request Schemas ──────────────────────────────────────────────────────────

class MessageInput(BaseModel):
    """A single message in the chat request.

    Supports simple text strings or structured content blocks.
    """
    role: Literal["user", "assistant", "system"]
    content: str | list[TextContentSchema | ImageContentSchema] = ""


class ChatRequest(BaseModel):
    """Request body for /chat and /chat/stream endpoints."""
    messages: list[MessageInput] = Field(
        default_factory=list,
        description="Conversation messages. If empty, use 'prompt' field instead.",
    )
    prompt: str | None = Field(
        default=None,
        description="Simple text prompt (alternative to messages array).",
    )
    model: str | None = Field(
        default=None,
        description="Model to use (format: provider:model-id, e.g., anthropic:claude-sonnet-4-20250514).",
    )
    thinking_level: Literal["off", "minimal", "low", "medium", "high", "xhigh", "max"] = Field(
        default="off",
        description="Reasoning/thinking level for models that support it.",
    )
    system: str | None = Field(
        default=None,
        description="System prompt override.",
    )
    session_id: str | None = Field(
        default=None,
        description="Session ID for multi-turn conversation. Creates new session if not provided.",
    )
    tools: list[str] | None = Field(
        default=None,
        description="List of tool names to enable. Defaults to all available tools.",
    )
    max_tokens: int | None = Field(
        default=None,
        description="Maximum tokens to generate.",
    )
    temperature: float | None = Field(
        default=None,
        description="Sampling temperature (0.0 - 1.0).",
    )


class WebSocketMessage(BaseModel):
    """Message format for WebSocket communication."""
    type: Literal["prompt", "abort", "reset"] = "prompt"
    prompt: str | None = None
    model: str | None = None
    thinking_level: Literal["off", "minimal", "low", "medium", "high", "xhigh", "max"] | None = None
    session_id: str | None = None


# ─── Response Schemas ─────────────────────────────────────────────────────────

class ChatResponse(BaseModel):
    """Response from the /chat endpoint (non-streaming)."""
    content: str = ""
    thinking: str = ""
    model: str | None = None
    stop_reason: str | None = None
    usage: TokenUsageSchema | None = None
    cost: CostInfoSchema | None = None
    tool_calls: list[ToolCallContentSchema] = Field(default_factory=list)
    session_id: str | None = None
    error: str | None = None


class StreamEventData(BaseModel):
    """A single SSE event payload for /chat/stream."""
    type: str = Field(
        description="Event type: agent_start, turn_start, message_start, message_update, "
                    "message_end, tool_execution_start, tool_execution_end, turn_end, "
                    "agent_end, error",
    )
    data: dict[str, Any] = Field(default_factory=dict)


class ModelSchema(BaseModel):
    """Model information for the /models endpoint."""
    id: str
    name: str
    provider: str
    api: str
    max_tokens: int = 4096
    context_window: int = 128000
    supports_thinking: bool = False
    supports_images: bool = False
    supports_tools: bool = True


class ModelsResponse(BaseModel):
    """Response from the /models endpoint."""
    models: list[ModelSchema] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Response from the /health endpoint."""
    status: str = "ok"
    version: str = "0.1.0"
    uptime_seconds: float = 0.0


# ─── Helper Functions ─────────────────────────────────────────────────────────

def token_usage_to_schema(usage: Any) -> TokenUsageSchema | None:
    """Convert pi_ai TokenUsage dataclass to schema."""
    if usage is None:
        return None
    return TokenUsageSchema(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        thinking_tokens=usage.thinking_tokens,
    )


def cost_info_to_schema(cost: Any) -> CostInfoSchema | None:
    """Convert pi_ai CostInfo dataclass to schema."""
    if cost is None:
        return None
    return CostInfoSchema(
        input_cost=cost.input_cost,
        output_cost=cost.output_cost,
        cache_read_cost=cost.cache_read_cost,
        cache_write_cost=cost.cache_write_cost,
        currency=cost.currency,
    )


def tool_call_to_schema(tc: Any) -> ToolCallContentSchema:
    """Convert pi_ai ToolCallContent dataclass to schema."""
    return ToolCallContentSchema(
        id=tc.id,
        name=tc.name,
        args=tc.args,
    )


def assistant_message_to_response(
    msg: Any,
    session_id: str | None = None,
) -> ChatResponse:
    """Convert pi_ai AssistantMessage dataclass to ChatResponse."""
    # Extract text content
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[ToolCallContentSchema] = []

    for block in msg.content:
        if hasattr(block, "type"):
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "thinking":
                thinking_parts.append(block.text)
            elif block.type == "toolCall":
                tool_calls.append(tool_call_to_schema(block))

    return ChatResponse(
        content="".join(text_parts),
        thinking="".join(thinking_parts),
        model=msg.model,
        stop_reason=msg.stop_reason.value if msg.stop_reason else None,
        usage=token_usage_to_schema(msg.usage),
        cost=cost_info_to_schema(msg.cost),
        tool_calls=tool_calls,
        session_id=session_id,
        error=msg.error_message,
    )
