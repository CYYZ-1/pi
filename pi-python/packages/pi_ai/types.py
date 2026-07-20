"""Core types for pi_ai - the unified LLM API.

These types mirror the TypeScript types from @earendil-works/pi-ai,
adapted to Python idioms (dataclasses, enums, etc.).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Union


# ─── Enums ───────────────────────────────────────────────────────────────────

class StopReason(str, Enum):
    """Why the assistant stopped generating."""
    END_TURN = "end_turn"
    TOOL_USE = "tool_use"
    STOP_SEQUENCE = "stop_sequence"
    ERROR = "error"
    ABORTED = "aborted"
    MAX_TOKENS = "max_tokens"


class ThinkingLevel(str, Enum):
    """Reasoning effort level for models that support it."""
    OFF = "off"
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


class CacheRetention(str, Enum):
    """Prompt cache retention preference."""
    NONE = "none"
    SHORT = "short"
    LONG = "long"


class Role(str, Enum):
    """Message role."""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL_RESULT = "tool_result"


# ─── Content Types ───────────────────────────────────────────────────────────

@dataclass
class TextContent:
    """Text content block."""
    type: Literal["text"] = "text"
    text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"type": "text", "text": self.text}


@dataclass
class ImageContent:
    """Image content block - can be URL or base64."""
    type: Literal["image"] = "image"
    source: dict[str, Any] = field(default_factory=dict)
    # source can be {"type": "url", "url": "..."} or {"type": "base64", "media_type": "...", "data": "..."}

    def to_dict(self) -> dict[str, Any]:
        return {"type": "image", "source": self.source}


@dataclass
class ToolCallContent:
    """Tool call content block from an assistant message."""
    type: Literal["toolCall"] = "toolCall"
    id: str = ""
    name: str = ""
    args: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "toolCall",
            "id": self.id,
            "name": self.name,
            "args": self.args,
        }


@dataclass
class ThinkingContent:
    """Thinking/reasoning content block."""
    type: Literal["thinking"] = "thinking"
    text: str = ""
    signature: str | None = None  # For Anthropic redacted thinking

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"type": "thinking", "text": self.text}
        if self.signature is not None:
            d["signature"] = self.signature
        return d


# Union of all content block types
ContentBlock = Union[TextContent, ImageContent, ToolCallContent, ThinkingContent]


# ─── Tool Types ──────────────────────────────────────────────────────────────

@dataclass
class ToolParameter:
    """A single parameter in a tool's input schema."""
    name: str
    type: str = "string"
    description: str = ""
    required: bool = False
    default: Any = None
    enum: list[str] | None = None


@dataclass
class Tool:
    """A tool that the LLM can call."""
    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    # JSON Schema format for parameters

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    def to_anthropic_format(self) -> dict[str, Any]:
        """Convert to Anthropic tool format."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }

    def to_openai_format(self) -> dict[str, Any]:
        """Convert to OpenAI function format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolResult:
    """Result from executing a tool."""
    tool_call_id: str
    content: list[ContentBlock] = field(default_factory=list)
    is_error: bool = False
    details: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_call_id": self.tool_call_id,
            "content": [c.to_dict() for c in self.content],
            "is_error": self.is_error,
        }


# ─── Message Types ───────────────────────────────────────────────────────────

@dataclass
class SystemMessage:
    """System message."""
    role: Literal["system"] = "system"
    content: str = ""
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {"role": "system", "content": self.content}


@dataclass
class UserMessage:
    """User message."""
    role: Literal["user"] = "user"
    content: list[ContentBlock] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    @classmethod
    def from_text(cls, text: str) -> UserMessage:
        """Create a simple text user message."""
        return cls(content=[TextContent(text=text)])

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": "user",
            "content": [c.to_dict() for c in self.content],
        }


@dataclass
class AssistantMessage:
    """Assistant message with streaming support."""
    role: Literal["assistant"] = "assistant"
    content: list[ContentBlock] = field(default_factory=list)
    model: str | None = None
    stop_reason: StopReason | None = None
    error_message: str | None = None
    timestamp: float = field(default_factory=time.time)
    usage: TokenUsage | None = None
    cost: CostInfo | None = None

    @property
    def text(self) -> str:
        """Get all text content concatenated."""
        return "".join(
            c.text for c in self.content if isinstance(c, TextContent)
        )

    @property
    def tool_calls(self) -> list[ToolCallContent]:
        """Get all tool calls."""
        return [c for c in self.content if isinstance(c, ToolCallContent)]

    @property
    def thinking(self) -> str:
        """Get all thinking content concatenated."""
        return "".join(
            c.text for c in self.content if isinstance(c, ThinkingContent)
        )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "role": "assistant",
            "content": [c.to_dict() for c in self.content],
        }
        if self.model:
            d["model"] = self.model
        if self.stop_reason:
            d["stop_reason"] = self.stop_reason.value
        if self.error_message:
            d["error_message"] = self.error_message
        return d


@dataclass
class ToolResultMessage:
    """Message containing tool execution results."""
    role: Literal["tool_result"] = "tool_result"
    results: list[ToolResult] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": "tool_result",
            "results": [r.to_dict() for r in self.results],
        }


# Union of all message types
Message = Union[SystemMessage, UserMessage, AssistantMessage, ToolResultMessage]


# ─── Token & Cost Tracking ───────────────────────────────────────────────────

@dataclass
class TokenUsage:
    """Token usage statistics."""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    thinking_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class CostInfo:
    """Cost information for a request."""
    input_cost: float = 0.0
    output_cost: float = 0.0
    cache_read_cost: float = 0.0
    cache_write_cost: float = 0.0
    currency: str = "USD"

    @property
    def total_cost(self) -> float:
        return self.input_cost + self.output_cost + self.cache_read_cost + self.cache_write_cost


# ─── Model & Provider Types ──────────────────────────────────────────────────

# Known provider IDs
ProviderId = str  # "anthropic" | "openai" | "google" | "deepseek" | "openrouter" | ...

# Known API types
Api = str  # "anthropic-messages" | "openai-completions" | "google-generative-ai" | ...


@dataclass
class Model:
    """A model configuration with provider, API, and metadata."""
    id: str
    name: str
    provider: ProviderId
    api: Api
    max_tokens: int = 4096
    context_window: int = 128000
    supports_thinking: bool = False
    supports_images: bool = False
    supports_tools: bool = True
    thinking_level_map: dict[str, str | None] = field(default_factory=dict)
    cost_per_input_token: float = 0.0
    cost_per_output_token: float = 0.0
    cost_per_cache_read_token: float = 0.0
    cost_per_cache_write_token: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "provider": self.provider,
            "api": self.api,
            "max_tokens": self.max_tokens,
            "context_window": self.context_window,
            "supports_thinking": self.supports_thinking,
            "supports_images": self.supports_images,
            "supports_tools": self.supports_tools,
        }


# ─── Stream Options ──────────────────────────────────────────────────────────

@dataclass
class StreamOptions:
    """Options for streaming LLM completions."""
    temperature: float | None = None
    max_tokens: int | None = None
    api_key: str | None = None
    signal: Any | None = None  # asyncio.Event or similar for cancellation
    cache_retention: CacheRetention = CacheRetention.SHORT
    session_id: str | None = None
    headers: dict[str, str | None] | None = None
    timeout_ms: int | None = None
    max_retries: int | None = None
    max_retry_delay_ms: int = 60000
    metadata: dict[str, Any] | None = None
    env: dict[str, str] | None = None


@dataclass
class SimpleStreamOptions(StreamOptions):
    """Simplified stream options with reasoning level."""
    reasoning: ThinkingLevel | None = None


# ─── Context ─────────────────────────────────────────────────────────────────

@dataclass
class Context:
    """Conversation context sent to the LLM."""
    system: str | None = None
    messages: list[Message] = field(default_factory=list)
    tools: list[Tool] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "system": self.system,
            "messages": [m.to_dict() for m in self.messages],
            "tools": [t.to_dict() for t in self.tools],
        }


# ─── Event Types ─────────────────────────────────────────────────────────────

@dataclass
class AssistantMessageEvent:
    """An event emitted during assistant message streaming."""
    type: str  # "text_delta" | "tool_call_delta" | "thinking_delta" | "stop" | "usage"
    delta: str = ""
    tool_call_id: str | None = None
    tool_call_name: str | None = None
    tool_call_args_delta: str = ""
    stop_reason: StopReason | None = None
    usage: TokenUsage | None = None
    error_message: str | None = None


@dataclass
class StreamEvent:
    """An event from the event stream."""
    type: str  # "message_start" | "message_update" | "message_end" | "error"
    message: AssistantMessage | None = None
    event: AssistantMessageEvent | None = None
