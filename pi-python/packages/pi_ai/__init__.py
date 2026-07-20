"""pi_ai - Unified multi-provider LLM API.

Provides a uniform interface for streaming completions from multiple LLM providers
(OpenAI, Anthropic, Google, DeepSeek, etc.) with automatic auth resolution,
token and cost tracking, and context serialization.
"""

from pi_ai.types import (
    Message,
    UserMessage,
    AssistantMessage,
    ToolResultMessage,
    SystemMessage,
    TextContent,
    ImageContent,
    ToolCallContent,
    Tool,
    ToolResult,
    Model,
    Context,
    StreamOptions,
    SimpleStreamOptions,
    ThinkingLevel,
    StopReason,
    CacheRetention,
    ProviderId,
    Api,
)
from pi_ai.models import get_model, list_models, ModelRegistry
from pi_ai.providers import get_provider, create_provider, Provider
from pi_ai.stream import stream, stream_simple, complete_simple
from pi_ai.auth import resolve_api_key

__all__ = [
    "Message",
    "UserMessage",
    "AssistantMessage",
    "ToolResultMessage",
    "SystemMessage",
    "TextContent",
    "ImageContent",
    "ToolCallContent",
    "Tool",
    "ToolResult",
    "Model",
    "Context",
    "StreamOptions",
    "SimpleStreamOptions",
    "ThinkingLevel",
    "StopReason",
    "CacheRetention",
    "ProviderId",
    "Api",
    "get_model",
    "list_models",
    "ModelRegistry",
    "get_provider",
    "create_provider",
    "Provider",
    "stream",
    "stream_simple",
    "complete_simple",
    "resolve_api_key",
]
