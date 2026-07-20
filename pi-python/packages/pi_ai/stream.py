"""High-level streaming and completion functions.

Provides the main entry points for streaming LLM completions:
- stream(): Low-level streaming with full StreamOptions
- stream_simple(): Simplified streaming with reasoning level
- complete_simple(): Non-streaming completion
"""

from __future__ import annotations

from pi_ai.types import (
    AssistantMessage,
    Context,
    Model,
    SimpleStreamOptions,
    StreamOptions,
    ThinkingLevel,
)
from pi_ai.utils import EventStream, collect_stream
from pi_ai.providers import get_provider


async def stream(
    model: Model,
    context: Context,
    options: StreamOptions | None = None,
) -> EventStream:
    """Stream a completion from the model's provider.

    This is the low-level streaming interface. For most use cases,
    prefer stream_simple() or complete_simple().
    """
    provider = get_provider(model.provider)
    if provider is None:
        es = EventStream()
        from pi_ai.types import StopReason, StreamEvent
        es.emit(StreamEvent(
            type="message_end",
            message=AssistantMessage(
                stop_reason=StopReason.ERROR,
                error_message=f"Unknown provider: {model.provider}",
            ),
        ))
        es.finish()
        return es

    return await provider.stream(model, context, options)


async def stream_simple(
    model: Model,
    context: Context,
    options: SimpleStreamOptions | None = None,
) -> EventStream:
    """Stream a completion with simplified options.

    Supports reasoning/thinking level for models that support it.
    """
    provider = get_provider(model.provider)
    if provider is None:
        es = EventStream()
        from pi_ai.types import StopReason, StreamEvent
        es.emit(StreamEvent(
            type="message_end",
            message=AssistantMessage(
                stop_reason=StopReason.ERROR,
                error_message=f"Unknown provider: {model.provider}",
            ),
        ))
        es.finish()
        return es

    return await provider.stream(model, context, options or SimpleStreamOptions())


async def complete_simple(
    model: Model,
    context: Context,
    options: SimpleStreamOptions | None = None,
) -> AssistantMessage:
    """Complete a request and return the full assistant message.

    This is the simplest interface - just get the complete response.
    """
    event_stream = await stream_simple(model, context, options)
    return await collect_stream(event_stream)
