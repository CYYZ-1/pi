"""Provider registry and factory functions.

Maps provider IDs to their API implementations and provides
factory functions for creating providers.
"""

from __future__ import annotations

from typing import Any, Callable

from pi_ai.types import Model, Context, StreamOptions, SimpleStreamOptions
from pi_ai.utils import EventStream

# Type for a stream function
StreamFn = Callable[
    [Model, Context, StreamOptions | SimpleStreamOptions | None],
    EventStream | Any,  # Awaitable[EventStream]
]

# Registry of API implementations
_API_REGISTRY: dict[str, StreamFn] = {}


def _init_registry() -> None:
    """Initialize the API registry with built-in providers."""
    if _API_REGISTRY:
        return

    from pi_ai.api.anthropic_messages import stream as anthropic_stream
    from pi_ai.api.openai_completions import stream as openai_stream
    from pi_ai.api.google_generative_ai import stream as google_stream

    _API_REGISTRY["anthropic-messages"] = anthropic_stream
    _API_REGISTRY["openai-completions"] = openai_stream
    _API_REGISTRY["google-generative-ai"] = google_stream

    # OpenAI-compatible providers share the same API implementation
    for provider in ("deepseek", "openrouter", "ollama", "groq", "xai", "mistral",
                     "together", "fireworks", "huggingface", "nvidia"):
        _API_REGISTRY[f"{provider}-completions"] = openai_stream


class Provider:
    """A provider that can stream completions from a specific LLM API."""

    def __init__(self, provider_id: str, api: str, stream_fn: StreamFn | None = None) -> None:
        self.provider_id = provider_id
        self.api = api
        self._stream_fn = stream_fn

    async def stream(
        self,
        model: Model,
        context: Context,
        options: StreamOptions | SimpleStreamOptions | None = None,
    ) -> EventStream:
        """Stream a completion from this provider."""
        if self._stream_fn:
            return await self._stream_fn(model, context, options)

        # Look up in registry
        _init_registry()
        fn = _API_REGISTRY.get(self.api)
        if fn is None:
            from pi_ai.types import AssistantMessage, StopReason
            from pi_ai.utils import EventStream, StreamEvent
            es = EventStream()
            es.emit(StreamEvent(
                type="message_end",
                message=AssistantMessage(
                    stop_reason=StopReason.ERROR,
                    error_message=f"Unknown API: {self.api}",
                ),
            ))
            es.finish()
            return es

        return await fn(model, context, options)


def get_provider(provider_id: str) -> Provider | None:
    """Get a provider by ID."""
    _init_registry()

    # Map provider to default API
    provider_api_map: dict[str, str] = {
        "anthropic": "anthropic-messages",
        "openai": "openai-completions",
        "google": "google-generative-ai",
        "deepseek": "deepseek-completions",
        "openrouter": "openrouter-completions",
        "ollama": "ollama-completions",
        "groq": "groq-completions",
        "xai": "xai-completions",
        "mistral": "mistral-completions",
    }

    api = provider_api_map.get(provider_id)
    if api is None:
        return None

    return Provider(provider_id=provider_id, api=api)


def create_provider(
    provider_id: str,
    api: str,
    stream_fn: StreamFn | None = None,
) -> Provider:
    """Create a custom provider."""
    return Provider(provider_id=provider_id, api=api, stream_fn=stream_fn)
