"""Model registry and lookup.

Provides a catalog of known models with their metadata,
and functions to look up models by provider and ID.
"""

from __future__ import annotations

from pi_ai.types import Model

# ─── Model Catalog ───────────────────────────────────────────────────────────

_MODELS: dict[str, Model] = {}

 
def _register_model(model: Model) -> None:
    _MODELS[f"{model.provider}:{model.id}"] = model
    # Also register by short ID if unique
    _MODELS[model.id] = model


def _init_catalog() -> None:
    """Initialize the model catalog with known models."""
    if _MODELS:
        return

    # ── Anthropic ──
    _register_model(Model(
        id="claude-sonnet-4-20250514", name="Claude Sonnet 4",
        provider="anthropic", api="anthropic-messages",
        max_tokens=16384, context_window=200000,
        supports_thinking=True, supports_images=True,
        cost_per_input_token=3e-6, cost_per_output_token=15e-6,
        cost_per_cache_read_token=0.3e-6, cost_per_cache_write_token=3.75e-6,
    ))
    _register_model(Model(
        id="claude-opus-4-20250514", name="Claude Opus 4",
        provider="anthropic", api="anthropic-messages",
        max_tokens=32768, context_window=200000,
        supports_thinking=True, supports_images=True,
        cost_per_input_token=15e-6, cost_per_output_token=75e-6,
        cost_per_cache_read_token=1.5e-6, cost_per_cache_write_token=18.75e-6,
    ))
    _register_model(Model(
        id="claude-haiku-3-5-20241022", name="Claude 3.5 Haiku",
        provider="anthropic", api="anthropic-messages",
        max_tokens=8192, context_window=200000,
        supports_thinking=False, supports_images=True,
        cost_per_input_token=0.8e-6, cost_per_output_token=4e-6,
        cost_per_cache_read_token=0.08e-6, cost_per_cache_write_token=1e-6,
    ))

    # ── OpenAI ──
    _register_model(Model(
        id="gpt-4o", name="GPT-4o",
        provider="openai", api="openai-completions",
        max_tokens=16384, context_window=128000,
        supports_thinking=False, supports_images=True,
        cost_per_input_token=2.5e-6, cost_per_output_token=10e-6,
        cost_per_cache_read_token=1.25e-6,
    ))
    _register_model(Model(
        id="gpt-4o-mini", name="GPT-4o Mini",
        provider="openai", api="openai-completions",
        max_tokens=16384, context_window=128000,
        supports_thinking=False, supports_images=True,
        cost_per_input_token=0.15e-6, cost_per_output_token=0.6e-6,
        cost_per_cache_read_token=0.075e-6,
    ))
    _register_model(Model(
        id="o3", name="o3",
        provider="openai", api="openai-completions",
        max_tokens=100000, context_window=200000,
        supports_thinking=True, supports_images=True,
        cost_per_input_token=2e-6, cost_per_output_token=8e-6,
    ))
    _register_model(Model(
        id="o4-mini", name="o4-mini",
        provider="openai", api="openai-completions",
        max_tokens=100000, context_window=200000,
        supports_thinking=True, supports_images=True,
        cost_per_input_token=1.1e-6, cost_per_output_token=4.4e-6,
    ))

    # ── Google ──
    _register_model(Model(
        id="gemini-2.5-pro", name="Gemini 2.5 Pro",
        provider="google", api="google-generative-ai",
        max_tokens=65536, context_window=1048576,
        supports_thinking=True, supports_images=True,
        cost_per_input_token=1.25e-6, cost_per_output_token=10e-6,
    ))
    _register_model(Model(
        id="gemini-2.5-flash", name="Gemini 2.5 Flash",
        provider="google", api="google-generative-ai",
        max_tokens=65536, context_window=1048576,
        supports_thinking=True, supports_images=True,
        cost_per_input_token=0.15e-6, cost_per_output_token=0.6e-6,
    ))

    # ── DeepSeek ──
    _register_model(Model(
        id="deepseek-r1", name="DeepSeek R1",
        provider="deepseek", api="openai-completions",
        max_tokens=16384, context_window=128000,
        supports_thinking=True, supports_images=False,
        cost_per_input_token=0.55e-6, cost_per_output_token=2.19e-6,
    ))
    _register_model(Model(
        id="deepseek-chat", name="DeepSeek Chat",
        provider="deepseek", api="openai-completions",
        max_tokens=8192, context_window=128000,
        supports_thinking=False, supports_images=False,
        cost_per_input_token=0.14e-6, cost_per_output_token=0.28e-6,
    ))

    # ── OpenRouter ──
    _register_model(Model(
        id="auto", name="OpenRouter Auto",
        provider="openrouter", api="openai-completions",
        max_tokens=16384, context_window=128000,
        supports_thinking=False, supports_images=True,
    ))


class ModelRegistry:
    """Registry for looking up models."""

    @staticmethod
    def get(provider: str, model_id: str) -> Model | None:
        _init_catalog()
        key = f"{provider}:{model_id}"
        if key in _MODELS:
            return _MODELS[key]
        return _MODELS.get(model_id)

    @staticmethod
    def list(provider: str | None = None) -> list[Model]:
        _init_catalog()
        seen: set[str] = set()
        models: list[Model] = []
        for key, model in _MODELS.items():
            if ":" in key and (provider is None or model.provider == provider):
                if model.id not in seen:
                    seen.add(model.id)
                    models.append(model)
        return models

    @staticmethod
    def register(model: Model) -> None:
        _register_model(model)


def get_model(provider: str, model_id: str) -> Model:
    """Get a model by provider and ID. Raises KeyError if not found."""
    model = ModelRegistry.get(provider, model_id)
    if model is None:
        raise KeyError(f"Model not found: {provider}:{model_id}")
    return model


def list_models(provider: str | None = None) -> list[Model]:
    """List available models, optionally filtered by provider."""
    return ModelRegistry.list(provider)
