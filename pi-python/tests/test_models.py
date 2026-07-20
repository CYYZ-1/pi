"""Tests for pi_ai model registry."""

import pytest
from pi_ai.models import get_model, list_models, ModelRegistry
from pi_ai.types import Model


class TestModelRegistry:
    def test_get_anthropic_model(self):
        model = get_model("anthropic", "claude-sonnet-4-20250514")
        assert model is not None
        assert model.provider == "anthropic"
        assert model.api == "anthropic-messages"

    def test_get_openai_model(self):
        model = get_model("openai", "gpt-4o")
        assert model is not None
        assert model.provider == "openai"

    def test_get_unknown_model_raises(self):
        with pytest.raises(KeyError):
            get_model("nonexistent", "fake-model")

    def test_list_models(self):
        models = list_models()
        assert len(models) > 0

    def test_list_models_by_provider(self):
        anthropic_models = list_models("anthropic")
        assert len(anthropic_models) > 0
        assert all(m.provider == "anthropic" for m in anthropic_models)

    def test_register_custom_model(self):
        custom = Model(
            id="my-custom-model",
            name="My Custom Model",
            provider="custom",
            api="openai-completions",
        )
        ModelRegistry.register(custom)
        retrieved = get_model("custom", "my-custom-model")
        assert retrieved is not None
        assert retrieved.name == "My Custom Model"
