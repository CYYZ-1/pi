"""Authentication and API key resolution.

Resolves API keys from multiple sources in priority order:
1. Explicitly provided key
2. Credential store
3. Environment variables
"""

from __future__ import annotations

import os
from typing import Any

# Mapping from provider to environment variable name(s)
_ENV_KEY_MAP: dict[str, list[str]] = {
    "anthropic": ["ANTHROPIC_API_KEY"],
    "openai": ["OPENAI_API_KEY"],
    "google": ["GOOGLE_API_KEY", "GEMINI_API_KEY"],
    "deepseek": ["DEEPSEEK_API_KEY"],
    "openrouter": ["OPENROUTER_API_KEY"],
    "mistral": ["MISTRAL_API_KEY"],
    "groq": ["GROQ_API_KEY"],
    "xai": ["XAI_API_KEY"],
}

# Default base URLs for providers
_BASE_URL_MAP: dict[str, str] = {
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com",
    "google": "https://generativelanguage.googleapis.com",
    "deepseek": "https://api.deepseek.com",
    "openrouter": "https://openrouter.ai/api",
    "mistral": "https://api.mistral.ai",
    "groq": "https://api.groq.com",
    "xai": "https://api.x.ai",
}


class CredentialStore:
    """In-memory credential store for API keys."""

    def __init__(self) -> None:
        self._keys: dict[str, str] = {}

    def set(self, provider: str, key: str) -> None:
        self._keys[provider] = key

    def get(self, provider: str) -> str | None:
        return self._keys.get(provider)

    def delete(self, provider: str) -> None:
        self._keys.pop(provider, None)

    def has(self, provider: str) -> bool:
        return provider in self._keys


# Global credential store instance
_credential_store = CredentialStore()


def get_credential_store() -> CredentialStore:
    """Get the global credential store."""
    return _credential_store


def resolve_api_key(
    provider: str,
    explicit_key: str | None = None,
    env_overrides: dict[str, str] | None = None,
) -> str | None:
    """Resolve an API key for a provider.

    Priority:
    1. Explicitly provided key
    2. Credential store
    3. Environment variables (with optional overrides)
    """
    # 1. Explicit key
    if explicit_key:
        return explicit_key

    # 2. Credential store
    stored = _credential_store.get(provider)
    if stored:
        return stored

    # 3. Environment variables
    env_source = {**os.environ}
    if env_overrides:
        env_source.update(env_overrides)

    env_names = _ENV_KEY_MAP.get(provider, [f"{provider.upper()}_API_KEY"])
    for name in env_names:
        value = env_source.get(name)
        if value:
            return value

    return None


def get_base_url(provider: str) -> str | None:
    """Get the default base URL for a provider."""
    return _BASE_URL_MAP.get(provider)
