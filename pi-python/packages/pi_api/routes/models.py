"""Models route for the pi_api.

Provides the GET /models endpoint to list available LLM models.
"""

from __future__ import annotations

from fastapi import APIRouter, Query

from pi_ai.models import list_models

from pi_api.schemas import ModelSchema, ModelsResponse

router = APIRouter(tags=["models"])


@router.get("/models", response_model=ModelsResponse)
async def get_models(
    provider: str | None = Query(default=None, description="Filter by provider name"),
) -> ModelsResponse:
    """List available LLM models, optionally filtered by provider."""
    models = list_models(provider=provider)

    model_schemas = [
        ModelSchema(
            id=m.id,
            name=m.name,
            provider=m.provider,
            api=m.api,
            max_tokens=m.max_tokens,
            context_window=m.context_window,
            supports_thinking=m.supports_thinking,
            supports_images=m.supports_images,
            supports_tools=m.supports_tools,
        )
        for m in models
    ]

    return ModelsResponse(models=model_schemas)
