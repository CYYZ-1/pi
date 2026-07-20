"""FastAPI application for the pi_api.

Creates and configures the FastAPI app instance with:
- CORS middleware
- Route registration
- Exception handling
- Startup/shutdown lifecycle
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from pi_api import __version__
from pi_api.dependencies import get_session_manager, register_default_tools
from pi_api.routes import chat, models, health

logger = logging.getLogger("pi_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle: startup and shutdown."""
    # Startup
    logger.info("pi_api v%s starting up", __version__)

    # Register default coding tools
    _register_coding_tools()

    # Start session cleanup
    manager = get_session_manager()
    manager.start_cleanup()

    logger.info("pi_api ready")

    yield

    # Shutdown
    logger.info("pi_api shutting down")


def _register_coding_tools() -> None:
    """Register the default coding agent tools for API use."""
    try:
        from pi_coding_agent.tools import (
            create_read_tool,
            create_write_tool,
            create_edit_tool,
            create_bash_tool,
        )

        tools = {
            "read": create_read_tool(),
            "write": create_write_tool(),
            "edit": create_edit_tool(),
            "bash": create_bash_tool(),
        }
        register_default_tools(tools)
        logger.info("Registered %d default coding tools", len(tools))
    except ImportError:
        logger.warning(
            "pi_coding_agent not available - no default tools registered. "
            "Tools can be registered manually via register_default_tools()."
        )


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Pi API",
        description=(
            "HTTP API for the Pi AI agent toolkit. "
            "Provides chat completions (streaming and non-streaming), "
            "model listing, and health checks."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    # ── CORS ──────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Routes ────────────────────────────────────────────────────────────
    app.include_router(chat.router, prefix="/api/v1")
    app.include_router(models.router, prefix="/api/v1")
    app.include_router(health.router, prefix="/api/v1")

    # ── Exception Handlers ────────────────────────────────────────────────
    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"detail": str(exc)},
        )

    @app.exception_handler(KeyError)
    async def key_error_handler(request: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"detail": str(exc)},
        )

    @app.exception_handler(Exception)
    async def general_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception")
        return JSONResponse(
            status_code=500,
            content={"detail": f"Internal server error: {exc}"},
        )

    return app


# Module-level app instance for uvicorn
app = create_app()
