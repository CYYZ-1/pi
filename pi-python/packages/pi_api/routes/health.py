"""Health check route for the pi_api.

Provides the GET /health endpoint for monitoring and load balancers.
"""

from __future__ import annotations

import time

from fastapi import APIRouter

from pi_api import __version__
from pi_api.schemas import HealthResponse
from pi_api.dependencies import get_session_manager

router = APIRouter(tags=["health"])

# Track server start time
_start_time = time.time()


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint.

    Returns server status, version, uptime, and active session count.
    """
    manager = get_session_manager()
    return HealthResponse(
        status="ok",
        version=__version__,
        uptime_seconds=round(time.time() - _start_time, 1),
    )
