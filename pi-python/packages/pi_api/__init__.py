"""pi_api - FastAPI web service for the Pi agent toolkit.

Exposes the CLI coding assistant capabilities as HTTP API endpoints:
- POST /chat          — Non-streaming chat completion
- POST /chat/stream   — SSE streaming chat
- POST /chat/stream/ws — WebSocket streaming chat
- GET  /models        — List available models
- GET  /health        — Health check
"""

__version__ = "0.1.0"
