"""Session management for multi-turn conversations.

Manages agent instances keyed by session_id, with automatic
cleanup of expired sessions.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any

from pi_agent_core.agent import Agent
from pi_agent_core.types import ToolDefinition
from pi_ai.types import Model, ThinkingLevel
from pi_ai.models import get_model


class Session:
    """A single conversation session wrapping an Agent instance."""

    def __init__(
        self,
        session_id: str,
        agent: Agent,
        created_at: float | None = None,
    ) -> None:
        self.session_id = session_id
        self.agent = agent
        self.created_at = created_at or time.time()
        self.last_active = self.created_at
        self._lock = asyncio.Lock()

    async def prompt(self, text: str) -> list[Any]:
        """Send a prompt to the session's agent (thread-safe)."""
        async with self._lock:
            self.last_active = time.time()
            return await self.agent.prompt(text)

    def reset(self) -> None:
        """Reset the session's conversation history."""
        self.agent.reset()
        self.last_active = time.time()

    @property
    def is_expired(self) -> bool:
        """Check if the session has expired (default: 30 minutes of inactivity)."""
        return (time.time() - self.last_active) > 1800


class SessionManager:
    """Manages conversation sessions with automatic cleanup.

    Sessions are stored in memory and automatically cleaned up after
    a period of inactivity. For production use, consider replacing
    with a Redis-backed or database-backed implementation.
    """

    def __init__(self, ttl_seconds: int = 1800) -> None:
        self._sessions: dict[str, Session] = {}
        self._ttl = ttl_seconds
        self._cleanup_task: asyncio.Task | None = None

    def start_cleanup(self) -> None:
        """Start the background cleanup task."""
        if self._cleanup_task is None or self._cleanup_task.done():
            self._cleanup_task = asyncio.create_task(self._cleanup_loop())

    async def _cleanup_loop(self) -> None:
        """Periodically remove expired sessions."""
        while True:
            await asyncio.sleep(300)  # Check every 5 minutes
            self._cleanup_expired()

    def _cleanup_expired(self) -> None:
        """Remove all expired sessions."""
        expired = [
            sid for sid, session in self._sessions.items()
            if session.is_expired
        ]
        for sid in expired:
            del self._sessions[sid]

    def create_session(
        self,
        model: Model | None = None,
        system_prompt: str | None = None,
        thinking_level: ThinkingLevel = ThinkingLevel.OFF,
        tools: dict[str, ToolDefinition] | None = None,
    ) -> Session:
        """Create a new session with a fresh Agent instance."""
        session_id = str(uuid.uuid4())

        # Resolve default model if not provided
        if model is None:
            model = self._resolve_default_model()

        agent = Agent({
            "system_prompt": system_prompt,
            "model": model,
            "thinking_level": thinking_level,
        })

        # Register tools if provided
        if tools:
            for tool_def in tools.values():
                agent.add_tool(tool_def)

        session = Session(session_id=session_id, agent=agent)
        self._sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> Session | None:
        """Get an existing session by ID."""
        session = self._sessions.get(session_id)
        if session is not None:
            session.last_active = time.time()
        return session

    def get_or_create_session(
        self,
        session_id: str | None = None,
        model: Model | None = None,
        system_prompt: str | None = None,
        thinking_level: ThinkingLevel = ThinkingLevel.OFF,
        tools: dict[str, ToolDefinition] | None = None,
    ) -> Session:
        """Get an existing session or create a new one."""
        if session_id is not None:
            session = self.get_session(session_id)
            if session is not None:
                return session

        return self.create_session(
            model=model,
            system_prompt=system_prompt,
            thinking_level=thinking_level,
            tools=tools,
        )

    def delete_session(self, session_id: str) -> bool:
        """Delete a session by ID. Returns True if the session existed."""
        if session_id in self._sessions:
            del self._sessions[session_id]
            return True
        return False

    def list_sessions(self) -> list[dict[str, Any]]:
        """List all active sessions with metadata."""
        return [
            {
                "session_id": s.session_id,
                "created_at": s.created_at,
                "last_active": s.last_active,
                "message_count": len(s.agent.messages),
            }
            for s in self._sessions.values()
        ]

    @property
    def active_count(self) -> int:
        """Number of active sessions."""
        return len(self._sessions)

    def _resolve_default_model(self) -> Model:
        """Try to resolve a default model from available API keys."""
        from pi_ai.auth import resolve_api_key

        for provider, model_id in [
            ("anthropic", "claude-sonnet-4-20250514"),
            ("openai", "gpt-4o"),
            ("google", "gemini-2.5-flash"),
            ("deepseek", "deepseek-chat"),
        ]:
            if resolve_api_key(provider):
                try:
                    return get_model(provider, model_id)
                except KeyError:
                    continue

        return get_model("anthropic", "claude-sonnet-4-20250514")
