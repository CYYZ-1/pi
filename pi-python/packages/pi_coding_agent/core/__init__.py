"""Core coding agent logic.

Sets up the agent with default tools, system prompt, and
handles the coding-specific workflow.
"""

from __future__ import annotations

import os
from typing import Any

from pi_ai.types import Model, ThinkingLevel
from pi_ai.models import get_model
from pi_agent_core.agent import Agent
from pi_agent_core.types import ToolDefinition

from pi_coding_agent.tools import (
    create_read_tool,
    create_write_tool,
    create_edit_tool,
    create_bash_tool,
)


# Default system prompt for the coding agent
DEFAULT_SYSTEM_PROMPT = """You are Pi, an interactive coding agent. You help users with software engineering tasks.

You have access to the following tools:
- read: Read file contents or list directories
- write: Create or overwrite files
- edit: Edit files by replacing text
- bash: Execute shell commands

Guidelines:
1. Read files before editing them to understand the current state.
2. Make targeted edits rather than rewriting entire files when possible.
3. Test your changes by running relevant commands.
4. Explain what you're doing and why.
5. If something goes wrong, read error messages carefully and fix the issue.
6. Be concise but thorough.
7. Write code that reads like the surrounding code: match its comment density, naming, and idiom.
"""


class CodingAgent:
    """The coding agent - sets up and manages the agent with coding tools."""

    def __init__(
        self,
        model: Model | None = None,
        system_prompt: str | None = None,
        working_dir: str | None = None,
        thinking_level: ThinkingLevel = ThinkingLevel.OFF,
    ) -> None:
        self.working_dir = working_dir or os.getcwd()

        # Resolve model
        if model is None:
            model = self._resolve_default_model()

        self._agent = Agent({
            "system_prompt": system_prompt or DEFAULT_SYSTEM_PROMPT,
            "model": model,
            "thinking_level": thinking_level,
        })

        # Register built-in tools
        self._agent.add_tool(create_read_tool())
        self._agent.add_tool(create_write_tool())
        self._agent.add_tool(create_edit_tool())
        self._agent.add_tool(create_bash_tool())

        # Add working directory context to system prompt
        if self.working_dir:
            cwd_info = f"\n\nCurrent working directory: {self.working_dir}"
            self._agent.set_system_prompt(
                (system_prompt or DEFAULT_SYSTEM_PROMPT) + cwd_info
            )

    @property
    def agent(self) -> Agent:
        """Get the underlying agent."""
        return self._agent

    def _resolve_default_model(self) -> Model:
        """Try to resolve a default model from available API keys."""
        from pi_ai.auth import resolve_api_key

        # Try providers in order of preference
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

        # Fallback - return a model anyway, will error on use
        return get_model("anthropic", "claude-sonnet-4-20250514")

    def add_tool(self, tool: ToolDefinition) -> None:
        """Add a custom tool to the agent."""
        self._agent.add_tool(tool)

    def subscribe(self, callback: Any) -> None:
        """Subscribe to agent events."""
        self._agent.subscribe(callback)

    async def prompt(self, text: str) -> list[Any]:
        """Send a prompt to the agent."""
        return await self._agent.prompt(text)

    def reset(self) -> None:
        """Reset the agent conversation."""
        self._agent.reset()
