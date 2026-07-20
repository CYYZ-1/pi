"""Print/JSON mode - non-interactive output for scripting.

Provides a simple output mode where the agent just prints
results to stdout, optionally as JSON.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from pi_agent_core.types import AgentEvent, AgentEventType
from pi_coding_agent.core import CodingAgent


class PrintMode:
    """Non-interactive mode that prints agent output to stdout."""

    def __init__(self, agent: CodingAgent, json_output: bool = False) -> None:
        self.agent = agent
        self.json_output = json_output
        self._output_parts: list[str] = []
        self._tool_calls: list[dict[str, Any]] = []

        self.agent.subscribe(self._handle_event)

    def _handle_event(self, event: AgentEvent) -> None:
        """Handle agent events for output."""
        if event.type == AgentEventType.MESSAGE_UPDATE:
            data = event.data
            if data.get("type") == "text":
                delta = data.get("delta", "")
                self._output_parts.append(delta)
                if not self.json_output:
                    print(delta, end="", flush=True)

        elif event.type == AgentEventType.TOOL_EXECUTION_START:
            tool_name = event.data.get("tool_name", "")
            args = event.data.get("args", {})
            self._tool_calls.append({"name": tool_name, "args": args})

    async def run(self, prompt: str) -> str | dict[str, Any]:
        """Run the agent with a single prompt and return the output."""
        await self.agent.prompt(prompt)

        text = "".join(self._output_parts)

        if self.json_output:
            return {
                "text": text,
                "tool_calls": self._tool_calls,
            }
        else:
            print()  # Final newline
            return text
