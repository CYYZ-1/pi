"""Interactive mode - rich TUI for the coding agent.

Provides the main interactive experience with:
- Streaming output display
- Input editor with history
- Tool execution visualization
- Session management
"""

from __future__ import annotations

import asyncio
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text
from rich.live import Live
from rich.spinner import Spinner
from rich.syntax import Syntax

from pi_agent_core.types import AgentEvent, AgentEventType
from pi_coding_agent.core import CodingAgent


console = Console()


class InteractiveMode:
    """Interactive coding agent with rich terminal UI."""

    def __init__(self, agent: CodingAgent) -> None:
        self.agent = agent
        self.history: list[str] = []
        self.history_index = 0
        self._running = True

        # Subscribe to agent events
        self.agent.subscribe(self._handle_event)

    def _handle_event(self, event: AgentEvent) -> None:
        """Handle agent events for display."""
        if event.type == AgentEventType.MESSAGE_UPDATE:
            data = event.data
            update_type = data.get("type")

            if update_type == "text":
                delta = data.get("delta", "")
                console.print(delta, end="")

            elif update_type == "thinking":
                delta = data.get("delta", "")
                console.print(f"[dim italic]{delta}[/]", end="")

            elif update_type == "tool_call_start":
                tool_name = data.get("tool_call_name", "")
                console.print(f"\n[bold cyan]⟳ {tool_name}[/]")

        elif event.type == AgentEventType.TOOL_EXECUTION_START:
            tool_name = event.data.get("tool_name", "")
            args = event.data.get("args", {})
            # Show tool call info
            args_str = self._format_args(args)
            console.print(f"[bold cyan]⟳ {tool_name}[/]({args_str})")

        elif event.type == AgentEventType.TOOL_EXECUTION_END:
            result = event.data.get("result")
            if result and hasattr(result, "content"):
                for block in result.content:
                    text = getattr(block, "text", str(block))
                    # Truncate long tool output
                    if len(text) > 2000:
                        text = text[:2000] + "..."
                    console.print(Panel(text, title="Result", border_style="dim"))

        elif event.type == AgentEventType.ERROR:
            error = event.data.get("error", "Unknown error")
            console.print(f"[bold red]Error: {error}[/]")

    def _format_args(self, args: dict[str, Any]) -> str:
        """Format tool arguments for display."""
        parts = []
        for k, v in args.items():
            v_str = str(v)
            if len(v_str) > 100:
                v_str = v_str[:100] + "..."
            parts.append(f"{k}={v_str!r}")
        return ", ".join(parts)

    async def run(self) -> None:
        """Run the interactive loop."""
        console.print(Panel(
            "[bold]Pi Python[/] - Interactive Coding Agent\n"
            "[dim]Type your request, /help for commands, Ctrl+C to exit[/]",
            border_style="cyan",
        ))

        while self._running:
            try:
                # Get user input
                console.print()
                try:
                    user_input = console.input("[bold green]❯ [/]")
                except (EOFError, KeyboardInterrupt):
                    console.print("\n[dim]Goodbye![/]")
                    break

                user_input = user_input.strip()
                if not user_input:
                    continue

                # Handle commands
                if user_input.startswith("/"):
                    if self._handle_command(user_input):
                        continue

                # Add to history
                self.history.append(user_input)
                self.history_index = len(self.history)

                # Run the agent
                console.print()
                try:
                    await self.agent.prompt(user_input)
                except Exception as e:
                    console.print(f"[bold red]Agent error: {e}[/]")
                console.print()

            except KeyboardInterrupt:
                console.print("\n[dim]Use Ctrl+C again or /exit to quit[/]")
                self._running = False

    def _handle_command(self, command: str) -> bool:
        """Handle slash commands. Returns True if command was handled."""
        cmd = command.lower().strip()

        if cmd in ("/exit", "/quit", "/q"):
            self._running = False
            console.print("[dim]Goodbye![/]")
            return True

        elif cmd == "/help":
            console.print(Panel(
                "[bold]Commands:[/]\n"
                "  /help     - Show this help\n"
                "  /exit     - Exit the agent\n"
                "  /reset    - Reset conversation\n"
                "  /model    - Show current model\n"
                "  /history  - Show conversation history\n"
                "  /tools    - List available tools",
                border_style="cyan",
            ))
            return True

        elif cmd == "/reset":
            self.agent.reset()
            console.print("[dim]Conversation reset.[/]")
            return True

        elif cmd == "/model":
            model = self.agent.agent.context.model
            if model:
                console.print(f"Current model: [bold]{model.name}[/] ({model.provider}/{model.id})")
            else:
                console.print("[yellow]No model configured.[/]")
            return True

        elif cmd == "/history":
            for i, msg in enumerate(self.history):
                console.print(f"  {i + 1}. {msg[:80]}{'...' if len(msg) > 80 else ''}")
            return True

        elif cmd == "/tools":
            tools = self.agent.agent.context.tools
            for name, tool in tools.items():
                console.print(f"  [bold]{name}[/]: {tool.description[:60]}...")
            return True

        else:
            console.print(f"[yellow]Unknown command: {command}[/]")
            return True
