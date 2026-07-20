"""Bash tool - execute shell commands."""

from __future__ import annotations

import asyncio
import os
from typing import Any

from pi_agent_core.types import ToolDefinition


_BASH_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "command": {
            "type": "string",
            "description": "The shell command to execute.",
        },
        "timeout": {
            "type": "integer",
            "description": "Timeout in milliseconds (default 120000, max 600000).",
            "default": 120000,
        },
        "working_dir": {
            "type": "string",
            "description": "Working directory for the command. Defaults to current directory.",
        },
    },
    "required": ["command"],
}


async def _execute_bash(args: dict[str, Any]) -> str:
    """Execute a shell command and return the output."""
    command = args.get("command", "")
    timeout_ms = min(args.get("timeout", 120000), 600000)
    working_dir = args.get("working_dir")

    if not command:
        return "Error: command is required"

    # Expand working directory
    if working_dir:
        working_dir = os.path.expanduser(working_dir)
        if not os.path.isabs(working_dir):
            working_dir = os.path.abspath(working_dir)

    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=working_dir,
        )

        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=timeout_ms / 1000,
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            return f"Command timed out after {timeout_ms}ms: {command}"

        output_parts = []

        if stdout:
            output_parts.append(stdout.decode("utf-8", errors="replace"))
        if stderr:
            output_parts.append(f"STDERR:\n{stderr.decode('utf-8', errors='replace')}")

        output = "\n".join(output_parts) if output_parts else "(no output)"

        if proc.returncode != 0:
            output += f"\n\nExit code: {proc.returncode}"

        # Truncate very long output
        max_len = 50000
        if len(output) > max_len:
            output = output[:max_len] + f"\n... (truncated, {len(output)} total chars)"

        return output

    except FileNotFoundError:
        return f"Error: Command not found: {command.split()[0]}"
    except Exception as e:
        return f"Error executing command: {e}"


def create_bash_tool() -> ToolDefinition:
    """Create the bash tool definition."""
    return ToolDefinition(
        name="bash",
        description="Execute a shell command and return its output. Commands run in the user's shell environment. Use timeout for long-running commands.",
        parameters=_BASH_TOOL_SCHEMA,
        execute=_execute_bash,
    )
