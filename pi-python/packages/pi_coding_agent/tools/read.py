"""Read tool - read file contents."""

from __future__ import annotations

import os
from typing import Any

from pi_agent_core.types import ToolDefinition


_READ_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "file_path": {
            "type": "string",
            "description": "The absolute path to the file to read.",
        },
        "offset": {
            "type": "integer",
            "description": "Line number to start reading from (0-based).",
            "default": 0,
        },
        "limit": {
            "type": "integer",
            "description": "Maximum number of lines to read.",
            "default": 2000,
        },
    },
    "required": ["file_path"],
}


async def _read_file(args: dict[str, Any]) -> str:
    """Read a file and return its contents."""
    file_path = args.get("file_path", "")
    offset = args.get("offset", 0)
    limit = args.get("limit", 2000)

    if not file_path:
        return "Error: file_path is required"

    # Expand ~ and make absolute
    file_path = os.path.expanduser(file_path)
    if not os.path.isabs(file_path):
        file_path = os.path.abspath(file_path)

    if not os.path.exists(file_path):
        return f"Error: File not found: {file_path}"

    if os.path.isdir(file_path):
        # List directory contents
        try:
            entries = sorted(os.listdir(file_path))
            lines = [f"Directory: {file_path}"]
            for entry in entries:
                full = os.path.join(file_path, entry)
                if os.path.isdir(full):
                    lines.append(f"  {entry}/")
                else:
                    size = os.path.getsize(full)
                    lines.append(f"  {entry} ({size} bytes)")
            return "\n".join(lines)
        except PermissionError:
            return f"Error: Permission denied: {file_path}"

    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            all_lines = f.readlines()

        # Apply offset and limit
        selected = all_lines[offset:offset + limit]

        # Format with line numbers (1-based, adjusted for offset)
        result_lines = []
        for i, line in enumerate(selected):
            line_num = offset + i + 1
            result_lines.append(f"{line_num:6d}\t{line.rstrip()}")

        header = f"File: {file_path} ({len(all_lines)} lines total"
        if offset > 0 or limit < len(all_lines):
            header += f", showing lines {offset + 1}-{min(offset + limit, len(all_lines))}"
        header += ")"

        return header + "\n" + "\n".join(result_lines)

    except PermissionError:
        return f"Error: Permission denied: {file_path}"
    except Exception as e:
        return f"Error reading file: {e}"


def create_read_tool() -> ToolDefinition:
    """Create the read tool definition."""
    return ToolDefinition(
        name="read",
        description="Read the contents of a file. Returns the file content with line numbers. Can also list directory contents if a directory path is provided.",
        parameters=_READ_TOOL_SCHEMA,
        execute=_read_file,
    )
