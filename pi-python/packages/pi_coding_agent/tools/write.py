"""Write tool - create or overwrite files."""

from __future__ import annotations

import os
from typing import Any

from pi_agent_core.types import ToolDefinition


_WRITE_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "file_path": {
            "type": "string",
            "description": "The absolute path to the file to write.",
        },
        "content": {
            "type": "string",
            "description": "The content to write to the file.",
        },
        "create_dirs": {
            "type": "boolean",
            "description": "Whether to create parent directories if they don't exist.",
            "default": True,
        },
    },
    "required": ["file_path", "content"],
}


async def _write_file(args: dict[str, Any]) -> str:
    """Write content to a file."""
    file_path = args.get("file_path", "")
    content = args.get("content", "")
    create_dirs = args.get("create_dirs", True)

    if not file_path:
        return "Error: file_path is required"

    # Expand ~ and make absolute
    file_path = os.path.expanduser(file_path)
    if not os.path.isabs(file_path):
        file_path = os.path.abspath(file_path)

    # Check if file already exists
    existed = os.path.exists(file_path)

    # Create parent directories if needed
    if create_dirs:
        parent = os.path.dirname(file_path)
        if parent and not os.path.exists(parent):
            os.makedirs(parent, exist_ok=True)

    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)

        action = "Updated" if existed else "Created"
        lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        return f"{action} file: {file_path} ({lines} lines)"

    except PermissionError:
        return f"Error: Permission denied: {file_path}"
    except Exception as e:
        return f"Error writing file: {e}"


def create_write_tool() -> ToolDefinition:
    """Create the write tool definition."""
    return ToolDefinition(
        name="write",
        description="Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Parent directories are created automatically.",
        parameters=_WRITE_TOOL_SCHEMA,
        execute=_write_file,
    )
