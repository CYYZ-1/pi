"""Edit tool - edit files with string replacement."""

from __future__ import annotations

import os
from typing import Any

from pi_agent_core.types import ToolDefinition


_EDIT_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "file_path": {
            "type": "string",
            "description": "The absolute path to the file to edit.",
        },
        "old_string": {
            "type": "string",
            "description": "The text to find in the file. Must match exactly.",
        },
        "new_string": {
            "type": "string",
            "description": "The text to replace old_string with.",
        },
        "replace_all": {
            "type": "boolean",
            "description": "Replace all occurrences instead of just the first.",
            "default": False,
        },
    },
    "required": ["file_path", "old_string", "new_string"],
}


async def _edit_file(args: dict[str, Any]) -> str:
    """Edit a file by replacing a string."""
    file_path = args.get("file_path", "")
    old_string = args.get("old_string", "")
    new_string = args.get("new_string", "")
    replace_all = args.get("replace_all", False)

    if not file_path:
        return "Error: file_path is required"
    if not old_string:
        return "Error: old_string is required (cannot be empty)"

    # Expand ~ and make absolute
    file_path = os.path.expanduser(file_path)
    if not os.path.isabs(file_path):
        file_path = os.path.abspath(file_path)

    if not os.path.exists(file_path):
        return f"Error: File not found: {file_path}"

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        if old_string not in content:
            return f"Error: old_string not found in {file_path}. The string must match exactly, including whitespace and indentation."

        # Count occurrences
        count = content.count(old_string)

        if count > 1 and not replace_all:
            # Find line numbers of all occurrences
            lines = content.split("\n")
            occurrences = []
            current_pos = 0
            for i, line in enumerate(lines):
                if old_string in "\n".join(lines[i:i + old_string.count("\n") + 1]):
                    if current_pos < count:
                        occurrences.append(i + 1)
                        current_pos += 1

            return (
                f"Error: Found {count} occurrences of old_string in {file_path}. "
                f"Use replace_all=true to replace all, or provide more context to make the match unique. "
                f"Occurrences at lines: {occurrences[:5]}{'...' if len(occurrences) > 5 else ''}"
            )

        # Perform replacement
        if replace_all:
            new_content = content.replace(old_string, new_string)
        else:
            new_content = content.replace(old_string, new_string, 1)

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(new_content)

        replaced = count if replace_all else 1
        return f"Edited {file_path}: replaced {replaced} occurrence(s)"

    except PermissionError:
        return f"Error: Permission denied: {file_path}"
    except Exception as e:
        return f"Error editing file: {e}"


def create_edit_tool() -> ToolDefinition:
    """Create the edit tool definition."""
    return ToolDefinition(
        name="edit",
        description="Edit a file by replacing text. The old_string must match exactly (including whitespace). Use replace_all=true to replace all occurrences.",
        parameters=_EDIT_TOOL_SCHEMA,
        execute=_edit_file,
    )
