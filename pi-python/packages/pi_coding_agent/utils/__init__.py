"""Utility functions for the coding agent."""

from __future__ import annotations

import os
import re
from typing import Any


def estimate_tokens(text: str) -> int:
    """Rough token estimate for text (roughly 4 chars per token)."""
    return len(text) // 4


def truncate_output(text: str, max_length: int = 50000) -> str:
    """Truncate long output with a notice."""
    if len(text) <= max_length:
        return text
    return text[:max_length] + f"\n... (truncated, {len(text)} total chars)"


def format_file_size(size: int) -> str:
    """Format a file size in human-readable form."""
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def is_text_file(file_path: str) -> bool:
    """Check if a file appears to be a text file."""
    text_extensions = {
        ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cpp", ".h",
        ".hpp", ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".kt",
        ".scala", ".r", ".m", ".mm", ".lua", ".pl", ".sh", ".bash",
        ".zsh", ".fish", ".ps1", ".bat", ".cmd",
        ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf",
        ".xml", ".html", ".css", ".scss", ".less", ".svg",
        ".md", ".rst", ".txt", ".csv", ".tsv",
        ".sql", ".graphql", ".proto", ".dockerfile",
        ".gitignore", ".env", ".editorconfig",
        ".lock", ".log",
    }
    _, ext = os.path.splitext(file_path)
    return ext.lower() in text_extensions


def glob_match(pattern: str, path: str) -> bool:
    """Simple glob pattern matching."""
    # Convert glob to regex
    regex = pattern.replace(".", r"\.").replace("*", ".*").replace("?", ".")
    return bool(re.match(f"^{regex}$", path))
