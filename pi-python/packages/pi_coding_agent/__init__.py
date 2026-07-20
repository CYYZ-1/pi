"""pi_coding_agent - Interactive coding agent CLI.

A minimal terminal coding agent that provides:
- Interactive mode with rich TUI
- Print/JSON mode for scripting
- Built-in tools: read, write, edit, bash
- Extensible via skills, extensions, and prompt templates
"""

from pi_coding_agent.cli import main

__all__ = ["main"]
