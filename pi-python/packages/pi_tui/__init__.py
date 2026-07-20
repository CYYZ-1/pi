"""pi_tui - Terminal UI library with differential rendering.

Provides a component-based TUI framework for building interactive
CLI applications with flicker-free rendering.
"""

from pi_tui.tui import TUI
from pi_tui.terminal import Terminal, ProcessTerminal
from pi_tui.components import (
    Component,
    Text,
    TruncatedText,
    Input,
    Editor,
    Markdown,
    Loader,
    SelectList,
    Box,
    Container,
    Spacer,
)

__all__ = [
    "TUI",
    "Terminal",
    "ProcessTerminal",
    "Component",
    "Text",
    "TruncatedText",
    "Input",
    "Editor",
    "Markdown",
    "Loader",
    "SelectList",
    "Box",
    "Container",
    "Spacer",
]
